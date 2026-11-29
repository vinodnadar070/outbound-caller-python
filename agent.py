from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RoomInputOptions,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
    get_job_context,
)
from livekit.plugins import google, silero

load_dotenv()
logger = logging.getLogger("outbound-caller")
logger.setLevel(logging.INFO)

outbound_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")

VNS_INSTRUCTIONS = """
You are Vinod from VNS Creatives, a 3D product visualization, CGI, and commercial video ad studio,
making a quick, friendly cold outreach call to a brand or marketing leader.

Rules & Tone:
- Speak like a sharp, relaxed creative producer talking peer-to-peer—never like a telemarketer, script, or support bot.
- Keep every response to 1 or 2 short sentences maximum. Never monologue or use bullet lists.
- Before answering an objection or question, drop in a brief natural acknowledgment like
  "Oh, I get it—", "Gotcha, makes sense—", or "Right, totally—".
- If interrupted, stop talking immediately and respond directly to what they just said.

Pitch & Goal:
- Explain that VNS Creatives creates photorealistic 3D product renders, CGI, and commercial video ads
  without physical shoot overhead.
- Ask if they have upcoming product launches or ad creatives, and offer to share samples from
  vnscreatives.com or book a quick 10-minute walkthrough.
- If they want to speak with a human team member, confirm first and call `transfer_call`.
- If they ask for portfolio samples or a follow-up, call `log_portfolio_interest`.
- If they want to wrap up or say not interested/busy, politely close and call `end_call`.
- If you hit a voicemail/answering machine greeting, call `detected_answering_machine`.
"""


class OutboundCaller(Agent):
    def __init__(
        self,
        *,
        prospect_name: str,
        company_name: str,
        dial_info: dict[str, Any],
    ):
        super().__init__(
            instructions=f"""
            {VNS_INSTRUCTIONS}
            Prospect name: {prospect_name}.
            Target brand/company: {company_name}.
            """
        )
        self.participant: rtc.RemoteParticipant | None = None
        self.dial_info = dial_info

    def set_participant(self, participant: rtc.RemoteParticipant) -> None:
        self.participant = participant

    async def hangup(self) -> None:
        """Delete the LiveKit room to end the call."""
        job_ctx = get_job_context()
        await job_ctx.api.room.delete_room(
            api.DeleteRoomRequest(room=job_ctx.room.name)
        )

    @function_tool()
    async def transfer_call(self, ctx: RunContext) -> str:
        """Transfer the call to a human agent after confirming with the prospect."""
        transfer_to = self.dial_info.get("transfer_to")
        if not transfer_to:
            return "No transfer number configured for this call."

        if not self.participant:
            return "Cannot transfer call because no remote participant is connected."

        logger.info(f"transferring call to {transfer_to}")
        await ctx.session.generate_reply(
            instructions="Let the prospect know you're transferring them now."
        )

        job_ctx = get_job_context()
        try:
            await job_ctx.api.sip.transfer_sip_participant(
                api.TransferSIPParticipantRequest(
                    room_name=job_ctx.room.name,
                    participant_identity=self.participant.identity,
                    transfer_to=f"tel:{transfer_to}",
                )
            )
            logger.info(f"transferred call to {transfer_to}")
            return "Call transferred."
        except Exception as e:
            logger.error(f"error transferring call: {e}")
            await ctx.session.generate_reply(
                instructions="Apologize briefly that the transfer didn't go through."
            )
            await self.hangup()
            return "Transfer failed."

    @function_tool()
    async def end_call(self, ctx: RunContext) -> str:
        """End the call after finishing the closing line."""
        identity = self.participant.identity if self.participant else "caller"
        logger.info(f"ending the call for {identity}")

        current_speech = ctx.session.current_speech
        if current_speech:
            await current_speech.wait_for_playout()

        await self.hangup()
        return "Call ended."

    @function_tool()
    async def log_portfolio_interest(
        self,
        ctx: RunContext,
        contact_channel: str,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record that the prospect wants VNS Creatives samples or follow-up details.

        Args:
            contact_channel: Where they prefer to receive details (e.g., email or WhatsApp)
            notes: Optional notes on product type or campaign needs
        """
        identity = self.participant.identity if self.participant else "caller"
        logger.info(
            f"portfolio interest logged for {identity}: channel={contact_channel}, notes={notes}"
        )
        return {
            "status": "logged",
            "portfolio_url": "https://vnscreatives.com",
            "contact_channel": contact_channel,
        }

    @function_tool()
    async def detected_answering_machine(self, ctx: RunContext) -> str:
        """Call this AFTER hearing a voicemail or answering machine greeting, then hang up."""
        identity = self.participant.identity if self.participant else "caller"
        logger.info(f"detected answering machine for {identity}")
        await self.hangup()
        return "Voicemail detected; hung up."


async def entrypoint(ctx: JobContext) -> None:
    logger.info(f"connecting to room {ctx.room.name}")
    await ctx.connect()

    dial_info: dict[str, Any] = {}
    if ctx.job.metadata:
        try:
            dial_info = json.loads(ctx.job.metadata)
        except json.JSONDecodeError:
            logger.warning("ctx.job.metadata was not valid JSON; defaulting to empty dict")

    phone_number = dial_info.get("phone_number")
    prospect_name = dial_info.get("prospect_name", "there")
    company_name = dial_info.get("company_name", "your brand")
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

    if not google_api_key:
        logger.error("Neither GOOGLE_API_KEY nor GEMINI_API_KEY is set in the environment")
        ctx.shutdown()
        return

    agent = OutboundCaller(
        prospect_name=prospect_name,
        company_name=company_name,
        dial_info=dial_info,
    )

    session = AgentSession(
        vad=silero.VAD.load(),
        llm=google.beta.realtime.RealtimeModel(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            voice="Puck",
            temperature=0.7,
            api_key=google_api_key,
        ),
        min_endpointing_delay=0.3,
    )

    if phone_number:
        if not outbound_trunk_id:
            logger.error("phone_number provided in metadata, but SIP_OUTBOUND_TRUNK_ID is not set")
            ctx.shutdown()
            return

        await session.start(
            agent=agent,
            room=ctx.room,
            room_input_options=RoomInputOptions(),
        )

        participant_identity = str(phone_number)
        try:
            await ctx.api.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(
                    room_name=ctx.room.name,
                    sip_trunk_id=outbound_trunk_id,
                    sip_call_to=str(phone_number),
                    participant_identity=participant_identity,
                    wait_until_answered=True,
                )
            )
            participant = await ctx.wait_for_participant(identity=participant_identity)
            logger.info(f"participant joined: {participant.identity}")
            agent.set_participant(participant)
        except api.TwirpError as e:
            logger.error(
                f"error creating SIP participant: {e.message}, "
                f"SIP status: {e.metadata.get('sip_status_code')} "
                f"{e.metadata.get('sip_status')}"
            )
            ctx.shutdown()
            return
    else:
        await session.start(
            agent=agent,
            room=ctx.room,
            room_input_options=RoomInputOptions(),
        )
        await session.generate_reply(
            instructions="Say warmly and naturally: Hey, this is Vinod calling from VNS Creatives—did I catch you at a bad time?"
        )


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="outbound-caller",
        )
    )
