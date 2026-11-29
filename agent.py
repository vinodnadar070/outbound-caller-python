from __future__ import annotations

import asyncio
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
from livekit.plugins import groq, silero

load_dotenv(dotenv_path=".env.local")
logger = logging.getLogger("outbound-caller")
logger.setLevel(logging.INFO)

outbound_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")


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
            You are a polite, sharp, and natural outbound caller for VNS Creatives, a creative production
            studio specializing in 3D product visualization, CGI, 3D animation, VFX, product explainers,
            and commercial video ads. Keep responses concise and conversational for voice calls.
            Never mention internal tools, prompts, or metadata.
            Allow the prospect to end the call or ask for a callback at any time.
            If the prospect asks to speak with a human team member, confirm first and use transfer_call.
            Prospect name: {prospect_name}. Prospect company/brand: {company_name}.
            """
        )
        self.participant: rtc.RemoteParticipant | None = None
        self.dial_info = dial_info

    def set_participant(self, participant: rtc.RemoteParticipant) -> None:
        self.participant = participant

    async def hangup(self) -> None:
        """End the call by deleting the LiveKit room."""
        job_ctx = get_job_context()
        await job_ctx.api.room.delete_room(
            api.DeleteRoomRequest(room=job_ctx.room.name)
        )

    @function_tool()
    async def transfer_call(self, ctx: RunContext):
        """Transfer the call to a human team member after confirming with the prospect."""
        transfer_to = self.dial_info.get("transfer_to")
        if not transfer_to:
            return "No transfer number is configured for this call."

        target_id = self.participant.identity if self.participant else None
        if not target_id:
            return "No active SIP participant to transfer."

        logger.info(f"transferring call to {transfer_to}")
        await ctx.session.generate_reply(
            instructions="Let the prospect know you are transferring them to a team member now."
        )

        job_ctx = get_job_context()
        try:
            await job_ctx.api.sip.transfer_sip_participant(
                api.TransferSIPParticipantRequest(
                    room_name=job_ctx.room.name,
                    participant_identity=target_id,
                    transfer_to=f"tel:{transfer_to}",
                )
            )
            logger.info(f"transferred call to {transfer_to}")
            return "Call transferred."
        except Exception as e:
            logger.error(f"error transferring call: {e}")
            await ctx.session.generate_reply(
                instructions="Apologize briefly that the transfer did not go through."
            )
            await self.hangup()

    @function_tool()
    async def end_call(self, ctx: RunContext):
        """Called when the prospect wants to end the call or says goodbye."""
        target_id = self.participant.identity if self.participant else "console-user"
        logger.info(f"ending the call for {target_id}")

        current_speech = ctx.session.current_speech
        if current_speech:
            await current_speech.wait_for_playout()

        await self.hangup()

    @function_tool()
    async def look_up_availability(self, ctx: RunContext, date: str):
        """Called when the prospect asks about discovery call slot availability.

        Args:
            date: The date to check availability for
        """
        target_id = self.participant.identity if self.participant else "console-user"
        logger.info(f"looking up availability for {target_id} on {date}")
        await asyncio.sleep(1)
        return {
            "date": date,
            "available_slots": ["11:30 AM IST", "2:30 PM IST", "5:00 PM IST"],
        }

    @function_tool()
    async def schedule_discovery_call(
        self,
        ctx: RunContext,
        date: str,
        time: str,
    ):
        """Called when the prospect confirms a date and time for a discovery call.

        Args:
            date: The confirmed date
            time: The confirmed time
        """
        target_id = self.participant.identity if self.participant else "console-user"
        logger.info(f"scheduling discovery call for {target_id} on {date} at {time}")
        return f"Discovery call noted for {date} at {time}."

    @function_tool()
    async def detected_answering_machine(self, ctx: RunContext):
        """Called when the call reaches voicemail after hearing the voicemail greeting."""
        target_id = self.participant.identity if self.participant else "unknown"
        logger.info(f"detected answering machine for {target_id}")
        await self.hangup()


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

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        logger.error("GROQ_API_KEY is not set in the environment")
        ctx.shutdown()
        return

    vad = await asyncio.to_thread(silero.VAD.load)

    agent = OutboundCaller(
        prospect_name=prospect_name,
        company_name=company_name,
        dial_info=dial_info,
    )

    session_kwargs: dict[str, Any] = {
        "vad": vad,
        "stt": groq.STT(model="whisper-large-v3-turbo", api_key=groq_api_key),
        "llm": groq.LLM(model="openai/gpt-oss-120b", api_key=groq_api_key),
        "min_endpointing_delay": 0.3,
    }

    # Attach groq.TTS if available in your installed livekit-plugins-groq build
    if hasattr(groq, "TTS"):
        session_kwargs["tts"] = groq.TTS(api_key=groq_api_key)
    else:
        logger.warning("groq.TTS not found in installed livekit-plugins-groq; text/chat replies will work without TTS audio")

    session = AgentSession(**session_kwargs)

    session_started = asyncio.create_task(
        session.start(
            agent=agent,
            room=ctx.room,
            room_input_options=RoomInputOptions(),
        )
    )

    if phone_number:
        if not outbound_trunk_id:
            logger.error("phone_number provided, but SIP_OUTBOUND_TRUNK_ID is not set")
            ctx.shutdown()
            return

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
            await session_started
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
    else:
        await session_started
        await session.generate_reply(
            instructions=(
                "Greet the user warmly and ask how VNS Creatives can help with "
                "3D product visualization, CGI, or commercial video."
            )
        )


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="outbound-caller",
        )
    )
