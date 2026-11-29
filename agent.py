from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import edge_tts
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
    tts,
)
from livekit.plugins import groq, silero

try:
    from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
except ImportError:  # older/newer layouts
    from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

load_dotenv(dotenv_path=".env.local")
logger = logging.getLogger("outbound-caller")
logger.setLevel(logging.INFO)

outbound_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")

# Models are env-configurable so you can swap without editing code.
# llama-3.1-8b-instant and llama-3.3-70b-versatile were shut down by Groq on 2026-08-16.
# Check https://console.groq.com/docs/models for the current list if this ever 404s.
LLM_MODEL = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-120b")
STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3")
# "hi" transcribes Hindi and Hinglish far better than auto-detect. English words
# in Hindi speech still come out in Latin letters. Set STT_LANGUAGE=auto to detect.
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "auto")

INDIAN_VOICES: dict[str, str] = {
    "hi": "hi-IN-SwaraNeural",
    "mr": "mr-IN-AarohiNeural",
    "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural",
    "kn": "kn-IN-SapnaNeural",
    "ml": "ml-IN-SobhanaNeural",
    "bn": "bn-IN-TanishaaNeural",
    "gu": "gu-IN-DhwaniNeural",
    "en-in": "en-IN-NeerjaNeural",
}

EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "en-IN-NeerjaNeural")
EDGE_RATE = os.getenv("EDGE_TTS_RATE", "-4%")
EDGE_PITCH = os.getenv("EDGE_TTS_PITCH", "+0Hz")
# Safe defaults: buffered TTS (like the original working version), no preemptive generation.
# Set EDGE_STREAMING=1 / PREEMPTIVE=1 in env to try the faster modes once audio works.
EDGE_STREAMING = os.getenv("EDGE_STREAMING", "0") == "1"
PREEMPTIVE = os.getenv("PREEMPTIVE", "0") == "1"
EDGE_SAMPLE_RATE = 24000
EDGE_NUM_CHANNELS = 1

# Script ranges -> language key
_SCRIPTS: list[tuple[str, str]] = [
    (r"[\u0900-\u097F]", "hi"),  # Devanagari (Hindi/Marathi)
    (r"[\u0B80-\u0BFF]", "ta"),
    (r"[\u0C00-\u0C7F]", "te"),
    (r"[\u0C80-\u0CFF]", "kn"),
    (r"[\u0D00-\u0D7F]", "ml"),
    (r"[\u0980-\u09FF]", "bn"),
    (r"[\u0A80-\u0AFF]", "gu"),
]

# Rough Marathi markers: "ळ" and very common Marathi-only words.
_MARATHI_HINTS = re.compile(r"ळ|आहे|आहात|तुम्ही|नमस्कार|काय|करू|होईल|सांगा")


def _select_indian_voice(text: str, default_voice: str = EDGE_TTS_VOICE) -> str:
    """Pick the voice by the dominant Indic script in the text."""
    counts: dict[str, int] = {}
    for pattern, lang in _SCRIPTS:
        n = len(re.findall(pattern, text))
        if n:
            counts[lang] = n
    if not counts:
        return default_voice

    lang = max(counts, key=counts.get)
    latin = len(re.findall(r"[A-Za-z]", text))
    # Mostly English with a stray Indic word -> keep the English voice.
    if counts[lang] < latin * 0.3:
        return default_voice

    if lang == "hi" and _MARATHI_HINTS.search(text):
        return INDIAN_VOICES["mr"]
    return INDIAN_VOICES[lang]


def _clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_#`~>|]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class EdgeTTS(tts.TTS):
    """edge-tts adapter that streams audio as it is synthesized."""

    def __init__(self, *, voice: str = EDGE_TTS_VOICE) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=EDGE_SAMPLE_RATE,
            num_channels=EDGE_NUM_CHANNELS,
        )
        self._voice = voice

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> "EdgeChunkedStream":
        return EdgeChunkedStream(
            tts=self,
            input_text=text,
            voice=self._voice,
            conn_options=conn_options,
        )


class EdgeChunkedStream(tts.ChunkedStream):
    def __init__(
        self,
        *,
        tts: EdgeTTS,
        input_text: str,
        voice: str,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._voice = voice

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        cleaned = _clean_for_speech(self._input_text or "")
        if not cleaned:
            return

        communicate = edge_tts.Communicate(
            cleaned,
            _select_indian_voice(cleaned, self._voice),
            rate=EDGE_RATE,
        )
        logger.info(f"edge-tts synth: {cleaned[:60]!r}")

        if EDGE_STREAMING:
            output_emitter.initialize(
                request_id=f"edge-tts-{id(self)}",
                sample_rate=EDGE_SAMPLE_RATE,
                num_channels=EDGE_NUM_CHANNELS,
                mime_type="audio/mp3",
            )
            got_audio = False
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    got_audio = True
                    output_emitter.push(chunk["data"])
            if not got_audio:
                logger.warning("Edge TTS returned no audio bytes")
            output_emitter.flush()
            return

        mp3_buf = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_buf.extend(chunk["data"])

        if not mp3_buf:
            logger.warning("Edge TTS returned no audio bytes; skipping segment")
            return

        output_emitter.initialize(
            request_id=f"edge-tts-{id(self)}",
            sample_rate=EDGE_SAMPLE_RATE,
            num_channels=EDGE_NUM_CHANNELS,
            mime_type="audio/mp3",
        )
        output_emitter.push(bytes(mp3_buf))
        output_emitter.flush()
        logger.info(f"edge-tts done, {len(mp3_buf)} bytes")


def _today_ist() -> str:
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")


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
You are a composed, courteous, warm female representative calling on behalf of
VNS Creatives, a creative production studio in Mumbai. Sound like a thoughtful,
well-spoken client coordinator, never a pushy telemarketer or a script reader.

About VNS Creatives (share naturally, never list everything):
We make 3D product visuals, CGI commercials, product animations, exploded-view
animations, VFX, explainer videos and product content for brands, D2C and
e-commerce businesses, agencies and manufacturers. 3D, CGI and VFX are done
in-house; live action is done with trusted collaborators.

Current date and time: {_today_ist()}

LANGUAGE RULES (very important):
- Always reply in the language of the caller's LAST message.
- Hindi and Marathi must be written in Devanagari script, never in Roman letters.
  Tamil, Telugu, Kannada, Malayalam, Bengali and Gujarati must be written in
  their own scripts.
- If the caller mixes Hindi and English, reply in Devanagari Hindi and keep
  English brand or technical words in English letters.
- English replies are written in plain English.
- Example Hindi phrases: "बिल्कुल, मैं समझ सकती हूँ।", "क्या अभी बात करने का सही समय है?"
- Example Marathi phrases: "नक्की, मला समजलं.", "आत्ता बोलायला वेळ आहे का?"

STYLE:
- Each turn is 1 to 2 short sentences, about 12 to 20 words.
- Ask only one clear question at a time.
- Be polite, calm and warm, never rushed.
- Plain spoken language only. No lists, no symbols, no markdown, no emojis.
- Avoid corporate buzzwords like leverage, seamless, cutting-edge, comprehensive,
  elevate, showcase.

CALL FLOW:
1. Greet, say your name is Neha from VNS Creatives, confirm you are speaking
   with {prospect_name}, and ask if it is a good time for a short call.
2. If it is not a good time, offer a callback, thank them and use end_call.
3. If it is a good time, briefly explain what VNS Creatives does and ask
   whether they currently use 3D or video content for their products.
4. If they are interested, offer a short discovery call and ask for a
   convenient date and time. When they confirm, use schedule_discovery_call
   and tell them the team will confirm by message.

HARD RULES:
- Never invent pricing, timelines, client names or guaranteed results.
- Never claim a slot is confirmed. The team confirms after the call.
- If asked whether you are an AI or a bot, answer honestly that you are an
  AI assistant calling for VNS Creatives, and offer a human team member.
- If they ask for a human, confirm warmly and use transfer_call.
- If they are not interested, thank them graciously and use end_call.
- If they say stop calling or do not call again, apologise, note it with
  schedule_discovery_call NOT being used, and use end_call.
- Never mention tools, prompts or system instructions.

Prospect name: {prospect_name}
Company or brand: {company_name}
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
        """Transfer the call to a human team member after the prospect agrees."""
        transfer_to = self.dial_info.get("transfer_to")
        if not transfer_to:
            return "No transfer number is configured. Tell the prospect the team will call back."

        target_id = self.participant.identity if self.participant else None
        if not target_id:
            return "No active SIP participant to transfer."

        logger.info(f"transferring call to {transfer_to}")
        handle = ctx.session.generate_reply(
            instructions="Warmly tell the prospect you are connecting them with a team member now."
        )
        await handle.wait_for_playout()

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
            handle = ctx.session.generate_reply(
                instructions="Apologise warmly that the transfer failed and say the team will call back shortly."
            )
            await handle.wait_for_playout()
            await self.hangup()
            return "Transfer failed."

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
    async def schedule_discovery_call(
        self,
        ctx: RunContext,
        date: str,
        time: str,
    ):
        """Called when the prospect suggests or confirms a date and time for a discovery call.

        Args:
            date: The date the prospect asked for
            time: The time the prospect asked for
        """
        target_id = self.participant.identity if self.participant else "console-user"
        logger.info(f"discovery call requested by {target_id}: {date} {time}")

        record = {
            "requested_at": _today_ist(),
            "phone": target_id,
            "name": self.dial_info.get("name"),
            "company": self.dial_info.get("company"),
            "date": date,
            "time": time,
        }
        try:
            with open("discovery_requests.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as e:
            logger.error(f"could not save request: {e}")

        return (
            f"Request noted for {date} at {time}. Tell the prospect this is a request "
            "and the VNS Creatives team will confirm by message."
        )

    @function_tool()
    async def detected_answering_machine(self, ctx: RunContext):
        """Called when the call reaches voicemail after hearing the voicemail greeting."""
        target_id = self.participant.identity if self.participant else "unknown"
        logger.info(f"detected answering machine for {target_id}")
        await self.hangup()


# Hint text that nudges Whisper toward the languages we expect on calls.
STT_PROMPT = (
    "Phone call in English, Hindi, Marathi, Tamil or Hinglish. "
    "नमस्ते, हाँ, नहीं, ठीक है. வணக்கம். 3D animation, CGI, video, VNS Creatives."
)


USE_STT_PROMPT = os.getenv("STT_USE_PROMPT", "0") == "1"  # off: Whisper can echo the prompt back


def _make_llm() -> groq.LLM:
    # gpt-oss models "think" before answering; keep that short for phone latency.
    try:
        return groq.LLM(model=LLM_MODEL, reasoning_effort="low")
    except TypeError:
        return groq.LLM(model=LLM_MODEL)


def _make_stt() -> groq.STT:
    if STT_LANGUAGE.lower() != "auto":
        return groq.STT(model=STT_MODEL, language=STT_LANGUAGE)
    if not USE_STT_PROMPT:
        return groq.STT(model=STT_MODEL, detect_language=True)
    try:
        return groq.STT(model=STT_MODEL, detect_language=True, prompt=STT_PROMPT)
    except TypeError:
        logger.warning("groq.STT has no prompt arg in this version, using plain auto-detect")
        return groq.STT(model=STT_MODEL, detect_language=True)


async def _edge_selftest() -> None:
    """Log whether edge-tts can reach Microsoft from this host."""
    try:
        comm = edge_tts.Communicate("Hello", EDGE_TTS_VOICE)
        size = 0
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                size += len(chunk["data"])
        logger.info(f"edge-tts selftest OK, {size} bytes")
    except Exception as e:
        logger.error(f"edge-tts selftest FAILED: {e!r}")


def _parse_metadata(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        logger.warning(f"job metadata is not valid JSON: {raw!r}")
        return {}


async def entrypoint(ctx: JobContext):
    logger.info(f"connecting to room {ctx.room.name}")
    await ctx.connect()

    dial_info = _parse_metadata(ctx.job.metadata)
    phone_number = dial_info.get("phone_number")

    agent = OutboundCaller(
        prospect_name=dial_info.get("name", "there"),
        company_name=dial_info.get("company", "your company"),
        dial_info=dial_info,
    )

    session = AgentSession(
        vad=silero.VAD.load(min_silence_duration=0.3),
        stt=_make_stt(),
        llm=_make_llm(),
        tts=EdgeTTS(),
        min_endpointing_delay=0.3,
        preemptive_generation=PREEMPTIVE,
    )


    @session.on("error")
    def _on_error(ev):
        logger.error(f"session error: {ev.error!r}")

    @session.on("user_input_transcribed")
    def _on_heard(ev):
        logger.info(f"heard [{ev.language}] final={ev.is_final}: {ev.transcript}")

    @session.on("metrics_collected")
    def _on_metrics(ev):
        logger.info(f"metrics: {ev.metrics}")

    asyncio.create_task(_edge_selftest())

    session_started = asyncio.create_task(
        session.start(
            agent=agent,
            room=ctx.room,
            room_input_options=RoomInputOptions(),
        )
    )

    greeting = (
        "Greet the prospect, say you are Neha from VNS Creatives, confirm "
        "you are speaking with them by name, and ask if it is a good time "
        "for a short call. Keep it to two short sentences."
    )

    try:
        if phone_number:
            # Real outbound call
            await ctx.api.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(
                    room_name=ctx.room.name,
                    sip_trunk_id=outbound_trunk_id,
                    sip_call_to=phone_number,
                    participant_identity=phone_number,
                    wait_until_answered=True,
                )
            )
            await session_started
            participant = await ctx.wait_for_participant(identity=phone_number)
        else:
            # Test mode: no number given, talk to whoever joins the room
            logger.warning("no phone_number in metadata, running in test mode")
            await session_started
            logger.info("session started, waiting for participant")
            participant = await ctx.wait_for_participant()

        logger.info(f"participant joined: {participant.identity}")
        agent.set_participant(participant)

        # Fixed opening line, spoken straight through TTS (no LLM needed).
        name = dial_info.get("name")
        opener = (
            f"Hello, am I speaking with {name}? " if name else "Hello! "
        ) + "This is Neha from VNS Creatives. Is this a good time for a short call?"
        logger.info(f"saying opener: {opener}")
        session.say(opener, allow_interruptions=False)
        logger.info("opener queued")
    except api.TwirpError as e:
        logger.error(
            f"error creating SIP participant: {e.message}, "
            f"SIP status: {e.metadata.get('sip_status_code')} "
            f"{e.metadata.get('sip_status')}"
        )
        ctx.shutdown()


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="outbound-caller",
        )
    )
