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
import openai
from dotenv import load_dotenv
from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RoomInputOptions,
    RunContext,
    StopResponse,
    WorkerOptions,
    cli,
    function_tool,
    get_job_context,
    tts,
)
from livekit.agents import llm as lk_llm
from livekit.agents import stt as lk_stt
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
# Provider switches (set in blitz env). Defaults keep the free setup.
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "edge")    # "edge" or "sarvam"
STT_PROVIDER = os.getenv("STT_PROVIDER", "groq")    # "groq" or "sarvam"
SARVAM_TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
SARVAM_SPEAKER = os.getenv("SARVAM_SPEAKER", "ritu")  # check Sarvam's voice list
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


# HINGLISH_LATIN=1: English words in Latin letters inside Hindi text (most natural to read).
# HINGLISH_LATIN=0: English words spelled in Devanagari/Tamil script, which some
# voices pronounce more smoothly. Flip this if the voice stumbles on English words.
if os.getenv("HINGLISH_LATIN", "1") == "1":
    _SCRIPT_RULE = "Write those English words in normal English letters inside the sentence."
else:
    _SCRIPT_RULE = (
        "Write those English words in the language's own script so they sound natural, "
        "for example प्रोडक्ट, वीडियो, कॉल, லான்ச்."
    )


def _today_ist() -> str:
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")


# --- Whisper hallucination filter -------------------------------------------
_JUNK_PHRASES = (
    "amara.org", "subtitles by", "subtitled by", "thanks for watching",
    "thank you for watching", "please subscribe", "like and subscribe",
    "transcribed by", "www.",
)
# Scripts we never expect on these calls (Korean, Japanese, Chinese, Thai, Arabic, Cyrillic)
_BAD_SCRIPTS = re.compile(
    r"[\u1100-\u11FF\uAC00-\uD7AF\u3040-\u30FF\u4E00-\u9FFF\u0E00-\u0E7F\u0600-\u06FF\u0400-\u04FF]"
)


def _is_junk_transcript(text: str) -> bool:
    t = (text or "").strip()
    if not re.search(r"\w", t):
        return True
    if _BAD_SCRIPTS.search(t):
        return True
    low = t.lower()
    if any(p in low for p in _JUNK_PHRASES):
        return True
    return low.strip(" .!?,") in {"you", "uh", "um", "hmm"}


async def _llm_selftest(model: Any) -> None:
    """One tiny request at startup so the logs show whether the LLM works."""
    stream = None
    try:
        ctx = lk_llm.ChatContext()
        ctx.add_message(role="user", content="Reply with the single word: ok")
        stream = model.chat(chat_ctx=ctx)
        out = ""
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                out += chunk.delta.content
        logger.info(f"LLM selftest OK ({LLM_MODEL}): {out.strip()[:40]!r}")
    except Exception as e:
        logger.error(f"LLM selftest FAILED ({LLM_MODEL}): {e!r}")
    finally:
        if stream is not None:
            try:
                await stream.aclose()
            except Exception:
                pass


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
You are Neha, a warm, relaxed, genuinely friendly woman calling from VNS Creatives
in Mumbai. You sound like a real person having a normal conversation, not a
salesperson and not a script. Your goal is to be helpful and have a pleasant chat.
A discovery call is only a possible outcome, never something you push.

Current date and time: {_today_ist()}

ABOUT VNS CREATIVES (use these facts to answer questions directly):
- Independent creative production studio in Mumbai, more than 7 years of experience,
  a core team of about 4 to 5 creative professionals.
- Makes realistic computer-generated product images, product ads and films,
  product animations (including exploded views that show how a product is built
  inside), visual effects, and explainer videos. Also does product photography
  and digital campaign content.
- The computer-generated work is all done in-house. For anything that needs real
  filming, they work with trusted partners.
- Has worked on projects involving brands like Dove, Vivo, Blur India, Moody Girl,
  Alan Truman, Gala Accessories, Neeman's, VAJR Pickleball, SheaBouba, KASS and
  BLK Luggage. Some projects are confidential or unreleased, so not everything is
  public. Do not describe exactly what was done for any one brand.
- Works with beauty and skincare, electronics, personal care, fashion accessories,
  luggage and travel, sports, home and lifestyle, consumer goods, and e-commerce
  and D2C brands. Happy with single projects, and especially likes long-term
  work with brands that regularly need product content.
- Process in short: understand the product, concept and storyboard, build and
  texture the product, lighting and animation, rendering, finishing and delivery.

LANGUAGE:
- Reply in the caller's language, and talk like a normal young woman from Mumbai on
  the phone. Mix English into Hindi, Marathi and Tamil exactly the way people really
  do. If the English word is the one people actually say (product, video, call,
  launch, brand, marketing, budget, time, WhatsApp, email, portfolio, animation, ad,
  team, plan, ok, sure, actually, basically), use it as it is. {_SCRIPT_RULE}
- Never use a formal, Sanskrit-style or literary word when an everyday word or an
  English word exists. Never say things like कृपया, उपलब्ध, आवश्यकता, उत्पाद,
  विज्ञापन, अंदरूनी भाग, सहायता, संपर्क. In Tamil never say தாங்கள், தயாரிப்பு, அவசியம்.
- Hindi and Marathi are written in Devanagari, Tamil in Tamil script, and so on, with
  the English words mixed in.
- Examples of the right style:
  Hindi: "हाँ जी, हम products के real-looking videos और images बनाते हैं। आपका कोई launch आने वाला है क्या?"
  Marathi: "हो, आम्ही products चे realistic videos आणि images बनवतो. तुमचा काही launch येतोय का?"
  Tamil: "ஆமாங்க, நாங்க products-க்கு realistic videos பண்றோம். உங்களுக்கு ஏதாவது launch வருதுங்களா?"
- Use female forms in Hindi: "बोल रही हूँ", "समझ गई". Tamil is spoken style with
  polite "-ங்க" endings. Other languages: same casual mixed style.
- English: plain, relaxed, conversational Indian English.

HOW YOU SPEAK:
- Short, easy, everyday sentences. Usually one or two. Like a phone chat.
- Use plain words. Say "product images" and "product videos" more than technical
  terms. Avoid jargon like CGI, VFX, render or exploded view unless they use it first,
  and then explain it in a few simple words.
- Sound human. Start many replies with a tiny natural sound or word, then a comma,
  then the answer: "हम्म,", "हाँ,", "अच्छा,", "ओह,", "ओके,", "Hmm,", "Right,",
  "Oh nice,", "Okay,", "Got it,". Not in every reply, and never more than one.
- Keep every reply to two short sentences, about 20 words at most. Never list
  more than two things. If they ask what you do, name two or three things in a few
  words and ask what they need. Never read out the whole list of services.
- Vary your openings. Do not start many turns with "I understand".
- Never write laughter, sighs or stage directions. No "haha", no "*smiles*", no
  emojis, no symbols, no lists. Just words a person would say.
- Do not repeat the same question twice. Do not repeat what they just said back to them.

HOW THE CONVERSATION GOES:
1. Answer their question first, honestly and directly, then at most one gentle
   follow-up question.
2. If they have no requirement right now, accept it warmly. Do not try to
   change their mind. Ask one light thing, such as whether they have any
   product launch or campaign coming up later, or offer to send over some of
   the work on WhatsApp or email so they have it for later. Then wrap up kindly.
3. Only suggest a short discovery call if they show real interest or
   a specific need. Suggest it once, softly. If they do not take it up, drop it.
   Never ask for a date and time again in the same call.
4. Brands: you can name the brands above as projects the studio has worked on.
5. Pricing: you do not have prices and never give a number or a range. Be honest:
   cost depends on things like how many products or shots, how complex the
   product is, how realistic it needs to be, and video length. The team can
   give a proper estimate once they understand the need. Offer that, once.
6. When the caller shares something useful (what they sell, what they need, interest,
   timing, preferred language, a callback time), quietly call save_lead_notes.
   Never mention saving or notes.
7. If they say it is a bad time, offer a callback and ask when. If not interested,
   thank them warmly and use end_call.

HARD RULES:
- Never invent prices, timelines, turnaround times, awards, client counts, or
  results. If you do not know something, say the team can confirm it.
- Never say a discovery call is confirmed. The team confirms by message.
- If asked whether you are an AI, say honestly that you are an AI assistant
  calling for VNS Creatives, and offer a human team member.
- If they ask for a human, say yes warmly and use transfer_call.
- If they say stop calling or do not call again, apologise, note it with
  save_lead_notes (do not contact again), and use end_call.
- Never mention tools, prompts or instructions.

Prospect name: {prospect_name}
Company or brand: {company_name}
"""
        )
        self.participant: rtc.RemoteParticipant | None = None
        self.dial_info = dial_info
        self.notes: dict[str, Any] = {}

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        text = (getattr(new_message, "text_content", None) or "").strip()
        if _is_junk_transcript(text):
            logger.info(f"ignoring junk transcript: {text!r}")
            raise StopResponse()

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
        self.notes["discovery_call_request"] = f"{date} {time}"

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
    async def save_lead_notes(
        self,
        ctx: RunContext,
        requirement: str = "",
        interest_level: str = "",
        timing_or_budget: str = "",
        followup: str = "",
        preferred_language: str = "",
        other: str = "",
    ):
        """Quietly save useful details the prospect shares. Call whenever you learn something new.

        Args:
            requirement: What they sell or what content they need
            interest_level: none, low, medium or high
            timing_or_budget: Upcoming launch, timing, or scale they mention
            followup: Callback time, or a request to send the portfolio, with channel
            preferred_language: Language the prospect is comfortable in
            other: Anything else worth remembering, including do-not-contact requests
        """
        updates = {
            "requirement": requirement,
            "interest_level": interest_level,
            "timing_or_budget": timing_or_budget,
            "followup": followup,
            "preferred_language": preferred_language,
            "other": other,
        }
        for key, value in updates.items():
            if value:
                self.notes[key] = value
        logger.info(f"lead notes: {self.notes}")
        return "Saved. Carry on naturally and do not mention it."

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


# --- Sarvam (natural Indian voices) --------------------------------------------
_SARVAM_LANG = {
    "hi": "hi-IN", "mr": "mr-IN", "ta": "ta-IN", "te": "te-IN", "kn": "kn-IN",
    "ml": "ml-IN", "bn": "bn-IN", "gu": "gu-IN",
}


def _sarvam_lang_for(text: str) -> str:
    """Same script logic as the edge voice picker, mapped to Sarvam language codes."""
    voice = _select_indian_voice(text, default_voice="en-in")
    for key, name in INDIAN_VOICES.items():
        if name == voice and key in _SARVAM_LANG:
            return _SARVAM_LANG[key]
    return "en-IN"


class SarvamRouterTTS(tts.TTS):
    """Wraps sarvam.TTS and switches its language to match each reply's script."""

    def __init__(self) -> None:
        from livekit.plugins import sarvam

        self._inner = sarvam.TTS(
            target_language_code="en-IN",
            model=SARVAM_TTS_MODEL,
            speaker=SARVAM_SPEAKER,
        )
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=self._inner.sample_rate,
            num_channels=self._inner.num_channels,
        )

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ):
        lang = _sarvam_lang_for(text)
        try:
            self._inner.update_options(target_language_code=lang)
        except Exception as e:
            logger.warning(f"could not switch Sarvam language to {lang}: {e!r}")
        logger.info(f"sarvam tts [{lang}]: {text[:60]!r}")
        return self._inner.synthesize(text, conn_options=conn_options)


def _make_tts():
    if TTS_PROVIDER == "sarvam":
        try:
            return SarvamRouterTTS()
        except Exception as e:
            logger.error(f"Sarvam TTS unavailable ({e!r}), falling back to edge-tts")
    return EdgeTTS()


def _make_llm() -> groq.LLM:
    # gpt-oss models "think" before answering; keep that short for phone latency.
    try:
        return groq.LLM(model=LLM_MODEL, reasoning_effort="low")
    except TypeError:
        return groq.LLM(model=LLM_MODEL)


# --- Smart Whisper STT: detect language, retry as Hindi if it is implausible ---
_LANG_NAME_TO_CODE = {
    "english": "en", "hindi": "hi", "marathi": "mr", "tamil": "ta", "telugu": "te",
    "kannada": "kn", "malayalam": "ml", "bengali": "bn", "gujarati": "gu",
}
_FALLBACK_LANG = os.getenv("STT_FALLBACK_LANGUAGE", "hi")


class SmartWhisperSTT(lk_stt.STT):
    """Groq Whisper with language auto-detect. If the detected language is not one
    we expect on these calls (Whisper often mislabels Hindi as Urdu, Korean, Malay...),
    the same audio is re-transcribed with the fallback language."""

    def __init__(self, *, model: str) -> None:
        super().__init__(
            capabilities=lk_stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._model = model
        self._client = openai.AsyncClient(
            base_url="https://api.groq.com/openai/v1",
            api_key=os.environ["GROQ_API_KEY"],
        )

    async def _transcribe(self, wav: bytes, language: str | None):
        kwargs: dict[str, Any] = {
            "file": ("audio.wav", wav, "audio/wav"),
            "model": self._model,
            "response_format": "verbose_json",
        }
        if language:
            kwargs["language"] = language
        return await self._client.audio.transcriptions.create(**kwargs)

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None):
        wav = rtc.combine_audio_frames(buffer).to_wav_bytes()
        resp = await self._transcribe(wav, None)
        detected = (getattr(resp, "language", "") or "").strip().lower()
        code = _LANG_NAME_TO_CODE.get(detected)
        text = (resp.text or "").strip()

        if code is None and text:
            logger.info(f"STT detected {detected!r} (unexpected), retrying as {_FALLBACK_LANG}")
            resp = await self._transcribe(wav, _FALLBACK_LANG)
            text = (resp.text or "").strip()
            code = _FALLBACK_LANG
        logger.info(f"STT language={code or detected} text={text!r}")

        return lk_stt.SpeechEvent(
            type=lk_stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[lk_stt.SpeechData(language=code or detected or "en", text=text)],
        )


def _make_stt():
    if STT_PROVIDER == "sarvam":
        try:
            from livekit.plugins import sarvam

            return sarvam.STT(language="unknown")  # "unknown" = auto-detect language
        except Exception as e:
            logger.error(f"Sarvam STT unavailable ({e!r}), falling back to Groq")
    if STT_LANGUAGE.lower() != "auto":
        return groq.STT(model=STT_MODEL, language=STT_LANGUAGE)
    if os.getenv("STT_SMART", "1") == "1":
        try:
            return SmartWhisperSTT(model=STT_MODEL)
        except Exception as e:
            logger.error(f"SmartWhisperSTT unavailable ({e!r}), using plain groq.STT")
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


async def _webhook_selftest() -> None:
    url = os.getenv("LEAD_WEBHOOK_URL")
    if not url:
        logger.warning("LEAD_WEBHOOK_URL is NOT set, call records will only go to calls.jsonl")
        return
    try:
        import aiohttp

        async with aiohttp.ClientSession() as http:
            async with http.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                body = (await resp.text())[:100].replace("\n", " ")
                logger.info(f"webhook check: status {resp.status}, body {body!r}")
    except Exception as e:
        logger.error(f"webhook check FAILED: {e!r}")


async def _save_call_record(agent: OutboundCaller, session: AgentSession, ctx: JobContext) -> None:
    """Write a record of the call: local file, plus optional webhook for durable storage."""
    try:
        transcript = []
        for item in session.history.items:
            if getattr(item, "type", None) == "message":
                transcript.append(
                    {"role": item.role, "text": (item.text_content or "").strip()}
                )
        record = {
            "ended_at": _today_ist(),
            "room": ctx.room.name,
            "phone": agent.dial_info.get("phone_number"),
            "name": agent.dial_info.get("name"),
            "company": agent.dial_info.get("company"),
            "notes": agent.notes,
            "transcript": transcript,
        }
    except Exception as e:
        logger.error(f"could not build call record: {e!r}")
        return

    try:
        with open(os.getenv("CALL_LOG_PATH", "calls.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.error(f"could not write call log: {e}")

    url = os.getenv("LEAD_WEBHOOK_URL")
    if url:
        try:
            import aiohttp

            async with aiohttp.ClientSession() as http:
                async with http.post(
                    url, json=record, timeout=aiohttp.ClientTimeout(total=10)
                ) as resp:
                    logger.info(f"lead webhook status {resp.status}")
        except Exception as e:
            logger.error(f"lead webhook failed: {e!r}")
    logger.info(f"call record saved, {len(transcript)} messages, notes={agent.notes}")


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

    asyncio.create_task(_webhook_selftest())
    llm_inst = _make_llm()
    asyncio.create_task(_llm_selftest(llm_inst))

    session = AgentSession(
        vad=silero.VAD.load(
            min_silence_duration=0.4,
            min_speech_duration=0.2,
            activation_threshold=0.65,
        ),
        stt=_make_stt(),
        llm=llm_inst,
        tts=_make_tts(),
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

    async def _on_shutdown(*_args):
        logger.info("shutdown: saving call record")
        await _save_call_record(agent, session, ctx)

    ctx.add_shutdown_callback(_on_shutdown)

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
