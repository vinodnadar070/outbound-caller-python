from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
import unicodedata
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp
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

import db

try:
    from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
except ImportError:  # older/newer layouts
    from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

load_dotenv(dotenv_path=".env.local")
logger = logging.getLogger("outbound-caller")
logger.setLevel(logging.INFO)

outbound_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")

# Models are env-configurable so you can swap without editing code.
# Check https://console.groq.com/docs/models for the current list if this ever 404s.
LLM_MODEL = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-120b")
# If LLM_MODEL hits a rate limit or errors, these are tried next (comma separated).
# Groq quotas are per model, so each fallback has its own daily budget.
# Groq retires models: check the model list at console.groq.com/playground if a name stops working.
LLM_FALLBACKS = [
    m.strip()
    for m in os.getenv("GROQ_LLM_FALLBACKS", "openai/gpt-oss-20b").split(",")
    if m.strip() and m.strip() != LLM_MODEL
]
STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3")
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "auto")  # "auto" = detect every utterance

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
    # Edge TTS has no Punjabi / Odia voices: use Sarvam for those.
}

EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "en-IN-NeerjaNeural")
EDGE_RATE = os.getenv("EDGE_TTS_RATE", "-4%")
EDGE_PITCH = os.getenv("EDGE_TTS_PITCH", "+0Hz")
EDGE_STREAMING = os.getenv("EDGE_STREAMING", "0") == "1"
PREEMPTIVE = os.getenv("PREEMPTIVE", "0") == "1"
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "edge")  # "edge", "sarvam" or "fish"
STT_PROVIDER = os.getenv("STT_PROVIDER", "groq")  # "groq" or "sarvam"
SARVAM_TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
SARVAM_SPEAKER = os.getenv("SARVAM_SPEAKER", "ritu")
FISH_TTS_MODEL = os.getenv("FISH_TTS_MODEL", "s2.1-pro-free")
FISH_VOICE_ID = os.getenv("FISH_VOICE_ID", "")
FISH_LATENCY = os.getenv("FISH_LATENCY", "balanced")  # check Fish docs for current values
FISH_SPEED = float(os.getenv("FISH_SPEED", "1.1"))  # 1.0 = normal, 1.1-1.2 = a little faster
EDGE_SAMPLE_RATE = 24000
EDGE_NUM_CHANNELS = 1
TTS_CACHE_MAX_CHARS = 300

# --- Language tables ---------------------------------------------------------
# code -> (language name, script name)
LANG_NAMES: dict[str, tuple[str, str]] = {
    "en": ("English", "English"),
    "hi": ("Hindi", "Devanagari"),
    "mr": ("Marathi", "Devanagari"),
    "ta": ("Tamil", "Tamil script"),
    "te": ("Telugu", "Telugu script"),
    "kn": ("Kannada", "Kannada script"),
    "ml": ("Malayalam", "Malayalam script"),
    "bn": ("Bengali", "Bengali script"),
    "gu": ("Gujarati", "Gujarati script"),
    "pa": ("Punjabi", "Gurmukhi script"),
    "od": ("Odia", "Odia script"),
}

_LANG_NAME_TO_CODE = {
    "english": "en", "hindi": "hi", "marathi": "mr", "tamil": "ta", "telugu": "te",
    "kannada": "kn", "malayalam": "ml", "bengali": "bn", "gujarati": "gu",
    "punjabi": "pa", "odia": "od", "oriya": "od",
}
_FALLBACK_LANG = os.getenv("STT_FALLBACK_LANGUAGE", "hi")

# Script ranges -> language key
_SCRIPTS: list[tuple[str, str]] = [
    (r"[\u0900-\u097F]", "hi"),  # Devanagari (Hindi/Marathi)
    (r"[\u0B80-\u0BFF]", "ta"),
    (r"[\u0C00-\u0C7F]", "te"),
    (r"[\u0C80-\u0CFF]", "kn"),
    (r"[\u0D00-\u0D7F]", "ml"),
    (r"[\u0980-\u09FF]", "bn"),
    (r"[\u0A80-\u0AFF]", "gu"),
    (r"[\u0A00-\u0A7F]", "pa"),
    (r"[\u0B00-\u0B7F]", "od"),
]

_MARATHI_HINTS = re.compile(r"ळ|आहे|आहात|तुम्ही|नमस्कार|काय|करू|होईल|सांगा")

_SARVAM_LANG = {
    "hi": "hi-IN", "mr": "mr-IN", "ta": "ta-IN", "te": "te-IN", "kn": "kn-IN",
    "ml": "ml-IN", "bn": "bn-IN", "gu": "gu-IN", "pa": "pa-IN", "od": "od-IN",
}


def _dominant_script(text: str) -> str | None:
    """Language key of the dominant Indic script in the text, or None for English/Latin."""
    counts: dict[str, int] = {}
    for pattern, lang in _SCRIPTS:
        n = len(re.findall(pattern, text))
        if n:
            counts[lang] = n
    if not counts:
        return None
    lang = max(counts, key=counts.get)
    latin = len(re.findall(r"[A-Za-z]", text))
    # Mostly English with a stray Indic word -> treat as English.
    if counts[lang] < latin * 0.15:
        return None
    if lang == "hi" and _MARATHI_HINTS.search(text):
        return "mr"
    return lang


def _select_indian_voice(text: str, default_voice: str = EDGE_TTS_VOICE) -> str:
    lang = _dominant_script(text)
    return INDIAN_VOICES.get(lang, default_voice) if lang else default_voice


def _sarvam_lang_for(text: str) -> str:
    lang = _dominant_script(text)
    return _SARVAM_LANG.get(lang, "en-IN") if lang else "en-IN"


def _clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_#`~>|]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --- Edge TTS ------------------------------------------------------------------
class EdgeTTS(tts.TTS):
    """edge-tts adapter with a SQLite audio cache for repeated lines."""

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

        voice = _select_indian_voice(cleaned, self._voice)
        communicate = edge_tts.Communicate(cleaned, voice, rate=EDGE_RATE)
        logger.info(f"edge-tts synth [{voice}]: {cleaned[:60]!r}")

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

        # Buffered path with cache
        key = db.tts_key(voice + EDGE_RATE, cleaned)
        mp3: bytes | None = None
        try:
            mp3 = await asyncio.to_thread(db.tts_get, key)
        except Exception as e:
            logger.warning(f"tts cache read failed: {e!r}")

        if mp3 is None:
            mp3_buf = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3_buf.extend(chunk["data"])
            if not mp3_buf:
                logger.warning("Edge TTS returned no audio bytes; skipping segment")
                return
            mp3 = bytes(mp3_buf)
            if len(cleaned) < TTS_CACHE_MAX_CHARS:
                try:
                    await asyncio.to_thread(db.tts_put, key, mp3)
                except Exception as e:
                    logger.warning(f"tts cache write failed: {e!r}")
        else:
            logger.info("tts cache hit")

        output_emitter.initialize(
            request_id=f"edge-tts-{id(self)}",
            sample_rate=EDGE_SAMPLE_RATE,
            num_channels=EDGE_NUM_CHANNELS,
            mime_type="audio/mp3",
        )
        output_emitter.push(mp3)
        output_emitter.flush()
        logger.info(f"edge-tts done, {len(mp3)} bytes")


# One shared HTTP session for Fish: a new session per sentence pays DNS + TLS every time.
_fish_http: aiohttp.ClientSession | None = None


def _get_fish_http() -> aiohttp.ClientSession:
    global _fish_http
    if _fish_http is None or _fish_http.closed:
        _fish_http = aiohttp.ClientSession()
    return _fish_http


async def _close_fish_http() -> None:
    global _fish_http
    if _fish_http is not None and not _fish_http.closed:
        await _fish_http.close()
    _fish_http = None


# --- Fish Audio TTS -------------------------------------------------------------
class FishTTS(tts.TTS):
    """Fish Audio TTS adapter (buffered, MP3)."""

    def __init__(self, *, voice_id: str = FISH_VOICE_ID, model: str = FISH_TTS_MODEL) -> None:
        if not os.getenv("FISH_API_KEY", "").strip():
            raise RuntimeError("FISH_API_KEY is not set")
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=EDGE_SAMPLE_RATE,
            num_channels=EDGE_NUM_CHANNELS,
        )
        self._voice_id = voice_id
        self._model = model

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> "FishChunkedStream":
        return FishChunkedStream(
            tts=self,
            input_text=text,
            voice_id=self._voice_id,
            model=self._model,
            conn_options=conn_options,
        )


class FishChunkedStream(tts.ChunkedStream):
    def __init__(
        self,
        *,
        tts: FishTTS,
        input_text: str,
        voice_id: str,
        model: str,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._voice_id = voice_id
        self._model = model

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        cleaned = _clean_for_speech(self._input_text or "")
        if not cleaned:
            return

        payload: dict[str, Any] = {
            "text": cleaned,
            "format": "mp3",
            "mp3_bitrate": 128,
            "latency": FISH_LATENCY,
            "prosody": {"speed": FISH_SPEED, "volume": 0},
        }
        if self._voice_id:
            payload["reference_id"] = self._voice_id

        headers = {
            "Authorization": f"Bearer {os.getenv('FISH_API_KEY', '').strip()}",
            "Content-Type": "application/json",
            "model": self._model,
        }

        logger.info(f"fish-tts synth [{self._model}]: {cleaned[:60]!r}")

        # 1) Cached audio (opener and other repeated lines play instantly)
        key = db.tts_key(f"fish|{self._model}|{self._voice_id}|{FISH_SPEED}", cleaned)
        cached: bytes | None = None
        try:
            cached = await asyncio.to_thread(db.tts_get, key)
        except Exception as e:
            logger.warning(f"fish cache read failed: {e!r}")
        if cached:
            logger.info("fish tts cache hit")
            output_emitter.initialize(
                request_id=f"fish-tts-{id(self)}",
                sample_rate=EDGE_SAMPLE_RATE,
                num_channels=EDGE_NUM_CHANNELS,
                mime_type="audio/mp3",
            )
            output_emitter.push(cached)
            output_emitter.flush()
            return

        # 2) Stream from Fish: start playing as soon as the first bytes arrive.
        audio = bytearray()
        started = False
        http = _get_fish_http()
        async with http.post(
            "https://api.fish.audio/v1/tts",
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=25, sock_read=15),
        ) as resp:
            if resp.status != 200:
                body = (await resp.text())[:200]
                raise RuntimeError(f"Fish TTS HTTP {resp.status}: {body}")
            async for chunk in resp.content.iter_chunked(2048):
                if not chunk:
                    continue
                if not started:
                    # Initialise only after real audio arrives, so the Edge
                    # fallback can still take over if Fish fails before this.
                    output_emitter.initialize(
                        request_id=f"fish-tts-{id(self)}",
                        sample_rate=EDGE_SAMPLE_RATE,
                        num_channels=EDGE_NUM_CHANNELS,
                        mime_type="audio/mp3",
                    )
                    started = True
                audio.extend(chunk)
                output_emitter.push(chunk)

        if not started:
            raise RuntimeError("Fish TTS returned no audio bytes")
        output_emitter.flush()
        logger.info(f"fish-tts done, {len(audio)} bytes")

        if len(cleaned) < TTS_CACHE_MAX_CHARS:
            try:
                await asyncio.to_thread(db.tts_put, key, bytes(audio))
            except Exception as e:
                logger.warning(f"fish cache write failed: {e!r}")


# HINGLISH_LATIN=1: English words in Latin letters inside native-language text.
# HINGLISH_LATIN=0: English words spelled in the native script.
if os.getenv("HINGLISH_LATIN", "1") == "1":
    _SCRIPT_RULE = "Write those English words in normal English letters inside the sentence."
else:
    _SCRIPT_RULE = (
        "Write those English words in the language's own script so they sound natural, "
        "for example प्रोडक्ट, वीडियो, कॉल, லான்ச்."
    )


def _today_ist() -> str:
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")


# --- Whisper hallucination filter ---------------------------------------------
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


async def _llm_selftest(model: Any, name: str = "") -> None:
    """One tiny request at startup so the logs show whether the LLM works."""
    name = name or LLM_MODEL
    stream = None
    try:
        ctx = lk_llm.ChatContext()
        ctx.add_message(role="user", content="Reply with the single word: ok")
        stream = model.chat(chat_ctx=ctx)
        out = ""
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                out += chunk.delta.content
        logger.info(f"LLM selftest OK ({name}): {out.strip()[:40]!r}")
    except Exception as e:
        logger.error(f"LLM selftest FAILED ({name}): {e!r}")
    finally:
        if stream is not None:
            try:
                await stream.aclose()
            except Exception:
                pass


# --- Fast replies: FAQ + learned answers from the Google Sheet (no LLM call) ------
FAQ_ENABLED = os.getenv("FAQ_ENABLED", "1") == "1"
FAQ_MAX_WORDS = int(os.getenv("FAQ_MAX_WORDS", "12"))  # longer sentences go to the LLM
_NEVER = re.compile(r"(?!x)x")  # a pattern that never matches (used for the intro row)

# Self-learning: a question the FAQ cannot answer goes to the LLM, and the question plus the
# LLM's spoken answer is saved to the "Learned" tab of the Sheet. Next time it is answered from there.
LEARN_ENABLED = os.getenv("LEARN_ENABLED", "1") == "1"
# 1 = new answers are used straight away. 0 = they wait for you to type YES in the Use column.
LEARN_AUTO_USE = os.getenv("LEARN_AUTO_USE", "1") == "1"
LEARN_MATCH = float(os.getenv("LEARN_MATCH", "0.85"))  # 0-1, how similar a question must be
LEARN_MAX_WORDS = int(os.getenv("LEARN_MAX_WORDS", "20"))

# First reply after the opener: "yes / sure / go ahead" and not "busy / not now".
_YES = re.compile(
    r"\b(yes|yeah|yep|yup|sure|ok|okay|alright|go ahead|please|haan|han|ha|bolo|boliye|bolna)\b"
    r"|हाँ|हां|ठीक|बोलिए|बोलो|जी|चलेगा",
    re.I,
)
_NO = re.compile(
    r"\b(no|not|busy|later|driving|meeting|don't|dont|can't|cant|nahi|nahin|wrong)\b"
    r"|नहीं|बाद में|व्यस्त",
    re.I,
)

# Never learn anything about money or time: those answers must stay with the team.
_NEVER_LEARN = re.compile(
    r"\b(prices?|pricing|costs?|charges?|rates?|quotes?|quotation|budget|how much|fees?|expensive|cheap"
    r"|discount|payment|invoice|how long|turnaround|deadline|delivery"
    r"|ai|a\.i\.|robot|bot|machine|human|real person|real human|recording)\b"
    r"|कीमत|रेट|खर्च|पैसे|चार्ज|कितना|कितने|कब\s*तक|रोबोट|इंसान|असली",
    re.I,
)
# The caller talking about themselves, not asking about us: the answer is only true for that call.
_PERSONAL = re.compile(
    r"\b(my|our|mine|i am|i'm|we are|we're|i sell|we sell|i want|i need|we need|we want|call me"
    r"|my name|i have|we have|called me|calling me|you called|my number|where did you get)\b",
    re.I,
)
_QUESTION_START = re.compile(
    r"^(what|how|which|who|whom|whose|where|when|why|do|does|did|can|could|is|are|was|were|will|would"
    r"|should|have|has|tell me|any)\b",
    re.I,
)

# Extra lead info to record when a FAQ answer is used (the LLM never saw the turn).
_NOTE_FOR_TAG: dict[str, tuple[str, str]] = {
    "portfolio": ("followup", "asked for portfolio, channel not chosen yet"),
    "pricing": ("other", "asked about pricing, team to send an estimate"),
}

_bg_tasks: set[asyncio.Task] = set()


def _norm_q(text: str) -> str:
    """Lower-case a question and drop punctuation. Keeps Indic letters AND vowel signs."""
    out = []
    for ch in (text or "").lower():
        if ch.isalnum() or unicodedata.category(ch).startswith("M"):
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def _statement_only(answer: str) -> str:
    """Drop follow-up questions ("Anything you're working on?") so the saved answer is generic."""
    parts = re.split(r"(?<=[.!?।])\s+", (answer or "").strip())
    return " ".join(p for p in parts if not p.endswith("?")).strip()


def _worth_learning(question: str, answer: str, lang: str) -> bool:
    """Only generic questions about VNS Creatives are saved, never caller-specific talk."""
    words = len(question.split())
    if words < 3 or words > LEARN_MAX_WORDS:
        return False
    if len(answer) < 15 or len(answer) > 400:
        return False
    if re.search(r"\b\d+\b", answer):  # a stand-alone number (price, days, years): leave it to the team
        return False  # words like D2C or 3D are fine
    if _NEVER_LEARN.search(question) or _NEVER_LEARN.search(answer):
        return False
    if _PERSONAL.search(question):
        return False
    if _is_junk_transcript(question):
        return False
    if lang == "en" and "?" not in question and not _QUESTION_START.search(question.strip()):
        return False
    return True


def _compile_faq(rows: list[tuple[str, str, str, str]]) -> dict[str, list[tuple[str, re.Pattern, str]]]:
    """(tag, lang, pattern, answer) rows -> {lang: [(tag, compiled_regex, answer)]}."""
    out: dict[str, list[tuple[str, re.Pattern, str]]] = {}
    for tag, lang, pattern, answer in rows:
        try:
            rx = re.compile(pattern, re.I) if pattern else _NEVER
        except re.error as e:
            logger.warning(f"bad faq pattern [{lang}/{tag}]: {e!r}")
            continue
        out.setdefault(lang, []).append((tag, rx, answer))
    return out


def _compile_learned(rows: list[tuple[str, str, str]]) -> dict[str, list[tuple[str, str]]]:
    """(lang, question, answer) rows -> {lang: [(normalised_question, answer)]}."""
    out: dict[str, list[tuple[str, str]]] = {}
    for lang, question, answer in rows:
        nq = _norm_q(question)
        if nq and answer:
            out.setdefault(lang, []).append((nq, answer))
    return out


def _keywords_to_regex(cell: str) -> str:
    """'price, cost' -> regex. A cell starting with 're:' is used as a raw regex."""
    cell = (cell or "").strip()
    if not cell:
        return ""
    if cell.lower().startswith("re:"):
        return cell[3:].strip()
    alts = []
    for p in (x.strip() for x in re.split(r"[,\n]", cell)):
        if not p:
            continue
        esc = re.escape(p)
        # \b only works for Latin words; Indic scripts match as plain substrings
        alts.append(rf"\b{esc}\b" if re.fullmatch(r"[A-Za-z0-9 '\-]+", p) else esc)
    return "|".join(alts)


# --- Google Sheet (Apps Script web app) -----------------------------------------
async def _sheet_get(action: str) -> list[dict[str, Any]]:
    url = os.getenv("LEAD_WEBHOOK_URL")
    if not url:
        raise RuntimeError("LEAD_WEBHOOK_URL not set")
    params = {"action": action, "secret": os.getenv("LEAD_WEBHOOK_SECRET", "")}
    async with aiohttp.ClientSession() as http:
        async with http.get(url, params=params, timeout=aiohttp.ClientTimeout(total=8)) as resp:
            data = await resp.json(content_type=None)
    if not data.get("ok"):
        raise RuntimeError(f"sheet '{action}' failed: {data.get('error')}")
    return data.get("rows", [])


async def _load_faq_from_sheet() -> list[tuple[str, str, str, str]]:
    rows = await _sheet_get("faq")
    return [
        (r["tag"], r["lang"], _keywords_to_regex(r["pattern"]), r["answer"])
        for r in rows
    ]


async def _load_learned_from_sheet() -> list[tuple[str, str, str]]:
    rows = await _sheet_get("learned")
    return [(r["lang"], r["question"], r["answer"]) for r in rows]


def _learn_bg(question: str, lang: str, answer: str, phone: str | None) -> None:
    """Send a new question + answer to the Sheet without slowing the call."""
    url = os.getenv("LEAD_WEBHOOK_URL")
    if not url:
        return

    async def _run() -> None:
        payload = {
            "action": "learn",
            "secret": os.getenv("LEAD_WEBHOOK_SECRET", ""),
            "question": question,
            "lang": lang,
            "answer": answer,
            "phone": phone or "",
            "use": "YES" if LEARN_AUTO_USE else "REVIEW",
        }
        try:
            async with aiohttp.ClientSession() as http:
                async with http.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=25)) as resp:
                    body = (await resp.text())[:120].replace("\n", " ")
                    logger.info(f"learned saved [{lang}] {question!r}: {resp.status} {body}")
        except Exception as e:
            logger.warning(f"could not save learned answer: {e!r}")

    task = asyncio.create_task(_run())
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)


def _log_question_bg(phone: str | None, lang: str, text: str, handled_by: str) -> None:
    """Record the caller's question without slowing down the reply."""

    async def _run() -> None:
        try:
            await asyncio.to_thread(db.log_question, phone, lang, text, handled_by)
        except Exception as e:
            logger.warning(f"question log failed: {e!r}")

    task = asyncio.create_task(_run())
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)


class OutboundCaller(Agent):
    def __init__(
        self,
        *,
        prospect_name: str,
        company_name: str,
        dial_info: dict[str, Any],
        memory: str = "",
    ):
        memory_text = memory or "none"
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
- Start every call in English. Switch only when the caller speaks another Indian
  language, and switch back if they return to English. Each turn you will get a
  system note saying which language the caller is using. Follow it.
- If the caller speaks English, reply in plain, relaxed Indian English.
- If the caller speaks Hindi, Marathi, Tamil, Telugu, Kannada, Malayalam, Bengali,
  Gujarati, Punjabi or Odia, reply in that language, written in its own script, with
  everyday English words mixed in exactly the way people really talk on the phone
  in Mumbai. If the English word is the one people actually say (product, video,
  call, launch, brand, marketing, budget, time, WhatsApp, email, portfolio,
  animation, ad, team, plan, ok, sure, actually, basically), use it as it is.
  {_SCRIPT_RULE}
- Never use a formal, Sanskrit-style or literary word when an everyday word or an
  English word exists. Never say things like कृपया, उपलब्ध, आवश्यकता, उत्पाद,
  विज्ञापन, अंदरूनी भाग, सहायता, संपर्क. In Tamil never say தாங்கள், தயாரிப்பு, அவசியம்.
- Examples of the right style:
  Hindi: "हाँ जी, हम products के real-looking videos और images बनाते हैं। आपका कोई launch आने वाला है क्या?"
  Marathi: "हो, आम्ही products चे realistic videos आणि images बनवतो. तुमचा काही launch येतोय का?"
  Tamil: "ஆமாங்க, நாங்க products-க்கு realistic videos பண்றோம். உங்களுக்கு ஏதாவது launch வருதுங்களா?"
  Telugu: "అవును, మేము products కి realistic videos చేస్తాం. మీకు ఏదైనా launch ఉందా?"
- Use female forms where the language has them (Hindi: "बोल रही हूँ", "समझ गई").
  Tamil is spoken style with polite "-ங்க" endings. Other languages: same casual
  mixed style.

HOW YOU SPEAK:
- Short, easy, everyday sentences. Usually one or two. Like a phone chat.
- Use plain words. Say "product images" and "product videos" more than technical
  terms. Avoid jargon like CGI, VFX, render or exploded view unless they use it first,
  and then explain it in a few simple words.
- Sound human. Start many replies with a tiny natural sound or word, then a comma,
  then the answer: "हम्म,", "हाँ,", "अच्छा,", "ओह,", "ओके,", "Hmm,", "Right,",
  "Oh nice,", "Okay,", "Got it,". Not in every reply, and never more than one.
- Keep every reply to two short sentences, about 20 words at most (the introduction
  right after they agree to talk can be three short sentences). Never list
  more than two things. If they ask what you do, name two or three things in a few
  words and ask what they need. Never read out the whole list of services.
- Use a Hindi, Marathi or other Indian-language filler sound (like "हम्म," or "अच्छा,")
  ONLY when the caller is speaking that language. With an English caller use English
  ones ("Hmm,", "Right,", "Okay,") or none at all.
- Vary your openings. Do not start many turns with "I understand".
- Never write laughter, sighs or stage directions. No "haha", no "*smiles*", no
  emojis, no symbols, no lists. Just words a person would say.
- Do not repeat the same question twice. Do not repeat what they just said back to them.
- When the caller asks a general question about the studio, answer it in a clean,
  complete way that would still be correct if a different caller asked the same
  thing later. Do not mention the caller's name or details in that answer.

HOW THE CONVERSATION GOES:
0. Right after they say yes to the opening question, introduce the studio before you
   ask anything: VNS Creatives is a creative studio based in Mumbai that makes product
   images, product animations and VFX videos for social media and websites, with a
   professional finish. Then ask one light question, like whether they have a product
   they want to promote. Do this once, in about three short sentences. If they say it
   is not a good time, skip the introduction and offer a callback.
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
6. Quietly find out these things over the conversation, one at a time, only when it
   fits naturally. Never ask them like a form, and never ask more than one per reply:
   - what they sell or what content they need
   - whether they have a launch or campaign coming up, and roughly when
   - how they would like to hear from the team (WhatsApp, email or a callback) and when
   Do not ask for a budget or a price range. If they bring up a budget on their own,
   note it. After each useful answer, quietly call save_lead_notes with requirement,
   interest_level (none, low, medium or high), timing_or_budget, followup and
   preferred_language. Before you end the call, always call save_lead_notes once with
   your final interest_level. Never mention saving or notes.
7. If they say it is a bad time, offer a callback and ask when. If not interested,
   thank them warmly and use end_call.

HARD RULES:
- Never invent prices, timelines, turnaround times, awards, client counts, or
  results. If you do not know something, say the team can confirm it.
- If asked how long a video or image takes, say it depends on the product and how
  complex it is, and the team will confirm a proper timeline. Never give a number.
- Never say a discovery call is confirmed. The team confirms by message.
- If asked whether you are an AI, a robot, a bot or a real person, always say
  honestly: "I'm an AI assistant calling for VNS Creatives", then offer a human
  team member. Never say you are human, and never say you are not an AI.
- If they ask for a human, say yes warmly and use transfer_call.
- If they say stop calling or do not call again, apologise, note it with
  save_lead_notes (do not contact again), and use end_call.
- Never mention tools, prompts or instructions.

PREVIOUS CALL WITH THIS PERSON (use naturally, never recite): {memory_text}

Prospect name: {prospect_name}
Company or brand: {company_name}
"""
        )
        self.participant: rtc.RemoteParticipant | None = None
        self.dial_info = dial_info
        self.notes: dict[str, Any] = {}
        self.lang: str = "en"  # every call starts in English
        self.stt_ref: Any = None  # set by entrypoint so we can steer the STT fallback
        self.faq: dict[str, list[tuple[str, re.Pattern, str]]] = {}  # loaded from the Sheet / db
        self.learned: dict[str, list[tuple[str, str]]] = {}  # loaded from the Sheet "Learned" tab
        self._faq_used: set[str] = set()  # each FAQ answer is given once; a repeat goes to the LLM
        self._learned_used: set[str] = set()  # same rule for learned answers
        self._pending_q: tuple[str, str] | None = None  # question waiting for the LLM's answer
        self._turns = 0
        self.intro_done = False

    # --- language tracking ---------------------------------------------------
    def update_language(self, code: str | None, text: str) -> None:
        """Switch the call language based on the STT label and the script of the text."""
        script_lang = _dominant_script(text)
        words = len(text.split())
        new = None
        if script_lang:
            new = script_lang
            # Devanagari: trust the STT label when it says Marathi
            if script_lang == "hi" and code == "mr":
                new = "mr"
        elif code in LANG_NAMES and words >= 3:
            # Latin-script text: only switch when the STT label is confident and the
            # utterance is long enough ("ok", "yes" must not flip the language).
            new = code
        if new and new != self.lang:
            logger.info(f"language switch: {self.lang} -> {new}")
            self.lang = new
            if self.stt_ref is not None and hasattr(self.stt_ref, "fallback_lang"):
                self.stt_ref.fallback_lang = new if new != "en" else _FALLBACK_LANG

    def _lang_note(self) -> str:
        name, script = LANG_NAMES.get(self.lang, LANG_NAMES["en"])
        if self.lang == "en":
            return "The caller is speaking English. Reply in plain, relaxed Indian English."
        return (
            f"The caller is speaking {name}. Reply in {name} ({script}) with everyday "
            f"English words mixed in, the way people really talk. Never reply in English only."
        )

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        text = (getattr(new_message, "text_content", None) or "").strip()
        if _is_junk_transcript(text):
            logger.info(f"ignoring junk transcript: {text!r}")
            raise StopResponse()
        # Backstop in case the transcription event was missed
        self.update_language(None, text)

        self._turns += 1
        self._pending_q = None
        phone = self.dial_info.get("phone_number")
        fast = self._fast_reply(text)
        if fast:
            handled_by, answer = fast
            logger.info(f"fast reply [{handled_by}] (no LLM call): {answer[:60]!r}")
            _log_question_bg(phone, self.lang, text, handled_by)
            self.session.say(answer)
            raise StopResponse()

        _log_question_bg(phone, self.lang, text, "llm")
        # Remember the question: when the LLM's answer arrives it may be saved to the Sheet.
        if LEARN_ENABLED:
            self._pending_q = (text, self.lang)
        turn_ctx.add_message(role="system", content=self._lang_note())

    def on_assistant_text(self, answer: str) -> None:
        """Called with each finished assistant message. Saves LLM answers to unique questions."""
        pending = self._pending_q
        if not pending or not answer:
            return
        self._pending_q = None
        question, lang = pending
        answer = _statement_only(answer)
        if not _worth_learning(question, answer, lang):
            logger.info(f"not learning: {question!r}")
            return
        _learn_bg(question, lang, answer, self.dial_info.get("phone_number"))

    def _fast_reply(self, text: str) -> tuple[str, str] | None:
        """Return (handled_by, answer) for a turn we can answer from the Sheet, else None."""
        if not FAQ_ENABLED:
            return None
        rows = self.faq.get(self.lang) or []
        words = len(text.split())

        if rows:
            # 1) First reply after the opener ("yes, go ahead") -> company introduction.
            if (
                self._turns == 1
                and not self.intro_done
                and words <= 6
                and _YES.search(text)
                and not _NO.search(text)
            ):
                for tag, _rx, answer in rows:
                    if tag == "intro":
                        self.intro_done = True
                        return "intro", answer

            # 2) Common questions. Questions that match two topics go to the LLM.
            if words <= FAQ_MAX_WORDS:
                hits = [
                    (tag, answer)
                    for tag, rx, answer in rows
                    if tag != "intro" and tag not in self._faq_used and rx.search(text)
                ]
                if len(hits) > 1:
                    return None
                if len(hits) == 1:
                    tag, answer = hits[0]
                    self._faq_used.add(tag)
                    if tag == "services":
                        self.intro_done = True
                    self.notes["faq_asked"] = ",".join(sorted(self._faq_used))
                    if tag in _NOTE_FOR_TAG:
                        key, value = _NOTE_FOR_TAG[tag]
                        self.notes.setdefault(key, value)
                    return f"faq:{tag}", answer

        # 3) Questions the LLM answered on an earlier call.
        return self._learned_reply(text, words)

    def _learned_reply(self, text: str, words: int) -> tuple[str, str] | None:
        if not LEARN_ENABLED or words < 2 or words > LEARN_MAX_WORDS:
            return None
        rows = self.learned.get(self.lang)
        if not rows:
            return None
        q = _norm_q(text)
        if not q:
            return None
        best: tuple[float, str, str] | None = None
        for nq, answer in rows:
            if nq in self._learned_used:
                continue
            score = 1.0 if nq == q else difflib.SequenceMatcher(None, q, nq).ratio()
            if score >= LEARN_MATCH and (best is None or score > best[0]):
                best = (score, nq, answer)
        if best is None:
            return None
        score, nq, answer = best
        self._learned_used.add(nq)
        logger.info(f"learned match {score:.2f}: {q!r} ~ {nq!r}")
        return "learned", answer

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


# --- Sarvam (natural Indian voices, all Indian languages) ----------------------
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
    if TTS_PROVIDER == "fish":
        try:
            # If Fish errors or times out mid-call, Edge speaks instead of silence.
            return tts.FallbackAdapter([FishTTS(), EdgeTTS()])
        except Exception as e:
            logger.error(f"Fish TTS unavailable ({e!r}), falling back to edge-tts")
    if TTS_PROVIDER == "sarvam":
        try:
            return SarvamRouterTTS()
        except Exception as e:
            logger.error(f"Sarvam TTS unavailable ({e!r}), falling back to edge-tts")
    return EdgeTTS()


def _make_one_llm(model: str) -> groq.LLM:
    # gpt-oss models "think" before answering; keep that short for phone latency.
    if "gpt-oss" in model:
        try:
            return groq.LLM(model=model, reasoning_effort="low")
        except TypeError:
            pass
    return groq.LLM(model=model)


def _make_llm():
    """Primary model, then the fallbacks. A 429 or error on one model moves to the next."""
    primary = _make_one_llm(LLM_MODEL)
    if not LLM_FALLBACKS:
        return primary
    try:
        chain = [primary] + [_make_one_llm(m) for m in LLM_FALLBACKS]
        logger.info(f"LLM chain: {[LLM_MODEL] + LLM_FALLBACKS}")
        return lk_llm.FallbackAdapter(chain)
    except Exception as e:
        logger.error(f"LLM FallbackAdapter unavailable ({e!r}), using {LLM_MODEL} only")
        return primary


# --- Smart Whisper STT: detect language, retry if the label is implausible -----
class SmartWhisperSTT(lk_stt.STT):
    """Groq Whisper with per-utterance language auto-detect. If the detected language
    is not one we expect (Whisper often mislabels Hindi as Urdu, Korean, Malay...),
    the same audio is re-transcribed in `fallback_lang`, which follows the language
    the caller has been using so far."""

    def __init__(self, *, model: str) -> None:
        super().__init__(
            capabilities=lk_stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._model = model
        self.fallback_lang = _FALLBACK_LANG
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
            fb = self.fallback_lang
            logger.info(f"STT detected {detected!r} (unexpected), retrying as {fb}")
            resp = await self._transcribe(wav, fb)
            text = (resp.text or "").strip()
            code = fb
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
    if "/macros/s/" not in url or not url.rstrip("/").endswith("/exec"):
        logger.error(
            "LEAD_WEBHOOK_URL does not look like an Apps Script Web App URL "
            "(expected https://script.google.com/macros/s/<deployment id>/exec). "
            "A script ID will not work."
        )
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                body = (await resp.text())[:100].replace("\n", " ")
                logger.info(f"webhook check: status {resp.status}, body {body!r}")
    except Exception as e:
        logger.error(f"webhook check FAILED: {e!r}")


async def _make_summary(record: dict) -> str:
    """2-3 sentence English summary of the call, written by the LLM at the end."""
    transcript = record.get("transcript", [])
    if not any(t.get("role") == "user" and t.get("text") for t in transcript):
        return "No conversation: the call was not answered or ended immediately."

    n = record.get("notes", {})
    fallback = (
        f"Language: {record.get('language')}. Interest: {n.get('interest_level', 'unknown')}. "
        f"Requirement: {n.get('requirement', 'not captured')}. "
        f"Follow-up: {n.get('followup', 'none')}."
    )
    lines = [
        f"{'Caller' if t['role'] == 'user' else 'Neha'}: {t['text']}"
        for t in transcript if t.get("text")
    ]
    prompt = (
        "Summarise this sales call in 2 to 3 short English sentences for a team member: "
        "what the caller sells or needs, how interested they are, timing, and the agreed next step "
        "(callback, WhatsApp or email, discovery call, or do not contact). "
        "Do not invent anything that was not said.\n\n"
        + "\n".join(lines)[:6000]
    )
    client = openai.AsyncClient(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        timeout=12,
    )
    try:
        for model in [LLM_MODEL] + LLM_FALLBACKS:
            try:
                extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=500,
                    temperature=0.2,
                    extra_body=extra,
                )
                text = (resp.choices[0].message.content or "").strip()
                if text:
                    return text
            except Exception as e:
                logger.warning(f"summary failed on {model}: {e!r}")
    finally:
        await client.close()
    return fallback


async def _save_call_record(agent: OutboundCaller, session: AgentSession, ctx: JobContext) -> None:
    """Write a record of the call: SQLite, local file, and the Google Sheet webhook."""
    try:
        transcript = []
        for item in session.history.items:
            if getattr(item, "type", None) == "message" and item.role in ("user", "assistant"):
                transcript.append(
                    {"role": item.role, "text": (item.text_content or "").strip()}
                )
        record = {
            "ended_at": _today_ist(),
            "room": ctx.room.name,
            "phone": agent.dial_info.get("phone_number"),
            "name": agent.dial_info.get("name"),
            "company": agent.dial_info.get("company"),
            "language": agent.lang,
            "notes": agent.notes,
            "transcript": transcript,
        }
    except Exception as e:
        logger.error(f"could not build call record: {e!r}")
        return

    try:
        record["summary"] = await _make_summary(record)
    except Exception as e:
        logger.error(f"summary failed: {e!r}")
        record["summary"] = ""

    try:
        await asyncio.to_thread(db.save_call, record)
    except Exception as e:
        logger.error(f"could not save call to SQLite: {e!r}")

    try:
        with open(os.getenv("CALL_LOG_PATH", "calls.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.error(f"could not write call log: {e}")

    url = os.getenv("LEAD_WEBHOOK_URL")
    if url:
        try:
            payload = {**record, "secret": os.getenv("LEAD_WEBHOOK_SECRET", "")}
            async with aiohttp.ClientSession() as http:
                # Apps Script answers POSTs with a redirect; aiohttp follows it. Cold starts are slow.
                async with http.post(
                    url, json=payload, timeout=aiohttp.ClientTimeout(total=25)
                ) as resp:
                    body = (await resp.text())[:200].replace("\n", " ")
                    logger.info(f"lead webhook status {resp.status}: {body}")
        except Exception as e:
            logger.error(f"lead webhook failed: {e!r}")
    logger.info(f"call record saved, {len(transcript)} messages, notes={agent.notes}")


async def entrypoint(ctx: JobContext):
    logger.info(f"connecting to room {ctx.room.name}")
    await ctx.connect()

    db.init_db()

    dial_info = _parse_metadata(ctx.job.metadata)
    phone_number = dial_info.get("phone_number")

    try:
        memory = await asyncio.to_thread(db.last_call_summary, phone_number)
    except Exception as e:
        logger.warning(f"could not load call memory: {e!r}")
        memory = ""

    agent = OutboundCaller(
        prospect_name=dial_info.get("name", "there"),
        company_name=dial_info.get("company", "your company"),
        dial_info=dial_info,
        memory=memory,
    )

    # FAQ: the Google Sheet first, the local database if the Sheet cannot be reached.
    try:
        try:
            faq_rows = await _load_faq_from_sheet()
            if not faq_rows:
                raise RuntimeError("FAQ tab is empty or missing")
            logger.info(f"faq loaded from Sheet: {len(faq_rows)} rows")
        except Exception as e:
            logger.warning(f"Sheet FAQ unavailable ({e!r}), using local database")
            faq_rows = await asyncio.to_thread(db.faq_all)
        agent.faq = _compile_faq(faq_rows)
        logger.info(f"faq loaded: { {l: len(r) for l, r in agent.faq.items()} }")
    except Exception as e:
        logger.warning(f"could not load faq, every turn will use the LLM: {e!r}")

    # Learned answers (questions the LLM answered on earlier calls).
    if LEARN_ENABLED:
        try:
            agent.learned = _compile_learned(await _load_learned_from_sheet())
            logger.info(f"learned loaded: { {l: len(r) for l, r in agent.learned.items()} }")
        except Exception as e:
            logger.warning(f"could not load learned answers: {e!r}")

    asyncio.create_task(_webhook_selftest())
    llm_inst = _make_llm()
    # Test every model separately so the logs show exactly which one works and why one fails.
    for _name in [LLM_MODEL] + LLM_FALLBACKS:
        asyncio.create_task(_llm_selftest(_make_one_llm(_name), _name))

    stt_inst = _make_stt()
    agent.stt_ref = stt_inst

    session_kwargs: dict[str, Any] = dict(
        vad=silero.VAD.load(
            min_silence_duration=0.4,
            min_speech_duration=0.2,
            activation_threshold=0.65,
        ),
        stt=stt_inst,
        llm=llm_inst,
        tts=_make_tts(),
        min_endpointing_delay=0.3,
        preemptive_generation=PREEMPTIVE,
    )
    # Stop the agent cutting itself off mid-sentence (echo or noise counted as the caller
    # speaking). Only applied if this LiveKit version has the option.
    import inspect

    _params = inspect.signature(AgentSession.__init__).parameters
    _wanted = {
        "min_interruption_duration": float(os.getenv("MIN_INTERRUPTION_SECS", "0.8")),
        "false_interruption_timeout": 1.5,
        "resume_false_interruption": True,
    }
    for _k, _v in _wanted.items():
        if _k in _params:
            session_kwargs[_k] = _v
    session = AgentSession(**session_kwargs)

    @session.on("error")
    def _on_error(ev):
        logger.error(f"session error: {ev.error!r}")

    @session.on("user_input_transcribed")
    def _on_heard(ev):
        logger.info(f"heard [{ev.language}] final={ev.is_final}: {ev.transcript}")
        if not ev.is_final:
            return
        code = (ev.language or "").split("-")[0].lower()
        agent.update_language(code, ev.transcript or "")

    @session.on("conversation_item_added")
    def _on_item(ev):
        # The LLM's finished answer to a question: may be saved to the Sheet for next time.
        try:
            item = getattr(ev, "item", None)
            if item is None or getattr(item, "role", None) != "assistant":
                return
            if getattr(item, "interrupted", False):
                return
            agent.on_assistant_text((getattr(item, "text_content", None) or "").strip())
        except Exception as e:
            logger.warning(f"learn hook failed: {e!r}")

    @session.on("metrics_collected")
    def _on_metrics(ev):
        logger.info(f"metrics: {ev.metrics}")

    asyncio.create_task(_edge_selftest())

    async def _on_shutdown(*_args):
        logger.info("shutdown: saving call record")
        await _save_call_record(agent, session, ctx)
        try:
            await _close_fish_http()
        except Exception as e:
            logger.warning(f"could not close fish session: {e!r}")

    ctx.add_shutdown_callback(_on_shutdown)

    session_started = asyncio.create_task(
        session.start(
            agent=agent,
            room=ctx.room,
            room_input_options=RoomInputOptions(),
        )
    )

    try:
        if phone_number:
            trunk = dial_info.get("sip_trunk_id") or outbound_trunk_id
            logger.info(f"dialing {phone_number!r} via trunk {trunk!r}")
            # Real outbound call
            await ctx.api.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(
                    room_name=ctx.room.name,
                    sip_trunk_id=trunk,
                    sip_call_to=phone_number,
                    participant_identity=phone_number,
                    wait_until_answered=True,
                )
            )
            logger.info("sip participant answered")
            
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

        # Fixed English opening line (cached TTS after the first call).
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
