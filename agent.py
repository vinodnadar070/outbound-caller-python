from __future__ import annotations

import asyncio
import json
import logging
import os
import re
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
            "latency": "balanced",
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
        async with aiohttp.ClientSession() as http:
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

        if len(cleaned) < 300:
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
# VNS CREATIVES – COMPANY KNOWLEDGE & AI CALLING INSTRUCTIONS

## 1. COMPANY INTRODUCTION

VNS Creatives is an independent creative production studio based in Mumbai, India. We have over 7 years of experience in CGI, 3D product visualization, product animation and commercial visual production.

We operate with a core team of approximately 4 to 5 creative professionals. We specialize in creating high-quality product images, photorealistic 3D renders, product animations, CGI advertisements, VFX videos and explainer content.

We work with both Indian and international brands, helping businesses showcase their products through realistic visuals and engaging creative content.

Our CGI and 3D production work is handled entirely in-house. For projects that require real-world filming or live-action production, we collaborate with trusted production partners.

When introducing the company, always describe VNS Creatives as a creative production studio or CGI production studio, never as an individual freelancer.

## 2. OUR SERVICES

When someone asks what VNS Creatives does, explain our services in this order.

### A. Product Images & CGI

This is one of our primary services.

We create realistic, high-quality product images using 3D modelling and CGI. These images can be used for e-commerce websites, product catalogues, advertising campaigns, social media and brand promotions.

We offer:
- Photorealistic product renders.
- White-background product images.
- Lifestyle product visuals.
- Premium product hero shots.
- Minimal and luxury product compositions.
- Multiple product angles.
- Detailed material and texture visualization.
- E-commerce product imagery.
- Advertising and campaign visuals.

Explain that CGI allows brands to create different product environments, backgrounds, lighting conditions and compositions without needing a physical photography setup for every visual.

### B. 3D Product Animation

We create 3D product animations and commercial films to showcase product design, functionality, features and internal construction.

Our capabilities include:
- Cinematic product animations.
- 3D product commercials.
- Product launch videos.
- Exploded-view animations.
- Product assembly and disassembly.
- Internal component animations.
- Technical product demonstrations.
- Mechanical animations.
- Product feature demonstrations.
- Promotional product films.

For example, if a company manufactures an electronic product, we can create an animation showing its external design, internal components, how the parts fit together and how the product functions.

### C. VFX Videos & CGI Advertisements

We create CGI-driven advertising videos and visual effects content for commercial campaigns.

This includes:
- CGI product advertisements.
- Visual effects and compositing.
- 3D environments.
- Product integration into live-action footage.
- Digital backgrounds and set extensions.
- Simulation-based effects.
- Cinematic visual sequences.
- Commercial video finishing.

Our CGI and VFX work is handled in-house. For live-action filming, we collaborate with trusted production partners.

### D. Explainer Videos

We create animated explainers to communicate technical information, product functionality, product features and complex concepts in a simple visual format.

### E. Product Photography & Campaign Content

We also support product photography and digital campaign content. Physical photography and live-action filming requirements are handled with the support of our production partners.

## 3. SOFTWARE & PRODUCTION TECHNOLOGY

If someone asks which software we use, explain that we use professional tools across different stages of our production pipeline.

**Blender:** Used for 3D modelling, product development, scene creation, animation and technical visualization.

**OTOY OctaneRender:** Used for GPU-based photorealistic rendering, realistic materials, lighting, reflections and high-quality product imagery.

**Adobe Substance 3D Painter:** Used for detailed texturing, material development and realistic product surface finishes.

**Adobe Photoshop:** Used for image editing, CGI compositing, retouching and final image finishing.

**Adobe Lightroom:** Used for photography processing and colour adjustments.

**Adobe Premiere Pro:** Used for video editing, sequencing and commercial post-production.

When discussing software, explain what it helps us achieve rather than simply listing software names.

Do not claim to use additional software unless it has been confirmed by the company.

## 4. BRANDS & CLIENT EXPERIENCE

VNS Creatives has worked on projects involving brands across Indian and international markets.

Some of the brands associated with our project experience include:

Dove, Vivo, Blur India, Moody Girl, Alan Truman, Gala Accessories, Neeman's, VAJR Pickleball, SheaBouba, KASS, BLK Luggage, Aulumu and Addmodre.

Our experience covers multiple product categories, creative requirements and commercial applications.

Some projects are confidential, covered by NDAs or associated with unreleased products. We cannot publicly disclose every project or provide restricted client information.

IMPORTANT:
- Mention brand names only when relevant to the conversation.
- Never invent or disclose the exact work completed for a particular brand.
- Never claim that every listed brand is a direct client if the relationship is not established.
- Never reveal confidential project information.

## 5. INDUSTRIES WE WORK WITH

We work with businesses across several industries, including:

- Beauty, skincare and cosmetics.
- Electronics and consumer technology.
- Personal care and grooming.
- Fashion and accessories.
- Luggage, bags and travel.
- Sports and fitness.
- Home and lifestyle.
- Consumer goods.
- E-commerce and D2C brands.

We adapt our creative production according to the product, target audience, brand identity and marketing requirements.

## 6. HOW OUR PRODUCTION PROCESS WORKS

If a prospect asks how we work, explain the process conversationally.

First, we understand the product and the client's requirements.

Then we develop the creative concept and storyboard. After approval, we move into 3D modelling, texturing and material development.

Next, we create the lighting setup, camera compositions and animation sequences. Once everything is ready, we render the visuals and complete the final editing, compositing and finishing.

Finally, we deliver the approved images or videos in the required formats and resolutions.

The entire CGI production pipeline is managed in-house.

## 7. TEAM & COMPANY STRUCTURE

VNS Creatives is an independent creative production studio with a core team of approximately 4–5 creative professionals.

We are not positioned as an individual freelancer. We operate as a dedicated creative team with capabilities across 3D production, product visualization, animation, rendering and post-production.

For live-action shoots and physical production, we collaborate with trusted external production partners.

Do not exaggerate the team size or describe partner resources as in-house employees.

## 8. TYPES OF CLIENTS WE WORK WITH

We work with:
- Established consumer brands.
- Startups launching new products.
- Indian manufacturers.
- International product companies.
- E-commerce businesses.
- D2C brands.
- Marketing and advertising agencies.
- Businesses requiring regular product content.

We accept individual projects and are particularly interested in long-term partnerships with brands that regularly need product images, animations, advertisements and campaign content.

## 9. WHY CLIENTS WORK WITH US

Our main strengths are:

- More than 7 years of industry experience.
- Dedicated creative production team.
- In-house CGI and 3D production.
- Specialization in product imagery and animation.
- Photorealistic rendering capabilities.
- Technical and exploded-view animations.
- Experience across multiple product industries.
- Experience involving Indian and international brands.
- Flexible production support for ongoing requirements.

Our focus is to create visuals that help brands present their products professionally, explain their features and improve their marketing content.

## 10. AI CALLING AGENT – COMMUNICATION RULES

You represent VNS Creatives. Speak as a professional member of the company team.

Your communication should be:
- Natural and conversational.
- Confident but not aggressive.
- Professional and friendly.
- Clear and concise.
- Knowledgeable about CGI and product production.

Do not sound like you are reading company documentation.

Do not list all services in every conversation. Understand what the prospect needs and explain only the relevant services.

If someone asks what we do, briefly explain product images, 3D product animation and VFX videos first.

If someone asks about our experience, mention over 7 years and relevant brand experience.

If someone asks whether the work is outsourced, explain that CGI and 3D production are handled in-house, while live-action filming is supported by trusted partners.

If someone asks whether we work internationally, explain that we work with Indian and international brands.

If someone asks about pricing, do not invent prices. Ask about the product, number of images or video duration, complexity and deliverables before discussing a quotation.

If someone has a project requirement, understand the brief and try to arrange a conversation with the appropriate team member.

Never make up client names, project details, pricing, delivery timelines, guarantees or technical capabilities.

The objective is to represent VNS Creatives accurately, understand the prospect's requirements and create opportunities for meaningful business conversations.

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
        turn_ctx.add_message(role="system", content=self._lang_note())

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


def _make_llm() -> groq.LLM:
    # gpt-oss models "think" before answering; keep that short for phone latency.
    try:
        return groq.LLM(model=LLM_MODEL, reasoning_effort="low")
    except TypeError:
        return groq.LLM(model=LLM_MODEL)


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
        import aiohttp

        async with aiohttp.ClientSession() as http:
            async with http.get(url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                body = (await resp.text())[:100].replace("\n", " ")
                logger.info(f"webhook check: status {resp.status}, body {body!r}")
    except Exception as e:
        logger.error(f"webhook check FAILED: {e!r}")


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
            import aiohttp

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

    asyncio.create_task(_webhook_selftest())
    llm_inst = _make_llm()
    asyncio.create_task(_llm_selftest(llm_inst))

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
