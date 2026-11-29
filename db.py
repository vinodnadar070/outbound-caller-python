"""SQLite storage for the VNS Creatives caller.

Tables:
  calls      call history (memory for the next call to the same number)
  tts_cache  audio for lines that were already spoken (instant repeats)
  faq        ready answers for common questions + the introduction (no LLM call needed)
  questions  every caller utterance and who answered it ("faq:<tag>", "intro" or "llm"),
             so you can see which questions still go to the LLM and add them to the faq

Run `python db.py report` to see the FAQ and the most common LLM-handled questions.
Run `python db.py reseed` to overwrite the faq rows with the defaults below.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import time

DB_PATH = os.getenv("DB_PATH", "vns_calls.db")


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.execute("PRAGMA journal_mode=WAL")
    return c


# --- Default FAQ -------------------------------------------------------------------
# (tag, lang, regex pattern, answer). The pattern is matched case-insensitively against
# the caller's sentence. A FAQ answer is used only when exactly ONE tag matches, so a
# question that touches two topics falls through to the LLM.
# The "intro" row has no pattern: it is spoken right after the caller agrees to talk.
DEFAULT_FAQ: list[tuple[str, str, str, str]] = [
    # ---------------- English ----------------
    (
        "intro", "en", "",
        "Great! VNS Creatives is a creative studio based in Mumbai. "
        "We make product images, animations and VFX videos for social media and websites, "
        "with a really professional finish. "
        "Do you have a product you're looking to promote?",
    ),
    (
        "services", "en",
        r"\b(what (do|does) (you|your company|vns|the company)( guys)? (do|offer|make|provide|create)"
        r"|what (services|kind of (work|services))"
        r"|(what|which) (is|are) (vns|your company|this company)"
        r"|what is this (call )?(about|regarding)"
        r"|tell me (about|more about) (your|the) (company|vns|services)"
        r"|which company)\b",
        "VNS Creatives is a creative studio in Mumbai. We make product images, animations "
        "and VFX videos for social media and websites, with a professional finish.",
    ),
    (
        "location", "en",
        r"\b(where (are|is) (you|your|vns)|where'?s (your|the)"
        r"|where (do you|you) (guys )?(work|operate|sit)"
        r"|which (city|place|area)"
        r"|where.*(based|located)|(based|located) (in|at|where)"
        r"|your (location|office|address))\b",
        "We're based in Mumbai, and we work from our own studio there.",
    ),
    (
        "pricing", "en",
        r"\b(prices?|pricing|costs?|charges?|rates?|quotes?|quotation|how much(?! time)|expensive|fees?)\b",
        "It depends on how many products and shots, and how realistic you want it. "
        "The team can give you a proper quote once they know what you need.",
    ),
    (
        "timeline", "en",
        r"\b(how long|turnaround|delivery time|how many (days|weeks|months)|how (soon|fast|quickly)"
        r"|time (does|will|would) (it|that|this) take|how much time)\b",
        "It depends on the product and how detailed you want it. "
        "The team can confirm a proper timeline once they understand your need.",
    ),
    (
        "portfolio", "en",
        r"\b(portfolio|samples?|previous work|past work|your work|show (me )?(some )?(of )?(your )?work"
        r"|examples?|showreel|reel)\b",
        "Sure, I'll note that and the team can send some of our work on WhatsApp or email. "
        "Which would you prefer?",
    ),
    (
        "brands", "en",
        r"\b((which|what|any|your) (brands|clients|companies)"
        r"|who (have|did|do) you (worked|work)"
        r"|worked with (any|which|whom|who))\b",
        "We've worked on projects with brands like Dove, Vivo and Blur India, "
        "though some of our work is confidential.",
    ),
    (
        "process", "en",
        r"\b(process|how (does|do|will) (it|this|that|the work|things|these things) work"
        r"|how (do|will) you (make|create|do|build)|elaborate|step by step)\b",
        "First you share the product and your idea. We plan the concept, build and light the "
        "product on computer, animate it, and deliver the final images or videos.",
    ),
    (
        "ai_check", "en",
        r"\b(are you (an? )?(ai|a\.i\.|robot|bot|machine|real|human|person)"
        r"|is this (an? )?(ai|robot|bot|recording|machine)"
        r"|am i (talking|speaking) (to|with) (an? )?(ai|robot|bot|machine|human|person|real)"
        r"|real person|real human)\b",
        "I'm an AI assistant calling on behalf of VNS Creatives. "
        "If you'd like, I can connect you with a human team member.",
    ),
    # ---------------- Hindi (Devanagari, everyday English words mixed in) ----------------
    (
        "intro", "hi", "",
        "बढ़िया! VNS Creatives Mumbai का एक creative studio है। "
        "हम social media और websites के लिए product images, animations और VFX videos बनाते हैं, "
        "बिल्कुल professional finish के साथ। "
        "आपका कोई product है जिसे आप promote करना चाहते हैं?",
    ),
    (
        "services", "hi",
        r"(क्या\s*(करते|बनाते|काम\s*करते|सर्विस)|कौन\s*सी?\s*(company|कंपनी)"
        r"|किस\s*(company|कंपनी|बारे)|(company|कंपनी)\s*के\s*बारे)",
        "VNS Creatives Mumbai का एक creative studio है। "
        "हम social media और websites के लिए product images, animations और VFX videos बनाते हैं।",
    ),
    (
        "location", "hi",
        r"(कहाँ|कहां)",
        "हम Mumbai में हैं, और हमारा अपना studio है।",
    ),
    (
        "pricing", "hi",
        r"(कीमत|रेट|चार्ज|पैसे|खर्च|खर्चा|कॉस्ट|प्राइस|cost|price|charges?|rates?|quote|fees?)",
        "ये इस पर depend करता है कि कितने products और shots हैं और कितना realistic चाहिए। "
        "Team आपकी need समझकर proper quote दे देगी।",
    ),
    (
        "timeline", "hi",
        r"(कितना\s*(time|टाइम|समय|दिन)|कितने\s*(दिन|हफ्ते|महीने)|कब\s*तक|कितनी\s*देर|turnaround|delivery)",
        "ये product और काम कितना detailed है उस पर depend करता है। "
        "Team सब समझकर proper timeline confirm कर देगी।",
    ),
    (
        "portfolio", "hi",
        r"(portfolio|पोर्टफोलियो|samples?|सैंपल|पुराना\s*काम|पहले\s*का\s*काम|काम\s*दिखा|examples?|उदाहरण)",
        "ज़रूर, मैं note कर लेती हूँ, team आपको कुछ काम WhatsApp या email पर भेज देगी। "
        "आपको कौन सा ठीक रहेगा?",
    ),
    (
        "brands", "hi",
        r"(कौन\s*(से|सी)?\s*(brands?|ब्रांड|clients?|क्लाइंट)"
        r"|किन\s*(brands?|ब्रांड|कंपनियों|clients?|क्लाइंट)|किसके\s*साथ)",
        "हमने Dove, Vivo और Blur India जैसे brands के projects पर काम किया है। "
        "कुछ काम confidential भी है।",
    ),
    (
        "process", "hi",
        r"(कैसे\s*(काम|होता|करते|बनता|बनाते)|process|प्रोसेस)",
        "पहले आप product और अपना idea share करते हैं। हम concept बनाते हैं, product को computer पर "
        "बनाकर animate करते हैं और final images या videos दे देते हैं।",
    ),
    (
        "ai_check", "hi",
        r"((AI|एआई|रोबोट|robot|bot|मशीन|इंसान|असली|human)\s*(हो|हैं|है)"
        r"|(क्या\s*आप|आप)\s*(AI|एआई|रोबोट|robot|असली|real|इंसान))",
        "मैं VNS Creatives की तरफ से call कर रही AI assistant हूँ। "
        "चाहें तो मैं आपको team के किसी member से connect कर सकती हूँ।",
    ),
]


def init_db() -> None:
    with _conn() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS calls(
                id INTEGER PRIMARY KEY, phone TEXT, name TEXT, company TEXT,
                ended_at TEXT, language TEXT, notes TEXT, transcript TEXT, ts REAL)"""
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_calls_phone ON calls(phone)")
        c.execute(
            """CREATE TABLE IF NOT EXISTS tts_cache(
                key TEXT PRIMARY KEY, audio BLOB, hits INTEGER DEFAULT 0, ts REAL)"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS faq(
                id INTEGER PRIMARY KEY,
                tag TEXT NOT NULL,
                lang TEXT NOT NULL,
                pattern TEXT NOT NULL DEFAULT '',
                answer TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                UNIQUE(tag, lang))"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS questions(
                id INTEGER PRIMARY KEY, ts REAL, phone TEXT, lang TEXT,
                text TEXT, handled_by TEXT)"""
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_questions_by ON questions(handled_by)")
        # Seed defaults. INSERT OR IGNORE keeps any edits you made to existing rows.
        c.executemany(
            "INSERT OR IGNORE INTO faq(tag,lang,pattern,answer) VALUES(?,?,?,?)",
            DEFAULT_FAQ,
        )


# --- Calls (memory) ----------------------------------------------------------------
def save_call(r: dict) -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO calls(phone,name,company,ended_at,language,notes,transcript,ts)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (
                r.get("phone"),
                r.get("name"),
                r.get("company"),
                r.get("ended_at"),
                r.get("language"),
                json.dumps(r.get("notes", {}), ensure_ascii=False),
                json.dumps(r.get("transcript", []), ensure_ascii=False),
                time.time(),
            ),
        )


def last_call_summary(phone: str | None) -> str:
    if not phone:
        return ""
    with _conn() as c:
        row = c.execute(
            "SELECT ended_at, language, notes FROM calls WHERE phone=? ORDER BY ts DESC LIMIT 1",
            (phone,),
        ).fetchone()
    if not row:
        return ""
    return f"Last call {row[0]}, language {row[1]}, notes {row[2]}"


# --- FAQ + question log ------------------------------------------------------------
def faq_all() -> list[tuple[str, str, str, str]]:
    """Active FAQ rows as (tag, lang, pattern, answer)."""
    with _conn() as c:
        return c.execute(
            "SELECT tag, lang, pattern, answer FROM faq WHERE active=1 ORDER BY id"
        ).fetchall()


def faq_upsert(tag: str, lang: str, pattern: str, answer: str) -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO faq(tag,lang,pattern,answer) VALUES(?,?,?,?)"
            " ON CONFLICT(tag,lang) DO UPDATE SET"
            " pattern=excluded.pattern, answer=excluded.answer, active=1",
            (tag, lang, pattern, answer),
        )


def log_question(phone: str | None, lang: str, text: str, handled_by: str) -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO questions(ts,phone,lang,text,handled_by) VALUES(?,?,?,?,?)",
            (time.time(), phone, lang, text, handled_by),
        )


def top_llm_questions(limit: int = 30) -> list[tuple[str, int]]:
    with _conn() as c:
        return c.execute(
            "SELECT text, COUNT(*) n FROM questions WHERE handled_by='llm'"
            " GROUP BY lower(text) ORDER BY n DESC, MAX(ts) DESC LIMIT ?",
            (limit,),
        ).fetchall()


# --- TTS cache ---------------------------------------------------------------------
def tts_key(voice: str, text: str) -> str:
    return hashlib.sha1(f"{voice}|{text}".encode("utf-8")).hexdigest()


def tts_get(key: str) -> bytes | None:
    with _conn() as c:
        row = c.execute("SELECT audio FROM tts_cache WHERE key=?", (key,)).fetchone()
        if row:
            c.execute("UPDATE tts_cache SET hits=hits+1 WHERE key=?", (key,))
            return row[0]
    return None


def tts_put(key: str, audio: bytes) -> None:
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO tts_cache(key,audio,ts) VALUES(?,?,?)",
            (key, audio, time.time()),
        )


# --- Small CLI ---------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "reseed":
        for row in DEFAULT_FAQ:
            faq_upsert(*row)
        print(f"reseeded {len(DEFAULT_FAQ)} faq rows")
    else:
        print("FAQ rows:")
        for tag, lang, pattern, answer in faq_all():
            print(f"  [{lang}] {tag}: {answer[:70]}")
        print("\nMost common questions that went to the LLM:")
        for text, n in top_llm_questions():
            print(f"  {n:>3}x  {text}")
