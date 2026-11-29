"""SQLite storage: call history (memory) + TTS audio cache (instant repeated lines)."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

DB_PATH = os.getenv("DB_PATH", "vns_calls.db")


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.execute("PRAGMA journal_mode=WAL")
    return c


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
