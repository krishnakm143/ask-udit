"""SQLite persistence: leads, conversation log (PII-redacted) and admin stats."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    session_id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    last_at REAL NOT NULL,
    turns INTEGER NOT NULL DEFAULT 0,
    channel TEXT DEFAULT 'web'
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL,
    intent TEXT,
    guard TEXT,
    mode TEXT,
    sources TEXT,
    trace TEXT,
    latency_ms REAL
);
CREATE INDEX IF NOT EXISTS ix_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS leads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    company TEXT,
    role TEXT,
    message TEXT,
    source TEXT,
    session_id TEXT
);
"""


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.execute("PRAGMA journal_mode=WAL") if self.path != ":memory:" else None
            self._conn.commit()

    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False

    # ------------------------------------------------------------------ conversations
    def log_turn(
        self,
        session_id: str,
        user_text: str,
        answer: str,
        *,
        intent: str | None,
        guard: str | None,
        mode: str,
        sources: list[dict],
        trace: list[dict],
        latency_ms: float,
        channel: str = "web",
    ) -> None:
        """Log one turn. Callers must pass already-redacted text (no emails/phones outside `leads`)."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO conversations(session_id, created_at, last_at, turns, channel) VALUES (?,?,?,1,?) "
                "ON CONFLICT(session_id) DO UPDATE SET last_at=excluded.last_at, turns=turns+1",
                (session_id, now, now, channel),
            )
            self._conn.execute(
                "INSERT INTO messages(session_id, role, content, created_at, intent, guard, mode) VALUES (?,?,?,?,?,?,?)",
                (session_id, "user", user_text, now, intent, guard, mode),
            )
            self._conn.execute(
                "INSERT INTO messages(session_id, role, content, created_at, intent, guard, mode, sources, trace, latency_ms) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (session_id, "assistant", answer, now, intent, guard, mode, json.dumps(sources), json.dumps(trace), latency_ms),
            )
            self._conn.commit()

    def history(self, session_id: str, limit: int = 40) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, limit)
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def conversations(self, limit: int = 50) -> list[dict]:
        with self._lock:
            convs = self._conn.execute(
                "SELECT session_id, created_at, last_at, turns, channel FROM conversations ORDER BY last_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for c in convs:
                msgs = self._conn.execute(
                    "SELECT role, content, created_at, intent, guard, mode, sources, trace, latency_ms FROM messages "
                    "WHERE session_id=? ORDER BY id",
                    (c["session_id"],),
                ).fetchall()
                out.append(
                    {
                        **dict(c),
                        "messages": [
                            {
                                **{k: m[k] for k in ("role", "content", "created_at", "intent", "guard", "mode", "latency_ms")},
                                "sources": json.loads(m["sources"]) if m["sources"] else [],
                                "trace": json.loads(m["trace"]) if m["trace"] else [],
                            }
                            for m in msgs
                        ],
                    }
                )
        return out

    # ------------------------------------------------------------------ leads
    def add_lead(self, *, name: str, email: str, company: str | None, role: str | None, message: str | None,
                 source: str, session_id: str | None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO leads(created_at, name, email, company, role, message, source, session_id) VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), name, email, company, role, message, source, session_id),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def leads(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM leads ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        with self._lock:
            n_conv = self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            n_msg = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            n_leads = self._conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
            users = self._conn.execute("SELECT content, intent, guard FROM messages WHERE role='user'").fetchall()
            lat = self._conn.execute(
                "SELECT AVG(latency_ms), MAX(latency_ms) FROM messages WHERE role='assistant' AND latency_ms IS NOT NULL"
            ).fetchone()
            modes = self._conn.execute(
                "SELECT mode, COUNT(*) FROM messages WHERE role='assistant' GROUP BY mode"
            ).fetchall()
        questions = Counter(_normalise_question(u["content"]) for u in users if len(u["content"]) < 300)
        intents = Counter(u["intent"] or "unknown" for u in users)
        guards = Counter(u["guard"] or "ok" for u in users)
        return {
            "conversations": n_conv,
            "messages": n_msg,
            "leads": n_leads,
            "top_questions": [{"question": q, "count": c} for q, c in questions.most_common(8)],
            "intents": dict(intents.most_common()),
            "guard_verdicts": dict(guards.most_common()),
            "avg_latency_ms": round(lat[0] or 0.0, 1),
            "max_latency_ms": round(lat[1] or 0.0, 1),
            "modes": {m[0]: m[1] for m in modes},
        }


def _normalise_question(text: str) -> str:
    t = re.sub(r"\s+", " ", text.strip().lower())
    return t.rstrip("?!. ")[:120]
