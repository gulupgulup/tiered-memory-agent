"""Recall storage: every user/model text message the system has ever seen.

MemGPT paper §2.3 recall tier: keyword-searchable log of all messages,
persisted across sessions. Backed by SQLite + FTS5 (stdlib for SQLite, no
extra dependency for FTS5 — it's compiled into most sqlite3 builds).

This module exposes ``SqliteRecallMemoryService``, a subclass of ADK's
``BaseMemoryService``. Wiring into the ``Runner`` happens in Step 12; the
service can be exercised in isolation before then via its two public methods.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from google.adk.memory import BaseMemoryService
from google.adk.memory.base_memory_service import SearchMemoryResponse, MemoryEntry
from google.adk.sessions import Session
from google.genai import types


# Roles we ingest. Tool-call and tool-response events are filtered out because
# their text payload is JSON, not natural language, and clutters keyword search.
_INGESTED_ROLES = ("user", "model")

_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS recall USING fts5(
    event_id UNINDEXED,
    app_name UNINDEXED,
    user_id  UNINDEXED,
    session_id UNINDEXED,
    author   UNINDEXED,
    ts       UNINDEXED,
    text,
    tokenize = 'porter unicode61'
);
"""

# FTS5 virtual tables cannot declare a PRIMARY KEY, so INSERT OR IGNORE on
# event_id is not available directly. Dedup is enforced by a pre-check:
# SELECT 1 FROM recall WHERE event_id = ? LIMIT 1. FTS5 handles this quickly.
_DEDUP_QUERY = "SELECT 1 FROM recall WHERE event_id = ? LIMIT 1"

_INSERT = """
INSERT INTO recall (event_id, app_name, user_id, session_id, author, ts, text)
VALUES (?, ?, ?, ?, ?, ?, ?)
"""

# FTS5 MATCH does the keyword search; ORDER BY rank gives BM25-ranked results.
_SEARCH = """
SELECT author, ts, text
FROM recall
WHERE app_name = ? AND user_id = ? AND recall MATCH ?
ORDER BY rank
"""


def _stringify_ts(ts) -> str:
    """Coerce an Event timestamp to an ISO 8601 string for storage.

    ADK's ``Event.timestamp`` accepts floats (epoch seconds), but
    ``MemoryEntry.timestamp`` is a required string field. Normalise at
    ingestion so retrieval doesn't have to convert.
    """
    if isinstance(ts, str):
        return ts
    if isinstance(ts, datetime):
        return ts.isoformat()
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    return str(ts)


class SqliteRecallMemoryService(BaseMemoryService):
    """SQLite+FTS5-backed recall storage. Persists across process restarts."""

    def __init__(self, db_path: str | Path) -> None:
        if str(db_path) == ":memory:":
            self._db_path = ":memory:"
        else:
            self._db_path = Path(db_path)
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False lets the same connection be used from the
        # ADK event loop across coroutines. Writes are serialised by SQLite's
        # own locking; fine for single-user demo scale.
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    async def add_session_to_memory(self, session: Session) -> None:
        """Ingest every user/model text event in the session. Idempotent."""
        rows = []
        for event in session.events:
            if event.content is None or not event.content.parts:
                continue
            if event.content.role not in _INGESTED_ROLES:
                continue
            text = event.content.parts[0].text
            if not text or not text.strip():
                continue

            # Dedup: skip if event_id already stored.
            existing = self._conn.execute(_DEDUP_QUERY, (event.id,)).fetchone()
            if existing is not None:
                continue

            rows.append(
                (
                    event.id,
                    session.app_name,
                    session.user_id,
                    session.id,
                    event.content.role,
                    _stringify_ts(event.timestamp),
                    text,
                )
            )

        if not rows:
            return
        self._conn.executemany(_INSERT, rows)
        self._conn.commit()

    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
        """Keyword-search past messages for this (app_name, user_id) pair.

        Uses FTS5 MATCH with BM25 ranking. Query syntax is FTS5's own — bare
        words are AND-ed, quoted phrases match literally, etc. No pagination
        here; the ``recall_search`` tool in Step 14 handles that.
        """
        # Guard against empty query, which raises in FTS5.
        if not query or not query.strip():
            return SearchMemoryResponse(memories=[])
                # FTS5 treats several characters as syntax (?, -, ", *, :, (, )).
        # LLM-generated queries pass natural-language questions verbatim, so
        # wrap the whole string as a quoted phrase to defuse punctuation.
        # Trade-off: loses per-term BM25 ranking benefits. Acceptable at
        # demo scale — the model isn't crafting FTS5 syntax on purpose.
        # Regression check: scratch/verify_fts5_sanitization.py
        safe_query = '"' + query.replace('"', '""') + '"'

        cursor = self._conn.execute(_SEARCH, (app_name, user_id, safe_query))
        memories = [
            MemoryEntry(
                author=author,
                content=types.Content(role=author, parts=[types.Part(text=text)]),
                timestamp=ts,
            )
            for author, ts, text in cursor
        ]
        return SearchMemoryResponse(memories=memories)
