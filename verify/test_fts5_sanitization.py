"""Verify FTS5 query sanitization in SqliteRecallMemoryService.search_memory.

Regression guard for the 'unknown special query' bug — the model passed
a natural-language question containing '?' and FTS5's MATCH parser crashed.
Fix: wrap all queries as quoted phrases, escaping embedded quotes.

Three cases:
  A. Bare word ('hello') still matches — no regression.
  B. Question with '?' does not crash — the original bug.
  C. Question with embedded double-quotes does not crash — escape works.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from google.adk.sessions import Session
from google.genai import types
from google.adk.events import Event

from src.memory.recall import SqliteRecallMemoryService


def _mk_event(event_id: str, role: str, text: str) -> Event:
    return Event(
        id=event_id,
        author=role,
        content=types.Content(role=role, parts=[types.Part(text=text)]),
        timestamp=0.0,
    )


async def main() -> None:
    service = SqliteRecallMemoryService(db_path=":memory:")

    session = Session(
        app_name="test_app",
        user_id="test_user",
        id="s1",
        events=[
            _mk_event("e1", "user", "hello world from gulupgulup"),
            _mk_event("e2", "user", "I am applying for AI roles"),
        ],
        state={},
        last_update_time=0.0,
    )
    await service.add_session_to_memory(session)

    # A: bare word still matches
    resp = await service.search_memory(
        app_name="test_app", user_id="test_user", query="hello"
    )
    assert len(resp.memories) >= 1, "bare-word 'hello' should match"
    print("A pass: bare word matches")

    # B: '?' does not crash
    resp = await service.search_memory(
        app_name="test_app",
        user_id="test_user",
        query="What do you know about me so far?",
    )
    # No assertion on hit count — success is "no exception raised".
    print(f"B pass: '?' query returned {len(resp.memories)} hits without crash")

    # C: embedded '"' does not crash
    resp = await service.search_memory(
        app_name="test_app",
        user_id="test_user",
        query='did I say "hello"?',
    )
    print(
        f"C pass: embedded-quote query returned {len(resp.memories)} hits without crash"
    )


if __name__ == "__main__":
    asyncio.run(main())
