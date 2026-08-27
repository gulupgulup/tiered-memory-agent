"""Verify _check_for_approval extracts hint + payload from nested ADK shape.

Regression guard for the '(no details provided by tool)' bug in 19d-1a.
ADK nests confirmation data under fc.args['toolConfirmation'], not flat;
_check_for_approval was reading fc.args.get('hint') and getting empty.
Diagnostic that led to the fix: scratch/inspect_confirmation_args.py (removed).

Three assertions on the pending dict returned by start_turn after a
core_memory_replace triggers a pause:
  A. hint is a non-empty string
  B. hint contains 'Replace in' — the phrase from core_tools.py's hint template
  C. payload is a dict with section/old/new keys — extraction of the sibling
     field, guards against 'hint works but payload is still broken'
"""
from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

# OTel context leaks across short-lived asyncio scripts — disable for scratch.
os.environ["OTEL_SDK_DISABLED"] = "true"
# Force in-memory storage so we don't touch demo data.
os.environ["MEMGPT_STORAGE_MODE"] = "memory"

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.agent import build_runner, start_turn


async def main() -> None:
    runner = build_runner()
    user_id = f"verify_{uuid.uuid4().hex[:8]}"
    session_id = "verify_session"

    # Seed <human> so replace has something to target.
    await start_turn(
        runner,
        "Please remember: my favourite colour is blue.",
        session_id=session_id,
        user_id=user_id,
    )

    # Trigger the replace.
    result = await start_turn(
        runner,
        "Actually my favourite colour is green, not blue.",
        session_id=session_id,
        user_id=user_id,
    )

    pending = result["pending"]
    assert pending is not None, (
        "Expected replace to trigger a pause, but pending is None. "
        "The model probably didn't call core_memory_replace on this turn — "
        "re-run, or tighten the turn wording."
    )

    hint = pending.get("hint", "")
    payload = pending.get("payload", {})

    # A: hint is non-empty
    assert hint, f"Expected non-empty hint, got {hint!r}"
    print(f"A pass: hint is non-empty ({len(hint)} chars)")

    # B: hint contains the tool's template phrase
    assert "Replace in" in hint, (
        f"Expected hint to contain 'Replace in' (from core_tools.py template), "
        f"got: {hint!r}"
    )
    print(f"B pass: hint contains 'Replace in'")
    print(f"        hint = {hint!r}")

    # C: payload is a dict with expected keys
    assert isinstance(payload, dict), f"Expected payload dict, got {type(payload)}"
    for key in ("section", "old", "new"):
        assert key in payload, (
            f"Expected payload to have key {key!r}, got keys: {list(payload.keys())}"
        )
    print(f"C pass: payload has section/old/new")
    print(f"        payload = {payload!r}")


if __name__ == "__main__":
    asyncio.run(main())