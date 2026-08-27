# Manual regression checks

Two known-fragile spots in the codebase are guarded by scripts in this
directory. Both were written in response to real bugs — the scripts exist
to catch regressions if either fix is accidentally reverted.

Neither is wired into a test runner. Run each directly:

```uv run python verify/verify_fts5_sanitization.py
uv run python verify/verify_hint_extraction.py```


A script is green if all its assertions print `pass`. Any `AssertionError`
indicates a regression — the traceback names the invariant that broke.

## What each script guards

**`verify_fts5_sanitization.py`** — `SqliteRecallMemoryService.search_memory`
in `src/memory/recall.py` wraps queries as quoted FTS5 phrases so that
LLM-generated natural-language questions (which often contain `?`, `-`, `"`,
and other FTS5 syntax characters) don't crash the MATCH parser. Regression:
"unknown special query" errors when the model calls `recall_search` with a
question-shaped query.

**`verify_hint_extraction.py`** — `_check_for_approval` in `src/agent.py`
extracts confirmation hints from ADK's nested `toolConfirmation` shape
inside `fc.args`. Regression: HITL confirmations render with
"(no details provided by tool)" instead of the tool's actual hint. Most
likely trigger for a regression is an ADK version bump that changes the
`toolConfirmation` field shape.

A future `pytest` suite would absorb these; keeping them as standalone
scripts is a scope decision for v1.