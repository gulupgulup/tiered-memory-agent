"""Gradio ChatInterface for MemGPT-lite.

Per-visitor UUID user_id by default. MEMGPT_FIXED_USER_ID env var pins the
user_id across sessions (used for local demo recording where the §14
Session 1 → 2 → 3 flow needs stable core memory).

Per-visit fresh session_id. Input length + turn caps enforced in-responder.
No HITL confirmation UX yet — 18c auto-rejects pauses silently; 18d adds
the yes/no flow.

Run locally:  python -m app.gradio_app
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

# Three-line sys.path shim (project convention until pyproject.toml lands).
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import gradio as gr

from src.agent import build_runner, resume_turn, start_turn


# --- Demo-abuse caps -------------------------------------------------------
# Bounds per-visitor cost on a public HF Space. Local self-hosters can raise
# or remove; documented in README §Deployment.
_INPUT_MAX_CHARS = 4000
_TURN_CAP = 20

# --- User ID resolution ---------------------------------------------------
# Unset (default): each browser session gets a fresh UUID for cross-visitor
# isolation on the deployed Space.
# Set (e.g. "gulupgulup_demo"): pins user_id across all sessions — used for local
# demo recording where core memory needs to persist across §14 sessions.
_FIXED_USER_ID = os.environ.get("MEMGPT_FIXED_USER_ID")

# Debug mode: surface raw exception text in [error] replies. Off by default
# so recruiters don't see 'OperationalError: unknown special query' — that
# reads as broken software, not a considered demo. Local devs set
# MEMGPT_DEBUG=1 to get the real traceback text.
_DEBUG = os.environ.get("MEMGPT_DEBUG", "0") == "1"


def _error_message(exc: Exception) -> str:
    """Format an unexpected exception for the user, respecting _DEBUG."""
    if _DEBUG:
        return f"[error] {type(exc).__name__}: {exc}"
    return "[error] Something went wrong — please try again."


# --- Runner built once at import ------------------------------------------
_runner = build_runner()


def _initial_user_id() -> str:
    return _FIXED_USER_ID or str(uuid.uuid4())


def _initial_session_id() -> str:
    return str(uuid.uuid4())


# --- HITL confirmation reply matchers -------------------------------------
_YES_TOKENS = frozenset({"yes", "y"})
_NO_TOKENS = frozenset({"no", "n"})


def _is_yes(text: str) -> bool:
    return text.strip().lower() in _YES_TOKENS


def _is_no(text: str) -> bool:
    return text.strip().lower() in _NO_TOKENS


async def respond(
    message: str,
    history: list,
    user_id: str,
    session_id: str,
    turns_left: int,
    pending: dict | None,
) -> tuple[str, str, str, int, dict | None]:
    """One turn. Returns (reply, user_id, session_id, turns_left, pending).

    The last four are state updates written back to gr.State via
    additional_outputs. history is ignored — start_turn reads conversation
    context from the ADK session, not this list.

    If ``pending`` is non-None on entry, this call is treated as a response
    to a HITL confirmation prompt from the previous turn:
      - yes/y  → approve, resume, show model's reply, clear pending
      - no/n   → reject, resume, show model's reply, clear pending
      - other  → reject to close cleanly, then process message as fresh turn,
                 prepend a cancellation note
    """
    # Input length cap always applies, including to yes/no replies.
    if len(message) > _INPUT_MAX_CHARS:
        return (
            f"[error] Message too long ({len(message):,} chars). "
            f"Demo cap is {_INPUT_MAX_CHARS:,}. "
            "Reword or split into multiple messages.",
            user_id,
            session_id,
            turns_left,
            pending,
        )

    # --- Pending confirmation branch --------------------------------------
    if pending is not None:
        if _is_yes(message):
            try:
                reply = await resume_turn(_runner, pending, approved=True)
                if not reply:
                    reply = "[memory edit approved]"
            except Exception as exc:
                reply = _error_message(exc)
            return reply, user_id, session_id, turns_left, None

        if _is_no(message):
            try:
                reply = await resume_turn(_runner, pending, approved=False)
                if not reply:
                    reply = "[memory edit cancelled]"
            except Exception as exc:
                reply = f"[error] {type(exc).__name__}: {exc}"
            return reply, user_id, session_id, turns_left, None

        # Reply wasn't yes/no. Close the pending invocation cleanly (discard
        # its reply), then fall through to process the message as fresh.
        # Two LLM calls in this rare branch; safer than orphaning the
        # invocation and hoping ADK handles it on the next turn.
        try:
            await resume_turn(_runner, pending, approved=False)
        except Exception:
            pass  # best-effort cleanup; new turn takes precedence
        pending = None
        cancellation_note = (
            "_[cancelled pending memory edit — reply was not 'yes' or 'no']_\n\n"
        )
    else:
        cancellation_note = ""

    # --- Turn cap check (only gates fresh turns) --------------------------
    if turns_left <= 0:
        return (
            cancellation_note
            + "[error] Demo turn limit reached. This is a portfolio demo. "
            "To keep chatting, self-host from https://github.com/gulupgulup/tiered-memory-agent",
            user_id,
            session_id,
            turns_left,
            None,
        )

    # --- Fresh turn -------------------------------------------------------
    try:
        result = await start_turn(
            _runner, message, session_id=session_id, user_id=user_id
        )

        if result["pending"] is not None:
            # Paused. Compose the confirmation prompt from the model's partial
            # reply (if any) plus the pending hint. Store pending for the next turn.
            hint = result["pending"].get("hint") or "(no details provided by tool)"
            partial = f"{result['reply']}\n\n" if result["reply"] else ""
            reply = (
                cancellation_note
                + partial
                + "**Confirm memory edit? Reply 'yes' or 'no'.**\n\n"
                + hint
            )
            return reply, user_id, session_id, turns_left - 1, result["pending"]

        # No pause. Normal turn.
        reply = (
            result["reply"]
            or "[warn] no reply — model called tools without send_message."
        )
        return (
            cancellation_note + reply,
            user_id,
            session_id,
            turns_left - 1,
            None,
        )
    except Exception as exc:
        return (
            cancellation_note + f"[error] {type(exc).__name__}: {exc}",
            user_id,
            session_id,
            turns_left,
            pending,  # preserve pending on unexpected errors
        )


def _new_session() -> tuple[str, None, list]:
    """Handler for the New Session button. Returns (session_id, pending, chatbot_value).

    Fresh session_id → clean FIFO / session state. Cleared pending → no stale
    HITL invocation pointing at the previous session. Empty chatbot value →
    UI resets. user_id and turns_left are untouched by design (same visitor,
    same demo budget).
    """
    return str(uuid.uuid4()), None, []


with gr.Blocks(title="MemGPT-lite demo") as demo:
    user_id_state = gr.State(_initial_user_id)
    session_id_state = gr.State(_initial_session_id)
    turns_left_state = gr.State(_TURN_CAP)
    pending_state = gr.State(None)

    new_session_btn = gr.Button("New Session", variant="secondary", scale=0)

    chat_ui = gr.ChatInterface(
        fn=respond,
        title="MemGPT-lite",
        description=(
            "A minimal MemGPT implementation with three-tier memory "
            "(core / recall / archival). "
            f"Demo caps: {_INPUT_MAX_CHARS:,}-char messages, "
            f"{_TURN_CAP} turns per visitor. "
            "Click 'New Session' to start a fresh conversation with the same "
            "identity (demonstrates cross-session memory). "
            "Page reload = new visitor entirely."
        ),
        additional_inputs=[
            user_id_state,
            session_id_state,
            turns_left_state,
            pending_state,
        ],
        additional_outputs=[
            user_id_state,
            session_id_state,
            turns_left_state,
            pending_state,
        ],
    )

    new_session_btn.click(
        fn=_new_session,
        outputs=[session_id_state, pending_state, chat_ui.chatbot_value],
    )


if __name__ == "__main__":
    demo.launch()
