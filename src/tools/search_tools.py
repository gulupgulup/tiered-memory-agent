"""Recall search tool — paginated keyword search over past messages.

MemGPT paper §2.3 recall tier: the model calls this tool when the user
references something specific from an earlier conversation that isn't in
the <human> block. Results are paginated so the tool doesn't flood the
context with hits.
"""

from math import ceil

from google.adk.tools.tool_context import ToolContext

from src.config import settings

# Module-level ceiling on FAISS top_k for archival_search. Pagination
# operates over this bounded slice; scores below the top 50 semantic
# matches at demo scale are effectively noise.
_ARCHIVAL_MAX_HITS = 50

# Parity ceiling for recall_search. FTS5 can return arbitrarily many
# matching messages; capping here bounds the total pages the model
# can walk through.
_RECALL_MAX_HITS = 50

# Truncation length for the text_preview returned by archival_insert. Keeps
# the tool-response payload small so it doesn't bloat the model's context.
_PREVIEW_LEN = 80


async def recall_search(query: str, page: int, tool_context: ToolContext) -> dict:
    """Search the full log of past messages by keyword. Returns paginated results.

    Use this when the user references something specific from an earlier
    conversation that isn't in your <human> block (e.g. 'what did I say
    about the Micron interview last week?'). Results are keyword-ranked;
    if page 1 doesn't have what you need, request page 2.

    Args:
        query: Keyword or short phrase to search for.
        page: Page number (1-indexed). Each page returns up to 5 results.

    Returns:
        Success (hits): ``{"status": "success", "results": [...], "page": N,
            "total_pages": M, "total_results": T}``
        Success (no results on this page): ``{"status": "success",
            "results": [], "page": N, "total_pages": M, "total_results": T}``
            — either no hits at all (M=0) or requested page past the end (N>M).
        Error: ``{"status": "error", "error_message": "..."}``
    """

    # Input validation (Step 10 deferred concern: guard malformed args here
    # rather than let ADK raise before the tool body runs).
    if not query or not query.strip():
        return {
            "status": "error",
            "error_message": "query must be a non-empty string",
        }
    if not isinstance(page, int) or page < 1:
        return {
            "status": "error",
            "error_message": f"page must be a positive integer, got {page!r}",
        }

    response = await _search_memory(tool_context, query.strip())
    memories = response.memories[:_RECALL_MAX_HITS]

    page_size = settings.memory.recall.page_size
    total_results = len(memories)

    # Empty results: success, not error. Model needs to know "I searched
    # and found nothing" versus "I asked for a nonexistent page".
    if total_results == 0:
        return {
            "status": "success",
            "results": [],
            "page": 1,
            "total_pages": 0,
            "total_results": 0,
        }

    total_pages = ceil(total_results / page_size)

    start = (page - 1) * page_size
    end = start + page_size
    results = [
        {
            "author": entry.author,
            "timestamp": entry.timestamp,
            "text": entry.content.parts[0].text,
        }
        for entry in memories[start:end]
    ]

    return {
        "status": "success",
        "results": results,
        "page": page,
        "total_pages": total_pages,
        "total_results": total_results,
    }


async def _search_memory(tool_context: ToolContext, query: str):
    """Call the memory service. Prefer ToolContext.search_memory (public);
    fall back to the private _invocation_context reach if that helper isn't
    exposed in this ADK version. Bank the fallback in the fragility list
    if it triggers.
    """
    public = getattr(tool_context, "search_memory", None)
    if public is not None:
        return await public(query=query)
    ic = tool_context._invocation_context
    return await ic.memory_service.search_memory(
        app_name=ic.session.app_name,
        user_id=ic.session.user_id,
        query=query,
    )


def archival_insert(text: str, tool_context: ToolContext) -> dict:
    """Save a durable note to archival memory. Returns the assigned id.

    Use this for significant events, decisions, or milestones the user
    would want you to remember weeks from now — e.g. "finished the Micron
    phone screen, they asked about time series forecasting", "decided to
    drop Appier from my applications". Do NOT use for small talk, fleeting
    moods, or facts that belong as a short bullet in the <human> block
    (those go through core_memory_append instead).

    Notes are searchable by meaning via archival_search. One insert per
    distinct observation — don't bundle unrelated facts into one note.

    Args:
        text: The note to save, as a single sentence or short paragraph.

    Returns:
        Success: ``{"status": "success", "id": N, "text_preview": "..."}``
        Error:   ``{"status": "error", "error_message": "..."}``
    """
    # Late import breaks the search_tools <-> agent import cycle.
    from src.agent import archival_store

    if not text or not text.strip():
        return {
            "status": "error",
            "error_message": "text must be a non-empty string",
        }

    trimmed = text.strip()
    user_id = tool_context._invocation_context.session.user_id

    try:
        row_id = archival_store.insert(trimmed, user_id)
    except ValueError as exc:
        # Belt-and-braces: store's own guards. Shouldn't trigger given
        # the tool-boundary check above, but preserves the error surface
        # for future edits to either layer.
        return {"status": "error", "error_message": str(exc)}

    preview = (
        trimmed if len(trimmed) <= _PREVIEW_LEN else trimmed[:_PREVIEW_LEN] + "..."
    )
    return {"status": "success", "id": row_id, "text_preview": preview}


def archival_search(query: str, page: int, tool_context: ToolContext) -> dict:
    """Search archival memory by meaning. Returns paginated results.

    Use this when the user asks about a topic you might have saved a note
    on ("what did we discuss about my Micron prep?", "have I mentioned
    anything about Bayesian methods?"). Results are ranked by semantic
    similarity to the query, not keyword match.

    For questions about what the user *said* in past conversation, prefer
    recall_search instead — that searches the message log, not your notes.

    Args:
        query: A phrase or sentence describing what you're looking for.
            Semantic search works better with descriptive phrases than
            with single keywords.
        page: Page number (1-indexed). Each page returns up to 5 results.

    Returns:
        Success (hits): ``{"status": "success", "results": [...], "page": N,
            "total_pages": M, "total_results": T}``
            Each result is ``{"id": N, "text": "...", "created_at": "...",
            "score": F}`` — score is cosine similarity in [-1, 1].
        Success (no results on this page): same shape with ``results: []``
            — either no hits at all (M=0) or requested page past the end (N>M).
        Error: ``{"status": "error", "error_message": "..."}``
    """
    from src.agent import archival_store

    if not query or not query.strip():
        return {
            "status": "error",
            "error_message": "query must be a non-empty string",
        }
    if not isinstance(page, int) or page < 1:
        return {
            "status": "error",
            "error_message": f"page must be a positive integer, got {page!r}",
        }

    try:
        user_id = tool_context._invocation_context.session.user_id
        hits = archival_store.search(query.strip(), _ARCHIVAL_MAX_HITS, user_id)
    except ValueError as exc:
        return {"status": "error", "error_message": str(exc)}

    page_size = settings.memory.archival.page_size
    total_results = len(hits)

    if total_results == 0:
        return {
            "status": "success",
            "results": [],
            "page": page,
            "total_pages": 0,
            "total_results": 0,
        }

    total_pages = ceil(total_results / page_size)
    start = (page - 1) * page_size
    end = start + page_size

    return {
        "status": "success",
        "results": hits[start:end],
        "page": page,
        "total_pages": total_pages,
        "total_results": total_results,
    }
