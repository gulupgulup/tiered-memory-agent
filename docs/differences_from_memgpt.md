# Differences from the MemGPT paper

This document catalogues the deliberate differences between this repo
(MemGPT-lite) and the MemGPT paper (Packer et al., 2023 — arXiv:2310.08560).
Every difference is a scope decision, not an oversight. Items marked *not
implemented* are listed in the README's Future Work section.

Sections follow the paper's numbering so cross-referencing is straightforward.

---

## §2.1 Main context — three-section structure

**Paper.** Main context has three contiguous sections: system instructions
(read-only), working context (read/write via tools), and a FIFO queue.

**This repo.** Kept as-is. System instructions come from `prompts/system.md`;
working context is injected each turn by a `before_model_callback`; the FIFO
queue is ADK's `session.events`.

**Why.** The three-section split is the paper's core structural claim and
carries the memory-tier taxonomy that the whole design rests on.

---

## §2.1 FIFO queue

**Paper.** An append-only rolling log of messages, tool calls, and tool
results. Index 0 is reserved for a recursive summary of everything evicted
from the queue.

**This repo.** Realized as ADK's `session.events`, which is already an
append-only event log covering the same event types. No index-0 summary slot
is reserved; the log grows unbounded within a session.

**Why.** `session.events` is exactly the abstraction the paper's queue names,
so re-implementing it would duplicate ADK infrastructure. The reserved
summary slot is only meaningful once eviction exists (see §2.2), which this
repo does not implement.

---

## §2.1 Working context (core memory)

**Paper.** Small, fixed-size unstructured text sections for persona and human
facts, always visible in the prompt, edited only via tool calls.

**This repo.** Kept. Backed by ADK `session.state` under the keys
`user:core:persona` and `user:core:human` (the `user:` prefix follows ADK's
convention for user-scoped persistent state). The `core_memory_append` and
`core_memory_replace` tools are the only edit surface.

**Why.** This is the mechanism that gives the LLM a persistent sense of who
it's talking to across turns, and it is the tier most visibly load-bearing
for the demo.

---

## §2.2 Queue Manager — eviction and recursive summarization

**Paper.** The Queue Manager monitors prompt-token count, injects a "memory
pressure" warning around 70% of the context window, and at ~100% evicts a
batch of old events and regenerates a recursive summary via
`LLM(old_summary + evicted_batch) → new_summary`.

**This repo.** Not implemented. `session.events` grows unbounded; there is
no token counter, no warning threshold, no flush threshold, and no
summarization pass.

**Why.** Scope discipline. The eviction-and-summarization loop is the
paper's most complex moving part and requires a working token counter,
threshold tuning, and a separate LLM call path. Deferring it lets the rest
of the memory taxonomy ship cleanly. Sliding-window mitigation via
`ContextFilterPlugin(num_invocations_to_keep=N)` is available as a stopgap
if a demo conversation ever exceeds the window.

---

## §2.2 Function Executor

**Paper.** A dedicated component parses the LLM's tool calls, validates
arguments, executes tools, and feeds results (or errors) back into main
context as new events.

**This repo.** Realized as ADK's `Runner`. The Runner already does argument
parsing, tool dispatch, and result-event insertion; every tool in this repo
follows the dict-return contract (`{"status": ..., ...}`) so error paths
surface as normal tool-result events the model can react to on the next turn.

**Why.** The Runner is the exact abstraction the paper names. No custom
executor code is required or justified.

---

## §2.2 request_heartbeat control flow

**Paper.** The LLM can set `request_heartbeat=true` on a tool call to
signal that another inference step should follow without waiting for a user
message, enabling multi-step tool chains within a single logical turn.

**This repo.** Not implemented. Every tool call is treated as an implicit
chain until `send_message` fires, which terminates the turn via
`tool_context.actions.end_of_agent = True`.

**Why.** Multi-tool turns already work within a single invocation — the
model can call `core_memory_append` and then `send_message` in the same
turn. Explicit heartbeat semantics are only needed for chains that span
multiple invocations, which no current tool requires.

---

## §2.3 External context — recall and archival storage

**Paper.** Recall storage holds every message the system has ever seen,
searchable by keyword. Archival storage holds arbitrary long-form text
objects, searchable semantically via embeddings. Both are accessed via
paginated search tools.

**This repo.** Kept. Recall is a custom `BaseMemoryService` subclass
(`SqliteRecallMemoryService`) backed by SQLite + FTS5 with porter +
unicode61 tokenization; deduplication is a pre-insert event_id check
because FTS5 virtual tables do not support `INSERT OR IGNORE`. Archival is
an `ArchivalStore` class wrapping SQLite (for note text and metadata) and
a FAISS `IndexIDMap(IndexFlatIP(dim))` for the vector index, with
embeddings from `sentence-transformers/all-MiniLM-L6-v2` normalized at
encode time so inner product reads as cosine similarity. Both search
tools return paginated results per the paper's Figure 6 format. Coverage
and durability caveats follow below.

**Why.** The tier taxonomy is the design point; the storage backends are
implementation choices sized for a single-user demo. SQLite avoids running
a separate database service; FTS5 is stdlib; FAISS is CPU-fast and
serverless.

---

## §2.3 Recall coverage — user messages only

**Paper.** The Queue Manager writes both incoming user messages and
generated LLM outputs to recall storage, so recall search can retrieve
either side of a past exchange.

**This repo.** The `SqliteRecallMemoryService` ingest filter accepts
events with role `user` or `model` and non-empty text. In practice,
agent replies are authored inside the `send_message` tool's
`function_call.args["message"]` field rather than as top-level model text
events, so the filter skips them and recall stores user turns only.

**Why.** Routing every reply through `send_message` is a deliberate design
choice — it keeps the "end the turn" decision explicit and forces the
model to treat replies as first-class tool calls. Widening the ingest
filter to also pull agent replies out of `send_message` args is a small
code delta rather than a structural change, and is preserved here rather
than shipped because agent replies are typically longer and more
vocabulary-varied than user turns. Under BM25 ranking, widening risks
agent replies dominating top-k over the shorter, higher-signal user
utterances that the demo scenarios are built around.

The widening delta, if applied, replaces the current single-source text
extraction with a fallback:

    text = ""
    if event.content and event.content.parts:
        for part in event.content.parts:
            if getattr(part, "text", None):
                text = part.text
                break
            fc = getattr(part, "function_call", None)
            if fc is not None and fc.name == "send_message":
                text = fc.args.get("message", "")
                break

---

## §2.3 Archival dual-write is not crash-safe

**Paper.** Does not specify storage-level durability guarantees for
archival writes.

**This repo.** `ArchivalStore.insert()` commits to SQLite first, then
calls `IndexIDMap.add_with_ids` on the FAISS index, then writes the index
to disk via `faiss.write_index`. A crash between the SQLite commit and
the FAISS write would leave the two stores divergent: the note text would
exist in SQLite, but the corresponding vector would not exist in the
persisted index, making the note unfindable via `archival_search`.

**Why.** At demo scale the failure window is microseconds and the impact
is limited to a single note. A production implementation would either
wrap both writes in a single atomic operation (e.g. a write-ahead log the
store replays on startup), or reconstruct the FAISS index from SQLite on
load, treating the on-disk `.faiss` file as a cache rather than a source
of truth. Neither is in scope here. Loud failure is preferred over silent
recovery, so no compensation logic is attempted at write time.

---

## §2 Control flow — event parser for non-user events

**Paper.** The event parser dispatches inference on user messages, system
alerts (e.g. memory-pressure warnings), tool results, and timed triggers.

**This repo.** Not implemented beyond user messages. Only user input
triggers inference; there are no scheduled events, no memory-pressure
alerts (there is no memory-pressure logic to alert about — see §2.2), and
no other synthetic event sources.

**Why.** Scope discipline. The other event sources exist to serve
subsystems this repo does not yet include (eviction, timed reminders).

---

## Addition — human-in-the-loop on destructive edits

**Paper.** Does not specify user confirmation on core memory edits.

**This repo.** `core_memory_replace` pauses the invocation and requires
explicit user approval before mutating a core memory block.
`core_memory_append` and (later) `archival_insert` do not — appends are
additive and archival entries are easy to search out afterwards.

**Why.** A wrong replace silently rewrites a fact the user already told
the assistant, which is the failure mode most likely to erode trust in the
memory system. The confirmation prompt costs one round-trip on a rare
operation and makes the guarantee visible.