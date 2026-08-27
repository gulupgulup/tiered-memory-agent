"""Archival storage: unbounded, semantically-searchable text.

MemGPT paper §2.3 archival tier: the model writes durable notes here via
``archival_insert`` and retrieves them via ``archival_search`` (Step 17
tools). Backed by SQLite for text + metadata and FAISS for the vector
index. Vectors come from ``src.memory.embeddings`` (Step 15), which
returns L2-normalized 384-dim float32; the FAISS ``IndexFlatIP`` search
therefore returns cosine similarity directly.

This module exposes ``ArchivalStore``, instantiated as a module-level
singleton in ``agent.py`` at Step 17 alongside ``session_service`` and
``memory_service``.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import faiss
import numpy as np
from pathlib import Path

from src.memory.embeddings import embed

_SCHEMA = """
CREATE TABLE IF NOT EXISTS archival (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    user_id    TEXT NOT NULL
);
"""
_INSERT = """
INSERT INTO archival (text, created_at, user_id)
VALUES (?, ?, ?)
"""
_LOOKUP_BY_IDS = "SELECT id, text, created_at, user_id FROM archival WHERE id IN ({})"


class ArchivalStore:
    """SQLite + FAISS archival storage. Persists across process restarts.

    SQLite holds the canonical text and metadata; FAISS holds vectors keyed
    by SQLite rowid via ``IndexIDMap``. Both files live under the resolved
    ``data/`` directory (see ``config.py``).
    """

    def __init__(
        self,
        db_path: str | Path,
        index_path: str | Path | None,
        dim: int,
    ) -> None:
        if str(db_path) == ":memory:":
            self._db_path = ":memory:"
        else:
            self._db_path = Path(db_path)
            self._db_path.parent.mkdir(parents=True, exist_ok=True)

        # index_path=None: non-persisted FAISS. Used with :memory: SQLite for
        # the storage_mode=memory branch — container sleep resets both.
        self._index_path = Path(index_path) if index_path is not None else None
        self._dim = dim

        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

        if self._index_path is not None and self._index_path.exists():
            self.index = faiss.read_index(str(self._index_path))
            if self.index.d != dim:
                raise ValueError(
                    f"index file {self._index_path} has dim={self.index.d}, "
                    f"but ArchivalStore was constructed with dim={dim}. "
                    f"Either the embedding model changed or paths got crossed."
                )
        else:
            self.index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))

    def insert(self, text: str, user_id: str) -> int:
        """Store a piece of text. Returns the assigned id.

        Order: embed → SQLite insert (get rowid) → FAISS add_with_ids →
        write index to disk. See ``differences_from_memgpt.md`` on the v1
        dual-write assumption (no crash-safety between the two commits).
        """
        if not text or not text.strip():
            raise ValueError("text must be a non-empty string")

        trimmed = text.strip()
        vector = embed(trimmed)  # shape (dim,), float32, L2-normalized

        # SQLite first. lastrowid gives us the AUTOINCREMENT id to key FAISS by.
        now = datetime.now(tz=timezone.utc).isoformat()
        cursor = self._conn.execute(_INSERT, (trimmed, now, user_id))
        self._conn.commit()
        row_id = cursor.lastrowid

        # FAISS second. add_with_ids wants 2D vectors and int64 ids.
        self.index.add_with_ids(
            vector.reshape(1, -1),
            np.array([row_id], dtype=np.int64),
        )
        if self._index_path is not None:
            faiss.write_index(self.index, str(self._index_path))

        return row_id

    def search(self, query: str, top_k: int, user_id: str) -> list[dict]:
        """Semantic search over stored text, restricted to ``user_id``.

        Returns hits sorted by score desc. Cosine similarity via FAISS
        ``IndexFlatIP`` on L2-normalized vectors; scores are in ``[-1, 1]``.

        User isolation is applied AFTER FAISS retrieval — top_k is drawn from
        the global index and then filtered down. May therefore return fewer
        than ``top_k`` hits even when more matching notes exist under other
        user_ids. See ``differences_from_memgpt.md`` on the archival user_id
        post-filter approach.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        if not user_id or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")

        # Empty index: FAISS.search on ntotal=0 returns arrays of -1 ids. Short-circuit.
        if self.index.ntotal == 0:
            return []

        vector = embed(query.strip())
        scores, ids = self.index.search(vector.reshape(1, -1), top_k)

        # scores and ids are shape (1, top_k). If ntotal < top_k, unused slots
        # come back as id=-1 and should be dropped.
        hits = [
            (int(row_id), float(score))
            for row_id, score in zip(ids[0], scores[0])
            if row_id != -1
        ]
        if not hits:
            return []

        # Bulk lookup so we do one SQL round-trip instead of one per hit.
        id_list = [row_id for row_id, _ in hits]
        placeholders = ",".join("?" for _ in id_list)
        cursor = self._conn.execute(_LOOKUP_BY_IDS.format(placeholders), id_list)
        rows = {row[0]: row for row in cursor}  # id -> (id, text, created_at, user_id)

        # Preserve FAISS's rank order (scores desc); attach text and metadata;
        # filter out hits belonging to other users (post-filter isolation).
        return [
            {
                "id": row_id,
                "text": rows[row_id][1],
                "created_at": rows[row_id][2],
                "score": score,
            }
            for row_id, score in hits
            if row_id in rows and rows[row_id][3] == user_id
        ]

    def close(self) -> None:
        """Release the SQLite connection. FAISS index is GC'd with the object."""
        self._conn.close()
