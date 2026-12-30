"""Persistent local Vector Database backed by SQLite + NumPy L2-normalized dense embeddings.

Stores chunks, JSON metadata, and packed float32 embedding blobs in SQLite while keeping an
in-memory NumPy matrix cache for sub-millisecond exact cosine similarity search and clean JSON
export for browser-side vector search demos.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from biomed_agent.rag.chunker import Chunk


class SQLiteVectorStore:
    """Zero-framework persistent local Vector DB with exact cosine similarity search."""

    def __init__(self, db_path: str | Path = ":memory:", dim: int = 256) -> None:
        self.db_path = str(db_path)
        self.dim = dim
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self._reload_cache()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    citation_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_domain ON chunks(domain)"
            )

    def _reload_cache(self) -> None:
        rows = self._conn.execute(
            """
            SELECT chunk_id, doc_id, title, domain, source_type, citation_id,
                   chunk_index, text, metadata_json, dim, embedding
            FROM chunks
            ORDER BY doc_id, chunk_index
            """
        ).fetchall()

        chunks: list[Chunk] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            chunks.append(
                Chunk(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    title=row["title"],
                    domain=row["domain"],
                    source_type=row["source_type"],
                    citation_id=row["citation_id"],
                    chunk_index=row["chunk_index"],
                    text=row["text"],
                    metadata=json.loads(row["metadata_json"]),
                )
            )
            vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            vectors.append(vec)
            self.dim = int(row["dim"])

        self._chunks = chunks
        if vectors:
            self._matrix = np.vstack(vectors).astype(np.float32)
        else:
            self._matrix = np.zeros((0, self.dim), dtype=np.float32)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def count(self) -> int:
        return len(self._chunks)

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> int:
        """Insert or update chunks and their L2-normalized float32 embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embedding vectors.")
        if not chunks:
            return 0

        emb_array = np.asarray(embeddings, dtype=np.float32)
        self.dim = int(emb_array.shape[1])

        records = [
            (
                c.chunk_id,
                c.doc_id,
                c.title,
                c.domain,
                c.source_type,
                c.citation_id,
                c.chunk_index,
                c.text,
                json.dumps(c.metadata, default=str),
                self.dim,
                emb_array[i].tobytes(),
            )
            for i, c in enumerate(chunks)
        ]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, title, domain, source_type, citation_id,
                    chunk_index, text, metadata_json, dim, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    doc_id=excluded.doc_id,
                    title=excluded.title,
                    domain=excluded.domain,
                    source_type=excluded.source_type,
                    citation_id=excluded.citation_id,
                    chunk_index=excluded.chunk_index,
                    text=excluded.text,
                    metadata_json=excluded.metadata_json,
                    dim=excluded.dim,
                    embedding=excluded.embedding
                """,
                records,
            )
        self._reload_cache()
        return len(records)

    def search_vector(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 5,
        domain: str = "",
    ) -> list[tuple[Chunk, float]]:
        """Exact cosine similarity search over L2-normalized embeddings."""
        if not self._chunks:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        scores = self._matrix @ q  # cosine similarity since both are L2-normalized
        domain_filter = domain.strip().lower()

        candidates: list[tuple[int, float]] = []
        for idx, chunk in enumerate(self._chunks):
            if domain_filter and domain_filter != "all" and chunk.domain.lower() != domain_filter:
                continue
            candidates.append((idx, float(scores[idx])))

        candidates.sort(key=lambda pair: pair[1], reverse=True)
        return [(self._chunks[idx], score) for idx, score in candidates[:top_k]]

    def export_json(self, model_name: str) -> dict[str, Any]:
        """Export the full vector index (chunks + quantized embeddings) for static browser demos."""
        items: list[dict[str, Any]] = []
        for idx, chunk in enumerate(self._chunks):
            vec = [round(float(v), 5) for v in self._matrix[idx]]
            items.append({**chunk.to_dict(), "embedding": vec})
        return {
            "embedding_model": model_name,
            "dim": self.dim,
            "total_chunks": len(items),
            "domains": sorted({c.domain for c in self._chunks}),
            "chunks": items,
        }

    def close(self) -> None:
        self._conn.close()
