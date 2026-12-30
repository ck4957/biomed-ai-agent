"""Hybrid RAG Retriever: Dense Cosine Vector Search + Okapi BM25 + Reciprocal Rank Fusion (RRF) + Reranking."""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from biomed_agent.rag.chunker import Chunk, chunk_document
from biomed_agent.rag.corpus import DEFAULT_BIOMED_DOCUMENTS, BiomedDocument
from biomed_agent.rag.embeddings import BaseEmbedder, create_embedder, tokenize_biomed
from biomed_agent.rag.vector_store import SQLiteVectorStore

RetrievalMode = Literal["hybrid", "vector", "bm25"]


@dataclass
class RetrievalHit:
    """A single retrieved chunk with full score transparency (glass-box RAG)."""

    chunk: Chunk
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float
    retrieval_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "domain": self.chunk.domain,
            "source_type": self.chunk.source_type,
            "citation_id": self.chunk.citation_id,
            "text": self.chunk.text,
            "metadata": self.chunk.metadata,
            "scores": {
                "dense_cosine": round(self.dense_score, 4),
                "bm25": round(self.bm25_score, 4),
                "rrf": round(self.rrf_score, 5),
                "rerank": round(self.rerank_score, 4),
            },
            "retrieval_mode": self.retrieval_mode,
        }


class BM25Index:
    """Pure-Python Okapi BM25 sparse lexical index for exact biomedical identifier & gene matching."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._doc_freqs: Counter[str] = Counter()
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0

    def build(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._doc_freqs = Counter()
        self._term_freqs = []
        self._doc_lens = []

        for chunk in self._chunks:
            # Include title and citation_id so exact IDs/titles are strongly discoverable
            tokens = tokenize_biomed(f"{chunk.title} {chunk.citation_id} {chunk.text}")
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf.keys():
                self._doc_freqs[term] += 1

        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 0.0

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain: str = "",
    ) -> list[tuple[Chunk, float]]:
        if not self._chunks or self._avgdl == 0.0:
            return []

        q_tokens = tokenize_biomed(query)
        if not q_tokens:
            return []

        n_docs = len(self._chunks)
        domain_filter = domain.strip().lower()
        scored: list[tuple[int, float]] = []

        for idx, chunk in enumerate(self._chunks):
            if domain_filter and domain_filter != "all" and chunk.domain.lower() != domain_filter:
                continue
            tf = self._term_freqs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (freq * (self.k1 + 1.0) / denom)
            scored.append((idx, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [(self._chunks[idx], score) for idx, score in scored[:top_k]]


class HybridRetriever:
    """Combines SQLiteVectorStore (dense cosine) + BM25 (sparse lexical) via RRF and reranking."""

    def __init__(
        self,
        store: SQLiteVectorStore | None = None,
        embedder: BaseEmbedder | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder or create_embedder()
        self.store = store or SQLiteVectorStore(":memory:", dim=self.embedder.dim or 256)
        self.rrf_k = rrf_k
        self.bm25 = BM25Index()
        if self.store.count() > 0:
            self.bm25.build(self.store.chunks)

    def ingest_documents(
        self,
        documents: Sequence[BiomedDocument],
        *,
        max_chars: int = 520,
        overlap_sentences: int = 1,
    ) -> int:
        """Chunk, embed, and upsert documents into the persistent Vector DB and rebuild BM25."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            doc_chunks = chunk_document(
                doc_id=doc.doc_id,
                title=doc.title,
                text=doc.text,
                domain=doc.domain,
                source_type=doc.source_type,
                citation_id=doc.citation_id,
                metadata=doc.metadata,
                max_chars=max_chars,
                overlap_sentences=overlap_sentences,
            )
            all_chunks.extend(doc_chunks)

        if not all_chunks:
            return 0

        embed_inputs = [
            f"{c.title}. Domain: {c.domain}. Citation: {c.citation_id}. {c.text}" for c in all_chunks
        ]
        vectors = self.embedder.embed(embed_inputs)
        upserted = self.store.upsert(all_chunks, vectors)
        self.bm25.build(self.store.chunks)
        return upserted

    def ingest_text(
        self,
        *,
        doc_id: str,
        title: str,
        text: str,
        domain: str = "neuroscience",
        source_type: str = "user_upload",
        citation_id: str = "KB-CUSTOM",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Convenience helper to index an arbitrary biomedical note, abstract, or label snippet."""
        doc = BiomedDocument(
            doc_id=doc_id,
            title=title,
            domain=domain,
            source_type=source_type,
            citation_id=citation_id,
            text=text,
            metadata=metadata or {},
        )
        return self.ingest_documents([doc])

    def _rerank_score(
        self,
        query: str,
        chunk: Chunk,
        dense_score: float,
        bm25_score: float,
        rrf_score: float,
    ) -> float:
        """Transparent cross-feature reranker blending dense semantics, lexical overlap, and title match."""
        q_tokens = set(tokenize_biomed(query))
        if not q_tokens:
            return 0.0
        title_tokens = set(tokenize_biomed(f"{chunk.title} {chunk.citation_id}"))
        body_tokens = set(tokenize_biomed(chunk.text))

        title_overlap = len(q_tokens & title_tokens) / len(q_tokens)
        body_coverage = len(q_tokens & body_tokens) / len(q_tokens)
        norm_bm25 = bm25_score / (bm25_score + 4.0) if bm25_score > 0 else 0.0
        norm_rrf = min(rrf_score * (self.rrf_k + 1) / 2.0, 1.0)
        dense_clamped = max(dense_score, 0.0)

        return (
            0.40 * dense_clamped
            + 0.25 * norm_bm25
            + 0.15 * norm_rrf
            + 0.12 * title_overlap
            + 0.08 * body_coverage
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        domain: str = "",
        mode: RetrievalMode = "hybrid",
    ) -> list[RetrievalHit]:
        """Run dense vector, sparse BM25, or Hybrid RRF + Reranking search."""
        if self.store.count() == 0:
            return []

        candidate_k = max(top_k * 3, 12)
        q_vec = self.embedder.embed([query])[0]

        dense_results = self.store.search_vector(q_vec, top_k=candidate_k, domain=domain)
        bm25_results = self.bm25.search(query, top_k=candidate_k, domain=domain)

        dense_map: dict[str, tuple[int, float, Chunk]] = {
            chunk.chunk_id: (rank, score, chunk)
            for rank, (chunk, score) in enumerate(dense_results, start=1)
        }
        bm25_map: dict[str, tuple[int, float, Chunk]] = {
            chunk.chunk_id: (rank, score, chunk)
            for rank, (chunk, score) in enumerate(bm25_results, start=1)
        }

        all_ids = set(dense_map.keys()) | set(bm25_map.keys())
        hits: list[RetrievalHit] = []

        for cid in all_ids:
            d_rank, d_score, d_chunk = dense_map.get(cid, (candidate_k + 50, 0.0, None))  # type: ignore[assignment]
            b_rank, b_score, b_chunk = bm25_map.get(cid, (candidate_k + 50, 0.0, None))  # type: ignore[assignment]
            chunk = d_chunk or b_chunk
            assert chunk is not None

            rrf = 0.0
            if cid in dense_map and d_score > 0:
                rrf += 1.0 / (self.rrf_k + d_rank)
            if cid in bm25_map and b_score > 0:
                rrf += 1.0 / (self.rrf_k + b_rank)

            rerank = self._rerank_score(query, chunk, d_score, b_score, rrf)
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    dense_score=d_score,
                    bm25_score=b_score,
                    rrf_score=rrf,
                    rerank_score=rerank,
                    retrieval_mode=mode,
                )
            )

        if mode == "vector":
            hits.sort(key=lambda h: h.dense_score, reverse=True)
        elif mode == "bm25":
            hits.sort(key=lambda h: (h.bm25_score, h.dense_score), reverse=True)
        else:
            hits.sort(key=lambda h: (h.rerank_score, h.rrf_score), reverse=True)

        return hits[:top_k]

    def stats(self) -> dict[str, Any]:
        chunks = self.store.chunks
        domains: Counter[str] = Counter(c.domain for c in chunks)
        doc_ids = {c.doc_id for c in chunks}
        return {
            "vector_db_backend": "SQLite + NumPy (L2-normalized float32)",
            "db_path": self.store.db_path,
            "embedding_model": self.embedder.model_name,
            "embedding_dim": self.store.dim,
            "total_documents": len(doc_ids),
            "total_chunks": len(chunks),
            "domains": dict(domains),
            "fusion_method": f"Reciprocal Rank Fusion (k={self.rrf_k}) + Cross-Feature Reranker",
        }


_DEFAULT_RETRIEVER: HybridRetriever | None = None


def get_default_retriever(force_rebuild: bool = False) -> HybridRetriever:
    """Return the singleton HybridRetriever seeded with the curated biomedical corpus."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is not None and not force_rebuild:
        return _DEFAULT_RETRIEVER

    default_db = os.getenv("BIOMED_VECTOR_DB_PATH", "").strip()
    if not default_db:
        project_root = Path(__file__).resolve().parents[3]
        default_db = str(project_root / ".biomed_vector_db.sqlite")

    embedder = create_embedder()
    store = SQLiteVectorStore(db_path=default_db, dim=embedder.dim or 256)
    retriever = HybridRetriever(store=store, embedder=embedder)
    if store.count() == 0 or force_rebuild:
        retriever.ingest_documents(DEFAULT_BIOMED_DOCUMENTS)
    _DEFAULT_RETRIEVER = retriever
    return retriever
