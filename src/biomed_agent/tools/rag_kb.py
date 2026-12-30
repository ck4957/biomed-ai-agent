"""Biomedical Hybrid RAG tool backed by the local SQLite + NumPy Vector Database + BM25 RRF."""

from __future__ import annotations

from typing import Any, Literal

from biomed_agent.rag.retriever import HybridRetriever, get_default_retriever


def search_biomed_knowledge_base(
    query: str,
    domain: str = "",
    top_k: int = 4,
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
    retriever: HybridRetriever | None = None,
) -> dict[str, Any]:
    """Retrieve grounded biomedical reference chunks via Hybrid Vector + BM25 RRF search."""
    active_retriever = retriever or get_default_retriever()
    hits = active_retriever.retrieve(
        query=query,
        top_k=top_k,
        domain=domain,
        mode=retrieval_mode,
    )
    return {
        "source": "Local Hybrid Vector DB (SQLite + NumPy Cosine + Okapi BM25 + RRF)",
        "query": query,
        "domain_filter": domain or "all",
        "retrieval_mode": retrieval_mode,
        "embedding_model": active_retriever.embedder.model_name,
        "indexed_chunks": active_retriever.store.count(),
        "returned_count": len(hits),
        "chunks": [h.to_dict() for h in hits],
    }
