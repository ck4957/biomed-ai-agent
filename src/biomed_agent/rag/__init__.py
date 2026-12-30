"""Hybrid RAG & persistent local Vector Database layer for the Biomedical Research Agent."""

from biomed_agent.rag.chunker import Chunk, chunk_document
from biomed_agent.rag.corpus import DEFAULT_BIOMED_DOCUMENTS, BiomedDocument
from biomed_agent.rag.embeddings import BaseEmbedder, LocalBiomedEmbedder, OpenAICompatEmbedder, create_embedder
from biomed_agent.rag.retriever import HybridRetriever, RetrievalHit, get_default_retriever
from biomed_agent.rag.vector_store import SQLiteVectorStore

__all__ = [
    "BaseEmbedder",
    "BiomedDocument",
    "Chunk",
    "DEFAULT_BIOMED_DOCUMENTS",
    "HybridRetriever",
    "LocalBiomedEmbedder",
    "OpenAICompatEmbedder",
    "RetrievalHit",
    "SQLiteVectorStore",
    "chunk_document",
    "create_embedder",
    "get_default_retriever",
]
