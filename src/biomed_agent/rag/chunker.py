"""Sentence-aware sliding-window chunker with metadata preservation for biomedical documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")


@dataclass(frozen=True)
class Chunk:
    """A single indexed text chunk with provenance metadata."""

    chunk_id: str
    doc_id: str
    title: str
    domain: str
    source_type: str
    citation_id: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "domain": self.domain,
            "source_type": self.source_type,
            "citation_id": self.citation_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "metadata": self.metadata,
        }


def chunk_document(
    *,
    doc_id: str,
    title: str,
    text: str,
    domain: str,
    source_type: str,
    citation_id: str,
    metadata: dict[str, Any] | None = None,
    max_chars: int = 520,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Split a biomedical document into sentence-aligned overlapping chunks.

    Preserves full sentences and keeps biomedical identifiers (NCT, PMID, CHEMBL)
    intact rather than slicing arbitrarily mid-token.
    """
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if not sentences:
        sentences = [cleaned]

    chunks: list[Chunk] = []
    meta = dict(metadata or {})
    idx = 0
    chunk_num = 0

    while idx < len(sentences):
        current: list[str] = []
        current_len = 0
        start_idx = idx

        while idx < len(sentences):
            sent = sentences[idx]
            projected = current_len + len(sent) + (1 if current else 0)
            if current and projected > max_chars:
                break
            current.append(sent)
            current_len = projected
            idx += 1

        chunk_text = " ".join(current)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::c{chunk_num:02d}",
                doc_id=doc_id,
                title=title,
                domain=domain,
                source_type=source_type,
                citation_id=citation_id,
                chunk_index=chunk_num,
                text=chunk_text,
                metadata={**meta, "sentence_start": start_idx, "sentence_end": idx - 1},
            )
        )
        chunk_num += 1

        if idx >= len(sentences):
            break

        if overlap_sentences > 0 and len(current) > overlap_sentences:
            idx = max(start_idx + 1, idx - overlap_sentences)

    return chunks
