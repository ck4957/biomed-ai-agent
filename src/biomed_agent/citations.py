"""Citation extraction, verbatim trace grounding verification, and clickable link enrichment."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

NCT_PATTERN = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)
PMID_PATTERN = re.compile(r"\bPMID\s*[:#]?\s*(\d{5,9})\b", re.IGNORECASE)
CHEMBL_PATTERN = re.compile(r"\b(CHEMBL\d+)\b", re.IGNORECASE)


@dataclass
class CitationReport:
    """Verification report comparing cited IDs in the final answer against tool trace outputs."""

    cited_nct_ids: list[str] = field(default_factory=list)
    cited_pmids: list[str] = field(default_factory=list)
    cited_chembl_ids: list[str] = field(default_factory=list)
    grounded_citations: list[str] = field(default_factory=list)
    ungrounded_citations: list[str] = field(default_factory=list)
    grounding_rate: float = 1.0

    @property
    def total_citations(self) -> int:
        return len(self.grounded_citations) + len(self.ungrounded_citations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_citations": self.total_citations,
            "cited_nct_ids": self.cited_nct_ids,
            "cited_pmids": self.cited_pmids,
            "cited_chembl_ids": self.cited_chembl_ids,
            "grounded_citations": self.grounded_citations,
            "ungrounded_citations": self.ungrounded_citations,
            "grounding_rate": round(self.grounding_rate, 4),
        }


def extract_citations(text: str) -> tuple[list[str], list[str], list[str]]:
    """Extract unique NCT IDs, PMIDs, and ChEMBL IDs from free-form text."""
    nct_ids = sorted({m.upper() for m in NCT_PATTERN.findall(text)})
    pmids = sorted({f"PMID:{m}" for m in PMID_PATTERN.findall(text)})
    chembl_ids = sorted({m.upper() for m in CHEMBL_PATTERN.findall(text)})
    return nct_ids, pmids, chembl_ids


def _collect_trace_corpus(trace: list[dict[str, Any]]) -> str:
    """Serialize all successful tool outputs in the trace into a single searchable corpus."""
    chunks: list[str] = []
    for entry in trace:
        output = entry.get("output") if isinstance(entry, dict) else getattr(entry, "output", None)
        if output is not None:
            chunks.append(json.dumps(output, default=str))
    return "\n".join(chunks)


def verify_citations(answer: str, trace: list[Any]) -> CitationReport:
    """Verify that 100% of NCT, PMID, and ChEMBL IDs in the final answer exist verbatim in tool outputs."""
    nct_ids, pmids, chembl_ids = extract_citations(answer)
    corpus = _collect_trace_corpus(trace)
    corpus_upper = corpus.upper()

    grounded: list[str] = []
    ungrounded: list[str] = []

    for nct in nct_ids:
        if nct in corpus_upper:
            grounded.append(nct)
        else:
            ungrounded.append(nct)

    for pmid_tag in pmids:
        raw_num = pmid_tag.split(":", 1)[1]
        # Match either "PMID:12345" or the raw numeric string inside JSON tool output
        if pmid_tag in corpus_upper or f'"{raw_num}"' in corpus or f"/{raw_num}/" in corpus:
            grounded.append(pmid_tag)
        else:
            ungrounded.append(pmid_tag)

    for chembl in chembl_ids:
        if chembl in corpus_upper:
            grounded.append(chembl)
        else:
            ungrounded.append(chembl)

    total = len(grounded) + len(ungrounded)
    rate = (len(grounded) / total) if total > 0 else 1.0

    return CitationReport(
        cited_nct_ids=nct_ids,
        cited_pmids=pmids,
        cited_chembl_ids=chembl_ids,
        grounded_citations=grounded,
        ungrounded_citations=ungrounded,
        grounding_rate=rate,
    )


def linkify_citations_markdown(text: str) -> str:
    """Convert bare NCT IDs, PMIDs, and ChEMBL IDs in Markdown text into clickable links.

    Avoids double-linking identifiers that are already inside a Markdown link `[...](...)`.
    """

    def _replace_nct(match: re.Match[str]) -> str:
        nct = match.group(1).upper()
        return f"[{nct}](https://clinicaltrials.gov/study/{nct})"

    def _replace_pmid(match: re.Match[str]) -> str:
        num = match.group(1)
        return f"[PMID:{num}](https://pubmed.ncbi.nlm.nih.gov/{num}/)"

    def _replace_chembl(match: re.Match[str]) -> str:
        cid = match.group(1).upper()
        return f"[{cid}](https://www.ebi.ac.uk/chembl/g/#search_results/all/query={cid})"

    # Negative lookbehind/ahead prevents re-wrapping already-linked markdown tokens
    out = re.sub(r"(?<!\[)(?<!/)\b(NCT\d{8})\b(?!\])", _replace_nct, text, flags=re.IGNORECASE)
    out = re.sub(
        r"(?<!\[)\bPMID\s*[:#]?\s*(\d{5,9})\b(?!\])", _replace_pmid, out, flags=re.IGNORECASE
    )
    out = re.sub(
        r"(?<!\[)(?<!/)(?<!=)\b(CHEMBL\d+)\b(?!\])", _replace_chembl, out, flags=re.IGNORECASE
    )
    return out
