"""Structured Markdown and JSON research brief exporters with clickable biomedical links."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from biomed_agent.agent import AgentResult
from biomed_agent.citations import linkify_citations_markdown


def export_markdown_brief(result: AgentResult) -> str:
    """Export an AgentResult as a shareable Markdown brief with clickable citations and tool trace."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    linked_answer = linkify_citations_markdown(result.answer)

    lines: list[str] = [
        "# Biomedical Research Brief",
        "",
        f"- **Generated:** {now_str}",
        f"- **Model:** `{result.model}`",
        f"- **Steps:** {result.steps} | **Tool Calls:** {len(result.trace)} | **Total Latency:** {result.total_latency_ms / 1000:.2f}s",
        f"- **Citation Grounding Rate:** {result.citations.grounding_rate * 100:.1f}% "
        f"({len(result.citations.grounded_citations)}/{result.citations.total_citations} verified)",
        "",
        "## Research Question",
        "",
        f"> {result.question}",
        "",
        "## Synthesis",
        "",
        linked_answer,
        "",
    ]

    if result.citations.grounded_citations:
        lines.extend(["## Verified Primary Citations", ""])
        for cid in result.citations.grounded_citations:
            if cid.startswith("NCT"):
                lines.append(f"- [{cid}](https://clinicaltrials.gov/study/{cid}) (ClinicalTrials.gov)")
            elif cid.startswith("PMID:"):
                num = cid.split(":", 1)[1]
                lines.append(f"- [{cid}](https://pubmed.ncbi.nlm.nih.gov/{num}/) (PubMed)")
            elif cid.startswith("CHEMBL"):
                lines.append(
                    f"- [{cid}](https://www.ebi.ac.uk/chembl/g/#search_results/all/query={cid}) (EBI ChEMBL)"
                )
        lines.append("")

    if result.citations.ungrounded_citations:
        lines.extend(
            [
                "## Ungrounded Citations (Flagged)",
                "",
                ", ".join(f"`{c}`" for c in result.citations.ungrounded_citations),
                "",
            ]
        )

    lines.extend(["## Execution Trace", "", "| Step | Tool | Status | Latency | Arguments |", "| --- | --- | --- | --- | --- |"])
    for t in result.trace:
        args_str = json.dumps(t.validated_args).replace("|", "\\|")
        lines.append(
            f"| {t.step} | `{t.tool}` | `{t.status}` | {t.latency_ms:.0f} ms | `{args_str}` |"
        )
    lines.append("")
    return "\n".join(lines)


def export_json_brief(result: AgentResult) -> str:
    """Export an AgentResult as formatted JSON including full tool payloads and citation audit."""
    return json.dumps(result.to_dict(), indent=2, default=str)
