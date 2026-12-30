"""Deterministic reliability metrics for biomedical agent evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from biomed_agent.agent import AgentResult
from biomed_agent.citations import CitationReport, verify_citations


@dataclass
class ToolSelectionMetrics:
    precision: float
    recall: float
    f1: float
    expected_tools: list[str]
    called_tools: list[str]
    forbidden_called: list[str] = field(default_factory=list)


@dataclass
class CaseEvalResult:
    case_id: str
    domain: str
    tool_metrics: ToolSelectionMetrics
    citation_report: CitationReport
    fact_coverage: float
    missing_facts: list[str]
    latency_ms: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "domain": self.domain,
            "tool_precision": round(self.tool_metrics.precision, 4),
            "tool_recall": round(self.tool_metrics.recall, 4),
            "tool_f1": round(self.tool_metrics.f1, 4),
            "forbidden_called": self.tool_metrics.forbidden_called,
            "citation_grounding_rate": round(self.citation_report.grounding_rate, 4),
            "total_citations": self.citation_report.total_citations,
            "ungrounded_citations": self.citation_report.ungrounded_citations,
            "fact_coverage": round(self.fact_coverage, 4),
            "missing_facts": self.missing_facts,
            "latency_ms": round(self.latency_ms, 1),
            "passed": self.passed,
        }


def compute_tool_precision_recall(
    called_tools: Sequence[str],
    expected_tools: Sequence[str],
    forbidden_tools: Sequence[str] = (),
) -> ToolSelectionMetrics:
    """Compute set-based tool-selection precision, recall, and F1."""
    called_set = set(called_tools)
    expected_set = set(expected_tools)
    forbidden_set = set(forbidden_tools)

    true_positives = len(called_set & expected_set)
    precision = (true_positives / len(called_set)) if called_set else (1.0 if not expected_set else 0.0)
    recall = (true_positives / len(expected_set)) if expected_set else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    forbidden_called = sorted(called_set & forbidden_set)

    return ToolSelectionMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        expected_tools=sorted(expected_set),
        called_tools=sorted(called_set),
        forbidden_called=forbidden_called,
    )


def compute_fact_coverage(answer: str, required_facts: Sequence[str]) -> tuple[float, list[str]]:
    """Check case-insensitive presence of required biomedical facts/keywords in the answer."""
    if not required_facts:
        return 1.0, []
    lower_ans = answer.lower()
    missing = [fact for fact in required_facts if fact.lower() not in lower_ans]
    coverage = (len(required_facts) - len(missing)) / len(required_facts)
    return coverage, missing


def compute_trajectory_consistency(runs: Sequence[Sequence[str]]) -> float:
    """Measure consistency across repeated runs of the same query via average pairwise Jaccard similarity.

    Returns 1.0 when all runs select the exact same tool set, down to 0.0 for completely disjoint sets.
    """
    if len(runs) < 2:
        return 1.0
    sets = [set(r) for r in runs]
    similarities: list[float] = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            inter = sets[i] & sets[j]
            similarities.append((len(inter) / len(union)) if union else 1.0)
    return sum(similarities) / len(similarities)


def evaluate_case(case: dict[str, Any], result: AgentResult) -> CaseEvalResult:
    """Score a single AgentResult against a golden dataset case."""
    tool_metrics = compute_tool_precision_recall(
        called_tools=result.tools_called,
        expected_tools=case.get("expected_tools", []),
        forbidden_tools=case.get("forbidden_tools", []),
    )
    citation_report = verify_citations(result.answer, [t.to_dict() for t in result.trace])
    fact_coverage, missing_facts = compute_fact_coverage(
        result.answer, case.get("required_facts", [])
    )
    min_citations = int(case.get("min_citations", 0))

    passed = (
        tool_metrics.recall == 1.0
        and len(tool_metrics.forbidden_called) == 0
        and citation_report.grounding_rate == 1.0
        and citation_report.total_citations >= min_citations
        and fact_coverage >= 0.5
    )

    return CaseEvalResult(
        case_id=case["id"],
        domain=case["domain"],
        tool_metrics=tool_metrics,
        citation_report=citation_report,
        fact_coverage=fact_coverage,
        missing_facts=missing_facts,
        latency_ms=result.total_latency_ms,
        passed=passed,
    )


def format_markdown_report(
    case_results: Sequence[CaseEvalResult],
    consistency_score: float | None = None,
) -> str:
    """Render an interview-ready Markdown summary table from evaluation results."""
    n = len(case_results)
    if n == 0:
        return "No evaluation cases were run."

    avg_precision = sum(r.tool_metrics.precision for r in case_results) / n
    avg_recall = sum(r.tool_metrics.recall for r in case_results) / n
    avg_f1 = sum(r.tool_metrics.f1 for r in case_results) / n
    avg_grounding = sum(r.citation_report.grounding_rate for r in case_results) / n
    avg_latency_s = (sum(r.latency_ms for r in case_results) / n) / 1000.0
    pass_rate = sum(1 for r in case_results if r.passed) / n

    lines = [
        "# Biomedical Agent Reliability Evaluation Report",
        "",
        "| Metric | Score |",
        "| --- | --- |",
        f"| Cases Evaluated | {n} |",
        f"| Overall Pass Rate | {pass_rate * 100:.1f}% |",
        f"| Tool Selection Precision | {avg_precision * 100:.1f}% |",
        f"| Tool Selection Recall | {avg_recall * 100:.1f}% |",
        f"| Tool Selection F1 | {avg_f1 * 100:.1f}% |",
        f"| Citation Grounding Rate | {avg_grounding * 100:.1f}% |",
        f"| Average End-to-End Latency | {avg_latency_s:.2f}s |",
    ]
    if consistency_score is not None:
        lines.append(f"| 3x Trajectory Consistency (Jaccard) | {consistency_score * 100:.1f}% |")

    lines.extend(
        [
            "",
            "## Per-Case Breakdown",
            "",
            "| Case ID | Domain | Tool P/R | Grounding | Citations | Latency | Pass |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in case_results:
        status_icon = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `{r.case_id}` | {r.domain} | "
            f"{r.tool_metrics.precision:.2f} / {r.tool_metrics.recall:.2f} | "
            f"{r.citation_report.grounding_rate * 100:.0f}% | "
            f"{r.citation_report.total_citations} | "
            f"{r.latency_ms / 1000:.2f}s | **{status_icon}** |"
        )
    lines.append("")
    return "\n".join(lines)
