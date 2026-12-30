"""Offline unit tests for Pydantic validation, HTTP retries, citation grounding, metrics, and agent loop."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx

from biomed_agent.agent import run_biomed_agent
from biomed_agent.citations import linkify_citations_markdown, verify_citations
from biomed_agent.exporter import export_json_brief, export_markdown_brief
from biomed_agent.http_client import get_with_retry
from biomed_agent.tools.chembl import CHEMBL_BASE_URL, search_chembl_target
from biomed_agent.tools.clinical_trials import CLINICAL_TRIALS_BASE_URL, search_clinical_trials
from biomed_agent.tools.openfda import OPENFDA_LABEL_URL, get_drug_safety_label
from biomed_agent.tools.pubmed import EFETCH_URL, ESEARCH_URL, ESUMMARY_URL, search_pubmed
from biomed_agent.tools.registry import TOOL_SCHEMAS, execute_tool
from evals.metrics import (
    compute_tool_precision_recall,
    compute_trajectory_consistency,
    evaluate_case,
    format_markdown_report,
)


# --- Helpers for deterministic mock OpenAI client ---


def _make_tool_call(call_id: str, name: str, args: dict[str, Any] | str) -> SimpleNamespace:
    raw_args = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=raw_args),
    )


def _make_response(content: str = "", tool_calls: list[Any] | None = None) -> SimpleNamespace:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeOpenAIClient:
    """Deterministic OpenAI-compatible stub for testing the raw tool-calling loop."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.recorded_messages: list[list[dict[str, Any]]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.recorded_messages.append(list(kwargs["messages"]))
        if not self._responses:
            raise AssertionError("FakeOpenAIClient ran out of scripted responses")
        return self._responses.pop(0)


# --- 1. Tool Schema & Pydantic Validation Tests ---


def test_tool_schemas_have_all_five_biomedical_tools() -> None:
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == {
        "search_clinical_trials",
        "search_pubmed",
        "get_drug_safety_label",
        "search_chembl_target",
        "search_biomed_knowledge_base",
    }


def test_pydantic_rejects_invalid_tool_arguments() -> None:
    # limit out of bounds
    _, out, status = execute_tool("search_clinical_trials", {"condition": "epilepsy", "limit": 999})
    assert status == "validation_error"
    assert "validation failed" in out["error"].lower()

    # invalid Literal sort value
    _, out2, status2 = execute_tool("search_pubmed", {"query": "cenobamate", "sort": "alphabetical"})
    assert status2 == "validation_error"

    # unknown tool
    _, out3, status3 = execute_tool("nonexistent_tool", {"x": 1})
    assert status3 == "unknown_tool"


# --- 2. Resilient HTTP Retry Tests ---


@respx.mock
def test_http_retry_recovers_from_transient_503() -> None:
    route = respx.get("https://example.org/biomed").mock(
        side_effect=[
            httpx.Response(503, json={"error": "busy"}),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    resp = get_with_retry("https://example.org/biomed", max_retries=3, backoff_base=0.01)
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    assert route.call_count == 2


# --- 3. Mocked Biomedical Tool Parsing Tests ---


@respx.mock
def test_clinical_trials_parser() -> None:
    respx.get(CLINICAL_TRIALS_BASE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "studies": [
                    {
                        "protocolSection": {
                            "identificationModule": {
                                "nctId": "NCT01866111",
                                "briefTitle": "Study of Cenobamate in Focal Epilepsy",
                            },
                            "statusModule": {"overallStatus": "COMPLETED"},
                            "designModule": {
                                "phases": ["PHASE2"],
                                "enrollmentInfo": {"count": 437},
                            },
                            "sponsorCollaboratorsModule": {
                                "leadSponsor": {"name": "SK Life Science"}
                            },
                            "outcomesModule": {
                                "primaryOutcomes": [
                                    {"measure": "Percent change in seizure frequency", "timeFrame": "18 weeks"}
                                ]
                            },
                            "armsInterventionsModule": {
                                "interventions": [{"type": "DRUG", "name": "Cenobamate"}]
                            },
                        }
                    }
                ]
            },
        )
    )
    data = search_clinical_trials(condition="focal epilepsy", intervention="cenobamate", limit=3)
    assert data["count"] == 1
    trial = data["trials"][0]
    assert trial["nct_id"] == "NCT01866111"
    assert trial["phases"] == ["PHASE2"]
    assert trial["sponsor"] == "SK Life Science"


@respx.mock
def test_pubmed_parser_with_abstract() -> None:
    respx.get(ESEARCH_URL).mock(
        return_value=httpx.Response(
            200, json={"esearchresult": {"count": "12", "idlist": ["31732450"]}}
        )
    )
    respx.get(ESUMMARY_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "result": {
                    "31732450": {
                        "title": "Safety and efficacy of cenobamate in focal seizures.",
                        "source": "Lancet Neurol",
                        "pubdate": "2020 Jan",
                        "authors": [{"name": "Krauss GL"}],
                    }
                }
            },
        )
    )
    respx.get(EFETCH_URL).mock(
        return_value=httpx.Response(
            200,
            text=(
                "<PubmedArticleSet><PubmedArticle><MedlineCitation>"
                "<PMID>31732450</PMID>"
                "<Article><Abstract><AbstractText Label='FINDINGS'>Cenobamate reduced seizure frequency.</AbstractText></Abstract></Article>"
                "</MedlineCitation></PubmedArticle></PubmedArticleSet>"
            ),
        )
    )
    data = search_pubmed("cenobamate focal epilepsy", limit=2)
    assert data["count"] == 1
    art = data["articles"][0]
    assert art["pmid"] == "31732450"
    assert art["citation_id"] == "PMID:31732450"
    assert "seizure frequency" in art["abstract"]


@respx.mock
def test_openfda_label_parser_and_404_handling() -> None:
    respx.get(OPENFDA_LABEL_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "set_id": "abc-123",
                        "openfda": {
                            "brand_name": ["XCOPRI"],
                            "generic_name": ["CENOBAMATE"],
                        },
                        "indications_and_usage": ["Treatment of partial-onset seizures in adults."],
                        "warnings_and_cautions": ["DRESS and QT shortening observed."],
                    }
                ]
            },
        )
    )
    data = get_drug_safety_label("cenobamate")
    assert data["count"] == 1
    assert "partial-onset" in data["labels"][0]["indications_and_usage"]

    respx.get(OPENFDA_LABEL_URL).mock(return_value=httpx.Response(404, json={"error": {"code": "NOT_FOUND"}}))
    missing = get_drug_safety_label("nonexistentdrugxyz")
    assert missing["count"] == 0
    assert "No FDA drug label found" in missing["note"]


@respx.mock
def test_chembl_target_parser() -> None:
    respx.get(f"{CHEMBL_BASE_URL}/target/search.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "targets": [
                    {
                        "target_chembl_id": "CHEMBL1955",
                        "pref_name": "Sodium channel protein type I alpha subunit",
                        "target_type": "SINGLE PROTEIN",
                        "organism": "Homo sapiens",
                    }
                ]
            },
        )
    )
    respx.get(f"{CHEMBL_BASE_URL}/mechanism.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "mechanisms": [
                    {
                        "molecule_chembl_id": "CHEMBL1201247",
                        "mechanism_of_action": "Sodium channel blocker",
                        "action_type": "BLOCKER",
                        "max_phase": 4,
                    }
                ]
            },
        )
    )
    respx.get(f"{CHEMBL_BASE_URL}/activity.json").mock(
        return_value=httpx.Response(
            200,
            json={
                "activities": [
                    {
                        "molecule_chembl_id": "CHEMBL1201247",
                        "molecule_pref_name": "CARBAMAZEPINE",
                        "standard_type": "IC50",
                        "standard_relation": "=",
                        "standard_value": "120.5",
                        "standard_units": "nM",
                        "pchembl_value": "6.92",
                        "assay_chembl_id": "CHEMBL999999",
                    }
                ]
            },
        )
    )
    data = search_chembl_target("SCN1A", limit=3)
    assert data["target_count"] == 1
    assert data["targets"][0]["target_chembl_id"] == "CHEMBL1955"
    assert data["bioactivities"][0]["standard_type"] == "IC50"


# --- 4. Citation Grounding & Linkification Tests ---


def test_citation_grounding_detects_hallucinations() -> None:
    trace = [
        {"tool": "search_clinical_trials", "output": {"trials": [{"nct_id": "NCT01866111"}]}},
        {"tool": "search_pubmed", "output": {"articles": [{"pmid": "31732450"}]}},
        {"tool": "search_chembl_target", "output": {"targets": [{"target_chembl_id": "CHEMBL1955"}]}},
    ]
    clean_answer = "Trial NCT01866111 and paper PMID:31732450 cover target CHEMBL1955."
    clean_report = verify_citations(clean_answer, trace)
    assert clean_report.grounding_rate == 1.0
    assert clean_report.ungrounded_citations == []
    assert clean_report.total_citations == 3

    hallucinated_answer = "Trial NCT01866111 and fake trial NCT99999999 plus PMID:00000001."
    bad_report = verify_citations(hallucinated_answer, trace)
    assert bad_report.grounding_rate == pytest.approx(1 / 3)
    assert set(bad_report.ungrounded_citations) == {"NCT99999999", "PMID:00000001"}


def test_linkify_citations_markdown_is_idempotent() -> None:
    raw = "See NCT01866111, PMID:31732450, and CHEMBL1955."
    linked = linkify_citations_markdown(raw)
    assert "[NCT01866111](https://clinicaltrials.gov/study/NCT01866111)" in linked
    assert "[PMID:31732450](https://pubmed.ncbi.nlm.nih.gov/31732450/)" in linked
    assert "[CHEMBL1955](https://www.ebi.ac.uk/chembl/g/#search_results/all/query=CHEMBL1955)" in linked
    # Running a second time should not double-wrap
    assert linkify_citations_markdown(linked) == linked


# --- 5. Eval Metrics Tests ---


def test_tool_precision_recall_and_consistency_metrics() -> None:
    m = compute_tool_precision_recall(
        called_tools=["search_clinical_trials", "search_pubmed"],
        expected_tools=["search_clinical_trials"],
        forbidden_tools=["search_chembl_target"],
    )
    assert m.precision == 0.5
    assert m.recall == 1.0
    assert m.forbidden_called == []

    # Identical trajectories => 1.0 consistency
    assert compute_trajectory_consistency([["a", "b"], ["b", "a"], ["a", "b"]]) == 1.0
    # Partially overlapping trajectories
    sim = compute_trajectory_consistency([["a", "b"], ["a", "c"], ["a", "b"]])
    assert 0.5 < sim < 0.8


# --- 6. From-Scratch Agent Loop End-to-End Offline Tests ---


@respx.mock
def test_agent_loop_executes_tools_captures_trace_and_verifies_citations() -> None:
    respx.get(CLINICAL_TRIALS_BASE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "studies": [
                    {
                        "protocolSection": {
                            "identificationModule": {
                                "nctId": "NCT01866111",
                                "briefTitle": "Cenobamate Phase 2 Study",
                            },
                            "statusModule": {"overallStatus": "COMPLETED"},
                            "designModule": {"phases": ["PHASE2"]},
                        }
                    }
                ]
            },
        )
    )

    fake_client = FakeOpenAIClient(
        responses=[
            _make_response(
                tool_calls=[
                    _make_tool_call(
                        "call_1",
                        "search_clinical_trials",
                        {"condition": "focal epilepsy", "intervention": "cenobamate"},
                    )
                ]
            ),
            _make_response(
                content="Cenobamate was evaluated in Phase 2 focal epilepsy study NCT01866111."
            ),
        ]
    )

    observed_steps: list[str] = []
    result = run_biomed_agent(
        question="What clinical trials exist for cenobamate in focal epilepsy?",
        client=fake_client,
        model="mock-model",
        max_steps=4,
        on_step=lambda step: observed_steps.append(step.tool),
    )

    assert result.steps == 2
    assert result.reached_max_steps is False
    assert observed_steps == ["search_clinical_trials"]
    assert result.citations.grounding_rate == 1.0
    assert result.citations.grounded_citations == ["NCT01866111"]

    md = export_markdown_brief(result)
    assert "NCT01866111" in md
    assert "https://clinicaltrials.gov/study/NCT01866111" in md
    parsed_json = json.loads(export_json_brief(result))
    assert parsed_json["citations"]["grounding_rate"] == 1.0

    case_eval = evaluate_case(
        {
            "id": "neuro_02_trials_only",
            "domain": "neuroscience",
            "expected_tools": ["search_clinical_trials"],
            "forbidden_tools": ["search_chembl_target"],
            "required_facts": ["NCT01866111", "cenobamate"],
            "min_citations": 1,
        },
        result,
    )
    assert case_eval.passed is True
    report = format_markdown_report([case_eval], consistency_score=1.0)
    assert "Citation Grounding Rate | 100.0%" in report


def test_agent_loop_handles_malformed_json_and_max_steps() -> None:
    fake_client = FakeOpenAIClient(
        responses=[
            _make_response(
                tool_calls=[_make_tool_call("call_bad", "search_pubmed", "{not valid json")]
            ),
            _make_response(
                tool_calls=[_make_tool_call("call_bad_2", "search_pubmed", "{still broken")]
            ),
        ]
    )
    result = run_biomed_agent(
        question="Test loop safety",
        client=fake_client,
        model="mock-model",
        max_steps=2,
    )
    assert result.reached_max_steps is True
    assert len(result.trace) == 2
    assert all(step.status == "validation_error" for step in result.trace)
