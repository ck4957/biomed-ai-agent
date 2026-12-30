"""Reliability & eval harness tests over the golden neuroscience/oncology dataset using local Qwen."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from biomed_agent.agent import (
    check_local_server_health,
    create_openai_client,
    get_local_model,
    run_biomed_agent,
)
from biomed_agent.tools.registry import TOOL_REGISTRY
from evals.metrics import compute_trajectory_consistency, evaluate_case

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


def _load_golden_dataset() -> list[dict]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def test_golden_dataset_integrity() -> None:
    """Verify the golden dataset has 15-20 valid neuroscience & oncology cases."""
    cases = _load_golden_dataset()
    assert 15 <= len(cases) <= 20
    domains = {c["domain"] for c in cases}
    assert domains == {"neuroscience", "oncology"}

    seen_ids: set[str] = set()
    for case in cases:
        assert case["id"] not in seen_ids
        seen_ids.add(case["id"])
        assert case["question"].strip()
        assert len(case["expected_tools"]) >= 1
        for tool_name in case["expected_tools"]:
            assert tool_name in TOOL_REGISTRY
        for tool_name in case.get("forbidden_tools", []):
            assert tool_name in TOOL_REGISTRY
            assert tool_name not in case["expected_tools"]


@pytest.mark.live_llm
@pytest.mark.parametrize("case", _load_golden_dataset()[:6], ids=lambda c: c["id"])
def test_live_llm_golden_cases(case: dict) -> None:
    """Run golden dataset cases against the local Qwen MLX server and enforce reliability thresholds."""
    ok, _, msg = check_local_server_health()
    if not ok:
        pytest.skip(f"{msg}. Start local Qwen via `./scripts/start_local_qwen.sh`.")

    client = create_openai_client()
    model = get_local_model()
    result = run_biomed_agent(case["question"], client=client, model=model, max_steps=6)
    scored = evaluate_case(case, result)

    # Zero hallucinated citations is a hard requirement in life sciences
    assert scored.citation_report.grounding_rate == 1.0, (
        f"Ungrounded citations detected: {scored.citation_report.ungrounded_citations}"
    )
    assert scored.tool_metrics.recall == 1.0, (
        f"Missed expected tools: expected={scored.tool_metrics.expected_tools}, "
        f"called={scored.tool_metrics.called_tools}"
    )
    assert len(scored.tool_metrics.forbidden_called) == 0, (
        f"Called unnecessary tools: {scored.tool_metrics.forbidden_called}"
    )


@pytest.mark.live_llm
def test_live_llm_trajectory_consistency_3x() -> None:
    """Run the same query 3 times on local Qwen and assert high trajectory consistency (Jaccard >= 0.8)."""
    ok, _, msg = check_local_server_health()
    if not ok:
        pytest.skip(f"{msg}. Start local Qwen via `./scripts/start_local_qwen.sh`.")

    client = create_openai_client()
    model = get_local_model()
    question = _load_golden_dataset()[0]["question"]

    trajectories: list[list[str]] = []
    for _ in range(3):
        result = run_biomed_agent(question, client=client, model=model, max_steps=6, temperature=0.0)
        assert result.citations.grounding_rate == 1.0
        trajectories.append(result.tools_called)

    consistency = compute_trajectory_consistency(trajectories)
    assert consistency >= 0.8, f"Low trajectory consistency ({consistency:.2f}): {trajectories}"
