"""CLI runner to execute the golden dataset eval suite against local Qwen (MLX) and save a Markdown + JSON report.

Usage:
    python -m evals.run_eval_report --limit 6 --consistency-runs 3
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from biomed_agent.agent import (
    check_local_server_health,
    create_openai_client,
    get_local_base_url,
    get_local_model,
    run_biomed_agent,
)
from evals.metrics import (
    CaseEvalResult,
    compute_trajectory_consistency,
    evaluate_case,
    format_markdown_report,
)

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
REPORTS_DIR = Path(__file__).parent / "reports"


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run Biomedical Agent reliability evaluation suite on local Qwen.")
    parser.add_argument("--model", default=get_local_model(), help="Local Qwen MLX model ID")
    parser.add_argument("--base-url", default=get_local_base_url(), help="Local MLX server OpenAI-compat URL")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate first N cases (0 = all)")
    parser.add_argument(
        "--consistency-runs",
        type=int,
        default=3,
        help="Number of repeated runs on the showcase query to measure trajectory consistency",
    )
    parser.add_argument("--max-steps", type=int, default=6, help="Max agent loop steps per query")
    args = parser.parse_args()

    ok, _, msg = check_local_server_health(args.base_url)
    if not ok:
        raise SystemExit(
            f"ERROR: {msg}\nStart the local Qwen MLX server first with:\n  ./scripts/start_local_qwen.sh"
        )

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.limit > 0:
        cases = cases[: args.limit]

    client = create_openai_client(base_url=args.base_url)
    results: list[CaseEvalResult] = []

    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] Running {case['id']} ({case['domain']}) on {args.model}...")
        agent_res = run_biomed_agent(
            case["question"], client=client, model=args.model, max_steps=args.max_steps
        )
        scored = evaluate_case(case, agent_res)
        results.append(scored)
        print(
            f"   -> pass={scored.passed} | tools={scored.tool_metrics.called_tools} | "
            f"grounding={scored.citation_report.grounding_rate * 100:.0f}% | "
            f"latency={scored.latency_ms / 1000:.2f}s"
        )

    consistency_score: float | None = None
    if args.consistency_runs >= 2 and cases:
        print(f"\nRunning {args.consistency_runs}x trajectory consistency check on {cases[0]['id']}...")
        trajectories: list[list[str]] = []
        for run_idx in range(args.consistency_runs):
            res = run_biomed_agent(
                cases[0]["question"], client=client, model=args.model, max_steps=args.max_steps
            )
            trajectories.append(res.tools_called)
            print(f"   Run {run_idx + 1}: {res.tools_called}")
        consistency_score = compute_trajectory_consistency(trajectories)

    md_report = format_markdown_report(results, consistency_score=consistency_score)
    print("\n" + md_report)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    md_path = REPORTS_DIR / f"eval_report_{ts}.md"
    json_path = REPORTS_DIR / f"eval_report_{ts}.json"
    md_path.write_text(md_report, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "timestamp": ts,
                "model": args.model,
                "base_url": args.base_url,
                "consistency_score": consistency_score,
                "cases": [r.to_dict() for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved reports to:\n  - {md_path}\n  - {json_path}")


if __name__ == "__main__":
    main()
