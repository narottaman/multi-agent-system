"""
scripts/eval_multiagent.py

Standalone evaluation script.

Run this AFTER run_pipeline.py has produced predictions.json.
Recomputes all metrics from saved predictions without re-running the pipeline.
Also generates comparison tables between multi-agent and baseline.

Usage:
    python scripts/eval_multiagent.py \
        --predictions results/eval/run_001/predictions.json \
        --baseline-predictions results/eval/baseline_predictions.json \
        --output-dir results/eval/run_001
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.metrics import (
    compute_metrics,
    compute_specialist_contribution,
    format_metrics_table,
)
from src.evaluation.routing_eval import evaluate_routing, format_routing_report
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate multi-agent predictions")
    parser.add_argument("--predictions", required=True, help="Path to predictions.json")
    parser.add_argument(
        "--baseline-predictions",
        default=None,
        help="Path to baseline_predictions.json (optional comparison)",
    )
    parser.add_argument("--output-dir", default=None, help="Where to save eval results")
    parser.add_argument(
        "--routing-traces",
        default=None,
        help="Path to audit_log.json for routing eval",
    )
    return parser.parse_args()


def load_predictions(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        return json.load(f)


def compute_all_metrics(preds: List[Dict]) -> Dict[str, Any]:
    """Extract parallel lists from predictions JSON and compute metrics."""
    predictions = [p.get("prediction", "") for p in preds]
    ground_truths = [p.get("gold_answer", p.get("ground_truth", "")) for p in preds]
    qtypes = [p.get("routing", {}).get("type", "unknown") for p in preds]
    qlevels = [p.get("level", "unknown") for p in preds]

    return compute_metrics(
        predictions=predictions,
        ground_truths=ground_truths,
        question_types=qtypes if any(t != "unknown" for t in qtypes) else None,
        question_levels=qlevels if any(l != "unknown" for l in qlevels) else None,
    )


def print_comparison(
    multi_metrics: Dict[str, Any],
    baseline_metrics: Optional[Dict[str, Any]],
) -> None:
    """Print a side-by-side comparison table."""
    print("\n" + "=" * 65)
    print("  MULTI-AGENT vs SINGLE-AGENT BASELINE")
    print("=" * 65)
    print(f"  {'Metric':30s} {'Multi-Agent':>15} {'Baseline':>15}")
    print("-" * 65)

    metrics_to_show = [
        ("Exact Match", "exact_match"),
        ("Token F1", "f1"),
        ("N examples", "n"),
    ]
    for label, key in metrics_to_show:
        ma_val = multi_metrics.get(key, 0)
        b_val = baseline_metrics.get(key, "N/A") if baseline_metrics else "N/A"
        if isinstance(ma_val, float):
            ma_str = f"{ma_val:.4f}"
        else:
            ma_str = str(ma_val)
        if isinstance(b_val, float):
            b_str = f"{b_val:.4f}"
        else:
            b_str = str(b_val)
        print(f"  {label:30s} {ma_str:>15} {b_str:>15}")

    if baseline_metrics:
        delta_em = multi_metrics["exact_match"] - baseline_metrics["exact_match"]
        delta_f1 = multi_metrics["f1"] - baseline_metrics["f1"]
        print("-" * 65)
        print(f"  {'EM delta':30s} {delta_em:>+15.4f}")
        print(f"  {'F1 delta':30s} {delta_f1:>+15.4f}")

    print("=" * 65)


def main() -> None:
    args = parse_args()

    # Load multi-agent predictions
    preds = load_predictions(args.predictions)
    logger.info(f"Loaded {len(preds)} predictions from {args.predictions}")

    # Compute multi-agent metrics
    multi_metrics = compute_all_metrics(preds)
    print("\nMULTI-AGENT SYSTEM METRICS:")
    print(format_metrics_table(multi_metrics))

    # Routing evaluation
    routing_results = [p.get("routing", {}) for p in preds]
    # Ground-truth routing hints (stored in predictions by run_pipeline.py)
    gt_routing = [p.get("routing_hint", []) for p in preds]
    if any(gt_routing):
        routing_metrics = evaluate_routing(
            routing_results=routing_results,
            ground_truth_routing=gt_routing,
        )
        print("\n" + format_routing_report(routing_metrics))

    # Specialist contribution
    specialist_answers = [p.get("specialist_answers", []) for p in preds]
    final_answers = [p.get("prediction", "") for p in preds]
    ground_truths = [p.get("gold_answer", "") for p in preds]
    if any(specialist_answers):
        contribution = compute_specialist_contribution(
            specialist_answers=specialist_answers,
            final_answers=final_answers,
            ground_truths=ground_truths,
        )
        print("\nSPECIALIST CONTRIBUTION:")
        for spec, c in sorted(contribution.items()):
            print(
                f"  {spec:20s}: contribution={c['contribution_rate']:.4f} "
                f"avg_f1={c['avg_f1']:.4f} N={c['n']}"
            )

    # Baseline comparison
    baseline_metrics = None
    if args.baseline_predictions:
        baseline_preds = load_predictions(args.baseline_predictions)
        baseline_metrics = compute_all_metrics(baseline_preds)
        print("\nBASELINE METRICS:")
        print(format_metrics_table(baseline_metrics))

    print_comparison(multi_metrics, baseline_metrics)

    # Save full eval results
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        out_path = out / "eval_report.json"
        report = {
            "multi_agent": {k: v for k, v in multi_metrics.items() if k != "per_example"},
            "baseline": (
                {k: v for k, v in baseline_metrics.items() if k != "per_example"}
                if baseline_metrics else None
            ),
        }
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Eval report saved to {out_path}")


if __name__ == "__main__":
    main()
