"""
src/evaluation/routing_eval.py

Routing accuracy evaluation.

Definition of routing accuracy:
    For each example, we have:
    - predicted_specialists: what the orchestrator actually routed to
    - ground_truth_specialists: the heuristic labels from hotpotqa_loader.py

    We compute:
    1. Exact routing match: predicted == ground_truth (same set, ignoring order)
    2. Recall: fraction of ground-truth specialists that were included in predicted
    3. Precision: fraction of predicted specialists that are in ground-truth
    4. F1 over specialist sets

    These are macro-averaged over the eval set.

Additional analysis:
- Per-question-type routing accuracy
- Fallback routing rate (how often JSON parse failed)
- Specialist usage distribution

This module reads the routing traces stored in the MessageBus audit log.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def routing_set_metrics(
    predicted: List[str],
    ground_truth: List[str],
) -> Dict[str, float]:
    """
    Compute set-level precision, recall, F1, and exact match
    for a single routing decision.

    Args:
        predicted: list of predicted specialist names (e.g. ["science", "math"])
        ground_truth: list of ground truth specialist names

    Returns:
        Dict with "precision", "recall", "f1", "exact_match"
    """
    pred_set: Set[str] = set(predicted)
    truth_set: Set[str] = set(ground_truth)

    if not truth_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": 1.0}

    intersection = pred_set & truth_set
    precision = len(intersection) / len(pred_set) if pred_set else 0.0
    recall = len(intersection) / len(truth_set)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    exact = 1.0 if pred_set == truth_set else 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "exact_match": exact}


def evaluate_routing(
    routing_results: List[Dict[str, Any]],
    ground_truth_routing: List[List[str]],
    question_types: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute routing accuracy over an eval set.

    Args:
        routing_results: list of RoutingResult.to_dict() dicts
        ground_truth_routing: list of ground-truth specialist lists
        question_types: optional list of question types for breakdown

    Returns:
        Comprehensive routing evaluation dict.
    """
    assert len(routing_results) == len(ground_truth_routing)

    per_example = []
    type_buckets: Dict[str, List] = defaultdict(list)
    specialist_usage: Counter = Counter()
    fallback_count = 0

    for i, (result, truth) in enumerate(zip(routing_results, ground_truth_routing)):
        predicted = result.get("specialists", [])
        metrics = routing_set_metrics(predicted, truth)

        is_fallback = bool(result.get("parse_error"))
        if is_fallback:
            fallback_count += 1

        entry = {
            **metrics,
            "predicted": predicted,
            "ground_truth": truth,
            "confidence": result.get("confidence", 0.0),
            "is_fallback": is_fallback,
            "n_specialists": len(predicted),
        }
        per_example.append(entry)

        for s in predicted:
            specialist_usage[s] += 1

        if question_types:
            qtype = question_types[i]
            type_buckets[qtype].append(entry)

    # Aggregate
    n = len(per_example)
    agg = {
        "routing_exact_match": sum(e["exact_match"] for e in per_example) / n,
        "routing_recall": sum(e["recall"] for e in per_example) / n,
        "routing_precision": sum(e["precision"] for e in per_example) / n,
        "routing_f1": sum(e["f1"] for e in per_example) / n,
        "fallback_rate": fallback_count / n,
        "avg_confidence": sum(e["confidence"] for e in per_example) / n,
        "avg_n_specialists": sum(e["n_specialists"] for e in per_example) / n,
        "specialist_usage": dict(specialist_usage),
        "n": n,
    }

    def _agg_bucket(bucket: List) -> Dict[str, float]:
        m = len(bucket)
        return {
            "routing_exact_match": sum(e["exact_match"] for e in bucket) / m,
            "routing_recall": sum(e["recall"] for e in bucket) / m,
            "routing_f1": sum(e["f1"] for e in bucket) / m,
            "n": m,
        }

    agg["by_type"] = {t: _agg_bucket(b) for t, b in type_buckets.items()}
    agg["per_example"] = per_example

    return agg


def load_routing_traces(audit_log_path: str) -> List[Dict[str, Any]]:
    """
    Load routing trace entries from a MessageBus audit log JSON file.

    Filters to messages with message_type == "route".

    Returns:
        List of ROUTE message dicts.
    """
    with open(audit_log_path) as f:
        audit_log = json.load(f)
    traces = [m for m in audit_log if m.get("message_type") == "route"]
    logger.info(f"Loaded {len(traces)} routing traces from {audit_log_path}")
    return traces


def format_routing_report(routing_metrics: Dict[str, Any]) -> str:
    """Format routing metrics as an ASCII report."""
    lines = [
        "=" * 55,
        "  ROUTING EVALUATION REPORT",
        "=" * 55,
        f"  Exact Match  : {routing_metrics['routing_exact_match']:.4f}",
        f"  Recall       : {routing_metrics['routing_recall']:.4f}",
        f"  Precision    : {routing_metrics['routing_precision']:.4f}",
        f"  F1           : {routing_metrics['routing_f1']:.4f}",
        f"  Fallback rate: {routing_metrics['fallback_rate']:.4f}",
        f"  Avg conf     : {routing_metrics['avg_confidence']:.4f}",
        f"  Avg N spec   : {routing_metrics['avg_n_specialists']:.2f}",
        f"  N examples   : {routing_metrics['n']}",
        "",
        "  Specialist usage distribution:",
    ]
    for s, c in sorted(routing_metrics["specialist_usage"].items()):
        lines.append(f"    {s:20s}: {c:5d}")

    if routing_metrics.get("by_type"):
        lines.append("")
        lines.append("  By question type:")
        for t, v in sorted(routing_metrics["by_type"].items()):
            lines.append(
                f"    {t:15s}: "
                f"EM={v['routing_exact_match']:.4f} "
                f"F1={v['routing_f1']:.4f} N={v['n']}"
            )
    lines.append("=" * 55)
    return "\n".join(lines)
