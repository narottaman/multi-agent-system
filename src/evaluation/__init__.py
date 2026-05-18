"""src/evaluation/__init__.py — Public exports for the evaluation package."""

from src.evaluation.baseline import SingleAgentBaseline
from src.evaluation.metrics import (
    compute_metrics,
    compute_specialist_contribution,
    exact_match,
    format_metrics_table,
    normalise_answer,
    token_f1,
)
from src.evaluation.routing_eval import evaluate_routing, format_routing_report

__all__ = [
    "normalise_answer",
    "exact_match",
    "token_f1",
    "compute_metrics",
    "compute_specialist_contribution",
    "format_metrics_table",
    "evaluate_routing",
    "format_routing_report",
    "SingleAgentBaseline",
]
