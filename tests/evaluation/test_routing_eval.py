"""
tests/evaluation/test_routing_eval.py

Unit tests for routing_eval.py — routing precision/recall/F1 and report formatting.

Tests cover:
- routing_set_metrics: exact match, partial overlap, disjoint
- evaluate_routing: aggregation, type breakdown, fallback_rate, specialist_usage
- format_routing_report: string output, non-empty
"""

import unittest

from src.evaluation.routing_eval import evaluate_routing, format_routing_report


def _make_routing(specialists, is_fallback=False, qtype="bridge"):
    return {
        "specialists": specialists,
        "is_fallback": is_fallback,
        "type": qtype,
        "confidence": 0.85,
        "reasoning": "test",
    }


class TestEvaluateRouting(unittest.TestCase):
    def test_perfect_routing(self):
        routing_results = [
            _make_routing(["math"]),
            _make_routing(["science"]),
        ]
        ground_truth = [["math"], ["science"]]
        metrics = evaluate_routing(routing_results, ground_truth)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 1.0)

    def test_zero_routing(self):
        routing_results = [_make_routing(["math"]), _make_routing(["science"])]
        ground_truth = [["science"], ["math"]]
        metrics = evaluate_routing(routing_results, ground_truth)
        self.assertAlmostEqual(metrics["precision"], 0.0)
        self.assertAlmostEqual(metrics["recall"], 0.0)

    def test_partial_overlap(self):
        routing_results = [_make_routing(["math", "science"])]
        ground_truth = [["math"]]
        metrics = evaluate_routing(routing_results, ground_truth)
        self.assertGreater(metrics["precision"], 0.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)

    def test_fallback_rate_computed(self):
        routing_results = [
            _make_routing(["math"], is_fallback=True),
            _make_routing(["science"], is_fallback=False),
        ]
        ground_truth = [["math"], ["science"]]
        metrics = evaluate_routing(routing_results, ground_truth)
        self.assertIn("fallback_rate", metrics)
        self.assertAlmostEqual(metrics["fallback_rate"], 0.5)

    def test_specialist_usage_counter(self):
        routing_results = [
            _make_routing(["math"]),
            _make_routing(["math"]),
            _make_routing(["science"]),
        ]
        ground_truth = [["math"], ["math"], ["science"]]
        metrics = evaluate_routing(routing_results, ground_truth)
        self.assertIn("specialist_usage", metrics)
        self.assertEqual(metrics["specialist_usage"].get("math", 0), 2)
        self.assertEqual(metrics["specialist_usage"].get("science", 0), 1)

    def test_by_type_breakdown(self):
        routing_results = [
            _make_routing(["math"], qtype="bridge"),
            _make_routing(["science"], qtype="comparison"),
        ]
        ground_truth = [["math"], ["science"]]
        metrics = evaluate_routing(routing_results, ground_truth)
        self.assertIn("by_type", metrics)

    def test_empty_inputs(self):
        metrics = evaluate_routing([], [])
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)


class TestFormatRoutingReport(unittest.TestCase):
    def test_returns_non_empty_string(self):
        routing_results = [_make_routing(["math"])]
        ground_truth = [["math"]]
        metrics = evaluate_routing(routing_results, ground_truth)
        report = format_routing_report(metrics)
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 0)

    def test_report_contains_precision_recall(self):
        routing_results = [_make_routing(["science"])]
        ground_truth = [["science"]]
        metrics = evaluate_routing(routing_results, ground_truth)
        report = format_routing_report(metrics)
        self.assertIn("precision", report.lower())
        self.assertIn("recall", report.lower())


if __name__ == "__main__":
    unittest.main()
