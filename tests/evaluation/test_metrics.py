"""
tests/evaluation/test_metrics.py

Unit tests for metrics.py — EM, Token F1, normalisation, and aggregation.

Tests cover:
- normalise_answer: articles, punctuation, case, whitespace
- exact_match: true positives, true negatives, normalisation applied
- token_f1: perfect match, partial overlap, disjoint
- compute_metrics: EM/F1 aggregation, by_type, by_level
- compute_specialist_contribution: contribution_rate logic
"""

import unittest

from src.evaluation.metrics import (
    compute_metrics,
    compute_specialist_contribution,
    exact_match,
    normalise_answer,
    token_f1,
)


class TestNormaliseAnswer(unittest.TestCase):
    def test_lowercases(self):
        self.assertEqual(normalise_answer("Paris"), "paris")

    def test_removes_articles_a(self):
        self.assertEqual(normalise_answer("a cat"), "cat")

    def test_removes_articles_an(self):
        self.assertEqual(normalise_answer("an apple"), "apple")

    def test_removes_articles_the(self):
        self.assertEqual(normalise_answer("the answer"), "answer")

    def test_removes_punctuation(self):
        self.assertEqual(normalise_answer("yes."), "yes")
        self.assertEqual(normalise_answer("no!"), "no")

    def test_collapses_whitespace(self):
        self.assertEqual(normalise_answer("  hello   world  "), "hello world")

    def test_empty_string(self):
        self.assertEqual(normalise_answer(""), "")

    def test_number_strings_preserved(self):
        self.assertEqual(normalise_answer("42"), "42")

    def test_article_not_stripped_mid_word(self):
        # "there" should not have "the" stripped
        result = normalise_answer("there")
        self.assertEqual(result, "there")


class TestExactMatch(unittest.TestCase):
    def test_identical_strings(self):
        self.assertEqual(exact_match("Paris", "Paris"), 1)

    def test_case_insensitive(self):
        self.assertEqual(exact_match("paris", "PARIS"), 1)

    def test_article_normalised(self):
        self.assertEqual(exact_match("the cat", "cat"), 1)

    def test_different_answers(self):
        self.assertEqual(exact_match("London", "Paris"), 0)

    def test_empty_vs_nonempty(self):
        self.assertEqual(exact_match("", "answer"), 0)

    def test_both_empty(self):
        self.assertEqual(exact_match("", ""), 1)


class TestTokenF1(unittest.TestCase):
    def test_perfect_match(self):
        self.assertAlmostEqual(token_f1("the quick brown fox", "the quick brown fox"), 1.0)

    def test_complete_mismatch(self):
        self.assertAlmostEqual(token_f1("alpha beta", "gamma delta"), 0.0)

    def test_partial_overlap(self):
        score = token_f1("quick brown fox", "quick red fox")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_subset_answer(self):
        # prediction is subset of gold
        score = token_f1("fox", "quick brown fox")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_empty_prediction(self):
        self.assertAlmostEqual(token_f1("", "some answer"), 0.0)

    def test_empty_both(self):
        self.assertAlmostEqual(token_f1("", ""), 1.0)

    def test_articles_normalised_in_f1(self):
        # "the fox" vs "fox" should give F1=1.0 after normalisation
        score = token_f1("the fox", "fox")
        self.assertAlmostEqual(score, 1.0)


class TestComputeMetrics(unittest.TestCase):
    def _preds(self):
        return ["Paris", "42", "photosynthesis", "London"]

    def _golds(self):
        return ["Paris", "42", "respiration", "Paris"]

    def test_returns_exact_match_and_f1(self):
        metrics = compute_metrics(self._preds(), self._golds())
        self.assertIn("exact_match", metrics)
        self.assertIn("f1", metrics)
        self.assertIn("n", metrics)

    def test_exact_match_value(self):
        metrics = compute_metrics(self._preds(), self._golds())
        # 2 correct out of 4
        self.assertAlmostEqual(metrics["exact_match"], 0.5)

    def test_f1_between_zero_and_one(self):
        metrics = compute_metrics(self._preds(), self._golds())
        self.assertGreaterEqual(metrics["f1"], 0.0)
        self.assertLessEqual(metrics["f1"], 1.0)

    def test_n_count(self):
        metrics = compute_metrics(self._preds(), self._golds())
        self.assertEqual(metrics["n"], 4)

    def test_by_type_breakdown(self):
        metrics = compute_metrics(
            predictions=["Paris", "42"],
            ground_truths=["Paris", "42"],
            question_types=["bridge", "comparison"],
        )
        self.assertIn("by_type", metrics)
        self.assertIn("bridge", metrics["by_type"])
        self.assertIn("comparison", metrics["by_type"])

    def test_by_level_breakdown(self):
        metrics = compute_metrics(
            predictions=["Paris", "wrong"],
            ground_truths=["Paris", "London"],
            question_levels=["easy", "hard"],
        )
        self.assertIn("by_level", metrics)

    def test_per_example_included(self):
        metrics = compute_metrics(["Paris"], ["Paris"])
        self.assertIn("per_example", metrics)
        self.assertEqual(len(metrics["per_example"]), 1)

    def test_empty_lists(self):
        metrics = compute_metrics([], [])
        self.assertEqual(metrics["n"], 0)
        self.assertAlmostEqual(metrics["exact_match"], 0.0)


class TestSpecialistContribution(unittest.TestCase):
    def test_contribution_rate_computed(self):
        specialist_answers = [
            [{"specialist": "math", "answer": "42"}, {"specialist": "science", "answer": "blue"}],
            [{"specialist": "math", "answer": "100"}, {"specialist": "science", "answer": "red"}],
        ]
        final_answers = ["42", "red"]
        ground_truths = ["42", "red"]
        contrib = compute_specialist_contribution(
            specialist_answers, final_answers, ground_truths
        )
        self.assertIn("math", contrib)
        self.assertIn("science", contrib)
        self.assertIn("contribution_rate", contrib["math"])
        self.assertIn("avg_f1", contrib["math"])

    def test_empty_specialist_answers(self):
        contrib = compute_specialist_contribution([], [], [])
        self.assertEqual(contrib, {})


if __name__ == "__main__":
    unittest.main()
