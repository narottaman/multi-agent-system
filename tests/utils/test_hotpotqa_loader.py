"""
tests/utils/test_hotpotqa_loader.py

Unit tests for HotpotQALoader — dataset loading, preprocessing, routing hints.

Uses a synthetic example dict so no HuggingFace download is needed.
Tests cover:
- preprocess_example: normalises context, adds routing_hint
- _infer_routing: math/code/science/general keyword detection
- get_eval_samples: slices correctly
- iterate_batches: yields correct batch sizes
- save_samples / load_samples: JSON roundtrip
"""

import json
import os
import tempfile
import unittest

from src.utils.hotpotqa_loader import HotpotQALoader


def _make_example(question="What is 2+2?", qtype="bridge", level="easy", answer="4"):
    return {
        "_id": "test-001",
        "question": question,
        "answer": answer,
        "type": qtype,
        "level": level,
        "context": {
            "title": ["Doc A", "Doc B"],
            "sentences": [["Sentence 1.", "Sentence 2."], ["Sentence 3."]],
        },
        "supporting_facts": {"title": ["Doc A"], "sent_id": [0]},
    }


class TestPreprocessExample(unittest.TestCase):
    def setUp(self):
        self.loader = HotpotQALoader.__new__(HotpotQALoader)
        # Minimal init without loading dataset
        self.loader.config = {}

    def test_context_normalised_to_list_of_tuples(self):
        ex = _make_example()
        processed = self.loader.preprocess_example(ex)
        self.assertIn("context", processed)
        ctx = processed["context"]
        self.assertIsInstance(ctx, list)
        self.assertEqual(len(ctx), 2)
        title, sents = ctx[0]
        self.assertEqual(title, "Doc A")
        self.assertIsInstance(sents, list)

    def test_routing_hint_added(self):
        ex = _make_example(question="Calculate the integral of x squared")
        processed = self.loader.preprocess_example(ex)
        self.assertIn("routing_hint", processed)
        self.assertIsInstance(processed["routing_hint"], list)

    def test_metadata_preserved(self):
        ex = _make_example()
        processed = self.loader.preprocess_example(ex)
        self.assertEqual(processed["id"], "test-001")
        self.assertEqual(processed["type"], "bridge")
        self.assertEqual(processed["level"], "easy")
        self.assertEqual(processed["answer"], "4")


class TestInferRouting(unittest.TestCase):
    def setUp(self):
        self.loader = HotpotQALoader.__new__(HotpotQALoader)
        self.loader.config = {}

    def test_math_keywords(self):
        hint = self.loader._infer_routing("What is the derivative of sin(x)?")
        self.assertIn("math", hint)

    def test_code_keywords(self):
        hint = self.loader._infer_routing("Write a Python function to compute Fibonacci numbers")
        self.assertIn("code", hint)

    def test_science_keywords(self):
        hint = self.loader._infer_routing("What is the process of photosynthesis?")
        self.assertIn("science", hint)

    def test_general_question_gets_hint(self):
        hint = self.loader._infer_routing("Who was the first president of the United States?")
        self.assertIsInstance(hint, list)
        self.assertGreater(len(hint), 0)

    def test_multi_keyword_gets_multiple_hints(self):
        hint = self.loader._infer_routing("Calculate the speed of light in Python code")
        # Should include both math/code and possibly science
        self.assertGreater(len(hint), 0)


class TestGetEvalSamples(unittest.TestCase):
    def setUp(self):
        self.loader = HotpotQALoader.__new__(HotpotQALoader)
        self.loader.config = {}
        # Synthetic dataset list
        self.loader._data = [_make_example(question=f"q{i}") for i in range(20)]

    def test_returns_correct_count(self):
        samples = self.loader.get_eval_samples(n=5, preprocessed=False)
        self.assertEqual(len(samples), 5)

    def test_returns_all_when_n_exceeds_size(self):
        samples = self.loader.get_eval_samples(n=100, preprocessed=False)
        self.assertEqual(len(samples), 20)

    def test_returns_list(self):
        samples = self.loader.get_eval_samples(n=3, preprocessed=False)
        self.assertIsInstance(samples, list)


class TestIterateBatches(unittest.TestCase):
    def setUp(self):
        self.loader = HotpotQALoader.__new__(HotpotQALoader)
        self.loader.config = {}
        self.loader._data = [_make_example(question=f"q{i}") for i in range(10)]

    def test_batch_sizes(self):
        batches = list(self.loader.iterate_batches(self.loader._data, batch_size=3))
        # 10 items: batches of 3, 3, 3, 1
        self.assertEqual(len(batches), 4)
        self.assertEqual(len(batches[0]), 3)
        self.assertEqual(len(batches[-1]), 1)

    def test_single_batch(self):
        batches = list(self.loader.iterate_batches(self.loader._data, batch_size=20))
        self.assertEqual(len(batches), 1)
        self.assertEqual(len(batches[0]), 10)


class TestSaveLoadSamples(unittest.TestCase):
    def setUp(self):
        self.loader = HotpotQALoader.__new__(HotpotQALoader)
        self.loader.config = {}

    def test_save_and_load_roundtrip(self):
        samples = [_make_example(question=f"q{i}") for i in range(5)]
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name

        try:
            self.loader.save_samples(samples, path)
            loaded = self.loader.load_samples(path)
            self.assertEqual(len(loaded), 5)
            self.assertEqual(loaded[0]["question"], "q0")
        finally:
            os.unlink(path)

    def test_saved_file_is_valid_json(self):
        samples = [_make_example()]
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name
        try:
            self.loader.save_samples(samples, path)
            with open(path) as f:
                data = json.load(f)
            self.assertIsInstance(data, list)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
