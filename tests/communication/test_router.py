"""
tests/communication/test_router.py

Unit tests for Router — the LLM-output parsing + routing logic.

Tests cover:
- Clean JSON parse (direct)
- JSON embedded in prose (regex extraction)
- Keyword fallback when JSON is missing
- Multi-specialist routing
- Confidence and reasoning propagation
- validate_routing correctness
- is_fallback flag on keyword path
"""

import unittest

from src.communication.router import Router, RoutingResult


class TestRouterDirectJSON(unittest.TestCase):
    def setUp(self):
        self.router = Router()

    def test_parses_clean_json_single_specialist(self):
        raw = '{"specialists": ["math"], "confidence": 0.9, "reasoning": "arithmetic"}'
        result = self.router.parse(raw, question="What is 5+5?")
        self.assertIsInstance(result, RoutingResult)
        self.assertFalse(result.is_fallback)
        self.assertFalse(result.parse_error)
        self.assertAlmostEqual(result.confidence, 0.9)

    def test_parses_clean_json_multi_specialist(self):
        raw = '{"specialists": ["math", "science"], "confidence": 0.75, "reasoning": "needs both"}'
        result = self.router.parse(raw, question="How fast does a photon travel in km/s?")
        self.assertEqual(len(result.specialists), 2)
        self.assertIn("math", result.specialists)
        self.assertIn("science", result.specialists)

    def test_parses_code_specialist(self):
        raw = '{"specialists": ["code"], "confidence": 0.95, "reasoning": "implementation"}'
        result = self.router.parse(raw, question="Write a binary search function")
        self.assertIn("code", result.specialists)


class TestRouterRegexExtraction(unittest.TestCase):
    def setUp(self):
        self.router = Router()

    def test_extracts_json_from_prose(self):
        raw = (
            'Based on the question, I recommend routing to math.\n'
            '{"specialists": ["math"], "confidence": 0.85, "reasoning": "numeric"}\n'
            'Hope that helps!'
        )
        result = self.router.parse(raw, question="Compute 17 factorial")
        self.assertFalse(result.parse_error)
        self.assertIn("math", result.specialists)

    def test_extracts_json_with_whitespace_keys(self):
        raw = '{ "specialists" : [ "science" ] , "confidence" : 0.7 , "reasoning" : "biology" }'
        result = self.router.parse(raw, question="What is mitosis?")
        self.assertIn("science", result.specialists)


class TestRouterKeywordFallback(unittest.TestCase):
    def setUp(self):
        self.router = Router()

    def test_fallback_on_malformed_json(self):
        raw = "I think this is a math question."
        result = self.router.parse(raw, question="What is the integral of x squared?")
        self.assertTrue(result.is_fallback)

    def test_fallback_routes_math_keywords(self):
        result = self.router.parse("???", question="Calculate the derivative of sin(x)")
        self.assertTrue(result.is_fallback)
        self.assertIn("math", result.specialists)

    def test_fallback_routes_code_keywords(self):
        result = self.router.parse("???", question="Write a Python function to sort a list")
        self.assertTrue(result.is_fallback)
        self.assertIn("code", result.specialists)

    def test_fallback_routes_science_keywords(self):
        result = self.router.parse("???", question="What causes photosynthesis?")
        self.assertTrue(result.is_fallback)
        self.assertIn("science", result.specialists)

    def test_fallback_defaults_to_science_on_unknown(self):
        result = self.router.parse("???", question="Who painted the Mona Lisa?")
        self.assertTrue(result.is_fallback)
        self.assertGreater(len(result.specialists), 0)


class TestRouterValidation(unittest.TestCase):
    def setUp(self):
        self.router = Router()

    def test_validate_routing_accepts_valid(self):
        result = RoutingResult(
            specialists=["math"],
            roles=[],
            confidence=0.9,
            reasoning="numeric",
            parse_error=False,
            is_fallback=False,
        )
        ok, msg = self.router.validate_routing(result)
        self.assertTrue(ok)
        self.assertIsNone(msg)

    def test_validate_routing_rejects_empty_specialists(self):
        result = RoutingResult(
            specialists=[],
            roles=[],
            confidence=0.9,
            reasoning="none",
            parse_error=False,
            is_fallback=False,
        )
        ok, msg = self.router.validate_routing(result)
        self.assertFalse(ok)
        self.assertIsNotNone(msg)

    def test_validate_routing_rejects_unknown_specialist(self):
        result = RoutingResult(
            specialists=["weather"],
            roles=[],
            confidence=0.5,
            reasoning="??",
            parse_error=False,
            is_fallback=False,
        )
        ok, msg = self.router.validate_routing(result)
        self.assertFalse(ok)

    def test_confidence_clamped_to_zero_one(self):
        raw = '{"specialists": ["math"], "confidence": 1.5, "reasoning": "high"}'
        result = self.router.parse(raw, question="test")
        self.assertLessEqual(result.confidence, 1.0)
        self.assertGreaterEqual(result.confidence, 0.0)


if __name__ == "__main__":
    unittest.main()
