"""
tests/agents/test_base_agent.py

Unit tests for BaseAgent — the abstract base with VLLMClient lazy-init,
retry logic, stats tracking, and response parsing.

Uses a concrete stub subclass so we can instantiate the abstract class.
All vLLM HTTP calls are mocked.
"""

import unittest
from unittest.mock import MagicMock, patch

from src.agents.base_agent import BaseAgent
from src.communication.message import AgentRole


class _StubAgent(BaseAgent):
    """Minimal concrete subclass for testing BaseAgent."""

    @property
    def role(self):
        return AgentRole.MATH_SPECIALIST

    async def process(self, message):
        return None

    async def run(self, bus):
        pass


class TestBaseAgentInit(unittest.TestCase):
    def test_instantiation(self):
        agent = _StubAgent(
            base_url="http://localhost:8101",
            model_id="Qwen/Qwen3-4B",
        )
        self.assertEqual(agent.role, AgentRole.MATH_SPECIALIST)

    def test_client_is_lazy(self):
        agent = _StubAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")
        # Accessing .client should create VLLMClient but not connect
        self.assertIsNotNone(agent.client)


class TestBaseAgentParseResponse(unittest.TestCase):
    def setUp(self):
        self.agent = _StubAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")

    def test_extracts_answer_line(self):
        raw = "Thought: 2+2=4\nAnswer: 4"
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "4")

    def test_answer_case_insensitive(self):
        raw = "ANSWER: Paris"
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "Paris")

    def test_returns_full_text_when_no_answer_tag(self):
        raw = "I think the answer might be London."
        result = self.agent._parse_response(raw)
        self.assertIn("London", result)

    def test_strips_whitespace(self):
        raw = "Answer:   photosynthesis   "
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "photosynthesis")


class TestBaseAgentStats(unittest.TestCase):
    def setUp(self):
        self.agent = _StubAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")

    def test_get_stats_returns_dict(self):
        stats = self.agent.get_stats()
        self.assertIsInstance(stats, dict)

    def test_stats_has_required_keys(self):
        stats = self.agent.get_stats()
        self.assertIn("role", stats)
        self.assertIn("total_requests", stats)
        self.assertIn("avg_latency_ms", stats)

    def test_stats_role_matches(self):
        stats = self.agent.get_stats()
        self.assertEqual(stats["role"], AgentRole.MATH_SPECIALIST.value)


class TestBaseAgentGenerate(unittest.TestCase):
    def setUp(self):
        self.agent = _StubAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")

    @patch("src.agents.base_agent.VLLMClient.chat")
    def test_generate_calls_client(self, mock_chat):
        mock_chat.return_value = {
            "choices": [{"message": {"content": "Answer: 42"}}]
        }
        import asyncio
        messages = [{"role": "user", "content": "What is 6*7?"}]
        result = asyncio.get_event_loop().run_until_complete(
            self.agent.generate(messages)
        )
        self.assertIn("42", result)
        mock_chat.assert_called_once()

    @patch("src.agents.base_agent.VLLMClient.chat", side_effect=Exception("timeout"))
    def test_generate_retries_on_failure(self, mock_chat):
        import asyncio
        messages = [{"role": "user", "content": "test"}]
        # Should raise after retries exhausted
        with self.assertRaises(Exception):
            asyncio.get_event_loop().run_until_complete(
                self.agent.generate(messages, max_retries=2)
            )
        self.assertGreaterEqual(mock_chat.call_count, 2)


class TestBaseAgentIsHealthy(unittest.TestCase):
    @patch("src.agents.base_agent.VLLMClient.is_healthy", return_value=True)
    def test_is_healthy_true(self, _):
        agent = _StubAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")
        self.assertTrue(agent.is_healthy())

    @patch("src.agents.base_agent.VLLMClient.is_healthy", return_value=False)
    def test_is_healthy_false(self, _):
        agent = _StubAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")
        self.assertFalse(agent.is_healthy())


if __name__ == "__main__":
    unittest.main()
