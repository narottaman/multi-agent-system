"""
tests/agents/test_math_agent.py

Unit tests for MathAgent — CoT response parser and message handling.

All LLM calls are mocked. Tests cover:
- role property
- _parse_response: extracts Answer: line, Thought: reasoning
- process(): returns RESPONSE message with correct content
- Error message returned on LLM failure
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.math_agent import MathAgent
from src.communication.message import AgentRole, MessageType, make_task_message


class TestMathAgentRole(unittest.TestCase):
    def test_role_is_math_specialist(self):
        agent = MathAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")
        self.assertEqual(agent.role, AgentRole.MATH_SPECIALIST)


class TestMathAgentParseResponse(unittest.TestCase):
    def setUp(self):
        self.agent = MathAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")

    def test_extracts_answer_line(self):
        raw = "Thought: 5 * 7 = 35\nAnswer: 35"
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "35")

    def test_extracts_equals_pattern(self):
        raw = "Thought: Let me calculate\n= 42\nAnswer: 42"
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "42")

    def test_therefore_pattern(self):
        raw = "Thought: Computing...\nTherefore the answer is 100."
        result = self.agent._parse_response(raw)
        self.assertIn("100", result)

    def test_fallback_to_last_line(self):
        raw = "Some long explanation\nand the result is 99"
        result = self.agent._parse_response(raw)
        self.assertGreater(len(result), 0)

    def test_strips_whitespace(self):
        raw = "Answer:    3.14   "
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "3.14")


class TestMathAgentProcess(unittest.TestCase):
    def setUp(self):
        self.agent = MathAgent(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")

    @patch.object(MathAgent, "generate", new_callable=AsyncMock)
    def test_process_returns_response_message(self, mock_generate):
        mock_generate.return_value = "Thought: 3*9=27\nAnswer: 27"
        task = make_task_message(
            question="What is 3 times 9?",
            specialist=AgentRole.MATH_SPECIALIST,
            question_id="q001",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        self.assertEqual(response.message_type, MessageType.RESPONSE)
        self.assertEqual(response.sender, AgentRole.MATH_SPECIALIST)
        self.assertEqual(response.recipient, AgentRole.ORCHESTRATOR)
        self.assertIn("27", response.content)

    @patch.object(MathAgent, "generate", new_callable=AsyncMock, side_effect=Exception("LLM error"))
    def test_process_returns_error_on_failure(self, _):
        task = make_task_message(
            question="What is sqrt(-1)?",
            specialist=AgentRole.MATH_SPECIALIST,
            question_id="q002",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        self.assertEqual(response.message_type, MessageType.ERROR)

    @patch.object(MathAgent, "generate", new_callable=AsyncMock)
    def test_process_preserves_question_id(self, mock_generate):
        mock_generate.return_value = "Answer: 5"
        task = make_task_message(
            question="5 + 0?",
            specialist=AgentRole.MATH_SPECIALIST,
            question_id="q-xyz",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        self.assertEqual(response.question_id, "q-xyz")


if __name__ == "__main__":
    unittest.main()
