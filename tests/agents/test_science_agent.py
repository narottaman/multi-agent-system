"""
tests/agents/test_science_agent.py

Unit tests for ScienceAgent — Fact/Reasoning/Answer response parser.

Tests cover:
- role property
- _parse_response: Fact/Reasoning/Answer extraction
- process(): RESPONSE message with correct fields
- ERROR returned on LLM failure
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from src.agents.science_agent import ScienceAgent
from src.communication.message import AgentRole, MessageType, make_task_message


class TestScienceAgentRole(unittest.TestCase):
    def test_role_is_science_specialist(self):
        agent = ScienceAgent(base_url="http://localhost:8102", model_id="Qwen/Qwen3-4B")
        self.assertEqual(agent.role, AgentRole.SCIENCE_SPECIALIST)


class TestScienceAgentParseResponse(unittest.TestCase):
    def setUp(self):
        self.agent = ScienceAgent(base_url="http://localhost:8102", model_id="Qwen/Qwen3-4B")

    def test_extracts_answer_line(self):
        raw = (
            "Fact: Plants use sunlight.\n"
            "Reasoning: Chlorophyll absorbs photons.\n"
            "Answer: Photosynthesis"
        )
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "Photosynthesis")

    def test_case_insensitive_answer(self):
        raw = "ANSWER: Mitosis"
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "Mitosis")

    def test_fallback_returns_non_empty(self):
        raw = "Chloroplasts are organelles that perform photosynthesis."
        result = self.agent._parse_response(raw)
        self.assertGreater(len(result), 0)

    def test_multiline_answer_trimmed(self):
        raw = "Fact: DNA replicates.\nAnswer:   Double helix   "
        result = self.agent._parse_response(raw)
        self.assertEqual(result, "Double helix")


class TestScienceAgentProcess(unittest.TestCase):
    def setUp(self):
        self.agent = ScienceAgent(base_url="http://localhost:8102", model_id="Qwen/Qwen3-4B")

    @patch.object(ScienceAgent, "generate", new_callable=AsyncMock)
    def test_process_returns_response_message(self, mock_generate):
        mock_generate.return_value = (
            "Fact: DNA carries genetic info.\n"
            "Reasoning: Codons encode amino acids.\n"
            "Answer: Protein synthesis"
        )
        task = make_task_message(
            question="What is the role of DNA in cells?",
            specialist=AgentRole.SCIENCE_SPECIALIST,
            question_id="q010",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        self.assertEqual(response.message_type, MessageType.RESPONSE)
        self.assertEqual(response.sender, AgentRole.SCIENCE_SPECIALIST)
        self.assertIn("Protein synthesis", response.content)

    @patch.object(ScienceAgent, "generate", new_callable=AsyncMock, side_effect=Exception("timeout"))
    def test_process_returns_error_on_failure(self, _):
        task = make_task_message(
            question="What is entropy?",
            specialist=AgentRole.SCIENCE_SPECIALIST,
            question_id="q011",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        self.assertEqual(response.message_type, MessageType.ERROR)

    @patch.object(ScienceAgent, "generate", new_callable=AsyncMock)
    def test_metadata_contains_reasoning(self, mock_generate):
        mock_generate.return_value = (
            "Fact: Stars fuse hydrogen.\n"
            "Reasoning: Nuclear fusion releases energy.\n"
            "Answer: Fusion"
        )
        task = make_task_message(
            question="How do stars produce energy?",
            specialist=AgentRole.SCIENCE_SPECIALIST,
            question_id="q012",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        # reasoning should be stashed in metadata
        self.assertIn("reasoning", response.metadata)


if __name__ == "__main__":
    unittest.main()
