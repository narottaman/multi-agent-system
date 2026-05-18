"""
tests/agents/test_orchestrator.py

Unit tests for OrchestratorAgent — routing, dispatch, synthesis pipeline.

All specialist agents and vLLM calls are mocked. Tests cover:
- _route(): returns RoutingResult, publishes ROUTE message to bus
- _dispatch_and_collect(): sends TASK to each specialist, collects RESPONSE
- _synthesise(): second LLM call combining specialist answers
- answer(): full pipeline, returns dict with expected keys
- Timeout handling: specialist that doesn't respond
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.orchestrator import OrchestratorAgent
from src.communication.message import AgentRole, MessageType, make_response_message
from src.communication.message_bus import MessageBus
from src.communication.router import RoutingResult


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


class TestOrchestratorAnswer(unittest.TestCase):
    def setUp(self):
        self.agent = OrchestratorAgent(
            base_url="http://localhost:8100", model_id="Qwen/Qwen3-8B"
        )
        self.bus = MessageBus()
        self.bus.subscribe(AgentRole.ORCHESTRATOR)
        self.bus.subscribe(AgentRole.MATH_SPECIALIST)
        self.bus.subscribe(AgentRole.SCIENCE_SPECIALIST)
        self.bus.subscribe(AgentRole.CODE_SPECIALIST)

    def _mock_generate(self, side_effects):
        """Return an AsyncMock that yields successive values."""
        mock = AsyncMock(side_effect=side_effects)
        return mock

    @patch.object(OrchestratorAgent, "generate", new_callable=AsyncMock)
    def test_answer_returns_required_keys(self, mock_gen):
        # First call: routing JSON; second call: synthesis
        mock_gen.side_effect = [
            '{"specialists": ["math"], "confidence": 0.9, "reasoning": "numeric"}',
            "Answer: 42",
        ]

        async def _fake_specialist_response():
            # Simulate math specialist replying
            await asyncio.sleep(0.01)
            resp = make_response_message(
                answer="42",
                sender=AgentRole.MATH_SPECIALIST,
                parent_id="dummy",
                question_id="q001",
            )
            await self.bus.send(resp)

        async def _run_test():
            asyncio.ensure_future(_fake_specialist_response())
            return await self.agent.answer(
                question="What is 6*7?",
                context=[],
                bus=self.bus,
                question_id="q001",
            )

        result = _run(_run_test())
        self.assertIn("answer", result)
        self.assertIn("routing", result)
        self.assertIn("specialist_answers", result)
        self.assertIn("latency_ms", result)
        self.assertIn("question_id", result)

    @patch.object(OrchestratorAgent, "generate", new_callable=AsyncMock)
    def test_answer_question_id_preserved(self, mock_gen):
        mock_gen.side_effect = [
            '{"specialists": ["science"], "confidence": 0.8, "reasoning": "biology"}',
            "Answer: Photosynthesis",
        ]

        async def _fake_science():
            await asyncio.sleep(0.01)
            resp = make_response_message(
                answer="Photosynthesis",
                sender=AgentRole.SCIENCE_SPECIALIST,
                parent_id="dummy",
                question_id="q-bio",
            )
            await self.bus.send(resp)

        async def _run_test():
            asyncio.ensure_future(_fake_science())
            return await self.agent.answer(
                question="How do plants make food?",
                context=[],
                bus=self.bus,
                question_id="q-bio",
            )

        result = _run(_run_test())
        self.assertEqual(result["question_id"], "q-bio")

    @patch.object(OrchestratorAgent, "generate", new_callable=AsyncMock)
    def test_answer_on_specialist_timeout_returns_partial(self, mock_gen):
        # Routing says math, but math specialist never responds
        mock_gen.side_effect = [
            '{"specialists": ["math"], "confidence": 0.9, "reasoning": "numeric"}',
            "Answer: unknown",
        ]

        async def _run_test():
            return await self.agent.answer(
                question="What is 999^999?",
                context=[],
                bus=self.bus,
                question_id="q-timeout",
                specialist_timeout=0.1,  # very short timeout
            )

        result = _run(_run_test())
        # Should complete (not hang), answer may be empty/fallback
        self.assertIn("answer", result)
        self.assertIsInstance(result["latency_ms"], float)


class TestOrchestratorRoute(unittest.TestCase):
    def setUp(self):
        self.agent = OrchestratorAgent(
            base_url="http://localhost:8100", model_id="Qwen/Qwen3-8B"
        )
        self.bus = MessageBus()
        self.bus.subscribe(AgentRole.ORCHESTRATOR)

    @patch.object(OrchestratorAgent, "generate", new_callable=AsyncMock)
    def test_route_returns_routing_result(self, mock_gen):
        mock_gen.return_value = (
            '{"specialists": ["code"], "confidence": 0.95, "reasoning": "implementation"}'
        )

        async def _run_test():
            return await self.agent._route(
                question="Write a quicksort in Python",
                context=[],
                bus=self.bus,
                question_id="q-code",
            )

        result = _run(_run_test())
        self.assertIsInstance(result, RoutingResult)
        self.assertIn("code", result.specialists)

    @patch.object(OrchestratorAgent, "generate", new_callable=AsyncMock)
    def test_route_publishes_route_message(self, mock_gen):
        mock_gen.return_value = (
            '{"specialists": ["math"], "confidence": 0.9, "reasoning": "calc"}'
        )

        async def _run_test():
            await self.agent._route(
                question="What is pi squared?",
                context=[],
                bus=self.bus,
                question_id="q-pi",
            )

        _run(_run_test())
        route_msgs = [m for m in self.bus.audit_log if m.message_type == MessageType.ROUTE]
        self.assertGreater(len(route_msgs), 0)


if __name__ == "__main__":
    unittest.main()
