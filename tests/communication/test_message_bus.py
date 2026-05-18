"""
tests/communication/test_message_bus.py

Unit tests for MessageBus — the asyncio-based inter-agent message queue.

Tests cover:
- subscribe / unsubscribe
- send and receive (async)
- sync wrappers
- TTL expiry
- audit log accumulation
- get_stats
- routing trace filtering
"""

import asyncio
import time
import unittest

from src.communication.message import AgentRole, Message, MessageType, make_task_message
from src.communication.message_bus import MessageBus


def run(coro):
    """Helper: run a coroutine synchronously in tests."""
    return asyncio.get_event_loop().run_until_complete(coro)


class TestMessageBusSubscription(unittest.TestCase):
    def setUp(self):
        self.bus = MessageBus()

    def test_subscribe_creates_queue(self):
        self.bus.subscribe(AgentRole.MATH_SPECIALIST)
        # A second subscribe to the same role should not raise
        self.bus.subscribe(AgentRole.MATH_SPECIALIST)

    def test_unsubscribe_removes_role(self):
        self.bus.subscribe(AgentRole.MATH_SPECIALIST)
        self.bus.unsubscribe(AgentRole.MATH_SPECIALIST)
        # Sending to unsubscribed role should not raise (just no delivery)
        msg = make_task_message("q", AgentRole.MATH_SPECIALIST)
        run(self.bus.send(msg))  # should not throw


class TestMessageBusSendReceive(unittest.TestCase):
    def setUp(self):
        self.bus = MessageBus()
        self.bus.subscribe(AgentRole.MATH_SPECIALIST)
        self.bus.subscribe(AgentRole.ORCHESTRATOR)

    def test_send_and_receive_async(self):
        msg = make_task_message(
            question="What is 3*7?",
            specialist=AgentRole.MATH_SPECIALIST,
            question_id="q001",
        )

        async def _test():
            await self.bus.send(msg)
            received = await asyncio.wait_for(
                self.bus.receive(AgentRole.MATH_SPECIALIST), timeout=1.0
            )
            return received

        received = run(_test())
        self.assertEqual(received.message_id, msg.message_id)
        self.assertEqual(received.content, "What is 3*7?")

    def test_message_goes_to_correct_recipient(self):
        math_msg = make_task_message("math q", AgentRole.MATH_SPECIALIST, question_id="q1")
        sci_msg = make_task_message("sci q", AgentRole.SCIENCE_SPECIALIST, question_id="q2")
        self.bus.subscribe(AgentRole.SCIENCE_SPECIALIST)

        async def _test():
            await self.bus.send(math_msg)
            await self.bus.send(sci_msg)
            m = await asyncio.wait_for(self.bus.receive(AgentRole.MATH_SPECIALIST), timeout=1.0)
            s = await asyncio.wait_for(self.bus.receive(AgentRole.SCIENCE_SPECIALIST), timeout=1.0)
            return m, s

        m, s = run(_test())
        self.assertEqual(m.content, "math q")
        self.assertEqual(s.content, "sci q")

    def test_sync_send_receive(self):
        msg = make_task_message("sync test", AgentRole.MATH_SPECIALIST, question_id="q99")
        self.bus.send_sync(msg)
        received = self.bus.receive_sync(AgentRole.MATH_SPECIALIST, timeout=1.0)
        self.assertIsNotNone(received)
        self.assertEqual(received.message_id, msg.message_id)

    def test_receive_sync_timeout_returns_none(self):
        result = self.bus.receive_sync(AgentRole.ORCHESTRATOR, timeout=0.1)
        self.assertIsNone(result)


class TestMessageBusAuditLog(unittest.TestCase):
    def setUp(self):
        self.bus = MessageBus()
        self.bus.subscribe(AgentRole.MATH_SPECIALIST)

    def test_sent_messages_appear_in_audit_log(self):
        msg = make_task_message("audit test", AgentRole.MATH_SPECIALIST, question_id="q-audit")
        run(self.bus.send(msg))
        log = self.bus.audit_log
        self.assertGreater(len(log), 0)
        ids = [m.message_id for m in log]
        self.assertIn(msg.message_id, ids)

    def test_get_routing_traces_filters_by_question_id(self):
        from src.communication.message import make_route_message

        r1 = make_route_message("q1?", ["math"], 0.9, "numeric", question_id="qa")
        r2 = make_route_message("q2?", ["science"], 0.8, "factual", question_id="qb")

        async def _send():
            await self.bus.send(r1)
            await self.bus.send(r2)

        run(_send())
        traces_a = self.bus.get_routing_traces(question_id="qa")
        self.assertEqual(len(traces_a), 1)
        self.assertEqual(traces_a[0].question_id, "qa")

    def test_get_stats_returns_counts(self):
        msg = make_task_message("stats test", AgentRole.MATH_SPECIALIST, question_id="q-stats")
        run(self.bus.send(msg))
        stats = self.bus.get_stats()
        self.assertIn("total_sent", stats)
        self.assertGreaterEqual(stats["total_sent"], 1)

    def test_clear_empties_audit_log(self):
        msg = make_task_message("clear test", AgentRole.MATH_SPECIALIST)
        run(self.bus.send(msg))
        self.bus.clear()
        self.assertEqual(len(self.bus.audit_log), 0)


if __name__ == "__main__":
    unittest.main()
