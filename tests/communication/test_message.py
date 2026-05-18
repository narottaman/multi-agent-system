"""
tests/communication/test_message.py

Unit tests for message.py — the inter-agent message protocol.

Tests cover:
- Message creation with all required fields
- Immutability (frozen dataclass)
- Serialisation to/from dict
- All convenience constructors
- MessageType and AgentRole enum correctness
"""

import time
import unittest

from src.communication.message import (
    AgentRole,
    Message,
    MessageType,
    make_error_message,
    make_response_message,
    make_route_message,
    make_synthesis_message,
    make_task_message,
)


class TestMessage(unittest.TestCase):
    """Test core Message dataclass."""

    def test_message_creation_required_fields(self):
        msg = Message(
            message_type=MessageType.TASK,
            sender=AgentRole.ORCHESTRATOR,
            content="What is 2+2?",
        )
        self.assertEqual(msg.message_type, MessageType.TASK)
        self.assertEqual(msg.sender, AgentRole.ORCHESTRATOR)
        self.assertEqual(msg.content, "What is 2+2?")
        self.assertIsNone(msg.recipient)
        self.assertIsNotNone(msg.message_id)
        self.assertIsNone(msg.parent_message_id)
        self.assertIsNone(msg.question_id)

    def test_message_id_is_unique(self):
        msg1 = Message(MessageType.TASK, AgentRole.ORCHESTRATOR, "q1")
        msg2 = Message(MessageType.TASK, AgentRole.ORCHESTRATOR, "q2")
        self.assertNotEqual(msg1.message_id, msg2.message_id)

    def test_message_is_immutable(self):
        msg = Message(MessageType.TASK, AgentRole.ORCHESTRATOR, "test")
        with self.assertRaises((AttributeError, TypeError)):
            msg.content = "modified"  # type: ignore

    def test_message_timestamp_is_recent(self):
        before = time.time()
        msg = Message(MessageType.TASK, AgentRole.ORCHESTRATOR, "test")
        after = time.time()
        self.assertGreaterEqual(msg.timestamp, before)
        self.assertLessEqual(msg.timestamp, after)

    def test_to_dict_contains_required_keys(self):
        msg = Message(
            message_type=MessageType.RESPONSE,
            sender=AgentRole.MATH_SPECIALIST,
            recipient=AgentRole.ORCHESTRATOR,
            content="42",
            question_id="q001",
        )
        d = msg.to_dict()
        self.assertIn("message_id", d)
        self.assertIn("message_type", d)
        self.assertIn("sender", d)
        self.assertIn("recipient", d)
        self.assertIn("content", d)
        self.assertIn("timestamp", d)

    def test_to_dict_serialises_enums_as_strings(self):
        msg = Message(
            message_type=MessageType.TASK,
            sender=AgentRole.ORCHESTRATOR,
            recipient=AgentRole.MATH_SPECIALIST,
            content="test",
        )
        d = msg.to_dict()
        self.assertEqual(d["message_type"], "task")
        self.assertEqual(d["sender"], "orchestrator")
        self.assertEqual(d["recipient"], "math_specialist")

    def test_from_dict_roundtrip(self):
        original = Message(
            message_type=MessageType.RESPONSE,
            sender=AgentRole.SCIENCE_SPECIALIST,
            recipient=AgentRole.ORCHESTRATOR,
            content="The answer is photosynthesis.",
            metadata={"reasoning": "Plants use light", "latency_ms": 150.0},
            question_id="q123",
        )
        d = original.to_dict()
        restored = Message.from_dict(d)
        self.assertEqual(restored.message_type, original.message_type)
        self.assertEqual(restored.sender, original.sender)
        self.assertEqual(restored.content, original.content)
        self.assertEqual(restored.question_id, original.question_id)

    def test_from_dict_with_none_recipient(self):
        msg = Message(MessageType.ROUTE, AgentRole.ORCHESTRATOR, "routing")
        d = msg.to_dict()
        restored = Message.from_dict(d)
        self.assertIsNone(restored.recipient)


class TestMessageConstructors(unittest.TestCase):
    """Test convenience message factory functions."""

    def test_make_task_message(self):
        msg = make_task_message(
            question="Who wrote Hamlet?",
            specialist=AgentRole.SCIENCE_SPECIALIST,
            question_id="q001",
            context=[("Shakespeare", ["He was a playwright"])],
        )
        self.assertEqual(msg.message_type, MessageType.TASK)
        self.assertEqual(msg.sender, AgentRole.ORCHESTRATOR)
        self.assertEqual(msg.recipient, AgentRole.SCIENCE_SPECIALIST)
        self.assertEqual(msg.content, "Who wrote Hamlet?")
        self.assertEqual(msg.question_id, "q001")
        self.assertIn("context", msg.metadata)

    def test_make_response_message(self):
        parent = make_task_message("q", AgentRole.MATH_SPECIALIST)
        msg = make_response_message(
            answer="42",
            sender=AgentRole.MATH_SPECIALIST,
            parent_id=parent.message_id,
            question_id="q001",
            reasoning="2 + 2 = 4, 4 * 10 + 2 = 42",
            tokens_used=128,
            latency_ms=234.5,
        )
        self.assertEqual(msg.message_type, MessageType.RESPONSE)
        self.assertEqual(msg.sender, AgentRole.MATH_SPECIALIST)
        self.assertEqual(msg.recipient, AgentRole.ORCHESTRATOR)
        self.assertEqual(msg.content, "42")
        self.assertEqual(msg.parent_message_id, parent.message_id)
        self.assertEqual(msg.metadata["tokens_used"], 128)
        self.assertAlmostEqual(msg.metadata["latency_ms"], 234.5)

    def test_make_route_message(self):
        msg = make_route_message(
            question="test?",
            specialists=["science", "math"],
            confidence=0.85,
            reasoning="needs factual + numeric",
            question_id="q002",
        )
        self.assertEqual(msg.message_type, MessageType.ROUTE)
        self.assertIsNone(msg.recipient)
        self.assertEqual(msg.metadata["specialists"], ["science", "math"])
        self.assertAlmostEqual(msg.metadata["confidence"], 0.85)

    def test_make_synthesis_message(self):
        msg = make_synthesis_message(
            final_answer="William Shakespeare",
            specialist_answers=[{"specialist": "science", "answer": "Shakespeare"}],
            question_id="q003",
        )
        self.assertEqual(msg.message_type, MessageType.SYNTHESIS)
        self.assertEqual(msg.content, "William Shakespeare")
        self.assertIn("specialist_answers", msg.metadata)

    def test_make_error_message(self):
        msg = make_error_message(
            error_text="Connection refused",
            sender=AgentRole.MATH_SPECIALIST,
            question_id="q004",
        )
        self.assertEqual(msg.message_type, MessageType.ERROR)
        self.assertEqual(msg.sender, AgentRole.MATH_SPECIALIST)
        self.assertEqual(msg.recipient, AgentRole.ORCHESTRATOR)
        self.assertTrue(msg.metadata.get("error"))


class TestMessageTypes(unittest.TestCase):
    """Test enum values."""

    def test_all_message_types_exist(self):
        expected = {"task", "response", "route", "synthesis", "error", "heartbeat"}
        actual = {mt.value for mt in MessageType}
        self.assertEqual(actual, expected)

    def test_all_agent_roles_exist(self):
        expected = {
            "orchestrator",
            "math_specialist",
            "science_specialist",
            "code_specialist",
        }
        actual = {r.value for r in AgentRole}
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
