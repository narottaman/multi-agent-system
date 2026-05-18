"""
src/communication/message.py

Typed message protocol for inter-agent communication.

Design:
- Every piece of data that flows between agents is a Message object.
- Messages are immutable dataclasses (frozen=True) to prevent
  accidental mutation as they pass through the message bus.
- MessageType enum encodes the full set of message semantics:
    TASK      → orchestrator assigns work to a specialist
    RESPONSE  → specialist returns result to orchestrator
    ROUTE     → orchestrator's routing decision (for logging)
    SYNTHESIS → orchestrator's final answer
    ERROR     → any agent signals a failure
    HEARTBEAT → health check
- AgentMessage wraps Message for the bus with routing metadata.

Why not just use dicts?
- Type safety catches bugs at definition time, not runtime.
- dataclass fields are self-documenting.
- Serialisation/deserialisation via to_dict/from_dict makes
  logging and replay straightforward.
"""

import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class MessageType(Enum):
    TASK = "task"               # orchestrator → specialist: "here's your sub-question"
    RESPONSE = "response"       # specialist → orchestrator: "here's my answer"
    ROUTE = "route"             # orchestrator → bus: routing decision record
    SYNTHESIS = "synthesis"     # orchestrator → caller: final synthesised answer
    ERROR = "error"             # any agent → bus: error notification
    HEARTBEAT = "heartbeat"     # bus → agent: health check ping


class AgentRole(Enum):
    ORCHESTRATOR = "orchestrator"
    MATH_SPECIALIST = "math_specialist"
    SCIENCE_SPECIALIST = "science_specialist"
    CODE_SPECIALIST = "code_specialist"


@dataclass(frozen=True)
class Message:
    """
    Core message unit. Immutable once created.

    Fields:
        message_id: UUID string — unique per message
        message_type: MessageType enum
        sender: AgentRole of the sending agent
        recipient: AgentRole of the intended recipient (or None for broadcast)
        content: main payload (question, answer, routing info, etc.)
        metadata: arbitrary key-value annotations (timing, tokens, confidence)
        parent_message_id: UUID of the message this is a reply to (for tracing)
        question_id: HotpotQA example ID this message belongs to
        timestamp: Unix timestamp float (set by sender)
    """

    message_type: MessageType
    sender: AgentRole
    content: str
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    recipient: Optional[AgentRole] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_message_id: Optional[str] = None
    question_id: Optional[str] = None
    timestamp: float = field(default_factory=lambda: __import__("time").time())

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to JSON-serialisable dict."""
        d = asdict(self)
        d["message_type"] = self.message_type.value
        d["sender"] = self.sender.value
        d["recipient"] = self.recipient.value if self.recipient else None
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Message":
        """Deserialise from dict (e.g. loaded from JSON log)."""
        d = dict(d)
        d["message_type"] = MessageType(d["message_type"])
        d["sender"] = AgentRole(d["sender"])
        if d.get("recipient"):
            d["recipient"] = AgentRole(d["recipient"])
        return cls(**d)


# ============================================================
# Specialised message constructors (convenience functions)
# ============================================================

def make_task_message(
    question: str,
    specialist: AgentRole,
    question_id: str = "",
    context: Optional[List] = None,
    parent_id: Optional[str] = None,
) -> Message:
    """
    Create a TASK message from the orchestrator to a specialist.

    Args:
        question: the (possibly decomposed) sub-question
        specialist: target specialist AgentRole
        question_id: HotpotQA example ID
        context: HotpotQA context passages (stored in metadata)
        parent_id: orchestrator's ROUTE message ID

    Returns:
        Immutable Message with type TASK.
    """
    return Message(
        message_type=MessageType.TASK,
        sender=AgentRole.ORCHESTRATOR,
        recipient=specialist,
        content=question,
        metadata={"context": context or []},
        parent_message_id=parent_id,
        question_id=question_id,
    )


def make_response_message(
    answer: str,
    sender: AgentRole,
    parent_id: str,
    question_id: str = "",
    reasoning: str = "",
    tokens_used: int = 0,
    latency_ms: float = 0.0,
) -> Message:
    """
    Create a RESPONSE message from a specialist to the orchestrator.

    Args:
        answer: the specialist's answer text
        sender: the specialist's AgentRole
        parent_id: message_id of the TASK being responded to
        question_id: HotpotQA example ID
        reasoning: chain-of-thought or explanation
        tokens_used: token count for W&B logging
        latency_ms: inference latency in milliseconds

    Returns:
        Immutable Message with type RESPONSE.
    """
    return Message(
        message_type=MessageType.RESPONSE,
        sender=sender,
        recipient=AgentRole.ORCHESTRATOR,
        content=answer,
        metadata={
            "reasoning": reasoning,
            "tokens_used": tokens_used,
            "latency_ms": latency_ms,
        },
        parent_message_id=parent_id,
        question_id=question_id,
    )


def make_route_message(
    question: str,
    specialists: List[str],
    confidence: float,
    reasoning: str,
    question_id: str = "",
) -> Message:
    """
    Create a ROUTE message recording the orchestrator's routing decision.
    Not sent to specialists — published to bus for logging only.
    """
    return Message(
        message_type=MessageType.ROUTE,
        sender=AgentRole.ORCHESTRATOR,
        recipient=None,
        content=question,
        metadata={
            "specialists": specialists,
            "confidence": confidence,
            "reasoning": reasoning,
        },
        question_id=question_id,
    )


def make_synthesis_message(
    final_answer: str,
    specialist_answers: List[Dict[str, Any]],
    question_id: str = "",
    parent_id: Optional[str] = None,
) -> Message:
    """
    Create a SYNTHESIS message containing the orchestrator's final answer.
    This is what the pipeline returns to the caller.
    """
    return Message(
        message_type=MessageType.SYNTHESIS,
        sender=AgentRole.ORCHESTRATOR,
        recipient=None,
        content=final_answer,
        metadata={"specialist_answers": specialist_answers},
        parent_message_id=parent_id,
        question_id=question_id,
    )


def make_error_message(
    error_text: str,
    sender: AgentRole,
    parent_id: Optional[str] = None,
    question_id: str = "",
) -> Message:
    """Create an ERROR message for failure signalling."""
    return Message(
        message_type=MessageType.ERROR,
        sender=sender,
        recipient=AgentRole.ORCHESTRATOR,
        content=error_text,
        metadata={"error": True},
        parent_message_id=parent_id,
        question_id=question_id,
    )
