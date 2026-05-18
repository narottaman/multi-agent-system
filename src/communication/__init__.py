"""src/communication/__init__.py — Public exports for the communication package."""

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
from src.communication.message_bus import MessageBus
from src.communication.router import Router, RoutingResult

__all__ = [
    "Message",
    "MessageType",
    "AgentRole",
    "make_task_message",
    "make_response_message",
    "make_route_message",
    "make_synthesis_message",
    "make_error_message",
    "MessageBus",
    "Router",
    "RoutingResult",
]
