"""
src/communication/message_bus.py

In-process async message bus for multi-agent communication.

Architecture:
- MessageBus is a singleton-like coordinator that holds one queue
  per agent. Agents subscribe with their AgentRole.
- All message passing is async (asyncio.Queue) to prevent any
  one slow specialist from blocking others.
- The bus also maintains a full audit log of every message
  that passes through — essential for routing accuracy evaluation
  and post-hoc debugging.
- Thread-safe for use in a ThreadPoolExecutor (used by run_pipeline.py
  when parallelising independent specialist calls).

Why not sockets/gRPC?
- For a 4-agent system on the same node, queues have zero serialisation
  overhead and zero network latency.
- The architecture is cleanly separable: swap MessageBus for a Redis
  pub/sub or gRPC implementation without changing agent code.

Note:
    This module uses asyncio. If you call it from synchronous code,
    use asyncio.run(bus.send(...)) or run inside an async context.
"""

import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from src.communication.message import AgentRole, Message, MessageType
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class MessageBus:
    """
    Async message bus. Agents send and receive Message objects.

    Usage (async):
        bus = MessageBus(log_dir="logs")
        await bus.subscribe(AgentRole.MATH_SPECIALIST)
        await bus.send(msg)
        received = await bus.receive(AgentRole.MATH_SPECIALIST, timeout=30)

    Usage (sync wrapper for threaded code):
        bus.send_sync(msg)
        received = bus.receive_sync(AgentRole.MATH_SPECIALIST, timeout=30)
    """

    def __init__(
        self,
        max_queue_size: int = 256,
        log_dir: str = "logs",
        ttl_seconds: float = 60.0,
    ) -> None:
        self._queues: Dict[AgentRole, asyncio.Queue] = {}
        self._lock = Lock()
        self._max_queue_size = max_queue_size
        self._ttl_seconds = ttl_seconds
        self._audit_log: List[Dict[str, Any]] = []
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._message_count: Dict[MessageType, int] = defaultdict(int)
        logger.debug("MessageBus initialised")

    # --------------------------------------------------------
    # Subscription management
    # --------------------------------------------------------

    def subscribe(self, role: AgentRole) -> None:
        """
        Register an agent role with the bus.
        Creates a dedicated queue for that role.
        Idempotent — safe to call multiple times.
        """
        with self._lock:
            if role not in self._queues:
                self._queues[role] = asyncio.Queue(maxsize=self._max_queue_size)
                logger.debug(f"Agent {role.value} subscribed to bus")

    def unsubscribe(self, role: AgentRole) -> None:
        """Remove an agent's queue."""
        with self._lock:
            self._queues.pop(role, None)
            logger.debug(f"Agent {role.value} unsubscribed from bus")

    # --------------------------------------------------------
    # Async send / receive
    # --------------------------------------------------------

    async def send(self, message: Message) -> None:
        """
        Enqueue a message to its recipient's queue.

        If recipient is None (broadcast), enqueue to all subscribed
        agents except the sender. Used for ROUTE messages.

        Args:
            message: Message to send

        Raises:
            asyncio.QueueFull if recipient queue is full.
            KeyError if recipient is not subscribed.
        """
        self._audit(message)
        self._message_count[message.message_type] += 1

        if message.recipient is None:
            # Broadcast (e.g. ROUTE log messages)
            for role, queue in self._queues.items():
                if role != message.sender:
                    try:
                        queue.put_nowait(message)
                    except asyncio.QueueFull:
                        logger.warning(f"Queue full for {role.value} — dropping broadcast")
            return

        if message.recipient not in self._queues:
            raise KeyError(
                f"Recipient {message.recipient.value} not subscribed. "
                f"Call bus.subscribe(AgentRole.{message.recipient.name}) first."
            )

        await self._queues[message.recipient].put(message)
        logger.debug(
            f"Bus: {message.sender.value} → {message.recipient.value} "
            f"[{message.message_type.value}] id={message.message_id[:8]}"
        )

    async def receive(
        self,
        role: AgentRole,
        timeout: float = 30.0,
    ) -> Optional[Message]:
        """
        Dequeue the next message for the given role.

        Args:
            role: the receiving agent's role
            timeout: max seconds to wait

        Returns:
            Message, or None on timeout.
        """
        if role not in self._queues:
            raise KeyError(f"Role {role.value} not subscribed to bus")
        try:
            msg = await asyncio.wait_for(
                self._queues[role].get(),
                timeout=timeout,
            )
            # TTL check — discard stale messages
            age = time.time() - msg.timestamp
            if age > self._ttl_seconds:
                logger.warning(
                    f"Discarding stale message {msg.message_id[:8]} "
                    f"(age={age:.1f}s > TTL={self._ttl_seconds}s)"
                )
                return None
            return msg
        except asyncio.TimeoutError:
            logger.warning(f"Receive timeout for {role.value} after {timeout}s")
            return None

    # --------------------------------------------------------
    # Sync wrappers (for use in threading context)
    # --------------------------------------------------------

    def send_sync(self, message: Message) -> None:
        """Synchronous wrapper around send(). Creates event loop if needed."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Inside an async context — schedule coroutine
                asyncio.ensure_future(self.send(message))
            else:
                loop.run_until_complete(self.send(message))
        except RuntimeError:
            asyncio.run(self.send(message))

    def receive_sync(
        self,
        role: AgentRole,
        timeout: float = 30.0,
    ) -> Optional[Message]:
        """Synchronous wrapper around receive()."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                future = asyncio.run_coroutine_threadsafe(
                    self.receive(role, timeout), loop
                )
                return future.result(timeout=timeout + 5)
            else:
                return loop.run_until_complete(self.receive(role, timeout))
        except RuntimeError:
            return asyncio.run(self.receive(role, timeout))

    # --------------------------------------------------------
    # Audit log
    # --------------------------------------------------------

    def _audit(self, message: Message) -> None:
        """Append message to in-memory audit log."""
        self._audit_log.append(message.to_dict())

    def get_audit_log(self) -> List[Dict[str, Any]]:
        """Return full audit log (list of serialised messages)."""
        return list(self._audit_log)

    def get_routing_traces(self, question_id: str) -> List[Dict[str, Any]]:
        """
        Return all messages for a specific question_id.
        Used by routing_eval.py to reconstruct the routing trace.
        """
        return [m for m in self._audit_log if m.get("question_id") == question_id]

    def save_audit_log(self, filename: Optional[str] = None) -> Path:
        """
        Write audit log to JSON.

        Args:
            filename: optional custom filename; defaults to timestamped file.

        Returns:
            Path to the saved file.
        """
        ts = int(time.time())
        fname = filename or f"audit_log_{ts}.json"
        out_path = self._log_dir / fname
        with open(out_path, "w") as f:
            json.dump(self._audit_log, f, indent=2)
        logger.info(f"Audit log saved to {out_path} ({len(self._audit_log)} messages)")
        return out_path

    def get_stats(self) -> Dict[str, Any]:
        """Return summary statistics about bus activity."""
        return {
            "total_messages": len(self._audit_log),
            "by_type": {k.value: v for k, v in self._message_count.items()},
            "subscribed_agents": [r.value for r in self._queues],
            "queue_sizes": {
                r.value: self._queues[r].qsize() for r in self._queues
            },
        }

    def clear(self) -> None:
        """Drain all queues and clear audit log. Use between evaluation runs."""
        with self._lock:
            for q in self._queues.values():
                while not q.empty():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        break
        self._audit_log.clear()
        self._message_count.clear()
        logger.debug("MessageBus cleared")
