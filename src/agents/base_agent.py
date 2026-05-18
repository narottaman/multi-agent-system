"""
src/agents/base_agent.py

Abstract base class for all agents in the multi-agent system.

Every concrete agent (Orchestrator, MathAgent, ScienceAgent, CodeAgent)
must implement the abstract methods defined here. This guarantees:
1. A uniform interface for the message bus and router.
2. Shared vLLM client setup logic (DRY).
3. Common error handling and retry patterns.
4. Consistent W&B metric logging.
5. A health-check mechanism the pipeline can poll.

Design decisions:
- BaseAgent stores a VLLMClient but does NOT start the vLLM server.
  Server lifecycle is managed by run_pipeline.py to keep agents
  stateless and independently testable.
- generate() wraps the vLLM call with retry logic and latency tracking.
- All agents are thread-safe for concurrent use via message bus.
"""

import abc
import time
from threading import Lock
from typing import Any, Dict, List, Optional

import wandb

from src.communication.message import AgentRole, Message
from src.communication.message_bus import MessageBus
from src.utils.logging_utils import get_logger
from src.utils.model_loader import VLLMClient


class BaseAgent(abc.ABC):
    """
    Abstract base for all multi-agent system participants.

    Subclasses must implement:
        - role: AgentRole property
        - process(message) → Message
        - run(bus, **kwargs) — main event loop

    Subclasses may override:
        - generate() if they need non-standard LLM calls
        - _parse_response() to post-process model output
    """

    def __init__(
        self,
        name: str,
        vllm_host: str = "localhost",
        vllm_port: int = 8100,
        model_path: str = "",
        generation_config: Optional[Dict[str, Any]] = None,
        max_retries: int = 2,
        retry_delay: float = 1.0,
        wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    ) -> None:
        """
        Args:
            name: human-readable agent name for logging
            vllm_host: hostname of this agent's vLLM server
            vllm_port: port of this agent's vLLM server
            model_path: model identifier sent in vLLM API requests
            generation_config: dict of {temperature, top_p, max_new_tokens, ...}
            max_retries: number of retries on LLM call failure
            retry_delay: seconds to wait between retries
            wandb_run: active W&B run (or None to disable logging)
        """
        self.name = name
        self.model_path = model_path
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.wandb_run = wandb_run
        self._lock = Lock()
        self._call_count = 0
        self._error_count = 0
        self._total_latency_ms = 0.0

        self.logger = get_logger(f"agent.{name}")

        # Default generation config — subclasses override
        self.generation_config: Dict[str, Any] = {
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": 512,
            "repetition_penalty": 1.05,
        }
        if generation_config:
            self.generation_config.update(generation_config)

        # vLLM client — connects lazily on first generate() call
        self._client: Optional[VLLMClient] = None
        self._vllm_host = vllm_host
        self._vllm_port = vllm_port

    # --------------------------------------------------------
    # Abstract interface
    # --------------------------------------------------------

    @property
    @abc.abstractmethod
    def role(self) -> AgentRole:
        """Return the AgentRole enum for this agent."""

    @abc.abstractmethod
    def process(self, message: Message) -> Message:
        """
        Handle an incoming Message and return a response Message.

        Args:
            message: a TASK message from the orchestrator

        Returns:
            A RESPONSE (or ERROR) Message.
        """

    @abc.abstractmethod
    def run(self, bus: MessageBus, **kwargs: Any) -> None:
        """
        Main event loop. Blocks until shutdown signal.
        Typically: subscribe → loop(receive → process → send).

        Args:
            bus: the shared MessageBus instance
        """

    # --------------------------------------------------------
    # LLM call with retry and latency tracking
    # --------------------------------------------------------

    @property
    def client(self) -> VLLMClient:
        """Lazy-initialise the vLLM client."""
        if self._client is None:
            self._client = VLLMClient(
                host=self._vllm_host,
                port=self._vllm_port,
                model_path=self.model_path,
            )
        return self._client

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
    ) -> str:
        """
        Call the vLLM server with retry logic and latency tracking.

        Args:
            messages: OpenAI-format messages list
            temperature: override generation_config temperature
            max_tokens: override generation_config max_tokens
            stop: optional stop strings

        Returns:
            Generated text string (stripped).

        Raises:
            RuntimeError if all retries fail.
        """
        gen_kwargs = {
            "temperature": temperature or self.generation_config["temperature"],
            "top_p": self.generation_config["top_p"],
            "max_tokens": max_tokens or self.generation_config["max_tokens"],
            "repetition_penalty": self.generation_config.get("repetition_penalty", 1.0),
        }
        if stop:
            gen_kwargs["stop"] = stop

        last_error = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                response = self.client.chat(messages=messages, **gen_kwargs)
                text = self.client.extract_text(response)
                latency_ms = (time.time() - t0) * 1000

                with self._lock:
                    self._call_count += 1
                    self._total_latency_ms += latency_ms

                self._log_metric("latency_ms", latency_ms)
                self.logger.debug(
                    f"generate() ok | {latency_ms:.0f}ms | "
                    f"{len(text)} chars | attempt={attempt}"
                )
                return text

            except Exception as e:
                last_error = e
                with self._lock:
                    self._error_count += 1
                self.logger.warning(
                    f"generate() failed (attempt {attempt + 1}/{self.max_retries + 1}): {e}"
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (attempt + 1))

        raise RuntimeError(
            f"{self.name} generate() failed after {self.max_retries + 1} attempts: {last_error}"
        )

    # --------------------------------------------------------
    # Shared utilities
    # --------------------------------------------------------

    def _parse_response(self, raw: str) -> Dict[str, str]:
        """
        Default response parser. Extracts 'Answer:' line from
        chain-of-thought output.

        Subclasses override this for specialist-specific parsing.

        Args:
            raw: raw model output text

        Returns:
            Dict with "answer" and "reasoning" keys.
        """
        lines = raw.strip().split("\n")
        answer = ""
        reasoning_lines = []

        for line in lines:
            stripped = line.strip()
            if stripped.lower().startswith("answer:"):
                answer = stripped[len("answer:"):].strip()
            elif stripped.lower().startswith(("thought:", "reasoning:", "fact:")):
                reasoning_lines.append(stripped)
            elif not answer:
                reasoning_lines.append(stripped)

        if not answer and lines:
            # Fallback: use the last non-empty line as the answer
            answer = next(
                (l.strip() for l in reversed(lines) if l.strip()), raw.strip()
            )

        return {
            "answer": answer,
            "reasoning": " | ".join(reasoning_lines[:5]),
        }

    def is_healthy(self) -> bool:
        """Return True if the vLLM server backing this agent is reachable."""
        return self.client.is_healthy()

    def get_stats(self) -> Dict[str, Any]:
        """Return per-agent statistics for W&B and debugging."""
        with self._lock:
            avg_latency = (
                self._total_latency_ms / self._call_count
                if self._call_count > 0
                else 0.0
            )
            return {
                "agent": self.name,
                "call_count": self._call_count,
                "error_count": self._error_count,
                "avg_latency_ms": avg_latency,
                "error_rate": (
                    self._error_count / self._call_count
                    if self._call_count > 0
                    else 0.0
                ),
            }

    def _log_metric(self, key: str, value: float) -> None:
        """Log a scalar metric to W&B if a run is active."""
        if self.wandb_run is not None:
            try:
                self.wandb_run.log({f"{self.name}/{key}": value})
            except Exception:
                pass  # Never let W&B errors break the pipeline

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, port={self._vllm_port})"
