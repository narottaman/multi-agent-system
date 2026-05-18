"""
src/agents/math_agent.py

Math Specialist — fine-tuned Qwen3-4B from Repo 1.

This agent reuses the GSM8K GRPO+SFT checkpoint from Repo 1.
It runs as an event loop waiting for TASK messages, processes
each with chain-of-thought math reasoning, and returns a RESPONSE.

Specialties:
- Arithmetic and algebra
- Counting and combinatorics
- Rate/ratio/percentage problems
- Comparative quantitative questions ("which is larger?")
- Age, distance, speed-time calculations

Output format:
    Thought: ...
    Thought: ...
    Answer: <short numeric or symbolic answer>

The _parse_response() override extracts the "Answer:" line and
all "Thought:" lines for the reasoning field.
"""

import time
from typing import Any, Dict, List, Optional

import wandb

from src.agents.base_agent import BaseAgent
from src.communication.message import (
    AgentRole,
    Message,
    MessageType,
    make_error_message,
    make_response_message,
)
from src.communication.message_bus import MessageBus
from src.utils.logging_utils import get_logger, log_agent_turn
from src.utils.prompt_templates import build_specialist_prompt

logger = get_logger(__name__)


class MathAgent(BaseAgent):
    """
    Math specialist agent backed by fine-tuned Qwen3-4B.

    Runs as a blocking event loop: subscribe → receive TASK → generate → send RESPONSE.
    Loop exits when it receives a HEARTBEAT with content "shutdown".
    """

    def __init__(
        self,
        vllm_host: str = "localhost",
        vllm_port: int = 8101,
        model_path: str = "",
        generation_config: Optional[Dict[str, Any]] = None,
        max_retries: int = 2,
        wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    ) -> None:
        super().__init__(
            name="math_specialist",
            vllm_host=vllm_host,
            vllm_port=vllm_port,
            model_path=model_path,
            generation_config=generation_config or {
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": 512,
                "repetition_penalty": 1.05,
            },
            max_retries=max_retries,
            wandb_run=wandb_run,
        )

    @property
    def role(self) -> AgentRole:
        return AgentRole.MATH_SPECIALIST

    # --------------------------------------------------------
    # Event loop
    # --------------------------------------------------------

    def run(self, bus: MessageBus, **kwargs: Any) -> None:
        """
        Subscribe to bus and process TASK messages until shutdown.

        The orchestrator sends TASK messages; this loop picks them up,
        generates a math answer, and sends RESPONSE back.

        Args:
            bus: shared MessageBus
            kwargs: unused — for interface compatibility
        """
        bus.subscribe(self.role)
        self.logger.info(f"[{self.name}] Started event loop")

        while True:
            msg = bus.receive_sync(self.role, timeout=60.0)

            if msg is None:
                # Timeout — check health and continue waiting
                if not self.is_healthy():
                    self.logger.error(f"[{self.name}] vLLM server unresponsive. Exiting.")
                    break
                continue

            # Shutdown signal
            if (
                msg.message_type == MessageType.HEARTBEAT
                and msg.content == "shutdown"
            ):
                self.logger.info(f"[{self.name}] Shutdown received. Exiting loop.")
                break

            if msg.message_type != MessageType.TASK:
                self.logger.debug(f"[{self.name}] Ignoring message type {msg.message_type}")
                continue

            # Process the task
            response = self.process(msg)
            bus.send_sync(response)

    # --------------------------------------------------------
    # Task processing
    # --------------------------------------------------------

    def process(self, message: Message) -> Message:
        """
        Generate a math answer for the given TASK message.

        Args:
            message: TASK Message with content=question,
                     metadata={"context": [...]}

        Returns:
            RESPONSE or ERROR Message.
        """
        question = message.content
        context = message.metadata.get("context", [])

        log_agent_turn(
            self.logger,
            agent_name=self.name,
            question=question,
            response="[generating...]",
        )

        t0 = time.time()
        try:
            messages = build_specialist_prompt("math", question, context)
            raw_output = self.generate(messages)
            latency_ms = (time.time() - t0) * 1000

            parsed = self._parse_response(raw_output)

            log_agent_turn(
                self.logger,
                agent_name=self.name,
                question=question,
                response=parsed["answer"],
            )
            self._log_metric("answer_length", len(parsed["answer"]))

            return make_response_message(
                answer=parsed["answer"],
                sender=self.role,
                parent_id=message.message_id,
                question_id=message.question_id or "",
                reasoning=parsed["reasoning"],
                latency_ms=latency_ms,
            )

        except Exception as e:
            self.logger.error(f"[{self.name}] process() error: {e}")
            return make_error_message(
                error_text=str(e),
                sender=self.role,
                parent_id=message.message_id,
                question_id=message.question_id or "",
            )

    # --------------------------------------------------------
    # Math-specific response parsing
    # --------------------------------------------------------

    def _parse_response(self, raw: str) -> Dict[str, str]:
        """
        Extract answer and reasoning from math chain-of-thought output.

        Expected format:
            Thought: step 1
            Thought: step 2
            Answer: 42

        Fallback: last line or full text.

        Args:
            raw: raw model output

        Returns:
            {"answer": str, "reasoning": str}
        """
        lines = raw.strip().split("\n")
        answer = ""
        thoughts: List[str] = []

        for line in lines:
            stripped = line.strip()
            lower = stripped.lower()
            if lower.startswith("answer:"):
                answer = stripped[len("answer:"):].strip()
            elif lower.startswith("thought:"):
                thoughts.append(stripped[len("thought:"):].strip())
            elif lower.startswith("therefore"):
                answer = stripped  # sometimes model writes "Therefore, 42."
            elif "=" in stripped and not answer:
                # catch lines like "x = 42"
                answer = stripped.split("=")[-1].strip()

        if not answer:
            # Fallback: last non-empty line
            for line in reversed(lines):
                if line.strip():
                    answer = line.strip()
                    break

        # Clean up common model artifacts
        answer = answer.replace("**", "").strip()
        if answer.endswith("."):
            answer = answer[:-1]

        return {
            "answer": answer or raw.strip()[:200],
            "reasoning": " → ".join(thoughts[:6]),
        }
