"""
src/agents/science_agent.py

Science Specialist — LoRA fine-tuned Qwen3-4B on ScienceQA text subset.

This agent handles factual and scientific questions:
- Biology, chemistry, physics, earth science
- Geography, history, world knowledge
- Entity lookups ("Who founded X?", "Where is Y?")
- Multi-hop factual chains (HotpotQA bridge questions)

Why ScienceQA fine-tuning?
- ScienceQA covers K-12 science with structured Q&A
- Fine-tuning improves calibrated factual retrieval
- Overlap with HotpotQA science sub-questions is high
- Demonstrates LoRA SFT workflow in portfolio

The agent is identical in structure to MathAgent — only the
prompt template and response parser differ.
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


class ScienceAgent(BaseAgent):
    """
    Science specialist backed by LoRA fine-tuned Qwen3-4B.

    Event loop: subscribe → receive TASK → generate → send RESPONSE.
    """

    def __init__(
        self,
        vllm_host: str = "localhost",
        vllm_port: int = 8102,
        model_path: str = "",
        generation_config: Optional[Dict[str, Any]] = None,
        max_retries: int = 2,
        wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    ) -> None:
        super().__init__(
            name="science_specialist",
            vllm_host=vllm_host,
            vllm_port=vllm_port,
            model_path=model_path,
            generation_config=generation_config or {
                "temperature": 0.3,
                "top_p": 0.9,
                "max_tokens": 512,
                "repetition_penalty": 1.05,
            },
            max_retries=max_retries,
            wandb_run=wandb_run,
        )

    @property
    def role(self) -> AgentRole:
        return AgentRole.SCIENCE_SPECIALIST

    # --------------------------------------------------------
    # Event loop
    # --------------------------------------------------------

    def run(self, bus: MessageBus, **kwargs: Any) -> None:
        bus.subscribe(self.role)
        self.logger.info(f"[{self.name}] Started event loop")

        while True:
            msg = bus.receive_sync(self.role, timeout=60.0)

            if msg is None:
                if not self.is_healthy():
                    self.logger.error(f"[{self.name}] vLLM server unresponsive. Exiting.")
                    break
                continue

            if (
                msg.message_type == MessageType.HEARTBEAT
                and msg.content == "shutdown"
            ):
                self.logger.info(f"[{self.name}] Shutdown received.")
                break

            if msg.message_type != MessageType.TASK:
                continue

            response = self.process(msg)
            bus.send_sync(response)

    # --------------------------------------------------------
    # Task processing
    # --------------------------------------------------------

    def process(self, message: Message) -> Message:
        question = message.content
        context = message.metadata.get("context", [])

        t0 = time.time()
        try:
            messages = build_specialist_prompt("science", question, context)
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
    # Science-specific response parsing
    # --------------------------------------------------------

    def _parse_response(self, raw: str) -> Dict[str, str]:
        """
        Parse science agent output:

            Fact: <key retrieved fact>
            Reasoning: <how fact answers question>
            Answer: <direct answer>

        Handles missing fields gracefully.
        """
        lines = raw.strip().split("\n")
        answer = ""
        facts: List[str] = []
        reasoning_parts: List[str] = []

        for line in lines:
            stripped = line.strip()
            lower = stripped.lower()
            if lower.startswith("answer:"):
                answer = stripped[len("answer:"):].strip()
            elif lower.startswith("fact:"):
                facts.append(stripped[len("fact:"):].strip())
            elif lower.startswith("reasoning:"):
                reasoning_parts.append(stripped[len("reasoning:"):].strip())

        if not answer:
            # Fallback: last non-empty line
            for line in reversed(lines):
                if line.strip():
                    answer = line.strip()
                    break

        # Clean answer
        answer = answer.strip().rstrip(".")

        # Compose reasoning from facts + reasoning lines
        reasoning_pieces = facts + reasoning_parts
        return {
            "answer": answer or raw.strip()[:200],
            "reasoning": " | ".join(reasoning_pieces[:5]),
        }
