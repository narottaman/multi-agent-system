"""
src/agents/orchestrator.py

Orchestrator agent — the "brain" of the multi-agent system.

Responsibilities:
1. ROUTING: Given a HotpotQA question, decide which 1–3 specialists
   to call and in what order, using Qwen3-8B + prompt engineering.
2. DISPATCHING: Send TASK messages to specialists via the message bus.
3. COLLECTION: Wait for RESPONSE messages from each specialist.
4. SYNTHESIS: Combine specialist answers into a single final answer
   using a second LLM call (Qwen3-8B again).
5. TRACING: Record full routing traces for evaluation.

Design choices:
- Routing uses a structured JSON output format for machine-parseable
  decisions (see prompt_templates.py).
- Synthesis uses a separate prompt that explicitly lists each
  specialist's answer — the model decides which facts to trust.
- The orchestrator runs sequentially per question (no async) because
  the bottleneck is specialist LLM calls, not orchestrator compute.
  In production you'd paralllelise independent specialist calls.
- Specialists are called sequentially in routing order. A future
  extension could call independent specialists in parallel.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import wandb

from src.agents.base_agent import BaseAgent
from src.communication.message import (
    AgentRole,
    Message,
    MessageType,
    make_error_message,
    make_route_message,
    make_synthesis_message,
    make_task_message,
)
from src.communication.message_bus import MessageBus
from src.communication.router import Router, RoutingResult
from src.utils.logging_utils import get_logger, log_routing_decision
from src.utils.prompt_templates import (
    build_routing_prompt,
    build_synthesis_prompt,
    format_specialist_answers,
)


logger = get_logger(__name__)

# Role → receive timeout (seconds). Science model is slower post-SFT.
SPECIALIST_TIMEOUT: Dict[AgentRole, float] = {
    AgentRole.MATH_SPECIALIST: 30.0,
    AgentRole.SCIENCE_SPECIALIST: 45.0,
    AgentRole.CODE_SPECIALIST: 40.0,
}


class OrchestratorAgent(BaseAgent):
    """
    Orchestrator: Qwen3-8B with prompt-engineered routing and synthesis.

    This agent does NOT run a message-bus event loop like specialists do.
    Instead, it exposes answer(question, context, bus) which the pipeline
    calls per question. This is because the orchestrator is the pipeline
    entry point — it drives the flow, rather than reacting to messages.
    """

    def __init__(
        self,
        vllm_host: str = "localhost",
        vllm_port: int = 8100,
        model_path: str = "",
        generation_config: Optional[Dict[str, Any]] = None,
        routing_config: Optional[Dict[str, Any]] = None,
        max_retries: int = 2,
        wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    ) -> None:
        super().__init__(
            name="orchestrator",
            vllm_host=vllm_host,
            vllm_port=vllm_port,
            model_path=model_path,
            generation_config=generation_config or {
                "temperature": 0.1,
                "top_p": 0.9,
                "max_tokens": 512,
                "repetition_penalty": 1.1,
            },
            max_retries=max_retries,
            wandb_run=wandb_run,
        )

        routing_cfg = routing_config or {}
        self.router = Router(
            max_specialists=routing_cfg.get("max_specialists_per_query", 3),
            default_specialist="science",
            confidence_threshold=routing_cfg.get("confidence_threshold", 0.6),
        )
        self.synthesis_max_tokens: int = routing_cfg.get("synthesis_max_tokens", 1024)

        # Routing traces are accumulated here and flushed per question
        self._routing_traces: List[Dict[str, Any]] = []

    # --------------------------------------------------------
    # BaseAgent abstract interface
    # --------------------------------------------------------

    @property
    def role(self) -> AgentRole:
        return AgentRole.ORCHESTRATOR

    def process(self, message: Message) -> Message:
        """
        Not used by the orchestrator (it drives the loop, not reacts).
        Implemented to satisfy the abstract interface.
        """
        raise NotImplementedError(
            "OrchestratorAgent.process() should not be called directly. "
            "Use OrchestratorAgent.answer() instead."
        )

    def run(self, bus: MessageBus, **kwargs: Any) -> None:
        """
        Not used by the orchestrator.
        The pipeline calls answer() per question instead.
        """
        raise NotImplementedError(
            "OrchestratorAgent does not have an event loop. "
            "Call orchestrator.answer(question, context, bus) per question."
        )

    # --------------------------------------------------------
    # Main public API
    # --------------------------------------------------------

    def answer(
        self,
        question: str,
        context: List,
        bus: MessageBus,
        question_id: str = "",
    ) -> Dict[str, Any]:
        """
        Full orchestration pipeline for one question.

        Steps:
        1. Route → get list of specialists to call
        2. Dispatch → send TASK messages to each specialist
        3. Collect → receive RESPONSE messages
        4. Synthesise → produce final answer

        Args:
            question: HotpotQA question string
            context: HotpotQA context passages (List[Tuple[str, List[str]]])
            bus: shared MessageBus
            question_id: HotpotQA example ID for tracing

        Returns:
            Dict with keys:
                "answer": str — final answer
                "routing": RoutingResult.to_dict()
                "specialist_answers": List[Dict]
                "latency_ms": float — total wall time
                "question_id": str
        """
        t_start = time.time()
        self.logger.info(f"[Orchestrator] Processing: {question[:100]}")

        # ---- Step 1: Route ----
        routing = self._route(question, question_id, bus)
        log_routing_decision(
            self.logger, question,
            routing.specialists, routing.confidence, routing.reasoning
        )

        # ---- Step 2 & 3: Dispatch + Collect ----
        specialist_answers = self._dispatch_and_collect(
            question, context, routing, bus, question_id
        )

        # ---- Step 4: Synthesise ----
        final_answer = self._synthesise(question, specialist_answers)

        # ---- Build synthesis message for bus audit log ----
        synthesis_msg = make_synthesis_message(
            final_answer=final_answer,
            specialist_answers=specialist_answers,
            question_id=question_id,
        )
        bus.send_sync(synthesis_msg)

        latency_ms = (time.time() - t_start) * 1000
        self._log_metric("total_latency_ms", latency_ms)
        self._log_metric("num_specialists", len(routing.specialists))

        return {
            "answer": final_answer,
            "routing": routing.to_dict(),
            "specialist_answers": specialist_answers,
            "latency_ms": latency_ms,
            "question_id": question_id,
        }

    # --------------------------------------------------------
    # Step 1: Routing
    # --------------------------------------------------------

    def _route(
        self,
        question: str,
        question_id: str,
        bus: MessageBus,
    ) -> RoutingResult:
        """
        Call the orchestrator LLM to decide which specialists to use.
        Publishes a ROUTE message to the bus for audit logging.

        Returns:
            RoutingResult (always valid).
        """
        messages = build_routing_prompt(question)
        raw_output = self.generate(messages, temperature=0.1)

        routing = self.router.parse(raw_output, question=question)

        # Log routing decision to bus (broadcast — for audit only)
        route_msg = make_route_message(
            question=question,
            specialists=routing.specialists,
            confidence=routing.confidence,
            reasoning=routing.reasoning,
            question_id=question_id,
        )
        bus.send_sync(route_msg)

        if routing.is_fallback:
            self.logger.warning(
                f"Routing fallback used for question {question_id}: "
                f"{routing.parse_error}"
            )
            self._log_metric("routing_fallback", 1.0)
        else:
            self._log_metric("routing_confidence", routing.confidence)

        return routing

    # --------------------------------------------------------
    # Step 2+3: Dispatch and collect
    # --------------------------------------------------------

    def _dispatch_and_collect(
        self,
        question: str,
        context: List,
        routing: RoutingResult,
        bus: MessageBus,
        question_id: str,
    ) -> List[Dict[str, Any]]:
        """
        For each specialist in routing order:
          - Send a TASK message
          - Wait for a RESPONSE message
          - Append result to specialist_answers list

        Sequential for correctness (a later specialist could use earlier
        results, though currently we pass the original question to all).

        Returns:
            List of dicts: {"specialist", "answer", "reasoning", "latency_ms"}
        """
        specialist_answers: List[Dict[str, Any]] = []

        for i, (specialist_name, role) in enumerate(
            zip(routing.specialists, routing.roles)
        ):
            self.logger.info(
                f"  [{i+1}/{len(routing.specialists)}] "
                f"Dispatching to {specialist_name}"
            )

            # Create and send TASK message
            task_msg = make_task_message(
                question=question,
                specialist=role,
                question_id=question_id,
                context=context,
            )
            bus.send_sync(task_msg)

            # Wait for RESPONSE from this specialist
            timeout = SPECIALIST_TIMEOUT.get(role, 30.0)
            response_msg = bus.receive_sync(AgentRole.ORCHESTRATOR, timeout=timeout)

            if response_msg is None:
                self.logger.error(
                    f"Timeout waiting for {specialist_name} "
                    f"(>{timeout}s). Skipping."
                )
                specialist_answers.append({
                    "specialist": specialist_name,
                    "answer": "No response (timeout)",
                    "reasoning": "",
                    "latency_ms": timeout * 1000,
                    "error": True,
                })
                continue

            if response_msg.message_type == MessageType.ERROR:
                self.logger.error(
                    f"{specialist_name} returned error: {response_msg.content}"
                )
                specialist_answers.append({
                    "specialist": specialist_name,
                    "answer": f"Error: {response_msg.content}",
                    "reasoning": "",
                    "latency_ms": 0,
                    "error": True,
                })
                continue

            specialist_answers.append({
                "specialist": specialist_name,
                "answer": response_msg.content,
                "reasoning": response_msg.metadata.get("reasoning", ""),
                "latency_ms": response_msg.metadata.get("latency_ms", 0),
                "tokens_used": response_msg.metadata.get("tokens_used", 0),
                "error": False,
            })

        return specialist_answers

    # --------------------------------------------------------
    # Step 4: Synthesis
    # --------------------------------------------------------

    def _synthesise(
        self,
        question: str,
        specialist_answers: List[Dict[str, Any]],
    ) -> str:
        """
        Call the orchestrator LLM to synthesise a final answer
        from specialist responses.

        Returns:
            Final answer string (short, HotpotQA-style).
        """
        if not specialist_answers:
            return "I don't know."

        # Filter out error answers for synthesis
        valid_answers = [a for a in specialist_answers if not a.get("error")]
        if not valid_answers:
            return "I don't know."

        messages = build_synthesis_prompt(question, valid_answers)
        final = self.generate(
            messages,
            temperature=0.1,
            max_tokens=self.synthesis_max_tokens,
        )

        # HotpotQA answers are short — strip to first sentence if long
        final = final.strip()
        if len(final) > 300:
            # Take first sentence
            first_sent = final.split(".")[0].strip()
            if first_sent:
                final = first_sent

        self.logger.info(f"  [Synthesis] → '{final[:80]}'")
        return final

    # --------------------------------------------------------
    # Routing trace management
    # --------------------------------------------------------

    def get_routing_traces(self) -> List[Dict[str, Any]]:
        """Return accumulated routing traces. Call after a full eval run."""
        return list(self._routing_traces)

    def clear_traces(self) -> None:
        """Clear routing traces between eval runs."""
        self._routing_traces.clear()
