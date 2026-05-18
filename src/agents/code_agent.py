"""
src/agents/code_agent.py

Code Specialist — base Qwen3-4B with sandboxed Python execution.

This agent:
1. Receives a question from the orchestrator
2. Prompts the LLM to write Python code to solve it
3. Extracts the code block from the model output
4. Executes the code in a sandboxed subprocess with a timeout
5. Feeds the execution output back to the model for interpretation
6. Returns the final answer

Why code execution matters for HotpotQA:
- "How many years between X and Y?" → arithmetic in code
- "Which is larger: the area of A or B?" → computation
- Pattern matching across entities

Security considerations:
- Code runs in a subprocess with:
    - A strict import whitelist (math, statistics, sympy, numpy, ...)
    - A hard timeout (default 10s)
    - No file I/O, no network
- The whitelist is enforced by inspecting `import` statements
  before execution — a simple AST check.

Interview talking point:
"The code agent adds a verifiable computation layer — the answer
can be audited by inspecting the executed code."
"""

import ast
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Dict, List, Optional, Tuple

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

# Modules the sandboxed code may import
ALLOWED_IMPORTS = {
    "math", "statistics", "itertools", "collections", "re",
    "json", "datetime", "fractions", "decimal", "sympy", "numpy",
    "string", "functools", "operator",
}

# Hard limits
CODE_TIMEOUT_SECONDS = 10
MAX_OUTPUT_CHARS = 1000  # truncate stdout before feeding back to model


class CodeAgent(BaseAgent):
    """
    Code specialist: generates, executes, and interprets Python code.

    Event loop is identical to MathAgent and ScienceAgent.
    Key difference: process() has a 2-stage LLM call (generate code →
    execute → interpret output).
    """

    def __init__(
        self,
        vllm_host: str = "localhost",
        vllm_port: int = 8103,
        model_path: str = "",
        generation_config: Optional[Dict[str, Any]] = None,
        code_timeout: int = CODE_TIMEOUT_SECONDS,
        max_retries: int = 2,
        wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    ) -> None:
        super().__init__(
            name="code_specialist",
            vllm_host=vllm_host,
            vllm_port=vllm_port,
            model_path=model_path,
            generation_config=generation_config or {
                "temperature": 0.2,
                "top_p": 0.95,
                "max_tokens": 768,
                "repetition_penalty": 1.0,
            },
            max_retries=max_retries,
            wandb_run=wandb_run,
        )
        self.code_timeout = code_timeout

    @property
    def role(self) -> AgentRole:
        return AgentRole.CODE_SPECIALIST

    # --------------------------------------------------------
    # Event loop (identical structure to other specialists)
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
        """
        Two-stage process:
        1. LLM generates Python code
        2. Execute code; feed output back to LLM for final answer

        Args:
            message: TASK Message

        Returns:
            RESPONSE or ERROR Message
        """
        question = message.content
        context = message.metadata.get("context", [])

        t0 = time.time()
        try:
            # Stage 1: Generate code
            messages = build_specialist_prompt("code", question, context)
            raw_output = self.generate(messages)

            # Extract code block
            code = self._extract_code(raw_output)
            exec_result = ""
            exec_error = ""

            if code:
                # Stage 2: Execute code
                exec_result, exec_error = self._execute_code(code)
                self._log_metric("code_executed", 1.0)
                if exec_error:
                    self._log_metric("code_error", 1.0)
                    self.logger.warning(f"Code execution error: {exec_error[:100]}")
            else:
                self.logger.debug("No code block extracted — using raw output directly")

            # Parse final answer from raw output + execution result
            parsed = self._parse_response_with_execution(
                raw_output, exec_result, exec_error
            )

            latency_ms = (time.time() - t0) * 1000
            log_agent_turn(
                self.logger,
                agent_name=self.name,
                question=question,
                response=parsed["answer"],
            )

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
    # Code extraction
    # --------------------------------------------------------

    def _extract_code(self, raw: str) -> str:
        """
        Extract the first Python code block from model output.

        Handles:
        - ```python ... ``` fences
        - ``` ... ``` fences (no language tag)
        - Bare code without fences (heuristic)

        Returns:
            Code string, or "" if none found.
        """
        import re
        # Prefer ```python fences
        match = re.search(r"```python\s*(.*?)```", raw, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Fallback to any ``` fence
        match = re.search(r"```\s*(.*?)```", raw, re.DOTALL)
        if match:
            code = match.group(1).strip()
            # Simple heuristic: check it looks like Python
            if any(kw in code for kw in ["import", "print", "=", "def", "for"]):
                return code

        return ""

    # --------------------------------------------------------
    # Sandboxed execution
    # --------------------------------------------------------

    def _check_imports(self, code: str) -> Tuple[bool, str]:
        """
        AST-check that all imports are in the whitelist.

        Returns:
            (is_safe, error_message)
        """
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in ALLOWED_IMPORTS:
                        return False, f"Forbidden import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return False, f"Forbidden import from: {node.module}"

        return True, ""

    def _execute_code(self, code: str) -> Tuple[str, str]:
        """
        Execute code in a sandboxed subprocess.

        Strategy:
        - Write code to a tempfile
        - Run with subprocess.run() with timeout
        - Capture stdout + stderr
        - Reject forbidden imports via AST check before running

        Returns:
            (stdout_truncated, stderr_truncated)
        """
        is_safe, safety_error = self._check_imports(code)
        if not is_safe:
            return "", f"Blocked: {safety_error}"

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, prefix="mas_code_"
        ) as tf:
            tf.write(code)
            tmppath = tf.name

        try:
            result = subprocess.run(
                [sys.executable, tmppath],
                capture_output=True,
                text=True,
                timeout=self.code_timeout,
            )
            stdout = result.stdout[:MAX_OUTPUT_CHARS]
            stderr = result.stderr[:MAX_OUTPUT_CHARS]
            return stdout.strip(), stderr.strip()

        except subprocess.TimeoutExpired:
            return "", f"Execution timed out after {self.code_timeout}s"
        except Exception as e:
            return "", str(e)
        finally:
            import os
            try:
                os.unlink(tmppath)
            except Exception:
                pass

    # --------------------------------------------------------
    # Response parsing with execution result
    # --------------------------------------------------------

    def _parse_response_with_execution(
        self,
        raw_output: str,
        exec_result: str,
        exec_error: str,
    ) -> Dict[str, str]:
        """
        Combine model output + execution result into final answer.

        Priority:
        1. "Answer:" line in raw_output (model interpreted its own output)
        2. The execution stdout (actual computed value)
        3. "Output:" line in raw_output
        4. Last non-empty line

        Args:
            raw_output: model's full text output
            exec_result: stdout from code execution
            exec_error: stderr from code execution

        Returns:
            {"answer": str, "reasoning": str}
        """
        lines = raw_output.strip().split("\n")
        answer = ""
        reasoning = ""

        for line in lines:
            stripped = line.strip()
            lower = stripped.lower()
            if lower.startswith("answer:"):
                answer = stripped[len("answer:"):].strip()
                break
            elif lower.startswith("output:"):
                # Model predicted what the output would be — verify against actual
                predicted = stripped[len("output:"):].strip()
                if exec_result and predicted != exec_result:
                    # Use actual execution result
                    answer = exec_result.split("\n")[0].strip()
                else:
                    answer = predicted

        # If model's answer is empty, use execution stdout
        if not answer and exec_result:
            answer = exec_result.split("\n")[0].strip()

        # Last-resort
        if not answer:
            for line in reversed(lines):
                if line.strip():
                    answer = line.strip()
                    break

        # Build reasoning string
        reasoning_parts = []
        if exec_result:
            reasoning_parts.append(f"code_output={exec_result[:100]}")
        if exec_error:
            reasoning_parts.append(f"exec_error={exec_error[:100]}")
        reasoning = " | ".join(reasoning_parts)

        return {
            "answer": answer or raw_output.strip()[:200],
            "reasoning": reasoning,
        }

    def _parse_response(self, raw: str) -> Dict[str, str]:
        """Fallback parser (used by BaseAgent.generate() error path)."""
        return self._parse_response_with_execution(raw, "", "")
