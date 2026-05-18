"""
src/evaluation/baseline.py

Single-agent baseline for comparison with the multi-agent system.

The baseline uses the same Qwen3-8B orchestrator model but WITHOUT
any specialists — it answers each HotpotQA question in a single pass.

This isolates the contribution of the specialist routing architecture:
    multi-agent EM/F1 - baseline EM/F1 = value of specialisation

Portfolio talking point:
"We ran a rigorous single-agent baseline using the same model and same
prompting style, isolating the pure contribution of the multi-agent
routing + specialisation architecture."

Implementation:
- Spawns a separate vLLM server on port 8200 (avoids conflict with
  the orchestrator's server on 8100)
- Uses the same generation config as the orchestrator
- Evaluates on the same 1000-example eval subset
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import wandb

from src.utils.logging_utils import get_logger
from src.utils.model_loader import VLLMClient
from src.evaluation.metrics import compute_metrics, format_metrics_table

logger = get_logger(__name__)

BASELINE_SYSTEM_PROMPT = """You are a knowledgeable assistant. Answer the given
question as accurately and concisely as possible. For multi-hop questions,
reason step by step, then provide a short final answer.

Your answer should be brief — typically a name, a number, a date, or "yes"/"no"."""

BASELINE_USER_TEMPLATE = """Question: {question}

Background information:
{context}

Provide a concise answer."""


class SingleAgentBaseline:
    """
    Single-agent baseline that answers HotpotQA questions in one pass
    using Qwen3-8B without any specialist routing.
    """

    def __init__(
        self,
        vllm_host: str = "localhost",
        vllm_port: int = 8200,
        model_path: str = "",
        generation_config: Optional[Dict[str, Any]] = None,
        wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    ) -> None:
        self.client = VLLMClient(
            host=vllm_host,
            port=vllm_port,
            model_path=model_path,
        )
        self.gen_config = generation_config or {
            "temperature": 0.1,
            "top_p": 0.9,
            "max_tokens": 512,
            "repetition_penalty": 1.1,
        }
        self.wandb_run = wandb_run
        logger.info(f"SingleAgentBaseline initialised on port {vllm_port}")

    def _format_context(self, context: List) -> str:
        """Truncate and format context passages."""
        parts = []
        for item in context[:5]:  # limit to 5 passages
            if isinstance(item, (list, tuple)) and len(item) == 2:
                title, sentences = item
                if isinstance(sentences, list):
                    text = " ".join(sentences[:3])  # first 3 sentences per passage
                else:
                    text = str(sentences)[:200]
                parts.append(f"[{title}] {text}")
        full = "\n".join(parts)
        return full[:1500]  # hard cap

    def answer_one(self, question: str, context: List) -> Dict[str, Any]:
        """
        Answer a single question.

        Returns:
            {"answer": str, "latency_ms": float}
        """
        ctx_str = self._format_context(context)
        messages = [
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": BASELINE_USER_TEMPLATE.format(
                    question=question, context=ctx_str
                ),
            },
        ]

        t0 = time.time()
        try:
            resp = self.client.chat(messages=messages, **self.gen_config)
            raw = self.client.extract_text(resp)
            latency_ms = (time.time() - t0) * 1000

            # Extract short answer (last "Answer:" line or last line)
            answer = self._extract_answer(raw)
            return {"answer": answer, "latency_ms": latency_ms, "error": False}

        except Exception as e:
            latency_ms = (time.time() - t0) * 1000
            logger.error(f"Baseline answer_one() error: {e}")
            return {"answer": "", "latency_ms": latency_ms, "error": True}

    def _extract_answer(self, raw: str) -> str:
        """Extract final answer from model output."""
        lines = raw.strip().split("\n")
        for line in reversed(lines):
            stripped = line.strip().lower()
            if stripped.startswith("answer:"):
                return line.strip()[len("answer:"):].strip()
        # Fallback: last non-empty line
        for line in reversed(lines):
            if line.strip():
                return line.strip()
        return raw.strip()[:200]

    def evaluate(
        self,
        examples: List[Dict[str, Any]],
        output_dir: str = "results/eval",
        save_predictions: bool = True,
    ) -> Dict[str, Any]:
        """
        Run baseline evaluation on a list of preprocessed HotpotQA examples.

        Args:
            examples: list of preprocessed examples from HotpotQALoader
            output_dir: directory to save predictions and metrics
            save_predictions: whether to save per-example predictions

        Returns:
            Evaluation results dict with EM, F1, and per-example breakdown.
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        predictions: List[str] = []
        ground_truths: List[str] = []
        question_types: List[str] = []
        question_levels: List[str] = []
        raw_results: List[Dict[str, Any]] = []

        logger.info(f"Running baseline on {len(examples)} examples...")

        for i, ex in enumerate(examples):
            result = self.answer_one(ex["question"], ex["context"])
            predictions.append(result["answer"])
            ground_truths.append(ex["answer"])
            question_types.append(ex.get("type", "unknown"))
            question_levels.append(ex.get("level", "unknown"))
            raw_results.append({
                "id": ex.get("id", ""),
                "question": ex["question"],
                "prediction": result["answer"],
                "ground_truth": ex["answer"],
                "latency_ms": result["latency_ms"],
                "error": result["error"],
            })

            if (i + 1) % 100 == 0:
                logger.info(f"  Baseline: {i+1}/{len(examples)}")

        # Compute metrics
        metrics = compute_metrics(
            predictions=predictions,
            ground_truths=ground_truths,
            question_types=question_types,
            question_levels=question_levels,
        )
        metrics["model"] = "single_agent_baseline"
        metrics["n_examples"] = len(examples)

        logger.info("\n" + format_metrics_table(metrics))

        if save_predictions:
            pred_path = Path(output_dir) / "baseline_predictions.json"
            with open(pred_path, "w") as f:
                json.dump(raw_results, f, indent=2)
            metrics_path = Path(output_dir) / "baseline_metrics.json"
            with open(metrics_path, "w") as f:
                json.dump(
                    {k: v for k, v in metrics.items() if k != "per_example"},
                    f, indent=2
                )

        if self.wandb_run:
            self.wandb_run.log({
                "baseline/exact_match": metrics["exact_match"],
                "baseline/f1": metrics["f1"],
            })

        return metrics
