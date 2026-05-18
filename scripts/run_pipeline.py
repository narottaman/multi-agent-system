"""
scripts/run_pipeline.py

Main multi-agent pipeline runner.

This script:
1. Reads configs from configs/agents_config.yaml and configs/hotpotqa_config.yaml
2. Starts vLLM servers for all 4 agents
3. Initialises the MessageBus and all agents
4. Loads and preprocesses HotpotQA eval subset
5. Runs each question through the full orchestration pipeline
6. Saves predictions + routing traces
7. Computes and logs EM/F1/routing metrics to W&B
8. Gracefully shuts down all vLLM servers

Architecture note:
Specialists run in daemon threads, each blocking on bus.receive_sync().
The orchestrator runs in the main thread, calling bus.send_sync() and
bus.receive_sync() per question. This avoids the complexity of asyncio
while achieving the message-passing architecture.

Usage:
    python scripts/run_pipeline.py \
        --agents-config configs/agents_config.yaml \
        --data-config configs/hotpotqa_config.yaml \
        --n-examples 1000 \
        --output-dir results/eval/run_001

    # Dry run (no vLLM servers, uses mock agents):
    python scripts/run_pipeline.py --dry-run --n-examples 10
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.code_agent import CodeAgent
from src.agents.math_agent import MathAgent
from src.agents.orchestrator import OrchestratorAgent
from src.agents.science_agent import ScienceAgent
from src.communication.message import AgentRole, Message, MessageType
from src.communication.message_bus import MessageBus
from src.evaluation.metrics import compute_metrics, compute_specialist_contribution, format_metrics_table
from src.evaluation.routing_eval import evaluate_routing, format_routing_report
from src.utils.hotpotqa_loader import HotpotQALoader
from src.utils.logging_utils import get_logger, init_wandb
from src.utils.model_loader import VLLMServerConfig, start_and_wait

logger = get_logger(__name__)


# ============================================================
# Argument parsing
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the multi-agent HotpotQA pipeline"
    )
    parser.add_argument(
        "--agents-config",
        default="configs/agents_config.yaml",
        help="Path to agents configuration YAML",
    )
    parser.add_argument(
        "--data-config",
        default="configs/hotpotqa_config.yaml",
        help="Path to dataset/eval configuration YAML",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=1000,
        help="Number of HotpotQA validation examples to evaluate on",
    )
    parser.add_argument(
        "--output-dir",
        default="results/eval",
        help="Directory for predictions, metrics, and routing traces",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use mock agents (no vLLM). For testing pipeline logic only.",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging",
    )
    parser.add_argument(
        "--skip-server-start",
        action="store_true",
        help="Assume vLLM servers are already running (skip subprocess launch)",
    )
    return parser.parse_args()


# ============================================================
# vLLM server management
# ============================================================

def start_all_servers(
    agents_cfg: Dict[str, Any],
) -> List[Any]:
    """
    Start all 4 vLLM servers and wait for them to be healthy.

    Returns:
        List of Popen objects (for cleanup).
    """
    procs = []
    server_configs = [
        ("orchestrator", 0),
        ("math_specialist", 1),
        ("science_specialist", 1),
        ("code_specialist", 1),
    ]

    for agent_key, default_gpu in server_configs:
        cfg = agents_cfg[agent_key]
        vllm = cfg["vllm"]
        gpu_id = cfg.get("gpu_id", default_gpu)

        server_cfg = VLLMServerConfig(
            model_path=cfg["model_path"],
            port=vllm["port"],
            gpu_id=gpu_id,
            tensor_parallel_size=vllm.get("tensor_parallel_size", 1),
            gpu_memory_utilization=vllm.get("gpu_memory_utilization", 0.85),
            max_model_len=vllm.get("max_model_len", 4096),
            max_num_seqs=vllm.get("max_num_seqs", 16),
            dtype=vllm.get("dtype", "float16"),
        )
        proc = start_and_wait(server_cfg, timeout=300)
        procs.append(proc)
        logger.info(f"Server for {agent_key} is ready on port {vllm['port']}")

    return procs


def stop_all_servers(procs: List[Any]) -> None:
    """Terminate all vLLM server processes."""
    for proc in procs:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception as e:
            logger.warning(f"Error stopping server: {e}")


# ============================================================
# Specialist thread runner
# ============================================================

def run_specialist_thread(agent, bus: MessageBus) -> None:
    """Target function for specialist daemon threads."""
    try:
        agent.run(bus)
    except Exception as e:
        logger.error(f"Specialist {agent.name} thread crashed: {e}")


# ============================================================
# Main pipeline
# ============================================================

def main() -> None:
    args = parse_args()

    # ---- Load configs ----
    with open(args.agents_config) as f:
        agents_cfg = yaml.safe_load(f)
    with open(args.data_config) as f:
        data_cfg = yaml.safe_load(f)

    sys_cfg = agents_cfg["system"]
    os.environ["HF_HOME"] = sys_cfg["hf_cache"]
    os.environ["LOG_DIR"] = "logs"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- W&B ----
    wandb_run = None
    if not args.no_wandb and not args.dry_run:
        wandb_run = init_wandb(
            project=sys_cfg["wandb_project"],
            run_name=f"pipeline_{int(time.time())}",
            config={"agents_config": agents_cfg, "data_config": data_cfg},
            entity=sys_cfg.get("wandb_entity"),
            tags=["pipeline", "hotpotqa", "multi-agent"],
        )

    # ---- Start vLLM servers ----
    server_procs = []
    if not args.dry_run and not args.skip_server_start:
        logger.info("Starting all vLLM servers...")
        server_procs = start_all_servers(agents_cfg)

    # ---- Build message bus ----
    bus_cfg = agents_cfg.get("message_bus", {})
    bus = MessageBus(
        max_queue_size=bus_cfg.get("max_queue_size", 256),
        log_dir="logs",
        ttl_seconds=bus_cfg.get("message_ttl_seconds", 60),
    )

    # ---- Subscribe orchestrator (it receives RESPONSE messages) ----
    bus.subscribe(AgentRole.ORCHESTRATOR)

    # ---- Build agents ----
    def _gen(key: str) -> Dict:
        return agents_cfg[key].get("generation", {})

    orchestrator = OrchestratorAgent(
        vllm_port=agents_cfg["orchestrator"]["vllm"]["port"],
        model_path=agents_cfg["orchestrator"]["model_path"],
        generation_config=_gen("orchestrator"),
        routing_config=agents_cfg["orchestrator"].get("routing", {}),
        wandb_run=wandb_run,
    )
    math_agent = MathAgent(
        vllm_port=agents_cfg["math_specialist"]["vllm"]["port"],
        model_path=agents_cfg["math_specialist"]["model_path"],
        generation_config=_gen("math_specialist"),
        wandb_run=wandb_run,
    )
    science_agent = ScienceAgent(
        vllm_port=agents_cfg["science_specialist"]["vllm"]["port"],
        model_path=agents_cfg["science_specialist"]["model_path"],
        generation_config=_gen("science_specialist"),
        wandb_run=wandb_run,
    )
    code_agent = CodeAgent(
        vllm_port=agents_cfg["code_specialist"]["vllm"]["port"],
        model_path=agents_cfg["code_specialist"]["model_path"],
        generation_config=_gen("code_specialist"),
        wandb_run=wandb_run,
    )

    # ---- Start specialist threads ----
    if not args.dry_run:
        specialist_threads = []
        for agent in [math_agent, science_agent, code_agent]:
            t = threading.Thread(
                target=run_specialist_thread,
                args=(agent, bus),
                daemon=True,
                name=f"thread-{agent.name}",
            )
            t.start()
            specialist_threads.append(t)
        logger.info("All specialist threads started")

    # ---- Load dataset ----
    loader = HotpotQALoader(
        config=data_cfg["dataset"]["config"],
        cache_dir=data_cfg["dataset"]["cache_dir"],
    )
    logger.info("Loading HotpotQA...")
    dataset = loader.load()
    examples = loader.get_eval_samples(
        dataset["validation"],
        n=args.n_examples,
        shuffle=True,
    )
    logger.info(f"Evaluating on {len(examples)} examples")

    # ---- Run pipeline ----
    predictions: List[str] = []
    ground_truths: List[str] = []
    question_types: List[str] = []
    question_levels: List[str] = []
    all_routing_results: List[Dict] = []
    all_specialist_answers: List[List[Dict]] = []
    raw_results: List[Dict] = []

    t_pipeline_start = time.time()

    for i, ex in enumerate(examples):
        try:
            if args.dry_run:
                # Mock result for dry run
                result = {
                    "answer": "dry_run_answer",
                    "routing": {"specialists": ["science"], "confidence": 0.9,
                                "reasoning": "dry run", "parse_error": ""},
                    "specialist_answers": [
                        {"specialist": "science", "answer": "dry_run_answer",
                         "reasoning": "", "latency_ms": 0}
                    ],
                    "latency_ms": 0,
                    "question_id": ex.get("id", ""),
                }
            else:
                result = orchestrator.answer(
                    question=ex["question"],
                    context=ex["context"],
                    bus=bus,
                    question_id=ex.get("id", ""),
                )

            predictions.append(result["answer"])
            ground_truths.append(ex["answer"])
            question_types.append(ex.get("type", "unknown"))
            question_levels.append(ex.get("level", "unknown"))
            all_routing_results.append(result["routing"])
            all_specialist_answers.append(result["specialist_answers"])
            raw_results.append({
                "id": ex.get("id", ""),
                "question": ex["question"],
                "gold_answer": ex["answer"],
                "prediction": result["answer"],
                "routing": result["routing"],
                "specialist_answers": result["specialist_answers"],
                "latency_ms": result["latency_ms"],
            })

        except Exception as e:
            logger.error(f"Error on example {i}: {e}")
            predictions.append("")
            ground_truths.append(ex["answer"])
            question_types.append(ex.get("type", "unknown"))
            question_levels.append(ex.get("level", "unknown"))
            all_routing_results.append({"specialists": [], "confidence": 0.0,
                                        "reasoning": "", "parse_error": str(e)})
            all_specialist_answers.append([])
            raw_results.append({"id": ex.get("id", ""), "error": str(e)})

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t_pipeline_start
            logger.info(
                f"  Pipeline: {i+1}/{len(examples)} | "
                f"{elapsed:.0f}s elapsed | "
                f"{(i+1)/elapsed:.2f} ex/s"
            )

    pipeline_time = time.time() - t_pipeline_start
    logger.info(f"Pipeline complete in {pipeline_time:.0f}s")

    # ---- Compute metrics ----
    metrics = compute_metrics(
        predictions=predictions,
        ground_truths=ground_truths,
        question_types=question_types,
        question_levels=question_levels,
    )
    print("\n" + format_metrics_table(metrics))

    routing_metrics = evaluate_routing(
        routing_results=all_routing_results,
        ground_truth_routing=[ex.get("routing_hint", []) for ex in examples],
        question_types=question_types,
    )
    print("\n" + format_routing_report(routing_metrics))

    contribution = compute_specialist_contribution(
        specialist_answers=all_specialist_answers,
        final_answers=predictions,
        ground_truths=ground_truths,
    )

    # ---- Save results ----
    preds_path = output_dir / "predictions.json"
    with open(preds_path, "w") as f:
        json.dump(raw_results, f, indent=2)

    metrics_out = {k: v for k, v in metrics.items() if k != "per_example"}
    metrics_out["routing"] = {k: v for k, v in routing_metrics.items() if k != "per_example"}
    metrics_out["specialist_contribution"] = contribution
    metrics_out["pipeline_time_s"] = pipeline_time
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=2)

    # Save audit log
    bus.save_audit_log(str(output_dir / "audit_log.json"))

    logger.info(f"Results saved to {output_dir}")

    # ---- W&B logging ----
    if wandb_run:
        wandb_run.log({
            "eval/exact_match": metrics["exact_match"],
            "eval/f1": metrics["f1"],
            "eval/n": metrics["n"],
            "routing/exact_match": routing_metrics["routing_exact_match"],
            "routing/recall": routing_metrics["routing_recall"],
            "routing/f1": routing_metrics["routing_f1"],
            "routing/fallback_rate": routing_metrics["fallback_rate"],
            "pipeline/total_time_s": pipeline_time,
            "pipeline/examples_per_second": len(examples) / pipeline_time,
        })
        for spec, contrib in contribution.items():
            wandb_run.log({
                f"contribution/{spec}/rate": contrib["contribution_rate"],
                f"contribution/{spec}/avg_f1": contrib["avg_f1"],
            })
        wandb_run.finish()

    # ---- Shutdown specialists ----
    if not args.dry_run:
        # Send shutdown heartbeat to each specialist
        for role in [AgentRole.MATH_SPECIALIST, AgentRole.SCIENCE_SPECIALIST, AgentRole.CODE_SPECIALIST]:
            from src.communication.message import Message, MessageType
            shutdown_msg = Message(
                message_type=MessageType.HEARTBEAT,
                sender=AgentRole.ORCHESTRATOR,
                recipient=role,
                content="shutdown",
            )
            bus.send_sync(shutdown_msg)
        time.sleep(2)

    # ---- Stop servers ----
    if server_procs:
        logger.info("Stopping vLLM servers...")
        stop_all_servers(server_procs)

    logger.info("[bold green]Pipeline complete.[/bold green]")


if __name__ == "__main__":
    main()
