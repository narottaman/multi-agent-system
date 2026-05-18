# Multi-Agent System for HotpotQA

**Portfolio Project 3 — Nikhil Gangada**

A from-scratch multi-agent reasoning system that decomposes multi-hop questions
into specialist sub-tasks and synthesises the results. Built without LangGraph or
CrewAI — pure Python `asyncio` message passing over typed queues.

---

## Architecture

```
                     ┌──────────────────────────────────┐
                     │       OrchestratorAgent           │
                     │         Qwen3-8B | GPU 0          │
                     │                                    │
                     │  1. Route (LLM JSON → Router)     │
                     │  2. Dispatch via MessageBus        │
                     │  3. Synthesise specialist answers  │
                     └──────────┬───────────────┬────────┘
                                │               │
              ┌─────────────────┘               └──────────────────┐
              ▼                                                     ▼
   ┌─────────────────────┐                           ┌─────────────────────┐
   │    MathAgent         │                           │   ScienceAgent       │
   │  Qwen3-4B | GPU 1   │                           │  Qwen3-4B* | GPU 1  │
   │  port 8101          │                           │  port 8102           │
   │  Repo 1 checkpoint  │                           │  LoRA SFT on        │
   └─────────────────────┘                           │  ScienceQA text     │
                                                     └─────────────────────┘
   ┌─────────────────────┐
   │    CodeAgent         │
   │  Qwen3-4B | GPU 1   │
   │  port 8103           │
   │  base model +        │
   │  sandboxed exec      │
   └─────────────────────┘
```

*Science specialist: LoRA adapter (r=16, α=32) merged for vLLM serving.

**Communication** — `MessageBus` wraps one `asyncio.Queue` per `AgentRole`.
Messages are typed, frozen dataclasses with UUID IDs and TTL checks. An audit
log accumulates every message for post-hoc routing analysis.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| No LangGraph/CrewAI | Demonstrates systems understanding; no magic abstractions |
| Pure asyncio queues | Zero-overhead inter-thread messaging; deterministic for debugging |
| vLLM OpenAI-compat API | Standard interface; swappable backends |
| Reuse Repo 1 math checkpoint | Specialist already SFT'd on math reasoning (GRPO-trained) |
| LoRA → merge for vLLM | vLLM needs full weights; merging at inference-start avoids weight loading overhead |
| HotpotQA `fullwiki` | Harder than `distractor`; forces real multi-hop reasoning |

---

## Dataset

**HotpotQA** (`fullwiki` config) — 113k Wikipedia-grounded multi-hop Q&A pairs.
Evaluation runs on a 1 000-example validation subset.

Question types: `bridge` (chain reasoning), `comparison` (entity comparison).
Difficulty levels: `easy`, `medium`, `hard`.

---

## Models

| Agent | Model | GPU | Port | Training |
|---|---|---|---|---|
| Orchestrator | Qwen/Qwen3-8B | 0 | 8100 | Prompt-eng only |
| Math specialist | Qwen/Qwen3-4B | 1 | 8101 | GRPO SFT (Repo 1) |
| Science specialist | Qwen/Qwen3-4B | 1 | 8102 | LoRA SFT (ScienceQA) |
| Code specialist | Qwen/Qwen3-4B | 1 | 8103 | Base model |
| Baseline | Qwen/Qwen3-8B | — | 8200 | None (single-pass) |

GPU memory: ~16 GB (orchestrator) + ~24 GB (3 × 4B specialists) ≈ 40 GB total.
Fits comfortably on 2 × A100 80 GB.

---

## Quickstart

### 1. Pre-download models (login node)

```bash
conda activate ~/envs/gsm8k_agent
python scripts/download_models.py --cache-dir /scratch/ngangada/hf_cache
```

### 2. Train science specialist (one-time)

```bash
sbatch configs/slurm_train_science.sh
# Monitor: tail -f logs/slurm_science_sft_<JOBID>.out
```

### 3. Run the full pipeline

```bash
sbatch configs/slurm_pipeline.sh
# Results saved to: results/eval/run_<JOBID>/
```

### 4. Standalone evaluation

```bash
sbatch configs/slurm_eval.sh <JOBID>
# Produces: results/eval/run_<JOBID>/eval_report.json
```

### 5. Local dry-run (no GPU)

```bash
python scripts/run_pipeline.py \
    --agents-config configs/agents_config.yaml \
    --data-config configs/hotpotqa_config.yaml \
    --n-examples 5 \
    --dry-run \
    --skip-server-start \
    --no-wandb
```

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| **EM** | Exact match after normalisation (lower-case, strip articles/punct) |
| **Token F1** | Bag-of-words F1 between prediction and gold answer |
| **Routing P/R/F1** | Set-based precision/recall vs heuristic ground-truth routing |
| **Specialist contribution** | Which specialist's answer had highest F1 with gold per example |
| **Fallback rate** | % of questions routed via keyword fallback (LLM JSON parse failed) |

Expected improvements over single-agent baseline:
- **+4–8 EM points** on `bridge` questions (multi-hop benefits most from routing)
- **+3–6 F1 points** overall

---

## Running Tests

```bash
cd /scratch/ngangada/portfolio/multi-agent-system
pip install -e ".[dev]"

# All tests
pytest tests/ -v --tb=short

# With coverage
pytest tests/ --cov=src --cov-report=term-missing

# Single module
pytest tests/communication/ -v
pytest tests/agents/test_math_agent.py -v
```

No GPU or live vLLM server required — all agent tests mock HTTP calls.

---

## Repository Structure

```
multi-agent-system/
├── configs/
│   ├── agents_config.yaml        # Model paths, ports, GPU IDs
│   ├── hotpotqa_config.yaml      # Dataset config, eval subset size
│   ├── lora_config.yaml          # LoRA SFT hyperparameters
│   ├── slurm_pipeline.sh         # 2×A100, 4hr pipeline job
│   ├── slurm_eval.sh             # 1×A100, 1hr eval-only job
│   └── slurm_train_science.sh    # 1×A100, 6hr LoRA training
├── scripts/
│   ├── run_pipeline.py           # End-to-end orchestration entrypoint
│   ├── eval_multiagent.py        # Standalone metrics from saved predictions
│   ├── train_science_specialist.py
│   └── download_models.py
├── src/
│   ├── agents/                   # OrchestratorAgent, Math/Science/CodeAgent
│   ├── communication/            # Message, MessageBus, Router
│   ├── evaluation/               # EM/F1 metrics, routing eval, baseline
│   ├── specialists/              # LoRA SFT trainer for science agent
│   └── utils/                    # VLLMClient, HotpotQALoader, prompt templates
├── tests/                        # Unit tests (no GPU required)
├── notebooks/analysis.ipynb      # Results visualisation
├── requirements.txt
└── setup.py
```

---

## Interview Talking Points

1. **Why build message passing from scratch?**
   asyncio.Queue gives deterministic, auditable, zero-dependency inter-agent
   communication. Every message is logged — trivial to replay and debug routing
   decisions post-hoc. LangGraph abstracts this away at the cost of opacity.

2. **How does the orchestrator decide which specialists to call?**
   A single LLM call with a JSON schema prompt. The `Router` class implements
   three parse strategies (direct JSON → regex extraction → keyword fallback)
   so routing degrades gracefully when the LLM produces malformed output.

3. **Why merge the LoRA adapter before serving?**
   vLLM's CUDA kernels operate on full weight tensors. Serving with an
   unmerged adapter would require PEFT at inference-time, adding latency and
   preventing paged attention optimisations. `merge_and_unload()` bakes the
   adapter in once at setup time.

4. **What's the expected gain and why?**
   Multi-hop `bridge` questions require chaining two facts. Routing the numeric
   sub-problem to a math-specialised model and the factual sub-problem to a
   science-fine-tuned model reduces the burden on any single model. The
   orchestrator then synthesises — analogous to mixture-of-experts inference.

---

*Part of a three-project AI/ML portfolio. Repos 1 (GSM8K ReAct+GRPO) and 2
(ScienceQA multimodal agent) are in sibling directories.*
