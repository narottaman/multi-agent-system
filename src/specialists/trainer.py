"""
src/specialists/trainer.py

LoRA SFT trainer for the science specialist.

Uses HuggingFace PEFT + TRL's SFTTrainer to fine-tune
Qwen3-4B on the text-only subset of ScienceQA.

After training:
1. LoRA adapters are saved to checkpoints/science_specialist/adapter/
2. Adapters are merged into the base model (full weights)
3. Merged model is saved to checkpoints/science_specialist/ for vLLM serving

Why merge instead of serving with PEFT adapter?
- vLLM requires a standard HuggingFace model directory
- Merged model loads faster at inference time
- No PEFT dependency at serving time

Usage:
    python scripts/train_science_specialist.py
    (which calls ScienceSpecialistTrainer.train())
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from datasets import Dataset, DatasetDict, load_dataset

from src.utils.logging_utils import get_logger, init_wandb
from src.utils.model_loader import HFModelLoader

logger = get_logger(__name__)


def load_scienceqa_text_only(
    cache_dir: str,
    max_train: int = 8000,
    max_eval: int = 500,
    seed: int = 42,
) -> DatasetDict:
    """
    Load ScienceQA and filter to text-only examples
    (no image context — Qwen3-4B is not a VL model).

    ScienceQA structure:
        {
          "id": int,
          "question": str,
          "choices": [str, ...],
          "answer": int,           # index into choices
          "hint": str,
          "image": str | None,
          "subject": str,
          "topic": str,
          ...
        }

    Args:
        cache_dir: HuggingFace cache directory
        max_train: max training examples (text-only subset)
        max_eval: max eval examples
        seed: random seed for shuffling

    Returns:
        DatasetDict with "train" and "validation" splits.
    """
    logger.info("Loading ScienceQA from HuggingFace...")
    dataset = load_dataset(
        "derek-thomas/ScienceQA",
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    def is_text_only(example: Dict) -> bool:
        """Return True if example has no image (text-only)."""
        return example.get("image") is None or example.get("image") == ""

    def format_example(example: Dict) -> Dict:
        """
        Format a ScienceQA example into a training string.

        Format:
            Answer the following science question. Choose the correct option
            and explain your reasoning.

            Question: <question>
            Options: (A) ... (B) ... (C) ...
            Hint: <hint>

            Answer: (X) <answer text>
        """
        choices = example.get("choices", [])
        choice_labels = ["(A)", "(B)", "(C)", "(D)", "(E)"]
        choices_str = " ".join(
            f"{label} {ch}"
            for label, ch in zip(choice_labels, choices)
        )

        answer_idx = example.get("answer", 0)
        answer_label = choice_labels[answer_idx] if answer_idx < len(choice_labels) else "(A)"
        answer_text_raw = choices[answer_idx] if answer_idx < len(choices) else ""
        answer_text = f"{answer_label} {answer_text_raw}"

        hint = example.get("hint", "") or ""
        question = example.get("question", "")

        prompt = (
            "Answer the following science question. "
            "Choose the correct option and explain your reasoning.\n\n"
            f"Question: {question}\n"
            f"Options: {choices_str}\n"
            f"Hint: {hint}\n\n"
            f"Answer: {answer_text}"
        )
        return {"text": prompt}

    train_filtered = dataset["train"].filter(is_text_only)
    val_filtered = dataset["validation"].filter(is_text_only)

    train_filtered = train_filtered.shuffle(seed=seed).select(
        range(min(max_train, len(train_filtered)))
    )
    val_filtered = val_filtered.shuffle(seed=seed).select(
        range(min(max_eval, len(val_filtered)))
    )

    train_formatted = train_filtered.map(format_example, remove_columns=train_filtered.column_names)
    val_formatted = val_filtered.map(format_example, remove_columns=val_filtered.column_names)

    logger.info(
        f"ScienceQA text-only: train={len(train_formatted)}, "
        f"val={len(val_formatted)}"
    )
    return DatasetDict({"train": train_formatted, "validation": val_formatted})


class ScienceSpecialistTrainer:
    """
    Orchestrates LoRA SFT training for the science specialist.

    Usage:
        trainer = ScienceSpecialistTrainer(config_path="configs/lora_config.yaml")
        trainer.train()
        trainer.merge_and_save()
    """

    def __init__(self, config_path: str = "configs/lora_config.yaml") -> None:
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.model_cfg = self.config["model"]
        self.lora_cfg = self.config["lora"]
        self.train_cfg = self.config["training"]
        self.data_cfg = self.config["data"]
        self.merge_cfg = self.config["merge"]

        # Set HF cache
        hf_cache = self.model_cfg.get(
            "cache_dir", os.environ.get("HF_HOME", "/scratch/ngangada/hf_cache")
        )
        os.environ["HF_HOME"] = hf_cache

        self.loader = HFModelLoader(
            model_path=self.model_cfg["base_model_path"],
            hf_cache=hf_cache,
        )

    def train(self) -> str:
        """
        Run LoRA SFT training.

        Returns:
            Path to saved adapter checkpoint.
        """
        try:
            import torch
            from peft import LoraConfig, TaskType, get_peft_model
            from transformers import TrainingArguments
            from trl import SFTTrainer
        except ImportError as e:
            raise ImportError(
                f"Required package not found: {e}. "
                "Install with: pip install peft trl transformers"
            ) from e

        # ---- Load model ----
        logger.info("Loading base model for training...")
        model, tokenizer = self.loader.load_model_for_training(
            torch_dtype=self.model_cfg.get("torch_dtype", "float16"),
            device_map=self.model_cfg.get("device_map", "auto"),
        )

        # ---- Apply LoRA ----
        lora_config = LoraConfig(
            r=self.lora_cfg["r"],
            lora_alpha=self.lora_cfg["lora_alpha"],
            target_modules=self.lora_cfg["target_modules"],
            lora_dropout=self.lora_cfg["lora_dropout"],
            bias=self.lora_cfg["bias"],
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        # ---- Load dataset ----
        dataset = load_scienceqa_text_only(
            cache_dir=os.environ["HF_HOME"],
            max_train=self.data_cfg.get("max_train_samples", 8000),
            max_eval=self.data_cfg.get("max_eval_samples", 500),
        )

        # ---- Training arguments ----
        adapter_output = str(
            Path(self.train_cfg["output_dir"]) / "adapter"
        )
        training_args = TrainingArguments(
            output_dir=adapter_output,
            num_train_epochs=self.train_cfg["num_train_epochs"],
            per_device_train_batch_size=self.train_cfg["per_device_train_batch_size"],
            per_device_eval_batch_size=self.train_cfg["per_device_eval_batch_size"],
            gradient_accumulation_steps=self.train_cfg["gradient_accumulation_steps"],
            learning_rate=self.train_cfg["learning_rate"],
            lr_scheduler_type=self.train_cfg["lr_scheduler_type"],
            warmup_ratio=self.train_cfg["warmup_ratio"],
            weight_decay=self.train_cfg["weight_decay"],
            max_grad_norm=self.train_cfg["max_grad_norm"],
            fp16=self.train_cfg.get("fp16", True),
            bf16=self.train_cfg.get("bf16", False),
            optim=self.train_cfg.get("optim", "paged_adamw_8bit"),
            dataloader_num_workers=self.train_cfg.get("dataloader_num_workers", 2),
            logging_steps=self.train_cfg.get("logging_steps", 10),
            eval_steps=self.train_cfg.get("eval_steps", 100),
            save_steps=self.train_cfg.get("save_steps", 100),
            save_total_limit=self.train_cfg.get("save_total_limit", 2),
            load_best_model_at_end=self.train_cfg.get("load_best_model_at_end", True),
            metric_for_best_model=self.train_cfg.get("metric_for_best_model", "eval_loss"),
            greater_is_better=self.train_cfg.get("greater_is_better", False),
            report_to=self.train_cfg.get("report_to", "wandb"),
            run_name=self.train_cfg.get("run_name", "science-specialist-lora"),
            seed=self.train_cfg.get("seed", 42),
            evaluation_strategy="steps",
            save_strategy="steps",
        )

        # ---- SFTTrainer ----
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            dataset_text_field="text",
            max_seq_length=self.train_cfg.get("max_seq_length", 1024),
            args=training_args,
        )

        logger.info("Starting LoRA SFT training...")
        trainer.train()
        trainer.save_model(adapter_output)
        tokenizer.save_pretrained(adapter_output)
        logger.info(f"Adapter saved to {adapter_output}")

        return adapter_output

    def merge_and_save(self) -> str:
        """
        Merge LoRA adapter into base model and save full weights.
        This is required for vLLM serving.

        Returns:
            Path to merged model directory.
        """
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("peft not installed. Run: pip install peft")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter_path = str(Path(self.train_cfg["output_dir"]) / "adapter")
        merged_path = self.merge_cfg["merged_output_dir"]

        logger.info(f"Merging adapter from {adapter_path} into base model...")

        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_cfg["base_model_path"],
            torch_dtype=torch.float16,
            device_map="cpu",   # merge on CPU to avoid GPU OOM
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_cfg["base_model_path"],
            trust_remote_code=True,
        )

        model = PeftModel.from_pretrained(base_model, adapter_path)
        merged = model.merge_and_unload()

        Path(merged_path).mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_path)
        tokenizer.save_pretrained(merged_path)

        logger.info(f"Merged model saved to {merged_path}")
        return merged_path
