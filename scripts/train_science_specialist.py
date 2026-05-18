"""
scripts/train_science_specialist.py

Entry point for science specialist LoRA SFT training.

Usage:
    python scripts/train_science_specialist.py \
        --config configs/lora_config.yaml \
        [--merge-only]   # skip training, just merge existing adapter
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import wandb
from src.specialists.trainer import ScienceSpecialistTrainer
from src.utils.logging_utils import get_logger, init_wandb
import yaml

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train science specialist via LoRA SFT")
    parser.add_argument("--config", default="configs/lora_config.yaml")
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip training; only merge existing adapter and save",
    )
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if not args.no_wandb:
        init_wandb(
            project="multi-agent-hotpotqa",
            run_name=cfg["training"].get("run_name", "science-specialist-lora"),
            config=cfg,
            tags=["science-specialist", "lora", "sft"],
        )

    trainer = ScienceSpecialistTrainer(config_path=args.config)

    if not args.merge_only:
        logger.info("Starting LoRA SFT training...")
        adapter_path = trainer.train()
        logger.info(f"Training complete. Adapter at: {adapter_path}")
    else:
        logger.info("Skipping training (--merge-only)")

    logger.info("Merging adapter into base model...")
    merged_path = trainer.merge_and_save()
    logger.info(f"Merged model saved to: {merged_path}")
    logger.info("Science specialist ready for vLLM serving.")

    wandb.finish()


if __name__ == "__main__":
    main()
