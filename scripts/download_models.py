"""
scripts/download_models.py

Pre-download all required models to HF cache before running on SLURM.
Run this interactively on a login node before submitting jobs.

Models downloaded:
- Qwen/Qwen3-8B (orchestrator)
- Qwen/Qwen3-4B (all specialists — base model)

Usage:
    python scripts/download_models.py \
        --cache-dir /scratch/ngangada/hf_cache
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

MODELS = [
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-4B",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download models to HF cache")
    parser.add_argument(
        "--cache-dir",
        default="/scratch/ngangada/hf_cache",
        help="HuggingFace cache directory",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS,
        help="Model IDs to download",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["HF_HOME"] = args.cache_dir
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    for model_id in args.models:
        logger.info(f"Downloading {model_id} → {args.cache_dir}")
        try:
            AutoTokenizer.from_pretrained(
                model_id,
                cache_dir=args.cache_dir,
                trust_remote_code=True,
            )
            AutoModelForCausalLM.from_pretrained(
                model_id,
                cache_dir=args.cache_dir,
                trust_remote_code=True,
            )
            logger.info(f"  ✓ {model_id} downloaded successfully")
        except Exception as e:
            logger.error(f"  ✗ Failed to download {model_id}: {e}")

    logger.info("All downloads complete.")


if __name__ == "__main__":
    main()
