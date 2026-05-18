"""
src/utils/hotpotqa_loader.py

HotpotQA dataset loading, preprocessing, and analysis utilities.

HotpotQA structure (fullwiki config):
    {
        "id": str,
        "question": str,
        "answer": str,
        "type": "bridge" | "comparison",
        "level": "easy" | "medium" | "hard",
        "supporting_facts": {"title": [str], "sent_id": [int]},
        "context": {"title": [str], "sentences": [[str]]}
    }

Key insight for routing:
- "comparison" questions → math + science (compare two entities)
- "bridge" questions → science + code (follow an entity chain)

This loader also produces routing hint labels by analysing
the answer and supporting facts — these become our
"ground truth routing" for routing accuracy evaluation.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from datasets import Dataset, DatasetDict, load_dataset

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Map question type → expected specialists (used as routing ground truth)
TYPE_TO_SPECIALISTS = {
    "comparison": ["science", "math"],
    "bridge": ["science"],
}

# Keywords that suggest code/math involvement
MATH_KEYWORDS = re.compile(
    r"\b(how many|how much|count|total|sum|average|percent|ratio|"
    r"calculate|compute|years old|age|distance|speed|time|oldest|youngest|"
    r"largest|smallest|more|less|greater|fewer)\b",
    re.IGNORECASE,
)

CODE_KEYWORDS = re.compile(
    r"\b(calculate|compute|convert|formula|equation|result|output|"
    r"difference|product|divide|multiply)\b",
    re.IGNORECASE,
)


class HotpotQALoader:
    """
    Loads and preprocesses HotpotQA for the multi-agent pipeline.

    Usage:
        loader = HotpotQALoader(cache_dir="/scratch/ngangada/hf_cache")
        dataset = loader.load()
        samples = loader.get_eval_samples(dataset["validation"], n=1000)
        for sample in samples:
            # sample is a ProcessedSample dict
    """

    def __init__(
        self,
        config: str = "fullwiki",
        cache_dir: str = "/scratch/ngangada/hf_cache",
        seed: int = 42,
    ) -> None:
        self.config = config
        self.cache_dir = cache_dir
        self.seed = seed

    def load(self) -> DatasetDict:
        """
        Download and cache HotpotQA.

        Returns:
            DatasetDict with "train" and "validation" splits.
        """
        logger.info(f"Loading HotpotQA ({self.config}) from HuggingFace...")
        dataset = load_dataset(
            "hotpot_qa",
            self.config,
            cache_dir=self.cache_dir,
            trust_remote_code=True,
        )
        logger.info(
            f"Loaded: train={len(dataset['train'])}, "
            f"validation={len(dataset['validation'])}"
        )
        return dataset

    def preprocess_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalise a single HotpotQA example into a consistent format.

        HotpotQA's context field is a dict of lists in some configs
        and a list of [title, sentences] pairs in others.
        This method normalises to: List[Tuple[str, List[str]]].

        Args:
            example: raw HotpotQA example dict

        Returns:
            Processed dict with normalised context and routing hints.
        """
        context = example.get("context", {})

        # Normalise context to List[Tuple[str, List[str]]]
        if isinstance(context, dict):
            # fullwiki format: {"title": [...], "sentences": [[...]]}
            titles = context.get("title", [])
            sentences_list = context.get("sentences", [])
            norm_context = list(zip(titles, sentences_list))
        elif isinstance(context, list):
            norm_context = [
                (item[0], item[1]) if isinstance(item, (list, tuple)) else ("", [item])
                for item in context
            ]
        else:
            norm_context = []

        question = example.get("question", "")
        answer = example.get("answer", "")
        q_type = example.get("type", "bridge")

        # Build routing hint from type + keyword analysis
        routing_hint = self._infer_routing(question, q_type)

        return {
            "id": example.get("id", ""),
            "question": question,
            "answer": answer,
            "type": q_type,
            "level": example.get("level", "unknown"),
            "context": norm_context,
            "supporting_facts": example.get("supporting_facts", {}),
            "routing_hint": routing_hint,   # ground truth for routing eval
        }

    def _infer_routing(self, question: str, q_type: str) -> List[str]:
        """
        Heuristic ground-truth routing label.

        Logic:
        1. Start from type-based default.
        2. Add 'math' if numeric/comparative keywords present.
        3. Add 'code' if computation keywords present + no math yet.
        4. Always have at least 'science'.

        This is an approximation — perfect routing labels would require
        human annotation. Good enough for routing accuracy evaluation.
        """
        specialists = list(TYPE_TO_SPECIALISTS.get(q_type, ["science"]))

        if MATH_KEYWORDS.search(question):
            if "math" not in specialists:
                specialists.append("math")

        if CODE_KEYWORDS.search(question) and "math" not in specialists:
            if "code" not in specialists:
                specialists.append("code")

        # Deduplicate, preserve order, ensure science is first
        seen = set()
        result = []
        for s in (["science"] + specialists):
            if s not in seen:
                seen.add(s)
                result.append(s)
        return result

    def get_eval_samples(
        self,
        dataset: Dataset,
        n: int = 1000,
        shuffle: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Return n preprocessed examples from a split.

        Args:
            dataset: HuggingFace Dataset split
            n: number of examples
            shuffle: whether to shuffle before selecting

        Returns:
            List of preprocessed example dicts.
        """
        if shuffle:
            dataset = dataset.shuffle(seed=self.seed)
        subset = dataset.select(range(min(n, len(dataset))))
        return [self.preprocess_example(ex) for ex in subset]

    def iterate_batches(
        self,
        examples: List[Dict[str, Any]],
        batch_size: int = 8,
    ) -> Iterator[List[Dict[str, Any]]]:
        """Yield successive batches of examples."""
        for i in range(0, len(examples), batch_size):
            yield examples[i : i + batch_size]

    def get_dataset_stats(self, dataset: DatasetDict) -> Dict[str, Any]:
        """
        Compute and return summary statistics for the dataset.
        Useful for the analysis notebook.
        """
        stats: Dict[str, Any] = {}
        for split, ds in dataset.items():
            types = {}
            levels = {}
            for ex in ds:
                t = ex.get("type", "unknown")
                l = ex.get("level", "unknown")
                types[t] = types.get(t, 0) + 1
                levels[l] = levels.get(l, 0) + 1
            stats[split] = {
                "total": len(ds),
                "by_type": types,
                "by_level": levels,
            }
        return stats

    def save_samples(
        self,
        samples: List[Dict[str, Any]],
        output_path: str,
    ) -> None:
        """Save preprocessed samples to JSON for reproducibility."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(samples, f, indent=2)
        logger.info(f"Saved {len(samples)} samples to {output_path}")

    @staticmethod
    def load_samples(path: str) -> List[Dict[str, Any]]:
        """Load previously saved preprocessed samples."""
        with open(path) as f:
            return json.load(f)
