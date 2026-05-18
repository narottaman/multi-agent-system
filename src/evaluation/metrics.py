"""
src/evaluation/metrics.py

HotpotQA evaluation metrics: Exact Match (EM) and Token-level F1.

These are the official HotpotQA evaluation metrics from the
original paper (Yang et al., 2018). Implementation follows the
official eval script but is self-contained here.

Metric definitions:
- Exact Match (EM): 1 if normalised prediction == normalised ground truth, else 0
- F1: token-level overlap between prediction and ground truth (bag-of-words F1)

Normalisation:
1. Lowercase
2. Remove punctuation
3. Remove articles (a, an, the)
4. Collapse whitespace

Both EM and F1 are computed over a collection and averaged.

Additional metrics:
- Per-type EM/F1 (comparison vs bridge)
- Per-level EM/F1 (easy/medium/hard)
- Specialist contribution score (new — for portfolio)
"""

import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


def normalise_answer(text: str) -> str:
    """
    Apply HotpotQA standard normalisation:
    lowercase → remove articles → remove punctuation → collapse whitespace.

    Args:
        text: raw answer string

    Returns:
        Normalised string for EM/F1 comparison.
    """
    text = text.lower()
    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Remove punctuation
    text = "".join(ch for ch in text if ch not in string.punctuation)
    # Collapse whitespace
    text = " ".join(text.split())
    return text


def exact_match(prediction: str, ground_truth: str) -> float:
    """
    Return 1.0 if normalised prediction equals normalised ground truth.

    Args:
        prediction: model's answer
        ground_truth: gold answer

    Returns:
        1.0 or 0.0
    """
    return float(normalise_answer(prediction) == normalise_answer(ground_truth))


def token_f1(prediction: str, ground_truth: str) -> float:
    """
    Compute token-level F1 between prediction and ground truth.

    F1 = 2 * precision * recall / (precision + recall)
    where precision/recall are over bag-of-words token overlap.

    Returns:
        F1 score in [0, 1].
    """
    pred_tokens = normalise_answer(prediction).split()
    truth_tokens = normalise_answer(ground_truth).split()

    if not pred_tokens or not truth_tokens:
        return 1.0 if pred_tokens == truth_tokens else 0.0

    pred_counter = Counter(pred_tokens)
    truth_counter = Counter(truth_tokens)

    # Intersection
    common = sum((pred_counter & truth_counter).values())

    if common == 0:
        return 0.0

    precision = common / sum(pred_counter.values())
    recall = common / sum(truth_counter.values())
    return 2 * precision * recall / (precision + recall)


def compute_metrics(
    predictions: List[str],
    ground_truths: List[str],
    question_types: Optional[List[str]] = None,
    question_levels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute EM and F1 over a list of predictions.

    Args:
        predictions: list of model answer strings
        ground_truths: list of gold answer strings (same length)
        question_types: optional list of "bridge"/"comparison" per question
        question_levels: optional list of "easy"/"medium"/"hard" per question

    Returns:
        Dict with keys:
            "exact_match": float — mean EM
            "f1": float — mean F1
            "n": int — number of examples
            "by_type": Dict[str, Dict] — EM/F1 per question type
            "by_level": Dict[str, Dict] — EM/F1 per question level
            "per_example": List[Dict] — EM+F1 per example
    """
    assert len(predictions) == len(ground_truths), (
        f"Length mismatch: {len(predictions)} predictions, "
        f"{len(ground_truths)} ground truths"
    )

    per_example = []
    type_buckets: Dict[str, List] = {}
    level_buckets: Dict[str, List] = {}

    for i, (pred, truth) in enumerate(zip(predictions, ground_truths)):
        em = exact_match(pred, truth)
        f1 = token_f1(pred, truth)
        entry = {"em": em, "f1": f1, "prediction": pred, "ground_truth": truth}
        per_example.append(entry)

        if question_types:
            qtype = question_types[i]
            if qtype not in type_buckets:
                type_buckets[qtype] = []
            type_buckets[qtype].append(entry)

        if question_levels:
            qlevel = question_levels[i]
            if qlevel not in level_buckets:
                level_buckets[qlevel] = []
            level_buckets[qlevel].append(entry)

    # Aggregate
    mean_em = sum(e["em"] for e in per_example) / len(per_example)
    mean_f1 = sum(e["f1"] for e in per_example) / len(per_example)

    def _agg(bucket: List) -> Dict[str, float]:
        return {
            "exact_match": sum(e["em"] for e in bucket) / len(bucket),
            "f1": sum(e["f1"] for e in bucket) / len(bucket),
            "n": len(bucket),
        }

    by_type = {t: _agg(b) for t, b in type_buckets.items()}
    by_level = {l: _agg(b) for l, b in level_buckets.items()}

    return {
        "exact_match": mean_em,
        "f1": mean_f1,
        "n": len(per_example),
        "by_type": by_type,
        "by_level": by_level,
        "per_example": per_example,
    }


def compute_specialist_contribution(
    specialist_answers: List[List[Dict]],
    final_answers: List[str],
    ground_truths: List[str],
) -> Dict[str, Any]:
    """
    Measure how often each specialist's answer is closest to the ground truth.

    This is a novel metric for the portfolio — shows which specialist
    contributes most to correct final answers.

    Algorithm:
    - For each example, compute F1 between each specialist's answer and ground truth.
    - The specialist with highest F1 gets credit.
    - Aggregate credit across all examples.

    Args:
        specialist_answers: for each example, list of {"specialist", "answer"} dicts
        final_answers: list of final synthesised answers
        ground_truths: list of gold answers

    Returns:
        Dict mapping specialist name → {"contribution_rate", "avg_f1", "n"}
    """
    credit: Dict[str, int] = {}
    f1_sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}

    for sa_list, final, truth in zip(specialist_answers, final_answers, ground_truths):
        if not sa_list:
            continue

        # Score each specialist
        specialist_f1s: List[Tuple[str, float]] = []
        for sa in sa_list:
            name = sa.get("specialist", "unknown")
            ans = sa.get("answer", "")
            f1 = token_f1(ans, truth)
            specialist_f1s.append((name, f1))
            f1_sums[name] = f1_sums.get(name, 0.0) + f1
            counts[name] = counts.get(name, 0) + 1

        # Credit the best specialist
        if specialist_f1s:
            best_name, _ = max(specialist_f1s, key=lambda x: x[1])
            credit[best_name] = credit.get(best_name, 0) + 1

    total = len(ground_truths)
    result = {}
    all_specialists = set(list(credit.keys()) + list(counts.keys()))
    for name in all_specialists:
        result[name] = {
            "contribution_rate": credit.get(name, 0) / total if total > 0 else 0.0,
            "avg_f1": f1_sums.get(name, 0.0) / counts.get(name, 1),
            "n": counts.get(name, 0),
        }

    return result


def format_metrics_table(metrics: Dict[str, Any]) -> str:
    """
    Format metrics dict as a readable ASCII table.
    Used for console output and W&B text logging.
    """
    lines = [
        "=" * 50,
        f"  Exact Match : {metrics['exact_match']:.4f}",
        f"  Token F1    : {metrics['f1']:.4f}",
        f"  N examples  : {metrics['n']}",
    ]
    if metrics.get("by_type"):
        lines.append("  By type:")
        for t, v in sorted(metrics["by_type"].items()):
            lines.append(f"    {t:12s}: EM={v['exact_match']:.4f} F1={v['f1']:.4f} N={v['n']}")
    if metrics.get("by_level"):
        lines.append("  By level:")
        for l, v in sorted(metrics["by_level"].items()):
            lines.append(f"    {l:12s}: EM={v['exact_match']:.4f} F1={v['f1']:.4f} N={v['n']}")
    lines.append("=" * 50)
    return "\n".join(lines)
