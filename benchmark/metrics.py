"""Shared aggregate and efficiency metric helpers for reporters and comparisons."""
from __future__ import annotations

import math

from benchmark.evaluation import CATEGORY_WEIGHTS, E3_EXPECTED_TOKENS, leaderboard_results
from benchmark.utils import _avg


def _record_task_id(result: dict) -> str | None:
    task = result.get("task")
    if isinstance(task, dict) and task.get("id") is not None:
        return str(task["id"])
    if result.get("task_id") is not None:
        return str(result["task_id"])
    return None


def _record_category(result: dict) -> str | None:
    task = result.get("task")
    if isinstance(task, dict) and task.get("category") is not None:
        return str(task["category"])
    if result.get("category") is not None:
        return str(result["category"])
    return None


def e3_score(score: float, reasoning_tokens: int | None, category: str) -> float | None:
    """
    E3-Score (EffiReason-Bench variant):
        E3 = accuracy * log(expected + 1) / log(actual + 1)
    Rewards correct answers achieved with fewer reasoning tokens.
    Returns None when reasoning_tokens is None or <= 0 (non-thinking model) so we
    don't penalise models that produce no chain-of-thought.
    """
    if reasoning_tokens is None or reasoning_tokens <= 0:
        return None
    expected = E3_EXPECTED_TOKENS.get(category.lower().strip(), 500)
    actual = max(reasoning_tokens, 1)
    return float(score) * math.log(expected + 1) / math.log(actual + 1)


def sum_or_none(values: list) -> float | None:
    """Return the sum of non-None values as float, or None when empty."""
    present = [float(v) for v in values if v is not None]
    return sum(present) if present else None


def avg_reasoning_tokens(results: list[dict]) -> float | None:
    """Return mean reasoning tokens across tasks that emitted thinking tokens (> 0)."""
    return _avg([
        r.get("reasoning_tokens")
        for r in results
        if (r.get("reasoning_tokens") or 0) > 0
    ])


def coverage_counts(
    results: list[dict],
    expected_tasks: list[dict] | None = None,
) -> tuple[int, int]:
    """Return (completed_count, expected_count) for a model's scored results."""
    completed_ids = {
        tid for r in results
        if (tid := _record_task_id(r)) is not None
    }
    if expected_tasks is None:
        return len(completed_ids), len(completed_ids)
    expected_ids = {str(task["id"]) for task in expected_tasks if "id" in task}
    return len(completed_ids & expected_ids), len(expected_ids)


def composite_score(
    results: list[dict],
    core_only: bool = True,
    expected_tasks: list[dict] | None = None,
) -> float | None:
    """Weighted composite score across categories (harder categories carry more weight)."""
    completed, expected = coverage_counts(results, expected_tasks)
    if expected_tasks is not None and completed < expected:
        return None
    if core_only:
        results = leaderboard_results(results)
    if not results:
        return None
    by_cat: dict[str, list[float]] = {}
    for r in results:
        cat = _record_category(r)
        if cat is None:
            continue
        by_cat.setdefault(cat, []).append(float(r.get("score", 0.0) or 0.0))
    w_sum = 0.0
    w_tot = 0.0
    for cat, scores in by_cat.items():
        w = CATEGORY_WEIGHTS.get(cat.lower().strip(), 1.0)
        w_sum += (sum(scores) / len(scores)) * w
        w_tot += w
    return w_sum / w_tot if w_tot > 0 else None


def e3_composite(results: list[dict], core_only: bool = True) -> float | None:
    """Weighted composite E3-Score across categories."""
    rs = leaderboard_results(results) if core_only else results
    by_cat: dict[str, list[dict]] = {}
    for r in rs:
        cat = _record_category(r)
        if cat is None:
            continue
        by_cat.setdefault(cat, []).append(r)
    w_sum, w_tot = 0.0, 0.0
    for cat, cat_rs in by_cat.items():
        valid = [
            s
            for s in (
                e3_score(float(r.get("score", 0.0) or 0.0), r.get("reasoning_tokens"), cat)
                for r in cat_rs
            )
            if s is not None
        ]
        if valid:
            w = CATEGORY_WEIGHTS.get(cat.lower().strip(), 1.0)
            w_sum += (sum(valid) / len(valid)) * w
            w_tot += w
    return w_sum / w_tot if w_tot > 0 else None
