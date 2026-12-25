from __future__ import annotations

import numpy as np

from src.session_data import PAD, Examples

TOPK = (20, 100, 500)


def rank_targets(model, examples: Examples, num_items: int, batch: int = 1024) -> tuple[np.ndarray, float]:
    """Rank of each target in the full catalog (1 is best, inf if unseen), and catalog coverage at 100.

    Ties count against the model.
    """
    ranks = np.full(len(examples.target), np.inf)
    shown = np.zeros(num_items, dtype=bool)
    for start in range(0, len(ranks), batch):
        part = slice(start, start + batch)
        scores = model.score(Examples(examples.history[part], examples.target[part], examples.session[part]))
        target = examples.target[part]
        own = scores[np.arange(len(target)), target]
        seen = target != PAD
        ranks[part][seen] = (scores >= own[:, None]).sum(axis=1)[seen]
        shown[np.argpartition(-scores, 100, axis=1)[:, :100].ravel()] = True
    return ranks, float(shown[1:].mean())


def summarize(ranks: np.ndarray, coverage: float) -> dict[str, float]:
    metrics = {f"recall@{k}": float((ranks <= k).mean()) for k in TOPK}
    metrics["mrr@100"] = float(np.where(ranks <= 100, 1.0 / ranks, 0.0).mean())
    metrics["coverage@100"] = coverage
    return metrics


def paired_difference(a: np.ndarray, b: np.ndarray, sessions: np.ndarray, k: int, seed: int = 0, draws: int = 1000) -> dict[str, float]:
    """Recall@k of a minus b, with a 95% bootstrap interval that resamples whole sessions."""
    difference = (a <= k).astype(float) - (b <= k).astype(float)
    _, groups = np.unique(sessions, return_inverse=True)
    totals, sizes = np.bincount(groups, difference), np.bincount(groups)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        picked = rng.integers(0, len(totals), len(totals))
        samples.append(totals[picked].sum() / sizes[picked].sum())
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"difference": float(difference.mean()), "low": float(low), "high": float(high)}
