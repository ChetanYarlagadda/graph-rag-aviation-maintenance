"""Retrieval metrics over evidence pieces, a rule-based answer check, and small statistics helpers."""

from __future__ import annotations

import math

import numpy as np


def piece_ranks(ranked_ids: list[str], gold: list[set[str]]) -> list[int | None]:
    """1-based rank of the first chunk that satisfies each evidence piece (None if not retrieved)."""
    out = []
    for piece in gold:
        out.append(next((i + 1 for i, c in enumerate(ranked_ids) if c in piece), None))
    return out


def retrieval_metrics(ranks: list[int | None], ks: tuple[int, ...] = (1, 3, 5, 10, 20)) -> dict[str, float]:
    """recall@k = share of evidence pieces found in the top k; complete@k = all pieces found; MRR@10 of the first piece."""
    out: dict[str, float] = {}
    for k in ks:
        found = [r is not None and r <= k for r in ranks]
        out[f"recall@{k}"] = float(np.mean(found)) if ranks else 0.0
        out[f"complete@{k}"] = float(all(found)) if ranks else 0.0
    first = min((r for r in ranks if r is not None), default=None)
    out["mrr@10"] = 1.0 / first if first is not None and first <= 10 else 0.0
    return out


def key_terms_match(answer: str, key_terms: list[list[str]]) -> bool:
    """Rule-based correctness: every group of key terms has at least one alternative in the answer (case-insensitive)."""
    a = answer.lower()
    return all(any(alt.lower() in a for alt in group) for group in key_terms)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two binary raters."""
    x, y = np.asarray(a, bool), np.asarray(b, bool)
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float, float]:
    """Paired bootstrap of mean(b) - mean(a): (diff, 95% CI low, high, two-sided p for no difference)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(b, float) - np.asarray(a, float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float(min(1.0, p))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
