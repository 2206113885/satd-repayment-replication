"""Repository-clustered paired bootstrap resampling and Holm-Bonferroni adjustment (Section 3.4)."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

DEFAULT_DRAWS = 3000
DEFAULT_SEED = 20261123


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni multiple-testing adjustment."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def clustered_paired_bootstrap(
    diffs: Sequence[float] | np.ndarray,
    repositories: Sequence[str],
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Repository-clustered paired bootstrap (B=3,000, 95% percentile CI, centered two-sided p-value)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0 or n != len(repositories):
        raise ValueError("diffs and repositories must be nonempty and aligned")

    observed = float(np.mean(arr))
    by_repo: dict[str, list[int]] = defaultdict(list)
    for idx, repo in enumerate(repositories):
        by_repo[str(repo)].append(idx)

    repo_sums = np.array([float(np.sum(arr[idxs])) for idxs in by_repo.values()], dtype=np.float64)
    repo_cnts = np.array([len(idxs) for idxs in by_repo.values()], dtype=np.float64)
    k = len(repo_sums)

    rng = np.random.default_rng(seed)
    boot = np.empty(draws, dtype=np.float64)
    for b in range(draws):
        sample = rng.integers(0, k, size=k)
        boot[b] = float(np.sum(repo_sums[sample]) / np.sum(repo_cnts[sample]))

    ci_low = float(np.percentile(boot, 2.5))
    ci_high = float(np.percentile(boot, 97.5))
    p_raw = float((int(np.sum(np.abs(boot - observed) >= abs(observed) - 1e-15)) + 1) / (draws + 1))
    return {
        "delta": observed,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_raw": p_raw,
        "n_targets": float(n),
        "n_repos": float(k),
    }
