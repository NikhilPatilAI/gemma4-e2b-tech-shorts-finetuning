"""Confidence intervals that respect the real sample size.

The test split has 250 rows but only 61 topics, and the style variants of a topic share one body.
Rows of one topic are not independent, so the bootstrap resamples whole topics.
"""

from typing import Any

import numpy as np

OUTCOMES = ("win", "tie", "loss")


def cluster_bootstrap(
    values: list[float], clusters: list[str], n_boot: int = 10000, seed: int = 0, alpha: float = 0.05
) -> dict[str, Any]:
    """Mean with a percentile interval from resampling clusters with replacement."""
    if not values or len(values) != len(clusters):
        raise ValueError("values and clusters must be non-empty and of equal length")
    keys = sorted(set(clusters))
    position = {key: i for i, key in enumerate(keys)}
    sums = np.zeros(len(keys))
    counts = np.zeros(len(keys))
    for value, cluster in zip(values, clusters, strict=True):
        sums[position[cluster]] += value
        counts[position[cluster]] += 1
    draws = np.random.default_rng(seed).integers(0, len(keys), size=(n_boot, len(keys)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "point": float(sum(values) / len(values)),
        "low": float(low),
        "high": float(high),
        "level": 1 - alpha,
        "clusters": len(keys),
        "rows": len(values),
        "n_boot": n_boot,
        "seed": seed,
    }


def paired_difference(
    first: list[float], second: list[float], clusters: list[str], n_boot: int = 10000, seed: int = 0
) -> dict[str, Any]:
    """Mean of first minus second on the same rows."""
    differences = [a - b for a, b in zip(first, second, strict=True)]
    return cluster_bootstrap(differences, clusters, n_boot=n_boot, seed=seed)


def outcome_rates(
    outcomes: list[str], clusters: list[str], n_boot: int = 10000, seed: int = 0
) -> dict[str, dict[str, Any]]:
    unknown = set(outcomes) - set(OUTCOMES)
    if unknown:
        raise ValueError(f"unknown outcomes: {sorted(unknown)}")
    return {
        name: cluster_bootstrap([float(o == name) for o in outcomes], clusters, n_boot=n_boot, seed=seed)
        for name in OUTCOMES
    }
