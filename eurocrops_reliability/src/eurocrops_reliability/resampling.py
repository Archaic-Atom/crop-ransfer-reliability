"""Resampling utilities for geographically clustered experiment results."""

from __future__ import annotations

import random
import statistics
from collections.abc import Mapping, Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """Return a linearly interpolated percentile for an in-memory sample."""
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0 <= q <= 1:
        raise ValueError(f"q must be in [0, 1], got {q}")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _validate_resampling(
    values_by_cluster: Mapping[str, Sequence[float]], samples: int
) -> list[str]:
    if samples <= 0:
        raise ValueError(f"samples must be positive, got {samples}")
    clusters = sorted(values_by_cluster)
    if not clusters:
        raise ValueError("at least one cluster is required")
    empty = [cluster for cluster in clusters if not values_by_cluster[cluster]]
    if empty:
        raise ValueError(f"clusters must be non-empty: {empty}")
    return clusters


def bootstrap_mean_ci(
    values: Sequence[float], samples: int, rng: random.Random
) -> list[float]:
    """Bootstrap a mean while treating every observation as exchangeable."""
    if samples <= 0:
        raise ValueError(f"samples must be positive, got {samples}")
    if not values:
        raise ValueError("bootstrap_mean_ci requires at least one value")
    n = len(values)
    boot = [
        statistics.mean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(samples)
    ]
    return [percentile(boot, 0.025), percentile(boot, 0.975)]


def cluster_bootstrap_mean_ci(
    values_by_cluster: Mapping[str, Sequence[float]],
    samples: int,
    rng: random.Random,
) -> list[float]:
    """Bootstrap cluster means, treating geographic clusters as the units."""
    clusters = _validate_resampling(values_by_cluster, samples)
    cluster_means = {
        cluster: statistics.mean(values_by_cluster[cluster]) for cluster in clusters
    }
    n_clusters = len(clusters)
    boot = [
        statistics.mean(
            cluster_means[clusters[rng.randrange(n_clusters)]]
            for _ in range(n_clusters)
        )
        for _ in range(samples)
    ]
    return [percentile(boot, 0.025), percentile(boot, 0.975)]


def hierarchical_bootstrap_mean_ci(
    values_by_cluster: Mapping[str, Sequence[float]],
    samples: int,
    rng: random.Random,
) -> list[float]:
    """Resample geographic clusters first and seeds within clusters second."""
    clusters = _validate_resampling(values_by_cluster, samples)
    n_clusters = len(clusters)
    boot: list[float] = []
    for _ in range(samples):
        resampled: list[float] = []
        for _ in range(n_clusters):
            cluster = clusters[rng.randrange(n_clusters)]
            values = values_by_cluster[cluster]
            resampled.extend(
                values[rng.randrange(len(values))] for _ in range(len(values))
            )
        boot.append(statistics.mean(resampled))
    return [percentile(boot, 0.025), percentile(boot, 0.975)]
