"""Paired comparisons and audits for locked experiment matrices."""

from __future__ import annotations

import random
import statistics
from collections import Counter
from typing import Mapping, Sequence

from eurocrops_reliability.resampling import hierarchical_bootstrap_mean_ci
from eurocrops_reliability.splits import class_id, flatten_unique


def audit_matched_split_pair(
    spatial: Mapping[str, Sequence[str]],
    randomized: Mapping[str, Sequence[str]],
) -> dict[str, object]:
    """Verify exact parcel-universe and member/class-count matching."""
    if set(spatial) != set(randomized):
        raise ValueError("split members differ")
    spatial_files = flatten_unique(spatial)
    randomized_files = flatten_unique(randomized)
    if set(spatial_files) != set(randomized_files):
        raise ValueError("parcel universe differs")

    members: dict[str, object] = {}
    for member in sorted(spatial):
        spatial_counts = Counter(class_id(item) for item in spatial[member])
        randomized_counts = Counter(class_id(item) for item in randomized[member])
        if spatial_counts != randomized_counts:
            raise ValueError(f"class counts differ for {member}")
        members[member] = {
            "samples": len(spatial[member]),
            "classes": len(spatial_counts),
        }
    return {
        "matched": True,
        "parcel_universe": len(spatial_files),
        "members": members,
    }


def compare_paired_protocols(
    reference_rows: Sequence[Mapping[str, object]],
    candidate_rows: Sequence[Mapping[str, object]],
    *,
    ratios: Sequence[str],
    methods: Sequence[str],
    folds: Sequence[str],
    seeds: Sequence[int],
    metrics: Sequence[str],
    higher_is_better: set[str],
    bootstrap_samples: int = 20_000,
    bootstrap_seed: int = 20260827,
) -> list[dict[str, object]]:
    """Compare candidate minus reference with fold-aware paired resampling."""
    keys = ("ratio", "method", "fold", "seed")

    def index(rows: Sequence[Mapping[str, object]]) -> dict[tuple[object, ...], Mapping[str, object]]:
        indexed = {tuple(row[key] for key in keys): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError("duplicate protocol row keys")
        return indexed

    reference = index(reference_rows)
    candidate = index(candidate_rows)
    if set(reference) != set(candidate):
        missing_candidate = sorted(set(reference) - set(candidate))
        missing_reference = sorted(set(candidate) - set(reference))
        raise ValueError(
            "protocol row keys differ: "
            f"missing_candidate={missing_candidate}, "
            f"missing_reference={missing_reference}"
        )

    results: list[dict[str, object]] = []
    for ratio in ratios:
        for method in methods:
            record: dict[str, object] = {"ratio": ratio, "method": method}
            for metric in metrics:
                values_by_fold = {
                    fold: [
                        float(candidate[(ratio, method, fold, seed)][metric])
                        - float(reference[(ratio, method, fold, seed)][metric])
                        for seed in seeds
                    ]
                    for fold in folds
                }
                deltas = [
                    value
                    for fold_values in values_by_fold.values()
                    for value in fold_values
                ]
                metric_seed = (
                    bootstrap_seed
                    + sum(ord(character) for character in f"{ratio}:{method}:{metric}")
                )
                record[metric] = {
                    "mean_delta": statistics.mean(deltas),
                    "sd_delta": statistics.stdev(deltas),
                    "hierarchical_bootstrap_95_ci": hierarchical_bootstrap_mean_ci(
                        values_by_fold,
                        bootstrap_samples,
                        random.Random(metric_seed),
                    ),
                    "better_pairs": sum(
                        delta > 0 if metric in higher_is_better else delta < 0
                        for delta in deltas
                    ),
                    "fold_mean_deltas": {
                        fold: statistics.mean(values)
                        for fold, values in values_by_fold.items()
                    },
                    "deltas": deltas,
                }
            results.append(record)
    return results
