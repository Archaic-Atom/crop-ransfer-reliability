"""Deterministic selection rules for an unseen geographic target protocol."""

from __future__ import annotations

import itertools
from collections.abc import Mapping


def select_region_class_protocol(
    counts_by_region: Mapping[str, Mapping[int, int]],
    source_classes: set[int],
    num_regions: int = 5,
    min_class_samples_per_region: int = 10,
    min_parent_regions: int = 3,
) -> dict[str, object]:
    """Select regions/classes without using model outcomes.

    Candidate combinations are ranked by the number of eligible classes, then
    by the number of samples belonging to those classes, and finally
    lexicographically. For Portuguese NUTS-3 identifiers, the first four
    characters represent the NUTS-2 parent used by the diversity constraint.
    """
    if num_regions < 3:
        raise ValueError("at least three regions are required")
    if min_class_samples_per_region < 1:
        raise ValueError("min_class_samples_per_region must be positive")
    if min_parent_regions < 1 or min_parent_regions > num_regions:
        raise ValueError("min_parent_regions must be in [1, num_regions]")
    regions = sorted(counts_by_region)
    if len(regions) < num_regions:
        raise ValueError(
            f"need {num_regions} candidate regions, found {len(regions)}"
        )

    candidates: list[dict[str, object]] = []
    for combination in itertools.combinations(regions, num_regions):
        parent_regions = {region[:4] for region in combination}
        if len(parent_regions) < min_parent_regions:
            continue
        eligible_classes = source_classes & set.intersection(
            *(
                {
                    class_id
                    for class_id, count in counts_by_region[region].items()
                    if count >= min_class_samples_per_region
                }
                for region in combination
            )
        )
        eligible_samples = sum(
            counts_by_region[region].get(class_id, 0)
            for region in combination
            for class_id in eligible_classes
        )
        candidates.append(
            {
                "regions": list(combination),
                "parent_regions": sorted(parent_regions),
                "eligible_classes": sorted(eligible_classes),
                "num_eligible_classes": len(eligible_classes),
                "eligible_samples": eligible_samples,
            }
        )
    if not candidates:
        raise ValueError("no region combination satisfies the parent-region constraint")
    candidates.sort(
        key=lambda item: (
            -int(item["num_eligible_classes"]),
            -int(item["eligible_samples"]),
            item["regions"],
        )
    )
    selected = candidates[0]
    return {
        "selection_rule": (
            "Maximize the number of source-supported classes with at least "
            f"{min_class_samples_per_region} samples in every selected target "
            f"region, require at least {min_parent_regions} NUTS-2 parents, then "
            "maximize eligible sample count; break remaining ties lexicographically."
        ),
        "num_candidate_combinations": len(candidates),
        "selected": selected,
        "top_candidates": candidates[:10],
    }
