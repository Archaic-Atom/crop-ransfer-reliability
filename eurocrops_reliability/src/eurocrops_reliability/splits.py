"""Audit the official split and build geography-independent target folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


Split = dict[str, list[str]]


def load_split(path: str | Path) -> Split:
    """Load and minimally validate a JSON split."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(split, dict) or not split:
        raise ValueError(f"Invalid split in {path}")
    for name, files in split.items():
        if not isinstance(name, str) or not isinstance(files, list):
            raise ValueError(f"Invalid split member {name!r} in {path}")
        if not all(isinstance(item, str) for item in files):
            raise ValueError(f"Non-string file name in split member {name!r}")
    return split


def class_id(filename: str) -> int:
    """Extract the HCAT class identifier from a EuroCropsML file name."""
    return int(Path(filename).stem.rsplit("_", 1)[-1])


def nuts3_region(filename: str) -> str:
    """Extract the NUTS-3 region prefix from a EuroCropsML file name."""
    region = Path(filename).name.split("_", 1)[0]
    if not region:
        raise ValueError(f"Cannot parse region from {filename!r}")
    return region


def flatten_unique(split: Mapping[str, Sequence[str]]) -> list[str]:
    """Return deterministically ordered unique file names from all members."""
    files = [item for values in split.values() for item in values]
    if len(files) != len(set(files)):
        duplicates = len(files) - len(set(files))
        raise ValueError(f"Split contains {duplicates} duplicate file assignments")
    return sorted(files)


def audit_split(split: Mapping[str, Sequence[str]]) -> dict[str, object]:
    """Summarize counts and geographic overlap between split members."""
    names = sorted(split)
    file_sets = {name: set(split[name]) for name in names}
    region_sets = {
        name: {nuts3_region(item) for item in split[name]}
        for name in names
    }
    file_overlap: dict[str, int] = {}
    region_overlap: dict[str, list[str]] = {}
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            key = f"{left}__{right}"
            file_overlap[key] = len(file_sets[left] & file_sets[right])
            region_overlap[key] = sorted(region_sets[left] & region_sets[right])

    all_files = flatten_unique(split)
    return {
        "member_counts": {name: len(split[name]) for name in names},
        "member_region_counts": {
            name: dict(sorted(Counter(nuts3_region(item) for item in split[name]).items()))
            for name in names
        },
        "file_overlap": file_overlap,
        "region_overlap": region_overlap,
        "num_files": len(all_files),
        "num_classes": len({class_id(item) for item in all_files}),
        "regions": sorted({nuts3_region(item) for item in all_files}),
    }


def common_classes_by_region(files: Iterable[str]) -> set[int]:
    """Return classes represented in every geographic region."""
    region_classes: dict[str, set[int]] = defaultdict(set)
    for filename in files:
        region_classes[nuts3_region(filename)].add(class_id(filename))
    if not region_classes:
        raise ValueError("Cannot find common classes in an empty file collection")
    return set.intersection(*region_classes.values())


def stratified_ratio_sample(
    files: Sequence[str],
    ratio: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Sample a target label budget per class and return labeled/unlabeled files."""
    if not 0 < ratio <= 1:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    grouped: dict[int, list[str]] = defaultdict(list)
    for filename in sorted(files):
        grouped[class_id(filename)].append(filename)

    rng = random.Random(seed)
    labeled: list[str] = []
    for label in sorted(grouped):
        candidates = grouped[label]
        requested = max(1, math.floor(len(candidates) * ratio))
        labeled.extend(rng.sample(candidates, min(requested, len(candidates))))

    labeled_set = set(labeled)
    unlabeled = [filename for filename in sorted(files) if filename not in labeled_set]
    return sorted(labeled), unlabeled


def create_spatial_folds(
    official_all: Mapping[str, Sequence[str]],
    ratios: Sequence[float] = (0.01, 0.05, 0.10),
    seed: int = 42,
    closed_set: bool = True,
) -> tuple[dict[str, dict[str, Split]], dict[str, object]]:
    """Create rotating NUTS-3 folds with budgeted train and validation labels."""
    all_files = flatten_unique(official_all)
    regions = sorted({nuts3_region(item) for item in all_files})
    if len(regions) < 3:
        raise ValueError("At least three regions are required for spatial folds")

    eligible_classes = (
        common_classes_by_region(all_files)
        if closed_set
        else {class_id(item) for item in all_files}
    )
    eligible_files = [item for item in all_files if class_id(item) in eligible_classes]
    region_files = {
        region: sorted(item for item in eligible_files if nuts3_region(item) == region)
        for region in regions
    }

    folds: dict[str, dict[str, Split]] = {}
    for index, test_region in enumerate(regions):
        validation_region = regions[(index + 1) % len(regions)]
        training_regions = [
            region for region in regions if region not in {test_region, validation_region}
        ]
        train_pool = sorted(
            item for region in training_regions for item in region_files[region]
        )
        validation_pool = region_files[validation_region]
        test = region_files[test_region]

        fold_name = f"fold-{test_region}"
        folds[fold_name] = {}
        for ratio in ratios:
            labeled, unlabeled = stratified_ratio_sample(
                train_pool,
                ratio,
                seed + index,
            )
            validation, validation_unlabeled = stratified_ratio_sample(
                validation_pool,
                ratio,
                seed + 10_000 + index,
            )
            split = {
                "train": labeled,
                "unlabeled": unlabeled,
                "val": validation,
                "val_unlabeled": validation_unlabeled,
                "test": test,
            }
            audit = audit_split(split)
            file_overlaps = audit["file_overlap"]  # type: ignore[assignment]
            if any(file_overlaps.values()):  # type: ignore[union-attr]
                raise AssertionError(
                    f"File overlap found in {fold_name}: {file_overlaps}"
                )
            overlaps = audit["region_overlap"]  # type: ignore[assignment]
            forbidden_pairs = (
                "test__train",
                "test__unlabeled",
                "test__val",
                "test__val_unlabeled",
                "train__val",
                "train__val_unlabeled",
                "unlabeled__val",
                "unlabeled__val_unlabeled",
            )
            forbidden_overlap = {
                pair: overlaps[pair]  # type: ignore[index]
                for pair in forbidden_pairs
                if overlaps[pair]  # type: ignore[index]
            }
            if forbidden_overlap:
                raise AssertionError(
                    f"Geographic overlap found in {fold_name}: {forbidden_overlap}"
                )
            folds[fold_name][f"ratio-{ratio:.2f}"] = split

    manifest: dict[str, object] = {
        "seed": seed,
        "closed_set": closed_set,
        "ratios": list(ratios),
        "budget_semantics": (
            "Each ratio is applied independently and per class to the target "
            "training pool and the geographically separate validation region; "
            "test labels are excluded from model development."
        ),
        "regions": regions,
        "num_eligible_classes": len(eligible_classes),
        "eligible_classes": sorted(eligible_classes),
        "region_file_counts": {region: len(region_files[region]) for region in regions},
        "official_audit": audit_split(official_all),
    }
    return folds, manifest


def create_random_controls(
    official_all: Mapping[str, Sequence[str]],
    eligible_classes: set[int],
    ratios: Sequence[float] = (0.01, 0.05, 0.10),
    seed: int = 42,
) -> tuple[dict[str, Split], dict[str, object]]:
    """Subsample the official parcel-random split as a matched control."""
    required = {"train", "val", "test"}
    if not required <= set(official_all):
        raise ValueError(f"Official control split must contain {sorted(required)}")
    filtered = {
        member: sorted(
            item for item in official_all[member] if class_id(item) in eligible_classes
        )
        for member in required
    }
    controls: dict[str, Split] = {}
    for ratio in ratios:
        labeled, unlabeled = stratified_ratio_sample(filtered["train"], ratio, seed)
        validation, validation_unlabeled = stratified_ratio_sample(
            filtered["val"],
            ratio,
            seed + 10_000,
        )
        controls[f"ratio-{ratio:.2f}"] = {
            "train": labeled,
            "unlabeled": unlabeled,
            "val": validation,
            "val_unlabeled": validation_unlabeled,
            "test": filtered["test"],
        }
    manifest: dict[str, object] = {
        "seed": seed,
        "ratios": list(ratios),
        "budget_semantics": (
            "Each ratio is applied independently and per class to the official "
            "target train and validation members; test labels are excluded from "
            "model development."
        ),
        "num_eligible_classes": len(eligible_classes),
        "eligible_classes": sorted(eligible_classes),
        "official_audit": audit_split(official_all),
        "filtered_member_counts": {
            member: len(files) for member, files in sorted(filtered.items())
        },
    }
    return controls, manifest


def create_matched_random_controls(
    spatial_folds: Mapping[str, Mapping[str, Split]],
    seed: int = 20260826,
) -> tuple[dict[str, dict[str, Split]], dict[str, object]]:
    """Randomize parcel assignment while preserving every member/class count.

    Each spatial fold and label budget is randomized independently. Within a
    matrix cell, the exact parcel universe and the per-class counts of train,
    unlabeled, validation, validation-unlabeled, and test are retained. Only
    parcel-to-member assignment is permuted within class, removing geographic
    separation without changing sample size or class composition.
    """
    members = ("train", "unlabeled", "val", "val_unlabeled", "test")
    randomized: dict[str, dict[str, Split]] = {}
    cell_audits: dict[str, object] = {}

    for fold_name, ratio_splits in sorted(spatial_folds.items()):
        randomized[fold_name] = {}
        for ratio_name, source_split in sorted(ratio_splits.items()):
            missing = set(members) - set(source_split)
            if missing:
                raise ValueError(
                    f"{fold_name}/{ratio_name} is missing members {sorted(missing)}"
                )
            extra = set(source_split) - set(members)
            if extra:
                raise ValueError(
                    f"{fold_name}/{ratio_name} has unexpected members {sorted(extra)}"
                )

            all_files = flatten_unique(source_split)
            files_by_class: dict[int, list[str]] = defaultdict(list)
            counts_by_member: dict[str, Counter[int]] = {}
            for filename in all_files:
                files_by_class[class_id(filename)].append(filename)
            for member in members:
                counts_by_member[member] = Counter(
                    class_id(filename) for filename in source_split[member]
                )

            target: Split = {member: [] for member in members}
            for label, filenames in sorted(files_by_class.items()):
                digest = hashlib.sha256(
                    f"{seed}:{fold_name}:{ratio_name}:{label}".encode("utf-8")
                ).digest()
                label_seed = int.from_bytes(digest[:8], "big")
                shuffled = sorted(filenames)
                random.Random(label_seed).shuffle(shuffled)
                start = 0
                for member in members:
                    count = counts_by_member[member][label]
                    target[member].extend(shuffled[start : start + count])
                    start += count
                if start != len(shuffled):
                    raise AssertionError(
                        f"Unassigned files for {fold_name}/{ratio_name}/class-{label}"
                    )

            target = {member: sorted(files) for member, files in target.items()}
            if set(flatten_unique(target)) != set(all_files):
                raise AssertionError(
                    f"Parcel universe changed for {fold_name}/{ratio_name}"
                )
            for member in members:
                observed = Counter(class_id(filename) for filename in target[member])
                if observed != counts_by_member[member]:
                    raise AssertionError(
                        f"Class counts changed for {fold_name}/{ratio_name}/{member}"
                    )

            randomized[fold_name][ratio_name] = target
            cell_audits[f"{fold_name}/{ratio_name}"] = {
                "source": audit_split(source_split),
                "randomized": audit_split(target),
            }

    manifest: dict[str, object] = {
        "seed": seed,
        "control": "class-count-matched parcel-random counterpart",
        "matching": (
            "For every spatial fold and budget, preserve the exact parcel universe "
            "and per-class count in train, unlabeled, val, val_unlabeled, and test; "
            "permute parcel assignment within class."
        ),
        "folds": sorted(randomized),
        "cells": sum(len(ratios) for ratios in randomized.values()),
        "cell_audits": cell_audits,
    }
    return randomized, manifest


def write_spatial_folds(
    folds: Mapping[str, Mapping[str, Split]],
    manifest: Mapping[str, object],
    output_dir: str | Path,
) -> None:
    """Write folds and their manifest to disk."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    for fold_name, ratio_splits in folds.items():
        fold_path = output_path / fold_name
        fold_path.mkdir(parents=True, exist_ok=True)
        for ratio_name, split in ratio_splits.items():
            (fold_path / f"{ratio_name}.json").write_text(
                json.dumps(split, indent=2, sort_keys=True),
                encoding="utf-8",
            )


def write_random_controls(
    controls: Mapping[str, Split],
    manifest: Mapping[str, object],
    output_dir: str | Path,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    for ratio_name, split in controls.items():
        (output_path / f"{ratio_name}.json").write_text(
            json.dumps(split, indent=2, sort_keys=True), encoding="utf-8"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-all", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--random-control-dir",
        type=Path,
        help="Also write ratio-matched controls retaining the official random split.",
    )
    parser.add_argument("--ratios", type=float, nargs="+", default=(0.01, 0.05, 0.10))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--open-set", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    official = load_split(args.official_all)
    folds, manifest = create_spatial_folds(
        official,
        ratios=args.ratios,
        seed=args.seed,
        closed_set=not args.open_set,
    )
    write_spatial_folds(folds, manifest, args.output_dir)
    if args.random_control_dir is not None:
        controls, control_manifest = create_random_controls(
            official,
            set(manifest["eligible_classes"]),
            ratios=args.ratios,
            seed=args.seed,
        )
        write_random_controls(controls, control_manifest, args.random_control_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
