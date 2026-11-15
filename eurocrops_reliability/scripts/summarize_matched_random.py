"""Audit matched-random runs and compare them with the locked spatial matrix."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

from eurocrops_reliability.matrix_analysis import (
    audit_matched_split_pair,
    compare_paired_protocols,
)
from eurocrops_reliability.splits import audit_split, load_split


RATIOS = ("001", "005", "010")
FOLDS = ("EE001", "EE004", "EE008", "EE009", "EE00A")
SEEDS = (0, 1, 2)
METHODS = ("ce", "inverse-sqrt")
METRICS = ("macro_f1", "accuracy", "ece", "nll", "aurc", "brier")
HIGHER_IS_BETTER = {"macro_f1", "accuracy"}
RANDOM_RUN = "estonia-matched-random-ce-invsqrt-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    parser.add_argument("--spatial-split-root", type=Path, required=True)
    parser.add_argument("--random-split-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260827)
    return parser.parse_args()


def random_metrics_path(
    runs_root: Path, ratio: str, method: str, fold: str, seed: int
) -> Path:
    return (
        runs_root
        / RANDOM_RUN
        / f"ratio-{ratio}"
        / method
        / f"random-matched-{fold}-r{ratio}-seed{seed}"
        / "metrics.json"
    )


def split_path(root: Path, ratio: str, fold: str) -> Path:
    return root / f"fold-{fold}" / f"ratio-0.{ratio[1:]}.json"


def main() -> None:
    args = parse_args()
    helper_path = Path(__file__).with_name("summarize_estonia_full_confirm.py")
    helpers = runpy.run_path(str(helper_path))
    load_rows = helpers["load_rows"]
    summarize = helpers["summarize"]

    spatial_rows = load_rows(args.runs_root, args.spatial_split_root)
    helper_globals = load_rows.__globals__
    helper_globals["FOLDS"] = FOLDS
    helper_globals["metrics_path"] = random_metrics_path
    helper_globals["split_path"] = split_path
    random_rows = load_rows(args.runs_root, args.random_split_root)

    random_summary = summarize(
        random_rows, args.bootstrap_samples, args.bootstrap_seed
    )
    protocol_comparison = compare_paired_protocols(
        spatial_rows,
        random_rows,
        ratios=RATIOS,
        methods=METHODS,
        folds=FOLDS,
        seeds=SEEDS,
        metrics=METRICS,
        higher_is_better=HIGHER_IS_BETTER,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )

    matched_cells: dict[str, object] = {}
    random_overlap_cells = 0
    for ratio in RATIOS:
        for fold in FOLDS:
            spatial = load_split(split_path(args.spatial_split_root, ratio, fold))
            randomized = load_split(split_path(args.random_split_root, ratio, fold))
            cell = audit_matched_split_pair(spatial, randomized)
            randomized_audit = audit_split(randomized)
            overlap = randomized_audit["region_overlap"]["test__train"]
            if overlap:
                random_overlap_cells += 1
            cell["random_test_train_region_overlap"] = overlap
            matched_cells[f"{ratio}/{fold}"] = cell

    result = {
        "audit": {
            "matched_cells": len(matched_cells),
            "random_test_train_overlap_cells": random_overlap_cells,
            "cells": matched_cells,
        },
        "random_matrix": random_summary,
        "random_minus_spatial": protocol_comparison,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
