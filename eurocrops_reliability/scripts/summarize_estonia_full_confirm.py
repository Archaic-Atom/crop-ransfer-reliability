"""Summarize the locked CE versus inverse-sqrt Estonia confirmation matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from eurocrops_reliability.resampling import (
    bootstrap_mean_ci,
    cluster_bootstrap_mean_ci,
    hierarchical_bootstrap_mean_ci,
)


RATIOS = ("001", "005", "010")
FOLDS = ("EE001", "EE004", "EE008", "EE009", "EE00A")
SEEDS = (0, 1, 2)
METHODS = ("ce", "inverse-sqrt")
METRICS = ("macro_f1", "accuracy", "ece", "nll", "aurc", "brier")
HIGHER_IS_BETTER = {"macro_f1", "accuracy"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=Path("/path/to/budgeted_spatial_folds"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260821)
    return parser.parse_args()


def is_reused_cell(fold: str, seed: int) -> bool:
    return fold in {"EE001", "EE00A"} and seed in {1, 2}


def metrics_path(
    runs_root: Path, ratio: str, method: str, fold: str, seed: int
) -> Path:
    stem = f"spatial-{fold}-r{ratio}-seed{seed}"
    if not is_reused_cell(fold, seed):
        return (
            runs_root
            / "estonia-ce-invsqrt-3budget-5fold-3seed-missing-v1"
            / f"ratio-{ratio}"
            / method
            / stem
            / "metrics.json"
        )
    if ratio == "001":
        if method == "ce":
            return (
                runs_root
                / "dirpa-fair-confirm-1pct-v1"
                / "ce"
                / stem
                / "metrics.json"
            )
        return (
            runs_root
            / "batch16-method-confirm-1pct-v1"
            / "inverse-sqrt-random"
            / stem
            / "metrics.json"
        )
    return (
        runs_root
        / "budget-transfer-confirm-5p10p-v1"
        / f"ratio-{ratio}"
        / method
        / stem
        / "metrics.json"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_path(split_root: Path, ratio: str, fold: str) -> Path:
    return split_root / f"fold-{fold}" / f"ratio-0.{ratio[1:]}.json"


def load_rows(runs_root: Path, split_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    protocol_errors: list[str] = []
    for ratio in RATIOS:
        for fold in FOLDS:
            for seed in SEEDS:
                for method in METHODS:
                    path = metrics_path(runs_root, ratio, method, fold, seed)
                    expected_split_path = split_path(split_root, ratio, fold)
                    if not path.is_file():
                        missing.append(str(path))
                        continue
                    if not expected_split_path.is_file():
                        missing.append(str(expected_split_path))
                        continue
                    payload = json.loads(path.read_text())
                    expected_split = json.loads(expected_split_path.read_text())
                    expected_loss = "cross_entropy" if method == "ce" else "inverse_sqrt"
                    checks = {
                        "batch_size": payload.get("batch_size") == 16,
                        "target_loss": payload.get("target_loss") == expected_loss,
                        "target_head_init": payload.get("target_head_init") == "random",
                        "dirpa_disabled": not payload.get("dirpa_enabled", False),
                        "prior_adjustment": payload.get("prior_adjustment") == "none",
                        "target_train_samples": payload.get("target_train_samples")
                        == len(expected_split["train"]),
                        "target_val_samples": payload.get("target_val_samples")
                        == len(expected_split["val"]),
                        "target_test_samples": payload.get("target_test_samples")
                        == len(expected_split["test"]),
                        "budgeted_validation_split": "val_unlabeled" in expected_split,
                    }
                    failed = [name for name, passed in checks.items() if not passed]
                    if failed:
                        protocol_errors.append(f"{path}: {', '.join(failed)}")
                        continue
                    calibrated = payload["test_calibrated"]
                    row: dict[str, object] = {
                        "ratio": ratio,
                        "fold": fold,
                        "seed": seed,
                        "method": method,
                        "path": str(path),
                        "metrics_sha256": file_sha256(path),
                        "split_path": str(expected_split_path),
                        "split_sha256": file_sha256(expected_split_path),
                        "source_checkpoint": payload.get("source_checkpoint"),
                        "target_train_samples": payload.get("target_train_samples"),
                        "target_val_samples": payload.get("target_val_samples"),
                        "target_test_samples": payload.get("target_test_samples"),
                    }
                    row.update({metric: float(calibrated[metric]) for metric in METRICS})
                    rows.append(row)
    if missing or protocol_errors:
        details = []
        if missing:
            details.append(f"missing={len(missing)}\n" + "\n".join(missing))
        if protocol_errors:
            details.append(
                f"protocol_errors={len(protocol_errors)}\n"
                + "\n".join(protocol_errors)
            )
        raise SystemExit("\n\n".join(details))
    if len(rows) != 90:
        raise SystemExit(f"expected 90 rows, found {len(rows)}")
    source_checkpoints = {row["source_checkpoint"] for row in rows}
    if len(source_checkpoints) != 1 or None in source_checkpoints:
        raise SystemExit(
            "expected one non-null source checkpoint across all runs, found "
            f"{sorted(str(item) for item in source_checkpoints)}"
        )
    return rows


def summarize(
    rows: list[dict[str, object]], bootstrap_samples: int, bootstrap_seed: int
) -> dict[str, object]:
    grouped: list[dict[str, object]] = []
    paired: list[dict[str, object]] = []
    rng = random.Random(bootstrap_seed)
    for ratio in RATIOS:
        for method in METHODS:
            group = [
                row
                for row in rows
                if row["ratio"] == ratio and row["method"] == method
            ]
            record: dict[str, object] = {"ratio": ratio, "method": method, "n": 15}
            for metric in METRICS:
                values = [float(row[metric]) for row in group]
                record[metric] = {
                    "mean": statistics.mean(values),
                    "sd": statistics.stdev(values),
                }
            grouped.append(record)

        ce = {
            (str(row["fold"]), int(row["seed"])): row
            for row in rows
            if row["ratio"] == ratio and row["method"] == "ce"
        }
        candidate = {
            (str(row["fold"]), int(row["seed"])): row
            for row in rows
            if row["ratio"] == ratio and row["method"] == "inverse-sqrt"
        }
        comparison: dict[str, object] = {
            "ratio": ratio,
            "candidate": "inverse-sqrt",
            "baseline": "ce",
            "n_pairs": 15,
        }
        for metric in METRICS:
            deltas = [
                float(candidate[key][metric]) - float(ce[key][metric])
                for key in sorted(ce)
            ]
            values_by_fold = {
                fold: [
                    float(candidate[(fold, seed)][metric])
                    - float(ce[(fold, seed)][metric])
                    for seed in SEEDS
                ]
                for fold in FOLDS
            }
            comparison[metric] = {
                "mean_delta": statistics.mean(deltas),
                "sd_delta": statistics.stdev(deltas),
                "bootstrap_95_ci": bootstrap_mean_ci(
                    deltas, bootstrap_samples, rng
                ),
                "cluster_bootstrap_95_ci": cluster_bootstrap_mean_ci(
                    values_by_fold, bootstrap_samples, rng
                ),
                "hierarchical_bootstrap_95_ci": hierarchical_bootstrap_mean_ci(
                    values_by_fold, bootstrap_samples, rng
                ),
                "better_pairs": sum(
                    delta > 0 if metric in HIGHER_IS_BETTER else delta < 0
                    for delta in deltas
                ),
                "deltas": deltas,
                "fold_mean_deltas": {
                    fold: statistics.mean(values)
                    for fold, values in values_by_fold.items()
                },
            }
        paired.append(comparison)
    return {
        "audit": {
            "source_checkpoint": rows[0]["source_checkpoint"],
            "unique_metrics_files": len({row["metrics_sha256"] for row in rows}),
            "unique_split_files": len({row["split_sha256"] for row in rows}),
            "runs": len(rows),
        },
        "grouped": grouped,
        "paired": paired,
        "rows": rows,
    }


def main() -> None:
    args = parse_args()
    rows = load_rows(args.runs_root, args.split_root)
    result = summarize(rows, args.bootstrap_samples, args.bootstrap_seed)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
