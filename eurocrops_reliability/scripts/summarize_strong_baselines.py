"""Audit and summarize the locked six-method Estonia/Portugal benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from eurocrops_reliability.resampling import hierarchical_bootstrap_mean_ci
from eurocrops_reliability.splits import class_id


RATIOS = ("001", "005", "010")
SEEDS = (0, 1, 2)
METHODS = (
    "ce",
    "inverse-sqrt",
    "balanced-softmax",
    "effective-number",
    "focal",
    "dirpa",
)
METRICS = ("macro_f1", "accuracy", "ece", "nll", "aurc", "brier")
SENSITIVITY_METRICS = (
    "uncalibrated_ece",
    "uncalibrated_nll",
    "uncalibrated_aurc",
    "uncalibrated_brier",
)
SUMMARY_METRICS = METRICS + SENSITIVITY_METRICS
HIGHER_IS_BETTER = {"macro_f1", "accuracy"}
TARGETS = {
    "estonia": {
        "folds": ("EE001", "EE004", "EE008", "EE009", "EE00A"),
        "split_root": "artifacts/budgeted_spatial_folds",
    },
    "portugal": {
        "folds": ("PT11D", "PT11E", "PT16B", "PT170", "PT185"),
        "split_root": "artifacts/portugal_external_locked_v1",
    },
}
TARGET_NAMES = tuple(TARGETS)
SOURCE_CHECKPOINT_SHA256 = (
    "916548e2caae9e1de2097dc05066b6fe99a1bea6dc5df1decf4eca2c2c42be58"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=TARGET_NAMES,
        default=list(TARGET_NAMES),
        help="Targets to audit and summarize; use one target as a launch gate.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260827)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_prediction_file(path: Path, expected_count: int) -> dict[str, object]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"missing or empty prediction file: {path}")
    with np.load(path, allow_pickle=False) as predictions:
        required = {"logits", "targets", "peak_days", "filenames"}
        missing = sorted(required - set(predictions.files))
        if missing:
            raise ValueError(f"prediction keys missing from {path}: {missing}")
        lengths = {
            key: int(predictions[key].shape[0])
            for key in ("logits", "targets", "peak_days", "filenames")
        }
    if set(lengths.values()) != {expected_count}:
        raise ValueError(
            f"prediction length error {path}: expected={expected_count} actual={lengths}"
        )
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "samples": expected_count,
    }


def audit_run_artifacts(
    run_dir: Path, expected_val: int, expected_test: int
) -> dict[str, object]:
    checkpoint = run_dir / "target_best.pt"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError(f"missing or empty target checkpoint: {checkpoint}")
    return {
        "target_checkpoint": {
            "path": str(checkpoint),
            "sha256": file_sha256(checkpoint),
            "bytes": checkpoint.stat().st_size,
        },
        "validation_predictions": audit_prediction_file(
            run_dir / "validation_predictions.npz", expected_val
        ),
        "test_predictions": audit_prediction_file(
            run_dir / "test_predictions.npz", expected_test
        ),
    }


def audit_strong_batches(
    runs_root: Path, targets: tuple[str, ...] = TARGET_NAMES
) -> dict[str, object]:
    audit: dict[str, object] = {}
    expected_return_codes = len(RATIOS) * 5 * len(SEEDS) * 4
    for target in targets:
        root = runs_root / f"{target}-strong-baselines-locked-v1"
        batch_rc = root / "batch.rc"
        if not batch_rc.is_file() or batch_rc.read_text().strip() != "0":
            raise SystemExit(f"strong-batch audit failed: {batch_rc} is absent or nonzero")
        return_codes = sorted((root / "logs").glob("*.rc"))
        if len(return_codes) != expected_return_codes:
            raise SystemExit(
                f"strong-batch return-code count error {target}: "
                f"expected={expected_return_codes} actual={len(return_codes)}"
            )
        failed = [str(path) for path in return_codes if path.read_text().strip() != "0"]
        if failed:
            raise SystemExit(
                f"strong-batch nonzero return codes {target}:\n" + "\n".join(failed)
            )
        audit[target] = {
            "root": str(root),
            "batch_rc_sha256": file_sha256(batch_rc),
            "return_codes": len(return_codes),
            "successful_return_codes": len(return_codes),
        }
    return audit


def estonia_baseline_path(
    runs_root: Path, ratio: str, method: str, fold: str, seed: int
) -> Path:
    stem = f"spatial-{fold}-r{ratio}-seed{seed}"
    reused = fold in {"EE001", "EE00A"} and seed in {1, 2}
    if not reused:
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
            return runs_root / "dirpa-fair-confirm-1pct-v1" / "ce" / stem / "metrics.json"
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


def metrics_path(
    runs_root: Path,
    target: str,
    ratio: str,
    method: str,
    fold: str,
    seed: int,
) -> Path:
    stem = f"spatial-{fold}-r{ratio}-seed{seed}"
    if method in {"ce", "inverse-sqrt"}:
        if target == "estonia":
            return estonia_baseline_path(runs_root, ratio, method, fold, seed)
        return (
            runs_root
            / "portugal-ce-invsqrt-locked-v1"
            / f"ratio-{ratio}"
            / method
            / stem
            / "metrics.json"
        )
    return (
        runs_root
        / f"{target}-strong-baselines-locked-v1"
        / f"ratio-{ratio}"
        / method
        / stem
        / "metrics.json"
    )


def split_path(project_root: Path, target: str, ratio: str, fold: str) -> Path:
    split_root = str(TARGETS[target]["split_root"])
    return project_root / split_root / f"fold-{fold}" / f"ratio-0.{ratio[1:]}.json"


def method_configuration_ok(method: str, payload: dict[str, object]) -> bool:
    expected_loss = {
        "ce": "cross_entropy",
        "inverse-sqrt": "inverse_sqrt",
        "balanced-softmax": "balanced_softmax",
        "effective-number": "effective_number",
        "focal": "focal",
        "dirpa": "cross_entropy",
    }[method]
    if payload.get("target_loss") != expected_loss:
        return False
    if method == "effective-number" and not math.isclose(
        float(payload.get("effective_number_beta", -1)), 0.9999
    ):
        return False
    if method == "focal" and not math.isclose(
        float(payload.get("focal_gamma", -1)), 2.0
    ):
        return False
    dirpa_enabled = bool(payload.get("dirpa_enabled", False))
    if method != "dirpa":
        return not dirpa_enabled
    return (
        dirpa_enabled
        and math.isclose(float(payload.get("dirpa_alpha", -1)), 3.0)
        and math.isclose(float(payload.get("dirpa_tau", -1)), 0.5)
    )


def class_configuration_ok(
    payload: dict[str, object], split: dict[str, list[str]]
) -> bool:
    try:
        mapping = {
            int(code): int(index)
            for code, index in dict(payload["target_class_mapping"]).items()
        }
        all_target_files = split["train"] + split["val"] + split["test"]
        expected_classes = {class_id(filename) for filename in all_target_files}
        if set(mapping) != expected_classes:
            return False
        if set(mapping.values()) != set(range(len(mapping))):
            return False
        observed_counts = Counter(class_id(filename) for filename in split["train"])
        expected_counts = [
            observed_counts[code]
            for code, _ in sorted(mapping.items(), key=lambda item: item[1])
        ]
        recorded_counts = [int(value) for value in payload["target_class_counts"]]
        return (
            int(payload["target_classes"]) == len(mapping)
            and recorded_counts == expected_counts
        )
    except (KeyError, TypeError, ValueError):
        return False


def numerical_outputs_ok(payload: dict[str, object]) -> bool:
    try:
        temperature = float(payload["temperature"])
        calibrated = dict(payload["test_calibrated"])
        uncalibrated = dict(payload["test_uncalibrated"])
        history = list(payload["target_history"])
        metric_values = [float(calibrated[metric]) for metric in METRICS]
        metric_values.extend(
            float(uncalibrated[metric])
            for metric in ("ece", "nll", "aurc", "brier")
        )
    except (KeyError, TypeError, ValueError):
        return False
    return (
        math.isfinite(temperature)
        and temperature > 0
        and all(math.isfinite(value) for value in metric_values)
        and all(
            math.isclose(
                float(calibrated[metric]),
                float(uncalibrated[metric]),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            for metric in ("macro_f1", "accuracy")
        )
        and 150 <= len(history) <= 300
    )


def load_rows(
    runs_root: Path,
    project_root: Path,
    targets: tuple[str, ...] = TARGET_NAMES,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for target in targets:
        configuration = TARGETS[target]
        folds = tuple(configuration["folds"])
        for ratio in RATIOS:
            for fold in folds:
                for seed in SEEDS:
                    expected_split_path = split_path(project_root, target, ratio, fold)
                    if not expected_split_path.is_file():
                        errors.append(f"missing split: {expected_split_path}")
                        continue
                    split = json.loads(expected_split_path.read_text())
                    for method in METHODS:
                        path = metrics_path(runs_root, target, ratio, method, fold, seed)
                        if not path.is_file():
                            errors.append(f"missing metrics: {path}")
                            continue
                        payload = json.loads(path.read_text())
                        checks = {
                            "batch_size": payload.get("batch_size") == 16,
                            "eval_batch_size": payload.get("eval_batch_size") == 256,
                            "workers": payload.get("workers") == 4,
                            "seed": payload.get("seed") == seed,
                            "target_head_init": payload.get("target_head_init") == "random",
                            "target_epochs": payload.get("target_epochs") == 300,
                            "target_min_epochs": payload.get("target_min_epochs") == 150,
                            "target_patience": payload.get("target_patience") == 50,
                            "prior_adjustment": payload.get("prior_adjustment") == "none",
                            "method_configuration": method_configuration_ok(method, payload),
                            "class_configuration": class_configuration_ok(payload, split),
                            "numerical_outputs": numerical_outputs_ok(payload),
                            "train_samples": payload.get("target_train_samples")
                            == len(split["train"]),
                            "val_samples": payload.get("target_val_samples")
                            == len(split["val"]),
                            "test_samples": payload.get("target_test_samples")
                            == len(split["test"]),
                            "budgeted_validation": "val_unlabeled" in split,
                        }
                        failed = [name for name, passed in checks.items() if not passed]
                        if failed:
                            errors.append(f"protocol error {path}: {', '.join(failed)}")
                            continue
                        try:
                            artifacts = audit_run_artifacts(
                                path.parent, len(split["val"]), len(split["test"])
                            )
                        except (OSError, ValueError, zipfile.BadZipFile) as error:
                            errors.append(str(error))
                            continue
                        calibrated = payload["test_calibrated"]
                        uncalibrated = payload["test_uncalibrated"]
                        row: dict[str, object] = {
                            "target": target,
                            "ratio": ratio,
                            "fold": fold,
                            "seed": seed,
                            "method": method,
                            "path": str(path),
                            "metrics_sha256": file_sha256(path),
                            "split_path": str(expected_split_path),
                            "split_sha256": file_sha256(expected_split_path),
                            "source_checkpoint": payload.get("source_checkpoint"),
                            "artifacts": artifacts,
                        }
                        row.update({metric: float(calibrated[metric]) for metric in METRICS})
                        row.update(
                            {
                                f"uncalibrated_{metric}": float(uncalibrated[metric])
                                for metric in ("ece", "nll", "aurc", "brier")
                            }
                        )
                        rows.append(row)
    if errors:
        raise SystemExit(f"audit errors={len(errors)}\n" + "\n".join(errors))
    expected_rows = len(targets) * len(RATIOS) * 5 * len(SEEDS) * len(METHODS)
    if len(rows) != expected_rows:
        raise SystemExit(f"expected {expected_rows} rows, found {len(rows)}")
    checkpoints = {row["source_checkpoint"] for row in rows}
    if len(checkpoints) != 1 or None in checkpoints:
        raise SystemExit(f"expected one source checkpoint, found {checkpoints}")
    source_checkpoint = Path(str(next(iter(checkpoints))))
    if not source_checkpoint.is_file():
        raise SystemExit(f"missing source checkpoint: {source_checkpoint}")
    source_checkpoint_sha256 = file_sha256(source_checkpoint)
    if source_checkpoint_sha256 != SOURCE_CHECKPOINT_SHA256:
        raise SystemExit(
            "source checkpoint hash drift: "
            f"expected={SOURCE_CHECKPOINT_SHA256} actual={source_checkpoint_sha256}"
        )
    for row in rows:
        row["source_checkpoint_sha256"] = source_checkpoint_sha256
    return rows


def summarize(
    rows: list[dict[str, object]],
    bootstrap_samples: int,
    bootstrap_seed: int,
    targets: tuple[str, ...] = TARGET_NAMES,
) -> dict[str, object]:
    grouped: list[dict[str, object]] = []
    paired: list[dict[str, object]] = []
    rankings: list[dict[str, object]] = []
    for target in targets:
        configuration = TARGETS[target]
        folds = tuple(configuration["folds"])
        for ratio in RATIOS:
            cell_rows = [
                row for row in rows if row["target"] == target and row["ratio"] == ratio
            ]
            group_means: dict[str, float] = {}
            ranks_by_method = {method: [] for method in METHODS}
            wins_by_method = {method: 0 for method in METHODS}
            for fold in folds:
                for seed in SEEDS:
                    observations = {
                        str(row["method"]): float(row["macro_f1"])
                        for row in cell_rows
                        if row["fold"] == fold and row["seed"] == seed
                    }
                    ordered = sorted(METHODS, key=lambda item: observations[item], reverse=True)
                    wins_by_method[ordered[0]] += 1
                    for rank, method in enumerate(ordered, start=1):
                        ranks_by_method[method].append(rank)
            for method in METHODS:
                group = [row for row in cell_rows if row["method"] == method]
                record: dict[str, object] = {
                    "target": target,
                    "ratio": ratio,
                    "method": method,
                    "n": len(group),
                }
                for metric in SUMMARY_METRICS:
                    values = [float(row[metric]) for row in group]
                    record[metric] = {
                        "mean": statistics.mean(values),
                        "sd": statistics.stdev(values),
                    }
                grouped.append(record)
                group_means[method] = float(record["macro_f1"]["mean"])
                rankings.append(
                    {
                        "target": target,
                        "ratio": ratio,
                        "method": method,
                        "macro_f1_mean_rank": statistics.mean(ranks_by_method[method]),
                        "macro_f1_cell_wins": wins_by_method[method],
                    }
                )
            baseline = {
                (str(row["fold"]), int(row["seed"])): row
                for row in cell_rows
                if row["method"] == "ce"
            }
            for method in METHODS:
                if method == "ce":
                    continue
                candidate = {
                    (str(row["fold"]), int(row["seed"])): row
                    for row in cell_rows
                    if row["method"] == method
                }
                comparison: dict[str, object] = {
                    "target": target,
                    "ratio": ratio,
                    "candidate": method,
                    "baseline": "ce",
                    "n_pairs": len(baseline),
                }
                for metric in SUMMARY_METRICS:
                    values_by_fold = {
                        fold: [
                            float(candidate[(fold, seed)][metric])
                            - float(baseline[(fold, seed)][metric])
                            for seed in SEEDS
                        ]
                        for fold in folds
                    }
                    deltas = [value for values in values_by_fold.values() for value in values]
                    seed = bootstrap_seed + sum(
                        ord(character)
                        for character in f"{target}:{ratio}:{method}:{metric}"
                    )
                    comparison[metric] = {
                        "mean_delta": statistics.mean(deltas),
                        "sd_delta": statistics.stdev(deltas),
                        "hierarchical_bootstrap_95_ci": hierarchical_bootstrap_mean_ci(
                            values_by_fold,
                            bootstrap_samples,
                            random.Random(seed),
                        ),
                        "better_pairs": sum(
                            delta > 0 if metric in HIGHER_IS_BETTER else delta < 0
                            for delta in deltas
                        ),
                        "fold_mean_deltas": {
                            fold: statistics.mean(values)
                            for fold, values in values_by_fold.items()
                        },
                        "deltas": deltas,
                    }
                paired.append(comparison)
            best_method = max(group_means, key=group_means.get)
            rankings.append(
                {
                    "target": target,
                    "ratio": ratio,
                    "best_group_mean_method": best_method,
                    "best_group_mean_macro_f1": group_means[best_method],
                }
            )
    return {
        "audit": {
            "runs": len(rows),
            "targets": len(targets),
            "target_names": list(targets),
            "methods": len(METHODS),
            "unique_metrics_files": len({row["metrics_sha256"] for row in rows}),
            "unique_split_files": len({row["split_sha256"] for row in rows}),
            "target_checkpoints": len(rows),
            "unique_target_checkpoints": len(
                {
                    row["artifacts"]["target_checkpoint"]["sha256"]
                    for row in rows
                }
            ),
            "validation_prediction_files": len(rows),
            "unique_validation_prediction_files": len(
                {
                    row["artifacts"]["validation_predictions"]["sha256"]
                    for row in rows
                }
            ),
            "test_prediction_files": len(rows),
            "unique_test_prediction_files": len(
                {
                    row["artifacts"]["test_predictions"]["sha256"]
                    for row in rows
                }
            ),
            "source_checkpoint": rows[0]["source_checkpoint"],
            "source_checkpoint_sha256": rows[0]["source_checkpoint_sha256"],
        },
        "grouped": grouped,
        "paired_vs_ce": paired,
        "rankings": rankings,
        "rows": rows,
    }


def main() -> None:
    args = parse_args()
    targets = tuple(args.targets)
    strong_batches = audit_strong_batches(args.runs_root, targets)
    rows = load_rows(args.runs_root, args.project_root, targets)
    result = summarize(rows, args.bootstrap_samples, args.bootstrap_seed, targets)
    result["audit"]["strong_batches"] = strong_batches
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result["audit"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
