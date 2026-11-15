"""Analyze classwise effects and selective risk in a locked target matrix."""

from __future__ import annotations

import argparse
import csv
import json
import random
import runpy
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from eurocrops_reliability.prediction_analysis import (
    confusion_counts,
    per_class_statistics,
    rank_correlation,
    risk_coverage_statistics,
)
from eurocrops_reliability.resampling import hierarchical_bootstrap_mean_ci


PORTUGAL_FOLDS = ("PT11D", "PT11E", "PT16B", "PT170", "PT185")
PORTUGAL_RUN = "portugal-ce-invsqrt-locked-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    parser.add_argument(
        "--matrix",
        choices=("estonia", "portugal"),
        default="estonia",
        help="Locked experiment matrix to analyze.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    return parser.parse_args()


def load_matrix_helpers() -> dict[str, object]:
    path = Path(__file__).with_name("summarize_estonia_full_confirm.py")
    return runpy.run_path(str(path))


def matrix_configuration(
    matrix: str, runs_root: Path
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...], object]:
    """Return ratios, folds, seeds, and a metrics-path resolver."""
    if matrix == "estonia":
        helpers = load_matrix_helpers()
        return (
            helpers["RATIOS"],
            helpers["FOLDS"],
            helpers["SEEDS"],
            lambda ratio, method, fold, seed: helpers["metrics_path"](
                runs_root, ratio, method, fold, seed
            ),
        )
    if matrix == "portugal":
        ratios = ("001", "005", "010")
        seeds = (0, 1, 2)
        return (
            ratios,
            PORTUGAL_FOLDS,
            seeds,
            lambda ratio, method, fold, seed: (
                runs_root
                / PORTUGAL_RUN
                / f"ratio-{ratio}"
                / method
                / f"spatial-{fold}-r{ratio}-seed{seed}"
                / "metrics.json"
            ),
        )
    raise ValueError(f"unsupported matrix: {matrix}")


def load_run(
    metrics_file: Path,
) -> tuple[dict[str, object], dict[str, np.ndarray], dict[int, int]]:
    metrics = json.loads(metrics_file.read_text())
    with np.load(metrics_file.with_name("test_predictions.npz")) as prediction_file:
        predictions = {name: prediction_file[name] for name in prediction_file.files}
    mapping = {
        int(class_id): int(index)
        for class_id, index in metrics["target_class_mapping"].items()
    }
    return metrics, predictions, mapping


def paired_mean(
    values_by_fold: dict[str, list[float]],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    values = [value for fold_values in values_by_fold.values() for value in fold_values]
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
        "negative_pairs": sum(value < 0 for value in values),
        "positive_pairs": sum(value > 0 for value in values),
        "fold_mean_deltas": {
            fold: statistics.mean(fold_values)
            for fold, fold_values in values_by_fold.items()
        },
        "hierarchical_bootstrap_95_ci": hierarchical_bootstrap_mean_ci(
            values_by_fold,
            bootstrap_samples,
            random.Random(bootstrap_seed),
        ),
    }


def main() -> None:
    args = parse_args()
    ratios, folds, seeds, metrics_path = matrix_configuration(
        args.matrix, args.runs_root
    )

    class_rows: list[dict[str, object]] = []
    risk_rows: list[dict[str, object]] = []
    confusion: dict[tuple[str, str], np.ndarray] = {}
    class_ids_by_ratio: dict[str, list[int]] = {}

    for ratio in ratios:
        for fold in folds:
            for seed in seeds:
                run_data: dict[str, dict[str, object]] = {}
                for method in ("ce", "inverse-sqrt"):
                    path = metrics_path(ratio, method, fold, seed)
                    metrics, predictions, mapping = load_run(path)
                    inverse_mapping = {index: class_id for class_id, index in mapping.items()}
                    class_ids = [inverse_mapping[index] for index in range(len(mapping))]
                    class_ids_by_ratio[ratio] = class_ids
                    statistics_by_class = per_class_statistics(
                        predictions["logits"],
                        predictions["targets"],
                        len(mapping),
                        float(metrics["temperature"]),
                    )
                    training_counts = np.asarray(metrics["target_class_counts"])
                    run_data[method] = {
                        "metrics": metrics,
                        "predictions": predictions,
                        "mapping": mapping,
                        "class_statistics": statistics_by_class,
                        "training_counts": training_counts,
                    }

                    risk = risk_coverage_statistics(
                        predictions["logits"],
                        predictions["targets"],
                        float(metrics["temperature"]),
                    )
                    flat_risk: dict[str, object] = {
                        "ratio": ratio,
                        "fold": fold,
                        "seed": seed,
                        "method": method,
                        "mean_confidence": risk["mean_confidence"],
                        "error_rate": risk["error_rate"],
                        "wrong_predictions_above_0.9": risk[
                            "wrong_predictions_above_0.9"
                        ],
                        "wrong_predictions_above_0.8": risk[
                            "wrong_predictions_above_0.8"
                        ],
                    }
                    flat_risk.update(
                        {
                            f"risk_at_coverage_{coverage}": value
                            for coverage, value in risk["risk_at_coverage"].items()
                        }
                    )
                    flat_risk.update(
                        {
                            f"coverage_at_risk_{risk_level}": value
                            for risk_level, value in risk["coverage_at_risk"].items()
                        }
                    )
                    risk_rows.append(flat_risk)

                    matrix = confusion_counts(
                        predictions["logits"], predictions["targets"], len(mapping)
                    )
                    confusion.setdefault(
                        (ratio, method), np.zeros_like(matrix, dtype=np.int64)
                    )
                    confusion[(ratio, method)] += matrix

                ce = run_data["ce"]
                candidate = run_data["inverse-sqrt"]
                ce_statistics = ce["class_statistics"]
                candidate_statistics = candidate["class_statistics"]
                for class_index, class_id in enumerate(class_ids_by_ratio[ratio]):
                    class_rows.append(
                        {
                            "ratio": ratio,
                            "fold": fold,
                            "seed": seed,
                            "class_id": class_id,
                            "train_count": int(ce["training_counts"][class_index]),
                            "test_support": int(
                                ce_statistics["support"][class_index]
                            ),
                            "ce_f1": float(ce_statistics["f1"][class_index]),
                            "inverse_sqrt_f1": float(
                                candidate_statistics["f1"][class_index]
                            ),
                            "delta_f1": float(
                                candidate_statistics["f1"][class_index]
                                - ce_statistics["f1"][class_index]
                            ),
                            "delta_precision": float(
                                candidate_statistics["precision"][class_index]
                                - ce_statistics["precision"][class_index]
                            ),
                            "delta_recall": float(
                                candidate_statistics["recall"][class_index]
                                - ce_statistics["recall"][class_index]
                            ),
                            "delta_nll": float(
                                candidate_statistics["nll"][class_index]
                                - ce_statistics["nll"][class_index]
                            ),
                            "delta_brier": float(
                                candidate_statistics["brier"][class_index]
                                - ce_statistics["brier"][class_index]
                            ),
                        }
                    )

    class_summary: list[dict[str, object]] = []
    frequency_analysis: dict[str, object] = {}
    for ratio in ratios:
        ratio_rows = [row for row in class_rows if row["ratio"] == ratio]
        frequency = np.log1p(np.asarray([row["train_count"] for row in ratio_rows]))
        delta_f1 = np.asarray([row["delta_f1"] for row in ratio_rows])
        frequency_analysis[ratio] = {
            "spearman_log_train_count_delta_f1": rank_correlation(
                frequency, delta_f1
            ),
            "observations": len(ratio_rows),
        }
        grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
        for row in ratio_rows:
            grouped[int(row["class_id"])].append(row)
        for class_id, rows in sorted(grouped.items()):
            class_summary.append(
                {
                    "ratio": ratio,
                    "class_id": class_id,
                    "mean_train_count": statistics.mean(
                        float(row["train_count"]) for row in rows
                    ),
                    "mean_test_support": statistics.mean(
                        float(row["test_support"]) for row in rows
                    ),
                    "mean_delta_f1": statistics.mean(
                        float(row["delta_f1"]) for row in rows
                    ),
                    "mean_delta_precision": statistics.mean(
                        float(row["delta_precision"]) for row in rows
                    ),
                    "mean_delta_recall": statistics.mean(
                        float(row["delta_recall"]) for row in rows
                    ),
                    "mean_delta_nll": statistics.mean(
                        float(row["delta_nll"]) for row in rows
                    ),
                    "mean_delta_brier": statistics.mean(
                        float(row["delta_brier"]) for row in rows
                    ),
                    "f1_better_pairs": sum(float(row["delta_f1"]) > 0 for row in rows),
                    "pairs": len(rows),
                }
            )

    risk_summary: dict[str, object] = {}
    risk_fields = [
        field
        for field in risk_rows[0]
        if field not in {"ratio", "fold", "seed", "method"}
    ]
    for ratio in ratios:
        risk_summary[ratio] = {}
        indexed = {
            (str(row["fold"]), int(row["seed"]), str(row["method"])): row
            for row in risk_rows
            if row["ratio"] == ratio
        }
        for field in risk_fields:
            values_by_fold = {
                fold: [
                    float(indexed[(fold, seed, "inverse-sqrt")][field])
                    - float(indexed[(fold, seed, "ce")][field])
                    for seed in seeds
                ]
                for fold in folds
            }
            field_seed = args.bootstrap_seed + sum(ord(character) for character in field)
            risk_summary[ratio][field] = paired_mean(
                values_by_fold,
                args.bootstrap_samples,
                field_seed,
            )

    top_confusions: list[dict[str, object]] = []
    for (ratio, method), matrix in sorted(confusion.items()):
        class_ids = class_ids_by_ratio[ratio]
        off_diagonal = matrix.copy()
        np.fill_diagonal(off_diagonal, 0)
        for flat_index in np.argsort(off_diagonal, axis=None)[-15:][::-1]:
            true_index, predicted_index = np.unravel_index(flat_index, matrix.shape)
            count = int(off_diagonal[true_index, predicted_index])
            if count == 0:
                continue
            top_confusions.append(
                {
                    "ratio": ratio,
                    "method": method,
                    "true_class": class_ids[true_index],
                    "predicted_class": class_ids[predicted_index],
                    "count": count,
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "class_effects_by_run.csv": class_rows,
        "class_effects_summary.csv": class_summary,
        "risk_coverage_by_run.csv": risk_rows,
        "top_confusions.csv": top_confusions,
    }
    for filename, rows in outputs.items():
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "matrix": args.matrix,
        "frequency_analysis": frequency_analysis,
        "risk_coverage_paired_effects": risk_summary,
        "runs": len(risk_rows),
        "class_run_pairs": len(class_rows),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
