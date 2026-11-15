"""Diagnose confidence and phenology-linked failures from saved predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eurocrops_reliability.metrics import softmax
from eurocrops_reliability.splits import class_id, load_split


def rankdata(values: np.ndarray) -> np.ndarray:
    """Return zero-based average ranks, including correct handling of ties."""
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        sorted_ranks[start:end] = (start + end - 1) / 2.0
        start = end
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 3 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(rankdata(left), rankdata(right))[0, 1])


def load_predictions(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return (
            np.asarray(archive["logits"]),
            np.asarray(archive["targets"]),
            np.asarray(archive["peak_days"]),
        )


def diagnose(
    prediction_path: str | Path,
    reference_path: str | Path | None = None,
    target_split_path: str | Path | None = None,
) -> dict[str, object]:
    logits, targets, peak_days = load_predictions(prediction_path)

    probabilities = softmax(logits)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    errors = (predictions != targets).astype(np.float64)
    quantile_edges = np.unique(np.quantile(peak_days, [0.0, 0.25, 0.5, 0.75, 1.0]))
    peak_bins: list[dict[str, float | int]] = []
    for index in range(len(quantile_edges) - 1):
        lower = quantile_edges[index]
        upper = quantile_edges[index + 1]
        selected = (
            (peak_days >= lower) & (peak_days <= upper)
            if index == len(quantile_edges) - 2
            else (peak_days >= lower) & (peak_days < upper)
        )
        if selected.any():
            peak_bins.append(
                {
                    "lower_day": int(lower),
                    "upper_day": int(upper),
                    "count": int(selected.sum()),
                    "accuracy": float(1.0 - errors[selected].mean()),
                    "mean_confidence": float(confidence[selected].mean()),
                }
            )

    wrong = errors.astype(bool)
    correct = ~wrong
    result: dict[str, object] = {
        "samples": int(len(targets)),
        "error_rate": float(errors.mean()),
        "mean_confidence_correct": float(confidence[correct].mean()) if correct.any() else None,
        "mean_confidence_wrong": float(confidence[wrong].mean()) if wrong.any() else None,
        "high_confidence_wrong_fraction": float(np.mean(wrong & (confidence >= 0.9))),
        "wrong_predictions_above_0_9": float(np.mean(confidence[wrong] >= 0.9)) if wrong.any() else 0.0,
        "peak_day_error_spearman": spearman(peak_days, errors),
        "peak_day_bins": peak_bins,
    }

    if reference_path is not None:
        _, reference_targets, reference_peak_days = load_predictions(reference_path)
        medians = {
            label: float(np.median(reference_peak_days[reference_targets == label]))
            for label in np.unique(reference_targets)
        }
        known = np.array([int(label) in medians for label in targets], dtype=bool)
        shift = np.full(len(targets), np.nan, dtype=np.float64)
        for index in np.flatnonzero(known):
            difference = abs(float(peak_days[index]) - medians[int(targets[index])])
            shift[index] = min(difference, 366.0 - difference)
        result["phenology_reference_samples"] = int(len(reference_targets))
        result["phenology_known_fraction"] = float(known.mean())
        result["phenology_shift_error_spearman"] = spearman(shift[known], errors[known])

    if target_split_path is not None:
        split = load_split(target_split_path)
        all_files = [item for values in split.values() for item in values]
        class_ids = sorted({class_id(item) for item in all_files})
        index_by_class = {label: index for index, label in enumerate(class_ids)}
        train_counts = np.zeros(len(class_ids), dtype=np.int64)
        for filename in split["train"]:
            train_counts[index_by_class[class_id(filename)]] += 1
        class_rows: list[dict[str, float | int | None]] = []
        class_errors: list[float] = []
        represented_train_counts: list[int] = []
        for index, label in enumerate(class_ids):
            selected = targets == index
            error_rate = float(errors[selected].mean()) if selected.any() else None
            class_rows.append(
                {
                    "class_id": label,
                    "train_labels": int(train_counts[index]),
                    "test_support": int(selected.sum()),
                    "error_rate": error_rate,
                }
            )
            if error_rate is not None:
                represented_train_counts.append(int(train_counts[index]))
                class_errors.append(error_rate)
        result["train_count_error_spearman"] = spearman(
            np.asarray(represented_train_counts), np.asarray(class_errors)
        )
        result["per_class"] = class_rows
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--reference-predictions",
        type=Path,
        help="Validation predictions used to estimate class-wise peak-day medians.",
    )
    parser.add_argument("--target-split", type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = diagnose(args.predictions, args.reference_predictions, args.target_split)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
