"""Prediction-level diagnostics for multiclass reliability experiments."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert logits to probabilities with optional temperature scaling."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be two-dimensional, got {logits.shape}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    scaled = logits.astype(np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exponentiated = np.exp(scaled)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def per_class_statistics(
    logits: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    temperature: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute classwise discrimination and true-class probability quality."""
    if targets.ndim != 1 or len(targets) != len(logits):
        raise ValueError("targets must be one-dimensional and aligned with logits")
    probabilities = softmax(logits, temperature)
    predictions = probabilities.argmax(axis=1)
    support = np.bincount(targets, minlength=num_classes).astype(np.int64)
    predicted = np.bincount(predictions, minlength=num_classes).astype(np.int64)
    true_positive = np.bincount(
        targets[predictions == targets], minlength=num_classes
    ).astype(np.int64)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros(num_classes, dtype=np.float64),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(num_classes, dtype=np.float64),
        where=support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=np.float64),
        where=(precision + recall) > 0,
    )

    clipped = np.clip(
        probabilities[np.arange(len(targets)), targets],
        np.finfo(np.float64).tiny,
        1.0,
    )
    sample_nll = -np.log(clipped)
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(targets)), targets] = 1.0
    sample_brier = np.square(probabilities - one_hot).sum(axis=1)

    class_nll = np.zeros(num_classes, dtype=np.float64)
    class_brier = np.zeros(num_classes, dtype=np.float64)
    for label in range(num_classes):
        selected = targets == label
        if selected.any():
            class_nll[label] = sample_nll[selected].mean()
            class_brier[label] = sample_brier[selected].mean()

    return {
        "support": support,
        "predicted": predicted,
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "nll": class_nll,
        "brier": class_brier,
    }


def risk_coverage_statistics(
    logits: np.ndarray,
    targets: np.ndarray,
    temperature: float = 1.0,
    coverages: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 1.0),
    risks: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> dict[str, object]:
    """Summarize selective risk and high-confidence errors."""
    probabilities = softmax(logits, temperature)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    errors = (predictions != targets).astype(np.float64)
    order = np.argsort(-confidence, kind="stable")
    ordered_errors = errors[order]
    cumulative_risk = np.cumsum(ordered_errors) / np.arange(1, len(errors) + 1)

    risk_at_coverage: dict[str, float] = {}
    for coverage in coverages:
        if not 0 < coverage <= 1:
            raise ValueError(f"coverage must be in (0, 1], got {coverage}")
        retained = max(1, int(np.ceil(len(errors) * coverage)))
        risk_at_coverage[f"{coverage:.2f}"] = float(cumulative_risk[retained - 1])

    coverage_at_risk: dict[str, float] = {}
    for risk in risks:
        valid = np.flatnonzero(cumulative_risk <= risk)
        coverage_at_risk[f"{risk:.2f}"] = (
            float((valid[-1] + 1) / len(errors)) if len(valid) else 0.0
        )

    wrong = errors.astype(bool)
    return {
        "risk_at_coverage": risk_at_coverage,
        "coverage_at_risk": coverage_at_risk,
        "mean_confidence": float(confidence.mean()),
        "error_rate": float(errors.mean()),
        "wrong_predictions_above_0.9": (
            float(np.mean(confidence[wrong] >= 0.9)) if wrong.any() else 0.0
        ),
        "wrong_predictions_above_0.8": (
            float(np.mean(confidence[wrong] >= 0.8)) if wrong.any() else 0.0
        ),
    }


def confusion_counts(
    logits: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Return a true-class by predicted-class confusion count matrix."""
    predictions = logits.argmax(axis=1)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    return matrix


def rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Compute Spearman correlation using average ranks for ties."""
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("rank_correlation expects aligned one-dimensional arrays")
    if len(left) < 2:
        return float("nan")

    def average_ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="stable")
        ranks = np.empty(len(values), dtype=np.float64)
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and values[order[end]] == values[order[start]]:
                end += 1
            ranks[order[start:end]] = (start + end - 1) / 2.0
            start = end
        return ranks

    left_ranks = average_ranks(left.astype(np.float64))
    right_ranks = average_ranks(right.astype(np.float64))
    if left_ranks.std() == 0 or right_ranks.std() == 0:
        return float("nan")
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])
