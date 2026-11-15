"""Dependency-light classification and calibration metrics."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def macro_f1(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> float:
    scores: list[float] = []
    for label in range(num_classes):
        true_positive = np.sum((targets == label) & (predictions == label))
        false_positive = np.sum((targets != label) & (predictions == label))
        false_negative = np.sum((targets == label) & (predictions != label))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(float(2 * true_positive / denominator) if denominator else 0.0)
    return float(np.mean(scores))


def expected_calibration_error(
    probabilities: np.ndarray,
    targets: np.ndarray,
    bins: int = 15,
) -> float:
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = predictions == targets
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        if index == bins - 1:
            selected = (confidence >= edges[index]) & (confidence <= edges[index + 1])
        else:
            selected = (confidence >= edges[index]) & (confidence < edges[index + 1])
        if selected.any():
            error += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(error)


def area_under_risk_coverage(probabilities: np.ndarray, targets: np.ndarray) -> float:
    confidence = probabilities.max(axis=1)
    errors = (probabilities.argmax(axis=1) != targets).astype(np.float64)
    order = np.argsort(-confidence)
    cumulative_risk = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return float(cumulative_risk.mean())


def classification_metrics(logits: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    probabilities = softmax(logits)
    predictions = probabilities.argmax(axis=1)
    num_classes = logits.shape[1]
    selected = np.clip(probabilities[np.arange(len(targets)), targets], 1e-12, 1.0)
    one_hot = np.eye(num_classes, dtype=np.float64)[targets]
    return {
        "accuracy": float(np.mean(predictions == targets)),
        "macro_f1": macro_f1(targets, predictions, num_classes),
        "nll": float(-np.log(selected).mean()),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece": expected_calibration_error(probabilities, targets),
        "aurc": area_under_risk_coverage(probabilities, targets),
    }


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit a scalar temperature by deterministic log-spaced grid search."""
    candidates = np.geomspace(0.05, 10.0, 400)
    losses = []
    for temperature in candidates:
        probabilities = softmax(logits / temperature)
        selected = np.clip(probabilities[np.arange(len(targets)), targets], 1e-12, 1.0)
        losses.append(-np.log(selected).mean())
    return float(candidates[int(np.argmin(losses))])


def apply_prior_adjustment(
    logits: np.ndarray,
    class_counts: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Favor empirically frequent classes by adding a scaled log training prior."""
    counts = np.asarray(class_counts, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D, got shape {logits.shape}")
    if counts.ndim != 1 or len(counts) != logits.shape[1]:
        raise ValueError("class_counts must align with the logit columns")
    if np.any(counts <= 0):
        raise ValueError("class_counts must be strictly positive")
    if strength < 0:
        raise ValueError(f"prior adjustment strength must be non-negative, got {strength}")
    prior = counts / counts.sum()
    return logits + float(strength) * np.log(prior)[None, :]


def fit_prior_adjustment(
    logits: np.ndarray,
    targets: np.ndarray,
    class_counts: np.ndarray,
    strengths: np.ndarray,
) -> tuple[float, float]:
    """Select prior strength and temperature by validation negative log likelihood."""
    candidates = np.asarray(strengths, dtype=np.float64)
    if candidates.ndim != 1 or len(candidates) == 0:
        raise ValueError("strengths must be a non-empty 1-D array")
    if np.any(candidates < 0):
        raise ValueError("strengths must be non-negative")

    best_strength = float(candidates[0])
    best_temperature = 1.0
    best_nll = float("inf")
    for candidate in candidates:
        adjusted = apply_prior_adjustment(logits, class_counts, float(candidate))
        temperature = fit_temperature(adjusted, targets)
        nll = classification_metrics(adjusted / temperature, targets)["nll"]
        if nll < best_nll:
            best_strength = float(candidate)
            best_temperature = temperature
            best_nll = nll
    return best_strength, best_temperature
