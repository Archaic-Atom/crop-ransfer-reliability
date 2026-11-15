import numpy as np
import pytest

from eurocrops_reliability.metrics import (
    apply_prior_adjustment,
    classification_metrics,
    fit_prior_adjustment,
    fit_temperature,
)


def test_perfect_predictions_have_expected_metrics() -> None:
    logits = np.asarray([[8.0, -2.0], [-2.0, 8.0]])
    targets = np.asarray([0, 1])
    metrics = classification_metrics(logits, targets)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["nll"] < 0.001
    assert metrics["aurc"] == 0.0


def test_temperature_is_positive() -> None:
    logits = np.asarray([[4.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    targets = np.asarray([0, 1, 1])
    assert fit_temperature(logits, targets) > 0


def test_prior_adjustment_favors_frequent_classes() -> None:
    logits = np.zeros((1, 2), dtype=np.float64)
    adjusted = apply_prior_adjustment(logits, np.asarray([9, 1]), 0.5)
    assert adjusted[0, 0] > adjusted[0, 1]


def test_prior_adjustment_rejects_missing_classes() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        apply_prior_adjustment(
            np.zeros((1, 2), dtype=np.float64),
            np.asarray([1, 0]),
            0.5,
        )


def test_fit_prior_adjustment_minimizes_validation_nll() -> None:
    logits = np.asarray([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    targets = np.asarray([0, 0, 1])
    counts = np.asarray([2, 1])
    strengths = np.asarray([0.0, 0.5, 1.0])
    strength, temperature = fit_prior_adjustment(
        logits,
        targets,
        counts,
        strengths,
    )
    selected = apply_prior_adjustment(logits, counts, strength)
    selected_nll = classification_metrics(selected / temperature, targets)["nll"]
    candidate_nlls = []
    for candidate in strengths:
        adjusted = apply_prior_adjustment(logits, counts, float(candidate))
        candidate_temperature = fit_temperature(adjusted, targets)
        candidate_nlls.append(
            classification_metrics(adjusted / candidate_temperature, targets)["nll"]
        )
    assert strength in strengths
    assert selected_nll == pytest.approx(min(candidate_nlls))
