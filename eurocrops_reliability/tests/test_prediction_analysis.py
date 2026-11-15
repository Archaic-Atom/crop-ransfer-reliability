import numpy as np
import pytest

from eurocrops_reliability.prediction_analysis import (
    confusion_counts,
    per_class_statistics,
    rank_correlation,
    risk_coverage_statistics,
    softmax,
)


def test_softmax_is_normalized() -> None:
    probabilities = softmax(np.array([[1.0, 0.0], [0.0, 2.0]]))
    assert probabilities.sum(axis=1) == pytest.approx([1.0, 1.0])


def test_per_class_statistics_handles_unpredicted_class() -> None:
    logits = np.array([[3.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
    targets = np.array([0, 1, 1])
    result = per_class_statistics(logits, targets, 2)
    assert result["support"].tolist() == [1, 2]
    assert result["predicted"].tolist() == [3, 0]
    assert result["f1"][1] == 0.0
    assert result["nll"][1] > result["nll"][0]


def test_risk_coverage_retains_most_confident_first() -> None:
    logits = np.array([[5.0, 0.0], [0.2, 0.0], [0.0, 5.0], [0.0, 0.2]])
    targets = np.array([0, 1, 1, 0])
    result = risk_coverage_statistics(logits, targets, coverages=(0.5, 1.0))
    assert result["risk_at_coverage"]["0.50"] == 0.0
    assert result["risk_at_coverage"]["1.00"] == 0.5


def test_confusion_counts() -> None:
    logits = np.array([[2.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    targets = np.array([0, 1, 1])
    assert confusion_counts(logits, targets, 2).tolist() == [[1, 0], [1, 1]]


def test_rank_correlation_handles_ties() -> None:
    left = np.array([1.0, 1.0, 2.0, 3.0])
    right = np.array([0.0, 0.0, 4.0, 8.0])
    assert rank_correlation(left, right) == pytest.approx(1.0)
