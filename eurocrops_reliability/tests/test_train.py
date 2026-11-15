import pytest
import torch
from torch import nn
from torch.nn import functional as F

import eurocrops_reliability.train as train_module
from eurocrops_reliability.train import (
    DirichletPriorAugmentedLoss,
    FocalCrossEntropyLoss,
    fit_stage,
    make_classification_loss,
    normalized_class_prototypes,
)


def test_dirpa_matches_one_symmetric_dirichlet_draw_per_batch() -> None:
    logits = torch.tensor([[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]])
    targets = torch.tensor([2, 1])
    alpha = 0.5
    tau = 5.0

    torch.manual_seed(13)
    prior = torch.distributions.Dirichlet(torch.full((3,), alpha)).sample()
    expected = F.cross_entropy(logits + tau * prior.log(), targets)

    torch.manual_seed(13)
    actual = DirichletPriorAugmentedLoss(
        nn.CrossEntropyLoss(),
        num_classes=3,
        alpha=alpha,
        tau=tau,
    )(logits, targets)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("alpha", "tau", "message"),
    [(0.0, 1.0, "alpha"), (1.0, 0.0, "tau")],
)
def test_dirpa_rejects_non_positive_parameters(
    alpha: float,
    tau: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        DirichletPriorAugmentedLoss(nn.CrossEntropyLoss(), 2, alpha, tau)


def test_dirpa_parameters_must_be_provided_together() -> None:
    with pytest.raises(ValueError, match="provided together"):
        make_classification_loss(
            "cross_entropy",
            ["EE001_1_10.npz", "EE001_2_20.npz"],
            {10: 0, 20: 1},
            torch.device("cpu"),
            dirpa_alpha=0.5,
        )


def test_cross_entropy_preserves_unweighted_baseline() -> None:
    loss, counts, weights = make_classification_loss(
        "cross_entropy",
        ["EE001_1_10.npz", "EE001_2_20.npz"],
        {10: 0, 20: 1},
        torch.device("cpu"),
    )
    assert loss.weight is None
    assert counts == [1, 1]
    assert weights is None


def test_inverse_sqrt_weights_are_normalized_and_less_extreme() -> None:
    files = ["EE001_1_10.npz"] + [f"EE001_{index}_20.npz" for index in range(2, 6)]
    loss, counts, weights = make_classification_loss(
        "inverse_sqrt",
        files,
        {10: 0, 20: 1},
        torch.device("cpu"),
    )
    assert counts == [1, 4]
    assert weights == pytest.approx([4 / 3, 2 / 3])
    assert loss.weight is not None
    assert loss.weight.tolist() == pytest.approx(weights)


def test_loss_rejects_target_classes_without_training_samples() -> None:
    with pytest.raises(ValueError, match="no samples"):
        make_classification_loss(
            "inverse_sqrt",
            ["EE001_1_10.npz"],
            {10: 0, 20: 1},
            torch.device("cpu"),
        )


def test_effective_number_weights_are_normalized() -> None:
    files = ["EE001_1_10.npz"] + [f"EE001_{index}_20.npz" for index in range(2, 6)]
    loss, counts, weights = make_classification_loss(
        "effective_number",
        files,
        {10: 0, 20: 1},
        torch.device("cpu"),
        effective_number_beta=0.9,
    )
    assert counts == [1, 4]
    assert weights is not None
    assert sum(weights) == pytest.approx(2.0)
    assert weights[0] > weights[1]
    assert loss.weight is not None  # type: ignore[attr-defined]


def test_balanced_softmax_uses_empirical_class_counts() -> None:
    files = ["EE001_1_10.npz"] + [f"EE001_{index}_20.npz" for index in range(2, 6)]
    loss, counts, weights = make_classification_loss(
        "balanced_softmax",
        files,
        {10: 0, 20: 1},
        torch.device("cpu"),
    )
    logits = torch.zeros((1, 2))
    value = loss(logits, torch.tensor([0]))
    assert counts == [1, 4]
    assert weights is None
    assert value.item() == pytest.approx(torch.log(torch.tensor(5.0)).item())


def test_focal_gamma_zero_matches_cross_entropy() -> None:
    logits = torch.tensor([[1.0, -0.5], [-0.2, 0.3]])
    targets = torch.tensor([0, 1])
    focal = FocalCrossEntropyLoss(gamma=0.0)(logits, targets)
    assert focal.item() == pytest.approx(F.cross_entropy(logits, targets).item())


def test_normalized_class_prototypes_average_each_class() -> None:
    embeddings = torch.tensor(
        [[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 4.0]]
    )
    targets = torch.tensor([0, 0, 1, 1])
    prototypes, counts = normalized_class_prototypes(embeddings, targets, 2)
    assert counts.tolist() == [2, 2]
    torch.testing.assert_close(
        prototypes,
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    )


def test_normalized_class_prototypes_reject_missing_classes() -> None:
    with pytest.raises(ValueError, match="missing classes"):
        normalized_class_prototypes(
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([0]),
            2,
        )


def test_fit_stage_respects_minimum_epoch_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "train_epoch", lambda *args: 0.5)
    monkeypatch.setattr(
        train_module,
        "predict",
        lambda *args: {"logits": None, "targets": None},
    )
    monkeypatch.setattr(
        train_module,
        "classification_metrics",
        lambda *args: {
            "accuracy": 0.5,
            "macro_f1": 0.25,
            "nll": 1.0,
            "brier": 0.5,
            "ece": 0.1,
            "aurc": 0.5,
        },
    )
    model = nn.Linear(1, 2)
    _, history = fit_stage(
        "target",
        model,  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        torch.device("cpu"),
        epochs=10,
        learning_rate=1e-3,
        patience=2,
        weight_decay=0.0,
        min_epochs=5,
    )
    assert len(history) == 5
