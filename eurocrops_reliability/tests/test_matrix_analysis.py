import pytest

from eurocrops_reliability.matrix_analysis import (
    audit_matched_split_pair,
    compare_paired_protocols,
)


def test_audit_matched_split_pair_accepts_within_class_permutation() -> None:
    spatial = {
        "train": ["R1_1_10.npz", "R1_2_20.npz"],
        "test": ["R2_3_10.npz", "R2_4_20.npz"],
    }
    randomized = {
        "train": ["R2_3_10.npz", "R2_4_20.npz"],
        "test": ["R1_1_10.npz", "R1_2_20.npz"],
    }
    result = audit_matched_split_pair(spatial, randomized)
    assert result["matched"] is True
    assert result["parcel_universe"] == 4


def test_audit_matched_split_pair_rejects_changed_class_counts() -> None:
    spatial = {
        "train": ["R1_1_10.npz"],
        "test": ["R2_2_20.npz"],
    }
    randomized = {
        "train": ["R2_2_20.npz"],
        "test": ["R1_1_10.npz"],
    }
    with pytest.raises(ValueError, match="class counts"):
        audit_matched_split_pair(spatial, randomized)


def test_compare_paired_protocols_uses_aligned_cells() -> None:
    reference = []
    candidate = []
    for fold, delta in (("F1", 1.0), ("F2", 3.0)):
        for seed in (0, 1):
            key = {
                "ratio": "001",
                "method": "ce",
                "fold": fold,
                "seed": seed,
            }
            reference.append({**key, "score": 10.0})
            candidate.append({**key, "score": 10.0 + delta})

    result = compare_paired_protocols(
        reference,
        candidate,
        ratios=("001",),
        methods=("ce",),
        folds=("F1", "F2"),
        seeds=(0, 1),
        metrics=("score",),
        higher_is_better={"score"},
        bootstrap_samples=1_000,
        bootstrap_seed=7,
    )
    assert result[0]["score"]["mean_delta"] == pytest.approx(2.0)
    assert result[0]["score"]["better_pairs"] == 4
