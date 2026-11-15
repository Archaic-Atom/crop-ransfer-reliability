import json

import numpy as np

from eurocrops_reliability.diagnostics import diagnose, rankdata


def save_predictions(path, logits, targets, peak_days) -> None:
    np.savez(
        path,
        logits=np.asarray(logits, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.int64),
        peak_days=np.asarray(peak_days, dtype=np.int64),
        filenames=np.asarray([f"sample-{index}" for index in range(len(targets))]),
    )


def test_rankdata_uses_average_ranks_for_ties() -> None:
    np.testing.assert_allclose(rankdata(np.array([2, 1, 2, 4])), [1.5, 0.0, 1.5, 3.0])


def test_diagnostics_uses_validation_only_as_phenology_reference(tmp_path) -> None:
    reference = tmp_path / "validation.npz"
    predictions = tmp_path / "test.npz"
    split_path = tmp_path / "split.json"
    save_predictions(reference, [[3, 0], [3, 0], [0, 3], [0, 3]], [0, 0, 1, 1], [100, 104, 200, 204])
    save_predictions(predictions, [[3, 0], [0, 3], [0, 3], [3, 0]], [0, 0, 1, 1], [102, 160, 202, 260])
    split_path.write_text(
        json.dumps(
            {
                "train": ["R1_1_10.npz", "R1_2_10.npz", "R1_3_20.npz"],
                "val": ["R2_1_10.npz", "R2_2_20.npz"],
                "test": ["R3_1_10.npz", "R3_2_20.npz"],
            }
        ),
        encoding="utf-8",
    )

    result = diagnose(predictions, reference, split_path)
    assert result["phenology_known_fraction"] == 1.0
    assert result["phenology_shift_error_spearman"] == 1.0
    assert result["per_class"][0]["train_labels"] == 2
    assert result["per_class"][1]["train_labels"] == 1
