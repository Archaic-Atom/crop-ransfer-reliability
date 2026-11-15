"""Focused scientific-integrity checks for the fixed RF supplement."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "supplement_portugal_random_forest.py"
SPEC = importlib.util.spec_from_file_location("supplement_rf", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_temporal_features_remove_band10_preserve_zero_and_count() -> None:
    data = np.stack([np.zeros(13), np.full(13, 10000.0)])
    data[:, 10] = 9e8  # Band 10 is omitted, regardless of its value.
    dates = np.asarray(["2021-01-01", "2021-03-01"], dtype="datetime64[D]")
    result = MODULE.temporal_features(data, dates)
    np.testing.assert_allclose(result[:12], 0.5)
    np.testing.assert_allclose(result[12:24], 0.5)
    np.testing.assert_allclose(result[24:36], 0)
    np.testing.assert_allclose(result[36:48], 1)
    assert result[-1] == 2


@pytest.mark.parametrize("kind", ["empty", "nonfinite", "dates", "nat"])
def test_unknown_missing_data_cannot_silently_change_population(kind: str) -> None:
    data = np.ones((2, 13))
    dates = np.asarray(["2021-01-01", "2021-03-01"], dtype="datetime64[D]")
    if kind == "empty":
        data, dates = data[:0], dates[:0]
    elif kind == "nonfinite":
        data[0, 1] = np.nan
    elif kind == "dates":
        dates = dates[:1]
    else:
        dates[0] = np.datetime64("NaT")
    with pytest.raises(ValueError):
        MODULE.temporal_features(data, dates)


def test_full_probability_vector_retains_missing_training_classes() -> None:
    class Forest:
        classes_ = np.asarray([0, 2])

        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            return np.tile([0.25, 0.75], (len(features), 1))

    result = MODULE.full_probabilities(Forest(), np.zeros((2, 49)), 4)
    np.testing.assert_allclose(result, [[0.25, 0, 0.75, 0], [0.25, 0, 0.75, 0]])
    recovered = MODULE.metrics.softmax(MODULE.probability_logits(result))
    np.testing.assert_allclose(recovered.sum(axis=1), 1)
    assert np.isfinite(MODULE.probability_logits(result)).all()


def test_fold_protocol_rejects_duplicate_membership(tmp_path: Path) -> None:
    labels = list(range(100, 110))
    region_files = {region: [f"{region}_{index}_{label}.npz"
                             for index, label in enumerate(labels)]
                    for region in MODULE.FOLDS}
    (tmp_path / "manifest.json").write_text(json.dumps({
        "eligible_classes": labels, "regions": list(MODULE.FOLDS),
    }), encoding="utf-8")
    for index, region in enumerate(MODULE.FOLDS):
        val_region = MODULE.FOLDS[(index + 1) % 5]
        split = {
            "train": [name for other in MODULE.FOLDS if other not in {region, val_region}
                      for name in region_files[other]],
            "val": region_files[val_region], "test": region_files[region],
            "unlabeled": [], "val_unlabeled": [],
        }
        directory = tmp_path / f"fold-{region}"
        directory.mkdir()
        (directory / "ratio-0.01.json").write_text(json.dumps(split), encoding="utf-8")
    protocol, loaded = MODULE.load_protocol(tmp_path)
    assert protocol["counts"]["PT11D"] == {"train": 30, "val": 10, "test": 10}
    bad = loaded["PT11D"]
    bad["train"].append(bad["test"][0])
    (tmp_path / "fold-PT11D" / "ratio-0.01.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        MODULE.load_protocol(tmp_path)


def test_test_labels_never_choose_temperature_or_fit_forest_and_resume_is_checked(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(5)
    split = {member: [f"{region}_{i}_{100 + i % 3}.npz" for i in range(count)]
             for member, region, count in (("train", "A", 18), ("val", "B", 6),
                                            ("test", "C", 9))}
    feature_map = {name: rng.normal(size=49) for values in split.values() for name in values}
    parameters = {**MODULE.RF_PARAMETERS, "n_estimators": 8, "n_jobs": 1}
    args = ("synthetic", 0, split, [100, 101, 102], feature_map)
    first = MODULE.run_one(*args, tmp_path / "first", "fixture", parameters)
    resumed = MODULE.run_one(*args, tmp_path / "first", "fixture", parameters)
    assert first == resumed
    changed = {**split, "test": [f"C_{i}_102.npz" for i in range(9)]}
    changed_features = dict(feature_map)
    for before, after in zip(split["test"], changed["test"]):
        changed_features[after] = feature_map[before]
    second = MODULE.run_one("synthetic", 0, changed, [100, 101, 102], changed_features,
                            tmp_path / "second", "fixture", parameters)
    assert first["temperature"] == second["temperature"]
    assert first["validation_uncalibrated"] == second["validation_uncalibrated"]
    assert first["artifact_sha256"]["forest.joblib"] == second["artifact_sha256"]["forest.joblib"]
    with np.load(tmp_path / "first/fold-synthetic/seed-0/test_predictions.npz") as left:
        with np.load(tmp_path / "second/fold-synthetic/seed-0/test_predictions.npz") as right:
            np.testing.assert_array_equal(left["probabilities_raw"], right["probabilities_raw"])
    artifact = tmp_path / "first/fold-synthetic/seed-0/test_predictions.npz"
    artifact.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact changed"):
        MODULE.run_one(*args, tmp_path / "first", "fixture", parameters)
