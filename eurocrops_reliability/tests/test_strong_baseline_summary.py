from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[1] / "scripts" / "summarize_strong_baselines.py"
MODULE = runpy.run_path(str(SCRIPT))


def payload(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "target_loss": "cross_entropy",
        "effective_number_beta": 0.9999,
        "focal_gamma": 2.0,
        "dirpa_enabled": False,
        "dirpa_alpha": None,
        "dirpa_tau": None,
    }
    result.update(overrides)
    return result


def test_method_configuration_accepts_locked_methods() -> None:
    check = MODULE["method_configuration_ok"]
    assert check("ce", payload())
    assert check("inverse-sqrt", payload(target_loss="inverse_sqrt"))
    assert check("balanced-softmax", payload(target_loss="balanced_softmax"))
    assert check("effective-number", payload(target_loss="effective_number"))
    assert check("focal", payload(target_loss="focal"))
    assert check(
        "dirpa",
        payload(dirpa_enabled=True, dirpa_alpha=3.0, dirpa_tau=0.5),
    )


def test_method_configuration_rejects_parameter_drift() -> None:
    check = MODULE["method_configuration_ok"]
    assert not check(
        "effective-number",
        payload(target_loss="effective_number", effective_number_beta=0.99),
    )
    assert not check("focal", payload(target_loss="focal", focal_gamma=1.0))
    assert not check(
        "dirpa",
        payload(dirpa_enabled=True, dirpa_alpha=2.0, dirpa_tau=0.5),
    )


def test_class_configuration_matches_split_mapping_and_counts() -> None:
    split = {
        "train": ["EE001_a_100.npz", "EE001_b_100.npz", "EE001_c_200.npz"],
        "val": ["EE004_d_100.npz", "EE004_e_200.npz"],
        "test": ["EE008_f_100.npz", "EE008_g_200.npz"],
    }
    record = {
        "target_class_mapping": {"100": 0, "200": 1},
        "target_class_counts": [2, 1],
        "target_classes": 2,
    }
    check = MODULE["class_configuration_ok"]
    assert check(record, split)
    record["target_class_counts"] = [1, 2]
    assert not check(record, split)


def test_numerical_outputs_require_finite_metrics_and_locked_history() -> None:
    record = {
        "temperature": 1.2,
        "test_calibrated": {
            "macro_f1": 0.1,
            "accuracy": 0.2,
            "ece": 0.3,
            "nll": 1.0,
            "aurc": 0.4,
            "brier": 0.8,
        },
        "test_uncalibrated": {
            "macro_f1": 0.1,
            "accuracy": 0.2,
            "ece": 0.4,
            "nll": 1.2,
            "aurc": 0.5,
            "brier": 0.9,
        },
        "target_history": [{}] * 150,
    }
    check = MODULE["numerical_outputs_ok"]
    assert check(record)
    record["temperature"] = float("nan")
    assert not check(record)


def test_numerical_outputs_reject_missing_uncalibrated_sensitivity() -> None:
    record = {
        "temperature": 1.2,
        "test_calibrated": {metric: 0.2 for metric in MODULE["METRICS"]},
        "target_history": [{}] * 150,
    }
    assert not MODULE["numerical_outputs_ok"](record)


def test_numerical_outputs_require_temperature_invariant_predictions() -> None:
    calibrated = {metric: 0.2 for metric in MODULE["METRICS"]}
    uncalibrated = dict(calibrated)
    uncalibrated["macro_f1"] = 0.3
    record = {
        "temperature": 1.2,
        "test_calibrated": calibrated,
        "test_uncalibrated": uncalibrated,
        "target_history": [{}] * 150,
    }
    assert not MODULE["numerical_outputs_ok"](record)


def test_metrics_paths_distinguish_baselines_and_new_runs(tmp_path: Path) -> None:
    resolve = MODULE["metrics_path"]
    ce = resolve(tmp_path, "portugal", "001", "ce", "PT11D", 0)
    focal = resolve(tmp_path, "portugal", "001", "focal", "PT11D", 0)
    assert "portugal-ce-invsqrt-locked-v1" in str(ce)
    assert "portugal-strong-baselines-locked-v1" in str(focal)


def write_predictions(path: Path, count: int) -> None:
    np.savez_compressed(
        path,
        logits=np.zeros((count, 2), dtype=np.float32),
        targets=np.zeros(count, dtype=np.int64),
        peak_days=np.zeros(count, dtype=np.int64),
        filenames=np.asarray([f"sample-{index}" for index in range(count)]),
    )


def test_artifact_audit_accepts_complete_run(tmp_path: Path) -> None:
    (tmp_path / "target_best.pt").write_bytes(b"checkpoint")
    write_predictions(tmp_path / "validation_predictions.npz", 3)
    write_predictions(tmp_path / "test_predictions.npz", 5)
    result = MODULE["audit_run_artifacts"](tmp_path, 3, 5)
    assert result["validation_predictions"]["samples"] == 3
    assert result["test_predictions"]["samples"] == 5
    assert len(result["target_checkpoint"]["sha256"]) == 64


def test_artifact_audit_rejects_wrong_prediction_count(tmp_path: Path) -> None:
    (tmp_path / "target_best.pt").write_bytes(b"checkpoint")
    write_predictions(tmp_path / "validation_predictions.npz", 2)
    write_predictions(tmp_path / "test_predictions.npz", 5)
    try:
        MODULE["audit_run_artifacts"](tmp_path, 3, 5)
    except ValueError as error:
        assert "prediction length error" in str(error)
    else:
        raise AssertionError("wrong validation prediction count was accepted")


def test_strong_batch_audit_requires_180_success_codes_per_target(
    tmp_path: Path,
) -> None:
    for target in ("estonia", "portugal"):
        root = tmp_path / f"{target}-strong-baselines-locked-v1"
        logs = root / "logs"
        logs.mkdir(parents=True)
        (root / "batch.rc").write_text("0\n")
        for index in range(180):
            (logs / f"task-{index:03d}.rc").write_text("0\n")
    result = MODULE["audit_strong_batches"](tmp_path)
    assert result["estonia"]["successful_return_codes"] == 180
    assert result["portugal"]["successful_return_codes"] == 180


def test_strong_batch_audit_supports_estonia_only_gate(tmp_path: Path) -> None:
    root = tmp_path / "estonia-strong-baselines-locked-v1"
    logs = root / "logs"
    logs.mkdir(parents=True)
    (root / "batch.rc").write_text("0\n")
    for index in range(180):
        (logs / f"task-{index:03d}.rc").write_text("0\n")
    result = MODULE["audit_strong_batches"](tmp_path, ("estonia",))
    assert set(result) == {"estonia"}
