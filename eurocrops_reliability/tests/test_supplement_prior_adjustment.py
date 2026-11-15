"""Integrity and selection tests for the offline supplement / 离线补充实验核验。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from eurocrops_reliability.metrics import classification_metrics, fit_temperature

SCRIPT = Path(__file__).parents[1] / "scripts/supplement_prior_adjustment.py"
MODULE = runpy.run_path(str(SCRIPT))


def fixture_run(root: Path, *, test_shift: float = 0) -> dict:
    """Write auditable synthetic data; never scientific results / 合成数据。"""
    root.mkdir(parents=True)
    split = {
        "train": [f"EE001_tr{i}_100.npz" for i in range(9)] + ["EE001_tr9_200.npz"],
        "val": ["EE004_v0_100.npz", "EE004_v1_100.npz", "EE004_v2_100.npz", "EE004_v3_200.npz"],
        "test": ["EE008_t0_100.npz", "EE008_t1_200.npz", "EE008_t2_100.npz", "EE008_t3_200.npz"],
    }
    val_logits = np.asarray([[0.1, 0.2], [0.1, 0.3], [0.1, -0.1], [-0.1, 0.1]], dtype=np.float32)
    test_logits = np.asarray([[2, 1], [0, 2], [0.9, 1], [2, 0]], dtype=np.float32)
    test_logits[:, 0] += test_shift
    val_targets = np.asarray([0, 0, 0, 1])
    test_targets = np.asarray([0, 1, 0, 1])
    for member, logits, targets in (("validation", val_logits, val_targets),
                                    ("test", test_logits, test_targets)):
        np.savez_compressed(root / f"{member}_predictions.npz", logits=logits, targets=targets,
                            filenames=np.asarray(split["val" if member == "validation" else "test"]))
    temperature = fit_temperature(val_logits, val_targets)
    payload = {
        "seed": 0, "target_loss": "cross_entropy", "dirpa_enabled": False,
        "target_class_mapping": {"100": 0, "200": 1}, "target_class_counts": [9, 1],
        "target_classes": 2, "target_train_samples": 10, "target_val_samples": 4,
        "target_test_samples": 4, "temperature": temperature,
        "test_uncalibrated": classification_metrics(test_logits, test_targets),
        "test_calibrated": classification_metrics(test_logits / temperature, test_targets),
        "prior_adjustment": "none",
    }
    (root / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    (root / "split.json").write_text(json.dumps(split), encoding="utf-8")
    return {"protocol": "spatial", "target": "estonia", "ratio": "005", "fold": "EE008",
            "seed": 0, "method": "ce", "metrics_path": str(root / "metrics.json"),
            "split_path": str(root / "split.json")}


def test_original_metrics_reproduced_and_resume_is_input_sensitive(tmp_path: Path) -> None:
    spec = fixture_run(tmp_path / "input")
    result, resumed = MODULE["process_run"](spec, tmp_path / "output")
    assert not resumed
    assert result["status"] == "verified"
    assert set(result["original_metric_recomputation_deltas"].values()) == {0.0}
    assert [candidate["strength"] for candidate in result["validation_candidates"]] == [0, 0.5, 1]
    cached, resumed = MODULE["process_run"](spec, tmp_path / "output")
    assert resumed and cached == result
    path = Path(spec["metrics_path"])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Stale/unverified cache"):
        MODULE["process_run"](spec, tmp_path / "output")


def test_selection_cannot_depend_on_test_logits(tmp_path: Path) -> None:
    first = fixture_run(tmp_path / "a", test_shift=0)
    second = fixture_run(tmp_path / "b", test_shift=20)
    a, _ = MODULE["process_run"](first, tmp_path / "oa")
    b, _ = MODULE["process_run"](second, tmp_path / "ob")
    assert a["selected"] == b["selected"]
    assert a["validation_candidates"] == b["validation_candidates"]
    assert a["variants"]["selected_calibrated"] != b["variants"]["selected_calibrated"]


def test_zero_adjustment_uses_original_float32_temperature() -> None:
    rng = np.random.default_rng(271)
    logits = rng.normal(size=(23, 4)).astype(np.float32)
    targets = rng.integers(0, 4, 23)
    _, candidates = MODULE["select_on_validation"](logits, targets, np.asarray([8, 2, 3, 6]))
    temperature = fit_temperature(logits, targets)
    assert candidates[0]["temperature"] == temperature
    assert candidates[0]["validation_nll"] == classification_metrics(logits / temperature, targets)["nll"]


@pytest.mark.parametrize("fault", ["metric", "counts", "target", "filename", "hash"])
def test_corrupt_archives_fail_closed(tmp_path: Path, fault: str) -> None:
    spec = fixture_run(tmp_path / "input")
    if fault in {"metric", "counts"}:
        path = Path(spec["metrics_path"])
        payload = json.loads(path.read_text())
        if fault == "metric":
            payload["test_calibrated"]["nll"] += 0.01
        else:
            payload["target_class_counts"] = [8, 2]
        path.write_text(json.dumps(payload))
    elif fault in {"target", "filename"}:
        path = tmp_path / "input/test_predictions.npz"
        with np.load(path) as archive:
            payload = {key: archive[key] for key in archive.files}
        if fault == "target":
            payload["targets"][0] = 1
        else:
            payload["filenames"] = payload["filenames"][::-1]
        np.savez_compressed(path, **payload)
    else:
        spec["test_predictions_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        MODULE["process_run"](spec, tmp_path / "output")
    assert not list((tmp_path / "output").glob("runs/*.json"))


def test_discrete_oracle_matches_explicit_perfect_order() -> None:
    logits = np.asarray([[4, 0], [0, 3], [2, 0], [0, 1]], dtype=float)
    targets = np.asarray([0, 1, 1, 0])
    scores = MODULE["evaluate"](logits, targets)
    assert scores["discrete_oracle_aurc"] == pytest.approx((0 + 0 + 1 / 3 + 2 / 4) / 4)
    assert scores["excess_aurc"] == pytest.approx(0)


def test_canonical_scope_is_540_spatial_and_90_random(tmp_path: Path) -> None:
    args = argparse.Namespace(manifest=None, runs_root=tmp_path / "runs",
                              project_root=tmp_path / "project", targets=["estonia", "portugal"],
                              ratios=["001", "005", "010"], folds=None, seeds=[0, 1, 2],
                              include_matched_random=True)
    specs = MODULE["collect_specs"](args)
    assert len(specs) == 630
    assert sum(spec["protocol"] == "spatial" for spec in specs) == 540
    assert sum(spec["protocol"] == "matched-random" for spec in specs) == 90
    assert len({MODULE["run_key"](spec) for spec in specs}) == 630


def test_collection_marks_partial_results(tmp_path: Path) -> None:
    spec = fixture_run(tmp_path / "input")
    result, _ = MODULE["process_run"](spec, tmp_path / "output")
    MODULE["write_collection"](tmp_path / "output", [spec, spec], [result], [{"run": "missing"}])
    audit = json.loads((tmp_path / "output/audit.json").read_text())
    assert audit["status"] == "INCOMPLETE"
    assert audit["verified_runs"] == 1


def test_result_cache_detects_modified_scores(tmp_path: Path) -> None:
    spec = fixture_run(tmp_path / "input")
    MODULE["process_run"](spec, tmp_path / "output")
    path = next((tmp_path / "output/runs").glob("*.json"))
    payload = json.loads(path.read_text())
    payload["variants"]["selected_calibrated"]["nll"] += 0.1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Corrupt result cache"):
        MODULE["process_run"](spec, tmp_path / "output")


def test_manifest_requires_same_method_opportunities(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text("protocol,target,ratio,fold,seed,method,metrics_path,split_path\n"
                    "spatial,estonia,005,EE008,0,ce,metrics.json,split.json\n")
    args = argparse.Namespace(manifest=path)
    with pytest.raises(ValueError, match="Incomplete method comparison"):
        MODULE["collect_specs"](args)


def test_checkpoint_optional_but_existing_file_must_match_reference(tmp_path: Path) -> None:
    spec = fixture_run(tmp_path / "input")
    spec["target_checkpoint_sha256"] = "f" * 64
    result, _ = MODULE["process_run"](spec, tmp_path / "output")
    assert result["checkpoint_audit"]["status"] == "not_available_not_reverified"
    assert result["checkpoint_audit"]["expected_sha256"] == "f" * 64
    (tmp_path / "input/target_best.pt").write_bytes(b"incorrect synthetic checkpoint")
    with pytest.raises(ValueError, match="Recorded hash mismatch target_checkpoint"):
        MODULE["process_run"](spec, tmp_path / "other_output")
