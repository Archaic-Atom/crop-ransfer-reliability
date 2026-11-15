from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "export_manuscript_source_data.py"
SPEC = importlib.util.spec_from_file_location("export_source_data", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def fake_summary() -> dict[str, object]:
    grouped: list[dict[str, object]] = []
    paired: list[dict[str, object]] = []
    rankings: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    for target_index, (target, folds) in enumerate(MODULE.TARGET_FOLDS.items()):
        for ratio_index, ratio in enumerate(MODULE.RATIOS):
            best_mean = -1.0
            best_method = ""
            for method_index, method in enumerate(MODULE.METHODS):
                metric_summary = {
                    metric: {
                        "mean": 0.1 + target_index * 0.01 + ratio_index * 0.02 + method_index * 0.001,
                        "sd": 0.01,
                    }
                    for metric in MODULE.METRICS
                }
                grouped.append(
                    {
                        "target": target,
                        "ratio": ratio,
                        "method": method,
                        "n": 15,
                        **metric_summary,
                    }
                )
                macro_mean = metric_summary["macro_f1"]["mean"]
                if macro_mean > best_mean:
                    best_mean = macro_mean
                    best_method = method
                rankings.append(
                    {
                        "target": target,
                        "ratio": ratio,
                        "method": method,
                        "macro_f1_mean_rank": float(method_index + 1),
                        "macro_f1_cell_wins": 15 if method_index == 5 else 0,
                    }
                )
                for fold in folds:
                    for seed in (0, 1, 2):
                        value = 0.1 + target_index * 0.01 + ratio_index * 0.02 + method_index * 0.001 + seed * 0.0001
                        rows.append(
                            {
                                "target": target,
                                "ratio": ratio,
                                "fold": fold,
                                "seed": seed,
                                "method": method,
                                **{metric: value for metric in MODULE.METRICS},
                                "metrics_sha256": "a" * 64,
                                "split_sha256": "b" * 64,
                                "source_checkpoint_sha256": "c" * 64,
                                "artifacts": {
                                    "target_checkpoint": {
                                        "sha256": "d" * 64,
                                        "bytes": 10,
                                    },
                                    "validation_predictions": {
                                        "sha256": "e" * 64,
                                        "bytes": 20,
                                        "samples": 5,
                                    },
                                    "test_predictions": {
                                        "sha256": "f" * 64,
                                        "bytes": 30,
                                        "samples": 7,
                                    },
                                },
                            }
                        )
            rankings.append(
                {
                    "target": target,
                    "ratio": ratio,
                    "best_group_mean_method": best_method,
                    "best_group_mean_macro_f1": best_mean,
                }
            )
            for method in MODULE.METHODS[1:]:
                paired.append(
                    {
                        "target": target,
                        "ratio": ratio,
                        "candidate": method,
                        "baseline": "ce",
                        "n_pairs": 15,
                        **{
                            metric: {
                                "mean_delta": 0.01,
                                "sd_delta": 0.02,
                                "hierarchical_bootstrap_95_ci": [-0.01, 0.03],
                                "better_pairs": 9,
                                "fold_mean_deltas": {fold: 0.01 for fold in folds},
                                "deltas": [0.01] * 15,
                            }
                            for metric in MODULE.METRICS
                        },
                    }
                )
    return {
        "audit": {
            "runs": 540,
            "targets": 2,
            "target_names": list(MODULE.TARGET_FOLDS),
            "methods": 6,
            "target_checkpoints": 540,
            "validation_prediction_files": 540,
            "test_prediction_files": 540,
            "strong_batches": {
                target: {"return_codes": 180, "successful_return_codes": 180}
                for target in MODULE.TARGET_FOLDS
            },
        },
        "grouped": grouped,
        "paired_vs_ce": paired,
        "rankings": rankings,
        "rows": rows,
    }


def csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def test_export_writes_complete_deposit_tables(tmp_path: Path) -> None:
    payload = fake_summary()
    input_path = tmp_path / "locked_summary.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    output_dir = tmp_path / "source_data"

    manifest = MODULE.export(payload, input_path, output_dir)

    expected_rows = {
        "strong_baseline_group_summary.csv": 360,
        "strong_baseline_paired_vs_ce.csv": 300,
        "strong_baseline_fold_effects_vs_ce.csv": 1500,
        "strong_baseline_method_rankings.csv": 36,
        "strong_baseline_run_metrics.csv": 540,
        "strong_baseline_artifact_checksums.csv": 1620,
        "strong_baseline_data_dictionary.csv": len(MODULE.DATA_DICTIONARY),
    }
    for name, count in expected_rows.items():
        assert csv_rows(output_dir / name) == count
    assert manifest["locked_design"]["runs"] == 540
    assert manifest["locked_design"]["uncalibrated_sensitivity_metrics"] == list(
        MODULE.SENSITIVITY_METRICS
    )
    for name, record in manifest["files"].items():
        path = output_dir / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    saved_manifest = json.loads(
        (output_dir / "strong_baseline_source_data_manifest.json").read_text()
    )
    assert saved_manifest == manifest


def test_validate_rejects_incomplete_run_gate() -> None:
    payload = fake_summary()
    payload["audit"]["runs"] = 539
    with pytest.raises(ValueError, match="runs"):
        MODULE.validate_summary(payload)


def test_validate_rejects_incomplete_strong_batch_gate() -> None:
    payload = fake_summary()
    payload["audit"]["strong_batches"]["portugal"]["successful_return_codes"] = 179
    with pytest.raises(ValueError, match="strong-batch gate"):
        MODULE.validate_summary(payload)


def test_validate_rejects_missing_fold_effect() -> None:
    payload = fake_summary()
    first = payload["paired_vs_ce"][0]
    first["macro_f1"]["fold_mean_deltas"].pop(next(iter(MODULE.TARGET_FOLDS["estonia"])))
    with pytest.raises(ValueError, match="fold set"):
        MODULE.validate_summary(payload)


def test_validate_rejects_missing_uncalibrated_sensitivity_metric() -> None:
    payload = fake_summary()
    del payload["rows"][0]["uncalibrated_nll"]
    with pytest.raises(ValueError, match="uncalibrated_nll"):
        MODULE.validate_summary(payload)
