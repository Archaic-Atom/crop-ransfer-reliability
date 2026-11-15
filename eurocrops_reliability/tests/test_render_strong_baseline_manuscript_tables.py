from __future__ import annotations

import importlib.util
import json
import runpy
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "render_strong_baseline_manuscript_tables.py"
SPEC = importlib.util.spec_from_file_location("render_strong_tables", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
FAKE_SUMMARY = runpy.run_path(
    str(ROOT / "tests" / "test_export_manuscript_source_data.py")
)["fake_summary"]


def test_evidence_status_respects_metric_direction() -> None:
    assert MODULE.evidence_status("macro_f1", 0.01, 0.03) == "improved"
    assert MODULE.evidence_status("accuracy", -0.03, -0.01) == "worsened"
    assert MODULE.evidence_status("nll", -0.03, -0.01) == "improved"
    assert MODULE.evidence_status("brier", 0.01, 0.03) == "worsened"
    assert MODULE.evidence_status("aurc", -0.01, 0.01) == "uncertain"


def test_render_writes_tables_and_machine_readable_claims(tmp_path: Path) -> None:
    payload = FAKE_SUMMARY()
    result = MODULE.render(payload, tmp_path)

    assert result["files"] == 5
    assert result["claims"] == 180
    main_table = (tmp_path / "strong_baseline_main_table.md").read_text()
    assert main_table.count("\n| Estonia |") == 18
    assert main_table.count("\n| Portugal |") == 18
    claims = json.loads((tmp_path / "strong_baseline_claims.json").read_text())
    assert len(claims["claims"]) == 180
    assert {claim["evidence_status"] for claim in claims["claims"]} == {"uncertain"}
    sensitivity = (tmp_path / "strong_baseline_uncalibrated_sensitivity.md").read_text()
    assert sensitivity.count("\n| Estonia |") == 15
    assert sensitivity.count("\n| Portugal |") == 15


def test_render_rejects_incomplete_joint_summary(tmp_path: Path) -> None:
    payload = FAKE_SUMMARY()
    payload["audit"]["test_prediction_files"] = 539
    with pytest.raises(ValueError, match="test_prediction_files"):
        MODULE.render(payload, tmp_path)
