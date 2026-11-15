from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_submission_package.py"
MODULE = runpy.run_path(str(SCRIPT))


def test_markdown_section_extracts_abstract() -> None:
    text = "# Paper\n\n## Abstract\n\nA short abstract.\n\n## 1. Introduction\n\nText.\n"
    assert MODULE["markdown_section"](text, "Abstract") == "A short abstract."


def test_highlight_audit_enforces_count_length_and_final_state(tmp_path: Path) -> None:
    path = tmp_path / "highlights.txt"
    path.write_text("One.\nTwo.\nThree.\n", encoding="utf-8")
    errors, _, details = MODULE["audit_highlights"](path)
    assert not errors
    assert details["count"] == 3
    path.write_text("PROVISIONAL\nOne.\nTwo.\n", encoding="utf-8")
    errors, _, _ = MODULE["audit_highlights"](path)
    assert errors


def test_ris_audit_rejects_duplicate_doi(tmp_path: Path) -> None:
    path = tmp_path / "references.ris"
    path.write_text(
        "TY  - JOUR\nDO  - 10.1/example\nER  -\n\n"
        "TY  - JOUR\nDO  - 10.1/example\nER  -\n",
        encoding="utf-8",
    )
    errors, _, details = MODULE["audit_ris"](path)
    assert details["records"] == 2
    assert any("duplicate" in error for error in errors)


def test_ris_audit_matches_in_text_author_year_keys(tmp_path: Path) -> None:
    path = tmp_path / "references.ris"
    path.write_text(
        "TY  - JOUR\nAU  - Alpha, Ada\nAU  - Beta, Ben\nPY  - 2024\nER  -\n\n"
        "TY  - JOUR\nAU  - Gamma, Gia\nAU  - Delta, Dan\nAU  - Epsilon, Eve\n"
        "PY  - 2025\nER  -\n",
        encoding="utf-8",
    )
    manuscript = "Supported previously (Alpha and Beta, 2024; Gamma et al., 2025)."
    errors, warnings, details = MODULE["audit_ris"](path, manuscript)
    assert errors == []
    assert warnings == []
    assert details["in_text_keys"] == 2
    assert details["matched_in_text_keys"] == 2


def test_ris_audit_rejects_unlisted_in_text_key(tmp_path: Path) -> None:
    path = tmp_path / "references.ris"
    path.write_text(
        "TY  - JOUR\nAU  - Alpha, Ada\nPY  - 2024\nER  -\n",
        encoding="utf-8",
    )
    errors, _, details = MODULE["audit_ris"](path, "Claim (Missing et al., 2025).")
    assert any("missing from RIS" in error for error in errors)
    assert details["missing_record_keys"] == ["Missing et al., 2025"]


def test_word_count_is_stable_for_scientific_tokens() -> None:
    assert MODULE["count_words"]("Macro-F1 improved by 0.03 in Estonia.") == 6


def test_placeholder_regex_detects_pending_anywhere_in_brackets() -> None:
    text = "[Portugal six-method results remain pending the joint audit.]"
    assert MODULE["PLACEHOLDER"].search(text)


def test_reproducibility_audit_verifies_execution_audit_hashes(tmp_path: Path) -> None:
    manuscript = tmp_path / "manuscript"
    source_data = manuscript / "source_data"
    source_data.mkdir(parents=True)
    source_map = source_data / "source.csv"
    selected_map = source_data / "selected.csv"
    execution_audit = source_data / "gate.json"
    source_map.write_text("source\n", encoding="utf-8")
    selected_map.write_text("selected\n", encoding="utf-8")
    execution_audit.write_text('{"status":"passed"}\n', encoding="utf-8")

    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "code_sha256": {},
        "protocol_sha256": {},
        "execution_audits": {
            "gate": {
                "path": "manuscript/source_data/gate.json",
                "sha256": digest(execution_audit),
            }
        },
        "class_mapping": {
            "source": "manuscript/source_data/source.csv",
            "source_sha256": digest(source_map),
            "selected_table": "manuscript/source_data/selected.csv",
            "selected_table_sha256": digest(selected_map),
        },
        "pending_release_fields": {},
    }
    manifest_path = manuscript / "reproducibility_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    errors, _, details = MODULE["audit_reproducibility_manifest"](
        manifest_path, tmp_path, False
    )
    assert errors == []
    assert details["verified_hashes"] == 3

    execution_audit.write_text('{"status":"tampered"}\n', encoding="utf-8")
    errors, _, _ = MODULE["audit_reproducibility_manifest"](
        manifest_path, tmp_path, False
    )
    assert errors == ["execution-audit hash drift: manuscript/source_data/gate.json"]
