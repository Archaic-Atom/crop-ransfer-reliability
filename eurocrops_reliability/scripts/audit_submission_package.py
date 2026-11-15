"""Audit the local JAG submission package and reproducibility evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


REQUIRED_MANUSCRIPT_FILES = (
    "working_manuscript.md",
    "supplementary_information.md",
    "data_and_code_availability.md",
    "citation_evidence_map.md",
    "terminology_ledger.md",
    "references.ris",
    "submission_target_and_checklist.md",
    "highlights.txt",
    "cover_letter.md",
    "declarations_and_author_inputs.md",
    "repository_deposit_plan.md",
    "derived_data_datacite_metadata_template.json",
    "reproducibility_manifest.json",
    "source_data/target_class_names.csv",
    "source_data/matched_random_execution_audit.json",
    "source_data/estonia_strong_baseline_gate_audit.json",
)
PLACEHOLDER = re.compile(
    r"\[(?:[A-Z][A-Z0-9 _:/.,'()–—-]*|Draft\b[^\]]*|Pending\b[^\]]*|"
    r"Automatically\b[^\]]*|Final\b[^\]]*|Evidence needed\b[^\]]*|"
    r"(?i:[^\]]*\bpending\b[^\]]*))\]"
)
WORD = re.compile(r"\b(?:\d+(?:\.\d+)*|[\w]+(?:[-’'][\w]+)*)\b", flags=re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Report failures without returning a nonzero status.",
    )
    parser.add_argument(
        "--verify-large-files",
        action="store_true",
        help="Rehash the multi-gigabyte input archives as part of the audit.",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_words(text: str) -> int:
    return len(WORD.findall(text))


def markdown_section(text: str, heading: str) -> str | None:
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*$\n(.*?)(?=^##\s+|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    return match.group(1).strip() if match else None


def audit_highlights(path: Path) -> tuple[list[str], list[str], dict[str, object]]:
    errors: list[str] = []
    warnings: list[str] = []
    raw_lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if any("PROVISIONAL" in line.upper() for line in raw_lines):
        errors.append("highlights still marked provisional")
    lines = [line for line in raw_lines if line and "PROVISIONAL" not in line.upper()]
    if not 3 <= len(lines) <= 5:
        errors.append(f"highlights count must be 3–5, found {len(lines)}")
    too_long = [(len(line), line) for line in lines if len(line) > 85]
    if too_long:
        errors.extend(f"highlight exceeds 85 characters ({length}): {line}" for length, line in too_long)
    return errors, warnings, {"count": len(lines), "lengths": [len(line) for line in lines]}


def audit_ris(
    path: Path, manuscript_text: str | None = None
) -> tuple[list[str], list[str], dict[str, object]]:
    errors: list[str] = []
    warnings: list[str] = []
    text = path.read_text(encoding="utf-8")
    records = len(re.findall(r"^TY  - ", text, flags=re.MULTILINE))
    ends = len(re.findall(r"^ER  -\s*$", text, flags=re.MULTILINE))
    dois = [value.strip().lower() for value in re.findall(r"^DO  - (.+)$", text, flags=re.MULTILINE)]
    if records == 0 or records != ends:
        errors.append(f"RIS record boundary mismatch: TY={records}, ER={ends}")
    duplicates = sorted({doi for doi in dois if dois.count(doi) > 1})
    if duplicates:
        errors.append("duplicate RIS DOI values: " + ", ".join(duplicates))
    citation_details: dict[str, object] = {}
    if manuscript_text is not None:
        reference_keys: set[str] = set()
        for block in re.split(r"^ER  -\s*$", text, flags=re.MULTILINE):
            authors = [
                value.split(",", 1)[0].strip()
                for value in re.findall(r"^AU  - (.+)$", block, flags=re.MULTILINE)
            ]
            year_match = re.search(r"^PY  - (\d{4})\s*$", block, flags=re.MULTILINE)
            if not authors or year_match is None:
                continue
            if len(authors) == 1:
                author_key = authors[0]
            elif len(authors) == 2:
                author_key = f"{authors[0]} and {authors[1]}"
            else:
                author_key = f"{authors[0]} et al."
            reference_keys.add(f"{author_key}, {year_match.group(1)}")
        cited_keys = {
            f"{author}, {year}"
            for author, year in re.findall(
                r"([A-ZÀ-Þ][A-Za-zÀ-ž'’.\-]+(?: and [A-ZÀ-Þ][A-Za-zÀ-ž'’.\-]+| et al\.)), (\d{4})",
                manuscript_text,
            )
        }
        missing_records = sorted(cited_keys - reference_keys)
        unused_records = sorted(reference_keys - cited_keys)
        if missing_records:
            errors.append("in-text citations missing from RIS: " + "; ".join(missing_records))
        if unused_records:
            warnings.append("RIS records not cited in main manuscript: " + "; ".join(unused_records))
        citation_details = {
            "in_text_keys": len(cited_keys),
            "matched_in_text_keys": len(cited_keys & reference_keys),
            "missing_record_keys": missing_records,
            "unused_record_keys": unused_records,
        }
    return errors, warnings, {
        "records": records,
        "ends": ends,
        "unique_dois": len(set(dois)),
        **citation_details,
    }


def audit_class_map(path: Path) -> tuple[list[str], list[str], dict[str, object]]:
    errors: list[str] = []
    warnings: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_target = {
        target: [row for row in rows if row.get("target") == target]
        for target in ("estonia", "portugal")
    }
    expected = {"estonia": 39, "portugal": 10}
    for target, count in expected.items():
        actual = len(by_target[target])
        if actual != count:
            errors.append(f"class-map count error {target}: expected={count}, actual={actual}")
        codes = [row["hcat3_level6_code"] for row in by_target[target]]
        if len(codes) != len(set(codes)):
            errors.append(f"duplicate class-map codes for {target}")
    return errors, warnings, {target: len(rows_) for target, rows_ in by_target.items()}


def resolve_manifest_path(workspace_root: Path, project_root: Path, name: str) -> Path:
    if name.startswith(("manuscript/", "downloads/", "external/")):
        return workspace_root / name
    return project_root / name


def audit_reproducibility_manifest(
    path: Path,
    workspace_root: Path,
    verify_large_files: bool,
) -> tuple[list[str], list[str], dict[str, object]]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    project_root = workspace_root / "eurocrops_reliability"
    verified_hashes = 0
    for group in ("code_sha256", "protocol_sha256"):
        for name, expected in manifest[group].items():
            target = resolve_manifest_path(workspace_root, project_root, name)
            if not target.is_file():
                errors.append(f"manifest file missing: {target}")
                continue
            actual = sha256(target)
            verified_hashes += 1
            if actual.lower() != str(expected).lower():
                errors.append(f"manifest hash drift: {name}")
    for record in manifest.get("execution_audits", {}).values():
        name = str(record["path"])
        expected = str(record["sha256"])
        target = resolve_manifest_path(workspace_root, project_root, name)
        if not target.is_file():
            errors.append(f"execution-audit file missing: {target}")
            continue
        actual = sha256(target)
        verified_hashes += 1
        if actual.lower() != expected.lower():
            errors.append(f"execution-audit hash drift: {name}")
    class_mapping = manifest["class_mapping"]
    for key in ("source", "selected_table"):
        target = resolve_manifest_path(workspace_root, project_root, class_mapping[key])
        expected = class_mapping[f"{key}_sha256"]
        if not target.is_file() or sha256(target).lower() != expected.lower():
            errors.append(f"class-mapping hash drift: {class_mapping[key]}")
        else:
            verified_hashes += 1
    pending = [
        key
        for key, value in manifest["pending_release_fields"].items()
        if value in (None, "")
    ]
    if pending:
        errors.append("unresolved reproducibility fields: " + ", ".join(pending))
    if verify_large_files:
        for key in ("preprocess_archive", "split_archive"):
            record = manifest["input_data"][key]
            target = workspace_root / record["local_name"]
            if not target.is_file() or sha256(target).lower() != record["sha256"].lower():
                errors.append(f"large input hash mismatch: {record['local_name']}")
            else:
                verified_hashes += 1
    else:
        warnings.append("large input archives were not rehashed in this audit")
    return errors, warnings, {
        "verified_hashes": verified_hashes,
        "pending_release_fields": pending,
        "large_files_verified": verify_large_files,
    }


def audit_package(
    workspace_root: Path, verify_large_files: bool = False
) -> dict[str, object]:
    manuscript_root = workspace_root / "manuscript"
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, object] = {}
    for relative in REQUIRED_MANUSCRIPT_FILES:
        if not (manuscript_root / relative).is_file():
            errors.append(f"required manuscript file missing: {relative}")
    if errors:
        return {"status": "incomplete", "errors": errors, "warnings": warnings, "details": details}

    main_text = (manuscript_root / "working_manuscript.md").read_text(encoding="utf-8")
    main_words = count_words(main_text)
    details["main_manuscript_words"] = main_words
    if main_words > 8000:
        errors.append(f"main manuscript exceeds JAG 8,000-word limit: {main_words}")
    abstract = markdown_section(main_text, "Abstract")
    if abstract is None:
        errors.append("Abstract section missing")
    else:
        abstract_words = count_words(abstract)
        details["abstract_words"] = abstract_words
        if PLACEHOLDER.search(abstract) or abstract_words < 100:
            errors.append("Abstract is absent, placeholder-only, or too short")
        if abstract_words > 250:
            errors.append(f"Abstract exceeds 250 words: {abstract_words}")

    required_sections = (
        "1. Introduction",
        "2. Materials and methods",
        "3. Results",
        "4. Discussion",
        "5. Conclusion",
        "References",
    )
    for section in required_sections:
        if markdown_section(main_text, section) is None:
            errors.append(f"main manuscript section missing: {section}")

    placeholder_files = (
        "working_manuscript.md",
        "supplementary_information.md",
        "data_and_code_availability.md",
        "cover_letter.md",
        "declarations_and_author_inputs.md",
    )
    placeholder_counts: dict[str, int] = {}
    for relative in placeholder_files:
        text = (manuscript_root / relative).read_text(encoding="utf-8")
        count = len(PLACEHOLDER.findall(text))
        if "PROVISIONAL" in text.upper():
            count += text.upper().count("PROVISIONAL")
        placeholder_counts[relative] = count
        if count:
            errors.append(f"unresolved placeholders in {relative}: {count}")
    details["placeholder_counts"] = placeholder_counts

    for name, audit in (
        ("highlights", lambda: audit_highlights(manuscript_root / "highlights.txt")),
        (
            "references",
            lambda: audit_ris(manuscript_root / "references.ris", main_text),
        ),
        ("class_map", lambda: audit_class_map(manuscript_root / "source_data/target_class_names.csv")),
        (
            "reproducibility",
            lambda: audit_reproducibility_manifest(
                manuscript_root / "reproducibility_manifest.json",
                workspace_root,
                verify_large_files,
            ),
        ),
    ):
        audit_errors, audit_warnings, audit_details = audit()
        errors.extend(audit_errors)
        warnings.extend(audit_warnings)
        details[name] = audit_details

    status = "ready" if not errors else "incomplete"
    return {"status": status, "errors": errors, "warnings": warnings, "details": details}


def main() -> None:
    args = parse_args()
    report = audit_package(args.workspace_root.resolve(), args.verify_large_files)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if report["status"] != "ready" and not args.allow_incomplete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
