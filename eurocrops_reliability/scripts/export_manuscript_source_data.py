"""Export an audited two-country locked summary as deposit-ready source data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


TARGET_FOLDS = {
    "estonia": ("EE001", "EE004", "EE008", "EE009", "EE00A"),
    "portugal": ("PT11D", "PT11E", "PT16B", "PT170", "PT185"),
}
RATIOS = ("001", "005", "010")
METHODS = (
    "ce",
    "inverse-sqrt",
    "balanced-softmax",
    "effective-number",
    "focal",
    "dirpa",
)
PRIMARY_METRICS = ("macro_f1", "accuracy", "ece", "nll", "aurc", "brier")
SENSITIVITY_METRICS = (
    "uncalibrated_ece",
    "uncalibrated_nll",
    "uncalibrated_aurc",
    "uncalibrated_brier",
)
METRICS = PRIMARY_METRICS + SENSITIVITY_METRICS
ARTIFACTS = (
    "target_checkpoint",
    "validation_predictions",
    "test_predictions",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is not numeric: {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} is not finite: {value!r}")
    return result


def budget_percent(ratio: str) -> int:
    return {"001": 1, "005": 5, "010": 10}[ratio]


def check_exact_keys(
    records: list[dict[str, Any]],
    expected: set[tuple[Any, ...]],
    fields: tuple[str, ...],
    label: str,
) -> dict[tuple[Any, ...], dict[str, Any]]:
    indexed: dict[tuple[Any, ...], dict[str, Any]] = {}
    for record in records:
        key = tuple(record.get(field) for field in fields)
        if key in indexed:
            raise ValueError(f"duplicate {label} key: {key}")
        indexed[key] = record
    actual = set(indexed)
    if actual != expected:
        missing = sorted(expected - actual, key=str)[:5]
        extra = sorted(actual - expected, key=str)[:5]
        raise ValueError(
            f"{label} key mismatch: expected={len(expected)} actual={len(actual)} "
            f"missing={missing} extra={extra}"
        )
    return indexed


def validate_summary(payload: dict[str, Any]) -> None:
    audit = payload.get("audit", {})
    exact_audit = {
        "runs": 540,
        "targets": 2,
        "methods": 6,
        "target_checkpoints": 540,
        "validation_prediction_files": 540,
        "test_prediction_files": 540,
    }
    for key, expected in exact_audit.items():
        if audit.get(key) != expected:
            raise ValueError(
                f"locked-summary audit error {key}: expected={expected} "
                f"actual={audit.get(key)!r}"
            )
    if set(audit.get("target_names", [])) != set(TARGET_FOLDS):
        raise ValueError("locked-summary target names are incomplete")
    strong_batches = audit.get("strong_batches", {})
    for target in TARGET_FOLDS:
        record = strong_batches.get(target, {})
        if record.get("return_codes") != 180 or record.get(
            "successful_return_codes"
        ) != 180:
            raise ValueError(f"strong-batch gate not satisfied for {target}")

    grouped_expected = {
        (target, ratio, method)
        for target in TARGET_FOLDS
        for ratio in RATIOS
        for method in METHODS
    }
    grouped = check_exact_keys(
        payload.get("grouped", []),
        grouped_expected,
        ("target", "ratio", "method"),
        "grouped",
    )
    for key, record in grouped.items():
        if record.get("n") != 15:
            raise ValueError(f"grouped n error {key}: {record.get('n')!r}")
        for metric in METRICS:
            summary = record.get(metric, {})
            finite(summary.get("mean"), f"grouped {key} {metric} mean")
            finite(summary.get("sd"), f"grouped {key} {metric} sd")

    paired_expected = {
        (target, ratio, method)
        for target in TARGET_FOLDS
        for ratio in RATIOS
        for method in METHODS
        if method != "ce"
    }
    paired = check_exact_keys(
        payload.get("paired_vs_ce", []),
        paired_expected,
        ("target", "ratio", "candidate"),
        "paired",
    )
    for key, record in paired.items():
        if record.get("baseline") != "ce" or record.get("n_pairs") != 15:
            raise ValueError(f"paired design error {key}")
        target = str(record["target"])
        for metric in METRICS:
            summary = record.get(metric, {})
            finite(summary.get("mean_delta"), f"paired {key} {metric} mean")
            finite(summary.get("sd_delta"), f"paired {key} {metric} sd")
            interval = summary.get("hierarchical_bootstrap_95_ci", [])
            if len(interval) != 2:
                raise ValueError(f"paired interval error {key} {metric}")
            lower = finite(interval[0], f"paired {key} {metric} ci lower")
            upper = finite(interval[1], f"paired {key} {metric} ci upper")
            if lower > upper:
                raise ValueError(f"reversed paired interval {key} {metric}")
            if len(summary.get("deltas", [])) != 15:
                raise ValueError(f"paired delta count error {key} {metric}")
            folds = summary.get("fold_mean_deltas", {})
            if set(folds) != set(TARGET_FOLDS[target]):
                raise ValueError(f"paired fold set error {key} {metric}")
            better = summary.get("better_pairs")
            if not isinstance(better, int) or not 0 <= better <= 15:
                raise ValueError(f"paired better-pair count error {key} {metric}")

    method_ranks = [row for row in payload.get("rankings", []) if "method" in row]
    best_groups = [
        row for row in payload.get("rankings", []) if "best_group_mean_method" in row
    ]
    check_exact_keys(
        method_ranks,
        grouped_expected,
        ("target", "ratio", "method"),
        "method-ranking",
    )
    check_exact_keys(
        best_groups,
        {(target, ratio) for target in TARGET_FOLDS for ratio in RATIOS},
        ("target", "ratio"),
        "best-group",
    )

    row_expected = {
        (target, ratio, fold, seed, method)
        for target, folds in TARGET_FOLDS.items()
        for ratio in RATIOS
        for fold in folds
        for seed in (0, 1, 2)
        for method in METHODS
    }
    rows = check_exact_keys(
        payload.get("rows", []),
        row_expected,
        ("target", "ratio", "fold", "seed", "method"),
        "run",
    )
    for key, record in rows.items():
        for metric in METRICS:
            finite(record.get(metric), f"run {key} {metric}")
        for hash_field in ("metrics_sha256", "split_sha256", "source_checkpoint_sha256"):
            value = record.get(hash_field)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"run hash error {key} {hash_field}")
        artifacts = record.get("artifacts", {})
        if set(artifacts) != set(ARTIFACTS):
            raise ValueError(f"run artifact set error {key}")
        for artifact_type in ARTIFACTS:
            artifact = artifacts[artifact_type]
            if len(str(artifact.get("sha256", ""))) != 64:
                raise ValueError(f"artifact hash error {key} {artifact_type}")
            if int(artifact.get("bytes", 0)) <= 0:
                raise ValueError(f"artifact size error {key} {artifact_type}")
            if artifact_type != "target_checkpoint" and int(
                artifact.get("samples", 0)
            ) <= 0:
                raise ValueError(f"artifact sample-count error {key} {artifact_type}")


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> int:
    materialized = list(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(materialized)
    return len(materialized)


def grouped_rows(payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for record in payload["grouped"]:
        for metric in METRICS:
            yield {
                "target": record["target"],
                "budget_percent": budget_percent(record["ratio"]),
                "ratio_token": record["ratio"],
                "method": record["method"],
                "metric": metric,
                "n_runs": record["n"],
                "mean": record[metric]["mean"],
                "sd": record[metric]["sd"],
            }


def paired_rows(payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for record in payload["paired_vs_ce"]:
        for metric in METRICS:
            summary = record[metric]
            yield {
                "target": record["target"],
                "budget_percent": budget_percent(record["ratio"]),
                "ratio_token": record["ratio"],
                "candidate": record["candidate"],
                "baseline": record["baseline"],
                "metric": metric,
                "n_pairs": record["n_pairs"],
                "mean_delta": summary["mean_delta"],
                "sd_delta": summary["sd_delta"],
                "hierarchical_ci95_lower": summary["hierarchical_bootstrap_95_ci"][0],
                "hierarchical_ci95_upper": summary["hierarchical_bootstrap_95_ci"][1],
                "better_pairs": summary["better_pairs"],
            }


def fold_rows(payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for record in payload["paired_vs_ce"]:
        for metric in METRICS:
            for fold, delta in record[metric]["fold_mean_deltas"].items():
                yield {
                    "target": record["target"],
                    "budget_percent": budget_percent(record["ratio"]),
                    "ratio_token": record["ratio"],
                    "fold": fold,
                    "candidate": record["candidate"],
                    "baseline": record["baseline"],
                    "metric": metric,
                    "fold_mean_delta": delta,
                    "seeds_per_fold": 3,
                }


def ranking_rows(payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
    best = {
        (row["target"], row["ratio"]): row
        for row in payload["rankings"]
        if "best_group_mean_method" in row
    }
    for record in payload["rankings"]:
        if "method" not in record:
            continue
        winner = best[(record["target"], record["ratio"])]
        yield {
            "target": record["target"],
            "budget_percent": budget_percent(record["ratio"]),
            "ratio_token": record["ratio"],
            "method": record["method"],
            "macro_f1_mean_rank": record["macro_f1_mean_rank"],
            "macro_f1_cell_wins": record["macro_f1_cell_wins"],
            "is_best_group_mean": record["method"]
            == winner["best_group_mean_method"],
            "best_group_mean_macro_f1": winner["best_group_mean_macro_f1"],
        }


def run_rows(payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for record in payload["rows"]:
        yield {
            "target": record["target"],
            "budget_percent": budget_percent(record["ratio"]),
            "ratio_token": record["ratio"],
            "fold": record["fold"],
            "seed": record["seed"],
            "method": record["method"],
            **{metric: record[metric] for metric in METRICS},
            "metrics_sha256": record["metrics_sha256"],
            "split_sha256": record["split_sha256"],
            "source_checkpoint_sha256": record["source_checkpoint_sha256"],
        }


def artifact_rows(payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for record in payload["rows"]:
        for artifact_type in ARTIFACTS:
            artifact = record["artifacts"][artifact_type]
            yield {
                "target": record["target"],
                "budget_percent": budget_percent(record["ratio"]),
                "ratio_token": record["ratio"],
                "fold": record["fold"],
                "seed": record["seed"],
                "method": record["method"],
                "artifact_type": artifact_type,
                "sha256": artifact["sha256"],
                "bytes": artifact["bytes"],
                "samples": artifact.get("samples", ""),
            }


DATA_DICTIONARY = [
    ("all CSV files", "target", "Target country protocol", "estonia or portugal"),
    ("all CSV files", "budget_percent", "Target-label budget", "percent"),
    ("all CSV files", "ratio_token", "Zero-padded internal budget token", "001, 005 or 010"),
    ("all method tables", "method", "Locked target-training method", "; ".join(METHODS)),
    ("strong_baseline_group_summary.csv", "mean; sd", "Across-fold-and-seed group summary", "metric scale"),
    ("strong_baseline_paired_vs_ce.csv", "mean_delta", "Candidate minus CE paired difference", "metric scale"),
    ("strong_baseline_paired_vs_ce.csv", "hierarchical_ci95_lower; hierarchical_ci95_upper", "Fold-first, seed-within-fold bootstrap interval", "metric scale"),
    ("strong_baseline_fold_effects_vs_ce.csv", "fold_mean_delta", "Mean candidate-minus-CE difference across three seeds", "metric scale"),
    ("strong_baseline_method_rankings.csv", "macro_f1_mean_rank", "Mean within-cell macro-F1 rank; lower is better", "rank 1 to 6"),
    ("strong_baseline_run_metrics.csv", "; ".join(PRIMARY_METRICS), "Temperature-scaled test metrics", "unitless"),
    ("strong_baseline_run_metrics.csv", "; ".join(SENSITIVITY_METRICS), "Uncalibrated reliability sensitivity metrics from the same test logits", "unitless"),
    ("strong_baseline_artifact_checksums.csv", "sha256", "SHA-256 of the audited run artifact", "64 lowercase hexadecimal characters"),
    ("strong_baseline_artifact_checksums.csv", "samples", "Prediction rows; blank for checkpoints", "count"),
]


def readme_text(input_name: str, input_hash: str, counts: dict[str, int]) -> str:
    return f"""# Locked two-country strong-baseline source data

## Summary

These files are deterministic exports from the strictly audited 540-run Estonia–Portugal locked summary. They support the final six-method result tables, method-ranking panels and paired-effect panels. The input `{input_name}` has SHA-256 `{input_hash}`.

## Files

- `strong_baseline_group_summary.csv` ({counts['strong_baseline_group_summary.csv']} rows): mean and standard deviation for every target, budget, method and primary or uncalibrated-sensitivity metric.
- `strong_baseline_paired_vs_ce.csv` ({counts['strong_baseline_paired_vs_ce.csv']} rows): candidate-minus-CE paired effects and hierarchical 95% intervals for both metric sets.
- `strong_baseline_fold_effects_vs_ce.csv` ({counts['strong_baseline_fold_effects_vs_ce.csv']} rows): fold-level mean paired effects for both metric sets.
- `strong_baseline_method_rankings.csv` ({counts['strong_baseline_method_rankings.csv']} rows): macro-F1 ranks and cellwise wins.
- `strong_baseline_run_metrics.csv` ({counts['strong_baseline_run_metrics.csv']} rows): one record per run containing temperature-scaled metrics and uncalibrated reliability sensitivity metrics.
- `strong_baseline_artifact_checksums.csv` ({counts['strong_baseline_artifact_checksums.csv']} rows): checkpoint and prediction-archive hashes, sizes and prediction counts.
- `strong_baseline_data_dictionary.csv` ({counts['strong_baseline_data_dictionary.csv']} rows): column definitions and allowed values.
- `strong_baseline_source_data_manifest.json`: input provenance and output checksums.

## Methods and provenance

The exporter refuses inputs that do not contain exactly two targets, three label budgets, six methods, five geographic folds per target, three seeds and 540 audited runs. It also requires 180 successful new-method return codes per country (four added methods × three budgets × five folds × three seeds) and complete checkpoint, validation-prediction and test-prediction audit records. Paired differences are candidate minus unweighted cross-entropy. Hierarchical intervals resample geographic folds first and seeds within folds second. Uncalibrated ECE, NLL, AURC and Brier values test whether reliability conclusions depend on temperature scaling fitted to the budgeted validation subset.

## Access and licence

The final repository DOI, dataset creators and licence must be assigned at deposit time. No licence or persistent identifier is inferred by this export.

## Citation

Use the final DataCite citation assigned to the derived-data repository record; this field remains unresolved until deposit.
"""


def export(payload: dict[str, Any], input_path: Path, output_dir: Path) -> dict[str, Any]:
    validate_summary(payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "strong_baseline_group_summary.csv": (
            ["target", "budget_percent", "ratio_token", "method", "metric", "n_runs", "mean", "sd"],
            grouped_rows(payload),
        ),
        "strong_baseline_paired_vs_ce.csv": (
            ["target", "budget_percent", "ratio_token", "candidate", "baseline", "metric", "n_pairs", "mean_delta", "sd_delta", "hierarchical_ci95_lower", "hierarchical_ci95_upper", "better_pairs"],
            paired_rows(payload),
        ),
        "strong_baseline_fold_effects_vs_ce.csv": (
            ["target", "budget_percent", "ratio_token", "fold", "candidate", "baseline", "metric", "fold_mean_delta", "seeds_per_fold"],
            fold_rows(payload),
        ),
        "strong_baseline_method_rankings.csv": (
            ["target", "budget_percent", "ratio_token", "method", "macro_f1_mean_rank", "macro_f1_cell_wins", "is_best_group_mean", "best_group_mean_macro_f1"],
            ranking_rows(payload),
        ),
        "strong_baseline_run_metrics.csv": (
            ["target", "budget_percent", "ratio_token", "fold", "seed", "method", *METRICS, "metrics_sha256", "split_sha256", "source_checkpoint_sha256"],
            run_rows(payload),
        ),
        "strong_baseline_artifact_checksums.csv": (
            ["target", "budget_percent", "ratio_token", "fold", "seed", "method", "artifact_type", "sha256", "bytes", "samples"],
            artifact_rows(payload),
        ),
        "strong_baseline_data_dictionary.csv": (
            ["file", "column", "definition", "unit_or_allowed_values"],
            (
                {"file": file, "column": column, "definition": definition, "unit_or_allowed_values": unit}
                for file, column, definition, unit in DATA_DICTIONARY
            ),
        ),
    }
    counts: dict[str, int] = {}
    for name, (fields, rows) in specs.items():
        counts[name] = write_csv(output_dir / name, list(fields), rows)
    input_hash = sha256(input_path)
    readme = output_dir / "README_strong_baseline_source_data.md"
    readme.write_text(readme_text(input_path.name, input_hash, counts), encoding="utf-8")
    counts[readme.name] = len(readme.read_text(encoding="utf-8").splitlines())
    generated_names = [*specs, readme.name]
    generated_files = {
        name: {
            "bytes": (output_dir / name).stat().st_size,
            "sha256": sha256(output_dir / name),
            "rows": counts[name],
        }
        for name in sorted(generated_names)
    }
    manifest = {
        "schema_version": "1.0",
        "input_locked_summary": {"name": input_path.name, "sha256": input_hash},
        "exporter": {"name": Path(__file__).name, "sha256": sha256(Path(__file__))},
        "locked_design": {
            "targets": list(TARGET_FOLDS),
            "budgets_percent": [1, 5, 10],
            "methods": list(METHODS),
            "primary_metrics": list(PRIMARY_METRICS),
            "uncalibrated_sensitivity_metrics": list(SENSITIVITY_METRICS),
            "folds_per_target": 5,
            "seeds": [0, 1, 2],
            "runs": 540,
        },
        "files": generated_files,
    }
    manifest_path = output_dir / "strong_baseline_source_data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Audited joint locked-summary JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    output_names = {
        "strong_baseline_group_summary.csv",
        "strong_baseline_paired_vs_ce.csv",
        "strong_baseline_fold_effects_vs_ce.csv",
        "strong_baseline_method_rankings.csv",
        "strong_baseline_run_metrics.csv",
        "strong_baseline_artifact_checksums.csv",
        "strong_baseline_data_dictionary.csv",
        "README_strong_baseline_source_data.md",
        "strong_baseline_source_data_manifest.json",
    }
    collisions = sorted(name for name in output_names if (args.output_dir / name).exists())
    if collisions:
        raise SystemExit("refusing to overwrite existing source-data files: " + ", ".join(collisions))
    manifest = export(payload, args.input, args.output_dir)
    print(json.dumps({"status": "complete", "files": len(manifest["files"]) + 1}, indent=2))


if __name__ == "__main__":
    main()
