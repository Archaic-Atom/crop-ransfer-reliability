"""Offline prior-adjustment sensitivity using archived logits only.

离线先验调整敏感性实验；不训练模型、不改变原归档。

Canonical input: --runs-root RUNS --project-root eurocrops_reliability.
This resolves all 540 spatial runs with the original audited path resolver.
--include-matched-random adds the 90 existing Estonia controls. Alternatively,
--manifest CSV requires protocol,target,ratio,fold,seed,method,metrics_path,
split_path; relative paths resolve against the manifest directory. Optional
metrics_sha256,split_sha256,validation_predictions_sha256,test_predictions_sha256
columns attest inputs against an earlier inventory. Every selected cell must
contain all six spatial objectives (or both matched-random objectives).
For canonical spatial runs, --reference-runs-csv and --reference-artifacts-csv
attach the manuscript's frozen metrics/split/checkpoint/prediction hashes.

Per-run JSON files are immutable caches keyed by input/code/protocol hashes.
Changing an input requires a new output directory. run_metrics.csv contains
four output variants; audit.json labels incomplete collections explicitly.
All tuning uses validation NLL. Lambda=0 preserves the original logit dtype.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import runpy
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# 支持直接运行脚本；allow direct execution without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eurocrops_reliability import metrics as canonical_metrics
from eurocrops_reliability.splits import audit_split, class_id, load_split

HELPER_PATH = Path(__file__).with_name("summarize_strong_baselines.py")
HELPERS = runpy.run_path(str(HELPER_PATH))
RANDOM_HELPER_PATH = Path(__file__).with_name("summarize_matched_random.py")
METHODS = tuple(HELPERS["METHODS"])
METRICS = tuple(HELPERS["METRICS"])
REPORTED_METRICS = METRICS + ("discrete_oracle_aurc", "excess_aurc")
STRENGTHS = (0.0, 0.5, 1.0)
IDENTITY = ("protocol", "target", "ratio", "fold", "seed", "method")
PROTOCOL = {
    "name": "supplement_prior_adjustment_v1",
    "status": "post_hoc_sensitivity_protocol_fixed_before_this_execution",
    "adjustment": "(logits + lambda * log(training_counts / sum(training_counts))) / T",
    "strength_grid": list(STRENGTHS),
    "temperature_grid": {"minimum": 0.05, "maximum": 10.0, "points": 400,
                         "spacing": "geometric"},
    "selection": "minimum validation NLL; ties choose first (smaller) lambda",
    "lambda_zero_dtype": "preserve archived logits; avoid float64 zero-addition",
    "nonzero_dtype": "canonical apply_prior_adjustment float64 output",
    "test_use": "only archived-metric integrity checks and final evaluation",
    "interpretation": "empirical output sensitivity, not exact posterior recovery",
    "aurc": "canonical mean discrete prefix risk; canonical NumPy argsort ties",
    "oracle_aurc": "mean prefix risk when all correct predictions precede errors",
}


def sha256(path: Path) -> str:
    """Hash bytes without loading a large archive / 分块校验文件。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def atomic_text(path: Path, content: str) -> None:
    """Commit only complete output / 完整写入后原子替换自身输出。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def run_key(spec: dict[str, Any]) -> str:
    values = [str(spec[name]) for name in IDENTITY]
    if any(not value or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in value)
           for value in values):
        raise ValueError("Run identity contains unsafe/empty characters")
    return "__".join(values)


def collect_specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Resolve locked runs or a reviewed manifest / 解析锁定矩阵或显式清单。"""
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
            specs = list(csv.DictReader(handle))
        for spec in specs:
            for name in (*IDENTITY, "metrics_path", "split_path"):
                if not spec.get(name):
                    raise ValueError(f"Manifest is missing {name}")
            for name in ("metrics_path", "split_path"):
                path = Path(spec[name])
                spec[name] = str(path if path.is_absolute() else args.manifest.parent / path)
            spec["seed"] = int(spec["seed"])
    else:
        if args.runs_root is None or args.project_root is None:
            raise ValueError("Provide --manifest or both --runs-root and --project-root")
        specs = []
        for target in args.targets:
            for ratio in args.ratios:
                for fold in HELPERS["TARGETS"][target]["folds"]:
                    if args.folds and fold not in args.folds:
                        continue
                    for seed in args.seeds:
                        for method in METHODS:
                            specs.append({
                                "protocol": "spatial", "target": target, "ratio": ratio,
                                "fold": fold, "seed": seed, "method": method,
                                "metrics_path": str(HELPERS["metrics_path"](
                                    args.runs_root, target, ratio, method, fold, seed)),
                                "split_path": str(HELPERS["split_path"](
                                    args.project_root, target, ratio, fold)),
                            })
        if args.include_matched_random and "estonia" in args.targets:
            random_helpers = runpy.run_path(str(RANDOM_HELPER_PATH))
            random_split_root = args.project_root / "artifacts/matched_random_controls_v1"
            for ratio in args.ratios:
                for fold in HELPERS["TARGETS"]["estonia"]["folds"]:
                    if args.folds and fold not in args.folds:
                        continue
                    for seed in args.seeds:
                        for method in ("ce", "inverse-sqrt"):
                            specs.append({
                                "protocol": "matched-random", "target": "estonia",
                                "ratio": ratio, "fold": fold, "seed": seed, "method": method,
                                "metrics_path": str(random_helpers["random_metrics_path"](
                                    args.runs_root, ratio, method, fold, seed)),
                                "split_path": str(random_helpers["split_path"](
                                    random_split_root, ratio, fold)),
                            })
    if not specs:
        raise ValueError("No selected runs")
    keys = [run_key(spec) for spec in specs]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate run identities")
    cells: dict[tuple, set[str]] = defaultdict(set)
    for spec in specs:
        if spec["protocol"] not in {"spatial", "matched-random"}:
            raise ValueError(f"Unknown protocol: {spec['protocol']}")
        cells[tuple(spec[name] for name in IDENTITY[:-1])].add(spec["method"])
    for cell, methods in cells.items():
        expected = set(METHODS if cell[0] == "spatial" else ("ce", "inverse-sqrt"))
        if methods != expected:
            raise ValueError(f"Incomplete method comparison {cell}: {sorted(methods)}")
    return specs


def attach_reference_hashes(specs: list[dict], runs_csv: Path, artifacts_csv: Path) -> None:
    """Attest spatial inputs against released inventories / 对照已有来源清单。"""
    def identity(row: dict) -> tuple:
        return (row["target"], row.get("ratio_token", row.get("ratio")), row["fold"],
                int(row["seed"]), row["method"])

    with runs_csv.open(encoding="utf-8-sig", newline="") as handle:
        run_rows = list(csv.DictReader(handle))
    with artifacts_csv.open(encoding="utf-8-sig", newline="") as handle:
        artifact_rows = list(csv.DictReader(handle))
    runs = {identity(row): row for row in run_rows}
    artifacts = {(identity(row), row["artifact_type"]): row for row in artifact_rows}
    if len(runs) != len(run_rows) or len(artifacts) != len(artifact_rows):
        raise ValueError("Duplicate reference inventory entries")
    for spec in specs:
        if spec["protocol"] != "spatial":
            continue
        key = identity(spec)
        for name in ("metrics", "split"):
            spec[f"{name}_sha256"] = runs[key][f"{name}_sha256"]
        for name in ("target_checkpoint", "validation_predictions", "test_predictions"):
            spec[f"{name}_sha256"] = artifacts[(key, name)]["sha256"]
        spec["source_checkpoint_reference_sha256"] = runs[key]["source_checkpoint_sha256"]


def read_predictions(path: Path, files: list[str], mapping: dict[int, int]) -> dict:
    """Verify identities, columns and targets / 核对预测对象及类别索引。"""
    with np.load(path, allow_pickle=False) as payload:
        for key in ("logits", "targets", "filenames"):
            if key not in payload.files:
                raise ValueError(f"{path}: missing {key}")
        logits, targets, filenames = (payload[key] for key in ("logits", "targets", "filenames"))
    if logits.shape != (len(files), len(mapping)) or len(files) == 0:
        raise ValueError(f"{path}: incorrect/empty logit shape {logits.shape}")
    if logits.dtype.kind != "f" or not np.isfinite(logits).all():
        raise ValueError(f"{path}: logits must be finite floating-point values")
    if targets.shape != (len(files),) or targets.dtype.kind not in "iu":
        raise ValueError(f"{path}: invalid target vector")
    if filenames.shape != (len(files),) or filenames.tolist() != files:
        raise ValueError(f"{path}: prediction filenames/order disagree with locked split")
    expected_targets = np.asarray([mapping[class_id(filename)] for filename in files])
    if not np.array_equal(targets, expected_targets):
        raise ValueError(f"{path}: targets disagree with locked filename class mapping")
    return {"logits": logits, "targets": targets}


def evaluate(logits: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Canonical scores plus exact finite-sample oracle / 原指标和离散最优排序。"""
    result = canonical_metrics.classification_metrics(logits, targets)
    error_count = int(np.count_nonzero(logits.argmax(axis=1) != targets))
    sample_count = len(targets)
    # 正确样本排前；finite-prefix oracle, not the continuous asymptotic formula.
    oracle = float(np.sum(np.arange(1, error_count + 1, dtype=np.float64)
                          / np.arange(sample_count - error_count + 1, sample_count + 1))
                   / sample_count)
    result["discrete_oracle_aurc"] = oracle
    result["excess_aurc"] = result["aurc"] - oracle
    return result


def select_on_validation(logits: np.ndarray, targets: np.ndarray,
                         counts: np.ndarray) -> tuple[dict, list[dict]]:
    """No test arguments by design / 此接口不接收测试集，避免测试集调参。"""
    candidates = []
    for strength in STRENGTHS:
        adjusted = (logits if strength == 0 else
                    canonical_metrics.apply_prior_adjustment(logits, counts, strength))
        temperature = canonical_metrics.fit_temperature(adjusted, targets)
        nll = canonical_metrics.classification_metrics(adjusted / temperature, targets)["nll"]
        candidates.append({"strength": strength, "temperature": temperature,
                           "validation_nll": nll})
    return min(candidates, key=lambda item: item["validation_nll"]), candidates


def assert_close(name: str, observed: float, expected: float, atol: float) -> float:
    if not math.isfinite(expected) or not math.isclose(observed, expected, rel_tol=0, abs_tol=atol):
        raise ValueError(f"Archived metric mismatch {name}: recomputed={observed}, archived={expected}")
    return observed - expected


def process_run(spec: dict[str, Any], output: Path, atol: float = 1e-6) -> tuple[dict, bool]:
    """Audit, select and evaluate one immutable run / 核验后离线处理单次运行。"""
    key = run_key(spec)
    metrics_path = Path(spec["metrics_path"])
    paths = {"metrics": metrics_path, "split": Path(spec["split_path"]),
             "validation_predictions": metrics_path.parent / "validation_predictions.npz",
             "test_predictions": metrics_path.parent / "test_predictions.npz"}
    checkpoint = metrics_path.parent / "target_best.pt"
    if checkpoint.is_file():
        paths["target_checkpoint"] = checkpoint
    provenance = {}
    for name, path in paths.items():
        digest = sha256(path)
        expected_hash = spec.get(f"{name}_sha256")
        if expected_hash and digest != expected_hash:
            raise ValueError(f"Recorded hash mismatch {name}: {path}")
        provenance[name] = {"path": str(path.resolve()), "sha256": digest,
                            "bytes": path.stat().st_size}
    sources = {"driver": Path(__file__), "metrics": Path(canonical_metrics.__file__),
               "spatial_resolver": HELPER_PATH, "random_resolver": RANDOM_HELPER_PATH}
    fingerprint_content = {
        "identity": {name: spec[name] for name in IDENTITY}, "protocol": PROTOCOL,
        "inputs": provenance, "code": {name: sha256(path) for name, path in sources.items()},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "archive_metric_absolute_tolerance": atol,
        "reference_hashes": {name: value for name, value in spec.items() if name.endswith("sha256")},
    }
    fingerprint = hashlib.sha256(canonical_json(fingerprint_content).encode()).hexdigest()
    destination = output / "runs" / f"{key}.json"
    if destination.exists():
        cached = json.loads(destination.read_text(encoding="utf-8"))
        if cached.get("fingerprint") != fingerprint or cached.get("status") != "verified":
            raise ValueError(f"Stale/unverified cache; use a new output directory: {destination}")
        recorded_digest = cached.pop("result_sha256", None)
        actual_digest = hashlib.sha256(canonical_json(cached).encode()).hexdigest()
        if recorded_digest != actual_digest:
            raise ValueError(f"Corrupt result cache: {destination}")
        cached["result_sha256"] = recorded_digest
        return cached, True
    original = json.loads(metrics_path.read_text(encoding="utf-8"))
    split = load_split(paths["split"])
    split_audit = audit_split(split)
    if any(split_audit["file_overlap"].values()):
        raise ValueError("Split members overlap")
    if not HELPERS["method_configuration_ok"](spec["method"], original):
        raise ValueError("Archived objective configuration does not match run identity")
    if not HELPERS["class_configuration_ok"](original, split):
        raise ValueError("Archived class mapping/counts disagree with TRAIN split")
    if int(original["seed"]) != int(spec["seed"]):
        raise ValueError("Archived optimization seed disagrees with manifest")
    if original.get("prior_adjustment", "none") != "none":
        raise ValueError("Expected original runs without prior adjustment")
    counts = np.asarray(original["target_class_counts"], dtype=np.float64)
    if not np.isfinite(counts).all() or np.any(counts <= 0) or np.any(counts != counts.astype(int)):
        raise ValueError("Invalid training class counts")
    mapping = {int(code): int(index) for code, index in original["target_class_mapping"].items()}
    for member in ("train", "val", "test"):
        if original[f"target_{member}_samples"] != len(split[member]):
            raise ValueError(f"Archived {member} sample count disagrees with split")
    validation = read_predictions(paths["validation_predictions"], split["val"], mapping)
    test = read_predictions(paths["test_predictions"], split["test"], mapping)
    selected, candidates = select_on_validation(validation["logits"], validation["targets"], counts)
    original_temperature = candidates[0]["temperature"]
    assert_close("temperature", original_temperature, float(original["temperature"]), 1e-12)
    original_raw = evaluate(test["logits"], test["targets"])
    original_calibrated = evaluate(test["logits"] / original_temperature, test["targets"])
    metric_deltas = {}
    for variant, scores in (("test_uncalibrated", original_raw),
                            ("test_calibrated", original_calibrated)):
        for metric in METRICS:
            metric_deltas[f"{variant}.{metric}"] = assert_close(
                f"{variant}.{metric}", scores[metric], float(original[variant][metric]), atol)
    strength = selected["strength"]
    adjusted = (test["logits"] if strength == 0 else
                canonical_metrics.apply_prior_adjustment(test["logits"], counts, strength))
    variants = {"original_uncalibrated": original_raw,
                "lambda0_calibrated": original_calibrated,
                "selected_uncalibrated": evaluate(adjusted, test["targets"]),
                "selected_calibrated": evaluate(adjusted / selected["temperature"], test["targets"])}
    result = {
        **{name: spec[name] for name in IDENTITY}, "status": "verified",
        "fingerprint": fingerprint, "provenance": fingerprint_content,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint_recorded_path": original.get("source_checkpoint"),
        "checkpoint_available": checkpoint.is_file(),
        "checkpoint_audit": {
            "status": ("verified_against_reference" if spec.get("target_checkpoint_sha256")
                       else "hash_recorded_without_reference") if checkpoint.is_file()
                       else "not_available_not_reverified",
            "expected_sha256": spec.get("target_checkpoint_sha256"),
            "required_for_offline_logits_analysis": False,
        },
        "counts": {member: len(split[member]) for member in ("train", "val", "test")},
        "training_class_counts": counts.astype(int).tolist(),
        "validation_class_counts": np.bincount(validation["targets"], minlength=len(mapping)).tolist(),
        "validation_logit_dtype": str(validation["logits"].dtype),
        "test_logit_dtype": str(test["logits"].dtype),
        "class_mapping": original["target_class_mapping"],
        "selected": selected, "validation_candidates": candidates,
        "original_temperature": original_temperature,
        "original_metric_recomputation_deltas": metric_deltas,
        "split_audit": split_audit, "variants": variants,
    }
    result["result_sha256"] = hashlib.sha256(canonical_json(result).encode()).hexdigest()
    atomic_text(destination, json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return result, False


def write_collection(output: Path, specs: list[dict], results: list[dict], failures: list[dict]) -> None:
    """Export paired rows with explicit completeness / 输出并显式标记完整性。"""
    stream = io.StringIO(newline="")
    fields = (*IDENTITY, "variant", "selected_lambda", "selected_temperature",
              "original_temperature", "train_samples", "validation_samples", "test_samples",
              *REPORTED_METRICS, "fingerprint")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for result in results:
        for variant, scores in result["variants"].items():
            row = {name: result[name] for name in IDENTITY}
            row.update(variant=variant, selected_lambda=result["selected"]["strength"],
                       selected_temperature=result["selected"]["temperature"],
                       original_temperature=result["original_temperature"],
                       train_samples=result["counts"]["train"],
                       validation_samples=result["counts"]["val"],
                       test_samples=result["counts"]["test"], fingerprint=result["fingerprint"])
            row.update(scores)
            writer.writerow(row)
    atomic_text(output / "run_metrics.csv", stream.getvalue())
    audit = {"status": "complete" if not failures and len(results) == len(specs) else "INCOMPLETE",
             "protocol": PROTOCOL, "requested_runs": len(specs), "verified_runs": len(results),
             "failed_runs": failures, "selected_strength_counts": dict(Counter(
                 str(result["selected"]["strength"]) for result in results)),
             "scope": [run_key(spec) for spec in specs],
             "full_original_matrix_claim": "Only requested scope is certified; inspect scope/counts.",
             "run_csv_sha256": sha256(output / "run_metrics.csv")}
    atomic_text(output / "audit.json", json.dumps(audit, indent=2, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=list(HELPERS["TARGETS"]),
                        default=list(HELPERS["TARGETS"]))
    parser.add_argument("--ratios", nargs="+", choices=list(HELPERS["RATIOS"]),
                        default=list(HELPERS["RATIOS"]))
    parser.add_argument("--folds", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2], default=[0, 1, 2])
    parser.add_argument("--include-matched-random", action="store_true")
    parser.add_argument("--reference-runs-csv", type=Path)
    parser.add_argument("--reference-artifacts-csv", type=Path)
    parser.add_argument("--archive-atol", type=float, default=1e-6)
    args = parser.parse_args()
    if not math.isfinite(args.archive_atol) or args.archive_atol < 0 or args.archive_atol > 1e-5:
        parser.error("--archive-atol must be within [0, 1e-5]")
    if args.manifest and (args.runs_root or args.project_root or args.include_matched_random):
        parser.error("Manifest mode cannot be mixed with canonical root arguments")
    if bool(args.reference_runs_csv) != bool(args.reference_artifacts_csv):
        parser.error("Provide both reference CSVs together")
    specs = collect_specs(args)
    if args.reference_runs_csv:
        attach_reference_hashes(specs, args.reference_runs_csv, args.reference_artifacts_csv)
    results, failures = [], []
    for index, spec in enumerate(specs, start=1):
        key = run_key(spec)
        try:
            result, resumed = process_run(spec, args.output, args.archive_atol)
            results.append(result)
            print(f"[{index}/{len(specs)}] {'cached' if resumed else 'verified'} {key}", flush=True)
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
            failures.append({"run": key, "error": str(error)})
            print(f"[{index}/{len(specs)}] FAILED {key}: {error}", flush=True)
    write_collection(args.output, specs, results, failures)
    print(f"verified={len(results)} failed={len(failures)} output={args.output}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
