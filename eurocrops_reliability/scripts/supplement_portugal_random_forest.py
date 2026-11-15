"""Locked Portugal 1% random-forest control / 固定协议的轻量影像对照.

This script performs no hyperparameter search. It uses only the train, val and
test members of the existing five 1% manifests, preserves their filename order,
and fits the canonical temperature grid to validation labels only. The 49 fixed
features contain the mean, population standard deviation, minimum and maximum
of each of the 12 retained bands, followed by the observed sequence length.
Original NPZ sequences are unpadded; zero reflectances are valid observations.
Nonfinite values, empty sequences and unknown masks fail rather than being
silently imputed. Audit mode validates every input and builds features without
training. Synthetic smoke mode never reads the scientific test data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from eurocrops_reliability import metrics, prediction_analysis, schema, splits


FOLDS = ("PT11D", "PT11E", "PT16B", "PT170", "PT185")
SEEDS = (0, 1, 2)
MEMBERS = ("train", "val", "test")
PROBABILITY_FLOOR = 1e-12
RF_PARAMETERS = {
    "n_estimators": 500, "criterion": "gini", "max_depth": None,
    "min_samples_split": 2, "min_samples_leaf": 1,
    "min_weight_fraction_leaf": 0.0, "max_features": "sqrt",
    "max_leaf_nodes": None, "min_impurity_decrease": 0.0,
    "bootstrap": True, "oob_score": False, "n_jobs": 4,
    "verbose": 0, "warm_start": False, "class_weight": None,
    "ccp_alpha": 0.0, "max_samples": None,
}
FEATURE_NAMES = [
    f"B{band}_{stat}" for stat in ("mean", "std", "min", "max")
    for band in schema.KEPT_S2_BANDS
] + ["observation_count"]


def canonical_json(value: object) -> bytes:
    """Stable JSON encoding / 稳定编码以核对协议与输入."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def object_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    """Atomically finish an artifact / 原子写入防止中断造成假完成."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def temporal_features(data: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Summarize true observed rows / 仅汇总原始序列，不将零值当填充."""
    data = np.asarray(data, dtype=np.float32)
    dates = np.asarray(dates)
    if data.ndim != 2 or data.shape[1] != len(schema.S2_BANDS) or not len(data):
        raise ValueError(f"Expected nonempty N x 13 data, got {data.shape}")
    if dates.ndim != 1 or len(dates) != len(data):
        raise ValueError("Data/date length mismatch or multidimensional dates")
    if not np.issubdtype(dates.dtype, np.datetime64) or np.isnat(dates).any():
        raise ValueError("Expected nonmissing NumPy datetime64 observation dates")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite reflectance; missing-data semantics need investigation")
    retained = data[:, schema.KEEP_BAND_INDICES] * np.float32(1e-4)
    retained = retained.astype(np.float64)
    result = np.concatenate([
        retained.mean(axis=0), retained.std(axis=0, ddof=0),
        retained.min(axis=0), retained.max(axis=0), [float(len(data))],
    ])
    if result.shape != (49,) or not np.isfinite(result).all():
        raise ValueError("Invalid temporal features")
    return result


def load_protocol(split_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify exact fold memberships / 检查文件与地理互斥，不另行抽样."""
    manifest_path = split_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    class_ids = list(map(int, manifest["eligible_classes"]))
    if class_ids != sorted(set(class_ids)) or len(class_ids) != 10:
        raise ValueError("Expected the locked, sorted ten-class mapping")
    if sorted(manifest["regions"]) != sorted(FOLDS):
        raise ValueError("Expected the five locked Portugal regions")
    protocol: dict[str, Any] = {
        "classes": class_ids, "folds": list(FOLDS), "seeds": list(SEEDS),
        "ratio": 0.01, "manifest_sha256": file_hash(manifest_path),
        "splits": {}, "counts": {},
    }
    loaded: dict[str, Any] = {}
    test_sets: list[set[str]] = []
    universes: list[set[str]] = []
    for fold in FOLDS:
        path = split_root / f"fold-{fold}" / "ratio-0.01.json"
        split = splits.load_split(path)
        if set(split) != {"train", "val", "test", "unlabeled", "val_unlabeled"}:
            raise ValueError(f"Unexpected split fields: {path}")
        all_files = splits.flatten_unique(split)
        if any(Path(name).name != name or "\\" in name or "/" in name
               or not name.endswith(".npz") for name in all_files):
            raise ValueError("Only plain NPZ basenames are permitted")
        if {splits.class_id(name) for name in all_files} != set(class_ids):
            raise ValueError(f"Split class mapping differs from manifest: {fold}")
        if any(not split[member] for member in MEMBERS):
            raise ValueError(f"Empty train, val or test member: {fold}")
        region_sets = {member: {splits.nuts3_region(name) for name in split[member]}
                       for member in MEMBERS}
        expected_val = FOLDS[(FOLDS.index(fold) + 1) % len(FOLDS)]
        if (region_sets["test"] != {fold} or region_sets["val"] != {expected_val}
                or region_sets["train"] != set(FOLDS) - {fold, expected_val}):
            raise ValueError(f"Unexpected spatial allocation: {fold}: {region_sets}")
        for member in ("unlabeled", "val_unlabeled"):
            allowed = region_sets["train" if member == "unlabeled" else "val"]
            if not {splits.nuts3_region(name) for name in split[member]} <= allowed:
                raise ValueError(f"Unlabeled region mismatch: {fold}/{member}")
        loaded[fold] = split
        test_sets.append(set(split["test"]))
        universes.append(set(all_files))
        protocol["splits"][fold] = {"path": str(path.resolve()), "sha256": file_hash(path)}
        protocol["counts"][fold] = {member: len(split[member]) for member in MEMBERS}
    if any(universe != universes[0] for universe in universes[1:]):
        raise ValueError("Fold universes differ")
    if sum(map(len, test_sets)) != len(set.union(*test_sets)):
        raise ValueError("Test regions overlap across folds")
    if set.union(*test_sets) != universes[0]:
        raise ValueError("Test folds do not partition the locked universe")
    return protocol, loaded


def build_features(data_root: Path, filenames: list[str], output: Path) -> tuple[np.ndarray, str]:
    """Build and hash features from original bytes / 逐文件校验并生成特征."""
    source_rows = []
    vectors = []
    for index, filename in enumerate(filenames):
        path = data_root / filename
        blob = path.read_bytes()
        with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
            unknown_masks = [key for key in archive.files if "mask" in key.lower()]
            if unknown_masks:
                raise ValueError(f"Unrecognized observation mask in {filename}: {unknown_masks}")
            vectors.append(temporal_features(archive["data"], archive["dates"]))
        source_rows.append({"filename": filename, "sha256": hashlib.sha256(blob).hexdigest(),
                            "bytes": len(blob)})
        if (index + 1) % 2000 == 0:
            print(f"[FEATURES] {index + 1}/{len(filenames)}", flush=True)
    features = np.stack(vectors)
    source_digest = object_hash(source_rows)
    feature_digest = hashlib.sha256(features.tobytes()).hexdigest()
    input_record = {"input_sha256": source_digest, "features_array_sha256": feature_digest,
                    "feature_names": FEATURE_NAMES, "sources": source_rows}
    record_path = output / "feature_inputs.json"
    cache_path = output / "features.npz"
    if record_path.exists():
        previous = json.loads(record_path.read_text(encoding="utf-8"))
        if previous != input_record:
            raise ValueError("Feature inputs changed; use a new output directory")
    else:
        write_json(record_path, input_record)
    # Rebuild in memory even on resume: independently verify current source bytes.
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if (not np.array_equal(cached["features"], features)
                    or cached["filenames"].tolist() != filenames):
                raise ValueError("Feature cache mismatch; do not reuse this output")
    else:
        save_npz(cache_path, features=features, filenames=np.asarray(filenames),
                 feature_names=np.asarray(FEATURE_NAMES))
    return features, source_digest


def full_probabilities(model: RandomForestClassifier, features: np.ndarray,
                       num_classes: int) -> np.ndarray:
    """Keep the full class vector / 训练缺类时仍保留全部类别列."""
    observed = np.asarray(model.classes_)
    if (not np.issubdtype(observed.dtype, np.integer) or (observed < 0).any()
            or (observed >= num_classes).any() or len(set(observed)) != len(observed)):
        raise ValueError("Forest classes do not index the manifest mapping")
    probabilities = np.zeros((len(features), num_classes), dtype=np.float64)
    probabilities[:, observed] = model.predict_proba(features)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Invalid forest probabilities")
    return probabilities


def probability_logits(probabilities: np.ndarray) -> np.ndarray:
    """Fixed zero-probability convention / 固定概率下限用于共享温标接口."""
    return np.log(np.clip(probabilities, PROBABILITY_FLOOR, 1.0))


def evaluate(logits: np.ndarray, targets: np.ndarray, class_ids: list[int]) -> dict[str, Any]:
    probabilities = metrics.softmax(logits)
    per_class = prediction_analysis.per_class_statistics(logits, targets, len(class_ids))
    # Match the aggregate canonical NLL floor, including after temperature scaling.
    sample_nll = -np.log(np.clip(probabilities[np.arange(len(targets)), targets],
                                  PROBABILITY_FLOOR, 1.0))
    rows = []
    for index, label in enumerate(class_ids):
        row = {key: values[index].item() for key, values in per_class.items()}
        row["nll"] = float(sample_nll[targets == index].mean()) if row["support"] else None
        row.update({"class_id": label, "class_index": index})
        rows.append(row)
    confidence = probabilities.max(axis=1)
    return {
        **metrics.classification_metrics(logits, targets), "per_class": rows,
        "confusion_counts": prediction_analysis.confusion_counts(
            logits, targets, len(class_ids)).tolist(),
        "selective_diagnostics": prediction_analysis.risk_coverage_statistics(logits, targets),
        "repeated_confidence_count": int(len(confidence) - len(np.unique(confidence))),
    }


def run_one(fold: str, seed: int, split: dict[str, list[str]], class_ids: list[int],
            feature_by_name: dict[str, np.ndarray], output: Path,
            experiment_hash: str, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fit once; tune T on validation only / 单次拟合，仅验证标签决定温度."""
    run_dir = output / f"fold-{fold}" / f"seed-{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    params = dict(RF_PARAMETERS if parameters is None else parameters)
    signature = object_hash({"experiment": experiment_hash, "fold": fold, "seed": seed,
                             "parameters": params, "split": split, "classes": class_ids})
    if result_path.exists():
        record = json.loads(result_path.read_text(encoding="utf-8"))
        if record.get("run_signature") != signature or record.get("status") != "complete":
            raise ValueError(f"Completed run has different configuration: {run_dir}")
        for name, expected in record["artifact_sha256"].items():
            if file_hash(run_dir / name) != expected:
                raise ValueError(f"Completed artifact changed: {run_dir / name}")
        print(f"[RESUME] {fold} seed={seed}", flush=True)
        return record
    index_by_class = {label: index for index, label in enumerate(class_ids)}
    x = {member: np.stack([feature_by_name[name] for name in split[member]])
         for member in MEMBERS}
    y = {member: np.asarray([index_by_class[splits.class_id(name)] for name in split[member]],
                            dtype=np.int64) for member in MEMBERS}
    model = RandomForestClassifier(**params, random_state=seed)
    model.fit(x["train"], y["train"])
    validation_probabilities = full_probabilities(model, x["val"], len(class_ids))
    validation_logits = probability_logits(validation_probabilities)
    temperature = metrics.fit_temperature(validation_logits, y["val"])
    test_probabilities = full_probabilities(model, x["test"], len(class_ids))
    test_logits = probability_logits(test_probabilities)
    for member, probabilities, logits in (
        ("val", validation_probabilities, validation_logits),
        ("test", test_probabilities, test_logits),
    ):
        save_npz(run_dir / f"{member}_predictions.npz", probabilities_raw=probabilities,
                 logits=logits, targets=y[member], filenames=np.asarray(split[member]),
                 class_ids=np.asarray(class_ids, dtype=np.int64),
                 temperature=np.asarray(temperature))
    model_path = run_dir / "forest.joblib"
    temporary = model_path.with_suffix(".joblib.tmp")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(model_path)
    artifacts = ("forest.joblib", "val_predictions.npz", "test_predictions.npz")
    record = {
        "status": "complete", "run_signature": signature, "experiment_sha256": experiment_hash,
        "fold": fold, "seed": seed, "method": "temporal_statistics_random_forest",
        "ratio": 0.01, "temperature": temperature, "class_ids": class_ids,
        "counts": {member: len(split[member]) for member in MEMBERS},
        "train_class_counts": np.bincount(y["train"], minlength=len(class_ids)).tolist(),
        "forest_parameters": model.get_params(),
        "uncalibrated": evaluate(test_logits, y["test"], class_ids),
        "calibrated": evaluate(test_logits / temperature, y["test"], class_ids),
        "validation_uncalibrated": metrics.classification_metrics(validation_logits, y["val"]),
        "validation_calibrated": metrics.classification_metrics(
            validation_logits / temperature, y["val"]),
        "artifact_sha256": {name: file_hash(run_dir / name) for name in artifacts},
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(result_path, record)
    print(f"[DONE] {fold} seed={seed} T={temperature:.6g}", flush=True)
    return record


def frozen_config(protocol: dict[str, Any], data_root: Path) -> dict[str, Any]:
    code_files = [Path(__file__), Path(metrics.__file__), Path(schema.__file__),
                  Path(splits.__file__), Path(prediction_analysis.__file__)]
    return {
        "protocol": protocol, "data_root": str(data_root.resolve()),
        "forest_parameters": RF_PARAMETERS, "feature_names": FEATURE_NAMES,
        "reflectance_scale": 1e-4, "feature_std_ddof": 0,
        "retained_bands": list(schema.KEPT_S2_BANDS), "preprocessing_fit": "none",
        "missing_data": "No padding in NPZ; preserve zero; reject nonfinite or empty data",
        "probability_floor": PROBABILITY_FLOOR,
        "temperature": {"selection": "validation NLL only", "grid": "geomspace(0.05,10,400)"},
        "model_selection": "none; all 500 trees retained; no hyperparameter search",
        "aurc_tie_policy": "canonical metrics.py np.argsort(-confidence), default kind",
        "selective_tie_policy": "prediction_analysis.py stable sort in split filename order",
        "selective_thresholds": "test-set descriptive prefixes only, not deployment guarantees",
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "sklearn": sklearn.__version__, "joblib": joblib.__version__},
        "code_sha256": {path.name: file_hash(path) for path in code_files},
    }


def run(data_root: Path, split_root: Path, output: Path, audit_only: bool = False) -> dict[str, Any]:
    protocol, loaded = load_protocol(split_root)
    configuration = frozen_config(protocol, data_root)
    output.mkdir(parents=True, exist_ok=True)
    configuration_path = output / "rf_protocol.json"
    if configuration_path.exists():
        if json.loads(configuration_path.read_text(encoding="utf-8")) != configuration:
            raise ValueError("Frozen protocol changed; choose a new output directory")
    else:
        write_json(configuration_path, configuration)
    files = sorted({name for split in loaded.values() for member in MEMBERS
                    for name in split[member]})
    features, inputs_hash = build_features(data_root, files, output)
    experiment_hash = object_hash({"configuration": configuration, "input_sha256": inputs_hash})
    audit = {"status": "input_audit_passed", "samples": len(files), "features": features.shape[1],
             "planned_fits": len(FOLDS) * len(SEEDS), "experiment_sha256": experiment_hash,
             "input_sha256": inputs_hash, "counts": protocol["counts"]}
    write_json(output / "input_audit.json", audit)
    if audit_only:
        print(json.dumps(audit, ensure_ascii=False), flush=True)
        return audit
    feature_by_name = dict(zip(files, features))
    rows = [run_one(fold, seed, loaded[fold], protocol["classes"], feature_by_name,
                    output, experiment_hash) for fold in FOLDS for seed in SEEDS]
    metric_keys = ("accuracy", "macro_f1", "nll", "brier", "ece", "aurc")
    summary = {
        "status": "complete", "experiment_sha256": experiment_hash, "completed_fits": len(rows),
        "aggregation": "Equal weight over five folds and three forest seeds; descriptive only",
        "means": {mode: {key: float(np.mean([row[mode][key] for row in rows]))
                         for key in metric_keys} for mode in ("uncalibrated", "calibrated")},
        "runs": [{"fold": row["fold"], "seed": row["seed"], "temperature": row["temperature"],
                  "result": f"fold-{row['fold']}/seed-{row['seed']}/result.json",
                  "result_sha256": file_hash(output / f"fold-{row['fold']}" /
                                             f"seed-{row['seed']}" / "result.json")}
                 for row in rows],
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"},
                     ensure_ascii=False), flush=True)
    return summary


def smoke() -> None:
    """Synthetic-only executable check / 仅合成数据冒烟，不产生论文结果."""
    rng = np.random.default_rng(123)
    split = {member: [f"{region}_{i}_{100 + i % 3}.npz" for i in range(count)]
             for member, region, count in (("train", "A", 18), ("val", "B", 6),
                                            ("test", "C", 9))}
    features = {name: rng.normal(size=49) for values in split.values() for name in values}
    with tempfile.TemporaryDirectory(prefix="rf_synthetic_smoke_") as temporary:
        parameters = {**RF_PARAMETERS, "n_estimators": 10, "n_jobs": 1}
        run_one("synthetic", 0, split, [100, 101, 102], features,
                Path(temporary), "synthetic-only", parameters)
        run_one("synthetic", 0, split, [100, 101, 102], features,
                Path(temporary), "synthetic-only", parameters)
    print("[SMOKE PASSED] Synthetic fit, validation calibration, artifacts and resume only.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return
    if any(value is None for value in (args.data_root, args.split_root, args.output_dir)):
        parser.error("--data-root, --split-root and --output-dir are required without --smoke")
    run(args.data_root, args.split_root, args.output_dir, args.audit_only)


if __name__ == "__main__":
    main()
