"""Summarize paired five-fold, three-seed EuroCrops stability runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


FOLDS = ("EE001", "EE008", "EE00A", "EE004", "EE009")
SEEDS = (0, 1, 2)


def metrics_path(runs_root: Path, loss: str, fold: str, seed: int) -> Path:
    stem = f"spatial-{fold}-r001-seed{seed}"
    if fold == "EE001" and seed == 0:
        if loss == "cross_entropy":
            return runs_root / "baseline" / stem / "metrics.json"
        return runs_root / "improved" / "inverse-sqrt" / stem / "metrics.json"
    label = loss.replace("_", "-")
    return runs_root / "stability-1pct" / label / stem / "metrics.json"


def bootstrap_mean_ci(values: np.ndarray, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
    return np.quantile(means, (0.025, 0.975)).tolist()


def summarize(runs_root: Path) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            for loss in ("cross_entropy", "inverse_sqrt"):
                path = metrics_path(runs_root, loss, fold, seed)
                metrics = json.loads(path.read_text(encoding="utf-8"))
                test = metrics["test_calibrated"]
                uncalibrated = metrics["test_uncalibrated"]
                history = metrics["target_history"]
                best = max(history, key=lambda item: item["macro_f1"])
                rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "loss": loss,
                        "accuracy": test["accuracy"],
                        "macro_f1": test["macro_f1"],
                        "ece": test["ece"],
                        "uncalibrated_ece": uncalibrated["ece"],
                        "nll": test["nll"],
                        "aurc": test["aurc"],
                        "best_epoch": int(best["epoch"]),
                        "path": str(path),
                    }
                )

    grouped: dict[str, dict[str, float]] = {}
    for loss in ("cross_entropy", "inverse_sqrt"):
        selected = [row for row in rows if row["loss"] == loss]
        grouped[loss] = {}
        for metric in ("accuracy", "macro_f1", "ece", "nll", "aurc", "best_epoch"):
            values = np.asarray([row[metric] for row in selected], dtype=float)
            grouped[loss][f"{metric}_mean"] = float(values.mean())
            grouped[loss][f"{metric}_std"] = float(values.std(ddof=1))

    paired_differences = []
    paired_rows = []
    per_fold: dict[str, dict[str, dict[str, float]]] = {}
    for fold in FOLDS:
        per_fold[fold] = {}
        for loss in ("cross_entropy", "inverse_sqrt"):
            selected = [
                row for row in rows if row["fold"] == fold and row["loss"] == loss
            ]
            per_fold[fold][loss] = {
                "macro_f1_mean": float(np.mean([row["macro_f1"] for row in selected])),
                "macro_f1_std": float(np.std([row["macro_f1"] for row in selected], ddof=1)),
            }
        for seed in SEEDS:
            pair = {
                row["loss"]: row
                for row in rows
                if row["fold"] == fold and row["seed"] == seed
            }
            difference = (
                pair["inverse_sqrt"]["macro_f1"]
                - pair["cross_entropy"]["macro_f1"]
            )
            paired_differences.append(difference)
            paired_rows.append(
                {
                    "fold": fold,
                    "seed": seed,
                    "cross_entropy_macro_f1": pair["cross_entropy"]["macro_f1"],
                    "inverse_sqrt_macro_f1": pair["inverse_sqrt"]["macro_f1"],
                    "cross_entropy_best_epoch": pair["cross_entropy"]["best_epoch"],
                    "inverse_sqrt_best_epoch": pair["inverse_sqrt"]["best_epoch"],
                    "difference": difference,
                }
            )

    differences = np.asarray(paired_differences, dtype=float)
    statistic, p_value = wilcoxon(differences, alternative="two-sided")
    paired = {
        "macro_f1_difference_mean": float(differences.mean()),
        "macro_f1_difference_std": float(differences.std(ddof=1)),
        "macro_f1_difference_95ci": bootstrap_mean_ci(differences),
        "improved_pairs": int((differences > 0).sum()),
        "total_pairs": len(differences),
        "wilcoxon_statistic": float(statistic),
        "wilcoxon_p_two_sided": float(p_value),
        "pairs": paired_rows,
    }
    return {"overall": grouped, "paired": paired, "per_fold": per_fold, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    result = summarize(args.runs_root)
    if args.summary_only:
        result.pop("rows")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
