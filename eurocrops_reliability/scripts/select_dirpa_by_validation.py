"""Select one DirPA configuration without consulting test-set metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-runs", type=int, default=6)
    args = parser.parse_args()

    candidates: list[dict[str, object]] = []
    for path in sorted(args.root.glob("ce-dirpa-*/spatial-*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if not metrics.get("dirpa_enabled"):
            raise ValueError(f"DirPA is not enabled in {path}")
        history = metrics.get("target_history")
        if not isinstance(history, list) or not history:
            raise ValueError(f"Missing target validation history in {path}")
        best = min(
            history,
            key=lambda row: (
                -float(row["macro_f1"]),
                float(row["nll"]),
                int(row["epoch"]),
            ),
        )
        candidates.append(
            {
                "configuration": path.parent.parent.name,
                "run": path.parent.name,
                "dirpa_alpha": float(metrics["dirpa_alpha"]),
                "dirpa_tau": float(metrics["dirpa_tau"]),
                "best_validation_epoch": int(best["epoch"]),
                "best_validation_macro_f1": float(best["macro_f1"]),
                "validation_nll_at_selected_epoch": float(best["nll"]),
            }
        )

    if len(candidates) != args.expected_runs:
        raise ValueError(
            f"Expected {args.expected_runs} completed runs, found {len(candidates)}"
        )
    selected = min(
        candidates,
        key=lambda row: (
            -float(row["best_validation_macro_f1"]),
            float(row["validation_nll_at_selected_epoch"]),
            str(row["configuration"]),
        ),
    )
    result = {
        "selection_basis": (
            "maximum validation macro-F1; ties broken by validation NLL, "
            "then configuration name; test metrics were not read"
        ),
        "selected": selected,
        "candidates": candidates,
    }
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
