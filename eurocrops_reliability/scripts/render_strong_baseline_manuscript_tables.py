"""Render audited strong-baseline results into manuscript-ready tables and claims."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any


EXPORTER_PATH = Path(__file__).with_name("export_manuscript_source_data.py")
SPEC = importlib.util.spec_from_file_location("strong_source_exporter", EXPORTER_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover
    raise RuntimeError(f"cannot load {EXPORTER_PATH}")
EXPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORTER)

METHOD_LABELS = {
    "ce": "CE",
    "inverse-sqrt": "Inverse-sqrt",
    "balanced-softmax": "Balanced Softmax",
    "effective-number": "Effective number",
    "focal": "Focal loss",
    "dirpa": "DirPA",
}
METRIC_LABELS = {
    "macro_f1": "Macro-F1",
    "accuracy": "Accuracy",
    "ece": "ECE",
    "nll": "NLL",
    "aurc": "AURC",
    "brier": "Brier score",
    "uncalibrated_ece": "Uncalibrated ECE",
    "uncalibrated_nll": "Uncalibrated NLL",
    "uncalibrated_aurc": "Uncalibrated AURC",
    "uncalibrated_brier": "Uncalibrated Brier score",
}
HIGHER_IS_BETTER = {"macro_f1", "accuracy"}


def fmt(value: float) -> str:
    return f"{float(value):.4f}"


def evidence_status(metric: str, lower: float, upper: float) -> str:
    if metric in HIGHER_IS_BETTER:
        if lower > 0:
            return "improved"
        if upper < 0:
            return "worsened"
    else:
        if upper < 0:
            return "improved"
        if lower > 0:
            return "worsened"
    return "uncertain"


def build_claims(payload: dict[str, Any]) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    for comparison in payload["paired_vs_ce"]:
        for metric in EXPORTER.PRIMARY_METRICS:
            result = comparison[metric]
            lower, upper = result["hierarchical_bootstrap_95_ci"]
            claims.append(
                {
                    "target": comparison["target"],
                    "budget_percent": EXPORTER.budget_percent(comparison["ratio"]),
                    "ratio_token": comparison["ratio"],
                    "candidate": comparison["candidate"],
                    "baseline": "ce",
                    "metric": metric,
                    "mean_delta_candidate_minus_ce": result["mean_delta"],
                    "hierarchical_ci95_lower": lower,
                    "hierarchical_ci95_upper": upper,
                    "better_pairs": result["better_pairs"],
                    "n_pairs": comparison["n_pairs"],
                    "evidence_status": evidence_status(metric, lower, upper),
                }
            )
    return claims


def main_table(payload: dict[str, Any]) -> str:
    grouped = {
        (row["target"], row["ratio"], row["method"]): row
        for row in payload["grouped"]
    }
    paired = {
        (row["target"], row["ratio"], row["candidate"]): row
        for row in payload["paired_vs_ce"]
    }
    ranks = {
        (row["target"], row["ratio"], row["method"]): row
        for row in payload["rankings"]
        if "method" in row
    }
    lines = [
        "# Final six-method macro-F1 comparison",
        "",
        "Values are mean ± standard deviation across five geographic folds and three seeds. Differences and 95% intervals are candidate minus CE; intervals use the fold-first hierarchical bootstrap.",
        "",
        "| Target | Budget | Method | Macro-F1 | Δ vs CE (95% CI) | Mean rank | Cell wins |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for target in EXPORTER.TARGET_FOLDS:
        for ratio in EXPORTER.RATIOS:
            for method in EXPORTER.METHODS:
                group = grouped[(target, ratio, method)]
                rank = ranks[(target, ratio, method)]
                if method == "ce":
                    delta = "reference"
                else:
                    effect = paired[(target, ratio, method)]["macro_f1"]
                    lower, upper = effect["hierarchical_bootstrap_95_ci"]
                    delta = (
                        f"{fmt(effect['mean_delta'])} "
                        f"({fmt(lower)} to {fmt(upper)})"
                    )
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            target.capitalize(),
                            f"{EXPORTER.budget_percent(ratio)}%",
                            METHOD_LABELS[method],
                            f"{fmt(group['macro_f1']['mean'])} ± {fmt(group['macro_f1']['sd'])}",
                            delta,
                            fmt(rank["macro_f1_mean_rank"]),
                            str(rank["macro_f1_cell_wins"]),
                        ]
                    )
                    + " |"
                )
    lines.append("")
    return "\n".join(lines)


def all_metrics_table(payload: dict[str, Any]) -> str:
    lines = [
        "# Final six-method group summaries",
        "",
        "All values are mean ± standard deviation across 15 geographic-fold–seed runs.",
        "",
        "| Target | Budget | Method | Macro-F1 | Accuracy | ECE | NLL | AURC | Brier |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["grouped"]:
        values = [
            f"{fmt(row[metric]['mean'])} ± {fmt(row[metric]['sd'])}"
            for metric in EXPORTER.PRIMARY_METRICS
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["target"]).capitalize(),
                    f"{EXPORTER.budget_percent(row['ratio'])}%",
                    METHOD_LABELS[row["method"]],
                    *values,
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def robust_effects_table(claims: list[dict[str, Any]]) -> str:
    lines = [
        "# Hierarchical-bootstrap effects versus CE",
        "",
        "`Improved` and `worsened` require the entire fold-first hierarchical 95% interval to favour or oppose the candidate, respectively. `Uncertain` means the interval includes zero.",
        "",
        "| Target | Budget | Candidate | Metric | Δ candidate−CE (95% CI) | Better pairs | Status |",
        "|---|---:|---|---|---:|---:|---|",
    ]
    for claim in claims:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(claim["target"]).capitalize(),
                    f"{claim['budget_percent']}%",
                    METHOD_LABELS[claim["candidate"]],
                    METRIC_LABELS[claim["metric"]],
                    (
                        f"{fmt(claim['mean_delta_candidate_minus_ce'])} "
                        f"({fmt(claim['hierarchical_ci95_lower'])} to "
                        f"{fmt(claim['hierarchical_ci95_upper'])})"
                    ),
                    f"{claim['better_pairs']}/{claim['n_pairs']}",
                    str(claim["evidence_status"]).capitalize(),
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def uncalibrated_sensitivity_table(payload: dict[str, Any]) -> str:
    lines = [
        "# Uncalibrated reliability sensitivity versus CE",
        "",
        "Values are candidate-minus-CE mean paired differences with fold-first hierarchical 95% intervals. Lower ECE, NLL, AURC and Brier values are preferable. These estimates use the raw test logits without validation-fitted temperature scaling.",
        "",
        "| Target | Budget | Candidate | Uncalibrated ECE | Uncalibrated NLL | Uncalibrated AURC | Uncalibrated Brier |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for comparison in payload["paired_vs_ce"]:
        values: list[str] = []
        for metric in EXPORTER.SENSITIVITY_METRICS:
            result = comparison[metric]
            lower, upper = result["hierarchical_bootstrap_95_ci"]
            values.append(
                f"{fmt(result['mean_delta'])} ({fmt(lower)} to {fmt(upper)})"
            )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(comparison["target"]).capitalize(),
                    f"{EXPORTER.budget_percent(comparison['ratio'])}%",
                    METHOD_LABELS[comparison["candidate"]],
                    *values,
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def render(payload: dict[str, Any], output_dir: Path) -> dict[str, int]:
    EXPORTER.validate_summary(payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    claims = build_claims(payload)
    outputs = {
        "strong_baseline_main_table.md": main_table(payload),
        "strong_baseline_all_metrics.md": all_metrics_table(payload),
        "strong_baseline_robust_effects.md": robust_effects_table(claims),
        "strong_baseline_uncalibrated_sensitivity.md": uncalibrated_sensitivity_table(payload),
        "strong_baseline_claims.json": json.dumps(
            {
                "schema_version": "1.0",
                "decision_rule": "Fold-first hierarchical 95% CI excludes zero in the favourable or adverse direction.",
                "claims": claims,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    }
    for name, text in outputs.items():
        (output_dir / name).write_text(text, encoding="utf-8")
    return {
        "files": len(outputs),
        "claims": len(claims),
        "robust_claims": sum(
            claim["evidence_status"] != "uncertain" for claim in claims
        ),
    }


def main() -> None:
    args = parse_args()
    names = (
        "strong_baseline_main_table.md",
        "strong_baseline_all_metrics.md",
        "strong_baseline_robust_effects.md",
        "strong_baseline_uncalibrated_sensitivity.md",
        "strong_baseline_claims.json",
    )
    collisions = [name for name in names if (args.output_dir / name).exists()]
    if collisions:
        raise SystemExit("refusing to overwrite rendered result files: " + ", ".join(collisions))
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    print(json.dumps(render(payload, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
