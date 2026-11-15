"""Complete RS evidence displays using locked local results only.

The prepare step verifies inputs and writes derived CSVs; the ledger must then
register those files before --tables or --figures is allowed. No experiment,
bootstrap, split, calibration model, or trained model is rerun here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DERIVED = Path("manuscript/source_data/completeness")
STRONG = Path("manuscript/source_data/strong_baselines")
MR_PATH = Path("release_inputs/estonia_matched_random_locked_summary.json")
MR_SHA = "77c318dca2a60ba3f8ad625588c3ad5d5cebd1590f250e05f6013e75731d750d"
COUNTRIES = ("estonia", "portugal")
METHODS = ("ce", "inverse-sqrt", "balanced-softmax", "effective-number", "focal", "dirpa")
METHOD_LABEL = dict(zip(METHODS, ("CE", "Inverse-sqrt", "Balanced Softmax", "Effective number", "Focal", "DirPA")))
CANDIDATE_LABEL = ("Inv. sqrt", "Bal. Softmax", "Eff. number", "Focal", "DirPA")
METRICS = ("accuracy", "ece", "nll", "aurc", "brier")
EFFECT_METRICS = ("accuracy", "nll", "aurc", "brier")
WIDTH = 138.6 / 25.4
FILES = {
    "budget": "actual_label_budget_30.csv",
    "absolute": "all_method_complementary_metrics_36.csv",
    "protocol": "within_protocol_inverse_sqrt_effects_24.csv",
    "deletion": "leave_one_test_region_out_macro_f1_150.csv",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip", dtype={"ratio_token": str})


def close(actual, expected, message: str) -> None:
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12, err_msg=message)


def prepare_sources(root: Path) -> dict:
    """Verify locked sources, then derive four non-inferential tidy tables."""
    strong = root / STRONG
    manifest_path = strong / "strong_baseline_source_data_manifest.json"
    locked = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs = {relative(root, manifest_path): sha256(manifest_path)}
    source = {}
    for key, name in {
        "runs": "strong_baseline_run_metrics.csv",
        "groups": "strong_baseline_group_summary.csv",
        "pairs": "strong_baseline_paired_vs_ce.csv",
        "folds": "strong_baseline_fold_effects_vs_ce.csv",
        "artifacts": "strong_baseline_artifact_checksums.csv",
    }.items():
        path = strong / name
        actual_hash = sha256(path)
        assert actual_hash == locked["files"][name]["sha256"], f"Changed locked source: {name}"
        inputs[relative(root, path)] = actual_hash
        source[key] = read_csv(path)
    mr_path = root / MR_PATH
    assert sha256(mr_path) == MR_SHA, "Changed locked matched-random summary"
    inputs[relative(root, mr_path)] = MR_SHA
    mr = json.loads(mr_path.read_text(encoding="utf-8"))["random_matrix"]
    runs, groups, pairs, folds, artifacts = (source[k] for k in ("runs", "groups", "pairs", "folds", "artifacts"))
    assert len(runs) == 540 and not runs.duplicated(["target", "budget_percent", "fold", "seed", "method"]).any()
    assert set(runs.method) == set(METHODS) and set(runs.target) == set(COUNTRIES)
    assert (runs.groupby(["target", "budget_percent", "method"]).size() == 15).all()
    assert np.isfinite(runs[list(METRICS) + ["macro_f1"]]).all().all()

    # A split is shared by six methods and three seeds, not 18 independent budgets.
    budgets = []
    for target, split_root in (
        ("estonia", root / "release_inputs/budgeted_spatial_folds"),
        ("portugal", root / "release_inputs/portugal_external_locked_v1"),
    ):
        for fold in sorted(runs.loc[runs.target == target, "fold"].unique()):
            for budget in (1, 5, 10):
                path = split_root / f"fold-{fold}" / f"ratio-{budget / 100:.2f}.json"
                split = json.loads(path.read_text(encoding="utf-8"))
                assert set(split) == {"train", "unlabeled", "val", "val_unlabeled", "test"}
                sets = [set(split[k]) for k in split]
                assert all(len(split[k]) == len(set(split[k])) for k in split)
                assert len(set.union(*sets)) == sum(map(len, sets)), "Split overlap"
                split_sha = sha256(path)
                selected = runs[(runs.target == target) & (runs.fold == fold) & (runs.budget_percent == budget)]
                assert len(selected) == 18 and set(selected.split_sha256) == {split_sha}
                artifact_subset = artifacts[(artifacts.target == target) & (artifacts.fold == fold) & (artifacts.budget_percent == budget)]
                for role, typ in (("val", "validation_predictions"), ("test", "test_predictions")):
                    counts = artifact_subset.loc[artifact_subset.artifact_type == typ, "samples"]
                    assert len(counts) == 18 and (counts == len(split[role])).all()
                assert {p.split("_")[0] for p in split["test"]} == {fold}
                assert fold not in {p.split("_")[0] for k in ("train", "unlabeled", "val", "val_unlabeled") for p in split[k]}
                inputs[relative(root, path)] = split_sha
                budgets.append({
                    "target": target, "held_out_test_region": fold, "budget_percent": budget,
                    "adaptation_pool": len(split["train"]) + len(split["unlabeled"]),
                    "training_labels": len(split["train"]),
                    "validation_pool": len(split["val"]) + len(split["val_unlabeled"]),
                    "validation_labels": len(split["val"]), "test_parcels": len(split["test"]),
                    "split_path": relative(root, path), "split_sha256": split_sha,
                })
    budget_frame = pd.DataFrame(budgets)
    assert len(budget_frame) == 30

    # Absolute values: equal-weight mean over 15 regional fold-seed cells.
    absolute = []
    for target in COUNTRIES:
        for budget in (1, 5, 10):
            for method in METHODS:
                run = runs[(runs.target == target) & (runs.budget_percent == budget) & (runs.method == method)]
                row = {"target": target, "budget_percent": budget, "method": method, "n_runs": len(run)}
                for metric in METRICS:
                    group = groups[(groups.target == target) & (groups.budget_percent == budget) & (groups.method == method) & (groups.metric == metric)]
                    assert len(group) == 1 and group.iloc[0].n_runs == 15
                    record = group.iloc[0]
                    close([run[metric].mean(), run[metric].std(ddof=1)], [record["mean"], record["sd"]], f"Absolute {target}/{budget}/{method}/{metric}")
                    row[f"{metric}_mean"], row[f"{metric}_sd"] = record["mean"], record["sd"]
                absolute.append(row)
    absolute_frame = pd.DataFrame(absolute)
    assert len(absolute_frame) == 36

    # Each interval is the locked within-protocol CI; never subtract intervals.
    protocol = []
    random_runs = pd.DataFrame(mr["rows"])
    assert len(random_runs) == 90
    for budget in (1, 5, 10):
        random_pair = [p for p in mr["paired"] if int(p["ratio"]) == budget]
        assert len(random_pair) == 1
        random_pair = random_pair[0]
        assert random_pair["candidate"] == "inverse-sqrt" and random_pair["baseline"] == "ce" and random_pair["n_pairs"] == 15
        for metric in EFFECT_METRICS:
            spatial = pairs[(pairs.target == "estonia") & (pairs.budget_percent == budget) & (pairs.candidate == "inverse-sqrt") & (pairs.metric == metric)]
            assert len(spatial) == 1
            spatial = spatial.iloc[0]
            for label in ("spatial", "matched_random"):
                if label == "spatial":
                    mean, lo, hi = spatial.mean_delta, spatial.hierarchical_ci95_lower, spatial.hierarchical_ci95_upper
                    subset = runs[(runs.target == "estonia") & (runs.budget_percent == budget) & runs.method.isin(["ce", "inverse-sqrt"])]
                else:
                    result = random_pair[metric]
                    mean = result["mean_delta"]
                    lo, hi = result["hierarchical_bootstrap_95_ci"]
                    subset = random_runs[random_runs.ratio.map(int) == budget]
                    close(np.mean(result["deltas"]), mean, "Random stored paired mean")
                wide = subset.pivot(index=["fold", "seed"], columns="method", values=metric)
                assert len(wide) == 15 and not wide.isna().any().any()
                close((wide["inverse-sqrt"] - wide["ce"]).mean(), mean, f"Within-{label} mean")
                assert lo <= mean <= hi
                protocol.append({"target": "estonia", "protocol": label, "budget_percent": budget,
                                 "candidate": "inverse-sqrt", "baseline": "ce", "metric": metric,
                                 "n_pairs": 15, "mean_delta": mean, "ci95_lower": lo, "ci95_upper": hi})
    protocol_frame = pd.DataFrame(protocol)
    assert len(protocol_frame) == 24

    # Sensitivity only: omit one evaluation fold mean; keep all models fixed.
    deletion = []
    macro_folds = folds[folds.metric == "macro_f1"]
    assert len(macro_folds) == 150 and set(macro_folds.seeds_per_fold) == {3}
    for (target, budget, candidate), sub in macro_folds.groupby(["target", "budget_percent", "candidate"], sort=True):
        sub = sub.sort_values("fold")
        assert len(sub) == 5 and sub.fold.nunique() == 5
        full_mean = sub.fold_mean_delta.mean()
        pair = pairs[(pairs.target == target) & (pairs.budget_percent == budget) & (pairs.candidate == candidate) & (pairs.metric == "macro_f1")]
        assert len(pair) == 1
        close(full_mean, pair.iloc[0].mean_delta, "Equal-region full paired mean")
        run = runs[(runs.target == target) & (runs.budget_percent == budget) & runs.method.isin([candidate, "ce"])]
        wide = run.pivot(index=["fold", "seed"], columns="method", values="macro_f1")
        delta = wide[candidate] - wide["ce"]
        for omitted in sub.fold:
            retained = sub[sub.fold != omitted]
            mean = retained.fold_mean_delta.mean()
            close(delta.loc[delta.index.get_level_values("fold") != omitted].mean(), mean, "Deletion evaluation mean")
            deletion.append({"target": target, "budget_percent": budget, "candidate": candidate, "baseline": "ce",
                             "omitted_test_region": omitted, "remaining_folds": 4, "remaining_pairs": 12,
                             "full_mean_delta": full_mean, "leave_one_out_mean_delta": mean,
                             "shift_from_full_mean": mean - full_mean})
    deletion_frame = pd.DataFrame(deletion)
    assert len(deletion_frame) == 150
    frames = dict(budget=budget_frame, absolute=absolute_frame, protocol=protocol_frame, deletion=deletion_frame)
    out = root / DERIVED
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for key, frame in frames.items():
        path = out / FILES[key]
        frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
        outputs[relative(root, path)] = {"sha256": sha256(path), "rows": len(frame), "columns": list(frame.columns)}
    sign_summary = deletion_frame.groupby(["target", "budget_percent", "candidate"]).agg(
        full_mean=("full_mean_delta", "first"), minimum=("leave_one_out_mean_delta", "min"), maximum=("leave_one_out_mean_delta", "max"))
    sign_changes = sign_summary[(sign_summary.minimum < 0) & (sign_summary.maximum > 0)]
    summary = {
        "country_fold_budget_rows": 30, "absolute_method_rows": 36, "absolute_metric_values": 180,
        "within_protocol_effect_rows": 24, "deletion_comparisons": 30, "deletion_means": 150,
        "deletion_sign_crossing_comparisons": len(sign_changes),
        "deletion_sign_crossing_keys": [list(key) for key in sign_changes.index],
        "max_absolute_deletion_shift": float(deletion_frame.shift_from_full_mean.abs().max()),
        "one_percent_validation_labels": {
            target: {"minimum": int(budget_frame.loc[(budget_frame.target == target) & (budget_frame.budget_percent == 1), "validation_labels"].min()),
                     "maximum": int(budget_frame.loc[(budget_frame.target == target) & (budget_frame.budget_percent == 1), "validation_labels"].max())}
            for target in COUNTRIES},
    }
    record = {"schema_version": 1, "status": "verified local derivation; ledger registration required before display",
              "source_inputs": inputs, "generator": {"path": "scripts/rs_completeness_assets.py", "sha256": sha256(Path(__file__))},
              "outputs": outputs, "summary": summary,
              "verification": ["Source CSV hashes match locked strong-baseline manifest; matched-random JSON matches locked hash.",
                               "All 30 split hashes match all 18 corresponding method-seed runs; validation and test counts match all corresponding prediction-artifact sample counts.",
                               "All 180 absolute means and SDs agree with 540 per-run metrics; SD uses ddof=1.",
                               "All 24 within-protocol means agree with paired per-run values; hierarchical CIs are copied unchanged, not re-estimated.",
                               "All 150 deletion means agree with the remaining 12 paired run differences; full means agree with locked paired summaries."],
              "interpretation": {"budget": "Actual parcel counts, not independent label counts accumulated over seeds or methods.",
                                 "absolute": "Equal-weight regional fold-seed means and sample SDs; accuracy is parcel-count accuracy, not area-weighted accuracy.",
                                 "protocol": "Two separate within-protocol paired contrasts; not a paired difference-of-effects analysis and not an interval for their difference.",
                                 "deletion": "Omit one held-out-region evaluation cell (its three seed pairs) only. No model retraining; the region may remain part of training/validation in other retained folds. The five deletion estimates overlap and are not independent replicates, CIs, or p-values."}}
    (out / "completeness_source_manifest.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def verified_sources(root: Path) -> tuple[dict, dict]:
    """Ledger gate plus input/output integrity checks before propagation."""
    ledger = (root / "manuscript/PAPER_DATA_AND_ANALYSIS.md").read_text(encoding="utf-8")
    assert "### 9.6" in ledger and all(name in ledger for name in FILES.values()), "Register derived sources in ledger section 9.6 first"
    record = json.loads((root / DERIVED / "completeness_source_manifest.json").read_text(encoding="utf-8"))
    for name, digest in record["source_inputs"].items():
        assert sha256(root / name) == digest, f"Changed input: {name}"
    assert sha256(root / record["generator"]["path"]) == record["generator"]["sha256"], "Generator changed; re-run --prepare"
    for name, item in record["outputs"].items():
        assert sha256(root / name) == item["sha256"], f"Changed derived output: {name}"
    return record, {key: read_csv(root / DERIVED / name) for key, name in FILES.items()}


def build_tables(root: Path) -> dict:
    record, frames = verified_sources(root)
    sections = root / "manuscript/overleaf_rs/sections"
    lines = ["% Generated by scripts/rs_completeness_assets.py from ledger section 9.6.",
             "% Input-only file: no section header. All numbers are copied from locked GS.",
             "% Four decimals preserve the locked paper's effect-relevant precision."]
    for country in COUNTRIES:
        lines += [r"\begin{table}[!htbp]", r"\centering", r"\fontsize{9}{10}\selectfont", "\\caption{Complete complementary metrics for " + country.title() + ". Entries are means with sample SDs in parentheses over the same 15 fold--seed runs per objective and budget. Accuracy is parcel-count accuracy. ECE, NLL, AURC and Brier score use validation-fitted temperature scaling. Arrows indicate preferable directions. Equal weighting of held-out-region runs is not national or area weighting.}",
                  "\\label{tab:complete-" + country + "}", r"\setlength{\tabcolsep}{3.0pt}", r"\begin{tabular}{clccccc}", r"\toprule",
                  r"\shortstack{Budget\\(\%)} & Objective & Accuracy$\uparrow$ & ECE$\downarrow$ & NLL$\downarrow$ & AURC$\downarrow$ & Brier$\downarrow$ \\", r"\midrule"]
        for budget in (1, 5, 10):
            for method in METHODS:
                row = frames["absolute"][(frames["absolute"].target == country) & (frames["absolute"].budget_percent == budget) & (frames["absolute"].method == method)].iloc[0]
                cells = [str(budget) if method == "ce" else "", METHOD_LABEL[method]]
                cells += [r"\shortstack{" + f"{row[f'{metric}_mean']:.4f}" + r"\\" + f"({row[f'{metric}_sd']:.4f})" + "}" for metric in METRICS]
                lines.append(" & ".join(cells) + r" \\" + f" % CABS/GS: {country}, {budget}%, {method}; n=15; ledger C-002.")
            if budget != 10:
                lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    absolute_path = sections / "07_complete_tables.tex"
    absolute_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = ["% Generated by scripts/rs_completeness_assets.py from ledger section 9.6.",
             r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{Actual spatial-protocol label counts for all 30 country--region--budget cells. Pool sizes are the available adaptation and validation parcels before budgeted selection. Training and validation labels are sampled separately with the same nominal percentage and classwise minimum-one/floor rule, so their actual counts differ. Each row is shared across six objectives and three seeds. These repetitions do not add unique labels. Test outcomes are not used for checkpoint selection or temperature fitting.}",
             r"\label{tab:actual-budgets}", r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Test region & \shortstack{Budget\\(\%)} & \shortstack{Adaptation\\pool} & \shortstack{Training\\labels} & \shortstack{Validation\\pool} & \shortstack{Validation\\labels} & \shortstack{Test\\parcels} \\", r"\midrule"]
    for country in COUNTRIES:
        lines.append(r"\multicolumn{7}{l}{\textit{" + country.title() + r"}} \\")
        country_frame = frames["budget"][frames["budget"].target == country]
        for row in country_frame.itertuples(index=False):
            cells = [row.held_out_test_region, str(row.budget_percent)]
            cells += ["$" + f"{getattr(row, key):,}".replace(",", "{,}") + "$" for key in ("adaptation_pool", "training_labels", "validation_pool", "validation_labels", "test_parcels")]
            lines.append(" & ".join(cells) + r" \\" + f" % CBUD: {row.target}, {row.held_out_test_region}, {row.budget_percent}%; ledger C-001.")
        if country == "estonia":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    budget_path = sections / "08_budget_table.tex"
    budget_path.write_text("\n".join(lines), encoding="utf-8")
    return {relative(root, path): sha256(path) for path in (absolute_path, budget_path)}


def style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 10.5, "axes.titlesize": 10.5, "axes.labelsize": 10.5,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})


def build_figures(root: Path, output_dir: Path, export_fn) -> dict:
    """Return parent-builder-compatible records without touching existing figures."""
    record, frames = verified_sources(root)
    style()
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_dir = output_dir / "source_data"
    chart_dir.mkdir(exist_ok=True)
    registry = {}

    def register(number, fig, stem, key, claim, aggregation, notes):
        chart_path = chart_dir / f"{stem}.csv"
        frames[key].to_csv(chart_path, index=False, float_format="%.17g", lineterminator="\n")
        hashes = export_fn(fig, stem)
        assert set(hashes) == {"pdf", "svg", "png", "tiff"}, "Expected existing four-format exporter"
        # The shared exporter defaults to 300 dpi PNG; upgrade only these new figures.
        fig.savefig(output_dir / f"{stem}.png", dpi=600, facecolor="white")
        hashes["png"] = sha256(output_dir / f"{stem}.png")
        gray = output_dir / f"{stem}_grayscale.png"
        with Image.open(output_dir / f"{stem}.png") as im:
            im.convert("L").save(gray, dpi=(600, 600))
        registry[f"Figure {number}"] = {
            "stem": stem, "hashes": hashes,
            "inputs": [relative(root, root / DERIVED / FILES[key]), relative(root, root / DERIVED / "completeness_source_manifest.json"), "scripts/rs_completeness_assets.py"],
            "chart_data": relative(root, chart_path), "claim": claim, "aggregation": aggregation,
            "caption_notes": notes, "grayscale_preview": {"path": relative(root, gray), "sha256": sha256(gray)},
            "native_width_mm": 138.6, "raster_dpi": 600,
        }
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.35), layout="constrained")
    protocol = frames["protocol"]
    for ax, metric, letter in zip(axes.flat, EFFECT_METRICS, "abcd"):
        for label, label_text, offset, color, marker in (
            ("spatial", "Spatial", -.10, "#0072B2", "o"),
            ("matched_random", "Matched random", .10, "#D55E00", "s"),
        ):
            sub = protocol[(protocol.metric == metric) & (protocol.protocol == label)].sort_values("budget_percent")
            ax.errorbar(np.arange(3) + offset, sub.mean_delta,
                        yerr=np.vstack([sub.mean_delta - sub.ci95_lower, sub.ci95_upper - sub.mean_delta]),
                        linestyle="none", marker=marker, markersize=4, capsize=3, color=color, linewidth=1.0,
                        label=label_text)
        metric_label = "Accuracy" if metric == "accuracy" else metric.upper() if metric != "brier" else "Brier"
        ax.set_title(f"({letter}) {metric_label}", loc="left")
        ax.set_xticks([0, 1, 2], ["1%", "5%", "10%"])
        ax.set(xlim=(-.4, 2.4), xlabel="Label budget", ylabel=f"Δ {metric_label}")
        ax.axhline(0, color=".35", linewidth=.7, linestyle="--", zorder=0)
        ax.grid(axis="y", alpha=.14)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(-.08, 1.18), ncol=2, handlelength=1.0, columnspacing=1)
    register(13, fig, "figure_13_within_protocol_tradeoffs", "protocol",
             "At 5% and 10%, inverse-square-root balancing has accuracy, NLL, AURC and Brier costs in both Estonia protocols; 1% effects are less decisive.",
             "Candidate minus CE within each protocol; 15 paired runs and locked hierarchical 95% intervals copied unchanged.",
             "Four metric panels. Accuracy: higher is better. NLL, AURC and Brier: lower is better. Intervals do not estimate a difference between protocols. In particular, the 1% matched-random AURC interval crosses zero.")

    deletion = frames["deletion"]
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 5.8), layout="constrained", sharex=True, sharey=True)
    xmin = min(0, deletion.leave_one_out_mean_delta.min(), deletion.full_mean_delta.min())
    xmax = max(0, deletion.leave_one_out_mean_delta.max(), deletion.full_mean_delta.max())
    xpad = (xmax - xmin) * .08
    for row, budget in enumerate((1, 5, 10)):
        for col, country in enumerate(COUNTRIES):
            ax = axes[row, col]
            sub = deletion[(deletion.target == country) & (deletion.budget_percent == budget)]
            for i, candidate in enumerate(METHODS[1:]):
                part = sub[sub.candidate == candidate].sort_values("omitted_test_region")
                assert len(part) == 5
                ax.scatter(part.leave_one_out_mean_delta, i + np.linspace(-.16, .16, 5),
                           s=20, facecolor="white", edgecolor="#666666", linewidth=.85, zorder=3)
                ax.scatter(part.full_mean_delta.iloc[0], i, s=29, color="#0072B2", marker="D", zorder=4)
            ax.axvline(0, color=".35", linewidth=.7, linestyle="--")
            ax.set_title(f"({chr(97 + row * 2 + col)}) {country.title()} · {budget}%", loc="left")
            ax.set_yticks(np.arange(5), CANDIDATE_LABEL)
            ax.set(ylim=(4.5, -.5), xlim=(xmin - xpad, xmax + xpad))
            ax.grid(axis="x", alpha=.14)
            if row == 2:
                ax.set_xlabel("Δ Macro-F1")
    handles = [Line2D([], [], color="#0072B2", marker="D", linestyle="none", markersize=4, label="All five regions"),
               Line2D([], [], color="#666666", marker="o", markerfacecolor="white", linestyle="none", markersize=4, label="Omit one test region")]
    axes[0, 0].legend(handles=handles, loc="lower left", bbox_to_anchor=(-.63, 1.23), ncol=2, handlelength=1, columnspacing=1)
    register(14, fig, "figure_14_region_deletion_sensitivity", "deletion",
             "Sensitivity of the 30 macro-F1 comparisons to deleting one held-out-region evaluation cell is explicitly visible.",
             "Each hollow point averages four retained region means (12 seed pairs); the diamond averages all five region means (15 pairs).",
             "This is conditional evaluation-cell deletion, not region-exclusion retraining. The omitted test region may participate in training or validation of other retained folds. The five deletion estimates overlap; dots and their spread are not confidence intervals, independent replicates, or p-values.")
    return registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--tables", action="store_true")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    assert args.prepare or args.tables or args.figures, "Choose --prepare, --tables and/or --figures"
    root = args.root.resolve()
    if args.prepare:
        print(json.dumps(prepare_sources(root)["summary"], indent=2))
    if args.tables:
        print(json.dumps(build_tables(root), indent=2))
    if args.figures:
        path = root / "scripts/build_submission_figures.py"
        spec = importlib.util.spec_from_file_location("rs_completeness_export", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.FIG_DIR = root / "manuscript/overleaf_rs/figures"
        records = build_figures(root, module.FIG_DIR, module.export_figure)
        output = root / DERIVED / "completeness_figure_records.json"
        output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
