"""Four main-text diagnostics derived exclusively from locked local exports."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


WIDTH = 138.6 / 25.4
COUNTRIES = ("estonia", "portugal")
COLORS = {1: "#777777", 5: "#0072B2", 10: "#D55E00"}
MARKERS = {1: "o", 5: "s", 10: "^"}


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 10.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def build_figures(root: Path, outdir: Path, export_callback) -> dict:
    style()
    source = root / "manuscript/source_data"
    chartdir = outdir / "source_data"
    chartdir.mkdir(parents=True, exist_ok=True)
    registry = {}

    def register(number, fig, stem, frame, inputs, claim, aggregation):
        chartpath = chartdir / f"{stem}.csv"
        frame.to_csv(chartpath, index=False, float_format="%.17g")
        registry[f"Figure {number}"] = {
            "stem": stem, "hashes": export_callback(fig, stem),
            "inputs": [str(p.relative_to(root)).replace("\\", "/") for p in inputs],
            "chart_data": str(chartpath.relative_to(root)).replace("\\", "/"),
            "claim": claim, "aggregation": aggregation,
        }

    # Context: rank is defined separately for each country and label budget.
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.55), layout="constrained")
    rows, inputs = [], []
    for ax, target, letter, nclasses in zip(axes, COUNTRIES, "ab", (39, 10)):
        path = source / f"{target}_prediction_analysis/class_effects_summary.csv"
        inputs.append(path)
        frame = pd.read_csv(path, float_precision="round_trip")
        assert len(frame) == 3 * nclasses and set(frame.pairs) == {15}
        for budget in (1, 5, 10):
            sub = frame.loc[frame.ratio == budget].sort_values(
                ["mean_train_count", "class_id"], ascending=[False, True]).copy()
            assert len(sub) == nclasses and sub.mean_train_count.min() >= 1
            sub["class_rank"] = np.arange(1, nclasses + 1)
            sub["target"], sub["budget_percent"] = target, budget
            rows.append(sub[["target", "budget_percent", "class_id", "class_rank", "mean_train_count", "pairs"]])
            ax.plot(sub.class_rank, sub.mean_train_count, color=COLORS[budget],
                    marker=MARKERS[budget], markersize=2.8, linewidth=1, label=f"{budget}%")
        ax.set(title=f"({letter}) {target.title()} · {nclasses} classes", xlabel="Class frequency rank",
               ylabel="Mean training count", yscale="log")
        ax.set_xticks([1, 10, 20, 30, 39] if nclasses == 39 else [1, 5, 10])
        ax.grid(axis="y", alpha=.16)
        ax.legend(title="Label budget", title_fontsize=8, loc="upper right", handlelength=1.4)
    register(2, fig, "figure_2_training_frequency", pd.concat(rows), inputs,
             "The selected tasks have uneven labeled class counts at each budget.",
             "Descending rank of each class's mean training count over 15 fold-seed cells; not national prevalence.")

    # Geographic sensitivity: the numerical cell is a three-seed mean, not a test.
    path = source / "strong_baselines/strong_baseline_fold_effects_vs_ce.csv"
    frame = pd.read_csv(path, float_precision="round_trip")
    sub = frame[(frame.candidate == "inverse-sqrt") & (frame.metric == "macro_f1")].copy()
    assert len(sub) == 30 and set(sub.seeds_per_fold) == {3}
    bound = max(.01, abs(sub.fold_mean_delta).max())
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.65), layout="constrained")
    for ax, target, letter in zip(axes, COUNTRIES, "ab"):
        pivot = sub[sub.target == target].pivot(index="fold", columns="budget_percent", values="fold_mean_delta")
        assert pivot.shape == (5, 3) and not pivot.isna().any().any()
        im = ax.imshow(pivot.values, cmap="RdBu", norm=norm, aspect="auto")
        for (i, j), value in np.ndenumerate(pivot.values):
            ax.text(j, i, f"{value:+.3f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > .65 * bound else "black")
        ax.set_xticks(range(3), ["1%", "5%", "10%"])
        ax.set_yticks(range(5), pivot.index)
        ax.set(title=f"({letter}) {target.title()}", xlabel="Label budget")
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes, shrink=.85, fraction=.045, pad=.04, label="Δ Macro-F1")
    register(5, fig, "figure_5_geographic_heterogeneity", sub, [path],
             "The inverse-square-root effect varies among selected held-out regions.",
             "Candidate-minus-CE macro-F1 mean of three paired seeds within each region and budget; no per-region inference.")

    # Five archived coverage samples are displayed as unconnected points.
    rows, inputs = [], []
    for target in COUNTRIES:
        path = source / f"{target}_prediction_analysis/summary.json"
        inputs.append(path)
        summary = json.loads(path.read_text(encoding="utf-8"))
        runpath = source / f"{target}_prediction_analysis/risk_coverage_by_run.csv"
        inputs.append(runpath)
        runs = pd.read_csv(runpath, float_precision="round_trip")
        for budget in (1, 5, 10):
            for coverage in (.5, .7, .8, .9, 1.):
                key = f"risk_at_coverage_{coverage:.2f}"
                item = summary["risk_coverage_paired_effects"][f"{budget:03d}"][key]
                assert item["n"] == 15
                paired = runs[runs.ratio == budget].pivot(index=["fold", "seed"], columns="method", values=key)
                np.testing.assert_allclose((paired["inverse-sqrt"] - paired["ce"]).mean(), item["mean"], atol=1e-12)
                lo, hi = item["hierarchical_bootstrap_95_ci"]
                rows.append(dict(target=target, budget_percent=budget, coverage=coverage,
                                 mean_delta=item["mean"], ci_lower=lo, ci_upper=hi, n_pairs=item["n"]))
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained", sharey=True)
    for ax, target, letter in zip(axes, COUNTRIES, "ab"):
        ax.axhline(0, color=".5", linestyle="--", linewidth=.7)
        for budget, offset in zip((1, 5, 10), (-.012, 0, .012)):
            sub = data[(data.target == target) & (data.budget_percent == budget)]
            ax.errorbar(sub.coverage + offset, sub.mean_delta,
                        yerr=[sub.mean_delta - sub.ci_lower, sub.ci_upper - sub.mean_delta],
                        color=COLORS[budget], marker=MARKERS[budget], markersize=3,
                        linestyle="none", elinewidth=.85, capsize=1.5, label=f"{budget}%")
        ax.set(title=f"({letter}) {target.title()}", xlabel="Retained coverage", xticks=[.5, .7, .8, .9, 1.],
               xticklabels=["50%", "70%", "80%", "90%", "100%"])
        ax.set_ylabel("Δ Error risk" if target == "estonia" else "")
        if target == "estonia":
            ax.legend(loc="upper left", handlelength=1, borderpad=.1)
        ax.grid(axis="y", alpha=.15)
    register(9, fig, "figure_9_sampled_coverage_risk", data, inputs,
             "Reliability costs can persist within the most confident retained predictions.",
             "Inverse-sqrt-minus-CE risk at five stored coverages, 15 pairs, stored fold-first 95% intervals; points offset, not a full risk curve.")

    # Repeated run-class observations: association is explicitly descriptive.
    rows, inputs = [], []
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.55), layout="constrained", sharey=True)
    for ax, target, letter, expected in zip(axes, COUNTRIES, "ab", (585, 150)):
        path = source / f"{target}_prediction_analysis/class_effects_by_run.csv"
        sumpath = source / f"{target}_prediction_analysis/summary.json"
        inputs.extend([path, sumpath])
        frame = pd.read_csv(path, float_precision="round_trip")
        sub = frame[frame.ratio == 10].copy()
        assert len(sub) == expected and sub.groupby("class_id").size().eq(15).all()
        sub["target"] = target
        sub["log1p_train_count"] = np.log1p(sub.train_count)
        summary = json.loads(sumpath.read_text(encoding="utf-8"))
        rho = summary["frequency_analysis"]["010"]["spearman_log_train_count_delta_f1"]
        computed = sub.log1p_train_count.rank().corr(sub.delta_f1.rank())
        np.testing.assert_allclose(computed, rho, atol=1e-10)
        sub["descriptive_spearman"] = rho
        rows.append(sub[["target", "ratio", "fold", "seed", "class_id", "train_count", "log1p_train_count", "delta_f1", "descriptive_spearman"]])
        ax.scatter(sub.train_count, sub.delta_f1, s=9, color="#0072B2", alpha=.28, edgecolor="none", rasterized=False)
        ax.axhline(0, linestyle="--", linewidth=.7, color=".4")
        ax.set(xscale="log", xlabel="Training count (10% budget)", title=f"({letter}) {target.title()}")
        ax.text(.98, .98, f"ρ = {rho:.3f}\n{expected} run–class pairs", transform=ax.transAxes,
                ha="right", va="top", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
        ax.set_ylabel("Δ Class F1" if target == "estonia" else "")
    register(10, fig, "figure_10_frequency_association", pd.concat(rows), inputs,
             "Higher-budget classwise gains are negatively associated with training frequency.",
             "All 10%-budget repeated run-class pairs; stored Spearman coefficient checked from ranks; descriptive, no independent-observation p-value.")
    return registry
