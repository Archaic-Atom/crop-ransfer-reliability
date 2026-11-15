#!/usr/bin/env python3
"""Build the locked submission figures and figure-source tables.

All drawing, previewing and export in this workflow is performed with Python.
The script refuses incomplete source matrices before producing any figure.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "manuscript"
STRONG = MANUSCRIPT / "source_data" / "strong_baselines"
FIG_DATA = MANUSCRIPT / "source_data" / "figures"
FIG_DIR = MANUSCRIPT / "figures"
SUPPLEMENT = MANUSCRIPT / "supplementary_information.md"

WIDTH_IN = 190 / 25.4

METHOD_ORDER = [
    "ce",
    "inverse-sqrt",
    "balanced-softmax",
    "effective-number",
    "focal",
    "dirpa",
]
CANDIDATE_ORDER = METHOD_ORDER[1:]
METHOD_LABEL = {
    "ce": "CE",
    "inverse-sqrt": "Inverse-sqrt",
    "balanced-softmax": "Balanced Softmax",
    "effective-number": "Effective number",
    "focal": "Focal loss",
    "dirpa": "DirPA",
}
METHOD_SHORT = {
    "ce": "CE",
    "inverse-sqrt": "Inv-sqrt",
    "balanced-softmax": "Bal. Softmax",
    "effective-number": "Eff. number",
    "focal": "Focal",
    "dirpa": "DirPA",
}
METHOD_COLOR = {
    "ce": "#4D4D4D",
    "inverse-sqrt": "#0072B2",
    "balanced-softmax": "#009E73",
    "effective-number": "#7A5195",
    "focal": "#E69F00",
    "dirpa": "#CC79A7",
}
METHOD_MARKER = {
    "ce": "o",
    "inverse-sqrt": "s",
    "balanced-softmax": "^",
    "effective-number": "D",
    "focal": "P",
    "dirpa": "X",
}
TARGET_LABEL = {"estonia": "Estonia", "portugal": "Portugal"}
METRIC_ORDER = ["macro_f1", "accuracy", "nll", "aurc", "brier"]
METRIC_LABEL = {
    "macro_f1": "Macro-F1",
    "accuracy": "Accuracy",
    "ece": "ECE",
    "nll": "NLL",
    "aurc": "AURC",
    "brier": "Brier",
}
HIGHER_IS_BETTER = {"macro_f1": True, "accuracy": True, "nll": False, "aurc": False, "brier": False}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.2,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "lines.linewidth": 1.2,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def add_panel_label(ax, label: str, x: float = -0.10, y: float = 1.03) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")


def export_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for ext, kwargs in (
        ("svg", {}),
        ("pdf", {}),
        ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}),
        ("png", {"dpi": 300}),
    ):
        path = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(path, format=ext, facecolor="white", **kwargs)
        outputs[ext] = sha256(path)
    plt.close(fig)
    return outputs


def parse_markdown_table(text: str, heading: str) -> pd.DataFrame:
    if heading not in text:
        raise ValueError(f"Missing heading: {heading}")
    segment = text.split(heading, 1)[1]
    lines = segment.splitlines()
    table = []
    started = False
    for line in lines:
        if line.startswith("|"):
            started = True
            table.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif started:
            break
    if len(table) < 3:
        raise ValueError(f"No complete table after {heading}")
    header = table[0]
    rows = [row for row in table[2:] if len(row) == len(header)]
    return pd.DataFrame(rows, columns=header)


def parse_signed(value: str) -> float:
    value = value.strip().replace("−", "-").replace("+", "")
    return float(value)


def load_and_validate_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    grouped_path = STRONG / "strong_baseline_group_summary.csv"
    paired_path = STRONG / "strong_baseline_paired_vs_ce.csv"
    rankings_path = STRONG / "strong_baseline_method_rankings.csv"
    grouped = pd.read_csv(grouped_path)
    paired = pd.read_csv(paired_path)
    rankings = pd.read_csv(rankings_path)

    assert len(grouped) == 360, f"Expected 360 group rows, found {len(grouped)}"
    assert len(paired) == 300, f"Expected 300 paired rows, found {len(paired)}"
    assert len(rankings) == 36, f"Expected 36 ranking rows, found {len(rankings)}"
    assert set(grouped.target) == {"estonia", "portugal"}
    assert set(grouped.budget_percent) == {1, 5, 10}
    assert set(grouped.method) == set(METHOD_ORDER)
    assert set(paired.candidate) == set(CANDIDATE_ORDER)
    assert (paired.n_pairs == 15).all()
    assert (grouped.n_runs == 15).all()

    supplement_text = SUPPLEMENT.read_text(encoding="utf-8")
    matrices = parse_markdown_table(supplement_text, "### S1. Experiment matrices")
    folds = parse_markdown_table(supplement_text, "### S2. Geographic fold rotation")
    random = parse_markdown_table(supplement_text, "### S11. Matched random-minus-spatial effects in Estonia")
    if len(random) != 6:
        raise ValueError(f"Expected six matched-random rows, found {len(random)}")

    FIG_DATA.mkdir(parents=True, exist_ok=True)
    matrices.to_csv(FIG_DATA / "figure1_experiment_matrices.csv", index=False)
    folds.to_csv(FIG_DATA / "figure1_fold_rotation.csv", index=False)

    macro_group = grouped[grouped.metric.eq("macro_f1")].copy()
    macro_pair = paired[paired.metric.eq("macro_f1")].copy()
    assert len(macro_group) == 36 and len(macro_pair) == 30
    macro_group.merge(
        rankings,
        on=["target", "budget_percent", "ratio_token", "method"],
        validate="one_to_one",
    ).to_csv(FIG_DATA / "figure3_macro_f1_source_data.csv", index=False)
    macro_pair.to_csv(FIG_DATA / "figure3_macro_f1_paired_effects.csv", index=False)

    decision = paired[paired.metric.isin(METRIC_ORDER)].copy()
    decision["orientation"] = decision.metric.map(lambda m: 1.0 if HIGHER_IS_BETTER[m] else -1.0)
    decision["improvement_delta"] = decision.mean_delta * decision.orientation
    decision["improvement_ci95_lower"] = np.where(
        decision.orientation > 0,
        decision.hierarchical_ci95_lower,
        -decision.hierarchical_ci95_upper,
    )
    decision["improvement_ci95_upper"] = np.where(
        decision.orientation > 0,
        decision.hierarchical_ci95_upper,
        -decision.hierarchical_ci95_lower,
    )
    decision["interval_status"] = np.select(
        [decision.improvement_ci95_lower > 0, decision.improvement_ci95_upper < 0],
        ["supported improvement", "supported degradation"],
        default="interval crosses zero",
    )
    decision.to_csv(FIG_DATA / "figure4_decision_map_source_data.csv", index=False)

    out_random = []
    for _, row in random.iterrows():
        ci = row["Hierarchical 95% CI"].replace("−", "-")
        lo, hi = [float(x.strip()) for x in ci.split("to")]
        robust_text = row["Other robust improvements under random mixing"]
        robust = {m: False for m in ["accuracy", "ece", "nll", "aurc", "brier"]}
        if not robust_text.startswith("None"):
            normalized = robust_text.lower().replace("brier", "brier").replace("macro-f1", "macro_f1")
            for metric in robust:
                robust[metric] = metric in normalized
        out_random.append(
            {
                "target": "estonia",
                "method": "ce" if row.Method == "CE" else "inverse-sqrt",
                "budget_percent": int(row.Budget.rstrip("%")),
                "mean_delta_macro_f1": parse_signed(row["Δ macro-F1"]),
                "hierarchical_ci95_lower": lo,
                "hierarchical_ci95_upper": hi,
                "n_pairs": 15,
                "robust_additional_metrics": robust_text,
                **{f"robust_{m}_improvement": value for m, value in robust.items()},
            }
        )
    random_clean = pd.DataFrame(out_random)
    random_clean.to_csv(FIG_DATA / "figure2_random_mixing_source_data.csv", index=False)
    return grouped, paired, rankings, matrices, folds, random_clean


def draw_box(ax, xy, width, height, text, facecolor, edgecolor="#4D4D4D", fontsize=7.0, lw=0.8):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize)
    return patch


def figure1(matrices: pd.DataFrame, folds: pd.DataFrame) -> dict[str, str]:
    fig = plt.figure(figsize=(WIDTH_IN, 5.65), layout="constrained")
    outer = fig.add_gridspec(1, 2, width_ratios=[0.92, 1.62])
    left = outer[0, 0].subgridspec(3, 1, height_ratios=[1.0, 1.05, 0.55])
    ax_a = fig.add_subplot(left[0, 0])
    ax_c = fig.add_subplot(left[1, 0])
    ax_d = fig.add_subplot(left[2, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_axis_off()

    add_panel_label(ax_a, "a", x=-0.04, y=1.01)
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    draw_box(ax_a, (0.03, 0.58), 0.33, 0.23, "Latvia\nsource pretraining", "#D9EAF7")
    draw_box(ax_a, (0.62, 0.58), 0.34, 0.23, "Reset target\nclassification head\nEstonia / Portugal", "#E5F3EE", fontsize=5.0)
    ax_a.add_patch(FancyArrowPatch((0.37, 0.70), (0.61, 0.70), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#4D4D4D"))
    for i, (label, color) in enumerate([("Adapt", "#5B8FD6"), ("Validate", "#E69F00"), ("Test", "#D55E00")]):
        x = 0.06 + i * 0.31
        draw_box(ax_a, (x, 0.18), 0.25, 0.18, label, color, edgecolor="white", fontsize=6.8)
    ax_a.text(0.50, 0.06, "Independent target regions and independently budgeted labels", ha="center", va="center", fontsize=6.5, color="#4D4D4D")

    add_panel_label(ax_b, "b", x=-0.04, y=1.01)
    ax_b.set_xlim(-0.05, 6.45)
    ax_b.set_ylim(-0.55, 5.75)
    target_folds = {}
    for target in ["Estonia", "Portugal"]:
        df = folds[folds.Target.eq(target)].copy()
        regions = df["Test region"].tolist()
        target_folds[target] = (df, regions)
    role_color = {"Adapt": "#5B8FD6", "Validate": "#E69F00", "Test": "#D55E00"}
    for target_idx, target in enumerate(["Estonia", "Portugal"]):
        df, regions = target_folds[target]
        x0 = target_idx * 3.15
        ax_b.text(x0 + 1.9, 5.58, target, ha="center", va="bottom", fontsize=8, fontweight="bold")
        for col, region in enumerate(regions):
            ax_b.text(x0 + col * 0.48 + 0.95, 5.20, region, rotation=35, ha="left", va="bottom", fontsize=5.8)
        for row_idx, (_, fold) in enumerate(df.iterrows()):
            y = 4.62 - row_idx * 0.82
            ax_b.text(x0 + 0.72, y + 0.22, f"Fold {row_idx + 1}", ha="right", va="center", fontsize=6.1, color="#4D4D4D")
            adaptation = {x.strip() for x in fold["Adaptation regions"].split(",")}
            for col, region in enumerate(regions):
                if region == fold["Test region"]:
                    role = "Test"
                elif region == fold["Validation region"]:
                    role = "Validate"
                elif region in adaptation:
                    role = "Adapt"
                else:
                    raise ValueError(f"Unassigned region {region}")
                x = x0 + col * 0.48 + 0.88
                ax_b.add_patch(Rectangle((x, y), 0.42, 0.44, facecolor=role_color[role], edgecolor="white", lw=0.7))
                ax_b.text(x + 0.21, y + 0.22, role[0], ha="center", va="center", color="white", fontweight="bold", fontsize=6.0)
    legend_handles = [Rectangle((0, 0), 1, 1, facecolor=role_color[k], edgecolor="none") for k in ["Adapt", "Validate", "Test"]]
    ax_b.legend(legend_handles, ["Adaptation", "Validation", "Test"], loc="lower center", bbox_to_anchor=(0.52, -0.02), ncol=3, handlelength=1.0, columnspacing=1.2)
    ax_b.text(3.20, -0.35, "Five rotations per country; three optimization seeds per fold and budget", ha="center", va="center", fontsize=6.5, color="#4D4D4D")

    add_panel_label(ax_c, "c", x=-0.04, y=1.01)
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.text(0.02, 0.94, "Matched random control (Estonia)", ha="left", va="top", fontsize=7.5, fontweight="bold")
    region_colors = ["#4477AA", "#66CCEE", "#228833", "#CCBB44", "#AA3377"]
    labels = ["Adapt", "Validate", "Test"]
    widths = [0.42, 0.22, 0.22]
    starts = [0.03, 0.51, 0.77]
    for x0, width, label in zip(starts, widths, labels):
        ax_c.add_patch(Rectangle((x0, 0.59), width, 0.18, facecolor="white", edgecolor="#4D4D4D", lw=0.8))
        segment = width / 5
        for i, color in enumerate(region_colors):
            ax_c.add_patch(Rectangle((x0 + i * segment, 0.59), segment, 0.18, facecolor=color, edgecolor="white", lw=0.25))
        ax_c.text(x0 + width / 2, 0.52, label, ha="center", va="top", fontsize=6.5)
    ax_c.text(0.50, 0.38, "All five regions mixed within each member", ha="center", va="center", fontsize=6.5)
    ax_c.text(0.50, 0.29, "Exact parcel universe and classwise member counts preserved", ha="center", va="center", fontsize=6.2, color="#4D4D4D")

    add_panel_label(ax_d, "d", x=-0.04, y=1.01)
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, 1)
    counts = [("540", "spatial runs"), ("90", "matched-random runs"), ("630", "audited total")]
    for i, (value, label) in enumerate(counts):
        y = 0.78 - i * 0.30
        ax_d.text(0.22, y, value, ha="right", va="center", fontsize=10, fontweight="bold", color=["#0072B2", "#E69F00", "#272727"][i])
        ax_d.text(0.29, y, label, ha="left", va="center", fontsize=6.2)
        if i < 2:
            ax_d.plot([0.10, 0.90], [y - 0.15, y - 0.15], color="#D0D0D0", lw=0.6)
    return export_figure(fig, "figure_1_evaluation_design")


def figure2(grouped: pd.DataFrame, paired: pd.DataFrame, rankings: pd.DataFrame) -> dict[str, str]:
    fig = plt.figure(figsize=(WIDTH_IN, 8.70), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[0.25, 1.55, 3.55, 1.65])
    ax_leg = fig.add_subplot(gs[0, :])
    ax_a1 = fig.add_subplot(gs[1, 0])
    ax_a2 = fig.add_subplot(gs[1, 1], sharey=ax_a1)
    ax_b1 = fig.add_subplot(gs[2, 0])
    ax_b2 = fig.add_subplot(gs[2, 1], sharey=ax_b1, sharex=ax_b1)
    ax_c = fig.add_subplot(gs[3, :])
    macro = grouped[grouped.metric.eq("macro_f1")]

    for target, ax in zip(["estonia", "portugal"], [ax_a1, ax_a2]):
        for method in METHOD_ORDER:
            sub = macro[(macro.target == target) & (macro.method == method)].sort_values("budget_percent")
            ax.errorbar(
                sub.budget_percent,
                sub["mean"],
                yerr=sub.sd,
                color=METHOD_COLOR[method],
                marker=METHOD_MARKER[method],
                markerfacecolor="white" if method != "ce" else METHOD_COLOR[method],
                markersize=4.2,
                capsize=2.0,
                elinewidth=0.8,
                label=METHOD_LABEL[method],
            )
        ax.set_title(TARGET_LABEL[target], pad=4)
        ax.set_xticks([1, 5, 10], ["1%", "5%", "10%"])
        ax.set_xlabel("Target-label budget")
        ax.set_ylim(0.045, 0.31)
        ax.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
        ax.tick_params(direction="out", length=2.5)
    ax_a1.set_ylabel("Macro-F1, mean ± s.d.")
    plt.setp(ax_a2.get_yticklabels(), visible=False)
    add_panel_label(ax_a1, "a", x=-0.17, y=1.09)
    handles, labels = ax_a1.get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="center", ncol=3, columnspacing=1.3, handletextpad=0.4)
    ax_leg.set_axis_off()

    macro_pair = paired[paired.metric.eq("macro_f1")].copy()
    y_positions = []
    y_labels = []
    y = 0
    for budget in [10, 5, 1]:
        for method in CANDIDATE_ORDER[::-1]:
            y_positions.append(y)
            y_labels.append(f"{budget}%  {METHOD_SHORT[method]}")
            y += 1
        y += 0.65
    y_map = {(int(label.split("%")[0]), next(m for m in CANDIDATE_ORDER if METHOD_SHORT[m] in label)): pos for label, pos in zip(y_labels, y_positions)}
    x_lo = macro_pair.hierarchical_ci95_lower.min() - 0.004
    x_hi = macro_pair.hierarchical_ci95_upper.max() + 0.004
    for target, ax in zip(["estonia", "portugal"], [ax_b1, ax_b2]):
        sub = macro_pair[macro_pair.target.eq(target)]
        for _, row in sub.iterrows():
            pos = y_map[(int(row.budget_percent), row.candidate)]
            supported = row.hierarchical_ci95_lower > 0 or row.hierarchical_ci95_upper < 0
            color = METHOD_COLOR[row.candidate] if supported else "#A0A0A0"
            ax.plot([row.hierarchical_ci95_lower, row.hierarchical_ci95_upper], [pos, pos], color=color, lw=1.3)
            ax.plot(row.mean_delta, pos, marker=METHOD_MARKER[row.candidate], ms=4.2, color=color, markerfacecolor=color if supported else "white", markeredgewidth=0.8)
        ax.axvline(0, color="#606060", lw=0.8, ls="--")
        ax.set_xlim(x_lo, x_hi)
        ax.set_title(TARGET_LABEL[target], pad=4)
        ax.set_xlabel("Paired Δ macro-F1 vs CE (95% interval)")
        for start in [4.5, 10.15]:
            ax.axhline(start, color="#D9D9D9", lw=0.6)
        ax.tick_params(direction="out", length=2.5)
    ax_b1.set_yticks(y_positions, y_labels)
    ax_b1.set_ylim(-0.8, max(y_positions) + 0.8)
    ax_b2.tick_params(labelleft=False)
    add_panel_label(ax_b1, "b", x=-0.17, y=1.08)
    ax_b1.text(0.02, 0.985, "solid = interval excludes zero", transform=ax_b1.transAxes, ha="left", va="top", fontsize=5.8, color="#606060")

    rank = rankings.copy()
    cells = [(t, b) for t in ["estonia", "portugal"] for b in [1, 5, 10]]
    matrix = np.zeros((len(METHOD_ORDER), len(cells)))
    wins = np.zeros_like(matrix, dtype=int)
    for i, method in enumerate(METHOD_ORDER):
        for j, (target, budget) in enumerate(cells):
            row = rank[(rank.target == target) & (rank.budget_percent == budget) & (rank.method == method)].iloc[0]
            matrix[i, j] = row.macro_f1_mean_rank
            wins[i, j] = int(row.macro_f1_cell_wins)
    im = ax_c.imshow(matrix, cmap="Blues_r", vmin=1, vmax=6, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] < 2.7 else "#272727"
            ax_c.text(j, i, f"{matrix[i, j]:.1f}\n{wins[i, j]} win{'s' if wins[i, j] != 1 else ''}", ha="center", va="center", fontsize=5.5, color=color)
    ax_c.set_yticks(range(len(METHOD_ORDER)), [METHOD_SHORT[m] for m in METHOD_ORDER])
    ax_c.set_xticks(range(len(cells)), [f"{TARGET_LABEL[t]}\n{b}%" for t, b in cells])
    ax_c.tick_params(length=0)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.018, pad=0.012)
    cbar.set_label("Mean rank (1 = best)")
    cbar.set_ticks([1, 2, 3, 4, 5, 6])
    add_panel_label(ax_c, "c", x=-0.08, y=1.03)
    return export_figure(fig, "figure_3_macro_f1_benchmark")


def oriented_interval(row: pd.Series) -> tuple[float, float, float]:
    orientation = 1.0 if HIGHER_IS_BETTER[row.metric] else -1.0
    mean = row.mean_delta * orientation
    if orientation > 0:
        return mean, row.hierarchical_ci95_lower, row.hierarchical_ci95_upper
    return mean, -row.hierarchical_ci95_upper, -row.hierarchical_ci95_lower


def figure3(grouped: pd.DataFrame, paired: pd.DataFrame) -> dict[str, str]:
    decision = paired[paired.metric.isin(METRIC_ORDER)].copy()
    scales = {}
    for metric in METRIC_ORDER:
        values = decision[decision.metric.eq(metric)].mean_delta.abs()
        scales[metric] = max(values.max(), 1e-12)

    fig = plt.figure(figsize=(WIDTH_IN, 7.65), layout="constrained")
    gs = fig.add_gridspec(3, 3, height_ratios=[1.5, 1.5, 1.25])
    heat_axes = []
    cells = [("estonia", 1), ("estonia", 5), ("estonia", 10), ("portugal", 1), ("portugal", 5), ("portugal", 10)]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("decision", ["#B2182B", "#F7F7F7", "#2166AC"])
    norm = mpl.colors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for idx, (target, budget) in enumerate(cells):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        heat_axes.append(ax)
        matrix = np.zeros((len(CANDIDATE_ORDER), len(METRIC_ORDER)))
        status = np.empty_like(matrix, dtype=object)
        for i, method in enumerate(CANDIDATE_ORDER):
            for j, metric in enumerate(METRIC_ORDER):
                row = decision[(decision.target == target) & (decision.budget_percent == budget) & (decision.candidate == method) & (decision.metric == metric)].iloc[0]
                mean, lo, hi = oriented_interval(row)
                matrix[i, j] = mean / scales[metric]
                status[i, j] = "up" if lo > 0 else "down" if hi < 0 else "uncertain"
        ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if status[i, j] == "up":
                    ax.scatter(j, i, marker="o", s=19, facecolors="none", edgecolors="black", linewidths=0.8)
                elif status[i, j] == "down":
                    ax.scatter(j, i, marker="x", s=18, color="black", linewidths=0.8)
                else:
                    ax.scatter(j, i, marker="s", s=12, facecolors="none", edgecolors="#9A9A9A", linewidths=0.6)
        ax.set_title(f"{TARGET_LABEL[target]}, {budget}% labels", pad=-2)
        ax.set_xticks(range(len(METRIC_ORDER)), [METRIC_LABEL[m] for m in METRIC_ORDER], rotation=35, ha="right")
        if idx % 3 == 0:
            ax.set_yticks(range(len(CANDIDATE_ORDER)), [METHOD_SHORT[m] for m in CANDIDATE_ORDER])
        else:
            ax.set_yticks(range(len(CANDIDATE_ORDER)), [])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    add_panel_label(heat_axes[0], "a", x=-0.24, y=1.05)
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=heat_axes, orientation="horizontal", fraction=0.035, pad=0.02, aspect=45)
    cbar.set_label("Direction-corrected effect, scaled within each metric (blue = improvement)")
    cbar.set_ticks([-1, 0, 1], labels=["largest degradation", "no change", "largest improvement"])
    ax_b = fig.add_subplot(gs[2, :])
    target, budget = "portugal", 5
    methods = ["inverse-sqrt", "focal"]
    ce = grouped[(grouped.target == target) & (grouped.budget_percent == budget) & (grouped.method == "ce")].set_index("metric")
    y = np.arange(len(METRIC_ORDER))[::-1]
    offsets = {"inverse-sqrt": -0.12, "focal": 0.12}
    all_bounds = []
    for method in methods:
        vals, lows, highs = [], [], []
        for metric in METRIC_ORDER:
            row = decision[(decision.target == target) & (decision.budget_percent == budget) & (decision.candidate == method) & (decision.metric == metric)].iloc[0]
            mean, lo, hi = oriented_interval(row)
            baseline = float(ce.loc[metric, "mean"])
            vals.append(100 * mean / baseline)
            lows.append(100 * lo / baseline)
            highs.append(100 * hi / baseline)
        vals, lows, highs = np.array(vals), np.array(lows), np.array(highs)
        all_bounds.extend(lows.tolist() + highs.tolist())
        ax_b.errorbar(
            vals,
            y + offsets[method],
            xerr=np.vstack([vals - lows, highs - vals]),
            fmt=METHOD_MARKER[method],
            color=METHOD_COLOR[method],
            markerfacecolor="white",
            markersize=4.5,
            capsize=2.0,
            elinewidth=1.1,
            label=METHOD_LABEL[method],
        )
    ax_b.axvline(0, color="#606060", lw=0.8, ls="--")
    ax_b.set_yticks(y, [METRIC_LABEL[m] for m in METRIC_ORDER])
    margin = max(2.5, (max(all_bounds) - min(all_bounds)) * 0.08)
    ax_b.set_xlim(min(all_bounds) - margin, max(all_bounds) + margin)
    ax_b.set_xlabel("Direction-corrected paired effect relative to CE mean (%)")
    ax_b.set_title("Portugal, 5% labels: localized cross-metric exception", pad=3)
    ax_b.legend(loc="lower right", ncol=2)
    ax_b.tick_params(direction="out", length=2.5)
    add_panel_label(ax_b, "b", x=-0.08, y=1.04)
    return export_figure(fig, "figure_4_discrimination_reliability")


def figure4(random: pd.DataFrame) -> dict[str, str]:
    fig = plt.figure(figsize=(WIDTH_IN, 4.35), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.45])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    budgets = [1, 5, 10]
    y = np.arange(len(budgets))[::-1]
    offsets = {"ce": 0.11, "inverse-sqrt": -0.11}
    for method in ["ce", "inverse-sqrt"]:
        sub = random[random.method.eq(method)].set_index("budget_percent").loc[budgets]
        values = sub.mean_delta_macro_f1.to_numpy()
        lows = sub.hierarchical_ci95_lower.to_numpy()
        highs = sub.hierarchical_ci95_upper.to_numpy()
        ax_a.errorbar(
            values,
            y + offsets[method],
            xerr=np.vstack([values - lows, highs - values]),
            fmt=METHOD_MARKER[method],
            color=METHOD_COLOR[method],
            markerfacecolor="white" if method != "ce" else METHOD_COLOR[method],
            markersize=5,
            capsize=2.5,
            elinewidth=1.2,
            label=METHOD_LABEL[method],
        )
    ax_a.axvline(0, color="#606060", lw=0.8, ls="--")
    ax_a.set_yticks(y, [f"{b}% labels" for b in budgets])
    ax_a.set_xlabel("Random − spatial Δ macro-F1\n(fold-first 95% interval)")
    ax_a.set_xlim(-0.004, 0.053)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, columnspacing=1.1)
    ax_a.set_title("Matched-random estimates are higher", pad=5)
    ax_a.tick_params(direction="out", length=2.5)
    add_panel_label(ax_a, "a", x=-0.18, y=1.10)

    row_order = [(m, b) for m in ["ce", "inverse-sqrt"] for b in budgets]
    metrics = ["accuracy", "ece", "nll", "aurc", "brier"]
    matrix = np.zeros((len(row_order), len(metrics)), dtype=bool)
    for i, (method, budget) in enumerate(row_order):
        row = random[(random.method == method) & (random.budget_percent == budget)].iloc[0]
        for j, metric in enumerate(metrics):
            matrix[i, j] = bool(row[f"robust_{metric}_improvement"])
    ax_b.imshow(np.zeros_like(matrix), cmap=mpl.colors.ListedColormap(["#F2F2F2"]), vmin=0, vmax=1, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                ax_b.scatter(j, i, s=45, marker="o", color="#0072B2", edgecolor="white", linewidth=0.6)
            else:
                ax_b.scatter(j, i, s=28, marker="o", facecolor="white", edgecolor="#B0B0B0", linewidth=0.7)
    ax_b.set_xticks(range(len(metrics)), [METRIC_LABEL[m] for m in metrics], rotation=35, ha="right")
    ax_b.set_yticks(range(len(row_order)), [f"{METHOD_SHORT[m]}, {b}%" for m, b in row_order])
    ax_b.tick_params(length=0)
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    ax_b.set_title("Favourable marginal intervals", pad=5)
    ax_b.text(0.0, -0.24, "Filled: fold-first interval supports improvement; open: not supported", transform=ax_b.transAxes, ha="left", va="top", fontsize=6.1, color="#606060")
    add_panel_label(ax_b, "b", x=-0.05, y=1.08)
    return export_figure(fig, "figure_2_geographic_mixing_optimism")


def write_manifest(source_paths: list[Path], figure_hashes: dict[str, dict[str, str]]) -> None:
    manifest = {
        "schema_version": "1.0",
        "backend": "Python/matplotlib",
        "final_width_mm": 190,
        "exports": ["svg", "pdf", "tiff", "png"],
        "input_files": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in source_paths},
        "figures": figure_hashes,
        "statistical_contract": {
            "n_per_spatial_cell": 15,
            "spatial_structure": "five selected geographic folds and three seeds",
            "primary_metric": "macro_f1",
            "paired_interval": "fold-first hierarchical bootstrap 95% interval",
            "secondary_intervals": "descriptive; not simultaneous multiplicity-adjusted tests",
            "matched_random_scope": "Estonia only",
        },
    }
    path = FIG_DATA / "figure_source_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")


def main() -> None:
    configure_style()
    grouped, paired, rankings, matrices, folds, random = load_and_validate_sources()
    hashes = {
        "Figure 1": figure1(matrices, folds),
        "Figure 2": figure4(random),
        "Figure 3": figure2(grouped, paired, rankings),
        "Figure 4": figure3(grouped, paired),
    }
    source_paths = [
        STRONG / "strong_baseline_group_summary.csv",
        STRONG / "strong_baseline_paired_vs_ce.csv",
        STRONG / "strong_baseline_method_rankings.csv",
        STRONG / "strong_baseline_source_data_manifest.json",
        SUPPLEMENT,
        Path(__file__).resolve(),
    ]
    write_manifest(source_paths, hashes)
    print(json.dumps({"figures": hashes, "output_dir": str(FIG_DIR)}, indent=2))


if __name__ == "__main__":
    main()
