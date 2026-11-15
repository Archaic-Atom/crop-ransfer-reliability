"""Native-width RS prediction diagnostics, generated only from locked inputs.

The four quantitative grids respectively test calibration sensitivity, distinguish
confidence from correctness, show frequency-conditioned redistribution, and
disclose every target class. All plotted differences are candidate minus CE.
No bootstrap is rerun and no unregistered classwise uncertainty is invented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

WIDTH_IN = 138.6 / 25.4
TARGETS = ("estonia", "portugal")
BUDGETS = (1, 5, 10)
METHODS = ("inverse-sqrt", "balanced-softmax", "effective-number", "focal", "dirpa")
COLORS = {"inverse-sqrt": "#28708E", "balanced-softmax": "#B78837",
          "effective-number": "#7E70A1", "focal": "#BC6657", "dirpa": "#66875D"}
MARKERS = dict(zip(METHODS, ("o", "s", "^", "D", "P")))
METHOD_LABELS = {"inverse-sqrt": "Inverse-sqrt", "balanced-softmax": "Balanced Softmax",
                 "effective-number": "Effective number", "focal": "Focal", "dirpa": "DirPA"}
TARGET_COLORS = {"estonia": "#28708E", "portugal": "#BC6657"}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "Times New Roman", "font.size": 8,
        "mathtext.fontset": "stix", "axes.labelsize": 10.5,
        "axes.titlesize": 10.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
    })


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _tidy(frame: pd.DataFrame, outdir: Path, stem: str) -> Path:
    directory = outdir / "source_data"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}.csv"
    frame.to_csv(path, index=False, float_format="%.16g")
    return path


def _finish(fig, stem, export_callback, inputs, root, claim, aggregation, **extra):
    assert np.isclose(fig.get_figwidth(), WIDTH_IN)
    hashes = export_callback(fig, stem)
    plt.close(fig)
    return {"stem": stem, "hashes": hashes,
            "inputs": [_rel(p, root) for p in inputs], "claim": claim,
            "aggregation": aggregation, "archetype": "quantitative grid", **extra}


def _calibration(root: Path, outdir: Path, export_callback: Callable) -> dict:
    source = root / "manuscript/source_data/strong_baselines/strong_baseline_paired_vs_ce.csv"
    raw = pd.read_csv(source)
    assert len(raw) == 300
    keys = ["target", "budget_percent", "candidate", "metric"]
    assert not raw.duplicated(keys).any()
    assert set(raw.candidate) == set(METHODS)
    assert set(raw.target) == set(TARGETS) and set(raw.budget_percent) == set(BUDGETS)
    assert raw.n_pairs.eq(15).all() and raw.baseline.eq("ce").all()
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.65))
    fig.subplots_adjust(left=.11, right=.97, bottom=.35, top=.88, wspace=.42)
    for ax, metric, panel in zip(axes, ("nll", "aurc", "brier"), "abc"):
        before = raw[raw.metric.eq(f"uncalibrated_{metric}")]
        after = raw[raw.metric.eq(metric)]
        joined = before.merge(after, on=["target", "budget_percent", "candidate"],
                              suffixes=("_raw", "_calibrated"), validate="one_to_one")
        assert len(joined) == 30
        values = np.r_[joined.mean_delta_raw, joined.mean_delta_calibrated, 0.0]
        lo, hi = values.min(), values.max()
        pad = max((hi - lo) * .12, .001)
        limits = (lo - pad, hi + pad)
        ax.axhline(0, color="#959595", lw=.6, zorder=0)
        ax.axvline(0, color="#959595", lw=.6, zorder=0)
        ax.plot(limits, limits, color="#A6A6A6", ls="--", lw=.75, zorder=0)
        for _, row in joined.iterrows():
            ax.scatter(row.mean_delta_raw, row.mean_delta_calibrated,
                       marker=MARKERS[row.candidate], c=COLORS[row.candidate], s=30,
                       edgecolors="#202020" if row.target == "estonia" else "white",
                       linewidths=.75, zorder=3)
            rows.append({"target": row.target, "budget_percent": row.budget_percent,
                         "candidate": row.candidate, "baseline": "ce", "metric": metric,
                         "n_pairs": 15, "uncalibrated_mean_delta": row.mean_delta_raw,
                         "calibrated_mean_delta": row.mean_delta_calibrated})
        title = "Brier" if metric == "brier" else metric.upper()
        ax.set(xlim=limits, ylim=limits, title=f"({panel}) {title}")
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(axis="both", pad=2)
        ax.grid(alpha=.14, lw=.5)
    axes[0].set_ylabel("Calibrated Δ")
    fig.text(.56, .22, "Uncalibrated Δ (candidate − CE)", ha="center", fontsize=10.5)
    handles = [Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m],
                      label=METHOD_LABELS[m], markersize=4.5) for m in METHODS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .062), ncol=3,
               columnspacing=1.05, handletextpad=.4, frameon=False)
    fig.text(.5, .015, "30 cells per panel · black edge: Estonia · white edge: Portugal",
             ha="center", fontsize=7.5)
    stem = "figure_7_calibration_sensitivity"
    tidy = _tidy(pd.DataFrame(rows), outdir, stem)
    return _finish(fig, stem, export_callback, [source], root,
                   "The balancing-loss versus CE contrast is not generally invariant to calibration.",
                   "Each of 30 points per metric is the mean of 15 matched fold–seed differences. "
                   "Raw and calibrated candidate-minus-CE means are joined by country, budget and method. "
                   "Identity and zero lines provide references, not statistical tests.",
                   tidy_source_data=_rel(tidy, root),
                   caption_notes="NLL, AURC and Brier are lower-is-better. Negative differences favor the "
                   "candidate. Colors/shapes encode five candidates. Edge color encodes two targets. "
                   "All three label budgets are retained, without separate budget encoding.")


def _diagnostics(root: Path, outdir: Path, export_callback: Callable) -> dict:
    sources = [root / f"manuscript/source_data/{t}_prediction_analysis/summary.json" for t in TARGETS]
    metrics = ("mean_confidence", "error_rate", "risk_at_coverage_0.70")
    rows = []
    for target, path in zip(TARGETS, sources):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["matrix"] == target
        for budget in BUDGETS:
            for metric in metrics:
                item = data["risk_coverage_paired_effects"][f"{budget:03d}"][metric]
                assert item["n"] == 15 and len(item["fold_mean_deltas"]) == 5
                lo, hi = item["hierarchical_bootstrap_95_ci"]
                assert lo <= item["mean"] <= hi
                rows.append({"target": target, "budget_percent": budget, "metric": metric,
                             "candidate": "inverse-sqrt", "baseline": "ce", "n_pairs": 15,
                             "mean_delta": item["mean"], "ci95_lower": lo, "ci95_upper": hi})
    data = pd.DataFrame(rows)
    assert len(data) == 18 and not data.duplicated(["target", "budget_percent", "metric"]).any()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.7), sharey=True)
    fig.subplots_adjust(left=.18, right=.985, bottom=.24, top=.84, wspace=.20)
    labels = [f"{t.title()} {b}%" for t in TARGETS for b in BUDGETS]
    for ax, metric, title, panel in zip(axes, metrics,
            ("Confidence", "Error rate", "Risk at 70%"), "abc"):
        frame = data[data.metric.eq(metric)].reset_index(drop=True)
        for y, row in frame.iterrows():
            ax.errorbar(100 * row.mean_delta, y,
                        xerr=[[100 * (row.mean_delta - row.ci95_lower)],
                              [100 * (row.ci95_upper - row.mean_delta)]],
                        fmt="o" if row.target == "estonia" else "s", markersize=4,
                        color=TARGET_COLORS[row.target], capsize=2, lw=.9)
        ax.axvline(0, color="#777777", lw=.8, ls="--", zorder=0)
        ax.axhline(2.5, color="#DDDDDD", lw=.7)
        ax.set_title(f"({panel}) {title}", pad=10)
        ax.set_yticks(range(6), labels=labels)
        ax.set_ylim(5.6, -.6)
        ax.grid(axis="x", alpha=.16, lw=.5)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(axis="y", length=0)
    fig.text(.59, .09, "Δ (percentage points, inverse-sqrt − CE)", ha="center", fontsize=10.5)
    fig.text(.59, .015, "15 paired runs per cell · hierarchical 95% intervals", ha="center", fontsize=7.5)
    stem = "figure_8_confidence_diagnostics"
    tidy = _tidy(data, outdir, stem)
    return _finish(fig, stem, export_callback, sources, root,
                   "At larger label budgets, lower confidence can coexist with higher error and selective risk.",
                   "Locked mean paired differences and hierarchical bootstrap 95% intervals are read "
                   "unchanged from the two prediction-analysis summaries (5 folds × 3 seeds).",
                   tidy_source_data=_rel(tidy, root), caption_notes="Calibrated confidence and risk "
                   "diagnostics. Differences are inverse-sqrt minus CE. Estonia 1% correctness effects, "
                   "Portugal 1% effects and Portugal 5% correctness effects span zero.")


def _quartiles(root: Path, outdir: Path, export_callback: Callable) -> dict:
    sources = [root / f"manuscript/source_data/{t}_prediction_analysis/class_frequency_quartiles.csv"
               for t in TARGETS]
    frames = []
    for target, path in zip(TARGETS, sources):
        frame = pd.read_csv(path, dtype={"ratio": str})
        assert len(frame) == 8 and not frame.duplicated(["ratio", "frequency_quartile"]).any()
        assert set(frame.ratio) == {"005", "010"}
        assert set(frame.frequency_quartile) == {1, 2, 3, 4}
        assert frame.grouping_rule.eq("within_ratio_fold_seed_qcut_duplicates_drop").all()
        for _, group in frame.groupby("ratio"):
            assert group.observations.sum() == (585 if target == "estonia" else 150)
        frame.insert(0, "target", target)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.65), sharey=True)
    fig.subplots_adjust(left=.11, right=.99, bottom=.30, top=.85, wspace=.18)
    for ax, target, panel in zip(axes, TARGETS, "ab"):
        frame = data[data.target.eq(target)]
        for ratio, color, marker, offset, dy in (("005", "#28708E", "o", -.10, 10),
                                                ("010", "#BC6657", "s", .10, -13)):
            group = frame[frame.ratio.eq(ratio)].sort_values("frequency_quartile")
            x = group.frequency_quartile.to_numpy() + offset
            y = 100 * group.mean_delta_f1.to_numpy()
            ax.scatter(x, y, c=color, marker=marker, s=28, label=f"{int(ratio)}%", zorder=3)
            for xx, yy, count in zip(x, y, group.observations):
                ax.annotate(f"n={count}", (xx, yy), xytext=(0, dy), textcoords="offset points",
                            ha="center", va="center", fontsize=7.5, color=color)
        ax.axhline(0, color="#888888", lw=.7, ls="--", zorder=0)
        ax.set(title=f"({panel}) {target.title()}", xlim=(.5, 4.5), ylim=(-6.8, 7.5))
        ax.set_xticks(range(1, 5), ["Q1", "Q2", "Q3", "Q4"])
        ax.grid(axis="y", alpha=.15, lw=.5)
        ax.set_xlabel("Training-frequency quartile", labelpad=5)
    axes[0].set_ylabel("Mean ΔF1 (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .025),
               ncol=2, title="Target label budget", title_fontsize=8, frameon=False,
               handletextpad=.3, columnspacing=1.4)
    stem = "figure_11_frequency_quartiles"
    tidy = _tidy(data, outdir, stem)
    return _finish(fig, stem, export_callback, sources, root,
                   "Inverse-sqrt redistributes class-level performance differently across frequency groups and targets.",
                   "Descriptive means over run–class observations. Quartiles are assigned separately "
                   "within each budget–fold–seed cell by qcut with duplicate boundaries dropped. "
                   "The n labels count run–class observations, not independent runs.",
                   tidy_source_data=_rel(tidy, root), caption_notes="Q1 is the rarest and Q4 the most common "
                   "training-frequency group. 1% is omitted because tied counts collapse quartile bins "
                   "in both targets. Means do not include classwise confidence intervals.")


_DISPLAY_NAMES = {
    "winter_common_soft_wheat": "Winter soft wheat",
    "spring_common_soft_wheat": "Spring soft wheat",
    "grain_maize_corn_popcorn": "Grain maize / corn",
    "legumes_dried_pulses_protein_crops": "Dried legumes / pulses",
    "aromatic_medicinal_culinary_plants_spices_herbs": "Aromatic / medicinal herbs",
    "legumes_harvested_green": "Green-harvested legumes",
    "pasture_meadow_grassland_grass": "Pasture / grassland",
    "hippophae_sea_buckthorns_seaberry": "Sea buckthorn",
    "vineyards_wine_vine_rebland_grapes": "Vineyards / grapes",
    "winter_rapeseed_rape": "Winter rapeseed",
    "spring_rapeseed_rape": "Spring rapeseed",
    "summer_rapeseed_rape": "Summer rapeseed",
    "fallow_land_not_crop": "Fallow land",
    "raspberry_raspberries": "Raspberries",
    "blackcurrant_cassis": "Blackcurrant",
    "not_known_and_other": "Unknown / other",
    "other_arable_land_crops": "Other arable crops",
    "alfalfa_lucerne": "Alfalfa / lucerne",
    "tree_wood_forest": "Trees / woodland",
    "orchards_fruits": "Orchard fruits",
}


def _all_classes(root: Path, outdir: Path, export_callback: Callable,
                 *, reuse_tidy: bool = False) -> dict:
    sources = [root / f"manuscript/source_data/{t}_prediction_analysis/class_effects_summary.csv"
               for t in TARGETS]
    name_path = root / "manuscript/source_data/target_class_names.csv"
    names = pd.read_csv(name_path, dtype={"hcat3_level6_code": str})
    assert not names.duplicated(["target", "hcat3_level6_code"]).any()
    frames = []
    for target, path, expected in zip(TARGETS, sources, (39, 10)):
        frame = pd.read_csv(path, dtype={"ratio": str, "class_id": str})
        assert not frame.duplicated(["ratio", "class_id"]).any()
        frame = frame[frame.ratio.eq("010")].copy()
        assert len(frame) == expected and frame.pairs.eq(15).all()
        target_names = names[names.target.eq(target)]
        assert len(target_names) == expected
        frame = frame.merge(target_names, left_on="class_id", right_on="hcat3_level6_code",
                            how="left", validate="one_to_one")
        assert frame.hcat3_level6_name.notna().all()
        frame["display_name"] = frame.hcat3_level6_name.map(
            lambda name: _DISPLAY_NAMES.get(name, name.replace("_", " ").capitalize()))
        frames.append(frame.sort_values("class_id").reset_index(drop=True))
    data = pd.concat(frames, ignore_index=True)
    assert len(data) == 49
    fig = plt.figure(figsize=(WIDTH_IN, 5.2))
    axes = [fig.add_axes([.38, .095, .17, .85]), fig.add_axes([.82, .65, .17, .295])]
    lim = max(abs(100 * data.mean_delta_f1).max() * 1.12, 12)
    for ax, frame, target, panel in zip(axes, frames, TARGETS, "ab"):
        means = 100 * frame.mean_delta_f1.to_numpy()
        y = np.arange(len(frame))
        colors = np.where(means > 0, "#28708E", np.where(means < 0, "#B86B4D", "#777777"))
        ax.axvline(0, color="#777777", ls="--", lw=.7, zorder=0)
        for yy, mean, color in zip(y, means, colors):
            ax.plot([0, mean], [yy, yy], color=color, lw=.9, alpha=.65, zorder=1)
        ax.scatter(means, y, c=colors, s=15, zorder=3)
        ax.set_yticks(y, frame.display_name.tolist())
        ax.tick_params(axis="y", length=0, pad=3, labelsize=8)
        ax.set(xlim=(-lim, lim), ylim=(len(frame)-.45, -.55),
               title=f"({panel}) {target.title()} ({len(frame)})")
        if target == "portugal":
            ax.title.set_position((.43, 1.0))
        ax.set_xticks([-10, 0, 10])
        ax.grid(axis="x", alpha=.18, lw=.5)
        ax.set_xlabel("Mean ΔF1 (pp)", labelpad=4)
    fig.text(.79, .53, "10% target label budget\n\n49 country–class entries\n15 paired runs per class\n\nDescriptive class means\nwithout classwise intervals",
             ha="center", va="top", fontsize=8, linespacing=1.5)
    fig.text(.79, .29, "Positive: inverse-sqrt higher\nNegative: CE higher", ha="center",
             fontsize=8, linespacing=1.5)
    # Ordering and scale identity are stated in the caption; keep the axis footer clear.
    stem = "figure_12_all_class_effects"
    if reuse_tidy:
        tidy = outdir / "source_data" / f"{stem}.csv"
        expected = data.to_csv(index=False, float_format="%.16g").encode("utf-8")
        assert tidy.read_bytes() == expected, "Registered Figure 12 tidy data changed."
    else:
        tidy = _tidy(data, outdir, stem)
    return _finish(fig, stem, export_callback, sources + [name_path], root,
                   "Class-level gains and losses coexist across 49 country–class entries, "
                   "including opposite maize effects across targets.",
                   "Each dot is the descriptive mean inverse-sqrt-minus-CE F1 over 15 matched runs "
                   "at 10% budget. Every target class is shown in ascending HCAT code order. "
                   "Display labels are compact aliases, with full canonical names in the tidy source data.",
                   tidy_source_data=_rel(tidy, root), caption_notes="The panels contain 39 Estonia and 10 "
                   "Portugal classes and use identical horizontal scales. Line segments connect a mean "
                   "to zero, not uncertainty endpoints. No inferential classwise intervals are claimed.")


def build_figures(root: Path, outdir: Path, export_callback: Callable) -> dict:
    """Build four locked-data figures, delegating all format exports to caller.

    ``export_callback(fig, stem)`` must return the generated-format hash mapping.
    Figure numbers in this module's keys preserve the delegated task identifiers.
    The filename stems carry the final manuscript figure numbers.
    """
    root, outdir = Path(root).resolve(), Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    configure_style()
    return {"Figure 9": _calibration(root, outdir, export_callback),
            "Figure 10": _diagnostics(root, outdir, export_callback),
            "Figure 11": _quartiles(root, outdir, export_callback),
            "Figure 12": _all_classes(root, outdir, export_callback)}
