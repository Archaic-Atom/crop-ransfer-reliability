#!/usr/bin/env python3
"""Reproduce the main-text figures from registered local data at native RS width."""

from __future__ import annotations

import hashlib
import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from rs_additional_figures import build_figures as build_additional
from rs_prediction_figures import build_figures as build_prediction
from rs_prediction_figures import _all_classes as build_all_class_figure
from rs_prediction_figures import configure_style as configure_prediction_style
from rs_completeness_assets import build_figures as build_completeness


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SCRIPT = ROOT / "scripts" / "build_submission_figures.py"
OUTPUT_DIR = ROOT / "manuscript" / "overleaf_rs" / "figures"
MANIFEST_PATH = ROOT / "manuscript" / "overleaf_rs" / "figure_source_manifest.json"

# MDPI v6 submit mode uses A4 paper with 5.87-cm left and 1.27-cm
# right margins, giving a 13.86-cm manuscript text block.
FINAL_WIDTH_MM = 138.6
TEX_PT_PER_INCH = 72.27
TEXT_WIDTH_TEX_PT = FINAL_WIDTH_MM / 25.4 * TEX_PT_PER_INCH
FINAL_WIDTH_IN = TEXT_WIDTH_TEX_PT / TEX_PT_PER_INCH
EDITORIAL_LABEL_SCRIPTS = {
    "scripts/build_submission_figures.py",
    "scripts/rs_prediction_figures.py",
    "scripts/build_rs_figures.py",
}
RANDOM_COMPARISON_CLAIM = (
    "Matched-random evaluation gives higher Estonia macro-F1 estimates under "
    "a protocol with changed test identities."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_generator():
    spec = importlib.util.spec_from_file_location("submission_figures", SOURCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SOURCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_editorial_labels_only(module, original_export, original_figure) -> None:
    """Re-export Figures 3 and 12 without rewriting registered scientific data."""
    existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    changed_figures = {"Figure 3", "Figure 12"}
    assert EDITORIAL_LABEL_SCRIPTS <= existing["input_files"].keys()
    unchanged_inputs = {
        name: expected for name, expected in existing["input_files"].items()
        if name not in EDITORIAL_LABEL_SCRIPTS
    }
    for name, expected in unchanged_inputs.items():
        assert sha256(ROOT / name) == expected, f"Registered input changed: {name}"
    for name, record in existing["figures"].items():
        assert set(record["hashes"]) == {"svg", "pdf", "tiff", "png"}
        for ext, expected in record["hashes"].items():
            path = OUTPUT_DIR / f"{record['stem']}.{ext}"
            assert sha256(path) == expected, f"Registered export changed: {name} {ext}"

    random_path = ROOT / "manuscript/source_data/figures/figure2_random_mixing_source_data.csv"
    random = pd.read_csv(random_path)
    assert len(random) == 6
    try:
        figure3_hashes = module.figure4(random)
    finally:
        module.plt.figure = original_figure
    configure_prediction_style()
    figure12 = build_all_class_figure(ROOT, OUTPUT_DIR, original_export, reuse_tidy=True)

    # Check data and the other twelve figure exports again before updating provenance.
    for name, expected in unchanged_inputs.items():
        assert sha256(ROOT / name) == expected, f"Registered input changed during export: {name}"
    for name, record in existing["figures"].items():
        if name not in changed_figures:
            for ext, expected in record["hashes"].items():
                assert sha256(OUTPUT_DIR / f"{record['stem']}.{ext}") == expected
    existing["figures"]["Figure 3"]["hashes"] = figure3_hashes
    existing["figures"]["Figure 3"]["claim"] = RANDOM_COMPARISON_CLAIM
    existing["figures"]["Figure 12"] = figure12
    for name in EDITORIAL_LABEL_SCRIPTS:
        existing["input_files"][name] = sha256(ROOT / name)
    existing["purpose"] = (
        "Remote Sensing MDPI v6 native-width figure export; editorial labels only "
        "for Figures 3 and 12 in this revision"
    )
    existing["editorial_label_revision"] = {
        "date": "2026-09-25",
        "figures": ["Figure 3", "Figure 12"],
        "scope": "Display labels and matching source claims only; scientific data unchanged.",
        "data_processing": "Read registered summaries; no training, bootstrap or new statistics.",
        "preserved_figures": 12,
        "verified_unchanged_inputs": len(unchanged_inputs),
    }
    MANIFEST_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"editorial_figures": sorted(changed_figures),
                      "unchanged_registered_inputs": len(unchanged_inputs),
                      "preserved_figure_exports": 48,
                      "new_exports": 8}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completeness-only", action="store_true",
                        help="Preserve verified Figures 1–12 and add/update Figures 13–14.")
    parser.add_argument("--editorial-labels-only", action="store_true",
                        help="Verify registered inputs/exports, then update only Figure 3 and 12 labels.")
    args = parser.parse_args()
    if args.completeness_only and args.editorial_labels_only:
        parser.error("Choose only one bounded export mode.")
    module = load_generator()
    module.FIG_DIR = OUTPUT_DIR
    module.WIDTH_IN = FINAL_WIDTH_IN
    module.configure_style()
    module.plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"]})
    original_export = module.export_figure
    if args.completeness_only:
        existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for name, record in existing["figures"].items():
            if int(name.split()[1]) <= 12:
                for ext, expected in record["hashes"].items():
                    assert sha256(OUTPUT_DIR / f"{record['stem']}.{ext}") == expected
        existing["figures"].update(build_completeness(ROOT, OUTPUT_DIR, original_export))
        register_completeness_inputs(existing)
        MANIFEST_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8", newline="\n")
        print(json.dumps({"figures": len(existing["figures"]), "preserved_existing_figures": 12}))
        return
    renamed_stems = {
        "figure_2_geographic_mixing_optimism": "figure_3_geographic_mixing_optimism",
        "figure_3_macro_f1_benchmark": "figure_4_macro_f1_benchmark",
        "figure_4_discrimination_reliability": "figure_6_discrimination_reliability",
    }

    def export_current_number(fig, stem):
        return original_export(fig, renamed_stems.get(stem, stem))

    module.export_figure = export_current_number
    # The original 190-mm panel used a long three-line label that became
    # crowded at the final journal width. Shorten only that display label; scientific
    # content and geometry remain unchanged.
    original_draw_box = module.draw_box

    def draw_box_with_compact_target_label(ax, xy, width, height, text, *args, **kwargs):
        if text == "Latvia\nsource pretraining":
            text = "Latvia\nsource"
            kwargs["fontsize"] = 5.7
        if text == "Reset target\nclassification head\nEstonia / Portugal":
            text = "Target\nhead"
            kwargs["fontsize"] = 5.7
        if text == "Adapt":
            text = "Adapt."
            kwargs["fontsize"] = 5.8
        if text == "Validate":
            text = "Val."
            kwargs["fontsize"] = 5.8
        if text == "Test":
            kwargs["fontsize"] = 5.8
        return original_draw_box(ax, xy, width, height, text, *args, **kwargs)

    module.draw_box = draw_box_with_compact_target_label

    # Leave the native width unchanged while trimming the two tallest canvases
    # enough for an MDPI float page plus caption. This changes layout, not
    # font size or data geometry along the horizontal comparison axis.
    original_figure = module.plt.figure

    def figure_with_ieee_height(*args, **kwargs):
        figsize = kwargs.get("figsize")
        if figsize is not None and len(figsize) == 2:
            height_map = {5.65: 4.15, 4.35: 3.05, 8.70: 6.85, 7.65: 5.55}
            kwargs["figsize"] = (figsize[0], height_map.get(round(figsize[1], 2), figsize[1]))
        return original_figure(*args, **kwargs)

    module.plt.figure = figure_with_ieee_height

    if args.editorial_labels_only:
        build_editorial_labels_only(module, original_export, original_figure)
        return

    strong = ROOT / "manuscript" / "source_data" / "strong_baselines"
    figure_data = ROOT / "manuscript" / "source_data" / "figures"
    grouped_path = strong / "strong_baseline_group_summary.csv"
    paired_path = strong / "strong_baseline_paired_vs_ce.csv"
    rankings_path = strong / "strong_baseline_method_rankings.csv"
    matrices_path = figure_data / "figure1_experiment_matrices.csv"
    folds_path = figure_data / "figure1_fold_rotation.csv"
    random_path = figure_data / "figure2_random_mixing_source_data.csv"

    grouped = pd.read_csv(grouped_path)
    paired = pd.read_csv(paired_path)
    rankings = pd.read_csv(rankings_path)
    matrices = pd.read_csv(matrices_path)
    folds = pd.read_csv(folds_path)
    random = pd.read_csv(random_path)

    assert len(grouped) == 360
    assert len(paired) == 300
    assert len(rankings) == 36
    assert len(matrices) == 5
    assert len(folds) == 10
    assert len(random) == 6

    # Compact long explanatory strings in Figure 1 so that the evidence map
    # remains readable at the narrower MDPI text block. No data or role labels
    # are changed.
    original_axes_text = Axes.text
    compact_text = {
        "Independent target regions and independently budgeted labels":
            "Spatially separate regions\nand label budgets",
        "Matched random control (Estonia)": "Matched-random control",
        "All five regions mixed within each member":
            "All regions mixed within each member",
        "Exact parcel universe and classwise member counts preserved":
            "Same parcel universe and\nclasswise member counts",
    }

    def axes_text_with_compact_labels(self, x, y, text, *args, **kwargs):
        if text == "Five rotations per country; three optimization seeds per fold and budget":
            text = "Five rotations per country; three seeds per fold and budget"
            y = 0.10
        replacement = compact_text.get(text, text)
        if replacement != text:
            kwargs["fontsize"] = min(float(kwargs.get("fontsize", 6.2)), 5.8)
        return original_axes_text(self, x, y, replacement, *args, **kwargs)

    Axes.text = axes_text_with_compact_labels
    try:
        figure1_hashes = module.figure1(matrices, folds)
    finally:
        Axes.text = original_axes_text

    figures = {
        "Figure 1": {"stem": "figure_1_evaluation_design", "hashes": figure1_hashes,
                     "inputs": [str(p.relative_to(ROOT)).replace("\\", "/") for p in [matrices_path, folds_path]],
                     "claim": "Spatially separate development and test regions with budgeted labels."},
        "Figure 3": {"stem": "figure_3_geographic_mixing_optimism", "hashes": module.figure4(random),
                     "inputs": [str(random_path.relative_to(ROOT)).replace("\\", "/")],
                     "claim": RANDOM_COMPARISON_CLAIM},
        "Figure 4": {"stem": "figure_4_macro_f1_benchmark", "hashes": module.figure2(grouped, paired, rankings),
                     "inputs": [str(p.relative_to(ROOT)).replace("\\", "/") for p in [grouped_path, paired_path, rankings_path]],
                     "claim": "Objective ranking varies with country and budget."},
        "Figure 6": {"stem": "figure_6_discrimination_reliability", "hashes": module.figure3(grouped, paired),
                     "inputs": [str(p.relative_to(ROOT)).replace("\\", "/") for p in [grouped_path, paired_path]],
                     "claim": "Discrimination improvements can carry reliability costs."},
    }
    module.plt.figure = original_figure
    figures.update(build_additional(ROOT, OUTPUT_DIR, original_export))
    prediction = build_prediction(ROOT, OUTPUT_DIR, original_export)
    figures["Figure 7"] = prediction.pop("Figure 9")
    figures["Figure 8"] = prediction.pop("Figure 10")
    figures.update(prediction)
    figures.update(build_completeness(ROOT, OUTPUT_DIR, original_export))
    assert len(figures) == 14
    figures = dict(sorted(figures.items(), key=lambda item: int(item[0].split()[1])))

    inputs = [
        grouped_path,
        paired_path,
        rankings_path,
        matrices_path,
        folds_path,
        random_path,
        SOURCE_SCRIPT,
        Path(__file__).resolve(),
        ROOT / "scripts/rs_additional_figures.py",
        ROOT / "scripts/rs_prediction_figures.py",
    ]
    for record in figures.values():
        inputs.extend(ROOT / p for p in record["inputs"])
        for key in ("chart_data", "tidy_source_data"):
            if key in record:
                inputs.append(ROOT / record[key])
    manifest = {
        "schema_version": "2.0",
        "purpose": "Remote Sensing MDPI v6 native-width figure export",
        "backend": "Python/matplotlib",
        "text_width_tex_pt": TEXT_WIDTH_TEX_PT,
        "final_width_mm": FINAL_WIDTH_MM,
        "latex_inclusion": "native size; no width or scale option",
        "input_files": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in inputs
        },
        "figures": figures,
    }
    register_completeness_inputs(manifest)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"output_dir": str(OUTPUT_DIR), "manifest": str(MANIFEST_PATH)}, indent=2))


def register_completeness_inputs(manifest: dict) -> None:
    path = ROOT / "manuscript/source_data/completeness/completeness_source_manifest.json"
    sources = json.loads(path.read_text(encoding="utf-8"))
    names = set(sources["source_inputs"]) | set(sources["outputs"])
    names.update({str(path.relative_to(ROOT)).replace("\\", "/"),
                  "scripts/rs_completeness_assets.py", "scripts/build_rs_figures.py"})
    for record in manifest["figures"].values():
        names.update(record["inputs"])
        for key in ("chart_data", "tidy_source_data"):
            if key in record:
                names.add(record[key])
    for name in names:
        manifest["input_files"][name] = sha256(ROOT / name)
    manifest["schema_version"] = "2.1"


if __name__ == "__main__":
    main()
