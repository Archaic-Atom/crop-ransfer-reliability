#!/usr/bin/env python3
"""Audit publication figure exports, source tables and locked claims using Python."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "manuscript" / "figures"
FIG_DATA = ROOT / "manuscript" / "source_data" / "figures"

FIGURES = {
    "figure_1_evaluation_design": (190.0, 5.65 * 25.4),
    "figure_2_geographic_mixing_optimism": (190.0, 4.35 * 25.4),
    "figure_3_macro_f1_benchmark": (190.0, 8.70 * 25.4),
    "figure_4_discrimination_reliability": (190.0, 7.65 * 25.4),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def close(a: float, b: float, tol: float = 1.5) -> bool:
    return abs(a - b) <= tol


def audit_exports() -> tuple[list[dict], list[Image.Image]]:
    records = []
    grayscale = []
    for stem, (width_mm, height_mm) in FIGURES.items():
        paths = {ext: FIG_DIR / f"{stem}.{ext}" for ext in ["svg", "pdf", "tiff", "png"]}
        for path in paths.values():
            if not path.is_file() or path.stat().st_size == 0:
                raise AssertionError(f"Missing or empty export: {path}")

        svg = paths["svg"].read_text(encoding="utf-8")
        text_nodes = svg.count("<text")
        if text_nodes < 10:
            raise AssertionError(f"SVG text is not sufficiently editable for {stem}: {text_nodes} text nodes")
        if not paths["pdf"].read_bytes().startswith(b"%PDF"):
            raise AssertionError(f"Invalid PDF header: {paths['pdf']}")

        png = Image.open(paths["png"]).convert("RGB")
        tiff = Image.open(paths["tiff"])
        expected_png = (round(width_mm / 25.4 * 300), round(height_mm / 25.4 * 300))
        expected_tiff = (round(width_mm / 25.4 * 600), round(height_mm / 25.4 * 600))
        if not (close(png.width, expected_png[0], 2) and close(png.height, expected_png[1], 2)):
            raise AssertionError(f"Unexpected PNG dimensions for {stem}: {png.size}, expected {expected_png}")
        if not (close(tiff.width, expected_tiff[0], 2) and close(tiff.height, expected_tiff[1], 2)):
            raise AssertionError(f"Unexpected TIFF dimensions for {stem}: {tiff.size}, expected {expected_tiff}")

        arr = np.asarray(png)
        edge = np.concatenate([arr[:2].reshape(-1, 3), arr[-2:].reshape(-1, 3), arr[:, :2].reshape(-1, 3), arr[:, -2:].reshape(-1, 3)])
        edge_nonwhite_fraction = float(np.mean(np.any(edge < 245, axis=1)))
        if edge_nonwhite_fraction > 0.01:
            raise AssertionError(f"Potential edge clipping in {stem}: {edge_nonwhite_fraction:.4f}")

        gray = ImageOps.grayscale(png)
        target_width = 1400
        gray = gray.resize((target_width, round(gray.height * target_width / gray.width)))
        canvas = Image.new("L", (target_width, gray.height + 45), 255)
        canvas.paste(gray, (0, 45))
        ImageDraw.Draw(canvas).text((16, 14), stem, fill=0)
        grayscale.append(canvas)
        records.append(
            {
                "figure": stem,
                "width_mm": width_mm,
                "height_mm": height_mm,
                "png_pixels": list(png.size),
                "tiff_pixels": list(tiff.size),
                "svg_text_nodes": text_nodes,
                "edge_nonwhite_fraction": edge_nonwhite_fraction,
                "sha256": {ext: sha256(path) for ext, path in paths.items()},
            }
        )
    return records, grayscale


def audit_source_data() -> dict:
    fig2 = pd.read_csv(FIG_DATA / "figure3_macro_f1_source_data.csv")
    fig2_pair = pd.read_csv(FIG_DATA / "figure3_macro_f1_paired_effects.csv")
    fig3 = pd.read_csv(FIG_DATA / "figure4_decision_map_source_data.csv")
    fig4 = pd.read_csv(FIG_DATA / "figure2_random_mixing_source_data.csv")
    folds = pd.read_csv(FIG_DATA / "figure1_fold_rotation.csv")
    matrices = pd.read_csv(FIG_DATA / "figure1_experiment_matrices.csv")

    assert len(folds) == 10
    assert len(matrices) == 5
    assert len(fig2) == 36
    assert len(fig2_pair) == 30
    assert len(fig3) == 150
    assert len(fig4) == 6
    assert (fig2.n_runs == 15).all()
    assert (fig2_pair.n_pairs == 15).all()
    assert (fig3.n_pairs == 15).all()
    assert (fig4.n_pairs == 15).all()
    assert fig4.hierarchical_ci95_lower.gt(0).all()

    focal_p5 = fig3[(fig3.target == "portugal") & (fig3.budget_percent == 5) & (fig3.candidate == "focal")].set_index("metric")
    expected_supported = {"macro_f1", "nll", "aurc", "brier"}
    actual_supported = set(focal_p5[focal_p5.interval_status == "supported improvement"].index)
    assert actual_supported == expected_supported, (actual_supported, expected_supported)
    assert focal_p5.loc["accuracy", "interval_status"] == "interval crosses zero"

    inv_p5 = fig3[(fig3.target == "portugal") & (fig3.budget_percent == 5) & (fig3.candidate == "inverse-sqrt")].set_index("metric")
    assert inv_p5.loc["macro_f1", "interval_status"] == "supported improvement"
    assert inv_p5.loc["nll", "interval_status"] == "supported degradation"
    assert inv_p5.loc["brier", "interval_status"] == "supported degradation"

    return {
        "fold_rows": len(folds),
        "experiment_matrix_rows": len(matrices),
        "figure2_absolute_rows": len(fig2),
        "figure2_paired_rows": len(fig2_pair),
        "figure3_metric_effect_rows": len(fig3),
        "figure4_random_rows": len(fig4),
        "focal_portugal_5_supported_improvements": sorted(actual_supported),
        "random_macro_f1_all_ci_lower_above_zero": True,
    }


def save_grayscale_contact_sheet(images: list[Image.Image]) -> Path:
    gap = 24
    width = max(image.width for image in images)
    height = sum(image.height for image in images) + gap * (len(images) - 1)
    sheet = Image.new("L", (width, height), 235)
    y = 0
    for image in images:
        sheet.paste(image, (0, y))
        y += image.height + gap
    path = FIG_DIR / "qa_grayscale_contact_sheet.png"
    sheet.save(path, dpi=(150, 150))
    return path


def main() -> None:
    exports, grayscale = audit_exports()
    sources = audit_source_data()
    gray_path = save_grayscale_contact_sheet(grayscale)
    report = {
        "schema_version": "1.0",
        "backend_exclusivity": "Python-only drawing, preview, export and QA",
        "status": "pass",
        "export_checks": exports,
        "source_data_checks": sources,
        "grayscale_contact_sheet": str(gray_path.relative_to(ROOT)).replace("\\", "/"),
        "manual_visual_review_required": [
            "readability at final 190-mm width",
            "panel-label and legend placement",
            "absence of misleading color or marker semantics",
            "cross-panel alignment and whitespace",
        ],
    }
    out = FIG_DATA / "figure_qa_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
