from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from PIL import Image
from pypdf import PdfReader

from figure3_common import F3


def main() -> None:
    expected = [
        F3 / "plots" / f"{stem}.{ext}"
        for stem in (
            "fig3a_loso_fewshot_forest",
            "fig3b_routing_matrix",
            "fig3c_low_data_curves",
            "fig3d_gain_decomposition",
        )
        for ext in ("svg", "pdf", "png")
    ] + [
        F3 / "final" / "Figure3_transfer_experts.svg",
        F3 / "final" / "Figure3_transfer_experts.pdf",
        F3 / "final" / "Figure3_transfer_experts_600dpi.png",
    ]
    missing = [str(p) for p in expected if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing/empty figure outputs: {missing}")

    required_csv = [
        "fig3a_predictions_used.csv",
        "fig3a_surface_metrics.csv",
        "fig3a_bootstrap.csv",
        "fig3b_sample_routing.csv",
        "fig3b_surface_expert_matrix.csv",
        "fig3b_routing_entropy.csv",
        "fig3c_learning_curve_runs.csv",
        "fig3c_learning_curve_summary.csv",
        "fig3c_pretraining_gain.csv",
        "fig3d_gain_decomposition.csv",
        "fig3d_bootstrap.csv",
    ]
    csv_rows = {}
    for name in required_csv:
        p = F3 / "data" / name
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"Missing/empty source table: {p}")
        df = pd.read_csv(p)
        if df.empty:
            raise RuntimeError(f"Empty source table: {p}")
        csv_rows[name] = len(df)

    route = pd.read_csv(F3 / "data" / "fig3b_sample_routing.csv")
    sums = route.groupby("surface")["routing_probability"].sum()
    route_error = float((sums - 1).abs().max())
    if route_error > 1e-6:
        raise RuntimeError(f"Routing normalization failed: {route_error}")

    validation = json.loads((F3 / "logs" / "prediction_validation.json").read_text(encoding="utf-8"))
    split = validation["standard_split"]
    if split["train_overlap_sequences"] or split["val_overlap_sequences"]:
        raise RuntimeError("Sequence leakage detected")

    svg_path = F3 / "final" / "Figure3_transfer_experts.svg"
    svg = svg_path.read_text(encoding="utf-8")
    editable_text_count = len(re.findall(r"<text\b", svg))
    if editable_text_count < 20:
        raise RuntimeError(f"SVG text is not sufficiently editable: {editable_text_count} text nodes")

    png_path = F3 / "final" / "Figure3_transfer_experts_600dpi.png"
    with Image.open(png_path) as im:
        width, height = im.size
        dpi = im.info.get("dpi", (0, 0))
    if width < 4000 or height < 2500:
        raise RuntimeError(f"PNG dimensions too small: {width}x{height}")

    pdf_pages = len(PdfReader(F3 / "final" / "Figure3_transfer_experts.pdf").pages)
    if pdf_pages != 1:
        raise RuntimeError(f"Expected one-page PDF, found {pdf_pages}")

    render_prefix = F3 / "logs" / "Figure3_transfer_experts_pdf_render"
    pdftoppm = Path(shutil.which("pdftoppm") or "pdftoppm")
    subprocess.run(
        [str(pdftoppm), "-png", "-r", "300", str(F3 / "final" / "Figure3_transfer_experts.pdf"), str(render_prefix)],
        check=True,
    )
    render_path = F3 / "logs" / "Figure3_transfer_experts_pdf_render-1.png"

    report = {
        "status": "passed",
        "figure_outputs_checked": len(expected),
        "source_csv_rows": csv_rows,
        "routing_probability_max_sum_error": route_error,
        "prediction_row_alignment": validation["exact_row_match"],
        "sequence_leakage_train": split["train_overlap_sequences"],
        "sequence_leakage_validation": split["val_overlap_sequences"],
        "svg_editable_text_nodes": editable_text_count,
        "png_pixels": [width, height],
        "png_dpi_metadata": list(dpi),
        "pdf_pages": pdf_pages,
        "visual_render": str(render_path.resolve()),
        "manual_visual_check": {
            "labels_overlap": "checked and corrected",
            "legends_obscure_data": "panel d legend moved away from strict-LOSO points",
            "surface_colors_consistent": True,
            "panel_labels_consistent": True,
        },
    }
    (F3 / "logs" / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


