#!/usr/bin/env python
"""Build and validate Nature-style Supplementary Fig. 4 from audited source data."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader


OUT = Path(__file__).resolve().parent
AUDIT_SCRIPT = OUT / "audit_real5d_pipeline.py"
SURFACES = ["PE", "PP", "PET", "PVC", "nylon", "PMMA"]
DESCRIPTORS = ["gamma_d", "gamma_p", "delta_D", "delta_P", "delta_H"]
LABELS = [r"$\gamma_d$", r"$\gamma_p$", r"$\delta_D$", r"$\delta_P$", r"$\delta_H$"]
SURFACE_COLORS = {
    "PE": "#4C78A8",
    "PP": "#72A0C1",
    "PET": "#D97757",
    "PVC": "#B85C72",
    "nylon": "#65A46E",
    "PMMA": "#9A7BB5",
}
FAMILY_COLORS = {
    "polyolefin": "#DCE8F2",
    "polyester": "#F7DDD3",
    "halogenated vinyl polymer": "#EFDDE3",
    "polyamide": "#DDEEDF",
    "poly(methacrylate)": "#E9E1F1",
}
FAMILY_MARKERS = {
    "polyolefin": "o",
    "polyester": "s",
    "halogenated vinyl polymer": "^",
    "polyamide": "D",
    "poly(methacrylate)": "P",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8.4,
        "axes.labelsize": 9.0,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.65,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "svg.hashsalt": "supplementary-figure-4-real5d",
    }
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def panel_label(ax, label: str, x: float = -0.16, y: float = 1.10) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        clip_on=False,
    )


def clean_axis(ax, grid_axis: str | None = None) -> None:
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E5E7E9", lw=0.45, zorder=0)
        ax.set_axisbelow(True)


def read_sources() -> dict[str, pd.DataFrame]:
    files = {
        "raw": "source_data_suppfig4_raw_descriptors.csv",
        "scaled": "source_data_suppfig4_scaled_descriptors.csv",
        "projection": "source_data_suppfig4_projection_coordinates.csv",
        "scores": "source_data_suppfig4_pca_scores.csv",
        "loadings": "source_data_suppfig4_pca_loadings.csv",
        "loso_norm": "source_data_suppfig4_loso_normalization.csv",
        "distance": "source_data_suppfig4_loso_distance.csv",
        "family": "source_data_suppfig4_family_annotations.csv",
    }
    data = {}
    for key, filename in files.items():
        path = OUT / filename
        if not path.exists():
            raise FileNotFoundError(path)
        data[key] = pd.read_csv(path)
    return data


def draw_vector_colorbar(ax, cmap, orientation: str, label: str) -> None:
    n = 32
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for i in range(n):
        frac = i / (n - 1)
        if orientation == "vertical":
            rect = mpl.patches.Rectangle((0, i / n), 1, 1 / n + 0.002, facecolor=cmap(frac), edgecolor="none")
        else:
            rect = mpl.patches.Rectangle((i / n, 0), 1 / n + 0.002, 1, facecolor=cmap(frac), edgecolor="none")
        ax.add_patch(rect)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_visible(True)
    if orientation == "vertical":
        ax.set_xticks([])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.yaxis.tick_right()
        ax.set_ylabel(label, fontsize=7.8, rotation=90, labelpad=8)
    else:
        ax.set_yticks([])
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel(label, fontsize=7.6, labelpad=1)
    ax.tick_params(labelsize=7.4, width=0.5, length=2)

def draw_cell_grid(ax, values: np.ndarray, cmap, norm, edgecolor="white", lw=0.7):
    x = np.arange(values.shape[1] + 1)
    y = np.arange(values.shape[0] + 1)
    mesh = ax.pcolormesh(
        x,
        y,
        values,
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors=edgecolor,
        linewidth=lw,
        rasterized=False,
    )
    ax.set_xlim(0, values.shape[1])
    ax.set_ylim(values.shape[0], 0)
    return mesh


def draw_panel_a(ax, raw: pd.DataFrame) -> None:
    panel_label(ax, "a", x=-0.18, y=1.10)
    raw = raw.set_index("surface").loc[SURFACES].reset_index()
    matrix = raw[DESCRIPTORS].to_numpy(float)
    mins = matrix.min(axis=0)
    spans = matrix.max(axis=0) - mins
    visual = (matrix - mins) / spans
    mesh = draw_cell_grid(ax, visual, mpl.colormaps["Blues"], Normalize(0, 1))
    ax.set_xticks(np.arange(5) + 0.5, LABELS)
    ax.set_yticks(np.arange(6) + 0.5, SURFACES)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", pad=18)
    for i in range(6):
        for j in range(5):
            value = matrix[i, j]
            color = "white" if visual[i, j] > 0.63 else "#222222"
            ax.text(j + 0.5, i + 0.5, f"{value:.1f}", ha="center", va="center", color=color, fontsize=7.8)



    family_ax = ax.inset_axes([-0.052, 0.0, 0.024, 1.0])
    family_ax.set_xlim(0, 1)
    family_ax.set_ylim(6, 0)
    for i, family in enumerate(raw["chemical_family"]):
        family_ax.add_patch(
            mpl.patches.Rectangle((0, i), 1, 1, facecolor=FAMILY_COLORS[family], edgecolor="white", lw=0.6)
        )
    family_ax.set_xticks([])
    family_ax.set_yticks([])
    for spine in family_ax.spines.values():
        spine.set_visible(False)

    cax = ax.inset_axes([1.03, 0.12, 0.035, 0.70])
    draw_vector_colorbar(cax, mpl.colormaps["Blues"], "vertical", "Column-scaled value")



def direct_labels(ax, x, y, labels, offsets):
    for xi, yi, label in zip(x, y, labels):
        dx, dy = offsets[label]
        ax.annotate(
            label,
            (xi, yi),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.1,
            color=SURFACE_COLORS[label],
            fontweight="bold",
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
        )


def draw_panel_b(ax_left, ax_right, projection: pd.DataFrame) -> None:
    panel_label(ax_left, "b", x=-0.18, y=1.10)
    projection = projection.set_index("surface").loc[SURFACES].reset_index()
    for _, row in projection.iterrows():
        ax_left.scatter(
            row["gamma_d"],
            row["gamma_p"],
            s=30,
            marker=row["marker"],
            facecolor=row["surface_color"],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )

    ax_left.set_xlabel("Dispersive surface energy, " + r"$\gamma_d$" + "\n" + r"(mN m$^{-1}$)")
    ax_left.set_ylabel(r"Polar surface energy, $\gamma_p$ (mN m$^{-1}$)")
    ax_left.set_xlim(25.5, 39.2)
    ax_left.set_ylim(-0.7, 11.0)
    clean_axis(ax_left, "both")

    delta_d = projection["delta_D"].to_numpy(float)
    sizes = 24 + 22 * (delta_d - delta_d.min()) / (delta_d.max() - delta_d.min())
    for idx, row in projection.iterrows():
        ax_right.scatter(
            row["delta_P"],
            row["delta_H"],
            s=sizes[idx],
            marker=row["marker"],
            facecolor=row["surface_color"],
            edgecolor="#333333",
            linewidth=0.55 + 0.5 * (delta_d[idx] - delta_d.min()) / (delta_d.max() - delta_d.min()),
            zorder=3,
        )

    ax_right.set_xlabel("Hansen polar parameter, " + r"$\delta_P$" + "\n" + r"(MPa$^{0.5}$)")
    ax_right.set_ylabel(r"Hansen H-bonding parameter, $\delta_H$ (MPa$^{0.5}$)")
    ax_right.set_xlim(-0.7, 11.8)
    ax_right.set_ylim(-0.4, 16.0)
    clean_axis(ax_right, "both")
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=row["marker"],
            linestyle="none",
            markerfacecolor=row["surface_color"],
            markeredgecolor="#444444",
            markeredgewidth=0.55,
            markersize=5.0,
            label=row["surface"],
        )
        for _, row in projection.iterrows()
    ]
    ax_right.legend(
        handles=legend_handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(-0.32, -0.29),
        columnspacing=0.9,
        handletextpad=0.35,
    )

def draw_panel_c(ax, scores: pd.DataFrame, loadings: pd.DataFrame) -> None:
    panel_label(ax, "c", x=-0.16, y=1.08)
    scores = scores.set_index("surface").loc[SURFACES].reset_index()
    explained1 = float(scores["explained_variance_PC1"].iloc[0])
    explained2 = float(scores["explained_variance_PC2"].iloc[0])
    for _, row in scores.iterrows():
        surface = row["surface"]
        ax.scatter(
            row["PC1"],
            row["PC2"],
            s=38,
            marker=FAMILY_MARKERS[row["chemical_family"]],
            facecolor=SURFACE_COLORS[surface],
            edgecolor="white",
            linewidth=0.65,
            zorder=4,
        )

    xspan = max(scores["PC1"].max() - scores["PC1"].min(), 1e-6)
    yspan = max(scores["PC2"].max() - scores["PC2"].min(), 1e-6)
    arrow_scale = 0.38 * min(xspan, yspan)
    loading_offsets = {
        "gamma_d": (-16, 10),
        "gamma_p": (13, -13),
        "delta_D": (14, 7),
        "delta_P": (-14, -13),
        "delta_H": (10, 14),
    }
    for _, row in loadings.iterrows():
        x = float(row["PC1_loading"]) * arrow_scale
        y = float(row["PC2_loading"]) * arrow_scale
        ax.annotate(
            "",
            xy=(x, y),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": "#777777", "lw": 0.75, "mutation_scale": 7},
            zorder=2,
        )
        ax.annotate(
            row["descriptor"],
            (x, y),
            xytext=loading_offsets[row["descriptor"]],
            textcoords="offset points",
            color="#666666",
            fontsize=7.2,
            ha="center",
            va="center",
        )
    ax.axhline(0, color="#D5D8DA", lw=0.55, zorder=0)
    ax.axvline(0, color="#D5D8DA", lw=0.55, zorder=0)
    ax.set_xlabel(f"PC1 ({explained1:.1%})")
    ax.set_ylabel(f"PC2 ({explained2:.1%})")

    clean_axis(ax)



def flow_box(ax, y, text, facecolor):
    box = mpl.patches.FancyBboxPatch(
        (0.03, y - 0.095),
        0.94,
        0.19,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor="#A0A4A8",
        lw=0.7,
    )
    ax.add_patch(box)
    ax.text(0.50, y, text, ha="center", va="center", fontsize=6.8, linespacing=1.05)


def draw_panel_d(ax_flow, ax_heat, ax_dist, scaled: pd.DataFrame, distance: pd.DataFrame) -> None:
    panel_label(ax_flow, "d", x=-0.20, y=1.08)
    ax_flow.set_xlim(0, 1)
    ax_flow.set_ylim(0, 1)
    ax_flow.axis("off")

    flow_box(ax_flow, 0.78, "Raw Real-5D", "#F5F6F7")
    flow_box(ax_flow, 0.50, "Fixed scaling", "#E6F0F5")
    flow_box(ax_flow, 0.22, "Surface encoder", "#E5EFE9")
    for y1, y2 in [(0.68, 0.60), (0.40, 0.32)]:
        ax_flow.annotate(
            "",
            xy=(0.50, y2),
            xytext=(0.50, y1),
            arrowprops={"arrowstyle": "-|>", "color": "#666666", "lw": 0.8, "mutation_scale": 7},
        )


    scaled = scaled.set_index("surface").loc[SURFACES].reset_index()
    value_cols = [f"{d}_value" for d in DESCRIPTORS]
    matrix = scaled[value_cols].to_numpy(float)
    mesh = draw_cell_grid(ax_heat, matrix, mpl.colormaps["YlGnBu"], Normalize(0, 1))
    ax_heat.set_xticks(np.arange(5) + 0.5, LABELS)
    ax_heat.set_yticks(np.arange(6) + 0.5, SURFACES)
    ax_heat.tick_params(length=0)


    cax = ax_heat.inset_axes([0.02, -0.12, 0.72, 0.032])
    draw_vector_colorbar(cax, mpl.colormaps["YlGnBu"], "horizontal", "Fixed-scaled value")

    distance = distance.set_index("held_out_surface").loc[SURFACES].reset_index()
    y = np.arange(6)
    vals = distance["euclidean_z_distance"].to_numpy(float)
    ax_dist.barh(y, vals, color=[SURFACE_COLORS[s] for s in SURFACES], height=0.52)
    ax_dist.set_ylim(5.5, -0.5)
    ax_dist.set_yticks([])
    ax_dist.set_xlabel("Distance")

    ax_dist.set_xlim(0, max(vals) * 1.23)
    ax_dist.set_xticks([0, round(max(vals), 1)])

    clean_axis(ax_dist, "x")



def write_caption() -> None:
    caption = (
        "Supplementary Fig. 4 | Physicochemical surface descriptors define the material coordinate system for transfer. "
        "a, Raw Real-5D descriptor values for PE, PP, PET, PVC, nylon and PMMA. The surface-energy components gamma_d "
        "and gamma_p are reported in mN m^-1, equivalent to mJ m^-2, whereas the Hansen parameters delta_D, delta_P "
        "and delta_H are reported in MPa^0.5. Cell colours are scaled independently within each descriptor only for "
        "visualization; annotated values remain on their original physical scales. The adjacent strip denotes predefined "
        "chemical-family annotations and does not represent learned expert assignments. b, Physically interpretable "
        "projections of dispersive versus polar surface energy (left) and Hansen polar versus hydrogen-bonding parameters "
        "(right). Marker outline and size encode delta_D. The projections describe continuous material coordinates and are "
        "not used to infer statistically significant clusters. c, Principal-component projection of the six fixed-scaled "
        "Real-5D vectors used by the surface encoder. The analysis was centred without additional unit-variance "
        "standardization; arrows show descriptor loadings. PC1 and PC2 explain 81.2% and 11.3% of the variance, "
        "respectively. Because only six material vectors are available, the projection is descriptive rather than "
        "inferential. d, Audited descriptor preprocessing pathway, fixed-scaled model inputs and diagnostic "
        "leave-one-surface-out distances. Raw descriptors are divided by fixed reference values [40, 15, 25, 20, 20] "
        "before entering the surface encoder. The frozen model does not apply fold-specific training-surface "
        "z-standardization to these descriptors. Each leave-one-surface-out distance is calculated after standardizing the "
        "held-out vector against the other five surfaces; these distances are diagnostic only and are not model inputs. "
        "Neural-network layer normalization and "
        "interaction-score target normalization are distinct from physical descriptor scaling. Real-5D provides a shared "
        "continuous coordinate system for transfer but is not a complete representation of surface chemistry."
    )
    (OUT / "Supplementary_Fig4_caption.txt").write_text(caption + "\n", encoding="utf-8")

def validate_outputs(data: dict[str, pd.DataFrame]) -> dict:
    raw = data["raw"].set_index("surface").loc[SURFACES]
    scaled = data["scaled"].set_index("surface").loc[SURFACES]
    divisors = np.asarray([40, 15, 25, 20, 20], dtype=float)
    raw_matrix = raw[DESCRIPTORS].to_numpy(float)
    scaled_matrix = scaled[[f"{d}_value" for d in DESCRIPTORS]].to_numpy(float)
    np.testing.assert_allclose(scaled_matrix, raw_matrix / divisors, atol=1e-3, rtol=0)

    scores = data["scores"].set_index("surface").loc[SURFACES]
    loadings = data["loadings"].set_index("descriptor").loc[DESCRIPTORS]
    x = scaled_matrix
    loading_matrix = loadings[["PC1_loading", "PC2_loading"]].to_numpy()
    recomputed_scores = (x - x.mean(axis=0)) @ loading_matrix
    np.testing.assert_allclose(
        recomputed_scores,
        scores[["PC1", "PC2"]].to_numpy(),
        atol=1e-12,
        rtol=0,
    )

    png_path = OUT / "Supplementary_Fig4.png"
    svg_path = OUT / "Supplementary_Fig4.svg"
    pdf_path = OUT / "Supplementary_Fig4.pdf"
    with Image.open(png_path) as image:
        png_pixels = image.size
        png_dpi = image.info.get("dpi", (0, 0))
    svg_text = svg_path.read_text(encoding="utf-8")
    svg_editable = "<text" in svg_text
    reader = PdfReader(str(pdf_path))
    image_xobjects = []
    for page_i, page in enumerate(reader.pages):
        resources = page.get("/Resources", {})
        xobjects = resources.get("/XObject", {}) if resources else {}
        if hasattr(xobjects, "get_object"):
            xobjects = xobjects.get_object()
        for name, obj in (xobjects.items() if hasattr(xobjects, "items") else []):
            target = obj.get_object()
            if target.get("/Subtype") == "/Image":
                image_xobjects.append(f"page{page_i + 1}:{name}")
    checks = {
        "raw_to_scaled_reconstruction": True,
        "pca_score_reconstruction": True,
        "surface_order": list(raw.index) == SURFACES,
        "no_ps": "PS" not in set(raw.index),
        "loso_normalization_not_applicable_recorded": data["loso_norm"]["status"].iloc[0]
        == "not applicable to the frozen model",
        "diagnostic_distance_role": bool((data["distance"]["distance_role"] == "diagnostic_only").all()),
        "routing_not_assigned": bool((data["family"]["routing_group_role"] == "not_assigned").all()),
        "svg_has_editable_text": svg_editable,
        "pdf_single_page": len(reader.pages) == 1,
        "pdf_image_xobjects": image_xobjects,
        "pdf_is_vector_only": len(image_xobjects) == 0,
        "png_pixels": list(png_pixels),
        "png_dpi": list(png_dpi),
        "png_is_600dpi": all(abs(v - 600) < 1 for v in png_dpi),
    }
    checks["all_passed"] = all(
        value is True
        for key, value in checks.items()
        if key
        not in {
            "pdf_image_xobjects",
            "png_pixels",
            "png_dpi",
        }
    )
    if not checks["all_passed"]:
        raise AssertionError(checks)
    (OUT / "Supplementary_Fig4_validation.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    return checks


def build_figure(run_audit: bool = True) -> dict:
    if run_audit:
        subprocess.run([sys.executable, str(AUDIT_SCRIPT)], check=True, cwd=OUT)
    data = read_sources()

    fig = plt.figure(figsize=(180 / 25.4, 180 / 25.4))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.975,
        bottom=0.080,
        top=0.955,
        wspace=0.32,
        hspace=0.52,
        height_ratios=[1.0, 1.0],
    )

    ax_a = fig.add_subplot(grid[0, 0])
    draw_panel_a(ax_a, data["raw"])

    grid_b = grid[0, 1].subgridspec(1, 2, wspace=0.52)
    ax_b1 = fig.add_subplot(grid_b[0, 0])
    ax_b2 = fig.add_subplot(grid_b[0, 1])
    draw_panel_b(ax_b1, ax_b2, data["projection"])

    ax_c = fig.add_subplot(grid[1, 0])
    draw_panel_c(ax_c, data["scores"], data["loadings"])

    grid_d = grid[1, 1].subgridspec(1, 3, width_ratios=[1.38, 2.05, 0.62], wspace=0.62)
    ax_d1 = fig.add_subplot(grid_d[0, 0])
    ax_d2 = fig.add_subplot(grid_d[0, 1])
    ax_d3 = fig.add_subplot(grid_d[0, 2])
    draw_panel_d(ax_d1, ax_d2, ax_d3, data["scaled"], data["distance"])

    for ext in ["svg", "pdf", "png"]:
        if ext == "pdf":
            metadata = {
                "Creator": "matplotlib",
                "CreationDate": datetime(2000, 1, 1, tzinfo=timezone.utc),
                "ModDate": datetime(2000, 1, 1, tzinfo=timezone.utc),
            }
        elif ext == "svg":
            metadata = {"Date": None, "Creator": "matplotlib"}
        else:
            metadata = {"Software": "matplotlib"}
        fig.savefig(
            OUT / f"Supplementary_Fig4.{ext}",
            dpi=600 if ext == "png" else None,
            metadata=metadata,
        )
    plt.close(fig)
    write_caption()
    validation = validate_outputs(data)
    with (OUT / "Supplementary_Fig4_run.log").open("a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now(timezone.utc).isoformat()} figure build complete\n")
        handle.write(f"figure validation all_passed={validation['all_passed']}\n")
    return {
        "figure": str((OUT / "Supplementary_Fig4.png").resolve()),
        "validation": validation,
        "hashes": {
            ext: sha256(OUT / f"Supplementary_Fig4.{ext}") for ext in ["svg", "pdf", "png"]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-audit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build_figure(run_audit=not args.skip_audit), indent=2))














