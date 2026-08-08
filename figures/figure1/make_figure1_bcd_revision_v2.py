#!/usr/bin/env python
"""Rebuild the retained Figure 1 panels from existing source-data only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image


OUT = Path(__file__).resolve().parent
SOURCE = OUT / "source_data"
PANELS = OUT / "panels"
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
SURFACE_COLORS = {
    "PE": "#4C78A8",
    "PP": "#72A0C1",
    "PET": "#D97757",
    "PVC": "#B85C72",
    "NYLON": "#65A46E",
    "PMMA": "#9A7BB5",
}
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "axes.titlesize": 7.2,
        "axes.labelsize": 6.8,
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
        "legend.fontsize": 5.9,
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
    }
)


def read_data() -> dict[str, pd.DataFrame]:
    paths = {
        "counts": "fig1c_surface_counts.csv",
        "anchors": "fig1c_matched_anchor_scores.csv",
        "pred": "fig1d_train32_predictions.csv",
        "metrics": "fig1d_train32_metrics.csv",
        "macro": "fig1d_fewshot_macro.csv",
        "surface": "fig1d_fewshot_surface.csv",
        "position": "fig1e_position_enrichment.csv",
        "classes": "fig1e_residue_class_summary.csv",
    }
    data = {}
    for key, name in paths.items():
        path = SOURCE / name
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError(f"Empty source-data file: {path}")
        data[key] = frame
    if "Score" not in data["pred"] or "predicted_score" not in data["pred"]:
        raise AssertionError("Observed/predicted columns are missing")
    if np.array_equal(
        data["pred"]["Score"].to_numpy(),
        data["pred"]["predicted_score"].to_numpy(),
    ):
        raise AssertionError("Observed and predicted values are identical")
    return data


def clean_axis(ax, grid_axis: str | None = None) -> None:
    ax.spines["left"].set_color("#4A4A4A")
    ax.spines["bottom"].set_color("#4A4A4A")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E3E6E8", lw=0.5, zorder=0)
        ax.set_axisbelow(True)


def panel_label(subfig, text: str) -> None:
    subfig.text(
        0.005,
        0.995,
        text,
        transform=subfig.transSubfigure,
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="bold",
    )


def draw_atlas(ax, counts: pd.DataFrame) -> None:
    values = counts.set_index("surface").loc[SURFACES]
    y = np.arange(len(SURFACES))
    ax.barh(
        y,
        values["all_pair_count"] / 1000,
        color=[SURFACE_COLORS[s] for s in SURFACES],
        height=0.56,
        zorder=2,
    )
    ax.scatter(
        values["unique_sequence_count"] / 1000,
        y,
        s=13,
        facecolor="white",
        edgecolor="#2E3436",
        lw=0.65,
        zorder=3,
    )
    ax.set_yticks(y, SURFACES)
    ax.invert_yaxis()
    ax.set_xlabel("Pairs (thousands); open circle = unique")
    ax.set_title("Peptide-material atlas", loc="left", fontweight="bold", pad=3)
    ax.set_xlim(0, 760)
    ax.set_xticks([0, 200, 400, 600])
    clean_axis(ax, "x")


def draw_matched_response(ax, anchors: pd.DataFrame, fig) -> None:
    matrix = anchors[[f"{s}_row_z" for s in ["PE", "PP", "PET"]]].to_numpy()
    image = ax.imshow(
        matrix,
        aspect="auto",
        cmap="coolwarm",
        vmin=-2,
        vmax=2,
        interpolation="nearest",
    )
    ax.set_xticks(range(3), ["PE", "PP", "PET"])
    ax.set_yticks([])
    ax.set_ylabel("64 matched peptides")
    ax.set_title("Matched response profiles", loc="left", fontweight="bold", pad=3)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.038, pad=0.025)
    colorbar.set_label("Row z-score", fontsize=5.8)
    colorbar.ax.tick_params(labelsize=5.3, length=2)
    range_ax = ax.inset_axes([1.055, 0, 0.026, 1])
    response_range = anchors["response_range"].to_numpy()
    range_ax.imshow(
        response_range[:, None],
        aspect="auto",
        cmap="Greys",
        vmin=0,
        vmax=max(float(response_range.max()), 1.0),
    )
    range_ax.set_xticks([])
    range_ax.set_yticks([])
    range_ax.set_title(r"$\Delta$", fontsize=6.0, pad=1)
    for spine in range_ax.spines.values():
        spine.set_visible(False)


def draw_prediction_density(
    subfig,
    subspec,
    pred: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    density_grid = GridSpecFromSubplotSpec(
        1,
        3,
        subplot_spec=subspec,
        width_ratios=[1.0, 0.055, 0.22],
        wspace=0.14,
    )
    ax = subfig.add_subplot(density_grid[0, 0])
    cax = subfig.add_subplot(density_grid[0, 1])
    marginal = subfig.add_subplot(density_grid[0, 2], sharey=ax)

    minimum = min(pred["Score"].min(), pred["predicted_score"].min())
    maximum = max(pred["Score"].max(), pred["predicted_score"].max())
    padding = 0.025 * (maximum - minimum)
    limits = (minimum - padding, maximum + padding)
    density = ax.hexbin(
        pred["Score"],
        pred["predicted_score"],
        gridsize=72,
        extent=(limits[0], limits[1], limits[0], limits[1]),
        bins="log",
        mincnt=1,
        cmap="viridis",
        linewidths=0,
        rasterized=True,
    )
    ax.plot(limits, limits, color="#555555", ls="--", lw=0.7, zorder=4)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed score")
    ax.set_ylabel("Predicted score")
    ax.set_title("Surface-aware prediction", loc="left", fontweight="bold", pad=3)
    overall = metrics[metrics["surface"].eq("overall")].iloc[0]
    ax.text(
        0.04,
        0.96,
        (
            f"$R^2$ = {overall.R2:.3f}\n"
            f"RMSE = {overall.RMSE:.2f}\n"
            f"MAE = {overall.MAE:.2f}\n"
            f"$N$ = {int(overall.N):,}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.8,
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": "#B7BCC0",
            "linewidth": 0.45,
            "alpha": 0.92,
        },
    )
    clean_axis(ax, "both")

    colorbar = subfig.colorbar(density, cax=cax)
    colorbar.set_label("" )
    cax.set_title("hexbin\ncount", fontsize=4.8, pad=2)
    colorbar.ax.tick_params(labelsize=5.0, length=2, labelleft=True, labelright=False)
    colorbar.ax.yaxis.set_ticks_position("left")

    histogram, edges = np.histogram(
        pred["predicted_score"].to_numpy(),
        bins=64,
        range=limits,
    )
    centers = (edges[:-1] + edges[1:]) / 2
    marginal.fill_betweenx(
        centers,
        0,
        histogram,
        color="#B85C72",
        alpha=0.82,
        lw=0,
    )
    marginal.set_xscale("log")
    marginal.set_xlim(1, max(float(histogram.max()) * 1.08, 2))
    marginal.tick_params(
        axis="both",
        left=False,
        labelleft=False,
        bottom=False,
        labelbottom=False,
    )
    marginal.spines["left"].set_color("#B85C72")
    marginal.spines["left"].set_linewidth(0.55)
    marginal.spines["bottom"].set_visible(False)
    marginal.set_title("Predicted\ncount", fontsize=5.4, pad=2)

    tail_threshold = float(pred["Score"].quantile(0.10))
    tail = pred[pred["Score"].le(tail_threshold)]
    inset = ax.inset_axes([0.59, 0.08, 0.37, 0.34])
    tail_minimum = min(tail["Score"].min(), tail["predicted_score"].min())
    tail_maximum = max(tail["Score"].max(), tail["predicted_score"].max())
    tail_padding = 0.035 * (tail_maximum - tail_minimum)
    tail_limits = (tail_minimum - tail_padding, tail_maximum + tail_padding)
    inset.hexbin(
        tail["Score"],
        tail["predicted_score"],
        gridsize=36,
        extent=(tail_limits[0], tail_limits[1], tail_limits[0], tail_limits[1]),
        bins="log",
        mincnt=1,
        cmap="viridis",
        linewidths=0,
        rasterized=True,
    )
    inset.plot(tail_limits, tail_limits, color="#555555", ls="--", lw=0.55)
    inset.set_xlim(tail_limits)
    inset.set_ylim(tail_limits)
    inset.set_aspect("equal", adjustable="box")
    inset.set_title("Strong-binding decile", fontsize=5.0, loc="left", pad=1.5)
    inset.tick_params(labelsize=4.5, length=1.7, width=0.45)
    for spine in inset.spines.values():
        spine.set_linewidth(0.5)

def draw_adaptation(
    ax,
    macro: pd.DataFrame,
    surfaces: pd.DataFrame,
) -> None:
    shown_k = [0, 8, 16, 32, 64, 128]
    xmap = {k: i for i, k in enumerate(shown_k)}
    for surface in SURFACES:
        subset = (
            surfaces[
                surfaces["surface"].eq(surface)
                & surfaces["K"].isin(shown_k)
            ]
            .sort_values("K")
        )
        ax.plot(
            [xmap[int(k)] for k in subset["K"]],
            subset["mean_R2"],
            color=SURFACE_COLORS[surface],
            lw=0.65,
            alpha=0.58,
        )
    summary = macro[macro["K"].isin(shown_k)].sort_values("K")
    x = np.array([xmap[int(k)] for k in summary["K"]])
    ax.fill_between(
        x,
        summary["R2_CI95_low"],
        summary["R2_CI95_high"],
        color="#274C6B",
        alpha=0.14,
        lw=0,
    )
    ax.plot(
        x,
        summary["macro_R2"],
        color="#274C6B",
        marker="o",
        ms=2.8,
        lw=1.45,
        label="macro mean",
        zorder=4,
    )
    ax.axhline(0, color="#B8BDC1", lw=0.55)
    ax.set_xticks(x, [str(k) for k in shown_k])
    ax.set_xlabel("Anchors, K")
    ax.set_ylabel("Held-out $R^2$")
    ax.set_title("Anchor-based adaptation", loc="left", fontweight="bold", pad=3)
    ax.legend(loc="lower center", handlelength=1.4)
    clean_axis(ax, "y")


def draw_residual_heatmap(ax, position: pd.DataFrame, fig) -> None:
    pivot = (
        position.pivot(
            index="amino_acid",
            columns="sequence_region",
            values="enrichment_high_minus_low",
        )
        .reindex(
            index=AA_ORDER,
            columns=["N-terminal", "interior", "C-terminal"],
        )
    )
    vmax = max(float(np.abs(pivot.to_numpy()).max()), 1e-6)
    image = ax.imshow(
        pivot,
        aspect="auto",
        cmap="coolwarm",
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
    )
    ax.set_xticks(range(3), ["N-term", "Interior", "C-term"])
    ax.set_yticks(range(20), AA_ORDER, fontsize=5.6)
    ax.set_title("Residual signatures", loc="left", fontweight="bold", pad=3)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.052, pad=0.035)
    colorbar.set_label("High - low error frequency", fontsize=5.7)
    colorbar.ax.tick_params(labelsize=5.2, length=2)


def draw_class_summary(ax, classes: pd.DataFrame) -> None:
    data = classes.copy()
    labels = data["residue_class"].replace(
        {"hydrophobic/aromatic": "hydrophobic/arom."}
    )
    colors = [
        "#4C78A8" if value < 0 else "#D97757"
        for value in data["enrichment_high_minus_low"]
    ]
    ax.axvline(0, color="#737373", lw=0.55)
    ax.barh(
        np.arange(len(data)),
        data["enrichment_high_minus_low"],
        color=colors,
        height=0.52,
    )
    ax.set_yticks(np.arange(len(data)), labels, fontsize=5.7)
    ax.set_xlabel("Residue-class enrichment")
    ax.set_title("Residue-class summary", loc="left", fontweight="bold", pad=3)
    clean_axis(ax, "x")


def draw_panel_b(subfig, data: dict[str, pd.DataFrame]) -> None:
    panel_label(subfig, "b")
    grid = subfig.add_gridspec(
        2,
        1,
        height_ratios=[0.72, 1.28],
        left=0.18,
        right=0.89,
        bottom=0.09,
        top=0.93,
        hspace=0.42,
    )
    draw_atlas(subfig.add_subplot(grid[0, 0]), data["counts"])
    draw_matched_response(subfig.add_subplot(grid[1, 0]), data["anchors"], subfig)


def draw_panel_c(subfig, data: dict[str, pd.DataFrame]) -> None:
    panel_label(subfig, "c")
    grid = subfig.add_gridspec(
        2,
        1,
        height_ratios=[1.18, 0.82],
        left=0.17,
        right=0.97,
        bottom=0.09,
        top=0.93,
        hspace=0.38,
    )
    draw_prediction_density(
        subfig,
        grid[0, 0],
        data["pred"],
        data["metrics"],
    )
    draw_adaptation(
        subfig.add_subplot(grid[1, 0]),
        data["macro"],
        data["surface"],
    )


def draw_panel_d(subfig, data: dict[str, pd.DataFrame]) -> None:
    panel_label(subfig, "d")
    grid = subfig.add_gridspec(
        2,
        1,
        height_ratios=[1.48, 0.52],
        left=0.25,
        right=0.88,
        bottom=0.09,
        top=0.93,
        hspace=0.42,
    )
    draw_residual_heatmap(
        subfig.add_subplot(grid[0, 0]),
        data["position"],
        subfig,
    )
    draw_class_summary(subfig.add_subplot(grid[1, 0]), data["classes"])


def save_figure(fig, base: Path, exact: bool = False) -> None:
    kwargs = {} if exact else {"bbox_inches": "tight", "pad_inches": 0.03}
    fig.savefig(base.with_suffix(".svg"), **kwargs)
    fig.savefig(base.with_suffix(".pdf"), **kwargs)
    fig.savefig(base.with_suffix(".png"), dpi=600, **kwargs)
    plt.close(fig)


def write_manifest(data: dict[str, pd.DataFrame]) -> None:
    report = """# Revised Figure 1b-d build report

This revision uses only the existing source-data bundle. No training or inference
was run.

## Retained evidence

- Figure 1b: peptide-material atlas size and 64-peptide matched PE/PP/PET response profiles.
- Figure 1c: log-density observed-versus-predicted performance, predicted-score marginal distribution, a deterministic lowest-observed-score-decile inset, and anchor-based adaptation.
- Figure 1d: residual-associated positional and residue-class signatures.

## Removed panels

- Former Figure 1c second plot: exact sequence overlap matrix.
- Former Figure 1d second plot: architecture ablation.
- Former Figure 1e first plot: target-guided generation.

The former c/d/e column labels were changed to b/c/d. All numerical values remain
traceable to the existing CSV files in `source_data/`.
"""
    (OUT / "Figure1_bcd_revision_build_report.md").write_text(report, encoding="utf-8")

    provenance = {
        "backend": "Python/matplotlib",
        "training_run": False,
        "inference_run": False,
        "retained_source_files": [
            "fig1c_surface_counts.csv",
            "fig1c_matched_anchor_scores.csv",
            "fig1d_train32_predictions.csv",
            "fig1d_train32_metrics.csv",
            "fig1d_fewshot_macro.csv",
            "fig1d_fewshot_surface.csv",
            "fig1e_position_enrichment.csv",
            "fig1e_residue_class_summary.csv",
        ],
        "removed_visuals": [
            "exact overlap",
            "architecture ablation",
            "target-guided generation",
        ],
        "panel_labels": ["b", "c", "d"],
        "prediction_density": {
            "encoding": "log-scaled hexagon counts",
            "marginal": "predicted-score histogram",
            "inset_definition": "observed-score lowest decile",
            "inset_threshold": float(data["pred"]["Score"].quantile(0.10)),
            "inset_n": int(data["pred"]["Score"].le(data["pred"]["Score"].quantile(0.10)).sum()),
        },
    }
    (OUT / "Figure1_bcd_revision_provenance.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )


def validate_outputs() -> None:
    required = [
        OUT / "Figure1_bcd_revised.svg",
        OUT / "Figure1_bcd_revised.pdf",
        OUT / "Figure1_bcd_revised_600dpi.png",
        PANELS / "Fig1b_atlas_matched_response.svg",
        PANELS / "Fig1c_prediction_adaptation.svg",
        PANELS / "Fig1d_residual_signatures.svg",
    ]
    missing = [str(path) for path in required if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise AssertionError(f"Missing outputs: {missing}")
    svg = (OUT / "Figure1_bcd_revised.svg").read_text(encoding="utf-8")
    forbidden = [
        "Exact overlap",
        "Architecture ablation",
        "Target-guided generation",
    ]
    leaked = [text for text in forbidden if text in svg]
    if leaked:
        raise AssertionError(f"Removed panel text remains in SVG: {leaked}")
    if "<text" not in svg:
        raise AssertionError("SVG text is not editable")
    image = Image.open(OUT / "Figure1_bcd_revised_600dpi.png")
    if image.width < 4000:
        raise AssertionError(f"PNG is too narrow: {image.size}")
    checks = {
        "status": "PASS",
        "png_dimensions": list(image.size),
        "removed_panel_text_absent": True,
        "editable_svg_text": True,
        "files": {
            path.name: {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in required
        },
    }
    (OUT / "Figure1_bcd_revision_validation.json").write_text(
        json.dumps(checks, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    PANELS.mkdir(parents=True, exist_ok=True)
    data = read_data()

    fig = plt.figure(figsize=(2.2, 4.3))
    draw_panel_b(fig.subfigures(1, 1), data)
    save_figure(fig, PANELS / "Fig1b_atlas_matched_response")

    fig = plt.figure(figsize=(2.65, 4.3))
    draw_panel_c(fig.subfigures(1, 1), data)
    save_figure(fig, PANELS / "Fig1c_prediction_adaptation")

    fig = plt.figure(figsize=(1.75, 4.3))
    draw_panel_d(fig.subfigures(1, 1), data)
    save_figure(fig, PANELS / "Fig1d_residual_signatures")

    fig = plt.figure(figsize=(180 / 25.4, 108 / 25.4))
    subfigures = fig.subfigures(
        1,
        3,
        width_ratios=[1.00, 1.20, 0.82],
        wspace=0.085,
    )
    draw_panel_b(subfigures[0], data)
    draw_panel_c(subfigures[1], data)
    draw_panel_d(subfigures[2], data)
    fig.savefig(OUT / "Figure1_bcd_revised.svg")
    fig.savefig(OUT / "Figure1_bcd_revised.pdf")
    fig.savefig(OUT / "Figure1_bcd_revised_600dpi.png", dpi=600)
    plt.close(fig)

    write_manifest(data)
    validate_outputs()
    print(
        json.dumps(
            {
                "status": "complete",
                "combined": str(OUT / "Figure1_bcd_revised_600dpi.png"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()








