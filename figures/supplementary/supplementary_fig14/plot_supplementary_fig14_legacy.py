from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]

SURFACES = ("PE", "PP", "PET")
SURFACE_COLORS = {"PE": "#4477AA", "PP": "#E69F00", "PET": "#2A9D78"}
METHODS = ("R0", "R1", "R2", "R3")
METHOD_LABELS = {
    "R0": "Matched random",
    "R1": "Universal",
    "R2": "Surface-conditioned",
    "R3": "Conditional grammar",
}
METHOD_COLORS = {
    "R0": "#A8ADB2",
    "R1": "#4C78A8",
    "R2": "#E49B47",
    "R3": "#2A9D78",
}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.4,
            "axes.labelsize": 7.8,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.7,
            "lines.linewidth": 0.8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.08,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def metric_rows(
    source: pd.DataFrame, metric: str, method_code: str | None = None
) -> pd.DataFrame:
    rows = source[
        (source["metric"] == metric)
        & (source["uncertainty_type"] == "paired sequence bootstrap")
    ].copy()
    if method_code is not None:
        rows = rows[rows["method_code"] == method_code]
    return rows


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    face: str,
    edge: str,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.8,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=7)


def draw_panel_a(ax: plt.Axes, n_peptides: int, n_decisions: int) -> None:
    ax.set_axis_off()
    panel_label(ax, "a")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    boxes = [
        (0.015, "External held-out\npeptide panel", "#EEF4FA", "#4C78A8"),
        (0.205, "Rule-based\nedit selection", "#F3EFF8", "#7A5AA6"),
        (0.395, "Strict matched-\nrandom edit", "#F3F3F3", "#7F858A"),
        (0.585, "Frozen-predictor\nrescoring", "#EDF7F3", "#2A9D78"),
        (0.775, "Affinity and\nmargin audit", "#FDF2EA", "#C06C2B"),
    ]
    y, width, height = 0.46, 0.155, 0.30
    for index, (x, text, face, edge) in enumerate(boxes):
        draw_box(ax, x, y, width, height, text, face, edge)
        if index < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(boxes[index + 1][0] - 0.008, y + height / 2),
                xytext=(x + width + 0.008, y + height / 2),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#565B60"),
            )
    ax.text(
        0.015,
        0.31,
        f"N = {n_peptides} peptides; {n_decisions} decisions per method; PE, PP and PET",
        fontsize=7,
        color="#333333",
    )
    ax.text(
        0.395,
        0.18,
        "Matched on peptide, target, position, source residue and region",
        fontsize=7,
        color="#555555",
    )
    ax.text(
        0.705,
        0.31,
        r"$\Delta y=y_{\rm mutant}-y_{\rm WT}$;  $\Delta y<0$ is favourable",
        fontsize=7,
        ha="center",
    )
    ax.text(
        0.705,
        0.16,
        r"$I_{\rm raw}=-\Delta y$;  $\Delta A>0$ and $\Delta M>0$ indicate improvement",
        fontsize=7,
        ha="center",
    )


def draw_panel_b(ax: plt.Axes, decisions: pd.DataFrame, source: pd.DataFrame) -> None:
    panel_label(ax, "b")
    offsets = {"PE": -0.22, "PP": 0.0, "PET": 0.22}
    rng = np.random.default_rng(14)
    for method_index, method_code in enumerate(METHODS):
        for surface in SURFACES:
            values = decisions[
                (decisions["method_code"] == method_code)
                & (decisions["target_surface"] == surface)
            ]["delta_affinity"].to_numpy()
            position = method_index + offsets[surface]
            violin = ax.violinplot(
                values,
                positions=[position],
                widths=0.18,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            for body in violin["bodies"]:
                body.set_facecolor(SURFACE_COLORS[surface])
                body.set_edgecolor("none")
                body.set_alpha(0.28)
            jitter = rng.normal(0, 0.018, len(values))
            ax.scatter(
                np.full(len(values), position) + jitter,
                values,
                s=4,
                color=SURFACE_COLORS[surface],
                alpha=0.18,
                linewidths=0,
                rasterized=True,
            )
            row = metric_rows(source, "median_delta_affinity", method_code)
            row = row[row["surface"] == surface].iloc[0]
            ax.errorbar(
                position,
                row["estimate"],
                yerr=[
                    [row["estimate"] - row["ci_low"]],
                    [row["ci_high"] - row["estimate"]],
                ],
                fmt="o",
                color=SURFACE_COLORS[surface],
                markeredgecolor="white",
                markeredgewidth=0.5,
                markersize=4.5,
                capsize=1.5,
                zorder=5,
            )
    ax.axhline(0, color="#9A9A9A", lw=0.7, ls="--")
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels(
        [METHOD_LABELS[method] for method in METHODS],
        rotation=20,
        ha="right",
    )
    ax.set_ylabel(r"Target-affinity improvement, $\Delta A$")
    ax.set_title("Positive values indicate improved target affinity", loc="left", pad=3)
    ax.grid(axis="y", color="#E7E7E7", lw=0.45)


def draw_rate_forest(
    ax: plt.Axes,
    source: pd.DataFrame,
    metric: str,
    xlabel: str,
    label: str,
) -> None:
    panel_label(ax, label)
    offsets = {"PE": 0.18, "PP": 0.06, "PET": -0.06, "Macro": -0.18}
    colors = {**SURFACE_COLORS, "Macro": "#222222"}
    markers = {"PE": "o", "PP": "s", "PET": "^", "Macro": "D"}
    for index, method_code in enumerate(METHODS):
        y_base = len(METHODS) - 1 - index
        rows = metric_rows(source, metric, method_code)
        for surface in (*SURFACES, "Macro"):
            row = rows[rows["surface"] == surface].iloc[0]
            y = y_base + offsets[surface]
            ax.errorbar(
                row["estimate"],
                y,
                xerr=[
                    [row["estimate"] - row["ci_low"]],
                    [row["ci_high"] - row["estimate"]],
                ],
                fmt=markers[surface],
                color=colors[surface],
                markersize=4.3 if surface != "Macro" else 4.8,
                markeredgecolor="white",
                markeredgewidth=0.4,
                capsize=1.5,
            )
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels(
        [METHOD_LABELS[method] for method in METHODS[::-1]]
    )
    ax.set_xlabel(xlabel)
    ax.set_xlim(-0.02, 1.02)
    ax.grid(axis="x", color="#E7E7E7", lw=0.45)


def draw_panel_d(
    host: plt.Axes, source: pd.DataFrame
) -> tuple[plt.Axes, plt.Axes]:
    host.set_axis_off()
    panel_label(host, "d")
    left = host.inset_axes([0.00, 0.03, 0.48, 0.90])
    right = host.inset_axes([0.54, 0.03, 0.46, 0.90])
    offsets = {"PE": 0.18, "PP": 0.06, "PET": -0.06, "Macro": -0.18}
    colors = {**SURFACE_COLORS, "Macro": "#222222"}
    markers = {"PE": "o", "PP": "s", "PET": "^", "Macro": "D"}
    for ax, metric, xlabel in [
        (left, "median_delta_margin", r"Median margin improvement, $\Delta M$"),
        (right, "margin_rate", r"$P(\Delta M>0)$"),
    ]:
        for index, method_code in enumerate(METHODS):
            y_base = len(METHODS) - 1 - index
            rows = metric_rows(source, metric, method_code)
            for surface in (*SURFACES, "Macro"):
                row = rows[rows["surface"] == surface].iloc[0]
                ax.errorbar(
                    row["estimate"],
                    y_base + offsets[surface],
                    xerr=[
                        [row["estimate"] - row["ci_low"]],
                        [row["ci_high"] - row["estimate"]],
                    ],
                    fmt=markers[surface],
                    color=colors[surface],
                    markersize=3.8 if surface != "Macro" else 4.4,
                    markeredgecolor="white",
                    markeredgewidth=0.35,
                    capsize=1.3,
                )
        ax.set_yticks(range(len(METHODS)))
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#E7E7E7", lw=0.45)
    left.set_yticklabels([METHOD_LABELS[method] for method in METHODS[::-1]])
    right.set_yticklabels([])
    left.axvline(0, color="#999999", lw=0.7, ls="--")
    right.set_xlim(-0.02, 1.02)
    return left, right


def draw_panel_e(host: plt.Axes, source: pd.DataFrame) -> list[plt.Axes]:
    host.set_axis_off()
    panel_label(host, "e")
    specs = [
        ("median_delta_affinity_advantage", r"$\Delta A$ advantage"),
        ("median_delta_margin_advantage", r"$\Delta M$ advantage"),
        ("joint_success_rate_difference", "Joint-rate difference"),
    ]
    axes = [
        host.inset_axes([0.00, 0.04, 0.31, 0.88]),
        host.inset_axes([0.345, 0.04, 0.31, 0.88]),
        host.inset_axes([0.69, 0.04, 0.31, 0.88]),
    ]
    rule_codes = ("R1", "R2", "R3")
    offsets = {"PE": 0.16, "PP": 0.05, "PET": -0.06, "Macro": -0.17}
    colors = {**SURFACE_COLORS, "Macro": "#222222"}
    markers = {"PE": "o", "PP": "s", "PET": "^", "Macro": "D"}
    for ax, (metric, xlabel) in zip(axes, specs, strict=True):
        rows = metric_rows(source, metric)
        for index, method_code in enumerate(rule_codes):
            y_base = len(rule_codes) - 1 - index
            subset = rows[rows["method_code"] == method_code]
            for surface in (*SURFACES, "Macro"):
                row = subset[subset["surface"] == surface].iloc[0]
                ax.errorbar(
                    row["estimate"],
                    y_base + offsets[surface],
                    xerr=[
                        [row["estimate"] - row["ci_low"]],
                        [row["ci_high"] - row["estimate"]],
                    ],
                    fmt=markers[surface],
                    color=colors[surface],
                    markersize=3.7 if surface != "Macro" else 4.2,
                    markeredgecolor="white",
                    markeredgewidth=0.35,
                    capsize=1.2,
                )
        ax.axvline(0, color="#999999", lw=0.7, ls="--")
        ax.set_yticks(range(len(rule_codes)))
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#E7E7E7", lw=0.45)
    axes[0].set_yticklabels(
        [METHOD_LABELS[method] for method in rule_codes[::-1]]
    )
    for ax in axes[1:]:
        ax.set_yticklabels([])
    return axes


def draw_panel_f(host: plt.Axes, decisions: pd.DataFrame, source: pd.DataFrame) -> list[plt.Axes]:
    host.set_axis_off()
    panel_label(host, "f")
    axes = [
        host.inset_axes([0.00, 0.05, 0.235, 0.88]),
        host.inset_axes([0.255, 0.05, 0.235, 0.88]),
        host.inset_axes([0.51, 0.05, 0.235, 0.88]),
        host.inset_axes([0.765, 0.05, 0.235, 0.88]),
    ]
    x_values = decisions["delta_affinity"].to_numpy()
    y_values = decisions["delta_margin"].to_numpy()
    x_pad = 0.06 * (x_values.max() - x_values.min())
    y_pad = 0.06 * (y_values.max() - y_values.min())
    xlim = (x_values.min() - x_pad, x_values.max() + x_pad)
    ylim = (y_values.min() - y_pad, y_values.max() + y_pad)
    for axis_index, (ax, method_code) in enumerate(zip(axes, METHODS, strict=True)):
        subset = decisions[decisions["method_code"] == method_code]
        ax.axvspan(0, xlim[1], ymin=(0 - ylim[0]) / (ylim[1] - ylim[0]), ymax=1, color="#E8F4EE", alpha=0.7, zorder=0)
        ax.axhline(0, color="#9A9A9A", lw=0.65, ls="--")
        ax.axvline(0, color="#9A9A9A", lw=0.65, ls="--")
        for surface in SURFACES:
            data = subset[subset["target_surface"] == surface]
            ax.scatter(
                data["delta_affinity"],
                data["delta_margin"],
                s=8,
                color=SURFACE_COLORS[surface],
                alpha=0.45,
                linewidths=0,
                rasterized=True,
            )
        joint_row = metric_rows(source, "joint_rate", method_code)
        macro = joint_row[joint_row["surface"] == "Macro"].iloc[0]
        ax.text(
            0.97,
            0.96,
            f"Joint {macro['estimate']:.1%}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.8,
            fontweight="bold",
        )
        ax.set_title(METHOD_LABELS[method_code], pad=3)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"$\Delta A$")
        if axis_index == 0:
            ax.set_ylabel(r"$\Delta M$")
        else:
            ax.set_yticklabels([])
    return axes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Supplementary Fig. 14 from audited Source Data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=HERE / "Supplementary_Fig14_per_decision_results.csv.gz",
    )
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()

    style()
    output_dir = args.output_dir.resolve()
    source = pd.read_csv(output_dir / "Supplementary_Fig14_source_data.csv")
    decisions = pd.read_csv(args.input)
    n_peptides = decisions["peptide_id"].nunique()
    n_decisions = int(decisions.groupby("method_code").size().iloc[0])

    width_mm, height_mm = 180, 230
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    grid = fig.add_gridspec(
        4,
        2,
        height_ratios=[0.78, 1.28, 1.15, 1.28],
        width_ratios=[1, 1],
        hspace=0.58,
        wspace=0.40,
    )
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])
    ax_d = fig.add_subplot(grid[2, 0])
    ax_e = fig.add_subplot(grid[2, 1])
    ax_f = fig.add_subplot(grid[3, :])

    draw_panel_a(ax_a, n_peptides, n_decisions)
    draw_panel_b(ax_b, decisions, source)
    draw_rate_forest(
        ax_c,
        source,
        "beneficial_rate",
        r"Beneficial-edit rate, $P(\Delta A>0)$",
        "c",
    )
    draw_panel_d(ax_d, source)
    draw_panel_e(ax_e, source)
    draw_panel_f(ax_f, decisions, source)

    legend = [
        Line2D(
            [0],
            [0],
            marker={"PE": "o", "PP": "s", "PET": "^"}[surface],
            linestyle="none",
            markerfacecolor=SURFACE_COLORS[surface],
            markeredgecolor="none",
            label=surface,
            markersize=5,
        )
        for surface in SURFACES
    ]
    legend.append(
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markerfacecolor="#222222",
            markeredgecolor="none",
            label="Macro",
            markersize=4.5,
        )
    )
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.75, 0.697),
        ncol=4,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.985, bottom=0.06)

    base = output_dir / "Supplementary_Fig14"
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=600)
    fig.savefig(output_dir / "Supplementary_Fig14_preview.png", dpi=180)
    plt.close(fig)

    summary = {
        "width_mm": width_mm,
        "height_mm": height_mm,
        "peptides": int(n_peptides),
        "decisions_per_method": int(n_decisions),
        "methods": [METHOD_LABELS[code] for code in METHODS],
        "surfaces": list(SURFACES),
        "source_data": str((output_dir / "Supplementary_Fig14_source_data.csv").resolve()),
        "per_decision_data": str(args.input.resolve()),
    }
    (output_dir / "Supplementary_Fig14_plot_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for suffix in (".pdf", ".svg", ".png"):
        print(base.with_suffix(suffix).resolve())


if __name__ == "__main__":
    main()
