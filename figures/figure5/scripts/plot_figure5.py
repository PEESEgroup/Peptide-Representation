from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from figure5_common import DATA, METHOD_COLORS, PLOTS, SURFACE_COLORS, ensure_dirs

MM = 1 / 25.4
PURPLE_WHITE_TEAL = LinearSegmentedColormap.from_list(
    "effect", ["#7B3294", "#F7F7F7", "#008C8C"]
)
MOTIF_COLORS = {
    "aromatic-rich": "#CC6677",
    "charged-rich": "#4477AA",
    "hydrophobic-rich": "#DDCC77",
    "mixed": "#999999",
    "polar-rich": "#228833",
}
SURFACE_MARKERS = {"PE": "o", "PP": "s", "PET": "^", "PVC": "D", "NYLON": "P", "PMMA": "X"}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.4,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.9,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "lines.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, pad=2)


def panel_a(fig, spec, label=True):
    sub = spec.subgridspec(1, 2, width_ratios=[9.0, 1.45], wspace=0.12)
    ax = fig.add_subplot(sub[0, 0])
    ann = fig.add_subplot(sub[0, 1], sharey=ax)
    cse = pd.read_csv(DATA / "fig5a_matched_cse.csv")
    stable = pd.read_csv(DATA / "fig5a_stable_edits.csv").sort_values("rank")
    edits = stable["edit"].tolist()
    base = cse.pivot(index="edit", columns="surface", values="controlled_cse").reindex(edits)
    matrix = pd.DataFrame(
        {
            "PE": base["PE"],
            "PP": base["PP"],
            "PET": base["PET"],
            "PE-PP": base["PE"] - base["PP"],
            "PE-PET": base["PE"] - base["PET"],
            "PP-PET": base["PP"] - base["PET"],
        },
        index=edits,
    )
    lim = np.nanmax(np.abs(matrix.to_numpy()))
    im = ax.imshow(
        matrix,
        cmap=PURPLE_WHITE_TEAL,
        norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_xticks(range(6), matrix.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(edits)), [e.replace("$\\rightarrow$", "->") for e in edits])
    ax.tick_params(length=0)
    for x in [2.5]:
        ax.axvline(x, color="white", lw=1.4)
    cax = ax.inset_axes([0.17, -0.16, 0.66, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Controlled delta score", labelpad=1)
    cb.ax.tick_params(length=2, pad=1)

    ann.set_xlim(-0.25, 1.8)
    ann.set_xticks([0.15, 1.25], ["Switch", "min n"], rotation=35, ha="right")
    ann.xaxis.tick_top()
    ann.tick_params(axis="x", length=0, pad=2)
    ann.tick_params(axis="y", left=False, labelleft=False)
    for i, row in stable.reset_index(drop=True).iterrows():
        if bool(row["sign_switch"]):
            ann.scatter(0.15, i, s=18, facecolors="none", edgecolors="#333333", lw=0.8)
        ann.text(1.25, i, f"{int(row['minimum_support'])}", ha="center", va="center", fontsize=7.2)
    for spine in ann.spines.values():
        spine.set_visible(False)
    ann.set_ylim(len(edits) - 0.5, -0.5)
    if label:
        ax.text(-0.18, 1.06, "a", transform=ax.transAxes, fontsize=10.8, fontweight="bold")
    return [ax, ann]


def panel_b(fig, spec, label=True):
    ax = fig.add_subplot(spec)
    m = pd.read_csv(DATA / "fig5b_grammar_cv_metrics.csv")
    m = m.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(m))
    ax.errorbar(
        m.r2,
        y,
        xerr=[m.r2 - m.r2_ci_low, m.r2_ci_high - m.r2],
        fmt="o",
        color="#2A9D8F",
        ecolor="#5A5A5A",
        capsize=2,
        ms=4.2,
        lw=0.8,
    )
    ax.set_yticks(y, m.model.replace({"Full conditional grammar": "Full grammar"}))
    ax.axvline(0, color="#AAAAAA", ls="--", lw=0.7)
    ax.set_xlabel("Held-out-sequence $R^2$")
    ax.set_xlim(-0.02, 0.39)
    for i, row in m.iterrows():
        gain = row.incremental_delta_r2
        txt = "reference" if pd.isna(gain) else rf"$\Delta R^2$ {gain:+.3f}"
        ax.text(0.382, i, txt, va="center", ha="right", fontsize=6.7, color="#555555", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35})
    clean(ax)
    if label:
        ax.text(-0.17, 1.06, "b", transform=ax.transAxes, fontsize=10.8, fontweight="bold")
    return [ax]


def panel_c(fig, spec, label=True):
    sub = spec.subgridspec(1, 2, width_ratios=[1.18, 1], wspace=0.60)
    ax = fig.add_subplot(sub[0, 0])
    axm = fig.add_subplot(sub[0, 1])
    p = pd.read_csv(DATA / "fig5c_loso_predictions.csv")
    p = p[p.method == "Descriptor-conditioned"]
    lo = min(p.predicted_cse.min(), p.computed_cse.min())
    hi = max(p.predicted_cse.max(), p.computed_cse.max())
    pad = (hi - lo) * 0.08
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#777777", ls="--", lw=0.7)
    for row in p.itertuples():
        ax.scatter(
            row.predicted_cse,
            row.computed_cse,
            s=24,
            c=MOTIF_COLORS[row.motif_id],
            marker=SURFACE_MARKERS[row.heldout_surface],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.9,
        )
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Descriptor-predicted CSE")
    ax.set_ylabel("Computed held-out-surface CSE")
    clean(ax)
    motif_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=c, markeredgecolor="none", label=k, ms=4)
        for k, c in MOTIF_COLORS.items()
    ]
    surf_handles = [
        Line2D([0], [0], marker=SURFACE_MARKERS[s], color="#555555", linestyle="none", label=s, ms=4)
        for s in SURFACE_MARKERS
    ]
    leg1 = ax.legend(handles=motif_handles, title="Local motif class", loc="upper left", frameon=False, ncol=2, handletextpad=0.25, columnspacing=0.5, fontsize=6.1, title_fontsize=6.6)
    ax.add_artist(leg1)
    ax.legend(handles=surf_handles, title="Held-out surface", loc="lower right", frameon=False, ncol=3, handletextpad=0.15, columnspacing=0.4, fontsize=6.0, title_fontsize=6.6)

    metrics = pd.read_csv(DATA / "fig5c_transfer_metrics.csv")
    methods = ["Universal mean", "Surface-family mean", "Descriptor-conditioned"]
    colors = ["#777777", "#4477AA", "#2A9D8F"]
    y = np.arange(3)[::-1]
    for i, (method, color) in enumerate(zip(methods, colors)):
        row = metrics[metrics.method == method].iloc[0]
        axm.scatter(row.rmse, y[i], color=color, s=22, zorder=3)
        axm.plot([row.rmse_ci_low, row.rmse_ci_high], [y[i], y[i]], color=color, lw=0.8)
    axm.set_yticks(y, ["Universal", "Surface family", "Descriptors"])
    axm.set_xlabel("LOSO RMSE")
    clean(axm)
    if label:
        ax.text(-0.22, 1.06, "c", transform=ax.transAxes, fontsize=10.8, fontweight="bold")
    return [ax, axm]


def panel_d(fig, spec, label=True):
    sub = spec.subgridspec(1, 3, wspace=0.62)
    axes = [fig.add_subplot(sub[0, i]) for i in range(3)]
    s = pd.read_csv(DATA / "fig5d_outcome_summary.csv")
    order = ["Random matched", "Universal edit", "Surface-conditioned", "Conditional grammar"]
    s["method"] = pd.Categorical(s.method, order, ordered=True)
    s = s.sort_values("method").reset_index(drop=True)
    metrics = [
        ("median_realized_delta", "Realized target\nscore change", None),
        ("beneficial_success_rate", "Beneficial\nedit rate", (0, 1)),
        ("margin_improvement_rate", "Margin\nimprovement rate", (0, 1)),
    ]
    y = np.arange(len(s))[::-1]
    for j, (metric, xlabel, xlim) in enumerate(metrics):
        ax = axes[j]
        for i, row in s.iterrows():
            color = METHOD_COLORS[str(row.method)]
            ax.plot(
                [row[f"{metric}_ci_low"], row[f"{metric}_ci_high"]],
                [y[i], y[i]],
                color=color,
                lw=1.0,
            )
            ax.scatter(row[metric], y[i], color=color, s=24, zorder=3)
        ax.axvline(0 if j == 0 else 0.5, color="#AAAAAA", ls="--", lw=0.7)
        ax.set_xlabel(xlabel)
        if xlim:
            ax.set_xlim(*xlim)
            ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        if j == 0:
            ax.set_yticks(y, ["Random matched", "Universal", "Surface-conditioned", "Conditional grammar"])
        else:
            ax.set_yticks(y, [])
        clean(ax)
    handles = [
        Line2D([0], [0], marker="o", color=METHOD_COLORS[m], linestyle="none", label=m, ms=4.5)
        for m in order
    ]
    axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, frameon=False, columnspacing=0.65, handletextpad=0.28, fontsize=6.8)
    if label:
        axes[0].text(-0.30, 1.07, "d", transform=axes[0].transAxes, fontsize=10.8, fontweight="bold")
    return axes


def save_panel(name: str, drawer, size_mm: tuple[float, float]) -> None:
    ensure_dirs()
    style()
    fig = plt.figure(figsize=(size_mm[0] * MM, size_mm[1] * MM), constrained_layout=False)
    gs = fig.add_gridspec(1, 1, left=0.16, right=0.98, bottom=0.22, top=0.90)
    drawer(fig, gs[0, 0], label=True)
    for ext in ["svg", "pdf", "png"]:
        fig.savefig(PLOTS / f"{name}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
