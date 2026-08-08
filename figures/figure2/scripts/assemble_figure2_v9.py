from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import assemble_figure2 as base
from assemble_figure2_v2 import draw_d
from assemble_figure2_v4 import panel_label_only
from assemble_figure2_v5 import draw_c


def draw_a(subfig) -> None:
    base.label(subfig, "a", "")
    deciles = pd.read_csv(base.DATA / "fig2a_decile_summary.csv")
    enrich = (
        pd.read_csv(base.DATA / "fig2a_surface_enrichment.csv")
        .set_index("surface")
        .loc[base.SURFACES]
    )
    ax, ax2 = subfig.subplots(
        1,
        2,
        gridspec_kw={"width_ratios": [1.42, 0.88], "wspace": 0.58},
    )
    for key, color, linestyle, label in [
        ("pooling evidence", "#263238", "-", "Pooling evidence"),
        ("within-sequence permuted", "#969696", "--", "Permuted control"),
    ]:
        data = deciles[deciles["control"] == key].sort_values("evidence_decile")
        x = data["evidence_decile"].to_numpy()
        y = data["median_sensitivity"].to_numpy()
        ax.plot(x, y, color=color, ls=linestyle, marker="o", ms=2.1, label=label)
        ax.fill_between(x, data["ci_low"], data["ci_high"], color=color, alpha=0.12, lw=0)
    ax.set_xlabel("Evidence decile")
    ax.set_ylabel("Median sensitivity")
    ax.set_xticks([1, 4, 7, 10])
    ax.legend(loc="upper left", handlelength=2.1)

    y = np.arange(len(enrich))
    values = enrich["enrichment"].to_numpy()
    low = enrich["ci_low"].to_numpy()
    high = enrich["ci_high"].to_numpy()
    ax2.errorbar(
        values,
        y,
        xerr=np.vstack([values - low, high - values]),
        fmt="none",
        ecolor="#555555",
        elinewidth=0.7,
        capsize=1.2,
    )
    ax2.scatter(
        values,
        y,
        c=[base.SURFACE_COLORS[surface] for surface in base.SURFACES],
        s=12,
        zorder=3,
    )
    ax2.axvline(1, color="#999999", ls="--", lw=0.65)
    ax2.set_yticks(y, base.SURFACES)
    ax2.invert_yaxis()
    ax2.set_xlabel("Top-evidence enrichment")


def draw_break_marks(ax_left, ax_right) -> None:
    size = 0.009
    kwargs = {"color": "#333333", "clip_on": False, "lw": 0.65}
    ax_left.plot((1 - size, 1 + size), (-size, +size), transform=ax_left.transAxes, **kwargs)
    ax_left.plot((1 - size, 1 + size), (1 - size, 1 + size), transform=ax_left.transAxes, **kwargs)
    ax_right.plot((-size, +size), (-size, +size), transform=ax_right.transAxes, **kwargs)
    ax_right.plot((-size, +size), (1 - size, 1 + size), transform=ax_right.transAxes, **kwargs)


def draw_b(subfig) -> None:
    base.label(subfig, "b", "")
    metrics = pd.read_csv(base.DATA / "fig2b_metrics.csv")
    order = (
        metrics[metrics["regime"] == "Overall"]
        .sort_values("delta_rmse")["variant"]
        .tolist()
    )
    y = np.arange(len(order))
    grid = subfig.add_gridspec(
        1,
        2,
        left=0.43,
        right=0.985,
        bottom=0.11,
        top=0.90,
        width_ratios=[0.13, 0.87],
        wspace=0.08,
    )
    ax_left = subfig.add_subplot(grid[0, 0])
    ax_right = subfig.add_subplot(grid[0, 1], sharey=ax_left)
    specs = [
        ("Overall", -0.19, "#263238", "o"),
        ("Hard sequence", 0.0, "#4C78A8", "s"),
        ("Score tail", 0.19, "#D97757", "^"),
    ]
    for axis in [ax_left, ax_right]:
        for regime, offset, color, marker in specs:
            data = metrics[metrics["regime"] == regime].set_index("variant").loc[order]
            value = data["delta_rmse"].to_numpy()
            low = data["ci_low"].to_numpy()
            high = data["ci_high"].to_numpy()
            axis.errorbar(
                value,
                y + offset,
                xerr=np.vstack([value - low, high - value]),
                fmt=marker,
                ms=2.6,
                color=color,
                elinewidth=0.65,
                capsize=1.0,
                label=regime,
            )
    ax_left.axvline(0, color="#999999", ls="--", lw=0.65)
    ax_left.set_xlim(-0.08, 0.12)
    ax_left.set_xticks([0.0])
    ax_right.set_xlim(1.25, 4.10)
    ax_right.set_xticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax_left.set_yticks(y, [base.VARIANT_DISPLAY[variant] for variant in order])
    ax_left.invert_yaxis()
    ax_right.tick_params(axis="y", left=False, labelleft=False)
    ax_left.spines["right"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    draw_break_marks(ax_left, ax_right)
    ax_right.legend(loc="lower right", borderaxespad=0.15)
    subfig.text(
        0.71,
        0.005,
        "ΔRMSE vs global fusion",
        ha="center",
        va="bottom",
        fontsize=6.8,
    )


def main() -> None:
    base.FINAL.mkdir(parents=True, exist_ok=True)
    base.configure_style()
    base.label = panel_label_only
    fig = plt.figure(figsize=(7.09, 7.55))
    outer = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.49, 0.51],
        height_ratios=[0.40, 0.60],
        left=0.038,
        right=0.995,
        bottom=0.038,
        top=0.985,
        wspace=0.18,
        hspace=0.27,
    )
    sub_a = fig.add_subfigure(outer[0, 0])
    sub_b = fig.add_subfigure(outer[0, 1])
    sub_c = fig.add_subfigure(outer[1, 0])
    sub_d = fig.add_subfigure(outer[1, 1])
    draw_a(sub_a)
    draw_b(sub_b)
    draw_c(sub_c)
    draw_d(sub_d)
    fig.savefig(base.FINAL / "Figure2_SC_MTP.svg")
    fig.savefig(base.FINAL / "Figure2_SC_MTP.pdf")
    fig.savefig(base.FINAL / "Figure2_SC_MTP_600dpi.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()



