"""Optional plots for raw scans. See verify_fig4 for the manuscript panels."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from .positional import CLASSES, PAIRS, SCALE_RANGE, SURFACES

BLUE, RED, TEAL, GRAY, INK = "#28518A", "#AE4820", "#00776F", "#727E8E", "#132E48"


def key(ax, x, y, label, color, marker):
    ax.plot(x, y, marker, ms=4, color=color, transform=ax.transAxes, clip_on=False)
    ax.text(x + 0.04, y, label, transform=ax.transAxes, va="center", fontsize=7.6)


def polar_panel(ax, table, contrasts, labels, xlabel):
    ax.set_yticks([2, 1, 0], SURFACES)
    ax.set_ylim(-0.49, 2.51)
    for j, (contrast, label, color, marker) in enumerate(
        zip(contrasts, labels, [BLUE, RED], ["o", "s"])
    ):
        for i, surface in enumerate(SURFACES):
            row = table.loc[(contrast, surface)]
            y = 2.13 - i - 0.26 * j
            ax.hlines(y, row.low, row.high, color=color, lw=1)
            ax.plot(row["mean"], y, marker, ms=4.3, color=color)
        key(ax, 0.04 + j * 0.46, 1.075, label, color, marker)
    ax.set_xlabel(xlabel, labelpad=2)


def terminal_panel(ax, table, surfaces, xlabel):
    for j, (surface, color, marker) in enumerate(
        zip(surfaces, [BLUE, RED, TEAL], ["o", "s", "^"])
    ):
        key(ax, 0.025 + j * 0.35, 1.051, surface, color, marker)
        for k, cls in enumerate(CLASSES):
            for idx, end in enumerate("NC"):
                row = table.loc[(surface, cls, end)]
                y = 5 - k + 0.24 - 0.48 * idx + 0.112 * (1 - j)
                ax.scatter(row["mean"], y, s=15, marker=marker, lw=0.85, edgecolor=color,
                           facecolor=color if row.q < 0.05 else "white")
                ax.hlines(y, row.low, row.high, color=color, lw=0.72, zorder=0.1)
    for y in np.arange(0.5, 5, 1):
        ax.axhline(y, lw=0.5, color="#D8E0E6", zorder=-1)
    ax.set_yticks(np.arange(6)[::-1], list(CLASSES.values()))
    ax.set_ylim(-0.53, 5.52)
    ax.set_xlabel(xlabel, labelpad=2)
    for k in range(6):
        for idx, end in enumerate("NC"):
            ax.text(1.02, 5 - k + 0.24 - 0.48 * idx, end, transform=ax.get_yaxis_transform(),
                    va="center", ha="center", fontsize=6.6, color=GRAY)


def isomer_panels(ax, scale_ax, parents):
    opposed = (parents.E_D > 0) & parents.opposite
    parallel = (parents.E_D > 0) & (parents.E_dPE * parents.E_dPET > 0)
    other = ~(opposed | parallel)
    ax.axhline(0, color=GRAY, lw=0.7, ls="--")
    ax.axline((0, 0), slope=1, color=GRAY, lw=0.8)
    for mask, color, marker, name, x in [
        (opposed, TEAL, "s", "opposed", 0.02),
        (parallel, RED, "^", "parallel", 0.412),
        (other, GRAY, "o", "other", 0.745),
    ]:
        subset = parents.loc[mask]
        ax.scatter(subset.E_dPET, subset.E_dPE, s=20, color=color, marker=marker,
                   edgecolor="white", linewidth=0.45, zorder=3)
        key(ax, x, 1.062, f"{len(subset)} {name}", color, marker)
    ax.set_ylabel("PE score change", labelpad=2)
    ax.set_xlabel("PET score change", labelpad=2)

    ratios = np.linspace(0.5, 2, 701)
    scale_ax.axvspan(*SCALE_RANGE, color="#D5E4EF", alpha=0.77)
    scale_ax.axvline(1, color=INK, lw=0.86, ls=":")
    for row in parents.loc[parallel].itertuples():
        scale_ax.plot(ratios, row.E_dPE - ratios * row.E_dPET,
                      color=RED if row.E_dPE > 0 else BLUE, lw=1.12)
    scale_ax.axhline(0, color=GRAY, lw=0.8)
    scale_ax.set_xlim(0.5, 2)
    scale_ax.set_xlabel("Relative PET scale, r", labelpad=2)
    scale_ax.set_ylabel("δ(PE) − rδ(PET)", labelpad=2)
    key(scale_ax, 0.04, 1.062, "Both fall", BLUE, "o")
    key(scale_ax, 0.56, 1.062, "Both rise", RED, "o")


def plot(results: dict, output: Path) -> None:
    style = {
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 8.3,
        "axes.edgecolor": GRAY, "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.65, "xtick.color": INK, "ytick.color": INK,
        "axes.labelcolor": INK, "text.color": INK, "axes.titleweight": "bold",
        "axes.titlesize": 9, "svg.hashsalt": "positional",
    }
    with mpl.rc_context(style):
        fig = Figure(figsize=(7.15, 7.05))
        titles = [
            "Polar sites on three polymers", "Parent-weighted contrasts",
            "Between polymers", "Within each polymer",
            "Moving Glu to position 12", "Scale dependence of the shift",
        ]
        axes = []
        for i, title in enumerate(titles):
            y, height = [(0.785, 0.155), (0.408, 0.26), (0.07, 0.214)][i // 2]
            x = 0.10 + (i % 2) * 0.502
            ax = fig.add_axes([x, y, 0.36, height])
            axes.append(ax)
            fig.text(x - 0.095, y + height + 0.032, str(i + 1), weight="bold", fontsize=11.6)
            ax.set_title(title, loc="left", pad=14, color=INK)
            if i < 5:
                ax.axvline(0, color="#98A9B9", lw=0.7, ls="--", zorder=0)
            ax.tick_params(length=2.3, pad=2)
        matched = results["matched"].set_index(["contrast", "surface"])
        polar_panel(axes[0], matched, ["FWY", "AVILM"], ["FWY", "AVILM"],
                    "Change in predicted score")
        polar_panel(axes[1], matched, ["gap", "adjusted"], ["Raw", "Adjusted"],
                    "Difference in predicted score")
        joint = results["primary72_500"].set_index(["surface", "cls", "terminal"])
        terminal_panel(axes[2], joint, ["−".join(pair) for pair in PAIRS],
                       "Difference of positional contrasts")
        terminal_panel(axes[3], joint, SURFACES, "Terminal minus internal score")
        isomer_panels(axes[4], axes[5], results["parents"])
        fig.savefig(output / "scan_diagnostics.svg", metadata={"Date": None})
        fig.savefig(output / "scan_diagnostics.png", dpi=510)
