"""Numerical redraw of Fig. 4 from verify_fig4 outputs. Schematics use text labels."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from .positional import SURFACES

ORDER = list("FWYAVILMKRHDENQSTCGP")
CLASSES = ("Aromatic", "Aliphatic", "Basic", "Acidic", "Polar", "Gly/Pro")
SURFACE_STYLES = [
    ("PE", "#237BA0", "o"), ("PP", "#7672AE", "s"), ("PET", "#994A87", "^"),
]
DARK = "#182D45"


def heatmaps(fig, axes, matrix):
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "effects", ["#087570", "#85CCC1", "#F6F7FA", "#B7A6D8", "#512B8A"])
    cmap.set_bad("#D7DEE5")
    for ax, surface in zip(axes, SURFACES):
        frame = matrix[matrix.surface == surface].set_index(["from_aa", "to_aa"])
        def grid(field):
            return frame[field].unstack().loc[ORDER, ORDER].to_numpy()
        image = ax.imshow(grid("effect"), cmap=cmap, vmin=-8, vmax=8, interpolation="none")
        y, x = np.where((grid("ci_low") > 0) | (grid("ci_high") < 0))
        ax.scatter(x, y, s=1.4, color=DARK, lw=0)
        ax.set_xticks(range(20), ORDER, fontsize=6)
        ax.set_yticks(range(20), ORDER, fontsize=6)
        ax.set_title(surface)
        ax.tick_params(length=0, pad=2)
    axes[0].set_ylabel("Original residue")
    fig.colorbar(image, ax=list(axes), fraction=0.027, pad=0.024, shrink=0.82,
                 label="Mean Δy", extend="both")


def contrasts(left, right, results):
    # Ser → Phe and Asp are examples. Each entry averages a class of edits.
    left.set_title("b    Polar → aromatic (e.g. Ser → Phe)", loc="left")
    means = results["S63a"].set_index("polymer").loc[list(SURFACES), "mean"]
    bars = left.barh(SURFACES, means, color=[s[1] for s in SURFACE_STYLES], height=0.56)
    left.set_xlim(min(means) - 0.9, 0)
    left.bar_label(bars, padding=3, fmt="%.2f")
    left.invert_yaxis()
    left.set_xlabel("Parent-weighted mean Δy")

    right.set_title("c    C terminus versus interior", loc="left")
    terminal = results["legacy72"].set_index(["surface", "cls", "terminal"])
    values = [[c] + [f"{terminal.at[(s, c, 'C'), 'mean']:+.2f}"
                     for s in ("PE", "PET", "PE−PET")] for c in ("Acidic", "Polar")]
    right.axis("off")
    right.table(cellText=values, colLabels=["Class", "PE", "PET", "PE−PET"],
                cellLoc="center", bbox=(0.01, 0.19, 0.98, 0.71))
    right.text(0.5, 0.01, "C-terminal minus internal Δy (e.g. Asp for acidic)",
               ha="center", transform=right.transAxes)


def series(ax, data, x, labels, styles, scale):
    ax.axhline(0, color="#B7BFC7", lw=0.7, zorder=0)
    for surface, color, marker in styles:
        frame = data.loc[surface].loc[x]
        mid, low, high = (frame[c].to_numpy(float) * scale for c in ("mean", "low", "high"))
        bins = np.arange(len(x))
        ax.fill_between(bins, low, high, color=color, alpha=0.1)
        ax.plot(bins, mid, marker=marker, ms=4, lw=1.1, color=color, label=surface)
        if "q" in frame:
            empty = frame.q.to_numpy() >= 0.05
            ax.plot(bins[empty], mid[empty], marker=marker, ms=4, lw=0, mec=color, mfc="white")
    ax.set_xticks(bins, labels)
    ax.grid(axis="y", lw=0.4, color="#E6EAF0")
    ax.set_axisbelow(True)


def replication(ax, data):
    ax.set_title("e    Edit agreement", loc="left")
    x, y = (data["effect_" + s].astype(float) for s in ("discovery", "evaluation"))
    same = x * y > 0
    for mask, name, color in [(same, "Same", "#427AA3"), (~same, "Opposite", "#AFB8C4")]:
        ax.scatter(x[mask], y[mask], s=7, color=color, lw=0, alpha=0.8, label=f"{name} ({mask.sum()})")
    ax.axline((0, 0), slope=1, ls="--", lw=0.7, color=DARK)
    ax.set_xlabel("Discovery mean Δy")
    ax.set_ylabel("Evaluation mean Δy")
    rho = x.rank().corr(y.rank())
    ax.text(0.04, 0.90, f"ρ = {rho:.3f}", transform=ax.transAxes)
    ax.legend(fontsize=6.5, loc="lower right", frameon=False)


def plot(results: dict, output: Path) -> None:
    style = {"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
             "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
             "axes.linewidth": 0.6, "axes.labelcolor": DARK, "text.color": DARK,
             "xtick.labelsize": 7, "ytick.labelsize": 7, "svg.hashsalt": "matched-fig4"}
    with mpl.rc_context(style):
        fig = Figure(figsize=(9, 10.4))
        fig.text(0.04, 0.97, "a    Matched substitutions", weight="bold", fontsize=10)
        grid = fig.add_gridspec(1, 3, left=0.07, right=0.95, bottom=0.717, top=0.944, wspace=0.15)
        heatmaps(fig, [fig.add_subplot(slot) for slot in grid], results["fig4a"])
        fig.text(0.5, 0.696, "Columns give the replacement residue. Dots indicate 95% intervals "
                 "excluding zero. Grey cells have <5 parents.",
                 ha="center", fontsize=7)
        contrasts(fig.add_axes([0.08, 0.546, 0.35, 0.105]),
                  fig.add_axes([0.525, 0.534, 0.415, 0.115]), results)
        terminal = results["legacy72"].set_index(["terminal", "surface", "cls"])
        for i, end in enumerate("NC"):
            ax = fig.add_axes([0.075 + 0.307 * i, 0.302, 0.255, 0.155])
            ax.set_title(("d    N terminus" if not i else "C terminus"), loc="left")
            series(ax, terminal.loc[end], list(CLASSES), ["Aro", "Ali", "Bas", "Acd", "Pol", "G/P"],
                   SURFACE_STYLES, 1)
            if not i:
                ax.set_ylabel("Terminal minus internal Δy")
            ax.set_ylim(-5.1, 5.1)
        replication(fig.add_axes([0.722, 0.302, 0.235, 0.155]), results["fig4e"])
        fig.text(0.075, 0.268, "Filled symbols in d indicate q < 0.05 across all 72 contrasts.", fontsize=7)
        summary = results["fig4f"]
        delta = summary[summary.quantity == "advantage"].rename(
            columns={"effect": "mean", "ci_low": "low", "ci_high": "high"})
        delta = delta.set_index(["metric", "surface", "method"])
        labels = ["Universal edit", "Polymer-conditioned", "Conditional grammar"]
        styles = SURFACE_STYLES + [("Macro", DARK, "D")]
        for i, (metric, title) in enumerate([("beneficial", "f    Target score"),
                                             ("margin_success", "Margin"), ("joint", "Joint")]):
            ax = fig.add_axes([0.075 + i * 0.318, 0.078, 0.247, 0.141])
            ax.set_title(title, loc="left")
            series(ax, delta.loc[metric], labels, ["Universal", "Polymer", "Grammar"], styles, 100)
            ax.set_ylim(-21, 49)
            if not i:
                ax.set_ylabel("Success gain (pp)")
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, 0.011))
        fig.savefig(output / "fig4.svg", metadata={"Date": None})
        fig.savefig(output / "fig4.png", dpi=320)
