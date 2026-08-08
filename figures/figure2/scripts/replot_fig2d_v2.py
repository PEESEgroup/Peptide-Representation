from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figure2_revision"
DATA = OUT / "data"
PLOTS = OUT / "plots"
SURFACES = ["PE", "PP", "PET"]
COLORS = {"PE": "#4C78A8", "PP": "#72A0C1", "PET": "#D97757"}


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    position_summary = pd.read_csv(DATA / "fig2d_position_summary.csv")
    ranked = pd.read_csv(DATA / "fig2d_ranked_region_residues.csv")
    rows = ["PE", "PP", "PET", "PE − PP", "PE − PET", "PP − PET"]
    positions = sorted(position_summary["position"].unique())
    matrix = (
        position_summary.pivot(index="row", columns="position", values="median_signed_delta")
        .reindex(index=rows, columns=positions)
        .to_numpy()
    )
    vmax = max(float(np.nanquantile(np.abs(matrix), 0.98)), 1e-6)
    fig = plt.figure(figsize=(7.35, 3.25))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.62)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(positions)), positions)
    ax.set_yticks(np.arange(len(rows)), rows)
    ax.set_xlabel("Sequence position")
    ax.axhline(2.5, color="#333333", lw=0.7)
    for x in np.arange(0.5, len(positions), 1):
        ax.axvline(x, color="white", lw=0.35, alpha=0.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.043, pad=0.025)
    cbar.set_label("Median Δscore", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6, length=2)
    ax.text(0.0, -0.19, "N term", transform=ax.transAxes, ha="center", va="top", fontsize=6)
    ax.text(0.5, -0.19, "interior", transform=ax.transAxes, ha="center", va="top", fontsize=6)
    ax.text(1.0, -0.19, "C term", transform=ax.transAxes, ha="center", va="top", fontsize=6)

    ax2 = fig.add_subplot(gs[0, 1])
    top = ranked.head(10).iloc[::-1].reset_index(drop=True)
    region = {
        "N-terminal residue": "N term",
        "interior": "interior",
        "C-terminal residue": "C term",
    }
    labels = [f"{r.original_residue} · {region[r.position_region]}" for r in top.itertuples()]
    y = np.arange(len(top))
    offsets = {"PE": -0.20, "PP": 0.0, "PET": 0.20}
    for surface in SURFACES:
        med = top[f"{surface}_median"].to_numpy(float)
        lo = top[f"{surface}_ci_low"].to_numpy(float)
        hi = top[f"{surface}_ci_high"].to_numpy(float)
        ax2.errorbar(
            med,
            y + offsets[surface],
            xerr=np.vstack([med - lo, hi - med]),
            fmt="o",
            ms=3.0,
            lw=0.7,
            capsize=1.4,
            color=COLORS[surface],
            label=surface,
        )
    ax2.axvline(0, color="#9A9A9A", lw=0.7, ls="--")
    ax2.set_yticks(y, labels)
    ax2.set_xlabel("Paired median Δscore")
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        columnspacing=1.0,
        handletextpad=0.35,
        borderaxespad=0,
    )
    fig.text(0.005, 0.995, "d", ha="left", va="top", fontsize=10, fontweight="bold")
    fig.savefig(PLOTS / "fig2d_regional_effects.svg", bbox_inches="tight")
    fig.savefig(PLOTS / "fig2d_regional_effects.pdf", bbox_inches="tight")
    fig.savefig(PLOTS / "fig2d_regional_effects.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
