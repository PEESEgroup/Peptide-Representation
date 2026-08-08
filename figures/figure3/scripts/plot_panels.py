from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from figure3_common import COLORS, F3, SURFACE_COLORS, SURFACES, apply_nature_style


def clean_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def panel_label(ax, label: str) -> None:
    ax.text(-0.14, 1.08, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def draw_a(ax, label: bool = True) -> None:
    df = pd.read_csv(F3 / "data" / "fig3a_surface_metrics.csv")
    surfaces = ["PE", "PET", "PVC", "PMMA"]
    y = np.arange(len(surfaces))[::-1]
    offsets = {"expert_gain": 0.12, "total_gain": -0.12}
    style = {
        "expert_gain": ("Experts", COLORS["experts"], "o"),
        "total_gain": ("Experts + pretraining", COLORS["pretrained"], "s"),
    }
    for contrast in ("expert_gain", "total_gain"):
        sub = df.loc[df["contrast"] == contrast].set_index("heldout_surface").loc[surfaces]
        yy = y + offsets[contrast]
        color = style[contrast][1]
        ax.errorbar(
            sub["delta_rmse"],
            yy,
            xerr=np.vstack([sub["delta_rmse"] - sub["ci_low"], sub["ci_high"] - sub["delta_rmse"]]),
            fmt=style[contrast][2],
            ms=4.0,
            color=color,
            ecolor=color,
            elinewidth=0.8,
            capsize=2,
            label=style[contrast][0],
            zorder=3,
        )
    ax.axvline(0, color="#9AA0A6", ls="--", lw=0.75)
    ax.set_yticks(y, surfaces)
    ax.set_ylim(-0.65, len(surfaces) - 0.35)
    ax.set_xlim(-1.48, 0.20)
    ax.set_xlabel(r"$\Delta$RMSE vs SC-MTP (positive is better)")
    nmap = df.drop_duplicates("heldout_surface").set_index("heldout_surface")["test_n"]
    for yi, surface in zip(y, surfaces):
        ax.text(0.16, yi, f"$n$={int(nmap[surface]):,}", ha="right", va="center", fontsize=6.3, color="#555555")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.01, -0.01), handletextpad=0.5)
    clean_axis(ax)
    if label:
        panel_label(ax, "a")


def draw_b(fig, ax, entropy_ax=None, label: bool = True) -> None:
    mat = pd.read_csv(F3 / "data" / "fig3b_surface_expert_matrix.csv").set_index("surface").loc[SURFACES]
    ent = pd.read_csv(F3 / "data" / "fig3b_routing_entropy.csv").set_index("surface").loc[SURFACES]
    cmap = LinearSegmentedColormap.from_list("route", ["#FFFFFF", "#A9DDD6", "#2C7FB8", "#173F5F"])
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=max(0.40, mat.to_numpy().max()))
    ax.set_yticks(np.arange(len(SURFACES)), SURFACES)
    ax.set_xticks(np.arange(mat.shape[1]), [str(i) for i in range(1, mat.shape[1] + 1)])
    ax.set_xlabel("Checkpoint-native expert index")
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", length=0)
    for i, surface in enumerate(SURFACES):
        ax.add_patch(plt.Rectangle((-0.88, i - 0.5), 0.18, 1, color=SURFACE_COLORS[surface], clip_on=False))
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("Routing probability", fontsize=6.6)
    cbar.ax.tick_params(labelsize=6, width=0.5, length=2)
    if entropy_ax is not None:
        y = np.arange(len(SURFACES))
        entropy_ax.barh(y, ent["effective_experts"], color="#6A9FB5", height=0.52)
        entropy_ax.set_ylim(len(SURFACES) - 0.5, -0.5)
        entropy_ax.set_yticks([])
        entropy_ax.set_xlabel(r"$e^H$")
        entropy_ax.set_title("Effective\nexperts", fontsize=6.5, pad=2)
        entropy_ax.set_xlim(0, max(9, ent["effective_experts"].max() * 1.08))
        clean_axis(entropy_ax)
    if label:
        panel_label(ax, "b")


def draw_c(ax, label: bool = True) -> None:
    df = pd.read_csv(F3 / "data" / "fig3c_pretraining_gain.csv")
    y = np.arange(len(SURFACES))[::-1]
    styles = {
        "sequence-disjoint": ("Sequence-disjoint", "#6E7F8D", "o", 0.11),
        "strict LOSO": ("Strict LOSO", COLORS["pretrained"], "s", -0.11),
    }
    for regime, (name, color, marker, offset) in styles.items():
        sub = df.loc[df["regime"] == regime].set_index("surface")
        xs, lo, hi, yy = [], [], [], []
        for yi, surface in zip(y, SURFACES):
            if surface not in sub.index:
                continue
            row = sub.loc[surface]
            xs.append(row["delta_rmse_pretraining"])
            lo.append(row["ci_low"])
            hi.append(row["ci_high"])
            yy.append(yi + offset)
        xs = np.asarray(xs)
        ax.errorbar(
            xs,
            yy,
            xerr=np.vstack([xs - np.asarray(lo), np.asarray(hi) - xs]),
            fmt=marker,
            ms=4,
            color=color,
            ecolor=color,
            capsize=2,
            elinewidth=0.8,
            label=name,
        )
    ax.axvline(0, color="#9AA0A6", ls="--", lw=0.75)
    ax.set_xscale("symlog", linthresh=0.01, linscale=0.7, base=10)
    ax.set_xlim(-0.13, 1.25)
    ax.set_xticks([-0.1, -0.01, 0, 0.01, 0.1, 1.0])
    ax.set_xticklabels(["-0.1", "-0.01", "0", "0.01", "0.1", "1"])
    ax.set_yticks(y, SURFACES)
    ax.set_ylim(-0.6, len(SURFACES) - 0.4)
    ax.set_xlabel(r"Pretraining gain, $\Delta$RMSE (positive is better)")
    ax.legend(frameon=False, loc="upper left")
    clean_axis(ax)
    if label:
        panel_label(ax, "c")


def draw_d(ax, label: bool = True) -> None:
    df = pd.read_csv(F3 / "data" / "fig3d_gain_decomposition.csv")
    regimes = ["Sequence-disjoint", "Low-resource surfaces", "Strict LOSO"]
    y = np.arange(len(regimes))[::-1]
    styles = {
        "Expert capacity": (COLORS["experts"], "o", 0.18),
        "Additional pretraining": (COLORS["pretrained"], "s", 0),
        "Total expert + pretraining": (COLORS["total"], "^", -0.18),
    }
    for contrast, (color, marker, offset) in styles.items():
        sub = df.loc[df["contrast"] == contrast].set_index("regime").loc[regimes]
        x = sub["delta_rmse"].to_numpy()
        ax.errorbar(
            x,
            y + offset,
            xerr=np.vstack([x - sub["ci_low"].to_numpy(), sub["ci_high"].to_numpy() - x]),
            fmt=marker,
            ms=4,
            color=color,
            ecolor=color,
            capsize=2,
            elinewidth=0.8,
            label=contrast,
        )
    ax.axvline(0, color="#9AA0A6", ls="--", lw=0.75)
    ax.set_yticks(y, ["Sequence-\ndisjoint", "Low-resource\nsurfaces", "Strict LOSO"])
    ax.set_ylim(-0.55, len(regimes) - 0.45)
    ax.set_xlim(-0.66, 0.39)
    ax.set_xlabel(r"$\Delta$RMSE (positive is better)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.98), handletextpad=0.45)
    clean_axis(ax)
    if label:
        panel_label(ax, "d")


apply_nature_style()


