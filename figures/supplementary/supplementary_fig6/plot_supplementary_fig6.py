from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
SURFACES = ["PE", "PP", "PET", "PVC", "nylon", "PMMA"]
COLORS = {
    "PE": "#4C78A8", "PP": "#F28E2B", "PET": "#D9534F",
    "PVC": "#2A9D70", "nylon": "#8E6BB1", "PMMA": "#D5A928",
}


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0, "axes.labelsize": 8.2, "axes.titlesize": 8.3,
        "xtick.labelsize": 7.4, "ytick.labelsize": 7.4, "legend.fontsize": 7.3,
        "axes.linewidth": 0.75, "lines.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def panel_label(ax, text):
    ax.text(-0.08, 1.07, text, transform=ax.transAxes, fontsize=10, fontweight="bold",
            ha="left", va="bottom", clip_on=False)


def plot_a(ax):
    a = pd.read_csv(OUT / "scmtp_attention_weights_long.csv")
    seq = a.Sequence.iloc[0]
    mat, labels = [], []
    for s in SURFACES:
        for q in range(1, 5):
            mat.append(a[(a.surface == s) & (a["query"] == q)].sort_values("position").attention_weight)
            labels.append(f"{s}  Q{q}")
    mat = np.asarray(mat, float)
    im = ax.pcolormesh(
        np.arange(mat.shape[1] + 1) - 0.5,
        np.arange(mat.shape[0] + 1) - 0.5,
        mat, cmap="viridis", vmin=0, vmax=float(mat.max()), shading="flat", rasterized=False,
    )
    ax.set_xlim(-0.5, mat.shape[1] - 0.5)
    ax.set_ylim(mat.shape[0] - 0.5, -0.5)
    ax.set_yticks(np.arange(24), labels)
    ax.tick_params(axis="y", labelsize=7.6, pad=2)
    ax.tick_params(axis="x", labelsize=7.6)
    ax.set_xticks(np.arange(len(seq)), list(seq))
    ax.set_xlabel("Peptide position / residue")
    for y in [3.5, 7.5, 11.5, 15.5, 19.5]:
        ax.axhline(y, color="white", lw=1.2)
    obs = a[a.observation_status == "observed held-out pair"].surface.unique().tolist()
    for i, s in enumerate(SURFACES):
        ax.add_patch(Rectangle((-0.5, 4*i-0.5), len(seq), 4, fill=False,
                               ec=("black" if s in obs else "#C7C7C7"), lw=(1.3 if s in obs else 0.5)))
    obs = a[a.observation_status == "observed held-out pair"].surface.unique().tolist()
    ax.text(1.0, 1.005, f"{seq}   observed: {', '.join(obs)}",
            transform=ax.transAxes, ha="right", va="bottom", color="#444444", fontsize=7.4)
    cax = ax.inset_axes([1.006, 0.08, 0.014, 0.78])
    vmax = float(mat.max())
    levels = np.linspace(0, vmax, 65)
    cax.pcolormesh([0, 1], levels, np.linspace(0, vmax, 64)[:, None],
                   cmap="viridis", vmin=0, vmax=vmax, shading="flat", rasterized=False)
    cax.set_xticks([])
    cax.set_yticks(np.linspace(0, vmax, 4))
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_ylabel("Query weight", rotation=90, labelpad=4)
    panel_label(ax, "a")


def plot_b(fig, spec):
    sub = spec.subgridspec(1, 2, width_ratios=[1.55, 0.9], wspace=0.65)
    ax = fig.add_subplot(sub[0, 0])
    boot = pd.read_csv(OUT / "scmtp_bootstrap_intervals.csv")
    d = boot[boot.analysis == "evidence_decile"]
    for name, color, ls in [("SC-MTP evidence", "#1F2933", "-"),
                            ("Within-sequence permutation", "#8B8B8B", "--")]:
        x = d[d.control == name].sort_values("evidence_decile")
        xx, yy = x.evidence_decile.to_numpy(), x.estimate.to_numpy()
        ax.plot(xx, yy, marker="o", ms=3, color=color, ls=ls, label=("Permuted control" if name == "Within-sequence permutation" else name))
        ax.fill_between(xx, x.ci_low, x.ci_high, color=color, alpha=0.12, lw=0)
    ax.set(xlabel="Within-peptide evidence decile",
           ylabel="Median substitution sensitivity")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.legend(loc="upper left")
    ax.grid(axis="y", color="#E5E7EB", lw=0.5)
    panel_label(ax, "b")
    ax2 = fig.add_subplot(sub[0, 1])
    e = boot[boot.analysis == "surface_enrichment"].set_index("surface").loc[SURFACES].reset_index()
    y = np.arange(6)
    ax2.errorbar(e.estimate, y, xerr=np.vstack([e.estimate-e.ci_low, e.ci_high-e.estimate]),
                 fmt="none", ecolor="#555555", capsize=1.5, lw=0.8)
    ax2.scatter(e.estimate, y, c=[COLORS[s] for s in e.surface], s=22, zorder=3)
    ax2.axvline(1, color="#999999", ls="--", lw=0.8)
    ax2.set_yticks(y, SURFACES)
    ax2.invert_yaxis()
    ax2.set_xlabel("Top-decile enrichment")
    ax2.grid(axis="x", color="#E5E7EB", lw=0.5)


def plot_c(fig, spec):
    sub = spec.subgridspec(2, 1, height_ratios=[0.48, 1.0], hspace=0.34)
    ax0 = fig.add_subplot(sub[0, 0])
    ax0.set_axis_off()
    panel_label(ax0, "c")
    items = [("N-terminal gate", "not implemented", "#B8B8B8"),
             ("C-terminal gate", "not implemented", "#B8B8B8"),
             ("Global residual gate", "160-d vector", "#4C78A8")]
    for i, (name, value, color) in enumerate(items):
        y = 0.78 - i * 0.3
        ax0.add_patch(Rectangle((0.01, y-0.09), 0.06, 0.15, transform=ax0.transAxes,
                                fc=color, ec="#444444", lw=0.6))
        ax0.text(0.10, y, name, transform=ax0.transAxes, va="center")
        ax0.text(0.98, y, value, transform=ax0.transAxes, va="center", ha="right",
                 color="#555555")
    ax = fig.add_subplot(sub[1, 0])
    g = pd.read_csv(OUT / "scmtp_gate_values.csv")
    arrays = [g[g.surface == s].global_residual_gate_mean.to_numpy() for s in SURFACES]
    bp = ax.boxplot(arrays, positions=np.arange(6), widths=0.52, patch_artist=True,
                    showfliers=False, medianprops={"color": "black", "lw": 0.8},
                    whiskerprops={"lw": 0.7}, capprops={"lw": 0.7}, boxprops={"lw": 0.7})
    for patch, s in zip(bp["boxes"], SURFACES):
        patch.set_facecolor(COLORS[s]); patch.set_alpha(0.6)
    ax.set_xticks(np.arange(6), SURFACES, rotation=30, ha="right")
    ax.set_ylabel("Global gate mean")
    ax.grid(axis="y", color="#E5E7EB", lw=0.5)


def plot_d(ax):
    boot = pd.read_csv(OUT / "scmtp_bootstrap_intervals.csv")
    d = boot[boot.analysis == "score_tail_branch"]
    specs = [("low_score_tail_contribution", "#2A9D8F", "Favourable / low-score"),
             ("high_score_tail_contribution", "#C76D4A", "Unfavourable / high-score")]
    for key, color, label in specs:
        x = d[d.branch == key].sort_values("observed_score_decile")
        xx, yy = x.observed_score_decile.to_numpy(), x.estimate.to_numpy()
        ax.plot(xx, yy, marker="o", ms=3, color=color, label=label)
        ax.fill_between(xx, x.ci_low, x.ci_high, color=color, alpha=0.14, lw=0)
    ax.axhline(0, color="#777777", lw=0.8, ls="--")
    ax.set(xlabel="Observed-score decile\n1 = stronger; 10 = weaker",
           ylabel="Signed prediction correction")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.legend(loc="lower right")
    ax.grid(axis="y", color="#E5E7EB", lw=0.5)
    panel_label(ax, "d")


def plot_e(ax):
    hp = pd.read_csv(OUT / "scmtp_hyperparameter_sensitivity.csv")
    labels = ["Single residue\n(default)", "Surface-gated\nmulti-span"]
    x = np.arange(2)
    vals = hp.validation_RMSE_change_vs_default.to_numpy()
    ax.bar(x, vals, color=["#2A9D70", "#8E6BB1"], edgecolor=["black", "#555555"],
           linewidth=[1.0, 0.7], width=0.58)
    for i, (v, rmse) in enumerate(zip(vals, hp.validation_RMSE)):
        ax.text(i, v + 0.0025, f"RMSE {rmse:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax.axhline(0, color="#777777", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel(r"Validation RMSE change")
    ax.set_ylim(-0.008, max(0.055, vals.max()+0.015))
    ax.grid(axis="y", color="#E5E7EB", lw=0.5)
    panel_label(ax, "e")


def main():
    style()
    fig = plt.figure(figsize=(7.09, 8.27), constrained_layout=False)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.55, 1.0, 1.0],
                          width_ratios=[1.12, 0.88], hspace=0.64, wspace=0.42,
                          left=0.13, right=0.90, top=0.955, bottom=0.075)
    axa = fig.add_subplot(gs[0, :]); plot_a(axa)
    plot_b(fig, gs[1, 0])
    plot_c(fig, gs[1, 1])
    axd = fig.add_subplot(gs[2, 0]); plot_d(axd)
    axe = fig.add_subplot(gs[2, 1]); plot_e(axe)
    for suffix, kwargs in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
        fig.savefig(OUT / f"Supplementary_Fig6_SC_MTP_diagnostics.{suffix}", **kwargs)
    fig.savefig(OUT / "Supplementary_Fig6_SC_MTP_diagnostics_preview.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()










