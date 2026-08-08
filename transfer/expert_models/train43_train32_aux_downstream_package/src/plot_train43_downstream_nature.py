#!/usr/bin/env python3
"""Nature-style single-panel figures for Train43 downstream comparison."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ORDER = [
    "Train32 baseline",
    "Train32 + legacy v1",
    "Train32 + full v2",
    "Train32 + Tier A/B v2",
    "Train32 + random capacity",
]


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def save(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(base.with_suffix("." + ext), bbox_inches="tight")
    plt.close(fig)


def ordered(df):
    out = df.copy()
    out["_order"] = out["label"].map({x: i for i, x in enumerate(ORDER)}).fillna(999)
    return out.sort_values("_order")


def horizontal_metric(df, mean_col, std_col, xlabel, title, out_base, higher=True, zero_line=False):
    d = ordered(df).dropna(subset=[mean_col])
    if d.empty:
        return
    y = np.arange(len(d))
    vals = d[mean_col].to_numpy(float)
    errs = d[std_col].fillna(0).to_numpy(float) if std_col in d.columns else None
    fig, ax = plt.subplots(figsize=(3.7, 2.4))
    ax.barh(y, vals, xerr=errs, capsize=2, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if zero_line:
        ax.axvline(0, lw=0.7, ls="--")
    span = max(np.nanmax(vals) - np.nanmin(vals), 1e-6)
    for yi, v in zip(y, vals):
        offset = 0.02 * span
        ax.text(v + (offset if v >= 0 else -offset), yi, f"{v:.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=6.2)
    ax.text(0.99, 0.02, "higher is better" if higher else "lower is better",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2)
    save(fig, out_base)


def surface_heatmap(surface_csv: Path, out_base: Path):
    if not surface_csv.exists():
        return
    df = pd.read_csv(surface_csv)
    if df.empty:
        return
    p = df.pivot(index="label", columns="surface", values="R2_mean")
    p = p.reindex(index=[x for x in ORDER if x in p.index])
    surfaces = [x for x in ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"] if x in p.columns]
    p = p[surfaces]
    fig, ax = plt.subplots(figsize=(4.2, 2.35))
    im = ax.imshow(p.to_numpy(float), aspect="auto")
    ax.set_xticks(np.arange(len(surfaces)))
    ax.set_xticklabels(surfaces)
    ax.set_yticks(np.arange(len(p.index)))
    ax.set_yticklabels(p.index)
    ax.set_xlabel("Surface")
    ax.set_title("Known-surface R² by material")
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=5.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("R²")
    save(fig, out_base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    style()
    summary = Path(args.summary_dir)
    out = Path(args.out_dir)
    std_path = summary / "train43_standard_summary.csv"
    loso_path = summary / "train43_loso_summary.csv"
    surf_path = summary / "train43_standard_surface_summary.csv"

    if std_path.exists():
        std = pd.read_csv(std_path)
        horizontal_metric(
            std, "R2_mean", "R2_std", "Known-surface R²", "Known-surface prediction",
            out / "fig1_train43_known_surface_R2", higher=True,
        )
        horizontal_metric(
            std, "worst_surface_R2_mean", "worst_surface_R2_std", "Worst-surface R²",
            "Robustness across known surfaces", out / "fig2_train43_worst_surface_R2", higher=True,
        )
        horizontal_metric(
            std, "tail_RMSE_mean", "tail_RMSE_std", "Tail RMSE", "Extreme-score calibration",
            out / "fig3_train43_tail_RMSE", higher=False,
        )
    if loso_path.exists():
        loso = pd.read_csv(loso_path)
        horizontal_metric(
            loso, "mean_heldout_R2_mean", "mean_heldout_R2_std", "Mean held-out R²",
            "Strict new-surface generalization", out / "fig4_train43_loso_mean_R2",
            higher=True, zero_line=True,
        )
        horizontal_metric(
            loso, "worst_heldout_R2_mean", "worst_heldout_R2_std", "Worst held-out R²",
            "Worst-case new-surface transfer", out / "fig5_train43_loso_worst_R2",
            higher=True, zero_line=True,
        )
    surface_heatmap(surf_path, out / "fig6_train43_surface_R2_heatmap")
    print("Saved Train43 figures to", out)


if __name__ == "__main__":
    main()
