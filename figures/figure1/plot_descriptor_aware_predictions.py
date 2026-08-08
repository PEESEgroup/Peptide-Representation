#!/usr/bin/env python3
"""
Publication-style plotting for Train32 descriptor-aware SC-MTP.

This script follows the visual language of plot_train28_publication_figures_v2.py while
adapting the story to Train32:
  - k=1 surface-conditioned motif pooling as the current best single model;
  - gated global residual and tail-aware heads;
  - descriptor-aware training and sanity controls;
  - distance-stratified evaluation and LOSO diagnostics when available.

Typical usage on the server:

python plot_train32_publication_figures_v2.py \
  --train32_dir seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp \
  --pred seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp/k1_default/predicted_scores_train32_k1_default.csv \
  --out_dir train32_publication_figures_v2

If prediction-level files are absent, the script still generates summary-level figures from
train32_summary.csv, sanity-control summaries, distance-stratified summaries, and LOSO files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional, List

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


SURFACE_ORDER = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
DISTANCE_ORDER = ["dist1", "dist2", "gt2_or_no_match", "no_same_length_train"]

SURFACE_COLORS = {
    "PE": "#2A6FBB",
    "PP": "#1F9E89",
    "PET": "#D95F5F",
    "PVC": "#7B5EA7",
    "NYLON": "#E69F00",
    "PMMA": "#5C8A3C",
}
ACCENT = "#C43B4D"
BLUE = "#2A6FBB"
TEAL = "#1F9E89"
DARK = "#1F2937"
MID = "#6B7280"
LIGHT = "#F3F4F6"
GRID = "#E5E7EB"


# -----------------------------------------------------------------------------
# Style helpers
# -----------------------------------------------------------------------------
def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "axes.linewidth": 1.0,
        "axes.edgecolor": "#111827",
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, label: str, x=-0.10, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=14, fontweight="bold",
            ha="left", va="top", color=DARK)


def clean_axis(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def first_existing(paths: Iterable[Optional[Path]]) -> Optional[Path]:
    for p in paths:
        if p is not None and Path(p).exists():
            return Path(p)
    return None


def load_csv(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not Path(path).exists():
        return None
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))))


def r2_score(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def compute_surface_bin_matrices(df: pd.DataFrame, n_bins=10):
    data = df.copy()
    data["score_bin_id"] = pd.qcut(data["Score"], q=n_bins, labels=False, duplicates="drop")
    n_actual = int(data["score_bin_id"].max() + 1)
    rmse_mat = np.full((len(SURFACE_ORDER), n_actual), np.nan)
    bias_mat = np.full((len(SURFACE_ORDER), n_actual), np.nan)
    count_mat = np.zeros((len(SURFACE_ORDER), n_actual), dtype=int)
    for i, surf in enumerate(SURFACE_ORDER):
        for b in range(n_actual):
            sub = data[(data["surface"] == surf) & (data["score_bin_id"] == b)]
            if len(sub) > 0:
                rmse_mat[i, b] = rmse(sub["Score"], sub["predicted_score"])
                bias_mat[i, b] = float(sub["residual"].mean())
                count_mat[i, b] = len(sub)
    return rmse_mat, bias_mat, count_mat


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
def infer_paths(args):
    train32_dir = Path(args.train32_dir)
    variant_dir = train32_dir / args.variant
    sanity_dir = Path(args.sanity_dir)
    dist_dir = Path(args.distance_dir)
    loso_dir = Path(args.loso_dir)

    paths = {
        "summary": first_existing([
            Path(args.summary) if args.summary else None,
            train32_dir / "train32_summary.csv",
            Path("train32_summary.csv"),
            Path("train32_summary(1).csv"),
        ]),
        "pred": first_existing([
            Path(args.pred) if args.pred else None,
            variant_dir / f"predicted_scores_train32_{args.variant}.csv",
            variant_dir / "predicted_scores_train32_k1_default.csv",
            Path(f"predicted_scores_train32_{args.variant}.csv"),
        ]),
        "surface": first_existing([
            Path(args.surface) if args.surface else None,
            variant_dir / "full_test_surface_metrics_calibrated.csv",
            variant_dir / "test_surface_metrics_calibrated.csv",
        ]),
        "bins": first_existing([
            Path(args.bins) if args.bins else None,
            variant_dir / "full_test_score_bin_diagnostics_calibrated.csv",
            variant_dir / "test_score_bins_calibrated.csv",
        ]),
        "sanity": first_existing([
            Path(args.sanity) if args.sanity else None,
            sanity_dir / "train32_sanity_control_summary.csv",
            Path("train32_sanity_control_summary.csv"),
        ]),
        "distance": first_existing([
            Path(args.distance) if args.distance else None,
            dist_dir / "train32_distance_stratified_summary.csv",
            Path("train32_distance_stratified_summary.csv"),
        ]),
        "distance_pivot": first_existing([
            Path(args.distance_pivot) if args.distance_pivot else None,
            dist_dir / "train32_distance_stratified_r2_pivot.csv",
            Path("train32_distance_stratified_r2_pivot.csv"),
        ]),
        "loso": first_existing([
            Path(args.loso) if args.loso else None,
            loso_dir / "train33_loso_summary.csv",
            Path("train33_loso_summary.csv"),
        ]),
        "loso_agg": first_existing([
            Path(args.loso_agg) if args.loso_agg else None,
            loso_dir / "train33_loso_aggregate_metrics.csv",
            Path("train33_loso_aggregate_metrics.csv"),
        ]),
    }
    return paths


def load_prediction(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not Path(path).exists():
        return None
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if "Score" not in df.columns or "predicted_score" not in df.columns:
        raise ValueError("Prediction CSV must contain Score and predicted_score columns.")
    if "surface" in df.columns:
        df["surface"] = df["surface"].astype(str).str.upper().str.strip()
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df["predicted_score"] = pd.to_numeric(df["predicted_score"], errors="coerce")
    df = df.dropna(subset=["Score", "predicted_score"]).reset_index(drop=True)
    df["residual"] = df["predicted_score"] - df["Score"]
    df["abs_error"] = np.abs(df["residual"])
    return df


def pick_variant(summary: pd.DataFrame, variant: str = "k1_default") -> Optional[pd.Series]:
    if summary is None or summary.empty:
        return None
    if "variant" in summary.columns:
        sub = summary[summary["variant"].astype(str) == variant]
        if len(sub):
            return sub.iloc[0]
    return summary.iloc[0]


def surface_from_summary(summary: Optional[pd.DataFrame], variant: str = "k1_default") -> Optional[pd.DataFrame]:
    row = pick_variant(summary, variant)
    if row is None:
        return None
    rows = []
    for s in SURFACE_ORDER:
        r2_col, rmse_col = f"{s}_R2", f"{s}_RMSE"
        if r2_col in row.index and rmse_col in row.index:
            rows.append({"surface": s, "R2": float(row[r2_col]), "RMSE": float(row[rmse_col])})
    return pd.DataFrame(rows) if rows else None


def score_bins_from_summary(row: Optional[pd.Series]) -> Optional[pd.DataFrame]:
    if row is None:
        return None
    if "tail_bin_avg_RMSE" in row.index and "low_bin_mean_residual" in row.index:
        return pd.DataFrame({
            "bin_id": [1, 10],
            "rmse": [float(row["tail_bin_avg_RMSE"]), float(row["tail_bin_avg_RMSE"])],
            "mean_residual": [float(row["low_bin_mean_residual"]), float(row["high_bin_mean_residual"])],
        })
    return None


# -----------------------------------------------------------------------------
# Fig. 1 dashboard
# -----------------------------------------------------------------------------
def plot_fig1_dashboard(summary, surface, bins, sanity, distance, out_dir, variant="k1_default"):
    if summary is None:
        return
    row = pick_variant(summary, variant)
    if row is None:
        return
    if surface is None:
        surface = surface_from_summary(summary, variant)
    if bins is None:
        bins = score_bins_from_summary(row)

    fig = plt.figure(figsize=(14.4, 8.6))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.0], height_ratios=[1.0, 1.0], hspace=0.36, wspace=0.28)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    # A: model progression and ablation-derived train32 variants
    rows = []
    if "variant" in summary.columns:
        for _, r in summary.iterrows():
            v = str(r["variant"])
            if v == "Reference_Train30_SC_MTP":
                rows.append({"model": "Train30\nSC-MTP", "R2": float(r["R2"]), "RMSE": float(r["RMSE"]), "kind": "reference"})
            elif v == "k1_default":
                rows.append({"model": "Train32\nk=1", "R2": float(r["R2"]), "RMSE": float(r["RMSE"]), "kind": "main"})
            elif v == "multik_gated":
                rows.append({"model": "Train32\nmulti-k gate", "R2": float(r["R2"]), "RMSE": float(r["RMSE"]), "kind": "variant"})
    if not rows:
        rows = [{"model": "Train32\nk=1", "R2": float(row["R2"]), "RMSE": float(row["RMSE"]), "kind": "main"}]
    prog = pd.DataFrame(rows)
    order = {"Train30\nSC-MTP": 0, "Train32\nmulti-k gate": 1, "Train32\nk=1": 2}
    prog["order"] = prog["model"].map(order).fillna(99)
    prog = prog.sort_values("order").reset_index(drop=True)
    x = np.arange(len(prog))
    colors = ["#94A3B8" if k == "reference" else ("#E6A85C" if k == "variant" else BLUE) for k in prog["kind"]]
    axA.bar(x, prog["R2"], color=colors, edgecolor="white", linewidth=1.0, width=0.62)
    for i, r in prog.iterrows():
        axA.text(i, r["R2"] + 0.0012, f"{r['R2']:.4f}\nRMSE {r['RMSE']:.2f}", ha="center", va="bottom", fontsize=8.6)
    axA.set_xticks(x)
    axA.set_xticklabels(prog["model"])
    axA.set_ylabel(r"Test $R^2$")
    axA.set_title("Train32 improves the strongest single-model baseline")
    axA.set_ylim(max(0, prog["R2"].min() - 0.012), min(1, prog["R2"].max() + 0.008))
    clean_axis(axA)
    panel_label(axA, "A")

    # B: surface-wise metrics
    if surface is not None and not surface.empty:
        srf = surface.copy()
        srf["surface"] = srf["surface"].astype(str).str.upper()
        srf = srf.set_index("surface").reindex(SURFACE_ORDER).reset_index()
        y = np.arange(len(srf))
        colors = [SURFACE_COLORS.get(s, "#777777") for s in srf["surface"]]
        axB.hlines(y, 0, srf["R2"], color=[mpl.colors.to_rgba(c, 0.45) for c in colors], linewidth=7)
        axB.scatter(srf["R2"], y, s=135, color=colors, edgecolor="white", linewidth=1.3, zorder=3)
        for yi, r in enumerate(srf.itertuples(index=False)):
            axB.text(float(getattr(r, "R2")) + 0.006, yi, f"{float(getattr(r, 'R2')):.3f}  RMSE {float(getattr(r, 'RMSE')):.2f}", va="center", fontsize=8.8)
        axB.set_yticks(y)
        axB.set_yticklabels(srf["surface"])
        axB.set_xlabel(r"Surface-wise $R^2$")
        axB.set_xlim(max(0, np.nanmin(srf["R2"]) - 0.05), min(1.0, np.nanmax(srf["R2"]) + 0.08))
        axB.set_title("Balanced known-surface prediction")
        clean_axis(axB, grid_axis="x")
    panel_label(axB, "B")

    # C: tail behavior
    tail_vals = [float(row.get("low_bin_mean_residual", np.nan)), float(row.get("high_bin_mean_residual", np.nan))]
    tail_labels = ["Strong-binding\nlow-score tail", "Weak-binding\nhigh-score tail"]
    axC.axhline(0, color=DARK, linewidth=1.1)
    axC.bar(tail_labels, tail_vals, color=[BLUE, ACCENT], alpha=0.88, width=0.55, edgecolor="white")
    for i, v in enumerate(tail_vals):
        if np.isfinite(v):
            axC.text(i, v + (0.12 if v >= 0 else -0.12), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=10, fontweight="bold")
    axC.text(0.03, 0.96, f"Tail RMSE = {float(row.get('tail_bin_avg_RMSE', np.nan)):.2f}", transform=axC.transAxes, ha="left", va="top", fontsize=10,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1"))
    axC.set_ylabel("Mean residual\n(predicted - true)")
    axC.set_title("Tail-aware heads reduce residual compression")
    clean_axis(axC)
    panel_label(axC, "C")

    # D: sanity-control R2 drops or distance R2
    if sanity is not None and not sanity.empty:
        s = sanity[sanity["variant"].astype(str) == variant]
        if len(s) == 0:
            s = sanity.iloc[[0]]
        s = s.iloc[0]
        modes = ["descriptor_roll_by_surface", "surface_label_descriptor_shuffle", "token_shuffle", "token_blank", "global_zero", "all_surface_context_disabled"]
        labels = ["rolled\ndescriptor", "wrong\nsurface", "token\nshuffle", "token\nblank", "global\nzero", "sequence\nonly"]
        drops = [float(s.get(f"{m}_R2_drop", np.nan)) for m in modes]
        x = np.arange(len(modes))
        colors = ["#FBBF24", "#F59E0B", ACCENT, "#B56576", TEAL, "#64748B"]
        axD.bar(x, drops, color=colors, edgecolor="white", linewidth=1.0, width=0.68)
        axD.set_xticks(x)
        axD.set_xticklabels(labels)
        axD.set_ylabel(r"$R^2$ drop")
        axD.set_title("Sanity controls expose model dependencies")
        axD.set_ylim(0, max(0.05, np.nanmax(drops) * 1.18))
        for i, v in enumerate(drops):
            if np.isfinite(v):
                axD.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3)
        clean_axis(axD)
    elif distance is not None and not distance.empty:
        sub = distance[distance["variant"].astype(str) == variant]
        order = [b for b in DISTANCE_ORDER if b in set(sub["distance_bin"])]
        sub = sub.set_index("distance_bin").loc[order].reset_index()
        x = np.arange(len(sub))
        axD.plot(x, sub["R2"], color=DARK, marker="o", linewidth=2.3)
        axD.set_xticks(x)
        axD.set_xticklabels(order, rotation=16, ha="right")
        axD.set_ylabel(r"$R^2$")
        axD.set_title("Performance decreases with sequence distance")
        clean_axis(axD)
    panel_label(axD, "D")

    fig.suptitle("Train32 descriptor-aware SC-MTP: performance and model-dependency diagnostics", fontsize=16.5, fontweight="bold", y=0.985)
    save_figure(fig, out_dir, "fig1_train32_integrated_dashboard")


# -----------------------------------------------------------------------------
# Fig. 2 prediction density
# -----------------------------------------------------------------------------
def plot_fig2_prediction_density(df: Optional[pd.DataFrame], out_dir: Path, max_points=160_000):
    if df is None:
        return
    d = df.copy()
    if len(d) > max_points:
        d = d.sample(max_points, random_state=42)
    y = df["Score"].to_numpy(float)
    p = df["predicted_score"].to_numpy(float)
    R2, RMSE, MAE = r2_score(y, p), rmse(y, p), mae(y, p)

    fig = plt.figure(figsize=(10.8, 8.0))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[4.3, 1.05], height_ratios=[1.05, 4.3], hspace=0.04, wspace=0.04)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])

    xmin = min(df["Score"].min(), df["predicted_score"].min())
    xmax = max(df["Score"].max(), df["predicted_score"].max())
    pad = 0.04 * (xmax - xmin)
    lim = (xmin - pad, xmax + pad)
    cmap = "mako" if "mako" in plt.colormaps() else "viridis"
    hb = ax_main.hexbin(d["Score"], d["predicted_score"], gridsize=85, mincnt=1, cmap=cmap, linewidths=0, bins="log")
    ax_main.plot(lim, lim, color="white", linewidth=3.5, alpha=0.95, zorder=2)
    ax_main.plot(lim, lim, color=DARK, linewidth=1.6, linestyle="--", zorder=3)
    ax_main.set_xlim(lim)
    ax_main.set_ylim(lim)
    ax_main.set_xlabel("True score")
    ax_main.set_ylabel("Predicted score")
    ax_main.set_title("Prediction-vs-true density with strong-binding tail inset")
    clean_axis(ax_main)
    cbar = fig.colorbar(hb, ax=ax_main, fraction=0.046, pad=0.02)
    cbar.set_label("log(count)")
    txt = f"N = {len(df):,}\nRMSE = {RMSE:.3f}\nMAE = {MAE:.3f}\n$R^2$ = {R2:.4f}"
    ax_main.text(0.04, 0.96, txt, transform=ax_main.transAxes, ha="left", va="top", fontsize=10.5,
                 bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#CBD5E1", alpha=0.94))
    q_low = np.quantile(df["Score"], 0.08)
    inset = inset_axes(ax_main, width="38%", height="35%", loc="lower right", borderpad=1.15)
    tail = d[d["Score"] <= q_low]
    if len(tail) > 100:
        inset.hexbin(tail["Score"], tail["predicted_score"], gridsize=35, mincnt=1, cmap=cmap, linewidths=0, bins="log")
        ttmin = min(tail["Score"].min(), tail["predicted_score"].min())
        ttmax = max(tail["Score"].max(), tail["predicted_score"].max())
        inset.plot([ttmin, ttmax], [ttmin, ttmax], "--", color="white", lw=2.3)
        inset.plot([ttmin, ttmax], [ttmin, ttmax], "--", color=DARK, lw=1.0)
        inset.set_title("strong-binding tail", fontsize=8.4)
        inset.tick_params(labelsize=7)
        inset.grid(False)
    ax_top.hist(df["Score"], bins=80, color="#94A3B8", alpha=0.75, density=True, edgecolor="none")
    ax_top.set_xlim(lim)
    ax_top.axis("off")
    ax_right.hist(df["predicted_score"], bins=80, color=ACCENT, alpha=0.65, orientation="horizontal", density=True, edgecolor="none")
    ax_right.set_ylim(lim)
    ax_right.axis("off")
    panel_label(ax_main, "A", x=-0.12, y=1.08)
    save_figure(fig, out_dir, "fig2_prediction_vs_true_density_inset")


# -----------------------------------------------------------------------------
# Fig. 3 error atlas
# -----------------------------------------------------------------------------
def plot_fig3_error_atlas(df: Optional[pd.DataFrame], out_dir: Path):
    if df is None or "surface" not in df.columns:
        return
    rmse_mat, bias_mat, _ = compute_surface_bin_matrices(df, n_bins=10)
    fig = plt.figure(figsize=(13.2, 5.4))
    gs = GridSpec(1, 2, figure=fig, wspace=0.26)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(rmse_mat, aspect="auto", cmap="YlOrRd")
    ax1.set_title("RMSE by surface and score decile")
    ax1.set_xlabel("Score decile: low → high")
    ax1.set_ylabel("Surface")
    ax1.set_yticks(np.arange(len(SURFACE_ORDER)))
    ax1.set_yticklabels(SURFACE_ORDER)
    ax1.set_xticks(np.arange(rmse_mat.shape[1]))
    ax1.set_xticklabels([str(i + 1) for i in range(rmse_mat.shape[1])])
    for i in range(rmse_mat.shape[0]):
        for j in range(rmse_mat.shape[1]):
            if np.isfinite(rmse_mat[i, j]):
                ax1.text(j, i, f"{rmse_mat[i, j]:.1f}", ha="center", va="center", fontsize=7.5, color="black")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.02, label="RMSE")
    panel_label(ax1, "A")
    vmax = np.nanmax(np.abs(bias_mat))
    im2 = ax2.imshow(bias_mat, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax2.set_title("Mean residual by surface and score decile")
    ax2.set_xlabel("Score decile: low → high")
    ax2.set_yticks(np.arange(len(SURFACE_ORDER)))
    ax2.set_yticklabels(SURFACE_ORDER)
    ax2.set_xticks(np.arange(bias_mat.shape[1]))
    ax2.set_xticklabels([str(i + 1) for i in range(bias_mat.shape[1])])
    for i in range(bias_mat.shape[0]):
        for j in range(bias_mat.shape[1]):
            if np.isfinite(bias_mat[i, j]):
                ax2.text(j, i, f"{bias_mat[i, j]:+.1f}", ha="center", va="center", fontsize=7.2, color="black")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02, label="Predicted - true")
    panel_label(ax2, "B")
    fig.suptitle("Surface × score-bin residual landscape", fontsize=15.5, fontweight="bold", y=1.02)
    save_figure(fig, out_dir, "fig3_surface_scorebin_error_atlas")


# -----------------------------------------------------------------------------
# Fig. 4 residual distributions
# -----------------------------------------------------------------------------
def plot_fig4_residual_distribution(df: Optional[pd.DataFrame], out_dir: Path):
    if df is None or "surface" not in df.columns:
        return
    fig = plt.figure(figsize=(13.0, 5.8))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.55, 1.0], wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    data = [df.loc[df["surface"] == s, "residual"].dropna().to_numpy(float) for s in SURFACE_ORDER]
    vp = ax1.violinplot(data, positions=np.arange(len(SURFACE_ORDER)), widths=0.78, showmeans=False, showmedians=False, showextrema=False)
    for body, s in zip(vp["bodies"], SURFACE_ORDER):
        body.set_facecolor(SURFACE_COLORS[s])
        body.set_edgecolor("white")
        body.set_alpha(0.72)
    for i, vals in enumerate(data):
        if len(vals):
            q1, med, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
            ax1.plot([i - 0.24, i + 0.24], [med, med], color=DARK, lw=2)
            ax1.plot([i, i], [q1, q3], color=DARK, lw=3, alpha=0.85)
    ax1.axhline(0, color=DARK, lw=1.2, ls="--")
    ax1.set_xticks(np.arange(len(SURFACE_ORDER)))
    ax1.set_xticklabels(SURFACE_ORDER)
    ax1.set_ylabel("Residual (predicted - true)")
    ax1.set_title("Residual distribution by surface")
    clean_axis(ax1)
    panel_label(ax1, "A")
    dd = df.copy()
    dd["global_decile"] = pd.qcut(dd["Score"], q=10, labels=False, duplicates="drop")
    low = dd[dd["global_decile"] == dd["global_decile"].min()].groupby("surface")["residual"].mean().reindex(SURFACE_ORDER)
    high = dd[dd["global_decile"] == dd["global_decile"].max()].groupby("surface")["residual"].mean().reindex(SURFACE_ORDER)
    y = np.arange(len(SURFACE_ORDER))
    ax2.barh(y + 0.18, low.values, height=0.34, color=BLUE, alpha=0.85, label="Low-score tail")
    ax2.barh(y - 0.18, high.values, height=0.34, color=ACCENT, alpha=0.85, label="High-score tail")
    ax2.axvline(0, color=DARK, lw=1.1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(SURFACE_ORDER)
    ax2.set_xlabel("Mean residual")
    ax2.set_title("Tail bias remains surface-dependent")
    ax2.legend(frameon=False)
    clean_axis(ax2, grid_axis="x")
    panel_label(ax2, "B")
    save_figure(fig, out_dir, "fig4_surface_residual_and_tail_bias")


# -----------------------------------------------------------------------------
# Fig. 5 sequence error signature
# -----------------------------------------------------------------------------
def aa_frequency(seqs: List[str]) -> pd.Series:
    counts = {aa: 0 for aa in AA_ORDER}
    total = 0
    for seq in seqs:
        for aa in str(seq):
            if aa in counts:
                counts[aa] += 1
                total += 1
    return pd.Series({aa: counts[aa] / max(total, 1) for aa in AA_ORDER})


def positional_matrix(seqs: List[str], max_len: Optional[int] = None) -> np.ndarray:
    if not seqs:
        return np.zeros((len(AA_ORDER), 1))
    if max_len is None:
        max_len = max(len(str(s)) for s in seqs)
    mat = np.zeros((len(AA_ORDER), max_len), dtype=float)
    cnt = np.zeros(max_len, dtype=float)
    aa_to_i = {aa: i for i, aa in enumerate(AA_ORDER)}
    for seq in seqs:
        seq = str(seq)
        for j, aa in enumerate(seq[:max_len]):
            if aa in aa_to_i:
                mat[aa_to_i[aa], j] += 1
                cnt[j] += 1
    return mat / np.maximum(cnt[None, :], 1.0)


def plot_fig5_sequence_error_signature(df: Optional[pd.DataFrame], out_dir: Path, top_frac=0.05):
    if df is None or "Sequence" not in df.columns:
        return
    d = df.dropna(subset=["Sequence", "abs_error"]).copy()
    if len(d) < 1000:
        return
    high = d.nlargest(max(200, int(len(d) * top_frac)), "abs_error")
    low = d.nsmallest(max(200, int(len(d) * top_frac)), "abs_error")
    high_freq = aa_frequency(high["Sequence"].tolist())
    low_freq = aa_frequency(low["Sequence"].tolist())
    enrich = high_freq - low_freq
    max_len = int(np.percentile(d["Sequence"].astype(str).str.len(), 99))
    max_len = max(8, min(max_len, 30))
    high_pos = positional_matrix(high["Sequence"].tolist(), max_len=max_len)
    low_pos = positional_matrix(low["Sequence"].tolist(), max_len=max_len)
    diff_pos = high_pos - low_pos
    fig = plt.figure(figsize=(14.0, 8.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.1], wspace=0.25, hspace=0.36)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    x = np.arange(len(AA_ORDER))
    ax1.bar(x - 0.18, low_freq.loc[AA_ORDER], width=0.36, color="#9CA3AF", label="low-error", edgecolor="white")
    ax1.bar(x + 0.18, high_freq.loc[AA_ORDER], width=0.36, color=ACCENT, label="high-error", edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(AA_ORDER)
    ax1.set_ylabel("Amino-acid frequency")
    ax1.set_title("Composition of high-error vs low-error peptides")
    ax1.legend(frameon=False)
    clean_axis(ax1)
    panel_label(ax1, "A")
    colors = [ACCENT if v > 0 else "#3B82F6" for v in enrich.loc[AA_ORDER]]
    ax2.axhline(0, color=DARK, lw=1.0)
    ax2.bar(x, enrich.loc[AA_ORDER], color=colors, edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(AA_ORDER)
    ax2.set_ylabel("Frequency difference")
    ax2.set_title("High-error enrichment (high - low)")
    clean_axis(ax2)
    panel_label(ax2, "B")
    im3 = ax3.imshow(high_pos, aspect="auto", cmap="YlGnBu", vmin=0, vmax=np.nanmax(high_pos) if np.nanmax(high_pos) > 0 else 1)
    ax3.set_yticks(np.arange(len(AA_ORDER)))
    ax3.set_yticklabels(AA_ORDER)
    ax3.set_xticks(np.arange(max_len))
    ax3.set_xticklabels(np.arange(1, max_len + 1))
    ax3.set_xlabel("Residue position")
    ax3.set_ylabel("Amino acid")
    ax3.set_title("High-error positional amino-acid frequency")
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.02)
    panel_label(ax3, "C")
    vmax = np.nanmax(np.abs(diff_pos)) if np.isfinite(diff_pos).any() else 1
    im4 = ax4.imshow(diff_pos, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax4.set_yticks(np.arange(len(AA_ORDER)))
    ax4.set_yticklabels(AA_ORDER)
    ax4.set_xticks(np.arange(max_len))
    ax4.set_xticklabels(np.arange(1, max_len + 1))
    ax4.set_xlabel("Residue position")
    ax4.set_ylabel("Amino acid")
    ax4.set_title("Position enrichment: high-error minus low-error")
    fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.02)
    panel_label(ax4, "D")
    fig.suptitle("Sequence-level residual signature", fontsize=15.5, fontweight="bold", y=0.995)
    save_figure(fig, out_dir, "fig5_sequence_error_signature")


# -----------------------------------------------------------------------------
# Fig. 6 generalization diagnostics
# -----------------------------------------------------------------------------
def plot_fig6_generalization_diagnostics(sanity: Optional[pd.DataFrame], distance: Optional[pd.DataFrame], loso: Optional[pd.DataFrame], out_dir: Path, variant="k1_default"):
    if sanity is None and distance is None and loso is None:
        return
    fig = plt.figure(figsize=(14.0, 7.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    # A. R2 drops
    if sanity is not None and not sanity.empty:
        sub = sanity[sanity["variant"].astype(str) == variant]
        if len(sub) == 0:
            sub = sanity.iloc[[0]]
        s = sub.iloc[0]
        modes = ["descriptor_roll_by_surface", "surface_label_descriptor_shuffle", "token_shuffle", "token_blank", "global_zero", "all_surface_context_disabled"]
        labels = ["rolled\ndescriptor", "wrong\nsurface", "token\nshuffle", "token\nblank", "global\nzero", "sequence\nonly"]
        drops = [float(s.get(f"{m}_R2_drop", np.nan)) for m in modes]
        ax1.bar(np.arange(len(drops)), drops, color=["#FBBF24", "#F59E0B", ACCENT, "#B56576", TEAL, "#64748B"], edgecolor="white")
        ax1.set_xticks(np.arange(len(drops)))
        ax1.set_xticklabels(labels)
        ax1.set_ylabel(r"$R^2$ drop")
        ax1.set_title("Sanity controls")
        clean_axis(ax1)
    else:
        ax1.axis("off")
    panel_label(ax1, "A")

    # B. Distance-stratified performance
    if distance is not None and not distance.empty:
        for v, color in [("k1_default", BLUE), ("multik_gated", "#E6A85C")]:
            sub = distance[distance["variant"].astype(str) == v]
            if len(sub):
                order = [b for b in DISTANCE_ORDER if b in set(sub["distance_bin"])]
                sub = sub.set_index("distance_bin").loc[order].reset_index()
                x = np.arange(len(sub))
                ax2.plot(x, sub["R2"], marker="o", linewidth=2.2, color=color, label=v)
        if distance is not None and not distance.empty:
            order = [b for b in DISTANCE_ORDER if b in set(distance["distance_bin"])]
            ax2.set_xticks(np.arange(len(order)))
            ax2.set_xticklabels(order, rotation=18, ha="right")
        ax2.set_ylabel(r"$R^2$")
        ax2.set_title("R² decreases with nearest train-sequence distance")
        ax2.legend(frameon=False)
        clean_axis(ax2)
    else:
        ax2.axis("off")
    panel_label(ax2, "B")

    # C. Distance bin counts
    if distance is not None and not distance.empty:
        sub = distance[distance["variant"].astype(str) == variant]
        if len(sub):
            order = [b for b in DISTANCE_ORDER if b in set(sub["distance_bin"])]
            sub = sub.set_index("distance_bin").loc[order].reset_index()
            x = np.arange(len(sub))
            ax3.bar(x, sub["N"], color="#94A3B8", edgecolor="white")
            ax3.set_xticks(x)
            ax3.set_xticklabels(order, rotation=18, ha="right")
            ax3.set_ylabel("Test rows")
            ax3.set_title("Current split is dominated by local neighbors")
            for i, n in enumerate(sub["N"]):
                ax3.text(i, n, f"{int(n):,}", ha="center", va="bottom", fontsize=8, rotation=90)
            clean_axis(ax3)
    else:
        ax3.axis("off")
    panel_label(ax3, "C")

    # D. LOSO if available
    if loso is not None and not loso.empty and "heldout_R2" in loso.columns:
        comp = loso[loso["status"].astype(str) == "complete"].copy() if "status" in loso.columns else loso.copy()
        if len(comp):
            comp = comp.sort_values("heldout_surface")
            x = np.arange(len(comp))
            ax4.bar(x, comp["heldout_R2"], color=[SURFACE_COLORS.get(s, "#777") for s in comp["heldout_surface"]], edgecolor="white")
            ax4.axhline(0, color=DARK, lw=1.1, ls="--")
            ax4.set_xticks(x)
            ax4.set_xticklabels(comp["heldout_surface"])
            ax4.set_ylabel("Held-out-surface $R^2$")
            ax4.set_title("LOSO exposes new-surface transfer gap")
            clean_axis(ax4)
    else:
        ax4.axis("off")
        ax4.text(0.5, 0.5, "LOSO results not found\n(run Train33 / Train34A)", ha="center", va="center", color=MID, fontsize=12)
    panel_label(ax4, "D")

    fig.suptitle("Train32 generalization diagnostics: sequence distance, controls, and surface transfer", fontsize=16.0, fontweight="bold", y=0.99)
    save_figure(fig, out_dir, "fig6_sanity_distance_loso_diagnostics")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train32_dir", type=str, default="seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp")
    parser.add_argument("--variant", type=str, default="k1_default")
    parser.add_argument("--pred", type=str, default=None)
    parser.add_argument("--summary", type=str, default=None)
    parser.add_argument("--surface", type=str, default=None)
    parser.add_argument("--bins", type=str, default=None)
    parser.add_argument("--sanity_dir", type=str, default="seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp_sanity_controls")
    parser.add_argument("--sanity", type=str, default=None)
    parser.add_argument("--distance_dir", type=str, default="seq2surface_runs_transf_6suf_real5d_train32_distance_stratified")
    parser.add_argument("--distance", type=str, default=None)
    parser.add_argument("--distance_pivot", type=str, default=None)
    parser.add_argument("--loso_dir", type=str, default="seq2surface_runs_transf_6suf_real5d_train33_loso_descriptor_scmtp")
    parser.add_argument("--loso", type=str, default=None)
    parser.add_argument("--loso_agg", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="train32_publication_figures_v2")
    parser.add_argument("--max_scatter_points", type=int, default=160000)
    args = parser.parse_args()

    setup_style()
    paths = infer_paths(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = load_csv(paths["summary"])
    surface = load_csv(paths["surface"])
    bins = load_csv(paths["bins"])
    sanity = load_csv(paths["sanity"])
    distance = load_csv(paths["distance"])
    loso = load_csv(paths["loso"])
    pred = load_prediction(paths["pred"])

    # Fallbacks from summary.
    if surface is None:
        surface = surface_from_summary(summary, args.variant)

    manifest = pd.DataFrame([{"input_type": k, "path": str(v) if v is not None else "NOT_FOUND"} for k, v in paths.items()])
    manifest.to_csv(out_dir / "plot_input_manifest.csv", index=False)

    plot_fig1_dashboard(summary, surface, bins, sanity, distance, out_dir, variant=args.variant)
    plot_fig2_prediction_density(pred, out_dir, max_points=args.max_scatter_points)
    plot_fig3_error_atlas(pred, out_dir)
    plot_fig4_residual_distribution(pred, out_dir)
    plot_fig5_sequence_error_signature(pred, out_dir)
    plot_fig6_generalization_diagnostics(sanity, distance, loso, out_dir, variant=args.variant)

    print(f"Saved Train32 publication-style figures to: {out_dir}")
    print("Generated files:")
    for p in sorted(out_dir.glob("fig*.png")):
        print("  ", p)


if __name__ == "__main__":
    main()
