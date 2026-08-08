"""
Publication-style plotting for Train31 / Train30 SC-MTP ablation results.

Direct-run mode: no command-line arguments are required.

Input CSV search order:
    1. seq2surface_runs_transf_6suf_real5d_train31_scmtp_ablation/train31_ablation_summary.csv
    2. train31_train30_ablation_summary.csv
    3. train31_ablation_summary.csv
    4. /mnt/data/train31_train30_ablation_summary.csv

Expected columns include either:
    ablation, label, RMSE, MAE, R2, macro_surface_R2, worst_surface_R2,
    PE_R2, PP_R2, PET_R2, PVC_R2, NYLON_R2, PMMA_R2,
    tail_bin_avg_RMSE, low_bin_mean_residual, high_bin_mean_residual,
    delta_R2_vs_full, delta_RMSE_vs_full, delta_tail_RMSE_vs_full

or the equivalent Train31 summary columns using 'variant' instead of 'ablation'.

Outputs:
    train31_ablation_publication_figures/
        fig1_train31_ablation_dashboard.png/pdf
        fig2_train31_surface_delta_heatmap.png/pdf
        fig3_train31_tail_branch_diagnostics.png/pdf
        fig4_train31_ablation_pareto.png/pdf
"""

from __future__ import annotations

from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

# =========================
# Direct-run paths
# =========================
RUN_DIR = Path("seq2surface_runs_transf_6suf_real5d_train31_ablation_scmtp")
SUMMARY_CSV_CANDIDATES = [
    RUN_DIR / "train31_ablation_summary.csv",
    RUN_DIR / "train31_train30_ablation_summary.csv",
    RUN_DIR / "train31_ablation_summary.csv",
    Path("/mnt/data/train31_train30_ablation_summary.csv"),
]
OUT_DIR = RUN_DIR / "ablation_publication_figures"
if not RUN_DIR.exists():
    OUT_DIR = Path("train31_ablation_publication_figures")

SURFACE_ORDER = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]

# Publication-style palette, deliberately muted.
COLORS = {
    "full_scmtp": "#2E6E9E",
    "single_residue_only": "#5AA469",
    "no_cached_global_embedding": "#4E9A9A",
    "no_high_tail": "#C86B5A",
    "no_low_tail": "#D99546",
    "no_surface_conditioned_attention": "#7F6AAD",
    "normal_motif_pooling": "#B05674",
    "no_motif_branch": "#6B7280",
}
SURFACE_COLORS = {
    "PE": "#4077B5",
    "PP": "#69A3C3",
    "PET": "#6AAE75",
    "PVC": "#E6A85C",
    "NYLON": "#8D7AB8",
    "PMMA": "#C85C5C",
}

# Order used in the ablation design.  The uploaded summary used shortened names.
ORDER = [
    "full_scmtp",
    "no_high_tail",
    "no_low_tail",
    "no_surface_conditioned_attention",
    "normal_motif_pooling",
    "single_residue_only",
    "no_cached_global_embedding",
    "no_motif_branch",
]

SHORT_LABELS = {
    "full_scmtp": "Full\nSC-MTP",
    "no_high_tail": "No high-tail\nbranch",
    "no_low_tail": "No low-tail\nbranch",
    "no_surface_conditioned_attention": "No surface-\nconditioned\nattention",
    "normal_motif_pooling": "Normal\nmotif pooling",
    "single_residue_only": "k=1 only",
    "no_cached_global_embedding": "No cached\nglobal emb.",
    "no_motif_branch": "No motif\nbranch",
}

GROUPS = {
    "full_scmtp": "Full",
    "no_high_tail": "Tail branch",
    "no_low_tail": "Tail branch",
    "no_surface_conditioned_attention": "Pooling",
    "normal_motif_pooling": "Pooling",
    "single_residue_only": "Motif scale",
    "no_cached_global_embedding": "Representation",
    "no_motif_branch": "Representation",
}

GROUP_COLORS = {
    "Full": "#2E6E9E",
    "Tail branch": "#D48545",
    "Pooling": "#8A6BBE",
    "Motif scale": "#5AA469",
    "Representation": "#5F8D8D",
}


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.2,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.dpi": 550,
    })


def resolve_summary_csv() -> Path:
    for p in SUMMARY_CSV_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find Train31 ablation summary CSV. Tried:\n" + "\n".join(map(str, SUMMARY_CSV_CANDIDATES)))


def normalize_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "variant" in df.columns and "ablation" not in df.columns:
        df = df.rename(columns={"variant": "ablation"})
    if "ablation" not in df.columns:
        raise ValueError("Summary CSV must contain column 'ablation' or 'variant'.")

    # Remove reference rows if present, keeping the true ablation variants.
    df = df[~df["ablation"].astype(str).str.startswith("Reference_")].copy()
    df["ablation"] = df["ablation"].astype(str)

    # Keep only variants that appear in the ablation design.
    known = set(ORDER)
    df = df[df["ablation"].isin(known)].copy()
    df["ablation"] = pd.Categorical(df["ablation"], categories=ORDER, ordered=True)
    df = df.sort_values("ablation").reset_index(drop=True)

    for col in df.columns:
        if col not in ["ablation", "label", "status", "description"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "label" not in df.columns:
        df["label"] = df["ablation"].map(SHORT_LABELS).astype(str)
    df["plot_label"] = df["ablation"].astype(str).map(SHORT_LABELS)
    df["group"] = df["ablation"].astype(str).map(GROUPS)
    df["color"] = df["ablation"].astype(str).map(lambda x: COLORS.get(x, "#6B7280"))

    # Compute deltas if not already present.
    if (df["ablation"].astype(str) == "full_scmtp").any():
        base = df[df["ablation"].astype(str) == "full_scmtp"].iloc[0]
        if "delta_R2_vs_full" not in df.columns or df["delta_R2_vs_full"].isna().all():
            df["delta_R2_vs_full"] = df["R2"] - float(base["R2"])
        if "delta_RMSE_vs_full" not in df.columns or df["delta_RMSE_vs_full"].isna().all():
            df["delta_RMSE_vs_full"] = df["RMSE"] - float(base["RMSE"])
        if "delta_tail_RMSE_vs_full" not in df.columns or df["delta_tail_RMSE_vs_full"].isna().all():
            df["delta_tail_RMSE_vs_full"] = df["tail_bin_avg_RMSE"] - float(base["tail_bin_avg_RMSE"])

    return df


def add_panel_label(ax, label: str):
    ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="top", ha="left")


def clean_axes(ax):
    ax.grid(True, axis="y", color="#D8DEE6", alpha=0.55, lw=0.75)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#202A35")


def fig1_dashboard(df: pd.DataFrame, out_dir: Path):
    fig = plt.figure(figsize=(11.6, 8.4), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.43, wspace=0.36)

    # A. Overall R2
    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "A")
    x = np.arange(len(df))
    ax.bar(x, df["R2"], color=df["color"], width=0.68, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(df["plot_label"], rotation=0)
    ax.set_ylabel("Test $R^2$")
    ax.set_title("Ablation impact on overall accuracy")
    ymin = max(0.75, float(df["R2"].min()) - 0.025)
    ymax = min(0.965, float(df["R2"].max()) + 0.015)
    ax.set_ylim(ymin, ymax)
    clean_axes(ax)
    for i, val in enumerate(df["R2"]):
        ax.text(i, val + 0.0025, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8)

    # B. Delta R2 vs full
    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "B")
    delta_df = df[df["ablation"].astype(str) != "full_scmtp"].copy()
    x2 = np.arange(len(delta_df))
    vals = delta_df["delta_R2_vs_full"].astype(float)
    colors = ["#C85C5C" if v < 0 else "#5AA469" for v in vals]
    ax.bar(x2, vals, color=colors, width=0.68, edgecolor="none")
    ax.axhline(0, color="#202A35", lw=0.9, ls="--")
    ax.set_xticks(x2)
    ax.set_xticklabels(delta_df["plot_label"], rotation=0)
    ax.set_ylabel("Δ$R^2$ vs full SC-MTP")
    ax.set_title("Module contribution relative to full model")
    clean_axes(ax)
    for i, val in enumerate(vals):
        ax.text(i, val + (0.0006 if val >= 0 else -0.0006), f"{val:+.4f}",
                ha="center", va="bottom" if val >= 0 else "top", fontsize=7.6)

    # C. Tail error
    ax = fig.add_subplot(gs[1, 0])
    add_panel_label(ax, "C")
    ax.plot(x, df["tail_bin_avg_RMSE"], marker="o", ms=4.8, lw=1.9, color="#1F3A5F", label="Tail-bin RMSE")
    ax2 = ax.twinx()
    ax2.plot(x, df["high_bin_mean_residual"], marker="s", ms=4.5, lw=1.7, color="#C85C5C", label="High-score residual")
    ax2.axhline(0, color="#9AA4B2", lw=0.85, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(df["plot_label"], rotation=0)
    ax.set_ylabel("Tail-bin average RMSE", color="#1F3A5F")
    ax.tick_params(axis="y", labelcolor="#1F3A5F")
    ax2.set_ylabel("High-score tail residual", color="#C85C5C")
    ax2.tick_params(axis="y", labelcolor="#C85C5C")
    ax.set_title("Tail-branch ablations affect score-tail calibration")
    clean_axes(ax)
    lines = ax.get_lines() + ax2.get_lines()[:1]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, frameon=False, loc="upper left")

    # D. Pareto view: R2 vs tail RMSE
    ax = fig.add_subplot(gs[1, 1])
    add_panel_label(ax, "D")
    for _, row in df.iterrows():
        ax.scatter(row["tail_bin_avg_RMSE"], row["R2"], s=78, color=row["color"], edgecolor="white", linewidth=0.8, zorder=3)
        label = str(row["ablation"]).replace("_", " ")
        if row["ablation"] in ["full_scmtp", "single_residue_only", "no_motif_branch", "normal_motif_pooling"]:
            ax.annotate(SHORT_LABELS[str(row["ablation"])].replace("\n", " "),
                        (row["tail_bin_avg_RMSE"], row["R2"]),
                        xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Tail-bin average RMSE")
    ax.set_ylabel("Test $R^2$")
    ax.set_title("Accuracy–tail-error trade-off")
    clean_axes(ax)

    fig.suptitle("Train31 ablation of Train30 SC-MTP modules", fontsize=15.5, fontweight="bold", y=0.985)
    fig.text(0.5, 0.948,
             "Local motif representation is essential; tail branches improve calibration; surface-conditioned pooling outperforms ordinary motif pooling.",
             ha="center", va="center", fontsize=9.2, color="#4B5563")
    fig.savefig(out_dir / "fig1_train31_ablation_dashboard.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_train31_ablation_dashboard.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_surface_delta_heatmap(df: pd.DataFrame, out_dir: Path):
    surface_cols = [f"{s}_R2" for s in SURFACE_ORDER if f"{s}_R2" in df.columns]
    if not surface_cols or not (df["ablation"].astype(str) == "full_scmtp").any():
        return

    base = df[df["ablation"].astype(str) == "full_scmtp"].iloc[0]
    delta = df.copy()
    for col in surface_cols:
        delta[col] = delta[col].astype(float) - float(base[col])

    mat = delta[surface_cols].to_numpy(dtype=float)
    labels = delta["plot_label"].tolist()
    surf_labels = [c.replace("_R2", "") for c in surface_cols]

    vmax = float(np.nanmax(np.abs(mat)))
    vmax = max(vmax, 0.001)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(8.8, 5.6), facecolor="white")
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", norm=norm)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(len(surf_labels)))
    ax.set_xticklabels(surf_labels)
    ax.set_title("Surface-wise Δ$R^2$ relative to full SC-MTP")
    ax.set_xlabel("Surface")
    ax.set_ylabel("Ablation variant")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=7.3, color="#111827")

    cbar = fig.colorbar(im, ax=ax, pad=0.018, shrink=0.90)
    cbar.set_label("Δ$R^2$")
    fig.savefig(out_dir / "fig2_train31_surface_delta_heatmap.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_train31_surface_delta_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_tail_branch_diagnostics(df: pd.DataFrame, out_dir: Path):
    subset_names = ["full_scmtp", "no_high_tail", "no_low_tail", "normal_motif_pooling", "no_motif_branch"]
    sub = df[df["ablation"].astype(str).isin(subset_names)].copy()
    sub["ablation"] = pd.Categorical(sub["ablation"].astype(str), categories=subset_names, ordered=True)
    sub = sub.sort_values("ablation")
    if len(sub) == 0:
        return

    fig = plt.figure(figsize=(10.8, 4.8), facecolor="white")
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    add_panel_label(ax, "A")
    x = np.arange(len(sub))
    width = 0.36
    ax.bar(x - width / 2, sub["low_bin_mean_residual"], width=width, color="#4E9A9A", label="Low-score tail")
    ax.bar(x + width / 2, sub["high_bin_mean_residual"], width=width, color="#C85C5C", label="High-score tail")
    ax.axhline(0, color="#202A35", lw=0.9, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["plot_label"])
    ax.set_ylabel("Mean residual")
    ax.set_title("Tail residuals by ablation")
    ax.legend(frameon=False, loc="lower left")
    clean_axes(ax)

    ax = fig.add_subplot(gs[0, 1])
    add_panel_label(ax, "B")
    ax.bar(x, sub["tail_bin_avg_RMSE"], color=[COLORS.get(str(a), "#6B7280") for a in sub["ablation"].astype(str)], width=0.64)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["plot_label"])
    ax.set_ylabel("Tail-bin average RMSE")
    ax.set_title("Tail-bin error increases after removing tail modules")
    clean_axes(ax)
    for i, val in enumerate(sub["tail_bin_avg_RMSE"]):
        ax.text(i, val + 0.04, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Tail-specific branches improve score-tail calibration", fontsize=14.5, fontweight="bold", y=1.02)
    fig.savefig(out_dir / "fig3_train31_tail_branch_diagnostics.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_train31_tail_branch_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_pareto_and_group_summary(df: pd.DataFrame, out_dir: Path):
    # Group-level aggregate view for manuscript-style conceptual summary.
    group_df = df.groupby("group", observed=True).agg(
        mean_R2=("R2", "mean"),
        best_R2=("R2", "max"),
        mean_tail_RMSE=("tail_bin_avg_RMSE", "mean"),
        n=("ablation", "count"),
    ).reset_index()
    group_df = group_df.sort_values("mean_R2", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), facecolor="white")

    ax = axes[0]
    add_panel_label(ax, "A")
    for _, row in df.iterrows():
        ax.scatter(row["RMSE"], row["R2"], s=78, color=row["color"], edgecolor="white", linewidth=0.8)
        if row["ablation"] in ["full_scmtp", "single_residue_only", "no_cached_global_embedding", "no_motif_branch"]:
            ax.annotate(SHORT_LABELS[str(row["ablation"])].replace("\n", " "), (row["RMSE"], row["R2"]),
                        xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("RMSE")
    ax.set_ylabel("$R^2$")
    ax.set_title("Accuracy trade-off across variants")
    clean_axes(ax)

    ax = axes[1]
    add_panel_label(ax, "B")
    x = np.arange(len(group_df))
    colors = [GROUP_COLORS.get(g, "#6B7280") for g in group_df["group"]]
    ax.bar(x, group_df["mean_R2"], color=colors, width=0.65, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(group_df["group"], rotation=20, ha="right")
    ax.set_ylabel("Mean $R^2$ within group")
    ax.set_title("Ablation groups summarize module importance")
    ymin = max(0.70, float(group_df["mean_R2"].min()) - 0.03)
    ax.set_ylim(ymin, min(0.97, float(group_df["mean_R2"].max()) + 0.02))
    clean_axes(ax)
    for i, row in group_df.iterrows():
        ax.text(x[i], row["mean_R2"] + 0.003, f"n={int(row['n'])}\n{row['mean_R2']:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Mechanistic summary of Train30 ablation results", fontsize=14.5, fontweight="bold", y=1.02)
    fig.savefig(out_dir / "fig4_train31_ablation_pareto_and_group_summary.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig4_train31_ablation_pareto_and_group_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    summary_csv = resolve_summary_csv()
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Using Train31 ablation summary:", summary_csv)
    print("Output directory:", out_dir)

    raw = pd.read_csv(summary_csv)
    df = normalize_table(raw)
    if len(df) == 0:
        raise ValueError("No recognized ablation rows found in summary CSV.")

    # Save a normalized copy for reproducibility.
    df.to_csv(out_dir / "train31_ablation_summary_normalized_for_plotting.csv", index=False)

    fig1_dashboard(df, out_dir)
    fig2_surface_delta_heatmap(df, out_dir)
    fig3_tail_branch_diagnostics(df, out_dir)
    fig4_pareto_and_group_summary(df, out_dir)

    print("Saved figures:")
    for p in sorted(out_dir.glob("fig*.png")):
        print(" ", p)


if __name__ == "__main__":
    main()
