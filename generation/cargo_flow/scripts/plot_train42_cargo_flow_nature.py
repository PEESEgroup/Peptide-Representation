#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "random_control": "#4D4D4D",
    "heuristic_hac": "#D55E00",
    "train32_target_only": "#0072B2",
    "response_profile": "#009E73",
    "calibrated_response_profile": "#56B4E9",
    "cargo_flow": "#CC79A7",
}
ORDER = ["random_control", "heuristic_hac", "train32_target_only", "response_profile", "calibrated_response_profile", "cargo_flow"]
LABELS = {
    "random_control": "Random\ncontrol",
    "heuristic_hac": "H/A/C\nheuristic",
    "train32_target_only": "Train32\ntarget-only",
    "response_profile": "Response\nprofile",
    "calibrated_response_profile": "Calibrated\nresponse",
    "cargo_flow": "CARGO-Flow",
}


def set_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, out_base):
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def ordered(df):
    df = df.copy()
    df["_order"] = df["method"].map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return df.sort_values("_order")


def bar_panel(ax, df, col, xlabel, lower_better=False, panel="a"):
    sub = ordered(df)
    y = np.arange(len(sub))
    vals = pd.to_numeric(sub[col], errors="coerce") if col in sub.columns else pd.Series([np.nan]*len(sub))
    colors = [COLORS.get(m, "#999999") for m in sub["method"]]
    ax.axvline(0, color="#222222", lw=0.7)
    ax.barh(y, vals, color=colors, height=0.62, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(m, m) for m in sub["method"]])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title("lower is better" if lower_better else "higher is better")
    ax.text(-0.18, 1.05, panel, transform=ax.transAxes, weight="bold", fontsize=8)
    finite = vals[np.isfinite(vals)]
    if len(finite):
        xmax = max(abs(finite.min()), abs(finite.max()), 1e-6)
        ax.set_xlim(finite.min() - 0.20*xmax, finite.max() + 0.30*xmax)
        for i, v in enumerate(vals):
            if not np.isfinite(v):
                continue
            ha = "left" if v >= 0 else "right"
            dx = 0.03 * xmax if v >= 0 else -0.03 * xmax
            ax.text(v + dx, i, f"{v:.2f}", va="center", ha=ha, fontsize=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    set_style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.summary_csv)

    # Determine metric columns, falling back to internal summaries if common fields are absent.
    target_col = "common_target_pred_mean_topN" if "common_target_pred_mean_topN" in df.columns else "target_score_mean_topN"
    sel_col = "common_selectivity_gap_mean_topN" if "common_selectivity_gap_mean_topN" in df.columns else "selectivity_gap_mean_topN"
    div_col = "pairwise_edit_distance_topN" if "pairwise_edit_distance_topN" in df.columns else "pairwise_distance_topN"
    nov_col = "novelty_mean_topN"

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.55})
    bar_panel(axes[0], df, target_col, "Common target score\n(lower is better)", lower_better=True, panel="a")
    bar_panel(axes[1], df, sel_col, "Selectivity gap\n(higher is better)", lower_better=False, panel="b")
    bar_panel(axes[2], df, div_col, "Sequence diversity\n(higher is better)", lower_better=False, panel="c")
    bar_panel(axes[3], df, nov_col, "Novelty\n(higher is better)", lower_better=False, panel="d")
    save(fig, out_dir / "fig1_train42_cargo_common_validation")

    lift_cols = [c for c in ["target_lift_vs_random_positive", "target_lift_vs_best_heur_positive", "selectivity_lift_vs_best_heur"] if c in df.columns]
    if lift_cols:
        fig, axes = plt.subplots(1, len(lift_cols), figsize=(2.4*len(lift_cols), 2.7), gridspec_kw={"wspace": 0.55})
        if len(lift_cols) == 1:
            axes = [axes]
        labels = {
            "target_lift_vs_random_positive": "Target lift\nvs random",
            "target_lift_vs_best_heur_positive": "Target lift\nvs best heuristic",
            "selectivity_lift_vs_best_heur": "Selectivity lift\nvs best heuristic",
        }
        for j, col in enumerate(lift_cols):
            bar_panel(axes[j], df, col, labels.get(col, col), lower_better=False, panel=chr(ord('a')+j))
        save(fig, out_dir / "fig2_train42_cargo_lift")

    # Pareto scatter.
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    x = pd.to_numeric(df.get(div_col, np.nan), errors="coerce")
    y = pd.to_numeric(df.get(target_col, np.nan), errors="coerce")
    size = pd.to_numeric(df.get(sel_col, 1.0), errors="coerce").fillna(0.0)
    size = 40 + 120 * (size - size.min()) / max(size.max() - size.min(), 1e-6)
    for _, r in df.iterrows():
        m = r["method"]
        xv = float(r.get(div_col, np.nan))
        yv = float(r.get(target_col, np.nan))
        sv = float(size.loc[r.name]) if hasattr(size, 'loc') else 80
        if not np.isfinite(xv) or not np.isfinite(yv):
            continue
        ax.scatter(xv, yv, s=sv, color=COLORS.get(m, "#999999"), edgecolor="white", lw=0.5)
        ax.text(xv + 0.02, yv, LABELS.get(m, m).replace("\n", " "), fontsize=5.8, va="center")
    ax.set_xlabel("Sequence diversity")
    ax.set_ylabel("Common target score\n(lower is better)")
    ax.set_title("Train42 affinity–diversity–selectivity trade-off")
    ax.grid(True, color="#ECECEC", lw=0.5)
    ax.text(-0.18, 1.05, "a", transform=ax.transAxes, weight="bold", fontsize=8)
    save(fig, out_dir / "fig3_train42_cargo_pareto")
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
