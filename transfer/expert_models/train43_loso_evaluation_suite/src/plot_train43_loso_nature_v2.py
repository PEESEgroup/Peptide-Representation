#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ORDER = [
    "train32_baseline",
    "train32_legacy_v1",
    "train32_full_v2",
    "train32_tier_ab_v2",
    "train32_random_capacity",
]
LABELS = {
    "train32_baseline": "Train32\nbaseline",
    "train32_legacy_v1": "Legacy v1",
    "train32_full_v2": "Full v2",
    "train32_tier_ab_v2": "Tier A/B v2",
    "train32_random_capacity": "Random\ncapacity",
}
COLORS = {
    "train32_baseline": "#4D4D4D",
    "train32_legacy_v1": "#CC79A7",
    "train32_full_v2": "#0072B2",
    "train32_tier_ab_v2": "#56B4E9",
    "train32_random_capacity": "#D55E00",
}
SURFACES = ["PE", "PP†", "PET", "PVC", "NYLON†", "PMMA"]
SURFACE_RAW = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7.2,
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
        "svg.fonttype": "none",
    })


def safe(path: Path) -> pd.DataFrame:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def save(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(base.with_suffix("." + ext), bbox_inches="tight")
    plt.close(fig)


def panel(ax, letter: str) -> None:
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold")


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.assign(_o=df["variant"].map({v: i for i, v in enumerate(ORDER)})).sort_values("_o")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    style()
    sdir = Path(args.summary_dir).expanduser().resolve()
    out = Path(args.out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    by_seed = safe(sdir / "train43_loso_by_seed.csv")
    surf = safe(sdir / "train43_loso_surface_summary.csv")
    delta = safe(sdir / "train43_loso_matched_deltas_vs_baseline.csv")
    knowledge = safe(sdir / "train43_loso_knowledge_vs_capacity.csv")
    evidence = safe(sdir / "train43_loso_evidence_quality.csv")

    if not by_seed.empty:
        b = ordered(by_seed)
        variants = [v for v in ORDER if v in set(b["variant"])]
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"wspace": 0.45})
        metrics = [
            ("mean_heldout_R2", "Mean held-out R²", "higher is better"),
            ("worst_heldout_R2", "Worst held-out R²", "higher is better"),
            ("mean_heldout_RMSE", "Mean held-out RMSE", "lower is better"),
        ]
        for j, (metric, ylabel, title) in enumerate(metrics):
            ax = axes[j]
            xs = np.arange(len(variants))
            means = []
            cis = []
            for v in variants:
                vals = pd.to_numeric(b.loc[b["variant"] == v, metric], errors="coerce").dropna()
                means.append(vals.mean())
                cis.append(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
                jitter = np.linspace(-0.08, 0.08, max(len(vals), 1))[:len(vals)]
                ax.scatter(np.full(len(vals), xs[variants.index(v)]) + jitter, vals,
                           s=14, color=COLORS[v], edgecolor="white", linewidth=0.35, zorder=3)
            ax.bar(xs, means, yerr=cis, width=0.62, color=[COLORS[v] for v in variants],
                   edgecolor="none", capsize=2, alpha=0.88)
            ax.set_xticks(xs)
            ax.set_xticklabels([LABELS[v] for v in variants], rotation=25, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            if "R2" in metric:
                ax.axhline(0, color="#222222", lw=0.6, ls="--")
            panel(ax, chr(ord("a") + j))
        save(fig, out / "fig1_train43_loso_overview")

    if not surf.empty:
        variants = [v for v in ORDER if v in set(surf["variant"])]
        pivot = surf.pivot_table(index="heldout_surface", columns="variant", values="R2_mean", aggfunc="mean")
        pivot = pivot.reindex(index=SURFACE_RAW, columns=variants)
        base = pivot.get("train32_baseline")
        if base is not None:
            dp = pivot.sub(base, axis=0)
            arr = dp.to_numpy(float)
            finite = arr[np.isfinite(arr)]
            vmax = max(np.max(np.abs(finite)) if finite.size else 1.0, 1e-6)
            fig, ax = plt.subplots(figsize=(6.8, 2.7))
            im = ax.imshow(arr, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
            ax.set_xticks(range(len(variants)))
            ax.set_xticklabels([LABELS[v].replace("\n", " ") for v in variants], rotation=28, ha="right")
            ax.set_yticks(range(len(SURFACE_RAW)))
            ax.set_yticklabels(SURFACES)
            ax.set_xlabel("Variant")
            ax.set_ylabel("Held-out surface")
            ax.set_title("Held-out ΔR² relative to Train32 baseline")
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    if np.isfinite(arr[i, j]):
                        ax.text(j, i, "%+.2f" % arr[i, j], ha="center", va="center", fontsize=5.8)
            cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            cb.set_label("ΔR²")
            ax.text(0.0, -0.28, "† PP and NYLON have auxiliary-v2 pretraining exposure; interpret as external-pretraining transfer.",
                    transform=ax.transAxes, fontsize=5.8, ha="left")
            save(fig, out / "fig2_train43_loso_surface_delta_heatmap")

    if not knowledge.empty or not evidence.empty:
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.45), gridspec_kw={"wspace": 0.55})
        for ax, df, title, letter in [
            (axes[0], knowledge, "Learned knowledge beyond capacity", "a"),
            (axes[1], evidence, "Evidence coverage versus Tier A/B", "b"),
        ]:
            if df.empty:
                ax.text(0.5, 0.5, "Not available", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            order = [s for s in SURFACE_RAW if s in set(df["heldout_surface"])]
            vals = [df.loc[df["heldout_surface"] == s, "delta_R2_a_minus_b"].mean() for s in order]
            ax.axhline(0, color="#222222", lw=0.65)
            ax.bar(np.arange(len(order)), vals, color="#0072B2" if letter == "a" else "#56B4E9", width=0.66)
            ax.set_xticks(np.arange(len(order)))
            ax.set_xticklabels([s + ("†" if s in {"PP", "NYLON"} else "") for s in order], rotation=25)
            ax.set_ylabel("Matched Δ held-out R²")
            ax.set_title(title)
            panel(ax, letter)
        save(fig, out / "fig3_train43_loso_key_contrasts")

    if not delta.empty:
        fig, ax = plt.subplots(figsize=(4.1, 3.0))
        for v in [x for x in ORDER if x != "train32_baseline" and x in set(delta["variant"])]:
            sub = delta[delta["variant"] == v]
            ax.scatter(sub["delta_seen_R2_vs_baseline"], sub["delta_R2_vs_baseline"],
                       s=28, color=COLORS[v], alpha=0.78, edgecolor="white", linewidth=0.4,
                       label=LABELS[v].replace("\n", " "))
        ax.axhline(0, color="#222222", lw=0.6, ls="--")
        ax.axvline(0, color="#222222", lw=0.6, ls="--")
        ax.set_xlabel("Δ seen-surface R² vs baseline")
        ax.set_ylabel("Δ held-out R² vs baseline")
        ax.set_title("Transfer gain versus seen-surface preservation")
        ax.legend(frameon=False, loc="best")
        save(fig, out / "fig4_train43_loso_seen_transfer_tradeoff")

    print("Saved Train43 LOSO figures to:", out)


if __name__ == "__main__":
    main()
