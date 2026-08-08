#!/usr/bin/env python3
"""Nature-style Supplementary Fig. 10 from audited source tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
MM = 1 / 25.4

SUPER_COLORS = {
    "inorganic": "#3B78A8",
    "organic_biopolymer": "#2A9D78",
    "organic_synthetic": "#D9893D",
}
MATERIAL_LABELS = {
    "silica_quartz": "Silica",
    "hydroxyapatite": "Hydroxyapatite",
    "tio2": r"TiO$_2$",
    "gold": "Gold",
    "zno": "ZnO",
    "cellulose": "Cellulose",
    "silver": "Silver",
    "polystyrene": "Polystyrene",
    "polyglycolic_acid": "Poly(glycolic acid)",
    "stainless_steel": "Stainless steel",
    "gaas_100": "GaAs (100)",
    "nylon": "Nylon",
    "silk": "Silk",
    "polycarbonate": "Polycarbonate",
    "chitin": "Chitin",
    "graphene": "Graphene",
    "polypropylene": "Polypropylene",
    "inp_001": "InP (001)",
    "collagen": "Collagen",
    "keratin": "Keratin",
    "inp_111": "InP (111)",
    "polyurethane": "Polyurethane",
}
SEEDS = [11, 22, 33, 44, 55]
TASK_COLORS = {
    "binary": "#4477AA",
    "contrastive": "#66A61E",
    "ranking": "#E69F00",
    "family": "#AA4499",
    "superfamily": "#CC6677",
    "descriptor reconstruction": "#777777",
}


def style():
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.8,
            "axes.labelsize": 8.1,
            "axes.titlesize": 8.1,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.7,
            "lines.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.7, length=2.7)
    ax.grid(axis="y", color="#E7E7E7", lw=0.45, zorder=0)


def label(ax, letter):
    ax.text(-0.11, 1.07, letter, transform=ax.transAxes, fontsize=10.2, fontweight="bold", va="top")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, default=HERE)
    args = ap.parse_args()
    d = args.out_dir
    style()

    counts = pd.read_csv(d / "Supplementary_Fig10_material_counts.csv")
    attr = pd.read_csv(d / "Supplementary_Fig10_filter_attrition.csv")
    tasks = pd.read_csv(d / "Supplementary_Fig10_task_distribution.csv")
    neg = pd.read_csv(d / "Supplementary_Fig10_negative_construction.csv")
    lengths = pd.read_csv(d / "Supplementary_Fig10_sequence_lengths.csv")
    exposure = pd.read_csv(d / "Supplementary_Fig10_surface_exposure.csv")
    curves = pd.read_csv(d / "Supplementary_Fig10_training_curves_long.csv")
    registry = pd.read_csv(d / "Supplementary_Fig10_run_registry.csv")
    metrics = pd.read_csv(d / "Supplementary_Fig10_task_metrics.csv")
    emb = pd.read_pickle(d / "Supplementary_Fig10_representation_embeddings.pkl")
    rep = pd.read_csv(d / "Supplementary_Fig10_representation_metrics.csv")
    sim = pd.read_csv(d / "Supplementary_Fig10_expert_similarity.csv").set_index("expert")

    fig = plt.figure(figsize=(180 * MM, 250 * MM))
    outer = GridSpec(4, 2, figure=fig, height_ratios=[1.72, 0.88, 0.98, 0.92], hspace=0.48, wspace=0.31)

    # a: corpus composition + audited attrition and totals
    ag = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[1.78, 0.72], wspace=0.34)
    axa = fig.add_subplot(ag[0, 0])
    c = counts.sort_values("positive_pairs", ascending=True)
    axa.barh(
        np.arange(len(c)), c.positive_pairs,
        color=[SUPER_COLORS[x] for x in c.surface_superfamily],
        edgecolor="white", lw=0.25,
    )
    axa.set_yticks(np.arange(len(c)), [MATERIAL_LABELS.get(x, x.replace("_", " ")) for x in c.surface_slug])
    axa.set_xlabel("Positive peptide-material pairs")
    axa.set_xlim(0, max(c.positive_pairs) * 1.18)
    for i, v in enumerate(c.positive_pairs):
        if v >= 8:
            axa.text(v - 1.4, i, f"{v}", ha="right", va="center", fontsize=6.8, color="white", fontweight="bold")
        else:
            axa.text(v + 1.0, i, f"{v}", ha="left", va="center", fontsize=6.8)
    clean(axa)
    label(axa, "a")
    axattr = fig.add_subplot(ag[0, 1])
    aa = attr[attr.stage.isin(["Merged candidate positive pairs", "Length/alphabet quality-filtered", "Sequence-material deduplicated", "Final included positive pairs"])].copy()
    aa["short"] = ["Merged", "QC", "Dedup.", "Final"]
    ypos = np.arange(len(aa))
    axattr.plot(aa.records, ypos, "-o", color="#555555", ms=3.6)
    axattr.set_yticks(ypos, aa.short)
    axattr.invert_yaxis()
    axattr.set_xlabel("Records")
    axattr.set_xlim(480, 520)
    axattr.grid(axis="x", color="#E7E7E7", lw=0.45, zorder=0)
    axattr.grid(axis="y", visible=False)
    clean(axattr)
    axattr.grid(axis="y", visible=False)

    # b: task matrix, negative construction, lengths and downstream exposure
    bg = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0, 1], height_ratios=[1.62, 0.68], wspace=0.34, hspace=0.36)
    axb = fig.add_subplot(bg[0, :])
    mat = tasks.pivot(index="material", columns="task", values="records").fillna(0)
    order = counts.sort_values("positive_pairs", ascending=False).surface_slug.tolist()
    task_order = ["binary", "contrastive", "ranking", "family", "superfamily", "descriptor reconstruction"]
    mat = mat.reindex(index=order, columns=task_order)
    sns.heatmap(mat, ax=axb, cmap=sns.light_palette("#5B4B8A", as_cmap=True), cbar_kws={"label": "Records", "shrink": 0.76, "pad": 0.025}, linewidths=.25, linecolor="white")
    axb.set_xlabel(""); axb.set_ylabel("")
    axb.set_xticklabels(["Binary", "Contrast.", "Ranking", "Family", "Superfamily", "Descriptor"], rotation=24, ha="right")
    axb.set_yticks(np.arange(len(mat)) + 0.5)
    axb.set_yticklabels([])
    axb.tick_params(axis="y", length=0)
    label(axb, "b")

    axneg = fig.add_subplot(bg[1, 0])
    categories = ["positive", "same_family_hard", "same_superfamily_hard", "cross_superfamily"]
    vals = []
    for cat in categories:
        if cat == "positive":
            vals.append(int(neg.loc[(neg.negative_type == cat) & (neg.label == 1), "pair_count"].sum()))
        else:
            vals.append(int(neg.loc[(neg.negative_type == cat) & (neg.label == 0), "pair_count"].sum()))
    colors = ["#3A8F6D", "#88B6D8", "#E6B566", "#C26B62"]
    left = 0
    for v, col in zip(vals, colors):
        axneg.barh([0], [v], left=left, color=col, height=.42)
        if v > 350:
            axneg.text(left + v / 2, 0, f"{v}", ha="center", va="center", fontsize=7.0)
        left += v
    axneg.set_xlim(0, sum(vals)); axneg.set_yticks([])
    axneg.set_xlabel("Binary task pairs")
    axneg.spines[["top", "right", "left"]].set_visible(False)
    handles = [mpl.patches.Patch(color=c, label=l) for c, l in zip(colors, ["Positive", "Same family", "Same superfamily", "Cross superfamily"])]
    axneg.legend(handles=handles, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.42), columnspacing=.6, handlelength=.9)

    axlen = fig.add_subplot(bg[1, 1])
    for sf, g in lengths.groupby("surface_superfamily"):
        x = np.sort(g.seq_len.to_numpy()); y = np.arange(1, len(x) + 1) / len(x)
        axlen.step(x, y, where="post", color=SUPER_COLORS[sf], label=sf.replace("_", " "))
    axlen.set_xlabel("Peptide length"); axlen.set_ylabel("ECDF")
    axlen.set_ylim(0, 1.03)
    clean(axlen)
    axlen.legend(frameon=False, loc="lower right", fontsize=6.5)
    for i, r in exposure.iloc[0:0].iterrows():
        col = "#C26B62" if r.exposure == "exposed" else "#D9D9D9"
        axlen.add_patch(mpl.patches.Rectangle((0.02 + i * .16, 0.035), .12, .045, transform=axlen.transAxes, fc=col, ec="none", clip_on=False))
        axlen.text(0.08 + i * .16, 0.095, r.surface, ha="center", va="bottom", transform=axlen.transAxes, fontsize=5.7)

    # c: genuine multi-seed histories
    cg = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1, :], wspace=0.30)
    ccols = ["train_loss", "val_auprc", "val_retrieval_mrr"]
    clabs = ["Training objective", "Validation AUPRC", "Validation MRR"]
    for j, (col, lab) in enumerate(zip(ccols, clabs)):
        ax = fig.add_subplot(cg[0, j])
        for seed, g in curves.groupby("seed"):
            ax.plot(g.epoch, g[col], color="#91A3AF", lw=.7, alpha=.62)
        # across-seed median on shared epochs only
        wide = curves.pivot_table(index="epoch", columns="seed", values=col)
        ax.plot(wide.index, wide.median(1), color="#1F5B7A", lw=1.5, label="median across seeds")
        ax.fill_between(wide.index, wide.min(1), wide.max(1), color="#9CC8DC", alpha=.18, lw=0)
        if j > 0:
            for _, r in registry[registry.top_k_averaging_membership.astype(str).str.lower() == "true"].iterrows():
                g = curves[(curves.seed == r.random_seed) & (curves.epoch == r.selected_epoch)]
                if len(g):
                    ax.plot(g.epoch, g[col], "o", mfc="white", mec="#111111", mew=.8, ms=4)
        ax.set_xlabel("Epoch"); ax.set_ylabel(lab)
        clean(ax)
        if j == 0:
            label(ax, "c")
    fig.axes[-1].legend(
        handles=[Line2D([0], [0], color="#91A3AF", lw=.8, label="individual seed"),
                 Line2D([0], [0], color="#1F5B7A", lw=1.5, label="seed median"),
                 Line2D([0], [0], marker="o", mfc="white", mec="black", lw=0, label="top-3 source epoch")],
        frameon=False, loc="best",
    )

    # d: held-out task metrics, preserving actual logged metric set (R@3, not R@5)
    axd = fig.add_subplot(outer[2, 0])
    mm = metrics[metrics.representation.str.startswith("Seed ")].copy()
    order_metrics = ["AUROC", "AUPRC", "MRR", "Recall@1", "Recall@3"]
    xoff = np.linspace(-.22, .22, len(SEEDS))
    for i, seed in enumerate(SEEDS):
        g = mm[mm.representation == f"Seed {seed}"].set_index("metric")
        axd.scatter(np.arange(len(order_metrics)) + xoff[i], g.loc[order_metrics, "value"], s=17, color="#729BB8", alpha=.72)
    med = mm.groupby("metric").value.median().reindex(order_metrics)
    axd.plot(np.arange(len(order_metrics)), med, "D", color="#173F5F", ms=4.2, label="five-seed median")
    axd.set_xticks(np.arange(len(order_metrics)), order_metrics, rotation=25, ha="right")
    axd.set_ylim(0, 1); axd.set_ylabel("Held-out metric")
    clean(axd); label(axd, "d")
    axd.legend(frameon=False, loc="lower left")
    axd.text(.98, .04, "n = 218 binary pairs\nn = 50 positive retrieval queries", transform=axd.transAxes, ha="right", va="bottom", fontsize=6.2, color="#555555")

    # e: separately fitted PCA projections on identical held-out observations
    eg = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2, 1], wspace=.28)
    for j, stage in enumerate(["Frozen ESM-2", "Best auxiliary checkpoint"]):
        ax = fig.add_subplot(eg[0, j])
        g = emb[emb.representation == stage]
        for sf, h in g.groupby("superfamily"):
            ax.scatter(h.PC1, h.PC2, s=16, color=SUPER_COLORS[sf], alpha=.72, ec="white", lw=.25, label=sf.replace("_", " "))
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2" if j == 0 else "")
        clean(ax)
        if j == 0:
            label(ax, "e")
        ax.text(.03, .97, "Before" if j == 0 else "After", transform=ax.transAxes, va="top", fontweight="bold")
    fig.axes[-1].legend(frameon=False, fontsize=5.8, loc="lower right")

    # f: quantitative diagnostics + expert diversity
    fg = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[3, :], width_ratios=[1.20, .80], wspace=.28)
    axf = fig.add_subplot(fg[0, 0])
    selected_metrics = [
        "family silhouette", "superfamily silhouette",
        "family kNN balanced accuracy", "superfamily kNN balanced accuracy",
        "family linear probe balanced accuracy", "superfamily linear probe balanced accuracy",
    ]
    rr = rep[rep.metric.isin(selected_metrics)].copy()
    ypos = np.arange(len(selected_metrics))
    for stage, marker, col, off in [
        ("Frozen ESM-2", "o", "#8E9AA3", -.10),
        ("Best auxiliary checkpoint", "D", "#2A9D78", .10),
    ]:
        g = rr[rr.representation == stage].set_index("metric").reindex(selected_metrics)
        axf.scatter(g.value, ypos + off, marker=marker, s=24, color=col, label=stage, zorder=3)
    axf.axvline(0, color="#B7B7B7", ls="--", lw=.7)
    axf.set_yticks(ypos, [x.replace(" balanced accuracy", "\nbalanced accuracy") for x in selected_metrics])
    axf.invert_yaxis(); axf.set_xlabel("Diagnostic value")
    clean(axf); label(axf, "f")
    axf.legend(frameon=False, loc="lower right")

    axsim = fig.add_subplot(fg[0, 1])
    im = axsim.imshow(sim.to_numpy(float), cmap="vlag", vmin=-1, vmax=1, aspect="equal")
    axsim.set_xticks(np.arange(13), sim.columns, rotation=90)
    axsim.set_yticks(np.arange(13), sim.index)
    axsim.set_xlabel("Expert"); axsim.set_ylabel("Expert")
    cb = fig.colorbar(im, ax=axsim, fraction=.045, pad=.03)
    cb.set_label("Mean-output cosine similarity")

    fig.subplots_adjust(left=.145, right=.975, top=.985, bottom=.055)
    svg = d / "Supplementary_Fig10_auxiliary_pretraining.svg"
    pdf = d / "Supplementary_Fig10_auxiliary_pretraining.pdf"
    png = d / "Supplementary_Fig10_auxiliary_pretraining_600dpi.png"
    preview = d / "Supplementary_Fig10_auxiliary_pretraining_preview.png"
    fig.savefig(svg)
    fig.savefig(pdf)
    fig.savefig(png, dpi=600)
    fig.savefig(preview, dpi=180)
    plt.close(fig)
    print(svg)
    print(pdf)
    print(png)


if __name__ == "__main__":
    main()






