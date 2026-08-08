from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
P = pd.read_csv(HERE / "Supplementary_Fig5_parameter_audit.csv")
T = pd.read_csv(HERE / "Supplementary_Fig5_tensor_shapes.csv")
M = json.loads((HERE / "Supplementary_Fig5_audit_manifest.json").read_text(encoding="utf-8"))

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.labelsize": 7.2,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "axes.linewidth": 0.7,
    "lines.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

COL = {
    "seq": "#4C78A8", "surface": "#E28E2C", "motif": "#8064A2",
    "expert": "#2A9D8F", "head": "#A64B4B", "gray": "#88939D",
    "light": "#F3F5F6", "ink": "#202124", "grid": "#D9DDE1",
}


def panel_label(ax, letter, x=-0.02, y=1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            ha="left", va="bottom", clip_on=False)


def box(ax, xy, wh, text, color, fontsize=6.5, lw=0.75, dashed=False):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=mpl.colors.to_rgba(color, 0.12), edgecolor=color,
        linewidth=lw, linestyle="--" if dashed else "-", zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, linespacing=1.12, zorder=3)
    return patch


def arrow(ax, a, b, color="#4A4A4A", dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=7, linewidth=0.75,
        color=color, linestyle="--" if dashed else "-",
        connectionstyle="arc3,rad=0", shrinkA=2, shrinkB=2, zorder=1,
    ))


def ortho_arrow(ax, points, color="#4A4A4A", dashed=False):
    """Draw a right-angled polyline ending in a straight arrow segment."""
    style = "--" if dashed else "-"
    for start, end in zip(points[:-2], points[1:-1]):
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color,
                linewidth=0.75, linestyle=style, zorder=1)
    arrow(ax, points[-2], points[-1], color=color, dashed=dashed)


def fmt_n(v):
    v = int(v)
    return f"{v/1e6:.2f} M" if v >= 1_000_000 else f"{v/1e3:.1f} K"


def draw_a(ax):
    ax.set_axis_off()
    panel_label(ax, "a", -0.012, 1.01)
    ax.text(0.025, 1.01, "Complete audited inference architecture",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")

    box(ax, (0.02, .74), (.12, .14), "Peptide\nsequence", COL["seq"])
    box(ax, (.18, .74), (.17, .14), "Task-adapted\nsequence encoder\n[B,L,20] -> [B,320]",
        COL["seq"], fontsize=6.1, dashed=True)
    box(ax, (.39, .74), (.15, .14), "Residual adapter\n[B,320]", COL["seq"], dashed=True)
    box(ax, (.58, .74), (.14, .14), "Cached global\n[B,320]", COL["gray"])
    arrow(ax, (.14, .81), (.18, .81), dashed=True)
    arrow(ax, (.35, .81), (.39, .81), dashed=True)
    arrow(ax, (.54, .81), (.58, .81), dashed=True)
    ax.text(.20, .91, "offline cache generation", color=COL["gray"], fontsize=6.2)

    box(ax, (.02, .47), (.13, .14), "Token IDs + mask\n[B,L]", COL["seq"])
    box(ax, (.19, .47), (.17, .14), "Local motif bank\nk=1 Conv\n[B,L,96]", COL["seq"])
    box(ax, (.40, .45), (.17, .18), "Three SC-MTP pools\nbase / low / high\n3 x [B,160]",
        COL["motif"])
    arrow(ax, (.15, .54), (.19, .54))
    arrow(ax, (.36, .54), (.40, .54))

    box(ax, (.02, .18), (.17, .18),
        "Surface inputs\nReal-5D [B,5]\nID + family + chemistry", COL["surface"])
    box(ax, (.23, .20), (.15, .14), "Surface encoder\n[B,96]", COL["surface"])
    arrow(ax, (.19, .27), (.23, .27))
    arrow(ax, (.38, .27), (.47, .45), color=COL["surface"])

    box(ax, (.23, .05), (.16, .11), "Sequence covariates\n[B,27] -> [B,96]", COL["seq"], fontsize=6.1)
    box(ax, (.61, .43), (.15, .19),
        "Peptide-surface fusion\n[B,1088]\nshared state [B,192]", COL["expert"], fontsize=6.2)
    arrow(ax, (.57, .54), (.61, .54))
    arrow(ax, (.72, .74), (.66, .62), color=COL["gray"])
    ortho_arrow(ax, [(.39, .105), (.59, .105), (.59, .47), (.61, .47)], color=COL["seq"])
    ortho_arrow(ax, [(.38, .27), (.585, .27), (.585, .50), (.61, .50)], color=COL["surface"])

    box(ax, (.80, .43), (.17, .19),
        "Point-score heads\n+ surface residual\n+ gated score-tail\ncorrections", COL["head"], fontsize=6.2)
    box(ax, (.81, .18), (.15, .12), "Predicted interaction\nscore [B]", COL["head"])
    arrow(ax, (.76, .525), (.80, .525))
    arrow(ax, (.885, .43), (.885, .30))
    ax.text(.885, .11, "post-hoc surface affine calibration\n(no neural parameters)",
            ha="center", va="center", fontsize=6.1, color=COL["gray"])
    arrow(ax, (.885, .18), (.885, .135), color=COL["gray"], dashed=True)

def draw_b(ax):
    ax.set_axis_off()
    panel_label(ax, "b", -0.018, 1.01)
    ax.text(.025, 1.01, "Expanded surface-conditioned motif pooling",
            transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    box(ax, (.015, .70), (.18, .16), "Local motif evidence\nH [B,L,96]", COL["seq"])
    box(ax, (.265, .72), (.18, .12), "Key projection\nK [B,L,96]", COL["motif"])
    box(ax, (.265, .49), (.18, .12), "Values\nV = H", COL["motif"])
    box(ax, (.015, .43), (.18, .13), "Surface state\ns [B,96]", COL["surface"])
    box(ax, (.015, .20), (.18, .13), "Learned queries\nQ0 [4,96]", COL["motif"], fontsize=6.0)
    box(ax, (.265, .20), (.18, .13), "Surface query shift\n[B,4,96]", COL["surface"], fontsize=6.0)
    box(ax, (.50, .62), (.19, .16), "Masked logits\nQ K^T / sqrt(96)\n[B,4,L]", COL["motif"], fontsize=6.0)
    box(ax, (.50, .38), (.19, .15), "Masked softmax + gate\nnormalized weights\n[B,4,L]", COL["motif"], fontsize=5.9)
    box(ax, (.76, .48), (.22, .20), "Query pooling\n4 x 96 -> 160\nbase / low / high", COL["motif"], fontsize=6.1)
    arrow(ax, (.195, .78), (.265, .78))
    ortho_arrow(ax, [(.195, .75), (.225, .75), (.225, .55), (.265, .55)])
    ortho_arrow(ax, [(.195, .495), (.225, .495), (.225, .35), (.355, .35), (.355, .33)], color=COL["surface"])
    arrow(ax, (.195, .265), (.265, .265))
    ortho_arrow(ax, [(.445, .265), (.47, .265), (.47, .70), (.50, .70)], color=COL["surface"])
    arrow(ax, (.445, .78), (.50, .70))
    arrow(ax, (.595, .62), (.595, .53))
    ortho_arrow(ax, [(.445, .55), (.72, .55), (.72, .58), (.76, .58)])
    arrow(ax, (.69, .455), (.76, .55))
    box(ax, (.47, .11), (.22, .13), "Cached global residual\nvector gate [B,160]", COL["gray"], fontsize=5.9)
    box(ax, (.76, .10), (.22, .14), "Final base pool [B,160]\nLow/high pools [B,160]", COL["expert"], fontsize=5.9)
    arrow(ax, (.69, .175), (.76, .175))
    arrow(ax, (.87, .48), (.87, .24))

def draw_c(ax):
    ax.set_axis_off()
    panel_label(ax, "c", -0.025, 1.01)
    ax.text(.03, 1.01, "Tensor-dimension audit", transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="bottom")
    rows = [
        ("Tokens / mask", "[B,L]", "[B,L]"),
        ("Cached global", "[B,320]", "[B,320]"),
        ("Surface state", "[B,92]", "[B,96]"),
        ("Local motif bank", "[B,L,64]", "[B,L,96]"),
        ("Query channels", "[4,96]+shift", "[B,4,96]"),
        ("Attention", "Q x K", "[B,4,L]"),
        ("Each motif pool", "weights x V", "[B,160]"),
        ("Peptide projection", "[B,256]", "[B,192]"),
        ("Fusion", "4x192+2x160", "[B,1088]"),
        ("Shared state", "[B,1088]", "[B,192]"),
        ("Tail gates", "[B,289]", "[B,2]"),
        ("Point estimate", "heads", "[B]"),
    ]
    x = [0.02, .48, .74, .98]
    y0, rh = .91, .070
    ax.add_patch(Rectangle((x[0], y0), x[-1]-x[0], rh, fc="#E9ECEF", ec="#666", lw=.6))
    for i, h in enumerate(["Module", "Input", "Output"]):
        ax.text((x[i]+x[i+1])/2, y0+rh/2, h, ha="center", va="center",
                fontsize=6.4, fontweight="bold")
    for r, vals in enumerate(rows):
        y = y0-(r+1)*rh
        ax.add_patch(Rectangle((x[0], y), x[-1]-x[0], rh,
                               fc="white" if r % 2 == 0 else "#F7F8F9",
                               ec="#D4D7DA", lw=.35))
        for i, val in enumerate(vals):
            ax.text(x[i]+.012 if i == 0 else (x[i]+x[i+1])/2, y+rh/2, val,
                    ha="left" if i == 0 else "center", va="center", fontsize=5.85)
    for xv in x:
        ax.plot([xv, xv], [y0-len(rows)*rh, y0+rh], color="#AEB4B9", lw=.35)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def draw_d(ax):
    panel_label(ax, "d", -0.09, 1.01)
    ax.set_title("Parameter accounting", loc="left", fontweight="bold", pad=4)
    groups = {
        "Cache generator": ["Primary task-adapted sequence encoder", "Residual sequence adapter"],
        "Surface + covariates": ["Sequence covariate encoder", "Surface encoder"],
        "Motif bank + 3 pools": ["Local motif bank", "Base SC-MTP pooler",
                                 "Low-score-tail SC-MTP pooler", "High-score-tail SC-MTP pooler"],
        "Global residual": ["Gated cached-global residual"],
        "Fusion + shared": ["Peptide projection", "Surface projection", "Shared interaction network"],
        "Prediction heads": ["Point-estimate and correction heads"],
    }
    labels, cache, transferred, new = [], [], [], []
    for label, mods in groups.items():
        q = P[P.module.isin(mods)]
        labels.append(label)
        cache.append(q.loc[q.parameter_category == "frozen_cache_only", "total_parameters"].sum())
        transferred.append(q.loc[q.provenance == "transferred_then_trainable", "total_parameters"].sum())
        new.append(q.loc[q.provenance == "new_downstream", "total_parameters"].sum())
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for vals, color, lab in [
        (np.array(cache), "#AAB7C4", "frozen / cache-only"),
        (np.array(transferred), "#E6A45E", "transferred, then trainable"),
        (np.array(new), "#2A9D8F", "newly initialized / trainable"),
    ]:
        ax.barh(y, vals/1e6, left=left/1e6, color=color, edgecolor="white",
                linewidth=.45, height=.62, label=lab)
        left += vals
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Parameters (millions)")
    ax.set_xlim(0, 10.4)
    ax.grid(axis="x", color=COL["grid"], lw=.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=5.9, loc="lower right")
    summary = (
        f"Instantiated total  {fmt_n(M['total_instantiated_parameters'])}\n"
        f"Inference-time      {fmt_n(M['downstream_parameters'])}\n"
        f"Trainable downstream {fmt_n(M['downstream_parameters'])}\n"
        f"Frozen downstream    0\n"
        f"Cache-only          {fmt_n(M['cache_only_parameters'])}"
    )
    ax.text(.98, .97, summary, transform=ax.transAxes, ha="right", va="top",
            fontsize=6.0, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=.3", fc="white", ec="#B9BEC3", lw=.5))


def draw_e(ax):
    ax.set_axis_off()
    panel_label(ax, "e", -0.02, 1.01)
    ax.text(.025, 1.01, "Training provenance and freezing schedule",
            transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    rows = [
        "Primary sequence encoder", "Residual adapter", "Cached global representation",
        "Sequence covariate encoder", "Surface encoder", "Motif bank + SC-MTP",
        "Fusion / shared network", "Prediction heads",
    ]
    cols = ["Cache\nconstruction",
            "Transferred\ninitialization",
            "Downstream\nfitting"]
    status = [
        ["trainable", "not present", "frozen/cache-only"],
        ["trainable", "not present", "frozen/cache-only"],
        ["cache generated", "not present", "inference input"],
        ["not present", "transferred", "trainable"],
        ["not present", "transferred", "trainable"],
        ["not present", "not present", "trainable"],
        ["not present", "not present", "trainable"],
        ["not present", "not present", "trainable"],
    ]
    colors = {
        "trainable": "#2A9D8F", "transferred": "#E6A45E",
        "cache generated": "#4C78A8", "frozen/cache-only": "#AAB7C4",
        "inference input": "#4C78A8", "not present": "#F0F1F2",
    }
    x0, y0, cw, rh = .34, .84, .215, .086
    for j, c in enumerate(cols):
        ax.text(x0+(j+.5)*cw, .94, c, ha="center", va="center",
                fontsize=6.0, fontweight="bold")
    for i, row in enumerate(rows):
        y = y0-i*rh
        ax.text(.32, y, row, ha="right", va="center", fontsize=6.05)
        for j, st in enumerate(status[i]):
            xx = x0+j*cw
            ax.add_patch(Rectangle((xx, y-rh*.36), cw*.92, rh*.72,
                                   fc=colors[st], ec="white", lw=.5))
            ax.text(xx+cw*.46, y, st, ha="center", va="center", fontsize=5.15,
                    color="white" if st in {"trainable", "cache generated", "inference input"} else "#333")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def main():
    fig = plt.figure(figsize=(180/25.4, 210/25.4))
    axa = fig.add_axes([.045, .665, .91, .31])
    axb = fig.add_axes([.045, .355, .54, .275])
    axc = fig.add_axes([.62, .355, .335, .275])
    axd = fig.add_axes([.17, .070, .345, .230])
    axe = fig.add_axes([.56, .070, .395, .230])
    draw_a(axa); draw_b(axb); draw_c(axc); draw_d(axd); draw_e(axe)

    for ext in ["pdf", "svg"]:
        fig.savefig(HERE / f"Supplementary_Fig5_architecture.{ext}")
    fig.savefig(HERE / "Supplementary_Fig5_architecture_600dpi.png", dpi=600)
    fig.savefig(HERE / "Supplementary_Fig5_architecture_preview.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()















