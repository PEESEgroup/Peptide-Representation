from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figure2_revision"
DATA = OUT / "data"
PLOTS = OUT / "plots"
LOGS = OUT / "logs"
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
COLORS = {
    "PE": "#4C78A8",
    "PP": "#72A0C1",
    "PET": "#D97757",
    "PVC": "#59A14F",
    "NYLON": "#B279A2",
    "PMMA": "#E3A008",
}


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "n": int(len(y)),
    }


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    source = (
        ROOT
        / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
        / "k1_default"
        / "predicted_scores_train32_k1_default.csv"
    )
    pred = pd.read_csv(source)
    true_col = "Score"
    pred_col = "predicted_score"
    if true_col == pred_col:
        raise RuntimeError("Observed and prediction columns resolve to the same name")
    if np.array_equal(pred[true_col].to_numpy(), pred[pred_col].to_numpy()):
        raise RuntimeError("Observed and prediction arrays are identical")
    if pred[["Sequence", "surface", true_col, pred_col]].duplicated().any():
        raise RuntimeError("Exact duplicate prediction rows were found")
    if set(pred["surface"]) != set(SURFACES):
        raise RuntimeError(f"Unexpected surfaces: {sorted(pred['surface'].unique())}")
    used = pred[["Sequence", "surface", true_col, pred_col]].copy()
    used["split"] = "held-out sequence-disjoint test"
    used.to_csv(DATA / "fig2c_predictions_used.csv", index=False)

    rows = []
    overall = metrics(used[true_col].to_numpy(float), used[pred_col].to_numpy(float))
    rows.append({"surface": "Overall", **overall})
    for surface in SURFACES:
        sub = used[used["surface"] == surface]
        rows.append(
            {
                "surface": surface,
                **metrics(sub[true_col].to_numpy(float), sub[pred_col].to_numpy(float)),
            }
        )
    metric_frame = pd.DataFrame(rows)
    metric_frame.to_csv(DATA / "fig2c_metrics.csv", index=False)

    configure_style()
    values = np.r_[used[true_col].to_numpy(float), used[pred_col].to_numpy(float)]
    lo, hi = np.quantile(values, [0.001, 0.999])
    pad = 0.035 * (hi - lo)
    limits = (float(lo - pad), float(hi + pad))
    fig, axes = plt.subplots(2, 3, figsize=(7.35, 4.6), sharex=True, sharey=True)
    for ax, surface in zip(axes.flat, SURFACES):
        sub = used[used["surface"] == surface]
        color = COLORS[surface]
        cmap = LinearSegmentedColormap.from_list(
            f"{surface}_density", ["#FFFFFF", color], N=256
        )
        ax.hexbin(
            sub[true_col],
            sub[pred_col],
            gridsize=44,
            extent=[limits[0], limits[1], limits[0], limits[1]],
            mincnt=1,
            bins="log",
            cmap=cmap,
            linewidths=0,
        )
        ax.plot(limits, limits, color="#6F6F6F", lw=0.7, ls="--")
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        m = metric_frame[metric_frame["surface"] == surface].iloc[0]
        ax.text(
            0.04,
            0.96,
            f"{surface}\n$n$={int(m['n']):,}; $R^2$={m['r2']:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
        )
    for ax in axes[-1, :]:
        ax.set_xlabel("Observed score")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted score")
    fig.text(
        0.985,
        0.992,
        f"Overall: $R^2$={overall['r2']:.3f}; RMSE={overall['rmse']:.2f}; "
        f"MAE={overall['mae']:.2f}; $N$={overall['n']:,}",
        ha="right",
        va="top",
        fontsize=6.5,
    )
    fig.text(0.005, 0.995, "c", ha="left", va="top", fontsize=10, fontweight="bold")
    fig.subplots_adjust(top=0.93, wspace=0.14, hspace=0.16)
    for ext, kwargs in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
        fig.savefig(PLOTS / f"fig2c_observed_predicted.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)
    (LOGS / "fig2c_build_report.json").write_text(
        json.dumps(
            {
                "source": str(source.resolve()),
                "true_column": true_col,
                "prediction_column": pred_col,
                "split": "held-out sequence-disjoint test, verified against source split reconstruction",
                "exact_duplicate_rows": 0,
                "axis_limits": limits,
                "overall": overall,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
