from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figure2_revision"
DATA = OUT / "data"
PLOTS = OUT / "plots"
LOGS = OUT / "logs"
VARIANT_ROOT = ROOT / "seq2surface_runs_transf_6suf_real5d_train31_ablation_scmtp" / "variants"
VARIANTS = [
    "full_scmtp",
    "no_high_tail",
    "no_low_tail",
    "no_surface_conditioned_attention",
    "normal_motif_pooling",
    "single_residue_only",
    "no_cached_global_embedding",
    "no_motif_branch",
]
BASELINE = "no_motif_branch"
DISPLAY = {
    "full_scmtp": "full_scmtp",
    "no_high_tail": "no_high_tail",
    "no_low_tail": "no_low_tail",
    "no_surface_conditioned_attention": "no_surface_conditioned_attention",
    "normal_motif_pooling": "normal_motif_pooling",
    "single_residue_only": "single_residue_only",
    "no_cached_global_embedding": "no_cached_global_embedding",
    "no_motif_branch": "global sequence–surface fusion",
}
N_BOOT = 1000
SEED = 20260723


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def load_predictions() -> tuple[pd.DataFrame, list[str]]:
    base = None
    pred_cols = []
    for variant in VARIANTS:
        path = VARIANT_ROOT / variant / f"predicted_scores_{variant}.csv"
        frame = pd.read_csv(path)
        required = {"Sequence", "surface", "Score", "predicted_score"}
        if not required <= set(frame.columns):
            raise RuntimeError(f"{path} missing {required - set(frame.columns)}")
        if np.array_equal(frame["Score"].to_numpy(), frame["predicted_score"].to_numpy()):
            raise RuntimeError(f"Observed/predicted identity in {path}")
        if base is None:
            base = frame[["Sequence", "surface", "Score"]].copy()
        else:
            if not base[["Sequence", "surface"]].equals(frame[["Sequence", "surface"]]):
                raise RuntimeError(f"Row order/key mismatch for {variant}")
            if not np.allclose(base["Score"], frame["Score"], atol=1e-6):
                raise RuntimeError(f"Observed-score mismatch for {variant}")
        col = f"pred_{variant}"
        base[col] = frame["predicted_score"].to_numpy(float)
        pred_cols.append(col)
    return base, pred_cols


def training_tail_thresholds() -> tuple[float, float]:
    raw = pd.read_csv(
        ROOT / "sequence_surface_dataset_real5d_6surface.csv",
        usecols=["Sequence", "surface", "Score"],
    )
    raw["Sequence"] = raw["Sequence"].astype(str).str.strip().str.upper()
    raw["surface"] = raw["surface"].astype(str).str.strip().str.upper()
    raw["Score"] = pd.to_numeric(raw["Score"], errors="coerce")
    raw = raw.dropna()
    seqs = raw["Sequence"].drop_duplicates().sample(frac=1.0, random_state=42).tolist()
    train = set(seqs[: int(len(seqs) * 0.70)])
    values = raw.loc[raw["Sequence"].isin(train), "Score"].to_numpy(float)
    return float(np.quantile(values, 0.10)), float(np.quantile(values, 0.90))


def bootstrap_regime(
    frame: pd.DataFrame,
    pred_cols: list[str],
    regime: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    work = frame.reset_index(drop=True)
    y = work["Score"].to_numpy(float)
    errors = np.column_stack([(work[c].to_numpy(float) - y) ** 2 for c in pred_cols])
    groups = work.groupby("Sequence", sort=False).indices
    group_sse = np.stack([errors[idx].sum(axis=0) for idx in groups.values()])
    group_n = np.asarray([len(idx) for idx in groups.values()], dtype=np.int64)
    baseline_idx = VARIANTS.index(BASELINE)
    records = []
    chunk = 5
    for start in range(0, N_BOOT, chunk):
        size = min(chunk, N_BOOT - start)
        draw = rng.integers(0, len(group_n), size=(size, len(group_n)))
        n = group_n[draw].sum(axis=1)
        for local in range(size):
            mse = group_sse[draw[local]].sum(axis=0) / n[local]
            values = np.sqrt(mse)
            delta = values[baseline_idx] - values
            for variant, value in zip(VARIANTS, delta):
                records.append(
                    {
                        "regime": regime,
                        "bootstrap_id": start + local,
                        "variant": variant,
                        "delta_rmse": float(value),
                        "bootstrap_unit": "sequence",
                    }
                )
    return pd.DataFrame(records)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.1,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def plot(metrics: pd.DataFrame) -> None:
    configure_style()
    regimes = ["Overall", "Hard sequence", "Score tail"]
    fig, axes = plt.subplots(1, 3, figsize=(8.9, 3.0), sharey=True)
    order = (
        metrics[metrics["regime"] == "Overall"]
        .sort_values("delta_rmse", ascending=True)["variant"]
        .tolist()
    )
    for ax, regime in zip(axes, regimes):
        sub = metrics[metrics["regime"] == regime].set_index("variant").loc[order].reset_index()
        y = np.arange(len(sub))
        values = sub["delta_rmse"].to_numpy()
        lo = sub["ci_low"].to_numpy()
        hi = sub["ci_high"].to_numpy()
        colors = [
            "#263238" if v == "full_scmtp" else ("#8C8C8C" if v == BASELINE else "#8FB3C9")
            for v in sub["variant"]
        ]
        ax.errorbar(
            values,
            y,
            xerr=np.vstack([values - lo, hi - values]),
            fmt="none",
            ecolor="#555555",
            elinewidth=0.75,
            capsize=1.3,
        )
        ax.scatter(values, y, c=colors, s=16, zorder=3)
        ax.axvline(0, color="#9A9A9A", lw=0.7, ls="--")
        ax.set_title(regime, fontsize=7.2, pad=4)
        ax.set_yticks(y, [DISPLAY[v] for v in sub["variant"]])
        ax.set_xlabel("ΔRMSE vs global fusion")
    axes[0].invert_yaxis()
    fig.text(0.005, 0.995, "b", ha="left", va="top", fontsize=10, fontweight="bold")
    for ext, kwargs in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
        fig.savefig(PLOTS / f"fig2b_ablation_forest.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    frame, pred_cols = load_predictions()
    distance = pd.read_csv(
        ROOT
        / "seq2surface_runs_transf_6suf_real5d_train32_distance_stratified"
        / "k1_default"
        / "predictions_with_distance.csv",
        usecols=["Sequence", "surface", "Score", "nearest_train_hamming_bin"],
    )
    if not frame[["Sequence", "surface"]].equals(distance[["Sequence", "surface"]]):
        raise RuntimeError("Distance diagnostic rows do not match ablation predictions")
    q10, q90 = training_tail_thresholds()
    frame["distance_bin"] = distance["nearest_train_hamming_bin"].to_numpy()
    frame["score_tail"] = (frame["Score"] <= q10) | (frame["Score"] >= q90)
    regime_masks = {
        "Overall": np.ones(len(frame), dtype=bool),
        "Hard sequence": frame["distance_bin"].eq("gt2_or_no_match").to_numpy(),
        "Score tail": frame["score_tail"].to_numpy(),
    }
    rng = np.random.default_rng(SEED)
    all_boot = []
    metric_rows = []
    baseline_col = f"pred_{BASELINE}"
    for regime, mask in regime_masks.items():
        sub = frame.loc[mask].copy()
        boot = bootstrap_regime(sub, pred_cols, regime, rng)
        all_boot.append(boot)
        y = sub["Score"].to_numpy(float)
        baseline_rmse = rmse(y, sub[baseline_col].to_numpy(float))
        for variant in VARIANTS:
            method_rmse = rmse(y, sub[f"pred_{variant}"].to_numpy(float))
            vals = boot.loc[boot["variant"] == variant, "delta_rmse"].to_numpy(float)
            metric_rows.append(
                {
                    "regime": regime,
                    "variant": variant,
                    "display_label": DISPLAY[variant],
                    "n_rows": int(len(sub)),
                    "n_sequences": int(sub["Sequence"].nunique()),
                    "rmse": method_rmse,
                    "baseline_rmse": baseline_rmse,
                    "delta_rmse": baseline_rmse - method_rmse,
                    "ci_low": float(np.percentile(vals, 2.5)),
                    "ci_high": float(np.percentile(vals, 97.5)),
                    "bootstrap_unit": "sequence",
                    "bootstrap_replicates": N_BOOT,
                }
            )
    metrics = pd.DataFrame(metric_rows)
    bootstrap = pd.concat(all_boot, ignore_index=True)
    metrics.to_csv(DATA / "fig2b_metrics.csv", index=False)
    bootstrap.to_parquet(DATA / "fig2b_bootstrap_samples.parquet", index=False)
    plot(metrics)
    (LOGS / "fig2b_build_report.json").write_text(
        json.dumps(
            {
                "baseline": BASELINE,
                "delta_definition": "RMSE(global sequence–surface fusion) - RMSE(method)",
                "hard_sequence": "nearest-train Hamming bin gt2_or_no_match from existing diagnostic",
                "score_tail": "test Score <= training q10 or >= training q90",
                "training_q10": q10,
                "training_q90": q90,
                "bootstrap": {"unit": "sequence", "replicates": N_BOOT, "paired": True},
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
