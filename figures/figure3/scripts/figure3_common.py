from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
F3 = ROOT / "figure3_revision"
RUNS = ROOT / "seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream"
DATASET = ROOT / "sequence_surface_dataset_real5d_6surface.csv"
VARIANTS = {
    "baseline": "train32_baseline",
    "experts": "train32_random_capacity",
    "pretrained": "train32_full_v2",
}
DISPLAY = {
    "baseline": "Descriptor-aware SC-MTP",
    "experts": "SC-MTP + surface-family experts",
    "pretrained": "SC-MTP + experts + auxiliary pretraining",
}
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
LOSO_SURFACES = ["PE", "PET", "PVC", "PMMA"]
COLORS = {
    "baseline": "#5F6B73",
    "experts": "#377EB8",
    "pretrained": "#2A9D78",
    "total": "#185B63",
}
SURFACE_COLORS = {
    "PE": "#4C78A8",
    "PP": "#7EA6C4",
    "PET": "#D97755",
    "PVC": "#B75A70",
    "NYLON": "#67A66D",
    "PMMA": "#9A79B4",
}


def prediction_path(variant: str, mode: str) -> Path:
    d = RUNS / VARIANTS[variant] / "seed_42" / mode
    if mode == "standard":
        return d / "full_test_predictions_calibrated.csv"
    return d / f"predicted_scores_{mode}.csv"


def load_matched(mode: str) -> pd.DataFrame:
    frames = {}
    base_cols = [
        "Sequence",
        "surface",
        "Score",
        "surface_energy_dispersion_norm",
        "surface_energy_polar_norm",
        "hsp_deltaD_norm",
        "hsp_deltaP_norm",
        "hsp_deltaH_norm",
    ]
    for key in VARIANTS:
        p = prediction_path(key, mode)
        df = pd.read_csv(p)
        if "Score" not in df or "predicted_score" not in df:
            raise ValueError(f"Missing observed/predicted columns in {p}")
        if np.array_equal(df["Score"].to_numpy(), df["predicted_score"].to_numpy()):
            raise ValueError(f"Observed and predicted columns are identical in {p}")
        frames[key] = df
    ref = frames["baseline"]
    for key, df in frames.items():
        if len(df) != len(ref):
            raise ValueError(f"Row-count mismatch for {mode}: baseline={len(ref)}, {key}={len(df)}")
        for col in base_cols:
            a = ref[col].to_numpy()
            b = df[col].to_numpy()
            if a.dtype.kind in "OUS" or b.dtype.kind in "OUS":
                equal = np.array_equal(a, b)
            else:
                equal = np.array_equal(a, b, equal_nan=True)
            if not equal:
                raise ValueError(f"Exact row mismatch for {mode}, {key}, column {col}")
    out = ref[base_cols].copy()
    for key, df in frames.items():
        out[f"pred_{key}"] = df["predicted_score"].to_numpy()
    out["mode"] = mode
    out["seed"] = 42
    return out


def rmse(y: np.ndarray, pred: np.ndarray, weights: np.ndarray | None = None) -> float:
    sq = np.square(np.asarray(y, float) - np.asarray(pred, float))
    if weights is None:
        return float(np.sqrt(sq.mean()))
    return float(np.sqrt(np.sum(weights * sq) / np.sum(weights)))


def cluster_sse(df: pd.DataFrame, pred_cols: list[str], cluster_col: str = "Sequence") -> tuple[np.ndarray, dict[str, np.ndarray]]:
    tmp = pd.DataFrame({cluster_col: df[cluster_col].astype(str), "_n": 1})
    for col in pred_cols:
        tmp[col] = np.square(df["Score"].to_numpy() - df[col].to_numpy())
    agg = tmp.groupby(cluster_col, sort=False).agg({"_n": "sum", **{c: "sum" for c in pred_cols}})
    return agg["_n"].to_numpy(float), {c: agg[c].to_numpy(float) for c in pred_cols}


def paired_poisson_bootstrap(
    df: pd.DataFrame,
    contrasts: dict[str, tuple[str, str]],
    n_boot: int = 2000,
    seed: int = 20260724,
) -> pd.DataFrame:
    pred_cols = sorted({c for pair in contrasts.values() for c in pair})
    n, sse = cluster_sse(df, pred_cols)
    rng = np.random.default_rng(seed)
    records = []
    chunk = 10 if len(n) > 500_000 else 50
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        w = rng.poisson(1.0, size=(size, len(n))).astype(np.float64)
        denom = w @ n
        # A zero denominator is astronomically unlikely; protect deterministically.
        denom[denom == 0] = np.nan
        rmses = {col: np.sqrt((w @ vals) / denom) for col, vals in sse.items()}
        for i in range(size):
            for name, (left, right) in contrasts.items():
                records.append(
                    {
                        "bootstrap_id": start + i,
                        "contrast": name,
                        "delta_rmse": rmses[left][i] - rmses[right][i],
                    }
                )
    return pd.DataFrame(records)


def ci(values: pd.Series) -> tuple[float, float]:
    return tuple(np.quantile(values.to_numpy(float), [0.025, 0.975]))


def apply_nature_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.2,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.2,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.fontsize": 6.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def save_figure(fig, stem: Path, dpi: int = 600) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")


def low_resource_surfaces() -> tuple[list[str], pd.DataFrame]:
    df = pd.read_csv(DATASET, usecols=["Sequence", "surface"])
    unique = df["Sequence"].drop_duplicates().sample(frac=1.0, random_state=42).tolist()
    n_train = int(len(unique) * 0.70)
    train_set = set(unique[:n_train])
    counts = (
        df.loc[df["Sequence"].isin(train_set)]
        .groupby("surface")
        .size()
        .reindex(SURFACES)
        .rename("train_pairs")
        .reset_index()
    )
    lowest_n = max(1, int(np.ceil(len(SURFACES) * 0.25)))
    selected = counts.nsmallest(lowest_n, "train_pairs")["surface"].tolist()
    counts["low_resource_selected"] = counts["surface"].isin(selected)
    return selected, counts


