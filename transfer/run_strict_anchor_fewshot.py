"""
Train34C-v2: strict anchor few-shot surface adaptation.

Why v2?
-------
Train34C showed that small anchor panels can turn LOSO new-surface prediction from
zero-shot failure into calibrated few-shot transfer. Train34C-v2 makes the evaluation
more rigorous and more practical:

1. Multiple base prediction columns:
   - Evaluate both predicted_score_uncalibrated and predicted_score if available.
   - This tests whether anchors help beyond global affine calibration.

2. Sequence-group-disjoint anchor/query split:
   - Anchors are selected at the unique sequence level.
   - All rows with anchor sequences are removed from the query set.
   - Optional Hamming-neighbor exclusion removes query sequences within <=d mutations
     of anchor sequences.

3. Improved anchor selection:
   - prediction_quantile: stratify anchors across predicted-score quantiles.
   - stratified_diverse: prediction quantiles + feature/sequence diversity.
   - uncertainty_tail_diverse: tail + uncertainty/scale-aware anchor prioritization.
   - random: baseline.
   - oracle_score_quantile: diagnostic upper bound only.

4. Bias-first / CV-selected adapter:
   - bias: robust for small K.
   - affine_shrink: ridge-shrunk affine calibration.
   - residual_ridge: ridge residual adapter.
   - cv_select: choose adapter by internal anchor CV.
   - bias_first_cv: K < 64 uses bias; K >= 64 uses anchor-CV selection.

This is a post-hoc few-shot adapter on top of Train34B/Train34A prediction CSVs.
It does not retrain the SC-MTP neural backbone.

Run
---
Default, using Train34B LOSO outputs:
    python train_sequence_surface_baseline34C_v2_strict_anchor_fewshot.py

Fast diagnostic:
    python train_sequence_surface_baseline34C_v2_strict_anchor_fewshot.py \\
        --k_values 0,8,16,32,64 \\
        --n_repeats 5 \\
        --strategies prediction_quantile,stratified_diverse \\
        --methods bias,bias_first_cv,cv_select

Strict one-mutant anchor/query exclusion:
    python train_sequence_surface_baseline34C_v2_strict_anchor_fewshot.py --hamming_exclude 1

Evaluate only calibrated Train34B predictions:
    python train_sequence_surface_baseline34C_v2_strict_anchor_fewshot.py --base_pred_cols predicted_score

Outputs
-------
seq2surface_runs_transf_6suf_real5d_train34C_v2_anchor_fewshot/
    train34C_v2_all_results.csv
    train34C_v2_surface_summary.csv
    train34C_v2_macro_summary.csv
    train34C_v2_best_by_surface.csv
    train34C_v2_best_macro_settings.csv
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd


SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")

DEFAULT_INPUT_ROOT = Path("seq2surface_runs_transf_6suf_real5d_train34B_richer_descriptor_scale_scmtp")
DEFAULT_OUT_ROOT = Path("seq2surface_runs_transf_6suf_real5d_train34C_v2_anchor_fewshot")

DEFAULT_K_VALUES = "0,4,8,16,32,64,128,256"
DEFAULT_N_REPEATS = 20

DEFAULT_BASE_PRED_COLS = "predicted_score_uncalibrated,predicted_score"

# Candidate columns that can help anchor selection and residual adapters.
FEATURE_CANDIDATES = [
    "_base_pred",
    "z_pred",
    "scale_mu",
    "scale_sigma",
    "z_delta",
    "predicted_score_uncalibrated",
    "predicted_score",
]


# =========================
# Basic metrics
# =========================
def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return np.nan
    ss_res = float(np.sum((y_pred - y_true) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def compute_metrics(y_true, y_pred, prefix=""):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return {
            f"{prefix}N_query": 0,
            f"{prefix}RMSE": np.nan,
            f"{prefix}MAE": np.nan,
            f"{prefix}R2": np.nan,
            f"{prefix}Mean_Residual": np.nan,
            f"{prefix}Median_Abs_Error": np.nan,
        }
    err = y_pred - y_true
    return {
        f"{prefix}N_query": int(len(y_true)),
        f"{prefix}RMSE": float(np.sqrt(np.mean(err ** 2))),
        f"{prefix}MAE": float(np.mean(np.abs(err))),
        f"{prefix}R2": r2_score(y_true, y_pred),
        f"{prefix}Mean_Residual": float(np.mean(err)),
        f"{prefix}Median_Abs_Error": float(np.median(np.abs(err))),
    }


def parse_csv_list(s: str):
    return [x.strip() for x in str(s).split(",") if x.strip()]


def parse_k_values(s: str):
    return sorted(set(int(x.strip()) for x in str(s).split(",") if x.strip()))


def stable_hash(text: str):
    # Stable across Python processes; avoids randomized built-in hash().
    return int(sum((i + 1) * ord(ch) for i, ch in enumerate(str(text))) % 1000003)


# =========================
# Input loading
# =========================
def first_existing(paths):
    for p in paths:
        p = Path(p)
        if p.exists():
            return p
    return None


def find_prediction_csv(input_root: Path, surface: str):
    surface = surface.upper()
    candidates = [
        input_root / f"LOSO_{surface}" / f"predicted_scores_LOSO_{surface}.csv",
        input_root / f"LOSO_{surface}" / "predicted_scores_heldout.csv",
        input_root / f"LOSO_{surface}" / "heldout_predictions.csv",
    ]
    return first_existing(candidates)


def load_surface_predictions(input_root: Path, surface: str):
    p = find_prediction_csv(input_root, surface)
    if p is None:
        raise FileNotFoundError(f"Cannot find held-out prediction CSV for {surface} under {input_root}")

    df = pd.read_csv(p)
    df.columns = [str(c).strip() for c in df.columns]
    if "Score" not in df.columns:
        raise ValueError(f"{p} must contain Score column.")
    if "surface" not in df.columns:
        df["surface"] = surface
    if "Sequence" not in df.columns:
        df["Sequence"] = [f"{surface}_row_{i}" for i in range(len(df))]

    df["surface"] = df["surface"].astype(str).str.upper().str.strip()
    df["Sequence"] = df["Sequence"].astype(str).str.upper().str.strip()
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df = df.dropna(subset=["Score"]).reset_index(drop=True)
    df["_row_id"] = np.arange(len(df), dtype=np.int64)
    return df, p


def available_base_cols(df: pd.DataFrame, requested: List[str]):
    cols = []
    for c in requested:
        if c in df.columns:
            cols.append(c)
    if not cols:
        for c in ["predicted_score_uncalibrated", "predicted_score", "pred_raw"]:
            if c in df.columns:
                cols.append(c)
    if not cols:
        raise ValueError("No usable base prediction column found.")
    return cols


def prepare_for_base_col(df: pd.DataFrame, base_col: str):
    out = df.copy()
    out[base_col] = pd.to_numeric(out[base_col], errors="coerce")
    out = out.dropna(subset=[base_col, "Score"]).reset_index(drop=True)
    out["_base_pred"] = out[base_col].astype(float)
    return out


# =========================
# Sequence-group aggregation and strict query split
# =========================
def aggregate_by_sequence(df: pd.DataFrame):
    # Numeric feature columns for aggregate table.
    numeric_cols = []
    for c in FEATURE_CANDIDATES + ["Score"]:
        if c in df.columns and c not in numeric_cols:
            numeric_cols.append(c)

    rows = []
    for seq, sub in df.groupby("Sequence"):
        row = {
            "Sequence": seq,
            "N_rows": int(len(sub)),
            "surface": str(sub["surface"].iloc[0]) if "surface" in sub.columns else "",
        }
        for c in numeric_cols:
            row[c] = float(pd.to_numeric(sub[c], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def hamming_neighbors(seq: str, radius: int):
    seq = str(seq)
    out = {seq}
    if radius <= 0:
        return out
    if radius >= 1:
        for i, old in enumerate(seq):
            for aa in AA_ALPHABET:
                if aa != old:
                    out.add(seq[:i] + aa + seq[i+1:])
    # Radius 2 is included for completeness but can become large.
    if radius >= 2:
        seqs1 = list(out)
        for s1 in seqs1:
            for i, old in enumerate(s1):
                for aa in AA_ALPHABET:
                    if aa != old:
                        out.add(s1[:i] + aa + s1[i+1:])
    return out


def build_excluded_sequence_set(anchor_seqs: List[str], hamming_exclude: int):
    excluded = set()
    for seq in anchor_seqs:
        excluded.update(hamming_neighbors(seq, hamming_exclude))
    return excluded


def split_anchor_query_rows(df: pd.DataFrame, anchor_seqs: List[str], hamming_exclude: int):
    excluded = build_excluded_sequence_set(anchor_seqs, hamming_exclude)
    anchor_mask = df["Sequence"].isin(set(anchor_seqs)).to_numpy()
    query_mask = ~df["Sequence"].isin(excluded).to_numpy()
    anchor_rows = df.loc[anchor_mask].copy()
    query_rows = df.loc[query_mask].copy()
    return anchor_rows, query_rows, len(excluded)


# =========================
# Anchor feature matrix
# =========================
def feature_cols(df: pd.DataFrame):
    cols = []
    for c in FEATURE_CANDIDATES:
        if c in df.columns and c not in cols:
            cols.append(c)
    if "_base_pred" not in cols:
        cols.insert(0, "_base_pred")
    return cols


def normalized_features(df: pd.DataFrame, cols: Optional[List[str]] = None):
    if cols is None:
        cols = feature_cols(df)
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if X.shape[1] == 0:
        X = df[["_base_pred"]].to_numpy(dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (X - mu) / sd, cols


def sequence_distance_min(seq: str, selected: List[str]):
    if not selected:
        return 999
    best = 999
    L = len(seq)
    for s in selected:
        if len(s) != L:
            d = max(len(s), L)
        else:
            d = sum(a != b for a, b in zip(seq, s))
        if d < best:
            best = d
    return best


# =========================
# Anchor selection
# =========================
def sample_random(seq_df: pd.DataFrame, k: int, rng: np.random.Generator):
    n = len(seq_df)
    k = min(k, max(n - 1, 0))
    if k <= 0:
        return np.array([], dtype=int)
    return rng.choice(n, size=k, replace=False)


def sample_quantile(seq_df: pd.DataFrame, k: int, rng: np.random.Generator, col: str, n_bins_max: int = 10):
    n = len(seq_df)
    k = min(k, max(n - 1, 0))
    if k <= 0:
        return np.array([], dtype=int)

    values = seq_df[col].to_numpy(dtype=float)
    n_bins = min(max(2, k), n_bins_max, len(np.unique(values)))
    try:
        bins = pd.qcut(values, q=n_bins, labels=False, duplicates="drop")
        bins = np.asarray(bins)
    except Exception:
        return sample_random(seq_df, k, rng)

    selected = []
    unique_bins = [b for b in sorted(pd.unique(bins)) if pd.notna(b)]
    while len(selected) < k:
        progressed = False
        for b in unique_bins:
            candidates = np.where(bins == b)[0]
            candidates = np.setdiff1d(candidates, np.asarray(selected, dtype=int), assume_unique=False)
            if len(candidates) > 0 and len(selected) < k:
                selected.append(int(rng.choice(candidates)))
                progressed = True
        if not progressed:
            break

    if len(selected) < k:
        rest = np.setdiff1d(np.arange(n), np.asarray(selected, dtype=int), assume_unique=False)
        extra = rng.choice(rest, size=min(k - len(selected), len(rest)), replace=False)
        selected += [int(x) for x in extra]
    return np.asarray(selected[:k], dtype=int)


def sample_farthest(seq_df: pd.DataFrame, k: int, rng: np.random.Generator):
    n = len(seq_df)
    k = min(k, max(n - 1, 0))
    if k <= 0:
        return np.array([], dtype=int)

    X, cols = normalized_features(seq_df)
    pred = seq_df["_base_pred"].to_numpy(float)

    starts = [
        int(np.argmin(pred)),
        int(np.argmax(pred)),
        int(np.argmin(np.abs(pred - np.median(pred)))),
    ]

    selected = []
    for s in starts:
        if s not in selected and len(selected) < k:
            selected.append(s)
    if not selected:
        selected = [int(rng.integers(0, n))]

    min_dist = np.full(n, np.inf, dtype=float)
    while len(selected) < k:
        last = selected[-1]
        dist = np.sum((X - X[last]) ** 2, axis=1)
        min_dist = np.minimum(min_dist, dist)
        min_dist[selected] = -np.inf
        nxt = int(np.argmax(min_dist))
        if not np.isfinite(min_dist[nxt]):
            break
        selected.append(nxt)

    if len(selected) < k:
        rest = np.setdiff1d(np.arange(n), np.asarray(selected, dtype=int), assume_unique=False)
        extra = rng.choice(rest, size=min(k - len(selected), len(rest)), replace=False)
        selected += [int(x) for x in extra]
    return np.asarray(selected[:k], dtype=int)


def sample_stratified_diverse(seq_df: pd.DataFrame, k: int, rng: np.random.Generator, min_hamming_between_anchors: int = 1):
    """Prediction quantiles, then diversity within each bin."""
    n = len(seq_df)
    k = min(k, max(n - 1, 0))
    if k <= 0:
        return np.array([], dtype=int)

    values = seq_df["_base_pred"].to_numpy(dtype=float)
    n_bins = min(10, max(2, k // 2), len(np.unique(values)))
    try:
        bins = np.asarray(pd.qcut(values, q=n_bins, labels=False, duplicates="drop"))
    except Exception:
        return sample_farthest(seq_df, k, rng)

    X, cols = normalized_features(seq_df)
    selected = []
    selected_seqs = []
    unique_bins = [b for b in sorted(pd.unique(bins)) if pd.notna(b)]

    # target counts per bin, balanced.
    per_bin = {b: k // len(unique_bins) for b in unique_bins}
    for b in unique_bins[: k % len(unique_bins)]:
        per_bin[b] += 1

    for b in unique_bins:
        cand = np.where(bins == b)[0].tolist()
        if not cand:
            continue
        # Start with bin median predicted score.
        bin_vals = values[cand]
        first = cand[int(np.argmin(np.abs(bin_vals - np.median(bin_vals))))]
        local = []
        if first not in selected:
            local.append(first)
            selected.append(first)
            selected_seqs.append(seq_df.iloc[first]["Sequence"])

        # Farthest from selected/global and bin local.
        while len(local) < per_bin[b] and len(selected) < k:
            best_i, best_score = None, -np.inf
            for idx in cand:
                if idx in selected:
                    continue
                seq = seq_df.iloc[idx]["Sequence"]
                if sequence_distance_min(seq, selected_seqs) <= min_hamming_between_anchors:
                    continue
                if selected:
                    dist = np.min(np.sum((X[idx] - X[np.asarray(selected)]) ** 2, axis=1))
                else:
                    dist = 0.0
                # Favor tail coverage inside bin a bit.
                tail = abs(values[idx] - np.median(values)) / (np.std(values) + 1e-8)
                score = dist + 0.15 * tail
                if score > best_score:
                    best_score = score
                    best_i = idx
            if best_i is None:
                break
            local.append(best_i)
            selected.append(best_i)
            selected_seqs.append(seq_df.iloc[best_i]["Sequence"])

    # Fill missing anchors.
    if len(selected) < k:
        rest = [i for i in sample_farthest(seq_df, min(k, n - 1), rng).tolist() if i not in selected]
        for idx in rest:
            if len(selected) >= k:
                break
            selected.append(idx)
    if len(selected) < k:
        rest = np.setdiff1d(np.arange(n), np.asarray(selected, dtype=int), assume_unique=False)
        extra = rng.choice(rest, size=min(k - len(selected), len(rest)), replace=False)
        selected += [int(x) for x in extra]
    return np.asarray(selected[:k], dtype=int)


def uncertainty_score(seq_df: pd.DataFrame):
    pred = seq_df["_base_pred"].to_numpy(float)
    score = np.abs((pred - np.median(pred)) / (np.std(pred) + 1e-8))
    if "scale_sigma" in seq_df.columns:
        sig = pd.to_numeric(seq_df["scale_sigma"], errors="coerce").fillna(0).to_numpy(float)
        score += 0.65 * ((sig - np.mean(sig)) / (np.std(sig) + 1e-8))
    if "z_delta" in seq_df.columns:
        zd = pd.to_numeric(seq_df["z_delta"], errors="coerce").fillna(0).to_numpy(float)
        score += 0.35 * np.abs((zd - np.mean(zd)) / (np.std(zd) + 1e-8))
    return score


def sample_uncertainty_tail_diverse(seq_df: pd.DataFrame, k: int, rng: np.random.Generator):
    n = len(seq_df)
    k = min(k, max(n - 1, 0))
    if k <= 0:
        return np.array([], dtype=int)

    # Ensure score-range coverage first.
    base = sample_quantile(seq_df, max(2, int(k * 0.55)), rng, "_base_pred")
    selected = list(base)
    score = uncertainty_score(seq_df)
    order = np.argsort(-score)

    selected_seqs = [seq_df.iloc[i]["Sequence"] for i in selected]
    for idx in order:
        if len(selected) >= k:
            break
        if idx in selected:
            continue
        seq = seq_df.iloc[idx]["Sequence"]
        if sequence_distance_min(seq, selected_seqs) <= 1:
            continue
        selected.append(int(idx))
        selected_seqs.append(seq)

    if len(selected) < k:
        rest = np.setdiff1d(np.arange(n), np.asarray(selected, dtype=int), assume_unique=False)
        extra = rng.choice(rest, size=min(k - len(selected), len(rest)), replace=False)
        selected += [int(x) for x in extra]
    return np.asarray(selected[:k], dtype=int)


def select_anchor_indices(seq_df: pd.DataFrame, k: int, strategy: str, rng: np.random.Generator):
    strategy = strategy.lower()
    if k <= 0:
        return np.array([], dtype=int)
    if strategy == "random":
        return sample_random(seq_df, k, rng)
    if strategy in ["prediction_quantile", "pred_quantile", "pred"]:
        return sample_quantile(seq_df, k, rng, "_base_pred")
    if strategy in ["oracle_score_quantile", "score_quantile", "oracle"]:
        return sample_quantile(seq_df, k, rng, "Score")
    if strategy in ["farthest", "diverse"]:
        return sample_farthest(seq_df, k, rng)
    if strategy in ["stratified_diverse", "quantile_diverse"]:
        return sample_stratified_diverse(seq_df, k, rng)
    if strategy in ["uncertainty_tail_diverse", "tail_uncertainty", "tail_diverse"]:
        return sample_uncertainty_tail_diverse(seq_df, k, rng)
    raise ValueError(f"Unknown anchor strategy: {strategy}")


# =========================
# Calibrators
# =========================
def fit_bias(anchor: pd.DataFrame):
    b = float(np.mean(anchor["Score"].to_numpy(float) - anchor["_base_pred"].to_numpy(float)))
    return {"type": "bias", "bias": b}


def predict_bias(df: pd.DataFrame, model: dict):
    return df["_base_pred"].to_numpy(float) + float(model["bias"])


def fit_affine_shrink(anchor: pd.DataFrame, ridge_lambda: float = 12.0):
    x = anchor["_base_pred"].to_numpy(dtype=float)
    y = anchor["Score"].to_numpy(dtype=float)
    X = np.column_stack([x, np.ones_like(x)])
    w0 = np.asarray([1.0, 0.0], dtype=float)
    penalty = np.diag([ridge_lambda, ridge_lambda])
    A = X.T @ X + penalty
    b = X.T @ y + penalty @ w0
    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        w = w0.copy()
    return {
        "type": "affine_shrink",
        "scale": float(np.clip(w[0], 0.55, 1.45)),
        "bias": float(np.clip(w[1], -35.0, 35.0)),
        "ridge_lambda": float(ridge_lambda),
    }


def predict_affine(df: pd.DataFrame, model: dict):
    return float(model["scale"]) * df["_base_pred"].to_numpy(float) + float(model["bias"])


def residual_feature_cols(df: pd.DataFrame):
    cols = []
    for c in ["_base_pred", "z_pred", "scale_mu", "scale_sigma", "z_delta"]:
        if c in df.columns:
            cols.append(c)
    return cols


def build_residual_features(df: pd.DataFrame, cols: List[str], mu=None, sd=None):
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if mu is None:
        mu = X.mean(axis=0)
    if sd is None:
        sd = X.std(axis=0)
    sd = np.asarray(sd, dtype=float)
    sd[sd < 1e-8] = 1.0
    Xz = (X - mu) / sd
    return np.column_stack([np.ones(len(df)), Xz]), mu, sd


def fit_residual_ridge(anchor: pd.DataFrame, ridge_lambda: float = 8.0):
    cols = residual_feature_cols(anchor)
    if len(cols) == 0:
        return fit_bias(anchor)

    y_res = anchor["Score"].to_numpy(float) - anchor["_base_pred"].to_numpy(float)
    X, mu, sd = build_residual_features(anchor, cols)
    penalty = np.eye(X.shape[1]) * float(ridge_lambda)
    penalty[0, 0] = 0.05 * float(ridge_lambda)
    A = X.T @ X + penalty
    b = X.T @ y_res
    try:
        beta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        beta = np.zeros(X.shape[1], dtype=float)
        beta[0] = np.mean(y_res)
    beta[0] = np.clip(beta[0], -30.0, 30.0)
    if len(beta) > 1:
        beta[1:] = np.clip(beta[1:], -12.0, 12.0)
    return {
        "type": "residual_ridge",
        "cols": cols,
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "beta": beta.tolist(),
        "ridge_lambda": float(ridge_lambda),
    }


def predict_residual_ridge(df: pd.DataFrame, model: dict):
    cols = model["cols"]
    X, _, _ = build_residual_features(df, cols, mu=np.asarray(model["mu"]), sd=np.asarray(model["sd"]))
    beta = np.asarray(model["beta"], dtype=float)
    residual = X @ beta
    residual = np.clip(residual, -35.0, 35.0)
    return df["_base_pred"].to_numpy(float) + residual


def predict_with_model(df: pd.DataFrame, model: dict):
    t = model.get("type", "")
    if t == "bias":
        return predict_bias(df, model)
    if t == "affine_shrink":
        return predict_affine(df, model)
    if t == "residual_ridge":
        return predict_residual_ridge(df, model)
    raise ValueError(f"Unknown model type: {t}")


def fit_single_method(anchor: pd.DataFrame, method: str, args):
    method = method.lower()
    if method == "bias":
        return fit_bias(anchor)
    if method == "affine_shrink":
        return fit_affine_shrink(anchor, ridge_lambda=float(args.affine_lambda))
    if method == "residual_ridge":
        return fit_residual_ridge(anchor, ridge_lambda=float(args.residual_lambda))
    raise ValueError(f"Unknown single adapter method: {method}")


def cv_rmse_for_method(anchor: pd.DataFrame, method: str, args):
    n = len(anchor)
    if n < 4:
        return float("inf")
    n_folds = min(int(args.cv_folds), n)
    # deterministic fold assignment at unique-sequence level
    order = np.arange(n)
    rng = np.random.default_rng(int(args.seed) + 199)
    rng.shuffle(order)
    folds = np.array_split(order, n_folds)
    y_all, p_all = [], []
    for fold in folds:
        train_idx = np.setdiff1d(order, fold, assume_unique=False)
        val_idx = fold
        if len(train_idx) < 2 or len(val_idx) == 0:
            continue
        tr = anchor.iloc[train_idx].copy()
        va = anchor.iloc[val_idx].copy()
        try:
            m = fit_single_method(tr, method, args)
            pred = predict_with_model(va, m)
        except Exception:
            return float("inf")
        y_all.extend(va["Score"].to_numpy(float).tolist())
        p_all.extend(pred.tolist())
    if len(y_all) == 0:
        return float("inf")
    return float(np.sqrt(np.mean((np.asarray(p_all) - np.asarray(y_all)) ** 2)))


def fit_cv_select(anchor: pd.DataFrame, args, candidate_methods: Optional[List[str]] = None):
    if candidate_methods is None:
        candidate_methods = ["bias", "affine_shrink", "residual_ridge"]
    scores = []
    for m in candidate_methods:
        score = cv_rmse_for_method(anchor, m, args)
        # parsimony penalty: avoid ridge unless it clearly helps.
        if m == "affine_shrink":
            score += float(args.cv_affine_penalty)
        elif m == "residual_ridge":
            score += float(args.cv_ridge_penalty)
        scores.append((score, m))
    scores = sorted(scores, key=lambda x: x[0])
    chosen = scores[0][1]
    fitted = fit_single_method(anchor, chosen, args)
    fitted["type"] = fitted["type"]
    fitted["cv_chosen_method"] = chosen
    fitted["cv_scores"] = {m: float(s) for s, m in scores}
    return fitted


def fit_adapter(anchor: pd.DataFrame, method: str, k: int, args):
    method = method.lower()
    if method in ["bias", "affine_shrink", "residual_ridge"]:
        return fit_single_method(anchor, method, args)

    if method == "cv_select":
        if k < int(args.min_k_for_cv):
            return fit_bias(anchor)
        return fit_cv_select(anchor, args)

    if method in ["bias_first_cv", "bias_first_auto", "auto_v2"]:
        if k < int(args.bias_first_k):
            fitted = fit_bias(anchor)
            fitted["cv_chosen_method"] = "bias_for_small_k"
            return fitted
        return fit_cv_select(anchor, args)

    if method == "auto_old":
        if k < 8:
            return fit_bias(anchor)
        if k < 32:
            return fit_affine_shrink(anchor, ridge_lambda=float(args.affine_lambda))
        return fit_residual_ridge(anchor, ridge_lambda=float(args.residual_lambda))

    raise ValueError(f"Unknown adapter method: {method}")


# =========================
# Evaluation
# =========================
def evaluate_one_surface_base(df: pd.DataFrame, surface: str, pred_path: Path, base_col: str, args):
    df = prepare_for_base_col(df, base_col)
    seq_df = aggregate_by_sequence(df)

    k_values = parse_k_values(args.k_values)
    strategies = parse_csv_list(args.strategies)
    methods = parse_csv_list(args.methods)

    rows = []

    # Optional row subsampling for fast exploration, after sequence aggregation is available.
    # Use full data by default.
    if args.max_rows and args.max_rows > 0 and len(df) > args.max_rows:
        df_eval = df.sample(n=args.max_rows, random_state=args.seed).reset_index(drop=True)
        seq_df = aggregate_by_sequence(df_eval)
    else:
        df_eval = df

    # Zero-shot baseline on all available rows.
    if 0 in k_values:
        pred0 = df_eval["_base_pred"].to_numpy(float)
        met = compute_metrics(df_eval["Score"].to_numpy(float), pred0)
        rows.append({
            "surface": surface,
            "base_pred_col": base_col,
            "K": 0,
            "repeat": 0,
            "strategy": "none",
            "method": "zero_shot",
            "fitted_type": "none",
            "cv_chosen_method": "none",
            "N_anchor_seq": 0,
            "N_anchor_rows": 0,
            "N_excluded_seq": 0,
            "hamming_exclude": int(args.hamming_exclude),
            "anchor_score_mean": np.nan,
            "anchor_score_std": np.nan,
            "pred_path": str(pred_path),
            **met,
        })

    for strategy in strategies:
        for k in [x for x in k_values if x > 0]:
            for rep in range(int(args.n_repeats)):
                rng = np.random.default_rng(
                    int(args.seed)
                    + rep * 1009
                    + k * 17
                    + stable_hash(surface + "_" + strategy + "_" + base_col)
                )

                anchor_seq_idx = select_anchor_indices(seq_df, k, strategy, rng)
                if len(anchor_seq_idx) == 0:
                    continue
                anchor_seqs = seq_df.iloc[anchor_seq_idx]["Sequence"].astype(str).tolist()
                anchor_rows, query_rows, n_excluded_seq = split_anchor_query_rows(
                    df_eval,
                    anchor_seqs,
                    hamming_exclude=int(args.hamming_exclude),
                )

                if len(anchor_rows) < 2 or len(query_rows) < int(args.min_query_rows):
                    continue

                # Fit adapters at sequence-aggregate level to avoid duplicate-row leakage.
                anchor_fit = aggregate_by_sequence(anchor_rows)
                if len(anchor_fit) < 2:
                    continue

                for method in methods:
                    try:
                        fitted = fit_adapter(anchor_fit, method, k, args)
                        pred = predict_with_model(query_rows, fitted)
                    except Exception as exc:
                        if args.verbose:
                            print(f"[WARN] {surface} {base_col} K={k} {strategy} {method}: {exc}")
                        continue

                    met = compute_metrics(query_rows["Score"].to_numpy(float), pred)

                    # Also compute unique-sequence query metrics.
                    query_seq = aggregate_by_sequence(query_rows)
                    try:
                        seq_pred = predict_with_model(query_seq, fitted)
                        seq_met = compute_metrics(query_seq["Score"].to_numpy(float), seq_pred, prefix="SeqMean_")
                    except Exception:
                        seq_met = {
                            "SeqMean_N_query": len(query_seq),
                            "SeqMean_RMSE": np.nan,
                            "SeqMean_MAE": np.nan,
                            "SeqMean_R2": np.nan,
                            "SeqMean_Mean_Residual": np.nan,
                            "SeqMean_Median_Abs_Error": np.nan,
                        }

                    rows.append({
                        "surface": surface,
                        "base_pred_col": base_col,
                        "K": int(k),
                        "repeat": int(rep),
                        "strategy": strategy,
                        "method": method,
                        "fitted_type": fitted.get("type", method),
                        "cv_chosen_method": fitted.get("cv_chosen_method", fitted.get("type", method)),
                        "N_anchor_seq": int(len(anchor_fit)),
                        "N_anchor_rows": int(len(anchor_rows)),
                        "N_excluded_seq": int(n_excluded_seq),
                        "hamming_exclude": int(args.hamming_exclude),
                        "anchor_score_mean": float(anchor_fit["Score"].mean()),
                        "anchor_score_std": float(anchor_fit["Score"].std()) if len(anchor_fit) > 1 else 0.0,
                        "pred_path": str(pred_path),
                        **met,
                        **seq_met,
                    })

    return pd.DataFrame(rows)


# =========================
# Summary, old pandas compatible
# =========================
def summarize(all_results: pd.DataFrame, out_root: Path):
    out_root.mkdir(parents=True, exist_ok=True)
    all_results.to_csv(out_root / "train34C_v2_all_results.csv", index=False)

    if all_results.empty:
        return None, None

    group_cols = ["base_pred_col", "surface", "K", "strategy", "method"]
    surf_rows = []
    for keys, sub in all_results.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row.update({
            "n_repeats": int(sub["repeat"].nunique()),
            "mean_R2": float(sub["R2"].mean()),
            "std_R2": float(sub["R2"].std()),
            "mean_RMSE": float(sub["RMSE"].mean()),
            "std_RMSE": float(sub["RMSE"].std()),
            "mean_MAE": float(sub["MAE"].mean()),
            "std_MAE": float(sub["MAE"].std()),
            "mean_residual": float(sub["Mean_Residual"].mean()),
            "std_residual": float(sub["Mean_Residual"].std()),
            "mean_abs_residual": float(np.mean(np.abs(sub["Mean_Residual"].to_numpy(dtype=float)))),
            "mean_N_query": float(sub["N_query"].mean()),
            "mean_N_anchor_seq": float(sub["N_anchor_seq"].mean()),
            "mean_N_anchor_rows": float(sub["N_anchor_rows"].mean()),
        })
        if "SeqMean_R2" in sub.columns:
            row.update({
                "seqmean_R2": float(sub["SeqMean_R2"].mean()),
                "seqmean_RMSE": float(sub["SeqMean_RMSE"].mean()),
                "seqmean_abs_residual": float(np.mean(np.abs(sub["SeqMean_Mean_Residual"].to_numpy(dtype=float)))),
            })
        surf_rows.append(row)

    surf = pd.DataFrame(surf_rows)
    if not surf.empty:
        surf = surf.sort_values(["base_pred_col", "surface", "method", "strategy", "K"]).reset_index(drop=True)
    surf.to_csv(out_root / "train34C_v2_surface_summary.csv", index=False)

    macro_rows = []
    macro_group_cols = ["base_pred_col", "K", "strategy", "method"]
    for keys, sub in all_results.groupby(macro_group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base_pred_col, K, strategy, method = keys

        tmp = []
        for surface, ss in sub.groupby("surface"):
            tmp.append({
                "surface": surface,
                "R2": float(ss["R2"].mean()),
                "RMSE": float(ss["RMSE"].mean()),
                "MAE": float(ss["MAE"].mean()),
                "Mean_Residual": float(ss["Mean_Residual"].mean()),
                "Abs_Residual": float(np.mean(np.abs(ss["Mean_Residual"].to_numpy(dtype=float)))),
                "SeqMean_R2": float(ss["SeqMean_R2"].mean()) if "SeqMean_R2" in ss.columns else np.nan,
                "SeqMean_RMSE": float(ss["SeqMean_RMSE"].mean()) if "SeqMean_RMSE" in ss.columns else np.nan,
            })
        sr = pd.DataFrame(tmp)
        if sr.empty:
            continue

        macro_rows.append({
            "base_pred_col": base_pred_col,
            "K": int(K),
            "strategy": strategy,
            "method": method,
            "n_surfaces": int(len(sr)),
            "macro_R2": float(sr["R2"].mean()),
            "macro_RMSE": float(sr["RMSE"].mean()),
            "macro_MAE": float(sr["MAE"].mean()),
            "macro_mean_residual": float(sr["Mean_Residual"].mean()),
            "macro_abs_residual": float(sr["Abs_Residual"].mean()),
            "worst_surface_R2": float(sr["R2"].min()),
            "macro_seqmean_R2": float(sr["SeqMean_R2"].mean()) if "SeqMean_R2" in sr.columns else np.nan,
            "macro_seqmean_RMSE": float(sr["SeqMean_RMSE"].mean()) if "SeqMean_RMSE" in sr.columns else np.nan,
        })

    macro = pd.DataFrame(macro_rows)
    if not macro.empty:
        macro = macro.sort_values(["base_pred_col", "method", "strategy", "K"]).reset_index(drop=True)
    macro.to_csv(out_root / "train34C_v2_macro_summary.csv", index=False)

    if not surf.empty:
        best_surface = (
            surf.sort_values(["base_pred_col", "surface", "mean_R2", "mean_abs_residual"], ascending=[True, True, False, True])
                .groupby(["base_pred_col", "surface"])
                .head(1)
        )
    else:
        best_surface = pd.DataFrame()
    best_surface.to_csv(out_root / "train34C_v2_best_by_surface.csv", index=False)

    if not macro.empty:
        best_macro = macro.sort_values(["macro_R2", "macro_abs_residual"], ascending=[False, True]).head(30)
    else:
        best_macro = pd.DataFrame()
    best_macro.to_csv(out_root / "train34C_v2_best_macro_settings.csv", index=False)

    return surf, macro


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", type=str, default=str(DEFAULT_INPUT_ROOT))
    parser.add_argument("--out_root", type=str, default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--surfaces", type=str, default=",".join(SURFACES))
    parser.add_argument("--base_pred_cols", type=str, default=DEFAULT_BASE_PRED_COLS)
    parser.add_argument("--k_values", type=str, default=DEFAULT_K_VALUES)
    parser.add_argument("--n_repeats", type=int, default=DEFAULT_N_REPEATS)
    parser.add_argument("--strategies", type=str, default="prediction_quantile,stratified_diverse,uncertainty_tail_diverse,random")
    parser.add_argument("--methods", type=str, default="bias,bias_first_cv,cv_select")
    parser.add_argument("--hamming_exclude", type=int, default=0, help="0 = exact anchor sequence removal; 1 = also remove one-mutant query neighbors.")
    parser.add_argument("--min_query_rows", type=int, default=100)
    parser.add_argument("--max_rows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--affine_lambda", type=float, default=12.0)
    parser.add_argument("--residual_lambda", type=float, default=8.0)
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--min_k_for_cv", type=int, default=8)
    parser.add_argument("--bias_first_k", type=int, default=64)
    parser.add_argument("--cv_affine_penalty", type=float, default=0.03)
    parser.add_argument("--cv_ridge_penalty", type=float, default=0.08)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.summary:
        p = out_root / "train34C_v2_all_results.csv"
        if not p.exists():
            print(f"No existing results found: {p}")
            return
        all_results = pd.read_csv(p)
        surf, macro = summarize(all_results, out_root)
        if macro is not None and len(macro):
            print("\n===== Train34C-v2 best macro settings =====")
            print(macro.sort_values(["macro_R2", "macro_abs_residual"], ascending=[False, True]).head(20).round(6).to_string(index=False))
        return

    config = vars(args).copy()
    config["input_root"] = str(input_root)
    config["out_root"] = str(out_root)
    with open(out_root / "train34C_v2_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    surfaces = parse_csv_list(args.surfaces)
    requested_base_cols = parse_csv_list(args.base_pred_cols)
    all_parts = []

    for surface in surfaces:
        surface = surface.upper()
        print(f"\n===== Train34C-v2 strict anchor few-shot: {surface} =====")
        try:
            df_raw, pred_path = load_surface_predictions(input_root, surface)
        except Exception as exc:
            print(f"[WARN] skip {surface}: {exc}")
            continue

        base_cols = available_base_cols(df_raw, requested_base_cols)
        print(f"Loaded {len(df_raw):,} rows from {pred_path}")
        print("Base prediction columns:", ", ".join(base_cols))

        for base_col in base_cols:
            print(f"\n--- Surface {surface} | base_pred_col={base_col} ---")
            try:
                res = evaluate_one_surface_base(df_raw, surface, pred_path, base_col, args)
            except Exception as exc:
                print(f"[WARN] failed {surface} {base_col}: {exc}")
                continue

            surf_dir = out_root / f"LOSO_{surface}" / base_col
            surf_dir.mkdir(parents=True, exist_ok=True)
            res.to_csv(surf_dir / "anchor_fewshot_v2_results.csv", index=False)
            all_parts.append(res)

            if len(res):
                quick_rows = []
                for keys, sub in res.groupby(["K", "strategy", "method"]):
                    if not isinstance(keys, tuple):
                        keys = (keys,)
                    K, strategy, method = keys
                    quick_rows.append({
                        "K": K,
                        "strategy": strategy,
                        "method": method,
                        "R2": float(sub["R2"].mean()),
                        "RMSE": float(sub["RMSE"].mean()),
                        "Mean_Residual": float(sub["Mean_Residual"].mean()),
                        "N_anchor_seq": float(sub["N_anchor_seq"].mean()),
                    })
                quick = pd.DataFrame(quick_rows)
                if len(quick):
                    quick = quick.sort_values(["method", "strategy", "K"])
                    quick.to_csv(surf_dir / "anchor_fewshot_v2_quick_summary.csv", index=False)
                    print(quick.tail(12).round(5).to_string(index=False))

    if not all_parts:
        print("No Train34C-v2 results generated.")
        return

    all_results = pd.concat(all_parts, axis=0, ignore_index=True)
    surf, macro = summarize(all_results, out_root)

    print("\n===== Train34C-v2 best macro settings =====")
    if macro is not None and len(macro):
        print(macro.sort_values(["macro_R2", "macro_abs_residual"], ascending=[False, True]).head(30).round(6).to_string(index=False))
    else:
        print("No macro summary generated.")


if __name__ == "__main__":
    main()
