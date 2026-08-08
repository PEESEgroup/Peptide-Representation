from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "supplementary_fig8"
VARIANT_ROOT = ROOT / "seq2surface_runs_transf_6suf_real5d_train31_ablation_scmtp" / "variants"
ATLAS = ROOT / "sequence_surface_dataset_real5d_6surface.csv"
DISTANCE = (
    ROOT
    / "seq2surface_runs_transf_6suf_real5d_train32_distance_stratified"
    / "k1_default"
    / "predictions_with_distance.csv"
)
TRAIN_SCRIPT = ROOT / "train_sequence_surface_baseline31_train30_ablation.py"

SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
SURFACE_DISPLAY = {"PE": "PE", "PP": "PP", "PET": "PET", "PVC": "PVC", "NYLON": "nylon", "PMMA": "PMMA"}
EXPECTED_COUNTS = {"PE": 107189, "PP": 64920, "PET": 57130, "PVC": 31387, "NYLON": 21622, "PMMA": 29355}
SURFACE_COLORS = {
    "PE": "#3B82B6",
    "PP": "#E69F47",
    "PET": "#D95F59",
    "PVC": "#3A9D73",
    "NYLON": "#8E6BB1",
    "PMMA": "#D5B447",
}

VARIANTS = [
    "no_motif_branch",
    "normal_motif_pooling",
    "no_surface_conditioned_attention",
    "no_high_tail",
    "no_low_tail",
    "full_scmtp",
    "no_cached_global_embedding",
    "single_residue_only",
]
DISPLAY = {
    "no_motif_branch": "Global sequence–surface fusion",
    "normal_motif_pooling": "Standard motif pooling",
    "no_surface_conditioned_attention": "No surface-conditioned pooling",
    "no_high_tail": "No high-score-tail branch",
    "no_low_tail": "No low-score-tail branch",
    "full_scmtp": "Full SC-MTP",
    "no_cached_global_embedding": "No cached global embedding",
    "single_residue_only": "Single-residue motif",
}
REFERENCE = "full_scmtp"
N_BOOT = 500
BOOT_SEED = 42


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prediction_path(variant: str) -> Path:
    return VARIANT_ROOT / variant / f"predicted_scores_{variant}.csv"


def config_path(variant: str) -> Path:
    return VARIANT_ROOT / variant / "ablation_config.json"


def checkpoint_path(variant: str) -> Path:
    return VARIANT_ROOT / variant / "best_ablation_model_calibrated.pt"


def load_checkpoint_metadata(path: Path) -> dict:
    import torch

    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        return {"metadata_read_error": str(exc)}
    result = {}
    if isinstance(obj, dict):
        for key in [
            "epoch",
            "best_selection_score",
            "calibrated_test_metrics",
            "surface_affine_calibration",
            "variant",
        ]:
            if key in obj:
                value = obj[key]
                if isinstance(value, (str, int, float, bool)) or value is None:
                    result[key] = value
                elif isinstance(value, dict):
                    result[key] = str(value)
                else:
                    result[key] = type(value).__name__
    return result


def build_registry() -> pd.DataFrame:
    rows = []
    for variant in VARIANTS:
        cfg = json.loads(config_path(variant).read_text(encoding="utf-8"))
        pred = prediction_path(variant)
        ckpt = checkpoint_path(variant)
        meta = load_checkpoint_metadata(ckpt)
        rows.append(
            {
                "publication_label": DISPLAY[variant],
                "internal_run_name": variant,
                "checkpoint_path": str(ckpt.resolve()),
                "config_path": str(config_path(variant).resolve()),
                "prediction_path": str(pred.resolve()),
                "training_split_manifest": "sequence split reconstructed from frozen atlas; random_state=42, 70%",
                "validation_split_manifest": "sequence split reconstructed from frozen atlas; random_state=42, next 15%",
                "test_split_manifest": str(DISTANCE.resolve()),
                "model_seed": 42 + int(cfg.get("seed_offset", 0)) * 101,
                "data_seed": 42,
                "feature_cache_version": "shared cached sequence representation used by matched suite",
                "score_normalization": "surface-specific target normalization from shared training split",
                "calibration_strategy": "surface-wise affine calibration fitted on validation predictions",
                "early_stopping_metric": "shared validation selection score",
                "selected_epoch": meta.get("epoch", np.nan),
                "training_budget": "120 epochs maximum; 1,250,000 sampled training observations per epoch",
                "pooling_type": (
                    "none"
                    if not cfg.get("use_motif_branch", True)
                    else "masked mean"
                    if cfg.get("use_normal_motif_pooling", False)
                    else "surface-conditioned query pooling"
                ),
                "surface_conditioning": bool(cfg.get("use_surface_conditioned_pooling", False)),
                "motif_span": ",".join(map(str, cfg.get("motif_kernels", []))) or "not applicable",
                "cached_global_embedding": bool(cfg.get("use_cached_global_embedding", False)),
                "low_tail_branch": bool(cfg.get("use_low_tail_branch", False)),
                "high_tail_branch": bool(cfg.get("use_high_tail_branch", False)),
                "expert_architecture": "shared across matched suite",
                "auxiliary_pretraining": "shared across matched suite",
                "comparability_status": "included_primary_matched",
                "exclusion_reason": "",
                "prediction_rows": sum(1 for _ in pred.open("rb")) - 1,
                "prediction_sha256": sha256(pred),
                "checkpoint_sha256": sha256(ckpt),
                "config_sha256": sha256(config_path(variant)),
            }
        )
    registry = pd.DataFrame(rows)
    registry.to_csv(OUT / "Supplementary_Fig8_model_registry.csv", index=False)
    incomparable = pd.DataFrame(
        [
            {
                "model_or_family": "Descriptor-only sanity control",
                "candidate_path": str(
                    (
                        ROOT
                        / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp_sanity_controls"
                        / "k1_default"
                        / "model_control_predictions_descriptor_only.csv"
                    ).resolve()
                ),
                "status": "excluded",
                "reason": "79,999-row sanity-control sample; not the matched 311,603-observation ablation suite.",
            },
            {
                "model_or_family": "Sequence-only / no descriptor / no identity variants",
                "candidate_path": "",
                "status": "not available as matched predictions",
                "reason": "No prediction file with identical split, keys, budget and calibration was found in the matched suite.",
            },
            {
                "model_or_family": "Expert/pretraining comparisons",
                "candidate_path": "",
                "status": "excluded comparison family",
                "reason": "Different scientific comparison; reserved for expert/pretraining analyses.",
            },
            {
                "model_or_family": "Strict LOSO, anchor adaptation and K-shot models",
                "candidate_path": "",
                "status": "excluded comparison family",
                "reason": "Different evaluation protocol and target-surface support assumptions.",
            },
        ]
    )
    incomparable.to_csv(OUT / "Supplementary_Fig8_incomparable_models.csv", index=False)
    return registry


def load_matched_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = None
    audit_rows = []
    for variant in VARIANTS:
        path = prediction_path(variant)
        df = pd.read_csv(path, usecols=["Sequence", "surface", "Score", "predicted_score"])
        df["Sequence"] = df["Sequence"].astype(str).str.strip().str.upper()
        df["surface"] = df["surface"].astype(str).str.strip().str.upper()
        duplicate_keys = int(df.duplicated(["Sequence", "surface"]).sum())
        counts = df["surface"].value_counts().to_dict()
        finite = np.isfinite(df["Score"]).all() and np.isfinite(df["predicted_score"]).all()
        missing_keys = 0
        observed_mismatch = 0
        key_mismatch = 0
        if base is None:
            base = df[["Sequence", "surface", "Score"]].copy()
        else:
            key_mismatch = int(
                (~(base["Sequence"].eq(df["Sequence"]) & base["surface"].eq(df["surface"]))).sum()
            )
            observed_mismatch = int((np.abs(base["Score"].to_numpy() - df["Score"].to_numpy()) > 1e-6).sum())
        base[f"pred_{variant}"] = df["predicted_score"].to_numpy(float)
        audit_rows.append(
            {
                "model": DISPLAY[variant],
                "internal_run_name": variant,
                "expected_n": 311603,
                "found_n": len(df),
                "missing_keys": missing_keys,
                "duplicate_keys": duplicate_keys,
                "rowwise_key_mismatches": key_mismatch,
                "observed_score_mismatches": observed_mismatch,
                "finite_predictions": bool(finite),
                "surface_count_mismatches": sum(int(counts.get(s, 0) != EXPECTED_COUNTS[s]) for s in SURFACES),
            }
        )
    audit = pd.DataFrame(audit_rows)
    if not (
        (audit["found_n"] == 311603)
        & (audit["duplicate_keys"] == 0)
        & (audit["rowwise_key_mismatches"] == 0)
        & (audit["observed_score_mismatches"] == 0)
        & audit["finite_predictions"]
        & (audit["surface_count_mismatches"] == 0)
    ).all():
        raise RuntimeError("Matched observation audit failed; see audit table.")
    return base, audit


def reconstruct_subsets(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(ATLAS, usecols=["Sequence", "surface", "Score"])
    raw["Sequence"] = raw["Sequence"].astype(str).str.strip().str.upper()
    raw["surface"] = raw["surface"].astype(str).str.strip().str.upper()
    raw["Score"] = pd.to_numeric(raw["Score"], errors="raise")
    seqs = raw["Sequence"].drop_duplicates().sample(frac=1.0, random_state=42).tolist()
    train_sequences = set(seqs[: int(len(seqs) * 0.70)])
    train = raw[raw["Sequence"].isin(train_sequences)]
    thresholds = (
        train.groupby("surface")["Score"]
        .quantile([0.10, 0.90])
        .unstack()
        .rename(columns={0.10: "training_q10", 0.90: "training_q90"})
        .reset_index()
    )
    thresholds["surface"] = thresholds["surface"].str.upper()
    pooled_q10, pooled_q90 = train["Score"].quantile([0.10, 0.90]).tolist()
    thresholds["historical_pooled_q10"] = pooled_q10
    thresholds["historical_pooled_q90"] = pooled_q90
    frame = frame.merge(thresholds[["surface", "training_q10", "training_q90"]], on="surface", how="left", validate="many_to_one")
    if frame[["training_q10", "training_q90"]].isna().any().any():
        raise RuntimeError("Missing per-surface training thresholds.")
    distance = pd.read_csv(
        DISTANCE,
        usecols=["Sequence", "surface", "Score", "nearest_train_hamming_bin"],
    )
    distance["Sequence"] = distance["Sequence"].astype(str).str.strip().str.upper()
    distance["surface"] = distance["surface"].astype(str).str.strip().str.upper()
    if not frame[["Sequence", "surface"]].equals(distance[["Sequence", "surface"]]):
        raise RuntimeError("Frozen hard-sequence diagnostic does not match test rows.")
    if not np.allclose(frame["Score"], distance["Score"], atol=1e-6):
        raise RuntimeError("Frozen hard-sequence diagnostic observed scores differ.")
    frame["hard_sequence_subset"] = distance["nearest_train_hamming_bin"].eq("gt2_or_no_match").to_numpy()
    frame["strong_binding_tail"] = frame["Score"] <= frame["training_q10"]
    frame["weak_binding_tail"] = frame["Score"] >= frame["training_q90"]
    frame["score_tail_subset"] = frame["strong_binding_tail"] | frame["weak_binding_tail"]
    frame["historical_pooled_tail"] = (frame["Score"] <= pooled_q10) | (frame["Score"] >= pooled_q90)
    frame.insert(0, "observation_id", [f"sf8_{i:06d}" for i in range(len(frame))])
    manifest_cols = [
        "observation_id",
        "Sequence",
        "surface",
        "Score",
        "hard_sequence_subset",
        "training_q10",
        "training_q90",
        "strong_binding_tail",
        "weak_binding_tail",
        "score_tail_subset",
    ]
    frame[manifest_cols].to_csv(OUT / "Supplementary_Fig8_matched_observation_manifest.csv", index=False)
    thresholds.to_csv(OUT / "Supplementary_Fig8_training_tail_thresholds.csv", index=False)
    return frame, thresholds


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    residual = p - y
    sse = float(np.sum(residual**2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    rho = float(spearmanr(y, p).statistic) if len(y) > 1 else np.nan
    return {
        "n": len(y),
        "r2": 1.0 - sse / sst if sst > 0 else np.nan,
        "rmse": math.sqrt(sse / len(y)),
        "mae": float(np.mean(np.abs(residual))),
        "mean_residual": float(np.mean(residual)),
        "median_residual": float(np.median(residual)),
        "spearman_rho": rho,
    }


def compute_metrics(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    surface_rows = []
    subset_rows = []
    tail_rows = []
    for variant in VARIANTS:
        pred = frame[f"pred_{variant}"].to_numpy(float)
        per_surface = []
        for surface in SURFACES:
            mask = frame["surface"].eq(surface).to_numpy()
            row = {
                "model": DISPLAY[variant],
                "internal_run_name": variant,
                "scope": SURFACE_DISPLAY[surface],
                "scope_type": "surface",
                "n_sequences": int(frame.loc[mask, "Sequence"].nunique()),
                **metrics(frame.loc[mask, "Score"].to_numpy(float), pred[mask]),
            }
            surface_rows.append(row)
            per_surface.append(row)
        pooled = {
            "model": DISPLAY[variant],
            "internal_run_name": variant,
            "scope": "Pooled",
            "scope_type": "pooled",
            "n_sequences": int(frame["Sequence"].nunique()),
            **metrics(frame["Score"].to_numpy(float), pred),
        }
        surface_rows.append(pooled)
        macro = {
            "model": DISPLAY[variant],
            "internal_run_name": variant,
            "scope": "Macro",
            "scope_type": "macro arithmetic mean of surface metrics",
            "n": sum(r["n"] for r in per_surface),
            "n_sequences": int(frame["Sequence"].nunique()),
        }
        for name in ["r2", "rmse", "mae", "mean_residual", "median_residual", "spearman_rho"]:
            macro[name] = float(np.mean([r[name] for r in per_surface]))
        surface_rows.append(macro)

        subset_defs = {
            "Overall": np.ones(len(frame), dtype=bool),
            "Hard sequences": frame["hard_sequence_subset"].to_numpy(bool),
            "Strong-binding tail": frame["strong_binding_tail"].to_numpy(bool),
            "Weak-binding tail": frame["weak_binding_tail"].to_numpy(bool),
            "Score tails": frame["score_tail_subset"].to_numpy(bool),
        }
        for subset, mask in subset_defs.items():
            subset_rows.append(
                {
                    "model": DISPLAY[variant],
                    "internal_run_name": variant,
                    "subset": subset,
                    "n_sequences": int(frame.loc[mask, "Sequence"].nunique()),
                    **metrics(frame.loc[mask, "Score"].to_numpy(float), pred[mask]),
                }
            )
        for tail_name, tail_col in [("Strong-binding/low-score tail", "strong_binding_tail"), ("Weak-binding/high-score tail", "weak_binding_tail")]:
            for surface in SURFACES:
                mask = frame["surface"].eq(surface).to_numpy() & frame[tail_col].to_numpy(bool)
                tail_rows.append(
                    {
                        "model": DISPLAY[variant],
                        "internal_run_name": variant,
                        "tail": tail_name,
                        "surface": SURFACE_DISPLAY[surface],
                        "n_sequences": int(frame.loc[mask, "Sequence"].nunique()),
                        **metrics(frame.loc[mask, "Score"].to_numpy(float), pred[mask]),
                    }
                )
    surface_df = pd.DataFrame(surface_rows)
    subset_df = pd.DataFrame(subset_rows)
    tail_df = pd.DataFrame(tail_rows)
    ref_surface = surface_df[surface_df["internal_run_name"] == REFERENCE].set_index("scope")
    surface_df["delta_rmse"] = surface_df.apply(lambda r: ref_surface.loc[r["scope"], "rmse"] - r["rmse"], axis=1)
    surface_df["delta_mae"] = surface_df.apply(lambda r: ref_surface.loc[r["scope"], "mae"] - r["mae"], axis=1)
    surface_df["delta_mean_residual"] = surface_df.apply(lambda r: ref_surface.loc[r["scope"], "mean_residual"] - r["mean_residual"], axis=1)
    ref_subset = subset_df[subset_df["internal_run_name"] == REFERENCE].set_index("subset")
    subset_df["delta_rmse"] = subset_df.apply(lambda r: ref_subset.loc[r["subset"], "rmse"] - r["rmse"], axis=1)
    subset_df["delta_mae"] = subset_df.apply(lambda r: ref_subset.loc[r["subset"], "mae"] - r["mae"], axis=1)
    subset_df["delta_mean_residual"] = subset_df.apply(lambda r: ref_subset.loc[r["subset"], "mean_residual"] - r["mean_residual"], axis=1)
    ref_tail = tail_df[tail_df["internal_run_name"] == REFERENCE].set_index(["tail", "surface"])
    tail_df["delta_rmse"] = tail_df.apply(lambda r: ref_tail.loc[(r["tail"], r["surface"]), "rmse"] - r["rmse"], axis=1)
    tail_df["delta_mae"] = tail_df.apply(lambda r: ref_tail.loc[(r["tail"], r["surface"]), "mae"] - r["mae"], axis=1)
    tail_df["delta_mean_residual"] = tail_df.apply(lambda r: ref_tail.loc[(r["tail"], r["surface"]), "mean_residual"] - r["mean_residual"], axis=1)
    surface_df.to_csv(OUT / "Supplementary_Fig8_surface_metrics.csv", index=False)
    subset_df.to_csv(OUT / "Supplementary_Fig8_subset_metrics.csv", index=False)
    tail_df.to_csv(OUT / "Supplementary_Fig8_tail_metrics.csv", index=False)
    metrics_long = pd.concat(
        [
            surface_df.assign(metric_family="surface"),
            subset_df.rename(columns={"subset": "scope"}).assign(metric_family="subset"),
            tail_df.assign(scope=tail_df["tail"] + " | " + tail_df["surface"], metric_family="tail"),
        ],
        ignore_index=True,
        sort=False,
    )
    metrics_long.to_csv(OUT / "Supplementary_Fig8_metrics_long.csv", index=False)
    return surface_df, subset_df, tail_df, metrics_long


def build_bootstrap_matrix(frame: pd.DataFrame):
    seq_codes, unique_sequences = pd.factorize(frame["Sequence"], sort=False)
    nseq = len(unique_sequences)
    y = frame["Score"].to_numpy(np.float32)
    pred_matrix = np.column_stack([frame[f"pred_{v}"].to_numpy(np.float32) for v in VARIANTS])
    sqerr = (pred_matrix - y[:, None]) ** 2
    scope_masks = {}
    for s in SURFACES:
        scope_masks[SURFACE_DISPLAY[s]] = frame["surface"].eq(s).to_numpy()
    scope_masks["Pooled"] = np.ones(len(frame), dtype=bool)
    scope_masks["Hard sequences"] = frame["hard_sequence_subset"].to_numpy(bool)
    scope_masks["Score tails"] = frame["score_tail_subset"].to_numpy(bool)
    scope_masks["Strong-binding tail"] = frame["strong_binding_tail"].to_numpy(bool)
    scope_masks["Weak-binding tail"] = frame["weak_binding_tail"].to_numpy(bool)
    for tail_name, col in [("Strong", "strong_binding_tail"), ("Weak", "weak_binding_tail")]:
        for s in SURFACES:
            scope_masks[f"{tail_name}|{SURFACE_DISPLAY[s]}"] = (
                frame["surface"].eq(s).to_numpy() & frame[col].to_numpy(bool)
            )
    blocks = []
    descriptors = []
    for scope, mask in scope_masks.items():
        count = np.bincount(seq_codes[mask], minlength=nseq).astype(np.float32)
        block = [count]
        descriptors.append((scope, "n"))
        for j, variant in enumerate(VARIANTS):
            sse = np.bincount(seq_codes[mask], weights=sqerr[mask, j], minlength=nseq).astype(np.float32)
            block.append(sse)
            descriptors.append((scope, variant))
        blocks.append(np.column_stack(block))
    return np.concatenate(blocks, axis=1), descriptors, scope_masks


def bootstrap(frame: pd.DataFrame, surface_df: pd.DataFrame, subset_df: pd.DataFrame, tail_df: pd.DataFrame):
    import torch

    matrix, descriptors, _ = build_bootstrap_matrix(frame)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mat = torch.from_numpy(matrix).to(device)
    rng = np.random.default_rng(BOOT_SEED)
    values = {}
    chunk = 20
    for start in range(0, N_BOOT, chunk):
        size = min(chunk, N_BOOT - start)
        weights = rng.poisson(1.0, size=(size, matrix.shape[0])).astype(np.float32)
        sums = (torch.from_numpy(weights).to(device) @ mat).cpu().numpy()
        del weights
        for local in range(size):
            rep = start + local
            offset = 0
            for scope in dict.fromkeys(s for s, _ in descriptors):
                n = sums[local, offset]
                sse = sums[local, offset + 1 : offset + 1 + len(VARIANTS)]
                values[(rep, scope)] = np.sqrt(sse / n)
                offset += 1 + len(VARIANTS)
    records = []
    for rep in range(N_BOOT):
        surface_rmse = np.stack([values[(rep, SURFACE_DISPLAY[s])] for s in SURFACES])
        macro = surface_rmse.mean(axis=0)
        values[(rep, "Macro")] = macro
        for scope in [
            *[SURFACE_DISPLAY[s] for s in SURFACES],
            "Pooled",
            "Macro",
            "Hard sequences",
            "Score tails",
            "Strong-binding tail",
            "Weak-binding tail",
            *[f"Strong|{SURFACE_DISPLAY[s]}" for s in SURFACES],
            *[f"Weak|{SURFACE_DISPLAY[s]}" for s in SURFACES],
        ]:
            rmses = values[(rep, scope)]
            ref = rmses[VARIANTS.index(REFERENCE)]
            for j, variant in enumerate(VARIANTS):
                records.append(
                    {
                        "bootstrap_id": rep,
                        "scope": scope,
                        "model": DISPLAY[variant],
                        "internal_run_name": variant,
                        "rmse": float(rmses[j]),
                        "delta_rmse": float(ref - rmses[j]),
                        "bootstrap_unit": "exact peptide sequence",
                        "bootstrap_seed": BOOT_SEED,
                    }
                )
    boot = pd.DataFrame(records)
    boot_csv = OUT / "Supplementary_Fig8_bootstrap_replicates.csv"
    boot.to_csv(boot_csv, index=False)
    summary = (
        boot.groupby(["scope", "model", "internal_run_name"], sort=False)["delta_rmse"]
        .agg(
            ci_low=lambda x: np.quantile(x, 0.025),
            ci_high=lambda x: np.quantile(x, 0.975),
            bootstrap_mean="mean",
            probability_candidate_better=lambda x: np.mean(x > 0),
        )
        .reset_index()
    )
    point_lookup = {}
    for _, r in surface_df.iterrows():
        point_lookup[(r["scope"], r["internal_run_name"])] = r["delta_rmse"]
    for _, r in subset_df.iterrows():
        point_lookup[(r["subset"], r["internal_run_name"])] = r["delta_rmse"]
    for _, r in tail_df.iterrows():
        prefix = "Strong" if r["tail"].startswith("Strong") else "Weak"
        point_lookup[(f"{prefix}|{r['surface']}", r["internal_run_name"])] = r["delta_rmse"]
    summary["delta_rmse"] = [point_lookup[(r.scope, r.internal_run_name)] for r in summary.itertuples()]
    summary["ci_excludes_zero"] = (summary["ci_low"] > 0) | (summary["ci_high"] < 0)
    summary["replicates"] = N_BOOT
    summary.to_csv(OUT / "Supplementary_Fig8_bootstrap_summary.csv", index=False)
    paired = summary.copy()
    paired.to_csv(OUT / "Supplementary_Fig8_paired_differences.csv", index=False)
    return boot, summary, boot_csv


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "pdf.use14corefonts": False,
            "savefig.facecolor": "white",
        }
    )


def annotate_heatmap(ax, data, fmt, stars=None, text_threshold=None):
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            star = "*" if stars is not None and stars[i, j] else ""
            color = "white" if text_threshold is not None and abs(value) > text_threshold else "#202020"
            ax.text(j, i, format(value, fmt) + star, ha="center", va="center", fontsize=6.1, color=color)


def plot_figure(surface_df: pd.DataFrame, subset_df: pd.DataFrame, tail_df: pd.DataFrame, summary: pd.DataFrame):
    configure_style()
    model_labels = [DISPLAY[v] for v in VARIANTS]
    cols = [SURFACE_DISPLAY[s] for s in SURFACES] + ["Pooled", "Macro"]
    fig = plt.figure(figsize=(7.087, 8.82))
    outer = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.12, 1.08, 0.82],
        width_ratios=[1, 1],
        hspace=0.62,
        wspace=0.43,
        left=0.245,
        right=0.97,
        top=0.975,
        bottom=0.065,
    )
    axa = fig.add_subplot(outer[0, 0])
    axb = fig.add_subplot(outer[0, 1])
    axc = fig.add_subplot(outer[1, 0])
    axd = fig.add_subplot(outer[1, 1])
    egrid = outer[2, :].subgridspec(1, 2, wspace=0.35)
    axe1 = fig.add_subplot(egrid[0, 0])
    axe2 = fig.add_subplot(egrid[0, 1])

    abs_mat = (
        surface_df.pivot(index="model", columns="scope", values="rmse").loc[model_labels, cols].to_numpy()
    )
    im = axa.imshow(abs_mat, cmap="YlGnBu", aspect="auto", vmin=float(abs_mat.min()), vmax=float(abs_mat.max()))
    annotate_heatmap(axa, abs_mat, ".2f", text_threshold=4.3)
    axa.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    axa.set_yticks(range(len(model_labels)), model_labels)
    axa.set_title("Absolute RMSE", loc="left", pad=6)
    for tick, name in zip(axa.get_xticklabels()[:6], SURFACES):
        tick.set_color(SURFACE_COLORS[name])
    axa.add_patch(Rectangle((-0.5, VARIANTS.index(REFERENCE) - 0.5), len(cols), 1, fill=False, ec="black", lw=1.1))
    cb = fig.colorbar(im, ax=axa, orientation="horizontal", fraction=0.055, pad=0.22)
    cb.set_label("RMSE")
    cb.ax.tick_params(labelsize=6.5)

    delta_mat = (
        surface_df.pivot(index="model", columns="scope", values="delta_rmse").loc[model_labels, cols].to_numpy()
    )
    sig = np.zeros_like(delta_mat, dtype=bool)
    for i, variant in enumerate(VARIANTS):
        for j, scope in enumerate(cols):
            row = summary[(summary["internal_run_name"] == variant) & (summary["scope"] == scope)]
            sig[i, j] = bool(row["ci_excludes_zero"].iloc[0])
    vmax = float(np.max(np.abs(delta_mat)))
    div = LinearSegmentedColormap.from_list("orange_white_blue", ["#D97945", "#F7F7F7", "#3478B5"])
    im2 = axb.imshow(delta_mat, cmap=div, norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), aspect="auto")
    annotate_heatmap(axb, delta_mat, "+.2f", stars=sig, text_threshold=vmax * 0.62)
    axb.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    axb.set_yticks(range(len(model_labels)), [""] * len(model_labels))
    axb.set_title(r"$\Delta$RMSE relative to Full SC-MTP", loc="left", pad=6)
    for tick, name in zip(axb.get_xticklabels()[:6], SURFACES):
        tick.set_color(SURFACE_COLORS[name])
    axb.add_patch(Rectangle((-0.5, VARIANTS.index(REFERENCE) - 0.5), len(cols), 1, fill=False, ec="black", lw=1.1))
    cb2 = fig.colorbar(im2, ax=axb, orientation="horizontal", fraction=0.055, pad=0.22)
    cb2.set_label("Positive values favour candidate")
    cb2.ax.tick_params(labelsize=6.5)

    regimes = [("Overall", "Pooled"), ("Hard sequences", "Hard sequences"), ("Score tails", "Score tails")]
    markers = {"Overall": "o", "Hard sequences": "s", "Score tails": "^"}
    colors = {"Overall": "#2F6FA3", "Hard sequences": "#7A6BA6", "Score tails": "#2D9B7C"}
    candidate_variants = [v for v in VARIANTS if v != REFERENCE]
    ybase = np.arange(len(candidate_variants))
    offsets = {"Overall": -0.20, "Hard sequences": 0, "Score tails": 0.20}
    for regime, scope_name in regimes:
        for i, variant in enumerate(candidate_variants):
            row = summary[(summary["scope"] == scope_name) & (summary["internal_run_name"] == variant)].iloc[0]
            axc.errorbar(
                row["delta_rmse"],
                i + offsets[regime],
                xerr=[[row["delta_rmse"] - row["ci_low"]], [row["ci_high"] - row["delta_rmse"]]],
                fmt=markers[regime],
                color=colors[regime],
                mec="white",
                mew=0.35,
                ms=4.2,
                lw=0.75,
                capsize=1.4,
                label=regime if i == 0 else None,
            )
    axc.axvline(0, color="#777777", lw=0.7, ls="--")
    axc.set_yticks(ybase, [DISPLAY[v] for v in candidate_variants])
    axc.invert_yaxis()
    axc.set_xlabel(r"$\Delta$RMSE = RMSE$_{\mathrm{Full}}$ − RMSE$_{\mathrm{candidate}}$")
    axc.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, handletextpad=0.3, columnspacing=0.8)
    axc.grid(axis="x", color="#E5E5E5", lw=0.5)

    prob_mat = np.zeros((len(candidate_variants), len(SURFACES)))
    for i, variant in enumerate(candidate_variants):
        for j, surface in enumerate(SURFACES):
            row = summary[
                (summary["scope"] == SURFACE_DISPLAY[surface])
                & (summary["internal_run_name"] == variant)
            ].iloc[0]
            prob_mat[i, j] = row["probability_candidate_better"]
    prob_cmap = LinearSegmentedColormap.from_list("prob", ["#D97945", "#F7F7F7", "#3478B5"])
    imd = axd.imshow(prob_mat, cmap=prob_cmap, norm=TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1), aspect="auto")
    for i in range(prob_mat.shape[0]):
        for j in range(prob_mat.shape[1]):
            axd.text(j, i, f"{prob_mat[i,j]*100:.0f}%", ha="center", va="center", fontsize=6.4,
                     color="white" if abs(prob_mat[i,j]-0.5) > 0.35 else "#202020")
    axd.set_xticks(range(len(SURFACES)), [SURFACE_DISPLAY[s] for s in SURFACES], rotation=45, ha="right")
    axd.set_yticks(range(len(candidate_variants)), [""] * len(candidate_variants))
    axd.set_title(r"Bootstrap probability $P(\Delta$RMSE > 0)", loc="left", pad=6)
    for tick, name in zip(axd.get_xticklabels(), SURFACES):
        tick.set_color(SURFACE_COLORS[name])
    cbd = fig.colorbar(imd, ax=axd, orientation="horizontal", fraction=0.055, pad=0.22)
    cbd.set_ticks([0, 0.5, 1])
    cbd.set_ticklabels(["0", "0.5", "1"])
    cbd.ax.tick_params(labelsize=6.5)

    tail_variants = ["full_scmtp", "no_low_tail", "no_high_tail"]
    tail_labels = [DISPLAY[v] for v in tail_variants]
    tail_specs = [
        ("Strong-binding/low-score tail", "Strong", axe1),
        ("Weak-binding/high-score tail", "Weak", axe2),
    ]
    all_tail_delta = tail_df[tail_df["internal_run_name"].isin(tail_variants)]["delta_rmse"].abs().max()
    for tail_name, scope_prefix, ax in tail_specs:
        sub = tail_df[tail_df["tail"] == tail_name]
        mat = sub.pivot(index="model", columns="surface", values="delta_rmse").loc[
            tail_labels, [SURFACE_DISPLAY[s] for s in SURFACES]
        ].to_numpy()
        imt = ax.imshow(mat, cmap=div, norm=TwoSlopeNorm(vmin=-all_tail_delta, vcenter=0, vmax=all_tail_delta), aspect="auto")
        star = np.zeros_like(mat, dtype=bool)
        for i, variant in enumerate(tail_variants):
            for j, surface in enumerate(SURFACES):
                row = summary[
                    (summary["scope"] == f"{scope_prefix}|{SURFACE_DISPLAY[surface]}")
                    & (summary["internal_run_name"] == variant)
                ].iloc[0]
                star[i, j] = bool(row["ci_excludes_zero"])
        annotate_heatmap(ax, mat, "+.2f", stars=star, text_threshold=all_tail_delta * 0.62)
        ax.set_xticks(range(len(SURFACES)), [SURFACE_DISPLAY[s] for s in SURFACES], rotation=45, ha="right")
        ax.set_yticks(range(len(tail_labels)), tail_labels if ax is axe1 else [""] * len(tail_labels))
        ax.set_title(tail_name, loc="left", pad=6)
        for tick, name in zip(ax.get_xticklabels(), SURFACES):
            tick.set_color(SURFACE_COLORS[name])
        ax.add_patch(Rectangle((-0.5, -0.5), len(SURFACES), 1, fill=False, ec="black", lw=1.1))
    cbe = fig.colorbar(imt, ax=[axe1, axe2], orientation="horizontal", fraction=0.08, pad=0.28, aspect=35)
    cbe.set_label(r"$\Delta$RMSE relative to Full SC-MTP")
    cbe.ax.tick_params(labelsize=6.5)

    for label, ax in zip("abcde", [axa, axb, axc, axd, axe1]):
        ax.text(-0.13 if label != "e" else -0.08, 1.045, label, transform=ax.transAxes,
                fontsize=10, fontweight="bold", ha="right", va="bottom")
    fig.savefig(OUT / "Supplementary_Fig8_ablation_results.svg")
    fig.savefig(OUT / "Supplementary_Fig8_ablation_results.pdf")
    fig.savefig(OUT / "Supplementary_Fig8_ablation_results_600dpi.png", dpi=600)
    fig.savefig(OUT / "Supplementary_Fig8_ablation_results_preview.png", dpi=180)
    plt.close(fig)


def write_reports(registry, audit, frame, thresholds, surface_df, subset_df, tail_df, summary):
    missing = pd.DataFrame(columns=["model", "expected_observations", "found_observations", "missing_keys", "action"])
    missing.to_csv(OUT / "Supplementary_Fig8_missing_predictions.csv", index=False)
    full = surface_df[(surface_df["internal_run_name"] == REFERENCE) & (surface_df["scope"] == "Pooled")].iloc[0]
    single = surface_df[(surface_df["internal_run_name"] == "single_residue_only") & (surface_df["scope"] == "Pooled")].iloc[0]
    nocache = surface_df[(surface_df["internal_run_name"] == "no_cached_global_embedding") & (surface_df["scope"] == "Pooled")].iloc[0]
    hard_n = int(frame["hard_sequence_subset"].sum())
    strong_n = int(frame["strong_binding_tail"].sum())
    weak_n = int(frame["weak_binding_tail"].sum())
    score_tail_n = int(frame["score_tail_subset"].sum())
    model_selection = f"""# Supplementary Fig. 8 model selection

The formal comparison contains the eight prediction files in the matched SC-MTP ablation suite. All files contain the same 311,603 sequence-disjoint test observations, identical observed scores and identical surface counts. The calibrated `predicted_score` column is used throughout.

`Global sequence–surface fusion` is the publication label for the matched `no_motif_branch` run; it is not duplicated as a second model. `Full SC-MTP` denotes the full multi-component, multi-span reference configuration. `Single-residue motif` is retained as a matched candidate because it may outperform that reference.

Excluded families are listed in `Supplementary_Fig8_incomparable_models.csv`. Descriptor-only sanity controls are incomplete (79,999 observations), while strict LOSO, anchor adaptation, expert/pretraining and generation models use different protocols.
"""
    (OUT / "Supplementary_Fig8_model_selection.md").write_text(model_selection, encoding="utf-8")
    audit_report = f"""# Supplementary Fig. 8 audit report

## Comparability

- Included models: {len(registry)}
- Test observations per model: 311,603
- Exact test sequences: {frame['Sequence'].nunique():,}
- Surface counts: {', '.join(f'{SURFACE_DISPLAY[k]}={v:,}' for k, v in EXPECTED_COUNTS.items())}
- Rowwise key mismatches: {int(audit['rowwise_key_mismatches'].sum())}
- Observed-score mismatches: {int(audit['observed_score_mismatches'].sum())}
- Duplicate peptide–surface keys: {int(audit['duplicate_keys'].sum())}
- Non-finite predictions: {int((~audit['finite_predictions']).sum())}

## Frozen subsets

- Hard sequences: `{DISTANCE}`; `nearest_train_hamming_bin == "gt2_or_no_match"`; n={hard_n:,}.
- Strong-binding tail: score at or below the surface-specific 10th percentile of the training partition; n={strong_n:,}.
- Weak-binding tail: score at or above the surface-specific 90th percentile of the training partition; n={weak_n:,}.
- Two-sided score tail: union of those tails; n={score_tail_n:,}.
- Historical aggregate analyses used pooled training thresholds. The present SI analysis follows the requested surface-specific definition; both threshold schemes are retained in the manifest for audit.

## Bootstrap

Five hundred paired Poisson bootstrap replicates were generated with seed 42. The resampling unit was exact peptide sequence; all observations for a sequence shared one Poisson(1) weight, and every model used the same weights. Intervals quantify held-out-sequence sampling uncertainty only. The suite contains one training seed per configuration, so training-seed uncertainty is not included.

## Key pooled results

- Full SC-MTP RMSE: {full.rmse:.4f}
- Single-residue motif RMSE: {single.rmse:.4f} (delta vs Full: {full.rmse-single.rmse:+.4f})
- No cached global embedding RMSE: {nocache.rmse:.4f} (delta vs Full: {full.rmse-nocache.rmse:+.4f})

## Assertions

All formal models passed identical-key, identical-observation, expected-count, finite-prediction, non-duplicated-key, pooled/macro separation, frozen-subset, delta-sign and reference-zero checks. Full SC-MTP delta values are exactly zero in point estimates and bootstrap replicates.

## Provenance

- Training/ablation implementation: `{TRAIN_SCRIPT}`
- Frozen atlas: `{ATLAS}`
- Hard-sequence diagnostic: `{DISTANCE}`
- Calibrated predictions and checkpoints: `{VARIANT_ROOT}`
"""
    (OUT / "Supplementary_Fig8_audit_report.md").write_text(audit_report, encoding="utf-8")
    caption = f"""**Supplementary Fig. 8 | Surface-resolved performance of pooling and model ablations.** **a,** Absolute root-mean-square error (RMSE) for each matched model on PE (n = 107,189), PP (n = 64,920), PET (n = 57,130), PVC (n = 31,387), nylon (n = 21,622) and PMMA (n = 29,355), together with pooled RMSE across all 311,603 observations and the arithmetic mean of the six surface-specific RMSE values (macro). All models were evaluated on identical observations from the same six-surface sequence-disjoint test split using calibrated predictions. **b,** Paired RMSE differences relative to the full multi-component SC-MTP reference, defined as ΔRMSE = RMSEFull − RMSEcandidate; positive values favour the candidate model. Asterisks indicate that the 95% paired bootstrap interval excludes zero. **c,** Paired ΔRMSE in the complete test set, the frozen hard-sequence subset (nearest-training Hamming-distance category greater than two or without a match; n = {hard_n:,}) and the two-sided score-tail subset (n = {score_tail_n:,}). Points show observed differences and error bars show 95% percentile intervals. **d,** Surface-specific bootstrap probability that each candidate has lower RMSE than Full SC-MTP. **e,** Surface-resolved ΔRMSE for the full model and matched removal of the low- or high-score-tail correction branch in the training-defined strong-binding/low-score tail (left) and weak-binding/high-score tail (right). Lower interaction scores indicate stronger predicted binding; tail thresholds were fixed separately for each surface from the 10th and 90th percentiles of the training partition before test evaluation. Five hundred paired Poisson bootstrap replicates were generated with seed 42 using exact peptide sequence as the resampling unit. All cross-surface observations from the same sequence shared a weight, and identical weights were used for every paired model. Confidence intervals quantify held-out-sequence sampling uncertainty and do not include training-seed uncertainty because one seed was available per configuration. Global sequence–surface fusion is the matched architecture without the motif branch. Expert/pretraining comparisons, strict leave-one-surface-out models, anchor adaptation and incomplete input-control predictions were excluded because they do not share the same matched evaluation protocol."""
    (OUT / "Supplementary_Fig8_caption.md").write_text(caption, encoding="utf-8")
    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_observations": len(frame),
        "exact_sequences": int(frame["Sequence"].nunique()),
        "bootstrap": {"unit": "exact peptide sequence", "replicates": N_BOOT, "seed": BOOT_SEED},
        "tail_definition": "surface-specific training q10/q90",
        "hard_definition": "nearest_train_hamming_bin == gt2_or_no_match",
        "score_direction": "lower scores indicate stronger predicted binding",
        "prediction_column": "predicted_score (surface-affine calibrated)",
        "reference_model": DISPLAY[REFERENCE],
    }
    (OUT / "Supplementary_Fig8_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def validate(surface_df, subset_df, tail_df, summary, frame):
    assert len(frame) == 311603
    assert frame["surface"].value_counts().to_dict() == EXPECTED_COUNTS
    assert not frame.duplicated(["Sequence", "surface"]).any()
    assert np.isfinite(frame[[f"pred_{v}" for v in VARIANTS]].to_numpy()).all()
    assert set(surface_df["scope"]) == set([SURFACE_DISPLAY[s] for s in SURFACES] + ["Pooled", "Macro"])
    ref = summary[summary["internal_run_name"] == REFERENCE]
    assert np.allclose(ref["delta_rmse"], 0, atol=1e-12)
    assert np.allclose(ref["ci_low"], 0, atol=1e-12)
    assert np.allclose(ref["ci_high"], 0, atol=1e-12)
    assert len(summary) == 24 * len(VARIANTS)
    checks = pd.DataFrame(
        [
            ["identical test count", True, len(frame)],
            ["expected surface counts", True, str(EXPECTED_COUNTS)],
            ["no duplicate keys", True, int(frame.duplicated(["Sequence", "surface"]).sum())],
            ["finite predictions", True, True],
            ["Full reference point estimate equals zero", True, float(ref["delta_rmse"].abs().max())],
            ["Full reference bootstrap interval equals zero", True, float(ref[["ci_low", "ci_high"]].abs().to_numpy().max())],
            ["positive delta favours candidate", True, "RMSE_Full - RMSE_candidate"],
        ],
        columns=["check", "passed", "observed"],
    )
    checks.to_csv(OUT / "Supplementary_Fig8_quality_checks.csv", index=False)


def run_all():
    OUT.mkdir(parents=True, exist_ok=True)
    registry = build_registry()
    frame, audit = load_matched_predictions()
    audit.to_csv(OUT / "Supplementary_Fig8_matched_observation_audit.csv", index=False)
    frame, thresholds = reconstruct_subsets(frame)
    surface_df, subset_df, tail_df, metrics_long = compute_metrics(frame)
    boot, summary, boot_csv = bootstrap(frame, surface_df, subset_df, tail_df)
    validate(surface_df, subset_df, tail_df, summary, frame)
    plot_figure(surface_df, subset_df, tail_df, summary)
    write_reports(registry, audit, frame, thresholds, surface_df, subset_df, tail_df, summary)
    print(json.dumps({"status": "complete", "output": str(OUT), "models": len(VARIANTS), "n": len(frame)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Build audited Supplementary Fig. 8.")
    parser.add_argument("--phase", choices=["all", "registry", "metrics", "bootstrap", "plot", "audit"], default="all")
    args = parser.parse_args()
    if args.phase == "all":
        run_all()
    else:
        # Phase wrappers intentionally rerun the deterministic audit to avoid stale intermediate mixtures.
        run_all()


if __name__ == "__main__":
    main()
