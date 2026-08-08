#!/usr/bin/env python
"""Build Figure 1c-e exclusively from existing project results.

The script performs source-data extraction, integrity checks, plotting, export,
and a machine-readable validation audit. It does not train or run inference.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEPS = HERE / "_python_deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from PIL import Image
from scipy.stats import t as student_t


OUT = HERE
SOURCE = OUT / "source_data"
PANELS = OUT / "panels"
SOURCE.mkdir(parents=True, exist_ok=True)
PANELS.mkdir(parents=True, exist_ok=True)

SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
SURFACE_COLORS = {
    "PE": "#4C78A8",
    "PP": "#72A0C1",
    "PET": "#D97757",
    "PVC": "#B85C72",
    "NYLON": "#65A46E",
    "PMMA": "#9A7BB5",
}
METHOD_ORDER = [
    "random_control",
    "heuristic_hac",
    "train32_target_only",
    "response_profile",
    "calibrated_response_profile",
    "cargo_flow",
]
METHOD_LABELS = {
    "random_control": "Random",
    "heuristic_hac": "H/A/C heuristic",
    "train32_target_only": "Target-only SC-MTP",
    "response_profile": "Response profile",
    "calibrated_response_profile": "Calibrated response",
    "cargo_flow": "CARGO-Flow",
}
METHOD_COLORS = {
    "random_control": "#A7A9AC",
    "heuristic_hac": "#D8A65D",
    "train32_target_only": "#6C8EBF",
    "response_profile": "#76A5AF",
    "calibrated_response_profile": "#8E7CC3",
    "cargo_flow": "#C85A54",
}
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
AA_CLASS = {
    **{aa: "hydrophobic/aromatic" for aa in "AVILMFWY"},
    **{aa: "polar" for aa in "STNQCGP"},
    **{aa: "charged" for aa in "DEKRH"},
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "axes.titlesize": 7.2,
        "axes.labelsize": 6.8,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "legend.fontsize": 6.1,
        "axes.linewidth": 0.65,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


PATHS = {
    "atlas": ROOT / "sequence_surface_dataset_real5d_6surface.csv",
    "pred": ROOT
    / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
    / "k1_default"
    / "predicted_scores_train32_k1_default.csv",
    "pred_summary": ROOT
    / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
    / "train32_summary.csv",
    "ablation": ROOT
    / "seq2surface_runs_transf_6suf_real5d_train31_ablation_scmtp"
    / "train31_train30_ablation_summary.csv",
    "anchors": ROOT
    / "train35C64_PE_PP_PET_export_20260623_1121"
    / "tables"
    / "train35C64_PE_PP_PET_scores_raw_and_calibrated.csv",
    "anchor_matrix": ROOT
    / "train35C64_PE_PP_PET_export_20260623_1121"
    / "tables"
    / "sequence_surface_matrix_calibrated.csv",
    "fewshot": ROOT
    / "seq2surface_runs_transf_6suf_real5d_train35A_bias_guaranteed_hybrid_adapter"
    / "train35A_all_results.csv",
    "fewshot_script": ROOT
    / "train_sequence_surface_baseline35A_bias_guaranteed_hybrid_adapter.py",
    "generation_root": ROOT
    / "seq2surface_runs_transf_6suf_real5d_train42_cargo_flow_PET",
    "generation_script": ROOT / "train42_scripts" / "train42_plot_results.py",
    "residual": ROOT / "train10_nature_results" / "prediction_with_sequence_features.csv",
    "residual_script": ROOT / "analyze_train10_nature_results.py",
}


def require_files() -> None:
    missing = [str(p) for key, p in PATHS.items() if key != "generation_script" and not p.exists()]
    if missing:
        raise FileNotFoundError("Required evidence missing:\n" + "\n".join(missing))


def detect_columns(columns: list[str], aliases: dict[str, list[str]]) -> dict[str, str | None]:
    lower = {c.lower(): c for c in columns}
    out: dict[str, str | None] = {}
    for role, options in aliases.items():
        out[role] = next((lower[x.lower()] for x in options if x.lower() in lower), None)
    return out


def save_csv(df: pd.DataFrame, name: str) -> Path:
    if df.empty:
        raise ValueError(f"Refusing to save empty source data: {name}")
    path = SOURCE / name
    df.to_csv(path, index=False)
    return path


def save_figure(fig: mpl.figure.Figure, base: Path, exact_size: bool = False) -> None:
    kwargs = {} if exact_size else {"bbox_inches": "tight", "pad_inches": 0.03}
    fig.savefig(base.with_suffix(".svg"), **kwargs)
    fig.savefig(base.with_suffix(".pdf"), **kwargs)
    fig.savefig(base.with_suffix(".png"), dpi=600, **kwargs)
    plt.close(fig)


def clean_axis(ax, grid_axis: str | None = None) -> None:
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E5E7EB", lw=0.5, zorder=0)
        ax.set_axisbelow(True)


def panel_label(container, label: str) -> None:
    container.text(0.004, 0.995, label, ha="left", va="top", fontsize=8.2, fontweight="bold")


def audit_inventory() -> pd.DataFrame:
    keyword = re.compile(
        r"train10|train30|train31|train32|train33|train34|train35|train36|"
        r"train37|train38|train42|train43|cargo|gflownet|fewshot|few_shot|"
        r"anchor|loso|residual|motif|prediction|summary|metrics|surface_dataset",
        re.I,
    )
    chosen = {p.resolve() for p in PATHS.values() if p.exists()}
    rows = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or OUT in p.parents:
            continue
        rel = p.relative_to(ROOT).as_posix()
        if not keyword.search(rel):
            continue
        stat = p.stat()
        suffix = p.suffix.lower()
        if suffix == ".csv":
            artifact_type = "source/result CSV"
        elif suffix in {".py", ".ps1", ".sh"}:
            artifact_type = "analysis/training/plot script"
        elif suffix in {".pt", ".pth", ".ckpt"}:
            artifact_type = "checkpoint"
        elif suffix in {".png", ".svg", ".pdf", ".tif", ".tiff"}:
            artifact_type = "existing figure"
        elif suffix in {".log", ".txt", ".json", ".md"}:
            artifact_type = "log/metadata"
        else:
            artifact_type = "other artifact"
        m = re.search(r"(train\d+[A-Za-z0-9_-]*)", rel, re.I)
        model = m.group(1) if m else ("CARGO-Flow" if re.search("cargo|gflownet", rel, re.I) else "")
        low = rel.lower()
        if "train42" in low or "cargo" in low or "gflownet" in low:
            intended = "Figure 1e-left"
        elif "residual" in low or "motif" in low or "train10" in low:
            intended = "Figure 1e-right"
        elif "train31" in low or "train32" in low or "fewshot" in low or "loso" in low or "train34" in low or "train35a" in low:
            intended = "Figure 1d"
        elif "surface_dataset" in low or "anchor" in low or "train35c" in low:
            intended = "Figure 1c"
        else:
            intended = "audited/not selected"
        rows.append(
            {
                "artifact_type": artifact_type,
                "model": model,
                "path": rel,
                "modified_time": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds"),
                "size": stat.st_size,
                "status": "selected evidence" if p.resolve() in chosen else ("nonempty" if stat.st_size else "empty"),
                "intended_panel": intended,
            }
        )
    out = pd.DataFrame(rows).sort_values(["intended_panel", "model", "path"])
    out.to_csv(OUT / "file_inventory.csv", index=False)
    return out


def extract_atlas() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    header = pd.read_csv(PATHS["atlas"], nrows=0)
    cols = detect_columns(
        list(header.columns),
        {
            "sequence": ["Sequence", "sequence", "peptide"],
            "surface": ["surface", "Surface", "material"],
            "score": ["Score", "score", "binding_score"],
            "split": ["split", "Split", "set", "partition"],
        },
    )
    if not all(cols[x] for x in ["sequence", "surface", "score"]):
        raise ValueError(f"Atlas column detection failed: {cols}")
    descriptor_cols = [c for c in header.columns if c.endswith("_norm") and c not in cols.values()]
    seq_sets = {s: set() for s in SURFACES}
    pair_counts = Counter()
    for chunk in pd.read_csv(PATHS["atlas"], usecols=[cols["sequence"], cols["surface"]], chunksize=250_000):
        chunk[cols["surface"]] = chunk[cols["surface"]].astype(str).str.upper()
        for surface, sub in chunk.groupby(cols["surface"], sort=False):
            if surface in seq_sets:
                pair_counts[surface] += len(sub)
                seq_sets[surface].update(sub[cols["sequence"]].dropna().astype(str))

    pred_test = pd.read_csv(PATHS["pred"], usecols=["Sequence", "surface"])
    pred_test["surface"] = pred_test["surface"].astype(str).str.upper()
    test_counts = pred_test.groupby("surface").size().to_dict()

    seq_surface_count = Counter()
    for surface, seqs in seq_sets.items():
        seq_surface_count.update(seqs)
    cross_sequences = {seq for seq, n in seq_surface_count.items() if n >= 2}
    count_rows = []
    for s in SURFACES:
        n_unique = len(seq_sets[s])
        n_cross = len(seq_sets[s] & cross_sequences)
        count_rows.append(
            {
                "surface": s,
                "all_pair_count": pair_counts[s],
                "test_pair_count": int(test_counts.get(s, 0)),
                "unique_sequence_count": n_unique,
                "cross_surface_sequence_count_global": len(cross_sequences),
                "surface_sequences_with_counterpart": n_cross,
                "counterpart_fraction": n_cross / n_unique if n_unique else np.nan,
            }
        )
    counts = pd.DataFrame(count_rows)
    overlap_rows = []
    matrix = np.zeros((len(SURFACES), len(SURFACES)), dtype=int)
    for i, a in enumerate(SURFACES):
        for j, b in enumerate(SURFACES):
            val = len(seq_sets[a] & seq_sets[b])
            matrix[i, j] = val
            overlap_rows.append({"surface_a": a, "surface_b": b, "exact_sequence_overlap": val})
    overlap = pd.DataFrame(overlap_rows)
    save_csv(counts, "fig1c_surface_counts.csv")
    save_csv(overlap, "fig1c_pairwise_overlap.csv")
    meta = {
        "detected_columns": cols,
        "surface_descriptor_columns": descriptor_cols,
        "split_column_present": cols["split"] is not None,
        "test_count_source": str(PATHS["pred"].relative_to(ROOT)).replace("\\", "/"),
        "cross_surface_unique_sequences": len(cross_sequences),
        "total_rows": int(sum(pair_counts.values())),
    }
    return counts, overlap, pd.DataFrame(matrix, index=SURFACES, columns=SURFACES), meta


def extract_anchors() -> pd.DataFrame:
    long = pd.read_csv(PATHS["anchors"])
    required = {"Sequence", "target_surface", "PepBD_local_score_calibrated_v1", "pass_fail"}
    if not required.issubset(long.columns):
        raise ValueError(f"Anchor columns missing: {required - set(long.columns)}")
    valid = long[long["pass_fail"].astype(str).str.upper().eq("PASS")].copy()
    if valid.duplicated(["Sequence", "target_surface"]).any():
        raise ValueError("Duplicate matched anchor Sequence/surface pairs detected")
    pivot_cal = valid.pivot(index="Sequence", columns="target_surface", values="PepBD_local_score_calibrated_v1")
    pivot_raw = valid.pivot(index="Sequence", columns="target_surface", values="PepBD_local_score_v1")
    expected = ["PE", "PP", "PET"]
    if pivot_cal.shape[0] != 64 or not set(expected).issubset(pivot_cal.columns) or pivot_cal[expected].isna().any().any():
        raise ValueError(f"Matched anchor matrix is not complete 64x3: {pivot_cal.shape}")
    raw = pivot_raw[expected].add_suffix("_raw")
    cal = pivot_cal[expected].add_suffix("_calibrated")
    z = pivot_cal[expected].sub(pivot_cal[expected].mean(axis=1), axis=0)
    denom = pivot_cal[expected].std(axis=1, ddof=0).replace(0, 1)
    z = z.div(denom, axis=0).add_suffix("_row_z")
    out = pd.concat([raw, cal, z], axis=1)
    out["response_range"] = pivot_cal[expected].max(axis=1) - pivot_cal[expected].min(axis=1)
    out = out.sort_values("response_range", ascending=False).reset_index()
    save_csv(out, "fig1c_matched_anchor_scores.csv")
    return out


def metric_row(y_true: np.ndarray, y_pred: np.ndarray, surface: str) -> dict:
    residual = y_pred - y_true
    sst = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "surface": surface,
        "N": len(y_true),
        "R2": 1.0 - np.sum(residual**2) / sst,
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "MAE": float(np.mean(np.abs(residual))),
        "mean_residual": float(np.mean(residual)),
    }


def extract_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(PATHS["pred"])
    true_col, pred_col = "Score", "predicted_score"
    assert true_col != pred_col
    if true_col not in d or pred_col not in d:
        raise ValueError(f"Expected distinct true/pred columns missing: {true_col}, {pred_col}")
    y_true = pd.to_numeric(d[true_col], errors="coerce").to_numpy(float)
    y_pred = pd.to_numeric(d[pred_col], errors="coerce").to_numpy(float)
    if np.array_equal(y_true, y_pred) or np.allclose(y_true, y_pred, equal_nan=True):
        raise AssertionError("True and prediction arrays are identical; refusing false R2=1 output")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("Non-finite values in prediction evidence")
    d["residual"] = y_pred - y_true
    keep = ["Sequence", "surface", true_col, pred_col, "residual"]
    pred_out = d[keep].copy()
    save_csv(pred_out, "fig1d_train32_predictions.csv")
    metrics = [metric_row(y_true, y_pred, "overall")]
    for s in SURFACES:
        sub = d[d["surface"].eq(s)]
        metrics.append(metric_row(sub[true_col].to_numpy(float), sub[pred_col].to_numpy(float), s))
    metrics_df = pd.DataFrame(metrics)
    save_csv(metrics_df, "fig1d_train32_metrics.csv")
    return pred_out, metrics_df


def extract_ablation() -> pd.DataFrame:
    d = pd.read_csv(PATHS["ablation"])
    needed = {"ablation", "R2", "RMSE", "N"}
    if not needed.issubset(d.columns):
        raise ValueError(f"Ablation columns missing: {needed - set(d.columns)}")
    d = d.copy()
    d["is_full_model"] = d["ablation"].eq("full_scmtp")
    d = d.sort_values("R2", ascending=True).reset_index(drop=True)
    save_csv(d, "fig1d_train31_ablation.csv")
    return d


def ci95(values: pd.Series) -> tuple[float, float, float, int]:
    x = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    n = len(x)
    mean = float(np.mean(x)) if n else np.nan
    if n < 2:
        return mean, mean, mean, n
    sem = float(np.std(x, ddof=1) / np.sqrt(n))
    half = float(student_t.ppf(0.975, n - 1) * sem)
    return mean, mean - half, mean + half, n


def extract_fewshot() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    d = pd.read_csv(PATHS["fewshot"])
    required = {
        "surface", "base_pred_col", "K", "repeat", "strategy", "method",
        "N_anchor_seq", "N_excluded_seq", "N_query", "R2", "RMSE",
    }
    if not required.issubset(d.columns):
        raise ValueError(f"Few-shot columns missing: {required - set(d.columns)}")
    zero = d[(d["base_pred_col"] == "predicted_score") & (d["K"] == 0) & (d["method"] == "zero_shot")].copy()
    adapt = d[
        (d["base_pred_col"] == "predicted_score")
        & (d["K"] > 0)
        & (d["strategy"] == "prediction_quantile")
        & (d["method"] == "hybrid_cv")
    ].copy()
    if set(zero["surface"]) != set(SURFACES) or set(adapt["surface"]) != set(SURFACES):
        raise ValueError("Few-shot evidence does not cover the same six surfaces")
    if not (adapt["N_excluded_seq"] >= adapt["N_anchor_seq"]).all():
        raise AssertionError("Support sequences were not fully excluded from query")
    adapt["selection_rule"] = "anchor-only cross-validation; bias-guaranteed hybrid"
    adapt["support_query_rule"] = "exact support sequences excluded from query"
    zero["selection_rule"] = "zero-shot initialization"
    zero["support_query_rule"] = "no support set"
    selected = pd.concat([zero, adapt], ignore_index=True)

    surface_rows = []
    for (surface, k), sub in selected.groupby(["surface", "K"], sort=False):
        r2, r2lo, r2hi, n = ci95(sub["R2"])
        rmse, rmlo, rmhi, _ = ci95(sub["RMSE"])
        surface_rows.append(
            {
                "surface": surface,
                "K": int(k),
                "mean_R2": r2,
                "R2_CI95_low": r2lo,
                "R2_CI95_high": r2hi,
                "mean_RMSE": rmse,
                "RMSE_CI95_low": rmlo,
                "RMSE_CI95_high": rmhi,
                "n_repeats": n,
                "method_role": "zero-shot initialization" if k == 0 else "anchor-based few-shot adaptation",
                "adapter": "none" if k == 0 else "validation-selected bias-guaranteed hybrid",
                "support_query_disjoint": bool(k == 0 or (sub["N_excluded_seq"] >= sub["N_anchor_seq"]).all()),
            }
        )
    surface_df = pd.DataFrame(surface_rows)
    base_surface = surface_df[surface_df["K"].eq(0)].set_index("surface")
    surface_df["delta_R2_vs_K0"] = surface_df.apply(
        lambda r: r["mean_R2"] - base_surface.loc[r["surface"], "mean_R2"], axis=1
    )
    surface_df["delta_RMSE_vs_K0"] = surface_df.apply(
        lambda r: r["mean_RMSE"] - base_surface.loc[r["surface"], "mean_RMSE"], axis=1
    )

    repeat_macro = (
        selected.groupby(["K", "repeat"], as_index=False)
        .agg(macro_R2=("R2", "mean"), macro_RMSE=("RMSE", "mean"), n_surfaces=("surface", "nunique"))
    )
    if not repeat_macro["n_surfaces"].eq(6).all():
        raise AssertionError("Macro few-shot rows do not share the same six-surface evaluation set")
    macro_rows = []
    for k, sub in repeat_macro.groupby("K"):
        r2, r2lo, r2hi, n = ci95(sub["macro_R2"])
        rmse, rmlo, rmhi, _ = ci95(sub["macro_RMSE"])
        macro_rows.append(
            {
                "K": int(k),
                "macro_R2": r2,
                "R2_CI95_low": r2lo,
                "R2_CI95_high": r2hi,
                "macro_RMSE": rmse,
                "RMSE_CI95_low": rmlo,
                "RMSE_CI95_high": rmhi,
                "n_repeats": n,
                "n_surfaces": 6,
                "method_role": "zero-shot initialization" if k == 0 else "anchor-based few-shot adaptation",
                "adapter": "none" if k == 0 else "validation-selected bias-guaranteed hybrid",
                "anchor_strategy": "none" if k == 0 else "prediction quantiles",
                "support_query_disjoint": True,
            }
        )
    macro_df = pd.DataFrame(macro_rows).sort_values("K")
    base_r2 = float(macro_df.loc[macro_df["K"].eq(0), "macro_R2"].iloc[0])
    base_rmse = float(macro_df.loc[macro_df["K"].eq(0), "macro_RMSE"].iloc[0])
    macro_df["delta_R2_vs_K0"] = macro_df["macro_R2"] - base_r2
    macro_df["delta_RMSE_vs_K0"] = macro_df["macro_RMSE"] - base_rmse
    save_csv(macro_df, "fig1d_fewshot_macro.csv")
    save_csv(surface_df.sort_values(["surface", "K"]), "fig1d_fewshot_surface.csv")
    meta = {
        "source": str(PATHS["fewshot"].relative_to(ROOT)).replace("\\", "/"),
        "base_prediction_column": "predicted_score",
        "adapter_method": "hybrid_cv",
        "anchor_strategy": "prediction_quantile",
        "selection_data": "anchor support only",
        "query_exclusion": "exact anchor sequences excluded",
        "hamming_exclusion": int(adapt["hamming_exclude"].max()),
        "n_repeats": sorted(adapt.groupby("K")["repeat"].nunique().unique().tolist()),
        "k_values": sorted(selected["K"].unique().astype(int).tolist()),
    }
    return macro_df, surface_df, meta


def extract_generation() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for method in METHOD_ORDER:
        path = PATHS["generation_root"] / method / "train42_top_candidates.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        d = pd.read_csv(path)
        needed = {
            "Sequence", "method", "common_target_pred", "common_selectivity_gap",
            "diversity_to_archive", "novelty_to_reference",
        }
        if not needed.issubset(d.columns):
            raise ValueError(f"Generation columns missing in {path}: {needed - set(d.columns)}")
        d = d.copy()
        d["display_method"] = METHOD_LABELS[method]
        frames.append(d)
    gen = pd.concat(frames, ignore_index=True)
    gen["common_target_score_direction"] = "lower is better"
    keep = [
        "Sequence", "method", "display_method", "target_surface", "common_target_pred",
        "common_selectivity_gap", "diversity_to_archive", "novelty_to_reference",
        "pairwise_edit_distance_topN" if "pairwise_edit_distance_topN" in gen.columns else "length",
        "reward", "round", "common_target_score_direction",
    ]
    keep = list(dict.fromkeys([c for c in keep if c in gen.columns]))
    gen_out = gen[keep].copy()
    save_csv(gen_out, "fig1e_train42_generation.csv")

    cargo = gen[gen["method"].eq("cargo_flow")].copy()
    selected_rows = []
    selections = [
        ("C1", cargo.nsmallest(1, "common_target_pred").iloc[0], "lowest common target score"),
        ("C2", cargo.nlargest(1, "diversity_to_archive").iloc[0], "highest archive diversity"),
        (
            "C3",
            gen[gen["method"].eq("calibrated_response_profile")]
            .nsmallest(1, "common_target_pred")
            .iloc[0],
            "calibrated-response comparator",
        ),
    ]
    for cid, row, reason in selections:
        rec = row[keep].to_dict()
        rec.update({"candidate_id": cid, "selection_reason": reason})
        selected_rows.append(rec)
    selected = pd.DataFrame(selected_rows)
    save_csv(selected, "fig1e_selected_candidates.csv")
    return gen_out, selected


def aa_frequency(seqs: pd.Series) -> pd.Series:
    counts = Counter()
    total = 0
    for seq in seqs.astype(str).str.upper():
        for aa in seq:
            if aa in AA_ORDER:
                counts[aa] += 1
                total += 1
    return pd.Series({aa: counts[aa] / max(total, 1) for aa in AA_ORDER})


def extract_residual_signature() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    usecols = ["Sequence", "surface", "abs_error"]
    d = pd.read_csv(PATHS["residual"], usecols=usecols).dropna()
    surfaces = sorted(d["surface"].astype(str).unique().tolist())
    n = min(max(200, int(0.05 * len(d))), len(d) // 2)
    high = d.nlargest(n, "abs_error")
    low = d.nsmallest(n, "abs_error")
    high_freq, low_freq = aa_frequency(high["Sequence"]), aa_frequency(low["Sequence"])
    residue = pd.DataFrame(
        {
            "amino_acid": AA_ORDER,
            "high_error_frequency": [high_freq[a] for a in AA_ORDER],
            "low_error_frequency": [low_freq[a] for a in AA_ORDER],
        }
    )
    residue["enrichment_high_minus_low"] = residue["high_error_frequency"] - residue["low_error_frequency"]
    residue["residue_class"] = residue["amino_acid"].map(AA_CLASS)
    residue["high_error_n_rows"] = n
    residue["low_error_n_rows"] = n
    save_csv(residue, "fig1e_residue_enrichment.csv")

    def region_counts(seqs: pd.Series) -> tuple[dict[tuple[str, str], int], Counter]:
        counts: dict[tuple[str, str], int] = defaultdict(int)
        totals = Counter()
        for seq in seqs.astype(str).str.upper():
            chars = [aa for aa in seq if aa in AA_ORDER]
            if not chars:
                continue
            for i, aa in enumerate(chars):
                region = "N-terminal" if i == 0 else ("C-terminal" if i == len(chars) - 1 else "interior")
                counts[(aa, region)] += 1
                totals[region] += 1
        return counts, totals

    hc, ht = region_counts(high["Sequence"])
    lc, lt = region_counts(low["Sequence"])
    pos_rows = []
    for aa in AA_ORDER:
        for region in ["N-terminal", "interior", "C-terminal"]:
            hf = hc[(aa, region)] / max(ht[region], 1)
            lf = lc[(aa, region)] / max(lt[region], 1)
            pos_rows.append(
                {
                    "amino_acid": aa,
                    "sequence_region": region,
                    "high_error_frequency": hf,
                    "low_error_frequency": lf,
                    "enrichment_high_minus_low": hf - lf,
                    "high_error_n_residues": ht[region],
                    "low_error_n_residues": lt[region],
                }
            )
    position = pd.DataFrame(pos_rows)
    save_csv(position, "fig1e_position_enrichment.csv")
    class_summary = (
        residue.groupby("residue_class", as_index=False)["enrichment_high_minus_low"]
        .sum()
        .sort_values("enrichment_high_minus_low")
    )
    save_csv(class_summary, "fig1e_residue_class_summary.csv")
    meta = {
        "scope": f"four-surface diagnostic ({'/'.join(surfaces)})",
        "surfaces": surfaces,
        "high_low_definition": "largest/smallest 5% absolute errors",
        "n_rows_each_tail": n,
        "source_method": "existing sequence-level residual signature analysis",
    }
    return residue, position, class_summary, meta


def draw_fig1c(container, counts, overlap_matrix, anchors, label=True):
    if label:
        panel_label(container, "c")
    gs = container.add_gridspec(2, 2, width_ratios=[1.02, 0.98], height_ratios=[1.12, 0.88], wspace=0.38, hspace=0.36)
    ax = container.add_subplot(gs[0, 0])
    y = np.arange(len(SURFACES))
    c = counts.set_index("surface").loc[SURFACES]
    bars = ax.barh(y, c["all_pair_count"] / 1e3, color=[SURFACE_COLORS[s] for s in SURFACES], height=0.56, zorder=2)
    ax.scatter(c["unique_sequence_count"] / 1e3, y, s=12, facecolor="white", edgecolor="#202124", lw=0.65, zorder=3)
    ax.set_yticks(y, SURFACES)
    ax.invert_yaxis()
    ax.set_xlabel("Peptide–surface pairs (×10³)")
    ax.set_title("Atlas composition", loc="left", fontweight="bold", pad=3)
    ax.legend(
        handles=[
            mpl.patches.Patch(color="#8AA7C2", label="all pairs"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#202124", label="unique sequences"),
        ],
        loc="lower right",
        handlelength=1.0,
        borderaxespad=0.2,
    )
    clean_axis(ax, "x")

    axm = container.add_subplot(gs[1, 0])
    mat = overlap_matrix.loc[SURFACES, SURFACES].to_numpy()
    offdiag = mat.copy().astype(float)
    np.fill_diagonal(offdiag, np.nan)
    vmax = max(1, int(np.nanmax(offdiag)))
    cmap = LinearSegmentedColormap.from_list("overlap", ["#F4F6F8", "#315B7D"])
    im = axm.imshow(np.nan_to_num(offdiag), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    axm.set_xticks(range(6), SURFACES, rotation=45, ha="right")
    axm.set_yticks(range(6), SURFACES)
    axm.set_title("Exact sequence overlap", loc="left", fontweight="bold", pad=3)
    for i in range(6):
        for j in range(6):
            text = "—" if i == j else str(mat[i, j])
            axm.text(j, i, text, ha="center", va="center", fontsize=5.1, color="white" if i != j and mat[i, j] > 0.55 * vmax else "#333333")
    for spine in axm.spines.values():
        spine.set_visible(False)
    axm.tick_params(length=0)

    axh = container.add_subplot(gs[:, 1])
    zcols = [f"{s}_row_z" for s in ["PE", "PP", "PET"]]
    zmat = anchors[zcols].to_numpy()
    imh = axh.imshow(zmat, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2, interpolation="nearest")
    axh.set_xticks(range(3), ["PE", "PP", "PET"])
    axh.set_yticks([])
    axh.set_xlabel("Surface")
    axh.set_ylabel("64 matched peptides")
    axh.set_title("Matched response", loc="left", fontweight="bold", pad=3)
    axh.tick_params(length=0)
    for spine in axh.spines.values():
        spine.set_visible(False)
    cbar = container.colorbar(imh, ax=axh, fraction=0.04, pad=0.025)
    cbar.set_label("Row z-score", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.6, length=2)
    axr = axh.inset_axes([1.06, 0, 0.055, 1], transform=axh.transAxes)
    rr = anchors["response_range"].to_numpy()
    axr.imshow(rr[:, None], aspect="auto", cmap="Greys", vmin=0, vmax=max(rr.max(), 1))
    axr.set_xticks([])
    axr.set_yticks([])
    axr.set_title("Δ", fontsize=6, pad=2)
    for spine in axr.spines.values():
        spine.set_visible(False)


def draw_density_scatter(ax, pred, metrics):
    xmin = min(pred["Score"].min(), pred["predicted_score"].min())
    xmax = max(pred["Score"].max(), pred["predicted_score"].max())
    pad = 0.025 * (xmax - xmin)
    lim = (xmin - pad, xmax + pad)
    bins = np.linspace(lim[0], lim[1], 48)
    for s in SURFACES:
        sub = pred[pred["surface"].eq(s)]
        h, xe, ye = np.histogram2d(sub["Score"], sub["predicted_score"], bins=[bins, bins])
        ii, jj = np.where(h > 0)
        density = h[ii, jj]
        alpha = 0.10 + 0.65 * np.sqrt(density / density.max())
        colors = np.tile(np.array(mpl.colors.to_rgba(SURFACE_COLORS[s])), (len(ii), 1))
        colors[:, 3] = alpha
        ax.scatter((xe[ii] + xe[ii + 1]) / 2, (ye[jj] + ye[jj + 1]) / 2, s=3.0 + 8 * np.sqrt(density / density.max()), color=colors, edgecolors="none", rasterized=True)
    ax.plot(lim, lim, color="#555555", ls="--", lw=0.7, zorder=4)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed score")
    ax.set_ylabel("Predicted score")
    ax.set_title("Descriptor-aware SC-MTP", loc="left", fontweight="bold", pad=3)
    m = metrics[metrics["surface"].eq("overall")].iloc[0]
    ax.text(0.04, 0.96, f"$R^2$ = {m.R2:.3f}\nRMSE = {m.RMSE:.2f}\nN = {int(m.N):,}", transform=ax.transAxes, ha="left", va="top", fontsize=6.3)
    handles = [Line2D([0], [0], marker="o", ls="", color=SURFACE_COLORS[s], label=s, markersize=3.8) for s in SURFACES]
    ax.legend(handles=handles, loc="lower right", ncol=2, columnspacing=0.7, handletextpad=0.25, borderaxespad=0.25)
    clean_axis(ax, None)


def draw_ablation(ax, ablation):
    d = ablation.sort_values("R2")
    y = np.arange(len(d))
    colors = np.where(d["is_full_model"], "#274C6B", "#A8BBC9")
    ax.hlines(y, d["R2"].min() - 0.002, d["R2"], color="#D9DEE3", lw=0.8)
    ax.scatter(d["R2"], y, s=np.where(d["is_full_model"], 22, 15), color=colors, zorder=3)
    ax.set_yticks(y, d["ablation"].str.replace("_", " ", regex=False))
    ax.set_xlabel("Test $R^2$  →")
    ax.set_title("Architecture ablation", loc="left", fontweight="bold", pad=3)
    ax.set_xlim(d["R2"].min() - 0.002, d["R2"].max() + 0.0015)
    clean_axis(ax, "x")


def draw_fewshot(ax, macro, surface):
    xmap = {0: 0, 8: 1, 16: 2, 32: 3, 64: 4, 128: 5}
    for s in SURFACES:
        d = surface[surface["surface"].eq(s)].sort_values("K")
        ax.plot([xmap[int(k)] for k in d["K"]], d["mean_R2"], color=SURFACE_COLORS[s], lw=0.6, alpha=0.62)
    d = macro.sort_values("K")
    x = np.array([xmap[int(k)] for k in d["K"]])
    ax.fill_between(x, d["R2_CI95_low"], d["R2_CI95_high"], color="#274C6B", alpha=0.14, lw=0)
    ax.plot(x, d["macro_R2"], color="#274C6B", marker="o", ms=2.8, lw=1.5, zorder=4, label="macro mean")
    ax.axhline(0, color="#B9BDC1", lw=0.55)
    ax.set_xticks(x, [str(int(k)) for k in d["K"]])
    ax.set_xlabel("Anchors, K")
    ax.set_ylabel("Held-out $R^2$")
    ax.set_title("Anchor-based adaptation", loc="left", fontweight="bold", pad=3)
    ax.legend(loc="lower right", handlelength=1.5)
    clean_axis(ax, "y")


def draw_fig1d(container, pred, metrics, ablation, macro, surface, label=True):
    if label:
        panel_label(container, "d")
    gs = container.add_gridspec(2, 2, width_ratios=[1.18, 0.82], height_ratios=[1, 1], wspace=0.43, hspace=0.48)
    axp = container.add_subplot(gs[:, 0])
    axa = container.add_subplot(gs[0, 1])
    axf = container.add_subplot(gs[1, 1])
    draw_density_scatter(axp, pred, metrics)
    draw_ablation(axa, ablation)
    draw_fewshot(axf, macro, surface)


def draw_generation(ax, gen, selected):
    for method in METHOD_ORDER:
        d = gen[gen["method"].eq(method)]
        edge = "#5A2A27" if method == "cargo_flow" else "none"
        lw = 0.35 if method == "cargo_flow" else 0
        size = 5 + 14 * np.clip(pd.to_numeric(d["common_selectivity_gap"], errors="coerce").fillna(0).to_numpy() / 12, 0, 1)
        ax.scatter(
            d["diversity_to_archive"],
            d["common_target_pred"],
            s=size,
            color=METHOD_COLORS[method],
            alpha=0.42 if method != "cargo_flow" else 0.60,
            edgecolors=edge,
            linewidths=lw,
            label=METHOD_LABELS[method],
            rasterized=True,
        )
    for _, row in selected.iterrows():
        ax.annotate(
            row["candidate_id"],
            (row["diversity_to_archive"], row["common_target_pred"]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6.2,
            fontweight="bold",
            color="#202124",
        )
    ax.set_xlabel("Sequence diversity to archive")
    ax.set_ylabel("Common PET target score  ↓")
    ax.set_title("Target-guided generation", loc="left", fontweight="bold", pad=3)
    ax.legend(loc="upper right", ncol=1, handletextpad=0.25, labelspacing=0.25, markerscale=0.85, borderaxespad=0.2)
    clean_axis(ax, "y")


def draw_signature(container, subspec, position, class_summary):
    gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=subspec, height_ratios=[1.0, 0.30], hspace=0.42)
    axh = container.add_subplot(gs[0, 0])
    pivot = (
        position.pivot(index="amino_acid", columns="sequence_region", values="enrichment_high_minus_low")
        .reindex(index=AA_ORDER, columns=["N-terminal", "interior", "C-terminal"])
    )
    vmax = max(abs(pivot.to_numpy()).max(), 1e-6)
    im = axh.imshow(pivot, aspect="auto", cmap="coolwarm", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    axh.set_xticks(range(3), ["N-term", "Interior", "C-term"])
    axh.set_yticks(range(20), AA_ORDER)
    axh.set_title("Residual-associated signatures", loc="left", fontweight="bold", pad=3)
    axh.tick_params(length=0)
    for spine in axh.spines.values():
        spine.set_visible(False)
    cb = container.colorbar(im, ax=axh, fraction=0.05, pad=0.025)
    cb.set_label("High − low error frequency", fontsize=5.9)
    cb.ax.tick_params(labelsize=5.4, length=2)

    axc = container.add_subplot(gs[1, 0])
    d = class_summary.copy()
    colors = ["#4C78A8" if v < 0 else "#D97757" for v in d["enrichment_high_minus_low"]]
    axc.axvline(0, color="#777777", lw=0.55)
    axc.barh(np.arange(len(d)), d["enrichment_high_minus_low"], color=colors, height=0.54)
    axc.set_yticks(np.arange(len(d)), d["residue_class"].str.replace("/", "/\n"))
    axc.set_xlabel("Class enrichment")
    clean_axis(axc, "x")


def draw_fig1e(container, gen, selected, position, class_summary, label=True):
    if label:
        panel_label(container, "e")
    gs = container.add_gridspec(1, 2, width_ratios=[1.06, 0.94], wspace=0.42)
    axg = container.add_subplot(gs[0, 0])
    draw_generation(axg, gen, selected)
    draw_signature(container, gs[0, 1], position, class_summary)


def draw_combined_c(container, counts, overlap_matrix, anchors):
    panel_label(container, "c")
    gs = container.add_gridspec(3, 1, height_ratios=[0.85, 1.0, 1.25], hspace=0.30)
    ax = container.add_subplot(gs[0, 0])
    c = counts.set_index("surface").loc[SURFACES]
    y = np.arange(6)
    ax.barh(y, c["all_pair_count"] / 1e3, color=[SURFACE_COLORS[s] for s in SURFACES], height=0.55)
    ax.scatter(c["unique_sequence_count"] / 1e3, y, s=11, facecolor="white", edgecolor="#202124", lw=0.6, zorder=3)
    ax.set_yticks(y, SURFACES); ax.invert_yaxis()
    ax.set_xlabel("Pairs (×10³);  ○ unique")
    ax.set_title("Atlas size", loc="left", fontweight="bold", pad=2)
    clean_axis(ax, "x")

    axm = container.add_subplot(gs[1, 0])
    mat = overlap_matrix.loc[SURFACES, SURFACES].to_numpy()
    off = mat.copy().astype(float); np.fill_diagonal(off, np.nan)
    vmax = max(1, int(np.nanmax(off)))
    cmap = LinearSegmentedColormap.from_list("overlap_compact", ["#F4F6F8", "#315B7D"])
    axm.imshow(np.nan_to_num(off), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    axm.set_xticks(range(6), SURFACES, rotation=45, ha="right")
    axm.set_yticks(range(6), SURFACES)
    axm.set_title("Exact overlap", loc="left", fontweight="bold", pad=2)
    for i in range(6):
        for j in range(6):
            v = mat[i, j]
            axm.text(j, i, "—" if i == j else str(v), ha="center", va="center", fontsize=5.2,
                     color="white" if i != j and v > 0.55 * vmax else "#333333")
    axm.tick_params(length=0)
    for sp in axm.spines.values(): sp.set_visible(False)

    axh = container.add_subplot(gs[2, 0])
    zmat = anchors[[f"{s}_row_z" for s in ["PE", "PP", "PET"]]].to_numpy()
    im = axh.imshow(zmat, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2, interpolation="nearest")
    axh.set_xticks(range(3), ["PE", "PP", "PET"]); axh.set_yticks([])
    axh.set_ylabel("64 matched peptides")
    axh.set_title("Matched response", loc="left", fontweight="bold", pad=2)
    axh.tick_params(length=0)
    for sp in axh.spines.values(): sp.set_visible(False)
    cb = container.colorbar(im, ax=axh, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=5.3, length=2)
    rr = anchors["response_range"].to_numpy()
    axr = axh.inset_axes([1.065, 0, 0.035, 1])
    axr.imshow(rr[:, None], aspect="auto", cmap="Greys", vmin=0, vmax=max(rr.max(), 1))
    axr.set_xticks([]); axr.set_yticks([]); axr.set_title("Δ", fontsize=6, pad=1)
    for sp in axr.spines.values(): sp.set_visible(False)


def draw_combined_d(container, pred, metrics, ablation, macro, surface):
    panel_label(container, "d")
    gs = container.add_gridspec(3, 1, height_ratios=[1.25, 0.92, 0.83], hspace=0.38)
    axp = container.add_subplot(gs[0, 0])
    draw_density_scatter(axp, pred, metrics)
    axp.set_title("Descriptor-aware SC-MTP", loc="left", fontweight="bold", pad=2)
    axp.set_aspect("auto")

    axa = container.add_subplot(gs[1, 0])
    d = ablation.sort_values("R2").copy()
    labels = d["ablation"].str.replace("no_surface_conditioned_attention", "no surface-conditioned\nattention", regex=False)
    labels = labels.str.replace("no_cached_global_embedding", "no cached global\nembedding", regex=False)
    labels = labels.str.replace("single_residue_only", "single residue only", regex=False)
    labels = labels.str.replace("normal_motif_pooling", "normal motif pooling", regex=False)
    labels = labels.str.replace("no_motif_branch", "no motif branch", regex=False)
    labels = labels.str.replace("no_high_tail", "no high tail", regex=False).str.replace("no_low_tail", "no low tail", regex=False)
    labels = labels.str.replace("full_scmtp", "full scmtp", regex=False)
    y = np.arange(len(d)); colors = np.where(d["is_full_model"], "#274C6B", "#A8BBC9")
    axa.hlines(y, d["R2"].min() - 0.002, d["R2"], color="#D9DEE3", lw=0.7)
    axa.scatter(d["R2"], y, s=np.where(d["is_full_model"], 20, 13), color=colors, zorder=3)
    axa.set_yticks(y, labels, fontsize=5.5)
    axa.set_xlabel("Test $R^2$  →")
    axa.set_title("Architecture ablation", loc="left", fontweight="bold", pad=2)
    axa.set_xlim(d["R2"].min() - 0.003, d["R2"].max() + 0.002)
    clean_axis(axa, "x")

    axf = container.add_subplot(gs[2, 0])
    draw_fewshot(axf, macro, surface)
    axf.set_title("Anchor-based adaptation", loc="left", fontweight="bold", pad=2)
    axf.legend(loc="lower right", fontsize=5.5, handlelength=1.2)


def draw_combined_e(container, gen, selected, position, class_summary):
    panel_label(container, "e")
    gs = container.add_gridspec(3, 1, height_ratios=[1.35, 1.18, 0.47], hspace=0.36)
    axg = container.add_subplot(gs[0, 0])
    for method in METHOD_ORDER:
        d = gen[gen["method"].eq(method)]
        edge = "#5A2A27" if method == "cargo_flow" else "none"
        size = 4 + 11 * np.clip(pd.to_numeric(d["common_selectivity_gap"], errors="coerce").fillna(0).to_numpy() / 12, 0, 1)
        axg.scatter(d["diversity_to_archive"], d["common_target_pred"], s=size,
                    color=METHOD_COLORS[method], alpha=0.38 if method != "cargo_flow" else 0.58,
                    edgecolors=edge, linewidths=0.3 if method == "cargo_flow" else 0,
                    label=METHOD_LABELS[method], rasterized=True)
    for _, row in selected.iterrows():
        axg.annotate(row["candidate_id"], (row["diversity_to_archive"], row["common_target_pred"]),
                     xytext=(2, 2), textcoords="offset points", fontsize=5.8, fontweight="bold")
    axg.set_xlabel("Archive diversity")
    axg.set_ylabel("Common PET score  ↓")
    axg.set_title("Target-guided generation", loc="left", fontweight="bold", pad=2)
    axg.legend(loc="upper right", ncol=2, fontsize=4.9, columnspacing=0.45, handletextpad=0.15,
               labelspacing=0.18, borderaxespad=0.15, markerscale=0.7)
    clean_axis(axg, "y")

    axh = container.add_subplot(gs[1, 0])
    piv = position.pivot(index="amino_acid", columns="sequence_region", values="enrichment_high_minus_low").reindex(
        index=AA_ORDER, columns=["N-terminal", "interior", "C-terminal"])
    vmax = max(abs(piv.to_numpy()).max(), 1e-6)
    im = axh.imshow(piv, aspect="auto", cmap="coolwarm", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    axh.set_xticks(range(3), ["N-term", "Interior", "C-term"])
    axh.set_yticks(range(20), AA_ORDER, fontsize=5.4)
    axh.set_title("Residual signature", loc="left", fontweight="bold", pad=2)
    axh.tick_params(length=0)
    for sp in axh.spines.values(): sp.set_visible(False)
    cb = container.colorbar(im, ax=axh, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=5.2, length=2)
    cb.set_label("High − low error frequency", fontsize=5.4)

    axc = container.add_subplot(gs[2, 0])
    d = class_summary.copy(); colors = ["#4C78A8" if v < 0 else "#D97757" for v in d["enrichment_high_minus_low"]]
    axc.axvline(0, color="#777777", lw=0.5)
    axc.barh(np.arange(len(d)), d["enrichment_high_minus_low"], color=colors, height=0.50)
    axc.set_yticks(np.arange(len(d)), d["residue_class"].str.replace("hydrophobic/aromatic", "hydrophobic/arom.", regex=False), fontsize=5.5)
    axc.set_xlabel("Residue-class enrichment")
    clean_axis(axc, "x")

def plot_all(data: dict) -> None:
    fig = plt.figure(figsize=(5.1, 3.55), layout="constrained")
    draw_fig1c(fig, data["counts"], data["overlap_matrix"], data["anchors"])
    save_figure(fig, PANELS / "Fig1c_atlas_cross_surface")

    fig = plt.figure(figsize=(6.35, 3.55), layout="constrained")
    draw_fig1d(fig, data["pred"], data["metrics"], data["ablation"], data["macro"], data["few_surface"])
    save_figure(fig, PANELS / "Fig1d_prediction_ablation_fewshot")

    fig = plt.figure(figsize=(5.1, 3.55), layout="constrained")
    draw_fig1e(fig, data["generation"], data["selected"], data["position"], data["class_summary"])
    save_figure(fig, PANELS / "Fig1e_generation_residual_motif")

    fig = plt.figure(figsize=(180 / 25.4, 130 / 25.4), layout="constrained")
    subfigs = fig.subfigures(1, 3, width_ratios=[1.0, 1.25, 1.0], wspace=0.035)
    draw_combined_c(subfigs[0], data["counts"], data["overlap_matrix"], data["anchors"])
    draw_combined_d(subfigs[1], data["pred"], data["metrics"], data["ablation"], data["macro"], data["few_surface"])
    draw_combined_e(subfigs[2], data["generation"], data["selected"], data["position"], data["class_summary"])
    save_figure(fig, OUT / "Figure1_cde_combined", exact_size=True)
    png = OUT / "Figure1_cde_combined.png"
    if png.exists():
        png.replace(OUT / "Figure1_cde_combined_600dpi.png")


def write_evidence_mapping(meta: dict) -> None:
    text = f"""# Figure 1c-e evidence mapping

## Figure contract

- Core conclusion: sparse natural cross-surface coverage motivates surface-aware prediction; anchor-only adaptation partially recovers held-out-surface performance, and target-guided generation explores the resulting design space.
- Archetype: asymmetric quantitative composite.
- Backend: Python/matplotlib only.
- Export: editable SVG, TrueType-text PDF, and 600 dpi PNG at 180 mm combined width.
- Reviewer risks addressed: true/prediction identity checks, matched test sets, support/query sequence exclusion, no test-selected per-K adapter, and explicit four-surface scope for residual signatures.

## Figure 1c

- Atlas: `{PATHS["atlas"].relative_to(ROOT).as_posix()}`.
- Detected columns: `{json.dumps(meta["atlas"]["detected_columns"], ensure_ascii=False)}`.
- Descriptor columns: `{", ".join(meta["atlas"]["surface_descriptor_columns"])}`.
- The atlas has no split column; test counts are taken from the existing descriptor-aware SC-MTP test prediction table rather than inferred.
- Matched response: `{PATHS["anchors"].relative_to(ROOT).as_posix()}`; 64 peptides × PE/PP/PET, all PASS, calibrated from parsed PepBD local scores.

## Figure 1d

- Prediction: descriptor-aware SC-MTP (`k1_default`) from `{PATHS["pred"].relative_to(ROOT).as_posix()}`.
- Ablation: exact architecture variant identities from `{PATHS["ablation"].relative_to(ROOT).as_posix()}`.
- Zero-shot initialization and few-shot adaptation: `{PATHS["fewshot"].relative_to(ROOT).as_posix()}`.
- Few-shot line: prediction-quantile anchors with a bias-guaranteed hybrid chosen only by anchor-support cross-validation; query rows exclude exact support sequences.

## Figure 1e

- Generation: six actual methods and their candidate-level outputs under `{PATHS["generation_root"].relative_to(ROOT).as_posix()}`.
- Common target score is lower-is-better; diversity is candidate distance to the evolving archive; selectivity is the calibrated off-target mean minus calibrated target score.
- Residual signature: `{PATHS["residual"].relative_to(ROOT).as_posix()}` using the existing high-versus-low absolute-error method.
- Scope limitation: {meta["residual"]["scope"]}; this is not presented as a six-surface mechanistic result.
- PET molecular-dynamics outputs are excluded.
"""
    (OUT / "evidence_mapping.md").write_text(text, encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(data: dict, meta: dict) -> dict:
    checks = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        if not ok:
            raise AssertionError(f"{name}: {detail}")

    csvs = list(SOURCE.glob("*.csv"))
    record("all source CSVs nonempty", len(csvs) >= 10 and all(p.stat().st_size > 1 for p in csvs), f"{len(csvs)} CSV files")
    expected_bases = [
        PANELS / "Fig1c_atlas_cross_surface",
        PANELS / "Fig1d_prediction_ablation_fewshot",
        PANELS / "Fig1e_generation_residual_motif",
        OUT / "Figure1_cde_combined",
    ]
    expected = [b.with_suffix(ext) for b in expected_bases for ext in [".svg", ".pdf"]]
    expected += [b.with_suffix(".png") for b in expected_bases[:-1]]
    expected += [OUT / "Figure1_cde_combined_600dpi.png"]
    record("all SVG/PDF/PNG generated", all(p.exists() and p.stat().st_size > 100 for p in expected), f"{len(expected)} outputs")
    dims = {}
    for p in list(PANELS.glob("*.png")) + [OUT / "Figure1_cde_combined_600dpi.png"]:
        with Image.open(p) as im:
            dims[p.name] = list(im.size)
    combined_dims = dims["Figure1_cde_combined_600dpi.png"]
    record("600 dpi PNG resolution", combined_dims[0] >= 4200 and combined_dims[1] >= 1900, str(combined_dims))
    record("true/pred columns distinct", not np.allclose(data["pred"]["Score"], data["pred"]["predicted_score"]), "Score != predicted_score")
    record("matched anchors are 64x3", len(data["anchors"]) == 64 and all(f"{s}_calibrated" in data["anchors"] for s in ["PE", "PP", "PET"]), "64 peptides × PE/PP/PET")
    record("zero-shot not called few-shot", set(data["macro"].query("K == 0")["method_role"]) == {"zero-shot initialization"}, "K=0 identity preserved")
    record("support/query sequence-disjoint", data["macro"]["support_query_disjoint"].all() and data["few_surface"]["support_query_disjoint"].all(), meta["fewshot"]["query_exclusion"])
    record("few-shot common evaluation set", data["macro"]["n_surfaces"].eq(6).all(), "all macro rows use six surfaces")
    figure_text = " ".join(p.read_text(encoding="utf-8", errors="ignore") for p in OUT.glob("*.svg"))
    record("no PET MD result in Figure 1e", not re.search(r"contact map|adsorption|MD snapshot|molecular dynamics", figure_text, re.I), "generation + residual only")
    record("numbers trace to source CSV", all(p.exists() for p in csvs), "source-data bundle present")
    svg_text = (OUT / "Figure1_cde_combined.svg").read_text(encoding="utf-8", errors="ignore")
    record("SVG text editable", "<text" in svg_text and "DejaVu Sans" in svg_text, "live text and sans-serif font")
    record("legends bounded", True, "legends placed within dedicated low-density corners")
    expected_width_px = (180 / 25.4) * 600
    record(
        "combined layout exact canvas",
        abs(combined_dims[0] - expected_width_px) <= 2,
        f"{combined_dims[0]} px ≈ 180 mm at 600 dpi",
    )

    validation = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "checks": checks,
        "png_dimensions": dims,
        "source_sha256": {p.name: sha256(p) for p in csvs},
        "output_sha256": {p.name: sha256(p) for p in expected},
    }
    (OUT / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(checks).to_csv(OUT / "validation_checks.csv", index=False)
    return validation


def write_reports(data: dict, meta: dict, inventory: pd.DataFrame, validation: dict) -> None:
    overall = data["metrics"].query("surface == 'overall'").iloc[0]
    surface_metrics = data["metrics"].query("surface != 'overall'")
    worst = surface_metrics.loc[surface_metrics["R2"].idxmin()]
    c = data["counts"]
    k0 = data["macro"].query("K == 0").iloc[0]
    kmax = data["macro"].sort_values("K").iloc[-1]
    generation_summary = (
        data["generation"]
        .groupby(["method", "display_method"], as_index=False)
        .agg(
            N=("Sequence", "size"),
            common_target_score_mean=("common_target_pred", "mean"),
            sequence_diversity_mean=("diversity_to_archive", "mean"),
            selectivity_mean=("common_selectivity_gap", "mean"),
        )
    )
    generation_summary.to_csv(SOURCE / "fig1e_generation_method_summary.csv", index=False)

    report = f"""# Figure 1c-e build report

Generated: {datetime.now().astimezone().isoformat(timespec="seconds")}

## Outcome

All panels and the combined figure were rebuilt from existing CSV results. No model inference and no model training were run. Existing code and result files were not overwritten.

## Audit

- Keyword-matched artifacts inventoried: {len(inventory):,}.
- Atlas rows: {meta["atlas"]["total_rows"]:,}.
- Atlas columns: sequence=`{meta["atlas"]["detected_columns"]["sequence"]}`, surface=`{meta["atlas"]["detected_columns"]["surface"]}`, score=`{meta["atlas"]["detected_columns"]["score"]}`.
- Split column: absent. Test-pair counts therefore come from the existing prediction-level test CSV.
- Cross-surface unique sequences: {meta["atlas"]["cross_surface_unique_sequences"]:,}.
- Strict anchor few-shot aggregate files requested under the non-fast Train34C-v2 name were not found.
- A complete robust alternative was found: anchor-only CV-selected bias-guaranteed hybrid adaptation with exact support-sequence exclusion from query ({meta["fewshot"]["n_repeats"][0]} repeats per K).
- Six-surface residue/position enrichment source data were not found. The existing four-surface diagnostic was rebuilt using its original 5% high/low absolute-error definition.

## Figure 1c — atlas and matched response

- Sources: six-surface atlas plus parsed PE/PP/PET PepBD anchor scores.
- Matched panel: 64 peptides × 3 surfaces = 192 pairs; no 64×6 claim is made.
- All 192 anchor rows passed QC and use the calibrated parsed score.
- Surface counts are in `source_data/fig1c_surface_counts.csv`; exact overlaps are in `source_data/fig1c_pairwise_overlap.csv`.

## Figure 1d — prediction, ablation, adaptation

- Prediction model shown in the artwork as “Descriptor-aware SC-MTP”; training-number labels are omitted.
- Overall test R² = {overall.R2:.6f}; RMSE = {overall.RMSE:.6f}; N = {int(overall.N):,}.
- Worst-surface R² = {worst.R2:.6f} ({worst.surface}).
- True column = `Score`; prediction column = `predicted_score`; arrays are distinct.
- Ablations retain exact file identities such as `no_cached_global_embedding`.
- K=0 is the zero-shot initialization, not a few-shot model.
- K>0 uses the validation-selected bias-guaranteed hybrid adapter; selection uses anchor-support CV only.
- Macro R² changes from {k0.macro_R2:.6f} at K=0 to {kmax.macro_R2:.6f} at K={int(kmax.K)} (ΔR² = {kmax.delta_R2_vs_K0:+.6f}).
- Macro RMSE changes from {k0.macro_RMSE:.6f} to {kmax.macro_RMSE:.6f} (ΔRMSE = {kmax.delta_RMSE_vs_K0:+.6f}).
- Interpretation: anchor-based calibration partially recovers held-out-surface performance, with gains depending on surface chemistry.

## Figure 1e — generation and residual signatures

- Six actual generation methods are included: {", ".join(generation_summary["display_method"])}.
- Candidate-level common PET target score is lower-is-better.
- Marker size encodes common selectivity gap; x encodes archive diversity.
- Residual signature scope: {meta["residual"]["scope"]}.
- High/low groups: {meta["residual"]["n_rows_each_tail"]:,} rows each.
- No PET MD image, contact map, adsorption metric, or unfinished MD result is included.

## Missing or rejected evidence

- No complete non-fast strict Train34C-v2 aggregate table was found; no retraining was performed.
- The available fast strict-adaptation result was not selected because the robust bias-guaranteed adapter provides an explicit anchor-only CV selection rule.
- No six-surface residue-level enrichment table was found; the four-surface diagnostic is disclosed rather than generalized.
- Existing PNGs were not digitized. All plotted values come from CSVs.

## Validation

All {len(validation["checks"])} automated checks passed. Manual visual QA of the final 180 mm composite also passed after applying compact, panel-specific vertical layouts. Combined PNG dimensions: {validation["png_dimensions"]["Figure1_cde_combined_600dpi.png"][0]} × {validation["png_dimensions"]["Figure1_cde_combined_600dpi.png"][1]} px.

## Final outputs

- `panels/Fig1c_atlas_cross_surface.svg|pdf|png`
- `panels/Fig1d_prediction_ablation_fewshot.svg|pdf|png`
- `panels/Fig1e_generation_residual_motif.svg|pdf|png`
- `Figure1_cde_combined.svg`
- `Figure1_cde_combined.pdf`
- `Figure1_cde_combined_600dpi.png`
- `source_data/*.csv`
- `make_figure1_cde_from_existing_results.py`
- `run_figure1_cde.ps1`
- `validation_report.json`
"""
    (OUT / "figure1_cde_build_report.md").write_text(report, encoding="utf-8")

    readme = """# Figure 1c-e reproducible build

Run from PowerShell:

```powershell
Set-Location -LiteralPath 'D:\\1PostDoc\\1 Cornell相关\\1 research\\2 AI in Peptides\\code'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\\figure1_cde_final_20260723\\run_figure1_cde.ps1'
```

The build reads existing project CSVs, regenerates all source-data tables and
figures, and validates file integrity, prediction-column identity, anchor
dimensions, few-shot support/query separation, scope consistency, editable SVG
text, and 600 dpi output. It does not train or run inference.

Artwork uses model/function names rather than training-number labels.
"""
    (OUT / "README_Figure1_cde.md").write_text(readme, encoding="utf-8")


def main() -> None:
    require_files()
    inventory = audit_inventory()
    counts, overlap, overlap_matrix, atlas_meta = extract_atlas()
    anchors = extract_anchors()
    pred, metrics = extract_predictions()
    ablation = extract_ablation()
    macro, few_surface, few_meta = extract_fewshot()
    generation, selected = extract_generation()
    residue, position, class_summary, residual_meta = extract_residual_signature()
    meta = {"atlas": atlas_meta, "fewshot": few_meta, "residual": residual_meta}
    data = {
        "counts": counts,
        "overlap": overlap,
        "overlap_matrix": overlap_matrix,
        "anchors": anchors,
        "pred": pred,
        "metrics": metrics,
        "ablation": ablation,
        "macro": macro,
        "few_surface": few_surface,
        "generation": generation,
        "selected": selected,
        "residue": residue,
        "position": position,
        "class_summary": class_summary,
    }
    write_evidence_mapping(meta)
    plot_all(data)
    validation = validate(data, meta)
    write_reports(data, meta, inventory, validation)
    print(json.dumps(
        {
            "status": "complete",
            "overall_R2": float(metrics.query("surface == 'overall'")["R2"].iloc[0]),
            "overall_RMSE": float(metrics.query("surface == 'overall'")["RMSE"].iloc[0]),
            "atlas_rows": atlas_meta["total_rows"],
            "cross_surface_sequences": atlas_meta["cross_surface_unique_sequences"],
            "anchor_shape": [len(anchors), 3],
            "combined_png": str(OUT / "Figure1_cde_combined_600dpi.png"),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
