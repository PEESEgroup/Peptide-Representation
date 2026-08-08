#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SURFACE_ORDER = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
EXPERIMENT_ORDER = [
    "Train36A_baseline_no_aux",
    "Train36B_best_aux_freeze5",
    "Train36C_best_aux_fullFT",
    "Train36D_topkavg_aux_freeze5",
    "Train36E_experts_only_freeze5",
    "Train36F_random_aux_control",
]


def parse_csv_list(s: str) -> List[str]:
    if s is None:
        return []
    return [x.strip() for x in str(s).split(",") if x.strip()]


def parse_int_list(s: str) -> List[int]:
    return sorted({int(x.strip()) for x in str(s).split(",") if str(x).strip()})


def stable_hash(text: str) -> int:
    return int(sum((i + 1) * ord(ch) for i, ch in enumerate(str(text))) % 1000003)


def infer_exp_seed_surface(path: Path, root: Path) -> Tuple[str, str, str]:
    rel = path.relative_to(root)
    parts = rel.parts
    exp = parts[0] if len(parts) > 0 else ""
    seed = ""
    surface = ""
    for part in parts:
        if part.startswith("seed_"):
            seed = part.replace("seed_", "")
        m = re.match(r"LOSO_([A-Z0-9]+)$", part)
        if m:
            surface = m.group(1)
    if not surface:
        m = re.search(r"predicted_scores_LOSO_([A-Z0-9]+)\.csv$", path.name)
        if m:
            surface = m.group(1)
    return exp, seed, surface


def compute_metrics(y_true, y_pred, spearman_sample: int = 100000, seed: int = 42) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(p)
    y = y[mask]
    p = p[mask]
    if len(y) == 0:
        return {
            "N": 0,
            "R2": np.nan,
            "RMSE": np.nan,
            "MAE": np.nan,
            "Mean_Residual": np.nan,
            "Median_Abs_Error": np.nan,
            "Spearman": np.nan,
        }
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if len(y) > spearman_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), size=spearman_sample, replace=False)
        yy, pp = y[idx], p[idx]
    else:
        yy, pp = y, p
    if len(yy) > 2 and np.std(pp) > 1e-12 and np.std(yy) > 1e-12:
        spearman = float(pd.Series(yy).rank().corr(pd.Series(pp).rank()))
    else:
        spearman = np.nan
    return {
        "N": int(len(y)),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "Mean_Residual": float(np.mean(err)),
        "Median_Abs_Error": float(np.median(np.abs(err))),
        "Spearman": spearman,
    }


def fit_oracle_affine(y, p) -> Tuple[float, float]:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    A = np.column_stack([p, np.ones_like(p)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0]), float(coef[1])


def select_prediction_quantile(pred: np.ndarray, k: int, rng: np.random.Generator, jitter_frac: float = 0.003) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    n = len(pred)
    k = min(int(k), max(n - 1, 0))
    if k <= 0:
        return np.array([], dtype=int)
    order = np.argsort(pred)
    qs = np.linspace(0.02, 0.98, k)
    selected: List[int] = []
    used = set()
    for q in qs:
        j = int(round(q * (n - 1)))
        span = max(1, int(jitter_frac * n))
        lo = max(0, j - span)
        hi = min(n - 1, j + span)
        cand = int(order[int(rng.integers(lo, hi + 1))])
        if cand in used:
            cand = int(order[j])
        if cand in used:
            for off in range(1, n):
                found = False
                for jj in (j - off, j + off):
                    if 0 <= jj < n:
                        cc = int(order[jj])
                        if cc not in used:
                            cand = cc
                            found = True
                            break
                if found:
                    break
        selected.append(cand)
        used.add(cand)
    return np.asarray(selected[:k], dtype=int)


def build_anchor_panel_rows(
    df: pd.DataFrame,
    mask: np.ndarray,
    anchor_idx_local: np.ndarray,
    exp: str,
    seed: str,
    surface: str,
    K: int,
    repeat: int,
    pred_col: str,
) -> List[Dict]:
    rows = []
    idx_global = np.where(mask)[0][anchor_idx_local]
    for rank, gi in enumerate(idx_global, start=1):
        seq = df["Sequence"].iloc[gi] if "Sequence" in df.columns else ""
        y = float(df["Score"].iloc[gi])
        p = float(df[pred_col].iloc[gi])
        rows.append({
            "experiment": exp,
            "seed": seed,
            "surface": surface,
            "K": int(K),
            "repeat": int(repeat),
            "anchor_rank": int(rank),
            "Sequence": str(seq),
            "Score": y,
            "predicted_score": p,
            "anchor_residual": y - p,
        })
    return rows


def analyze_one_prediction_file(path: Path, root: Path, args) -> Tuple[List[Dict], List[Dict]]:
    exp, seed, surface = infer_exp_seed_surface(path, root)
    experiments = set(parse_csv_list(args.experiments))
    if experiments and exp not in experiments:
        return [], []
    if surface and args.surfaces:
        allowed_surfaces = set(parse_csv_list(args.surfaces))
        if surface not in allowed_surfaces:
            return [], []

    df = pd.read_csv(path)
    if "Score" not in df.columns or args.pred_col not in df.columns:
        print(f"[skip] {path}: missing Score or {args.pred_col}")
        return [], []

    y_all = pd.to_numeric(df["Score"], errors="coerce").to_numpy(np.float64)
    p_all = pd.to_numeric(df[args.pred_col], errors="coerce").to_numpy(np.float64)
    valid = np.isfinite(y_all) & np.isfinite(p_all)
    y = y_all[valid]
    p = p_all[valid]
    if len(y) < args.min_total:
        print(f"[skip] {path}: too few valid rows ({len(y)})")
        return [], []

    rows: List[Dict] = []
    anchor_rows: List[Dict] = []

    raw_m = compute_metrics(y, p, spearman_sample=args.spearman_sample, seed=args.seed)
    rows.append({
        "experiment": exp,
        "seed": seed,
        "surface": surface,
        "K": 0,
        "repeat": 0,
        "strategy": "raw_zero_shot",
        "method": "raw",
        "bias_b": 0.0,
        "a": 1.0,
        "N_anchor": 0,
        "N_query": int(len(y)),
        "pred_file": str(path),
        **raw_m,
    })

    a_oracle, b_oracle = fit_oracle_affine(y, p)
    oracle_m = compute_metrics(y, a_oracle * p + b_oracle, spearman_sample=args.spearman_sample, seed=args.seed)
    rows.append({
        "experiment": exp,
        "seed": seed,
        "surface": surface,
        "K": -1,
        "repeat": 0,
        "strategy": "oracle",
        "method": "oracle_affine_diagnostic_only",
        "bias_b": b_oracle,
        "a": a_oracle,
        "N_anchor": int(len(y)),
        "N_query": int(len(y)),
        "pred_file": str(path),
        **oracle_m,
    })

    k_values = parse_int_list(args.k_values)
    panel_ks = set(parse_int_list(args.save_anchor_panels_k))
    for K in k_values:
        if K <= 0 or K >= len(y):
            continue
        for rep in range(args.n_repeats):
            rng = np.random.default_rng(
                int(args.seed) + 1009 * rep + 17 * K + stable_hash(exp + surface + seed)
            )
            anchor_idx = select_prediction_quantile(p, K, rng, jitter_frac=float(args.quantile_jitter_frac))
            if len(anchor_idx) < 1:
                continue
            query_mask = np.ones(len(y), dtype=bool)
            query_mask[anchor_idx] = False
            if query_mask.sum() < args.min_query:
                continue
            y_anchor = y[anchor_idx]
            p_anchor = p[anchor_idx]
            bias_b = float(np.mean(y_anchor - p_anchor))
            y_query = y[query_mask]
            p_query = p[query_mask]
            pred_cal = p_query + bias_b
            met = compute_metrics(y_query, pred_cal, spearman_sample=args.spearman_sample, seed=args.seed + rep)
            rows.append({
                "experiment": exp,
                "seed": seed,
                "surface": surface,
                "K": int(K),
                "repeat": int(rep),
                "strategy": "prediction_quantile",
                "method": "bias",
                "bias_b": bias_b,
                "a": 1.0,
                "N_anchor": int(len(anchor_idx)),
                "N_query": int(query_mask.sum()),
                "anchor_score_mean": float(np.mean(y_anchor)),
                "anchor_score_std": float(np.std(y_anchor, ddof=1)) if len(y_anchor) > 1 else 0.0,
                "anchor_pred_mean": float(np.mean(p_anchor)),
                "anchor_pred_std": float(np.std(p_anchor, ddof=1)) if len(p_anchor) > 1 else 0.0,
                "anchor_residual_std": float(np.std(y_anchor - p_anchor, ddof=1)) if len(y_anchor) > 1 else 0.0,
                "pred_file": str(path),
                **met,
            })
            if rep == 0 and K in panel_ks:
                anchor_rows.extend(build_anchor_panel_rows(df, valid, anchor_idx, exp, seed, surface, K, rep, args.pred_col))
    return rows, anchor_rows


def summarize(long_df: pd.DataFrame, out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    long_df.to_csv(out_dir / "train37C_formal_long.csv", index=False)

    surface_rows = []
    group_cols = ["experiment", "surface", "K", "strategy", "method"]
    for keys, sub in long_df.groupby(group_cols, dropna=False):
        exp, surface, K, strategy, method = keys
        surface_rows.append({
            "experiment": exp,
            "surface": surface,
            "K": int(K),
            "strategy": strategy,
            "method": method,
            "n_repeats": int(sub["repeat"].nunique()),
            "mean_R2": float(sub["R2"].mean()),
            "std_R2": float(sub["R2"].std()) if len(sub) > 1 else 0.0,
            "mean_RMSE": float(sub["RMSE"].mean()),
            "std_RMSE": float(sub["RMSE"].std()) if len(sub) > 1 else 0.0,
            "mean_MAE": float(sub["MAE"].mean()),
            "mean_abs_residual": float(np.mean(np.abs(sub["Mean_Residual"].to_numpy(float)))),
            "mean_residual": float(sub["Mean_Residual"].mean()),
            "mean_Spearman": float(sub["Spearman"].mean()),
            "mean_bias_b": float(sub["bias_b"].mean()),
            "std_bias_b": float(sub["bias_b"].std()) if len(sub) > 1 else 0.0,
            "mean_N_query": float(sub["N_query"].mean()),
            "mean_N_anchor": float(sub["N_anchor"].mean()),
        })
    surf = pd.DataFrame(surface_rows)
    surf = surf.sort_values(["experiment", "K", "surface", "method"]).reset_index(drop=True)
    surf.to_csv(out_dir / "train37C_formal_surface_summary.csv", index=False)

    macro_rows = []
    for keys, sub in surf.groupby(["experiment", "K", "strategy", "method"], dropna=False):
        exp, K, strategy, method = keys
        macro_rows.append({
            "experiment": exp,
            "K": int(K),
            "strategy": strategy,
            "method": method,
            "n_surfaces": int(len(sub)),
            "macro_R2": float(sub["mean_R2"].mean()),
            "worst_surface_R2": float(sub["mean_R2"].min()),
            "macro_RMSE": float(sub["mean_RMSE"].mean()),
            "macro_MAE": float(sub["mean_MAE"].mean()),
            "macro_abs_residual": float(sub["mean_abs_residual"].mean()),
            "macro_Spearman": float(sub["mean_Spearman"].mean()),
            "macro_bias_b": float(sub["mean_bias_b"].mean()),
            "mean_N_query": float(sub["mean_N_query"].mean()),
            "mean_N_anchor": float(sub["mean_N_anchor"].mean()),
        })
    macro = pd.DataFrame(macro_rows)
    if not macro.empty:
        macro = macro.sort_values(["macro_R2", "macro_RMSE"], ascending=[False, True]).reset_index(drop=True)
    macro.to_csv(out_dir / "train37C_formal_macro.csv", index=False)

    report_rows = []
    for exp in sorted(macro["experiment"].unique(), key=lambda x: EXPERIMENT_ORDER.index(x) if x in EXPERIMENT_ORDER else 999):
        sub = macro[macro["experiment"] == exp].copy()
        desired = [
            (0, "raw", "raw_zero_shot", "Raw zero-shot"),
            (4, "bias", "prediction_quantile", "K=4 bias"),
            (8, "bias", "prediction_quantile", "K=8 bias"),
            (16, "bias", "prediction_quantile", "K=16 bias"),
            (32, "bias", "prediction_quantile", "K=32 bias"),
            (64, "bias", "prediction_quantile", "K=64 bias"),
            (-1, "oracle_affine_diagnostic_only", "oracle", "Oracle affine upper bound"),
        ]
        for K, method, strategy, label in desired:
            hit = sub[(sub["K"] == K) & (sub["method"] == method) & (sub["strategy"] == strategy)]
            if hit.empty:
                continue
            row = hit.iloc[0].to_dict()
            row["report_label"] = label
            report_rows.append(row)
    report = pd.DataFrame(report_rows)
    if not report.empty:
        report = report[["experiment", "report_label", "K", "method", "strategy", "n_surfaces", "macro_R2", "worst_surface_R2", "macro_RMSE", "macro_MAE", "macro_abs_residual", "macro_Spearman", "macro_bias_b", "mean_N_query", "mean_N_anchor"]]
    report.to_csv(out_dir / "train37C_main_report_table.csv", index=False)
    return surf, macro, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Train36 LOSO output root")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pred_col", default="predicted_score")
    ap.add_argument("--experiments", default="")
    ap.add_argument("--surfaces", default="PE,PP,PET,PVC,NYLON,PMMA")
    ap.add_argument("--k_values", default="4,8,16,32,64")
    ap.add_argument("--n_repeats", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_total", type=int, default=100)
    ap.add_argument("--min_query", type=int, default=100)
    ap.add_argument("--spearman_sample", type=int, default=100000)
    ap.add_argument("--quantile_jitter_frac", type=float, default=0.003)
    ap.add_argument("--save_anchor_panels_k", default="32,64")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(root.rglob("predicted_scores_LOSO_*.csv"))
    print(f"[Train37C formal] root={root}")
    print(f"[Train37C formal] prediction files found: {len(pred_files)}")
    if not pred_files:
        raise RuntimeError(f"No predicted_scores_LOSO_*.csv found under {root}")

    all_rows: List[Dict] = []
    all_anchor_rows: List[Dict] = []
    for i, p in enumerate(pred_files, start=1):
        exp, seed, surface = infer_exp_seed_surface(p, root)
        experiments = set(parse_csv_list(args.experiments))
        surfaces = set(parse_csv_list(args.surfaces))
        if experiments and exp not in experiments:
            continue
        if surfaces and surface not in surfaces:
            continue
        print(f"[{i}/{len(pred_files)}] exp={exp} seed={seed} surface={surface} path={p}")
        rows, anchor_rows = analyze_one_prediction_file(p, root, args)
        all_rows.extend(rows)
        all_anchor_rows.extend(anchor_rows)

    if not all_rows:
        raise RuntimeError("No Train37C rows generated. Check --experiments, --surfaces, and --pred_col.")

    long_df = pd.DataFrame(all_rows)
    surf, macro, report = summarize(long_df, out_dir)

    if all_anchor_rows:
        anchors = pd.DataFrame(all_anchor_rows)
        anchors.to_csv(out_dir / "train37C_anchor_manifest.csv", index=False)
        for K in parse_int_list(args.save_anchor_panels_k):
            anchors[anchors["K"] == K].to_csv(out_dir / f"train37C_anchor_panel_K{K}.csv", index=False)

    config = vars(args).copy()
    config["root"] = str(root)
    config["out_dir"] = str(out_dir)
    with open(out_dir / "train37C_formal_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n===== Train37C formal main report table =====")
    if not report.empty:
        print(report.round(5).to_string(index=False))
    else:
        print("[WARN] main report table is empty")
    print(f"\nSaved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
