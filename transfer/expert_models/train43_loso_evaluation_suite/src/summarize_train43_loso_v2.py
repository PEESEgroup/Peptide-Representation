#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
CLEAN_UNSEEN = ["PE", "PET", "PVC", "PMMA"]
EXTERNAL_EXPOSURE = ["PP", "NYLON"]
LABELS = {
    "train32_baseline": "Train32 baseline",
    "train32_legacy_v1": "Train32 + legacy v1",
    "train32_full_v2": "Train32 + full v2",
    "train32_tier_ab_v2": "Train32 + Tier A/B v2",
    "train32_random_capacity": "Train32 + random capacity",
}


def safe_df(path: Path) -> pd.DataFrame:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def safe_one(path: Path) -> Dict:
    df = safe_df(path)
    return df.iloc[0].to_dict() if len(df) else {}


def tail_rmse(path: Path) -> float:
    df = safe_df(path)
    if df.empty or "RMSE" not in df.columns:
        return float("nan")
    vals = pd.to_numeric(df["RMSE"], errors="coerce")
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan")
    if len(vals) == 1:
        return float(vals.iloc[0])
    return float(np.mean([vals.iloc[0], vals.iloc[-1]]))


def parse_run(path: Path, root: Path) -> Optional[Tuple[str, int, str, Path]]:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return None
    parts = rel.parts
    if len(parts) < 4:
        return None
    variant = parts[0]
    if not parts[1].startswith("seed_") or not parts[2].startswith("LOSO_"):
        return None
    seed = int(parts[1].replace("seed_", ""))
    surface = parts[2].replace("LOSO_", "")
    return variant, seed, surface, root / parts[0] / parts[1] / parts[2]


def ci95(x: pd.Series) -> float:
    v = pd.to_numeric(x, errors="coerce").dropna().to_numpy(float)
    if len(v) <= 1:
        return 0.0
    return float(1.96 * np.std(v, ddof=1) / math.sqrt(len(v)))


def write(df: pd.DataFrame, path: Path, columns: List[str]) -> None:
    if df.empty and len(df.columns) == 0:
        df = pd.DataFrame(columns=columns)
    df.to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    out = Path(args.out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in sorted(root.rglob("heldout_test_metrics_calibrated.csv")):
        parsed = parse_run(p, root)
        if parsed is None:
            continue
        variant, seed, surface, d = parsed
        held = safe_one(p)
        held_u = safe_one(d / "heldout_test_metrics_uncalibrated.csv")
        seen = safe_one(d / "seen_test_metrics_calibrated.csv")
        seen_u = safe_one(d / "seen_test_metrics_uncalibrated.csv")
        config = {}
        cfg_path = d / "train43_config.json"
        if cfg_path.exists():
            try:
                config = json.loads(cfg_path.read_text())
            except Exception:
                pass
        is_v2 = variant in {"train32_full_v2", "train32_tier_ab_v2"}
        rows.append({
            "variant": variant,
            "label": LABELS.get(variant, variant),
            "seed": seed,
            "heldout_surface": surface,
            "material_unseen_clean": surface in CLEAN_UNSEEN,
            "external_aux_pretraining_overlap": bool(is_v2 and surface in EXTERNAL_EXPOSURE),
            "heldout_R2": held.get("R2"),
            "heldout_RMSE": held.get("RMSE"),
            "heldout_MAE": held.get("MAE"),
            "heldout_Mean_Residual": held.get("Mean_Residual"),
            "heldout_R2_uncalibrated": held_u.get("R2"),
            "heldout_RMSE_uncalibrated": held_u.get("RMSE"),
            "seen_R2": seen.get("R2"),
            "seen_RMSE": seen.get("RMSE"),
            "seen_R2_uncalibrated": seen_u.get("R2"),
            "tail_RMSE": tail_rmse(d / "heldout_score_bins_calibrated.csv"),
            "epochs": config.get("epochs"),
            "freeze_epochs": config.get("freeze_epochs"),
            "run_dir": str(d),
        })

    run = pd.DataFrame(rows)
    numeric = [
        "heldout_R2", "heldout_RMSE", "heldout_MAE", "heldout_Mean_Residual",
        "heldout_R2_uncalibrated", "heldout_RMSE_uncalibrated", "seen_R2",
        "seen_RMSE", "seen_R2_uncalibrated", "tail_RMSE",
    ]
    for c in numeric:
        if c in run:
            run[c] = pd.to_numeric(run[c], errors="coerce")

    write(run, out / "train43_loso_by_run.csv", ["variant", "seed", "heldout_surface"])

    seed_rows = []
    if not run.empty:
        for (variant, label, seed), sub in run.groupby(["variant", "label", "seed"]):
            seed_rows.append({
                "variant": variant,
                "label": label,
                "seed": seed,
                "n_surfaces": int(sub["heldout_surface"].nunique()),
                "mean_heldout_R2": float(sub["heldout_R2"].mean()),
                "median_heldout_R2": float(sub["heldout_R2"].median()),
                "worst_heldout_R2": float(sub["heldout_R2"].min()),
                "mean_heldout_RMSE": float(sub["heldout_RMSE"].mean()),
                "mean_abs_residual": float(np.mean(np.abs(sub["heldout_Mean_Residual"]))),
                "mean_seen_R2": float(sub["seen_R2"].mean()),
                "mean_tail_RMSE": float(sub["tail_RMSE"].mean()),
            })
    by_seed = pd.DataFrame(seed_rows)
    write(by_seed, out / "train43_loso_by_seed.csv", ["variant", "label", "seed"])

    variant_rows = []
    if not by_seed.empty:
        for (variant, label), sub in by_seed.groupby(["variant", "label"]):
            variant_rows.append({
                "variant": variant,
                "label": label,
                "n_seeds": int(sub["seed"].nunique()),
                "mean_heldout_R2": float(sub["mean_heldout_R2"].mean()),
                "mean_heldout_R2_ci95": ci95(sub["mean_heldout_R2"]),
                "worst_heldout_R2_mean": float(sub["worst_heldout_R2"].mean()),
                "mean_heldout_RMSE": float(sub["mean_heldout_RMSE"].mean()),
                "mean_abs_residual": float(sub["mean_abs_residual"].mean()),
                "mean_seen_R2": float(sub["mean_seen_R2"].mean()),
                "mean_tail_RMSE": float(sub["mean_tail_RMSE"].mean()),
            })
    variant_summary = pd.DataFrame(variant_rows)
    if not variant_summary.empty:
        variant_summary = variant_summary.sort_values("mean_heldout_R2", ascending=False)
    write(variant_summary, out / "train43_loso_variant_summary.csv", ["variant", "label"])

    surf_rows = []
    if not run.empty:
        for (variant, label, surface), sub in run.groupby(["variant", "label", "heldout_surface"]):
            surf_rows.append({
                "variant": variant,
                "label": label,
                "heldout_surface": surface,
                "n_seeds": int(sub["seed"].nunique()),
                "R2_mean": float(sub["heldout_R2"].mean()),
                "R2_std": float(sub["heldout_R2"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "R2_ci95": ci95(sub["heldout_R2"]),
                "RMSE_mean": float(sub["heldout_RMSE"].mean()),
                "seen_R2_mean": float(sub["seen_R2"].mean()),
                "tail_RMSE_mean": float(sub["tail_RMSE"].mean()),
                "material_unseen_clean": surface in CLEAN_UNSEEN,
                "external_aux_pretraining_overlap": bool(
                    variant in {"train32_full_v2", "train32_tier_ab_v2"}
                    and surface in EXTERNAL_EXPOSURE
                ),
            })
    surface_summary = pd.DataFrame(surf_rows)
    write(surface_summary, out / "train43_loso_surface_summary.csv", ["variant", "heldout_surface"])

    # Matched deltas versus baseline by identical seed and heldout surface.
    delta = pd.DataFrame()
    if not run.empty:
        base = run[run["variant"] == "train32_baseline"][[
            "seed", "heldout_surface", "heldout_R2", "heldout_RMSE", "seen_R2", "tail_RMSE"
        ]].rename(columns={
            "heldout_R2": "baseline_R2",
            "heldout_RMSE": "baseline_RMSE",
            "seen_R2": "baseline_seen_R2",
            "tail_RMSE": "baseline_tail_RMSE",
        })
        others = run[run["variant"] != "train32_baseline"].merge(
            base, on=["seed", "heldout_surface"], how="inner"
        )
        if not others.empty:
            others["delta_R2_vs_baseline"] = others["heldout_R2"] - others["baseline_R2"]
            others["delta_RMSE_improvement_vs_baseline"] = others["baseline_RMSE"] - others["heldout_RMSE"]
            others["delta_seen_R2_vs_baseline"] = others["seen_R2"] - others["baseline_seen_R2"]
            others["delta_tail_RMSE_improvement_vs_baseline"] = others["baseline_tail_RMSE"] - others["tail_RMSE"]
            delta = others
    write(delta, out / "train43_loso_matched_deltas_vs_baseline.csv", ["variant", "seed", "heldout_surface"])

    def matched_contrast(a: str, b: str, name: str) -> pd.DataFrame:
        if run.empty:
            return pd.DataFrame()
        cols = ["seed", "heldout_surface", "heldout_R2", "heldout_RMSE", "seen_R2", "tail_RMSE"]
        aa = run[run["variant"] == a][cols].copy()
        bb = run[run["variant"] == b][cols].copy()
        m = aa.merge(bb, on=["seed", "heldout_surface"], suffixes=("_a", "_b"))
        if m.empty:
            return m
        m["contrast"] = name
        m["variant_a"] = a
        m["variant_b"] = b
        m["delta_R2_a_minus_b"] = m["heldout_R2_a"] - m["heldout_R2_b"]
        m["delta_RMSE_improvement_a_minus_b"] = m["heldout_RMSE_b"] - m["heldout_RMSE_a"]
        m["delta_seen_R2_a_minus_b"] = m["seen_R2_a"] - m["seen_R2_b"]
        return m

    knowledge = matched_contrast(
        "train32_full_v2", "train32_random_capacity", "full_v2_minus_random_capacity"
    )
    evidence = matched_contrast(
        "train32_full_v2", "train32_tier_ab_v2", "full_v2_minus_tier_ab_v2"
    )
    legacy = matched_contrast(
        "train32_full_v2", "train32_legacy_v1", "full_v2_minus_legacy_v1"
    )
    write(knowledge, out / "train43_loso_knowledge_vs_capacity.csv", ["contrast", "seed", "heldout_surface"])
    write(evidence, out / "train43_loso_evidence_quality.csv", ["contrast", "seed", "heldout_surface"])
    write(legacy, out / "train43_loso_v2_vs_legacy.csv", ["contrast", "seed", "heldout_surface"])

    clean = run[run["heldout_surface"].isin(CLEAN_UNSEEN)].copy() if not run.empty else pd.DataFrame()
    clean_rows = []
    if not clean.empty:
        for (variant, label, seed), sub in clean.groupby(["variant", "label", "seed"]):
            clean_rows.append({
                "variant": variant,
                "label": label,
                "seed": seed,
                "n_surfaces": int(sub["heldout_surface"].nunique()),
                "mean_heldout_R2": float(sub["heldout_R2"].mean()),
                "worst_heldout_R2": float(sub["heldout_R2"].min()),
                "mean_heldout_RMSE": float(sub["heldout_RMSE"].mean()),
                "mean_seen_R2": float(sub["seen_R2"].mean()),
            })
    clean_seed = pd.DataFrame(clean_rows)
    clean_summary = pd.DataFrame()
    if not clean_seed.empty:
        clean_summary = clean_seed.groupby(["variant", "label"], as_index=False).agg(
            n_seeds=("seed", "nunique"),
            mean_heldout_R2=("mean_heldout_R2", "mean"),
            worst_heldout_R2_mean=("worst_heldout_R2", "mean"),
            mean_heldout_RMSE=("mean_heldout_RMSE", "mean"),
            mean_seen_R2=("mean_seen_R2", "mean"),
        ).sort_values("mean_heldout_R2", ascending=False)
    write(clean_summary, out / "train43_loso_clean_material_unseen_summary.csv", ["variant", "label"])

    report = {
        "root": str(root),
        "n_complete_runs": int(len(run)),
        "variants": sorted(run["variant"].unique().tolist()) if not run.empty else [],
        "seeds": sorted([int(x) for x in run["seed"].unique()]) if not run.empty else [],
        "surfaces": sorted(run["heldout_surface"].unique().tolist()) if not run.empty else [],
        "clean_material_unseen_surfaces": CLEAN_UNSEEN,
        "external_pretraining_transfer_surfaces": EXTERNAL_EXPOSURE,
    }
    (out / "train43_loso_summary_report.json").write_text(json.dumps(report, indent=2))

    print("\n===== Train43 LOSO variant summary =====")
    print(variant_summary.round(5).to_string(index=False) if not variant_summary.empty else "No complete runs.")
    print("\n===== Clean material-unseen summary (PE/PET/PVC/PMMA) =====")
    print(clean_summary.round(5).to_string(index=False) if not clean_summary.empty else "No complete clean-unseen grid.")
    print("\nWrote LOSO summaries to:", out)


if __name__ == "__main__":
    main()
