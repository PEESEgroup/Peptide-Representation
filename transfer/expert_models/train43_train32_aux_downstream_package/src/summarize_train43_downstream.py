#!/usr/bin/env python3
"""Summarize Train43 standard and strict-LOSO downstream comparisons."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd

VARIANT_ORDER = [
    "train32_baseline",
    "train32_legacy_v1",
    "train32_full_v2",
    "train32_tier_ab_v2",
    "train32_random_capacity",
]
LABELS = {
    "train32_baseline": "Train32 baseline",
    "train32_legacy_v1": "Train32 + legacy v1",
    "train32_full_v2": "Train32 + full v2",
    "train32_tier_ab_v2": "Train32 + Tier A/B v2",
    "train32_random_capacity": "Train32 + random capacity",
}
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]


def seed_from_path(path: Path):
    for part in path.parts:
        m = re.fullmatch(r"seed_(\d+)", part)
        if m:
            return int(m.group(1))
    return np.nan


def collect_standard(root: Path):
    rows = []
    surf_rows = []
    for variant in VARIANT_ORDER:
        base = root / variant
        for p in sorted(base.glob("seed_*/standard/train43_standard_aggregate.csv")):
            row = pd.read_csv(p).iloc[0].to_dict()
            row.update({
                "variant": variant,
                "label": LABELS[variant],
                "seed": seed_from_path(p),
                "run_dir": str(p.parent),
            })
            rows.append(row)
            sp = p.parent / "full_test_surface_metrics_calibrated.csv"
            if sp.exists():
                sdf = pd.read_csv(sp)
                sdf["variant"] = variant
                sdf["label"] = LABELS[variant]
                sdf["seed"] = seed_from_path(p)
                sdf["run_dir"] = str(p.parent)
                surf_rows.append(sdf)
    return pd.DataFrame(rows), (pd.concat(surf_rows, ignore_index=True) if surf_rows else pd.DataFrame())


def collect_loso(root: Path):
    rows = []
    for variant in VARIANT_ORDER:
        base = root / variant
        for p in sorted(base.glob("seed_*/LOSO_*/heldout_test_metrics_calibrated.csv")):
            surface = p.parent.name.replace("LOSO_", "")
            h = pd.read_csv(p).iloc[0].to_dict()
            seen_path = p.parent / "seen_test_metrics_calibrated.csv"
            seen = pd.read_csv(seen_path).iloc[0].to_dict() if seen_path.exists() else {}
            rows.append({
                "variant": variant,
                "label": LABELS[variant],
                "seed": seed_from_path(p),
                "heldout_surface": surface,
                "heldout_R2": float(h.get("R2", np.nan)),
                "heldout_RMSE": float(h.get("RMSE", np.nan)),
                "heldout_MAE": float(h.get("MAE", np.nan)),
                "heldout_Mean_Residual": float(h.get("Mean_Residual", np.nan)),
                "seen_R2": float(seen.get("R2", np.nan)),
                "seen_RMSE": float(seen.get("RMSE", np.nan)),
                "run_dir": str(p.parent),
            })
    return pd.DataFrame(rows)


def add_baseline_deltas(df: pd.DataFrame, metric_cols, group_cols):
    if df.empty:
        return df
    out = df.copy()
    baseline = out[out["variant"] == "train32_baseline"]
    bcols = group_cols + metric_cols
    baseline = baseline[bcols].rename(columns={c: "baseline_" + c for c in metric_cols})
    out = out.merge(baseline, on=group_cols, how="left")
    for c in metric_cols:
        if "RMSE" in c or "MAE" in c or "Residual" in c or "tail" in c.lower():
            out["gain_" + c] = out["baseline_" + c] - out[c]
        else:
            out["gain_" + c] = out[c] - out["baseline_" + c]
    return out


def summarize_standard(std: pd.DataFrame):
    if std.empty:
        return pd.DataFrame()
    metric_cols = [c for c in [
        "R2", "RMSE", "MAE", "macro_surface_R2", "worst_surface_R2", "tail_RMSE"
    ] if c in std.columns]
    rows = []
    for variant, sub in std.groupby("variant"):
        row = {"variant": variant, "label": LABELS.get(variant, variant), "n_seeds": sub["seed"].nunique()}
        for c in metric_cols:
            row[c + "_mean"] = float(pd.to_numeric(sub[c], errors="coerce").mean())
            row[c + "_std"] = float(pd.to_numeric(sub[c], errors="coerce").std())
        rows.append(row)
    out = pd.DataFrame(rows)
    out["variant_order"] = out["variant"].map({v: i for i, v in enumerate(VARIANT_ORDER)})
    return out.sort_values("variant_order").drop(columns="variant_order")


def summarize_surface(surface_df: pd.DataFrame):
    if surface_df.empty:
        return pd.DataFrame()
    rows = []
    for (variant, surface), sub in surface_df.groupby(["variant", "surface"]):
        rows.append({
            "variant": variant,
            "label": LABELS.get(variant, variant),
            "surface": surface,
            "n_seeds": sub["seed"].nunique(),
            "R2_mean": float(pd.to_numeric(sub["R2"], errors="coerce").mean()),
            "R2_std": float(pd.to_numeric(sub["R2"], errors="coerce").std()),
            "RMSE_mean": float(pd.to_numeric(sub["RMSE"], errors="coerce").mean()),
            "RMSE_std": float(pd.to_numeric(sub["RMSE"], errors="coerce").std()),
        })
    return pd.DataFrame(rows)


def summarize_loso(loso: pd.DataFrame):
    if loso.empty:
        return pd.DataFrame(), pd.DataFrame()
    per_seed_rows = []
    for (variant, seed), sub in loso.groupby(["variant", "seed"]):
        per_seed_rows.append({
            "variant": variant,
            "label": LABELS.get(variant, variant),
            "seed": seed,
            "n_surfaces": sub["heldout_surface"].nunique(),
            "mean_heldout_R2": float(sub["heldout_R2"].mean()),
            "median_heldout_R2": float(sub["heldout_R2"].median()),
            "worst_heldout_R2": float(sub["heldout_R2"].min()),
            "mean_heldout_RMSE": float(sub["heldout_RMSE"].mean()),
            "mean_abs_residual": float(np.abs(sub["heldout_Mean_Residual"]).mean()),
            "mean_seen_R2": float(sub["seen_R2"].mean()),
        })
    per_seed = pd.DataFrame(per_seed_rows)
    rows = []
    metrics = [
        "mean_heldout_R2", "median_heldout_R2", "worst_heldout_R2",
        "mean_heldout_RMSE", "mean_abs_residual", "mean_seen_R2",
    ]
    for variant, sub in per_seed.groupby("variant"):
        row = {"variant": variant, "label": LABELS.get(variant, variant), "n_seeds": sub["seed"].nunique()}
        for c in metrics:
            row[c + "_mean"] = float(sub[c].mean())
            row[c + "_std"] = float(sub[c].std())
        rows.append(row)
    macro = pd.DataFrame(rows)
    macro["variant_order"] = macro["variant"].map({v: i for i, v in enumerate(VARIANT_ORDER)})
    macro = macro.sort_values("variant_order").drop(columns="variant_order")
    return per_seed, macro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out_dir", default="")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out_dir) if args.out_dir else root / "summary"
    out.mkdir(parents=True, exist_ok=True)

    std, surface = collect_standard(root)
    loso = collect_loso(root)
    if not std.empty:
        std = add_baseline_deltas(
            std,
            [c for c in ["R2", "RMSE", "worst_surface_R2", "tail_RMSE"] if c in std.columns],
            ["seed"],
        )
    if not loso.empty:
        loso = add_baseline_deltas(
            loso,
            ["heldout_R2", "heldout_RMSE", "heldout_Mean_Residual"],
            ["seed", "heldout_surface"],
        )

    std_summary = summarize_standard(std)
    surface_summary = summarize_surface(surface)
    loso_seed, loso_summary = summarize_loso(loso)

    std.to_csv(out / "train43_standard_by_run.csv", index=False)
    std_summary.to_csv(out / "train43_standard_summary.csv", index=False)
    surface.to_csv(out / "train43_standard_surface_by_run.csv", index=False)
    surface_summary.to_csv(out / "train43_standard_surface_summary.csv", index=False)
    loso.to_csv(out / "train43_loso_by_surface_run.csv", index=False)
    loso_seed.to_csv(out / "train43_loso_by_seed.csv", index=False)
    loso_summary.to_csv(out / "train43_loso_summary.csv", index=False)

    # Compact comparison table.
    compact = std_summary.copy()
    if not loso_summary.empty:
        compact = compact.merge(loso_summary, on=["variant", "label"], how="outer", suffixes=("_standard", "_loso"))
    compact.to_csv(out / "train43_compact_comparison.csv", index=False)

    print("\n===== Train43 standard summary =====")
    print(std_summary.round(6).to_string(index=False) if not std_summary.empty else "No completed standard runs.")
    print("\n===== Train43 strict LOSO summary =====")
    print(loso_summary.round(6).to_string(index=False) if not loso_summary.empty else "No completed LOSO runs.")
    print("\nSaved summaries to:", out)


if __name__ == "__main__":
    main()
