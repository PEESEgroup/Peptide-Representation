#!/usr/bin/env python3
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

METHOD_LABELS = {
    "random_control": "T42 random",
    "heuristic_hac": "T42 H/A/C heuristic",
    "train32_target_only": "T42 Train32 target",
    "response_profile": "T42 response profile",
    "calibrated_response_profile": "T42 historical shifted profile",
    "cargo_flow": "T42 CARGO-Flow",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for p in sorted(root.glob("*/train42_method_summary.csv")):
        try:
            df = pd.read_csv(p)
            if df.empty:
                continue
            row = df.iloc[0].to_dict()
            method = str(row.get("method", p.parent.name))
            row["method"] = method
            row["label"] = METHOD_LABELS.get(method, method)
            row["run_dir"] = str(p.parent)
            rows.append(row)
        except Exception as e:
            print(f"[WARN] failed to read {p}: {e}")
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError(f"No train42_method_summary.csv files found under {root}")

    # Compute lift metrics with common validation if possible.
    if "common_target_pred_mean_topN" in out.columns:
        random_row = out[out["method"] == "random_control"]
        heur_rows = out[out["method"].astype(str).str.contains("heuristic", case=False, na=False)]
        if len(random_row):
            rand_target = float(random_row.iloc[0].get("common_target_pred_mean_topN", np.nan))
            rand_sel = float(random_row.iloc[0].get("common_selectivity_gap_mean_topN", np.nan))
            rand_res = float(random_row.iloc[0].get("physchem_residual_target_pred_mean_topN", np.nan)) if "physchem_residual_target_pred_mean_topN" in out.columns else np.nan
            out["target_lift_vs_random_positive"] = rand_target - pd.to_numeric(out["common_target_pred_mean_topN"], errors="coerce")
            out["selectivity_lift_vs_random"] = pd.to_numeric(out.get("common_selectivity_gap_mean_topN", np.nan), errors="coerce") - rand_sel
        if len(heur_rows):
            # For target score lower is better, best heuristic has minimal target score.
            best_heur_target = pd.to_numeric(heur_rows["common_target_pred_mean_topN"], errors="coerce").min()
            best_heur_sel = pd.to_numeric(heur_rows.get("common_selectivity_gap_mean_topN", np.nan), errors="coerce").max()
            out["target_lift_vs_best_heur_positive"] = best_heur_target - pd.to_numeric(out["common_target_pred_mean_topN"], errors="coerce")
            out["selectivity_lift_vs_best_heur"] = pd.to_numeric(out.get("common_selectivity_gap_mean_topN", np.nan), errors="coerce") - best_heur_sel

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
