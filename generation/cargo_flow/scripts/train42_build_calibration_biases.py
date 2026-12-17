#!/usr/bin/env python3
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor_csv", required=True, help="CSV with surface and anchor_residual, or Score and predicted_score columns.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--surface_col", default="surface")
    ap.add_argument("--residual_col", default="anchor_residual")
    ap.add_argument("--score_col", default="Score")
    ap.add_argument("--pred_col", default="predicted_score")
    args = ap.parse_args()
    df = pd.read_csv(args.anchor_csv)
    if args.surface_col not in df.columns:
        raise ValueError(f"Missing surface column: {args.surface_col}")
    df[args.surface_col] = df[args.surface_col].astype(str).str.upper().str.strip()
    if args.residual_col in df.columns:
        df["_resid"] = pd.to_numeric(df[args.residual_col], errors="coerce")
    elif args.score_col in df.columns and args.pred_col in df.columns:
        df["_resid"] = pd.to_numeric(df[args.score_col], errors="coerce") - pd.to_numeric(df[args.pred_col], errors="coerce")
    else:
        raise ValueError("Need anchor_residual column or Score + predicted_score columns.")
    df = df.dropna(subset=["_resid"])
    bias = df.groupby(args.surface_col)["_resid"].mean().to_dict()
    counts = df.groupby(args.surface_col)["_resid"].size().to_dict()
    payload = {
        "bias_by_surface": {k: float(v) for k, v in bias.items()},
        "n_by_surface": {k: int(v) for k, v in counts.items()},
        "source": str(Path(args.anchor_csv).resolve()),
        "note": "Historical source-scale residuals only. Incompatible with normalised generation outputs.",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
