#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd


def csv_list(x: str) -> List[str]:
    return [v.strip() for v in x.split(",") if v.strip()]


def read_one(path: Path) -> Dict:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return {}
        df = pd.read_csv(path)
        return df.iloc[0].to_dict() if not df.empty else {}
    except Exception:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--surfaces", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    rows = []
    for variant in csv_list(args.variants):
        for seed in [int(x) for x in csv_list(args.seeds)]:
            for surface in csv_list(args.surfaces):
                d = root / variant / ("seed_%d" % seed) / ("LOSO_%s" % surface)
                final = d / "heldout_test_metrics_calibrated.csv"
                hist = d / "train43_history.csv"
                seen = d / "seen_test_metrics_calibrated.csv"
                status = "not_started"
                epoch = 0
                held = {}
                seen_m = {}
                if final.exists() and final.stat().st_size > 0:
                    status = "complete"
                    held = read_one(final)
                    seen_m = read_one(seen)
                elif hist.exists() and hist.stat().st_size > 0:
                    status = "partial"
                    try:
                        h = pd.read_csv(hist)
                        epoch = int(h["epoch"].max()) if "epoch" in h and len(h) else 0
                    except Exception:
                        pass
                rows.append({
                    "variant": variant,
                    "seed": seed,
                    "surface": surface,
                    "status": status,
                    "last_epoch": epoch,
                    "heldout_R2": held.get("R2"),
                    "heldout_RMSE": held.get("RMSE"),
                    "seen_R2": seen_m.get("R2"),
                    "run_dir": str(d),
                })
    df = pd.DataFrame(rows)
    order = {"complete": 0, "partial": 1, "not_started": 2}
    df["_order"] = df["status"].map(order)
    df = df.sort_values(["_order", "variant", "seed", "surface"]).drop(columns="_order")
    print(df.round(5).to_string(index=False))
    print("\nStatus counts:")
    print(df["status"].value_counts(dropna=False).to_string())
    if args.out:
        p = Path(args.out).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)


if __name__ == "__main__":
    main()
