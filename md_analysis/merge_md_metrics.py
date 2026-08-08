#!/usr/bin/env python3
"""Merge per-replica PET MD metrics and summarize by peptide."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(root.rglob("adsorption_metrics.csv"))
    if not files:
        raise SystemExit(f"No adsorption_metrics.csv files found under {root}")

    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df.to_csv(out / "PET_MD_pilot_all_replicas.csv", index=False)

    summary = (
        df.groupby(["peptide_id", "Sequence"], dropna=False)
        .agg(
            n_replicas=("replica", "count"),
            adsorbed_fraction_mean=("adsorbed_fraction", "mean"),
            adsorbed_fraction_sd=("adsorbed_fraction", "std"),
            adsorbed_fraction_last_mean=("adsorbed_fraction_last_window", "mean"),
            mean_contacts=("mean_contacts", "mean"),
            mean_contacts_last_window=("mean_contacts_last_window", "mean"),
            longest_contact_ns_mean=("longest_continuous_contact_ns", "mean"),
            mean_min_distance_nm=("mean_min_distance_nm", "mean"),
        )
        .reset_index()
        .sort_values(
            ["adsorbed_fraction_last_mean", "mean_contacts_last_window"],
            ascending=[False, False],
        )
    )
    summary.to_csv(out / "PET_MD_pilot_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
