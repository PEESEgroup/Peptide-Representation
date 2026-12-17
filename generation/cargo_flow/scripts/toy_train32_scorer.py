#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np

SURFACE_BIAS = {
    "PE": -24.0,
    "PP": -21.0,
    "PET": -28.0,
    "PVC": -25.0,
    "NYLON": -30.0,
    "PMMA": -22.0,
}
HYDRO = set("AILMFWYV")
AROM = set("FWYH")
POS = set("KRH")
NEG = set("DE")


def stable_noise(seq, surf):
    x = sum((i + 1) * ord(c) for i, c in enumerate(seq + surf)) % 997
    return (x / 997.0 - 0.5) * 1.5


def score(seq, surf):
    seq = str(seq).upper().strip()
    L = max(len(seq), 1)
    hydro = sum(a in HYDRO for a in seq) / L
    arom = sum(a in AROM for a in seq) / L
    charge = (sum(a in POS for a in seq) - sum(a in NEG for a in seq)) / L
    base = SURFACE_BIAS.get(str(surf).upper(), -25.0)
    if surf.upper() in ["PE", "PP", "PVC"]:
        val = base - 16 * hydro - 5 * arom + 2.0 * abs(charge)
    elif surf.upper() in ["PET", "PMMA"]:
        val = base - 9 * hydro - 14 * arom + 1.0 * abs(charge)
    elif surf.upper() == "NYLON":
        val = base - 7 * hydro - 4 * arom - 4 * (sum(a in POS | NEG for a in seq) / L)
    else:
        val = base - 8 * hydro - 8 * arom
    return val + stable_noise(seq, surf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.input)
    if "surface" not in df.columns:
        df["surface"] = "PET"
    df["Sequence"] = df["Sequence"].astype(str).str.upper().str.strip()
    df["surface"] = df["surface"].astype(str).str.upper().str.strip()
    df["predicted_score"] = [score(s, surf) for s, surf in zip(df["Sequence"], df["surface"])]
    # Synthetic dimensionless fixtures for exercising the CSV interface only.
    df["z_pred"] = (df["predicted_score"] + 30.0) / 10.0
    df["predicted_score"] = df["z_pred"]
    df["scorer"] = "synthetic_fixture"
    df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
