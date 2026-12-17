#!/usr/bin/env python3
"""Analyze a rapid peptide–PET contact-stability trajectory from GROMACS XVG files."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def read_xvg(path: Path) -> np.ndarray:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith(("#", "@")):
                continue
            fields = line.split()
            if len(fields) >= 2:
                rows.append([float(fields[0]), float(fields[1])])
    if not rows:
        raise ValueError(f"No numeric data found in {path}")
    return np.asarray(rows, dtype=float)


def longest_true_duration_ns(time_ps: np.ndarray, state: np.ndarray) -> float:
    if len(time_ps) < 2:
        return 0.0
    dt_ps = float(np.median(np.diff(time_ps)))
    best = cur = 0
    for value in state:
        if bool(value):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best * dt_ps / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mindist", required=True)
    ap.add_argument("--contacts", required=True)
    ap.add_argument("--peptide_id", required=True)
    ap.add_argument("--sequence", default="")
    ap.add_argument("--replica", required=True)
    ap.add_argument("--cutoff_nm", type=float, default=0.45)
    ap.add_argument("--last_ns", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = read_xvg(Path(args.mindist))
    c = read_xvg(Path(args.contacts))
    # Legacy XVG frame occupancy. Use common_window.py for atom contact fractions.
    n = len(d)
    if n == 0 or n != len(c) or not np.allclose(d[:, 0], c[:, 0], atol=1e-4, rtol=0):
        raise ValueError("The two XVG files must share the same nonempty time grid")
    if np.any(np.diff(d[:, 0]) <= 0):
        raise ValueError("XVG times must be strictly increasing")

    time_ps = d[:, 0]
    min_dist = d[:, 1]
    contacts = c[:, 1]
    bound = min_dist < args.cutoff_nm
    last_start = max(time_ps.min(), time_ps.max() - 1000.0 * args.last_ns)
    last = time_ps >= last_start

    result = {
        "peptide_id": args.peptide_id,
        "Sequence": args.sequence,
        "replica": args.replica,
        "n_frames": int(n),
        "cutoff_nm": args.cutoff_nm,
        "adsorbed_fraction": float(np.mean(bound)),
        "adsorbed_fraction_last_window": float(np.mean(bound[last])),
        "mean_min_distance_nm": float(np.mean(min_dist)),
        "median_min_distance_nm": float(np.median(min_dist)),
        "mean_contacts": float(np.mean(contacts)),
        "mean_contacts_last_window": float(np.mean(contacts[last])),
        "longest_continuous_contact_ns": float(longest_true_duration_ns(time_ps, bound)),
        "trajectory_end_ns": float(time_ps.max() / 1000.0),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(out, index=False)
    print(pd.DataFrame([result]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
