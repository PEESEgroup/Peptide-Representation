#!/usr/bin/env python3
"""Create the directory layout for a four-peptide, three-replica PET MD pilot."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected_csv", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--replicas", type=int, default=3)
    args = ap.parse_args()

    src = Path(args.selected_csv).resolve()
    out = Path(args.out_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src)
    required = {"peptide_id", "Sequence"}
    if not required.issubset(df.columns):
        raise ValueError(f"{src} must contain {sorted(required)}")

    shutil.copy2(src, out / "selected_peptides.csv")
    (out / "00_pet_surface_charmmgui").mkdir(exist_ok=True)
    (out / "analysis").mkdir(exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)

    jobs = []
    for _, row in df.iterrows():
        pid = str(row["peptide_id"])
        seq = str(row["Sequence"]).strip().upper()
        pdir = out / pid
        pdir.mkdir(exist_ok=True)
        (pdir / f"{pid}.fasta").write_text(f">{pid}\n{seq}\n")
        for r in range(1, args.replicas + 1):
            rdir = pdir / f"rep{r}"
            rdir.mkdir(exist_ok=True)
            jobs.append({
                "peptide_id": pid,
                "Sequence": seq,
                "replica": r,
                "run_dir": str(rdir),
                "velocity_seed": 202600 + 100 * r + len(seq),
                "status": "awaiting_CHARMM-GUI_system",
            })

    pd.DataFrame(jobs).to_csv(out / "md_job_manifest.csv", index=False)
    (out / "00_pet_surface_charmmgui" / "PUT_CHARMMGUI_OUTPUT_HERE.txt").write_text(
        "Place the validated PET/peptide/water GROMACS output from CHARMM-GUI here.\n"
        "Do not invent or mix polymer force-field parameters.\n"
    )
    print(f"Created MD pilot layout: {out}")
    print(pd.DataFrame(jobs).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
