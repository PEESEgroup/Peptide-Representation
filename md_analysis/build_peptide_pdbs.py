#!/usr/bin/env python3
"""Build simple extended peptide PDB files for CHARMM-GUI upload."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    try:
        import PeptideBuilder
        from Bio.PDB import PDBIO
    except ImportError as exc:
        raise SystemExit(
            "Install dependencies first:\n"
            "python3 -m pip install --user PeptideBuilder biopython\n"
        ) from exc

    df = pd.read_csv(args.selected_csv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        pid = str(row["peptide_id"])
        seq = str(row["Sequence"]).strip().upper()
        if hasattr(PeptideBuilder, "make_extended_structure"):
            structure = PeptideBuilder.make_extended_structure(seq)
        else:
            structure = PeptideBuilder.make_structure(seq)
        io = PDBIO()
        io.set_structure(structure)
        path = out / f"{pid}.pdb"
        io.save(str(path))
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
