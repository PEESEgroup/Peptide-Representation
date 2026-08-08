#!/usr/bin/env python3
"""Reusable batched Train32 six-surface scorer for canonical fixed 12-mers."""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
PROJECT = Path(os.environ.get("PEPTIDE_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
WRAPPER = Path(os.environ.get("SCMTP_INFERENCE_WRAPPER", PROJECT / "models/infer_scmtp_candidates.py")).resolve()
CHECKPOINT = Path(os.environ.get("SCMTP_CHECKPOINT", PROJECT / "artifacts/best_scmtp_model_calibrated.pt")).resolve()


def validate(df: pd.DataFrame) -> pd.DataFrame:
    if "Sequence" not in df:
        raise ValueError("Input must contain Sequence")
    out = df[["Sequence"]].copy()
    out["Sequence"] = out.Sequence.astype(str).str.strip().str.upper()
    bad = ~out.Sequence.map(lambda s: len(s) == 12 and set(s) <= ALPHABET)
    if bad.any():
        raise ValueError(f"Noncanonical/non-12-mer inputs: {out.loc[bad, 'Sequence'].head().tolist()}")
    out["input_row"] = range(len(out))
    return out


def score(input_csv: Path, output_csv: Path, cache: Path, surface_order: list[str], batch_size: int = 1024) -> pd.DataFrame:
    inputs = validate(pd.read_csv(input_csv))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fixed12_scorer_") as tmp:
        tmp = Path(tmp)
        wrapper_input = tmp / "input.csv"
        wrapper_output = tmp / "long.csv"
        report = tmp / "report.json"
        inputs.to_csv(wrapper_input, index=False)
        cmd = [
            sys.executable, str(WRAPPER), "--input", str(wrapper_input), "--output", str(wrapper_output),
            "--code_root", str(PROJECT), "--checkpoint", str(CHECKPOINT),
            "--train32_root", str(CHECKPOINT.parents[1]), "--surfaces", ",".join(surface_order),
            "--expand_surfaces", "--max_len", "12", "--strict_sequences", "--batch_size", str(batch_size),
            "--device", "cpu", "--esm_batch_size", "256", "--embedding_cache", str(cache),
            "--local_files_only", "--prediction_transform", "auto", "--apply_checkpoint_affine",
            "--report_json", str(report),
        ]
        subprocess.run(cmd, check=True)
        long = pd.read_csv(wrapper_output)
    if set(long.surface) != set(SURFACES) or len(long) != len(inputs) * 6:
        raise RuntimeError("Incomplete six-surface scorer output")
    wide = long.pivot(index="input_row", columns="surface", values="z_pred").loc[inputs.input_row]
    result = inputs[["Sequence"]].copy()
    for surface in SURFACES:
        result[f"{surface}_z"] = wide[surface].to_numpy()
    result["mean_offtarget_z"] = result[[f"{s}_z" for s in SURFACES if s != "PET"]].mean(axis=1)
    result["PET_selectivity_gap"] = result.mean_offtarget_z - result.PET_z
    result.to_csv(output_csv, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--embedding-cache", required=True)
    parser.add_argument("--surface-order", default=",".join(SURFACES))
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    order = [x.strip().upper() for x in args.surface_order.split(",") if x.strip()]
    if sorted(order) != sorted(SURFACES):
        raise ValueError("surface-order must contain each of the six configured surfaces exactly once")
    score(Path(args.input), Path(args.output), Path(args.embedding_cache), order, args.batch_size)


if __name__ == "__main__":
    main()
