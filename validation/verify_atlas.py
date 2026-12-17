"""Check the exact frozen atlas, the original split and optional ref. 41 eligibility."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .position_baseline import ALPHABET, KEY, partition
else:
    from position_baseline import ALPHABET, KEY, partition

ATLAS = "dbb95ec4537e716e4e24df8a242f26095c84588e2e8473c1a5d5e4b573f343ac"


def annotate(ref, atlas, split):
    if ref.Sequence.isna().any() or ref.Sequence.duplicated().any():
        raise ValueError("Missing or duplicate sequence in the comparison")
    lookup = atlas[atlas.Sequence.isin(ref.Sequence)].groupby("Sequence").surface.agg(
        lambda s: ",".join(sorted(s)))
    out = ref[["published_name", "Sequence"]].copy()
    out["atlas_polymer"] = ref.Sequence.map(lookup).fillna("absent")
    out["split"] = ref.Sequence.map(split).fillna("absent")
    out["length_and_alphabet"] = ref.Sequence.str.fullmatch(f"[{ALPHABET}]{{12}}")
    out["eligible"] = out.length_and_alphabet & out.split.eq("absent")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ref41", type=Path, help="18 Table 1 rows with published_name,Sequence")
    args = parser.parse_args()
    digest = sha256()
    with args.atlas.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != ATLAS:
        parser.error("Expected original atlas bytes. Check file identity and line endings.")
    frame = pd.read_csv(args.atlas)
    if len(frame) != 2077353 or frame.duplicated(KEY).any() or not np.isfinite(frame.Score).all():
        parser.error("Unexpected atlas keys or scores")
    if not frame.Sequence.str.fullmatch(f"[{ALPHABET}]{{12}}", na=False).all():
        parser.error("Unexpected length or alphabet")
    config = Path(__file__).resolve().parents[1] / "configs/surface_descriptors_standardized.csv"
    desc = pd.read_csv(config, index_col="surface")
    if set(frame.surface) != set(desc.index):
        parser.error("Surface names disagree with descriptor file")
    for col in desc:
        if not frame[col].eq(frame.surface.map(desc[col])).all():
            parser.error(f"Descriptor mismatch in {col}")
    split = partition(frame.Sequence)
    table = pd.crosstab(frame.surface, frame.Sequence.map(split))
    if len(split) != 2077284 or table.sum().to_dict() != {
            "train": 1454142, "validation": 311608, "test": 311603}:
        parser.error("Partition mismatch")
    args.out.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.out / "split_counts.csv")
    if args.ref41:
        ref = pd.read_csv(args.ref41, usecols=["published_name", "Sequence"])
        result = annotate(ref, frame, split)
        if (len(ref), result.eligible.sum(), result.atlas_polymer.eq("PE").sum()) != (18, 9, 6):
            parser.error("Unexpected eligibility counts. Verify reference sequence identities.")
        result.to_csv(args.out / "eligibility.csv", index=False)


if __name__ == "__main__":
    main()
