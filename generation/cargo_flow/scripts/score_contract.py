"""Input contract for the variable-length search and its archived score logs."""
import numpy as np
import pandas as pd

SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
KEYS = ["Sequence", "surface"]
DOMAIN = r"[ADEFGHIKLMNQRSTVWY]{12}"


def require_keys(frame, surfaces, pattern=r"[ACDEFGHIKLMNPQRSTVWY]+"):
    if frame.empty or not set(KEYS) <= set(frame.columns):
        raise ValueError("Expected nonempty rows keyed by Sequence and surface")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate sequence–surface key")
    if not frame.Sequence.str.fullmatch(pattern, na=False).all():
        raise ValueError("Unexpected sequence length or alphabet")
    if not frame.surface.isin(surfaces).all():
        raise ValueError("Unknown polymer or inconsistent case")


def wide_scores(frame, surfaces):
    """Return unshifted z scores. Missing or repeated predictions invalidate a profile."""
    require_keys(frame, surfaces)
    if not {"z_pred", "predicted_score"} <= set(frame.columns):
        raise ValueError("Expected z_pred and predicted_score from the identity transform")
    values = frame[["z_pred", "predicted_score"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.allclose(values[:, 0], values[:, 1], rtol=0, atol=1e-7):
        raise ValueError("Both score columns must contain the same finite, unshifted z prediction")
    wide = frame.pivot(index="Sequence", columns="surface", values="z_pred").reindex(columns=surfaces)
    if wide.isna().any().any():
        raise ValueError("Incomplete sequence–surface profile")
    return wide.astype(float)


def physchem_penalty(seq):
    """Train42 composition and charge penalty, including His in the aromatic fraction."""
    length = len(seq)
    hydro = sum(aa in "AILMFWYV" for aa in seq) / length
    aromatic = sum(aa in "FWYH" for aa in seq) / length
    charge = (seq.count("K") + seq.count("R") + 0.1 * seq.count("H")
              - seq.count("D") - seq.count("E")) / length
    most_common = max(seq.count(aa) for aa in set(seq)) / length
    return (2 * max(0, hydro - .75) + 2 * max(0, aromatic - .45)
            + 1.5 * max(0, abs(charge) - .35) + 2 * max(0, most_common - .4))
