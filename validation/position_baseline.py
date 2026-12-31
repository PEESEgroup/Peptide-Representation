"""Table S15b. additive residue-position regressions, one per polymer.

Use the frozen atlas in its ORIGINAL row order. Rebuilding the split after
filtering PMMA or sorting the sequence strings changes the evaluation keys.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ALPHABET = "ADEFGHIKLMNQRSTVWY"
KEY = ["Sequence", "surface"]


def partition(sequences):
    """Assign exact sequence groups, including those shared across polymers."""
    unique = sequences.drop_duplicates().sample(frac=1, random_state=42).to_numpy()
    n, m = int(0.70 * len(unique)), int(0.15 * len(unique))
    groups = np.repeat(np.array(["train", "validation", "test"], dtype=object),
                       [n, m, len(unique) - n - m])
    return pd.Series(groups, index=unique)


def encode(sequences):
    if not sequences.str.fullmatch(f"[{ALPHABET}]{{12}}", na=False).all():
        raise ValueError("Expected training-alphabet 12-mers")
    lut = np.full(256, -1, dtype=np.int32)
    lut[list(ALPHABET.encode())] = np.arange(len(ALPHABET))
    return lut[np.frombuffer("".join(sequences).encode(), dtype=np.uint8)].reshape(-1, 12).T.copy()


def fit(train):
    """Build one-hot cross-products by counts to avoid a dense design matrix."""
    x, y = encode(train.Sequence), train.Score.to_numpy(dtype=float)
    width = len(ALPHABET)
    gram = np.empty((12 * width, 12 * width))
    cross = np.empty(len(gram))
    for i in range(12):
        row = slice(i * width, (i + 1) * width)
        cross[row] = np.bincount(x[i], weights=y, minlength=width)
        for j in range(i + 1):
            col = slice(j * width, (j + 1) * width)
            block = np.bincount(width * x[i] + x[j], minlength=width**2).reshape(width, width)
            gram[row, col], gram[col, row] = block, block.T
    # Each site's columns already sum to an intercept. Centre for reporting.
    beta = np.linalg.lstsq(gram, cross, rcond=1e-12)[0].reshape(12, width)
    offsets = beta.mean(axis=1)
    return offsets.sum(), beta - offsets[:, None]


def align_test(atlas, pred):
    for frame in (atlas, pred):
        if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError("Missing or duplicated sequence/surface key")
        if not np.isfinite(frame.Score).all():
            raise ValueError("Non-finite source score")
    if not np.isfinite(pred.predicted_score).all():
        raise ValueError("Non-finite prediction")
    split = atlas.Sequence.map(partition(atlas.Sequence))
    check = atlas.loc[split == "test"].merge(pred, on=KEY, how="outer", validate="1:1")
    if not np.allclose(check.Score_x, check.Score_y, rtol=1e-6, atol=1e-5):
        raise ValueError("Test keys or source labels differ from the grouped atlas split")
    return atlas.loc[split == "train"]


def metrics(g):
    y = g.Score.to_numpy()
    out = {"test": len(g)}
    for col in ("position", "predicted_score"):
        mse = ((g[col].to_numpy() - y) ** 2).mean()
        out[col + "_rmse"] = np.sqrt(mse)
        out[col + "_r2"] = 1 - mse / np.var(y) if np.var(y) else np.nan
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas", type=Path)
    p.add_argument("test_predictions", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    atlas = pd.read_csv(args.atlas, usecols=KEY + ["Score"])
    pred = pd.read_csv(args.test_predictions, usecols=KEY + ["Score", "predicted_score"])
    train = align_test(atlas, pred)
    if (len(atlas), len(train), len(pred)) != (2077353, 1454142, 311603):
        p.error("Expected the frozen six-polymer atlas and complete test partition")
    rows, coefficients = [], []
    for name, group in train.groupby("surface"):
        intercept, beta = fit(group)
        take = pred.surface == name
        x = encode(pred.loc[take, "Sequence"])
        pred.loc[take, "position"] = intercept + beta[np.arange(12)[:, None], x].sum(axis=0)
        coefficients.append(pd.DataFrame(beta, columns=list(ALPHABET)).assign(
            surface=name, position=np.arange(1, 13), intercept=intercept))
        rows.append(dict(surface=name, train=len(group), **metrics(pred.loc[take])))
    if pred.position.isna().any():
        raise ValueError("Missing surface model")
    rows += [dict(surface="five_targets", **metrics(pred[pred.surface != "PMMA"])),
             dict(surface="six_targets", **metrics(pred))]
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "position_scores.csv", index=False)
    pd.concat(coefficients).to_csv(args.out / "position_coefficients.csv", index=False)


if __name__ == "__main__":
    main()
