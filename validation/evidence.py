"""Audit source edits, the historical cross-protocol panel and ref. 41.

Inputs are external exports. No scoring, refitting or simulation occurs here.
"""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

DOMAIN = r"[ADEFGHIKLMNQRSTVWY]{12}"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def direction_stats(block):
    x, y = block.source, block.model
    positive, negative = int((x > 0).sum()), int((x < 0).sum())
    n = positive + negative
    hits = int((x * y > 0).sum())
    mae, zero = (x - y).abs().mean(), x.abs().mean()
    return dict(total=len(x), both_test=int((block.partition == "both_test").sum()),
                contains_train=int((block.partition == "includes_train").sum()),
                source_ties=len(x) - n, model_ties=int((y == 0).sum()),
                n_direction=n, correct=hits, agreement=hits/n if n else np.nan,
                majority_n=max(positive, negative),
                majority_rate=max(positive, negative)/n if n else np.nan,
                model_MAE=mae, zero_MAE=zero, MAE_ratio=mae/zero if zero else np.nan)


def directions(data):
    """Keep ties for MAE. A model tie cannot match a nonzero source direction."""
    require(np.isfinite(data[["source", "model"]]).all().all(), "Non-finite change")
    require(data[["p1", "p2"]].isin(["train", "validation", "test"]).all().all(),
            "Unknown split")
    require(data.panel.isin(["S43", "S47", "S51"]).all() and
            not data[["family", "surface"]].isna().any().any(), "Unknown group")
    for col in ["aa1", "aa2"]:
        require(data[col].str.fullmatch(DOMAIN, na=False).all(), "Expected in-domain edits")
    for row in data.itertuples():
        h = sum(a != b for a, b in zip(row.aa1, row.aa2))
        if row.panel == "S51":
            require(h == 2 and sorted(row.aa1) == sorted(row.aa2), "Invalid swap")
        else:
            require(h == 1, "Expected single substitution")
    train = (data.p1 == "train") | (data.p2 == "train")
    test = (data.p1 == "test") & (data.p2 == "test")
    data = data.assign(partition=np.select([train, test], ["includes_train", "both_test"],
                                           default="validation_no_train"))
    rows = []
    for (panel, family), block in data.groupby(["panel", "family"]):
        groups = list(block.groupby("surface"))
        if panel != "S51":
            groups.append(("all", block))
        for surface, group in groups:
            for subset, part in [("all", group), *group.groupby("partition")]:
                rows.append(dict(table=panel, family=family, surface=surface, subset=subset,
                                 **direction_stats(part)))
    return pd.DataFrame(rows)


def historical(data):
    """Lowest local score vs lowest atlas prediction on identical sequence keys."""
    require(set(data.surface) == {"PE", "PP", "PET"}, "Unexpected surface set")
    require(data.sequence.nunique() == 64 and len(data) == 192 and
            not data.duplicated(["sequence", "surface"]).any() and data.sequence.notna().all(),
            "Expected 64 complete triplets")
    require(data.primary_sequence_partition.isin(["train", "validation", "test"]).all() and
            data.groupby("sequence").primary_sequence_partition.nunique().eq(1).all(),
            "Missing or inconsistent partition")
    require(data.numeric_rows.gt(0).all(), "Invalid profile counts")

    def minimum(field):
        wide = data.pivot(index="sequence", columns="surface", values=field)
        require(np.isfinite(wide).all().all(), "Missing score")
        require(wide.eq(wide.min(axis=1), axis=0).sum(axis=1).eq(1).all(), "Tied minimum")
        return wide.idxmin(axis=1)

    local, model = minimum("observed_local_score"), minimum("predicted_atlas_score")
    full = data.numeric_rows.eq(51).groupby(data.sequence).all()
    partition = data.groupby("sequence").primary_sequence_partition.first()
    groups = {"all": full | ~full, "all_51": full, "other_counts": ~full}
    groups.update({key: partition == key for key in ["train", "validation", "test"]})
    return pd.DataFrame([dict(subset=k, n=v.sum(), model_matches=(model[v] == local[v]).sum(),
                              always_PET_matches=(local[v] == "PET").sum())
                         for k, v in groups.items()])


def exact_rank(x, y):
    """Two-sided permutation test. Rerank within each leave-one-out subset."""
    require(3 <= len(x) == len(y) <= 8, "Expected 3 to 8 complete measurements")
    rx, ry = x.rank(), y.rank()
    rho = rx.corr(ry)
    require(np.isfinite(rho), "Constant or missing rank vector")
    null = np.array(list(permutations(ry.to_numpy())))
    values = (null - ry.mean()) @ (rx - rx.mean()).to_numpy()
    observed = (ry - ry.mean()).to_numpy() @ (rx - rx.mean()).to_numpy()
    loo = [x.drop(i).rank().corr(y.drop(i).rank()) for i in x.index]
    return dict(n=len(x), spearman=rho, exact_two_sided_p=(abs(values) >= abs(observed)).mean(),
                loo_min=min(loo), loo_max=max(loo))


def reference(data, eligibility, predictions):
    """Verify identities against an atlas-overlap export, then compare paired forces."""
    keys = ["published_name", "Sequence"]
    eligible = eligibility.Sequence.str.fullmatch(DOMAIN, na=False) & eligibility.atlas_polymer.eq("absent")
    require(len(eligibility) == 18 and eligibility.Sequence.nunique() == 18 and
            eligible.sum() == 9 and eligibility.eligible.eq(eligible).all(), "Eligibility mismatch")
    wanted = eligibility.loc[eligible, keys]
    require(len(data) == 9 and len(data.merge(wanted, on=keys, validate="1:1")) == 9,
            "Sequence/name mismatch")
    scores = predictions.pivot(index=keys, columns="surface", values="new_source_score")
    require(set(scores.columns) == {"PE", "PP"} and len(scores) == 9, "Missing PE/PP scores")
    data = data.merge(scores.reset_index(), on=keys, validate="1:1")
    require(len(data) == 9 and np.isfinite(data[["PE", "PP"]]).all().all(), "Incomplete join")
    paired = data.dropna(subset=["force_PE_pN", "force_PP_pN"])
    require(len(paired) == 6, "Expected six paired measurements")
    rows = []
    for polymer in ["PE", "PP"]:
        require(np.allclose(data[polymer], data["score_" + polymer], atol=1e-4, rtol=0),
                "Scores differ between prediction and comparison files")
        designed = paired[paired.published_name.str.match("EDL|MCTS")]
        require(len(designed) == 4, "Design subset mismatch")
        for subset, block in [("all", paired), ("designed only", designed)]:
            rows.append(dict(polymer=polymer, subset=subset,
                             **exact_rank(-block[polymer], block[f"force_{polymer}_pN"])))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["directions", "historical", "reference"])
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--eligibility", type=Path)
    p.add_argument("--predictions", type=Path)
    args = p.parse_args()
    data = pd.read_csv(args.input)
    if args.panel == "reference":
        if not (args.eligibility and args.predictions):
            p.error("reference requires --eligibility and --predictions")
        result = reference(data, pd.read_csv(args.eligibility), pd.read_csv(args.predictions))
    else:
        result = {"directions": directions, "historical": historical}[args.panel](data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
