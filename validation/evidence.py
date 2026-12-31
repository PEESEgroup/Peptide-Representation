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
    if {"aa1", "aa2"} <= set(data):
        validate_edits(data)
    else:
        # Public sequence IDs permit grouping and pairing, not sequence reconstruction.
        for col in ("aa1_key", "aa2_key"):
            require(col in data and data[col].str.fullmatch("[0-9a-f]{64}", na=False).all(),
                    f"Missing or invalid SHA-256 column {col}")
        require((data.aa1_key != data.aa2_key).all(), "A directed edit must have distinct keys")
        require("in18" in data and data.in18.eq(True).all(), "Unexpected alphabet flag")
    train = (data.p1 == "train") | (data.p2 == "train")
    test = (data.p1 == "test") & (data.p2 == "test")
    exposure = np.select([train, test], ["includes_train", "both_test"],
                         default="validation_no_train")
    for field, expected in [("training", train), ("both_test", test), ("partition", exposure)]:
        if field in data:
            require(data[field].eq(expected).all(), f"Inconsistent {field} annotation")
    data = data.assign(partition=exposure)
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


def validate_edits(data):
    for col in ["aa1", "aa2"]:
        require(data[col].str.fullmatch(DOMAIN, na=False).all(), "Expected in-domain edits")
    for row in data.itertuples():
        h = sum(a != b for a, b in zip(row.aa1, row.aa2))
        if row.panel == "S51":
            require(h == 2 and sorted(row.aa1) == sorted(row.aa2), "Invalid swap")
        else:
            require(h == 1, "Expected single substitution")


def positions(data):
    """Table S52 point estimates. Keep the two directed class contrasts separate."""
    for key in ["u_terminal_key", "v_interior_key", "background_key"]:
        require(data[key].str.fullmatch("[0-9a-f]{64}", na=False).all(), f"Invalid {key}")
    require((data.u_terminal_key != data.v_interior_key).all(), "Duplicate isomers")
    require(np.isfinite(data.source_difference).all(), "Non-finite source difference")
    require(data.position.between(2, 11).all(), "Unexpected internal position")
    acid = data.b.isin(list("DE"))
    polar = data.b.isin(list("NQST"))
    require(((acid & data.replacement_class.eq("acidic")) |
             (polar & data.replacement_class.eq("polar"))).all(), "Unexpected residue class")
    require(~((acid & data.a.isin(list("DE"))) | (polar & data.a.isin(list("NQST")))).any(),
            "Within-class exchange")
    groups = {"D/E vs other": acid, "N/Q/S/T vs other": polar,
              "D/E vs N/Q/S/T": acid & data.a.isin(list("NQST"))}
    groups.update({f"{b}/{a}": (data.b == b) & (data.a == a)
                   for b in "DE" for a in "NQST"})
    rows = []
    for name, mask in groups.items():
        subset = data[mask]
        require(len(subset) > 0, f"Missing contrast {name}")
        changes = subset.groupby(["background_key", "a", "b"]).source_difference.mean()
        values = changes.groupby(level=0).mean()
        rows.append(dict(terminal_minus_interior=name, pairs=len(subset),
                         backgrounds=len(values), mean=values.mean(), median=values.median(),
                         positive=(values > 0).sum(), negative=(values < 0).sum()))
    return pd.DataFrame(rows)


def join_profiles(panel, profiles):
    profiles = profiles.rename(columns={"peptide": "sequence", "polymer": "surface",
                                       "final_rows": "numeric_rows"})
    joined = panel.merge(profiles, on=["sequence", "surface"], how="outer", validate="1:1")
    require(len(joined) == 192 and joined.job.nunique() == 192, "Inconsistent job keys")
    require(np.allclose(joined.raw_local, joined.observed_local_score, rtol=0, atol=1e-8),
            "Local minima differ between matched panel and profiles")
    return joined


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
        if "score_" + polymer in data:
            match = np.allclose(data[polymer], data["score_" + polymer], atol=1e-4, rtol=0)
        else:
            match = data[polymer].round(2).eq(data[polymer + "_score_display"]).all()
        require(match, "Scores differ between prediction and comparison files")
        designed = paired[paired.published_name.str.match("EDL|MCTS")]
        require(len(designed) == 4, "Design subset mismatch")
        for subset, block in [("all", paired), ("designed only", designed)]:
            rows.append(dict(polymer=polymer, subset=subset,
                             **exact_rank(-block[polymer], block[f"force_{polymer}_pN"])))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["directions", "historical", "positions", "reference"])
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--eligibility", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--profiles", type=Path, help="Table S44 original job row counts")
    p.add_argument("--forces", type=Path, help="Table S60 external paired forces in pN")
    args = p.parse_args()
    if args.profiles and args.panel != "historical":
        p.error("--profiles applies only to historical")
    if args.forces and args.panel != "reference":
        p.error("--forces applies only to reference")
    data = pd.read_csv(args.input)
    if args.profiles:
        data = join_profiles(data, pd.read_csv(args.profiles))
    if args.panel == "reference":
        if not (args.eligibility and args.predictions):
            p.error("reference requires --eligibility and --predictions")
        eligibility = pd.read_csv(args.eligibility)
        if args.forces:
            forces = pd.read_csv(args.forces, usecols=["published_name", "force_PE_pN", "force_PP_pN"])
            measured = eligibility[eligibility.eligible & eligibility.ref41_SMFM.eq("Yes")]
            require(len(forces) == 6 and set(forces.published_name) == set(measured.published_name),
                    "Supply exactly the six measured eligible identifiers")
            require(np.isfinite(forces[["force_PE_pN", "force_PP_pN"]]).all().all(),
                    "Incomplete force records")
            data = data.merge(forces, on="published_name", how="left", validate="1:1")
        if not {"force_PE_pN", "force_PP_pN"} <= set(data):
            p.error("Missing forces. Supply --forces from the external experimental workbook.")
        result = reference(data, eligibility, pd.read_csv(args.predictions))
    else:
        result = {"directions": directions, "historical": historical,
                  "positions": positions}[args.panel](data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
