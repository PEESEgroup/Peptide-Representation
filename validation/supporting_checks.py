"""Read-only checks on Supporting Data. No inference, fitting or simulation."""
import argparse
from collections import Counter
from decimal import Decimal as D, ROUND_HALF_UP
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


def require(ok, label):
    if not ok:
        raise ValueError(label)


def table(path, **kw):
    with path.open("rb") as stream:
        return pd.read_csv(stream, compression="gzip" if path.name.endswith(".gz") else None,
                           **kw)


def indexed(path, keys):
    data = table(path, dtype=str).set_index(keys)
    require(data.index.is_unique, f"Duplicate keys in {path}")
    return data


def displayed(value, cell, name):
    expected = D(cell)
    require(value.quantize(expected, rounding=ROUND_HALF_UP) == expected, name)


def placements(support):
    """Table S64. Read each fixed-width PepBD record before selecting the gap."""
    root = support / "Table_S64"
    grid = root / "Placements"
    pairs = indexed(root / "S64_pair_identities.csv", "pair_id")
    shown = indexed(root / "S64_reported_values.csv", "pair")
    jobs = indexed(grid / "panel_regenerated.csv", "job_id")
    scores = indexed(grid / "all_gaps_672.csv", ["job_id", "gap"])
    identity = indexed(root / "Run" / "placement_roster.csv", "job_id")
    predictions = indexed(root / "S64_model_predictions.csv", ["pair", "role", "polymer"])
    swaps = indexed(support / "Residue_order" / "S55_individual_exchanges.csv",
                    ["terminal", "internal"])
    require(len(pairs) == len(shown) == 14 and pairs.parent.nunique() == 7, "S64 pairs")
    require(len(jobs) == len(identity) == 112 and len(scores) == 672 and
            len(predictions) == 56, "S64 input sizes")
    minima = {}
    edges = Counter()
    for pair, (role, code), polymer, block in product(
            pairs.index, [("terminal", "T"), ("internal", "I")], ["PE", "PET"], [1, 2]):
        job = f"{pair}{code}_{polymer}_B{block:02d}"
        seq = pairs.at[pair, role]
        for record in [jobs.loc[job], identity.loc[job]]:
            require((record.sequence, record.surface, record.block, record.pair_id) ==
                    (seq, polymer, str(block), pair), f"Wrong placement identity {job}")
        require(predictions.at[(pair, role, polymer), "sequence"] == seq, f"Wrong prediction {job}")
        candidates = []
        for step in range(1, 7):
            gap = f"{step / 4:.2f}"
            path = grid / "jobs" / job / f"g{gap}" / "energyprofile.txt"
            # Two I5 fields and four F10.4 fields. Values need not be space-separated.
            lines = [line for line in path.read_text(encoding="ascii").splitlines()
                     if line[:5].strip() == line[5:10].strip() == "0"]
            require(len(lines) == 1 and len(lines[0].rstrip()) == 50, str(path))
            raw = [D(lines[0][i:i+10]) for i in range(10, 50, 10)]
            row = scores.loc[(job, gap)]
            fields = ["binding_energy", "vdw", "ele_egb", "scaled_peptide"]
            require(raw == [D(row[f]) for f in fields], f"Profile mismatch {job}/{gap}")
            interaction = raw[1] + raw[2]
            require(interaction == D(row.interaction) and
                    abs(raw[0] - interaction - raw[3]) <= D("0.0001"), f"Score terms {job}")
            candidates.append((raw[0], D(gap), interaction))
        # Minimise total score. A tie keeps the smaller gap.
        total, gap, interaction = min(candidates)
        require((total, gap, interaction) == tuple(D(jobs.at[job, field]) for field in
                ["binding_energy", "gap_at_minimum", "interaction"]), f"Wrong minimum {job}")
        minima[pair, role, polymer, block] = interaction
        if gap in (D("0.25"), D("1.50")):
            edges[gap] += 1

    hits = Counter()
    flips, opposite, matched = [], [], []
    for pair, row in pairs.iterrows():
        swap = swaps.loc[(row.terminal, row.internal)]
        require(row.parent == shown.at[pair, "parent"] == swap.parent, f"Parent {pair}")
        model = {}
        for pol in ["PE", "PET"]:
            scores_at_sites = [D(predictions.at[(pair, role, pol), "archived_model_score"])
                               for role in ["terminal", "internal"]]
            model[pol] = D(swap[f"delta_{pol}"])
            require(abs(model[pol] - (scores_at_sites[0] - scores_at_sites[1])) < D("0.00002"),
                    f"Model scores {pair}/{pol}")
        expected = D(swap.D)
        require(abs(expected - (model["PE"] - model["PET"])) < D("1e-10"), f"S55 D {pair}")
        displayed(expected, shown.at[pair, "model_D_shown"], f"Model D {pair}")
        contrasts = []
        consistent = True
        for block, angle in [(1, "0"), (2, "36")]:
            deltas = {}
            for pol in model:
                delta = (minima[pair, "terminal", pol, block] -
                         minima[pair, "internal", pol, block])
                deltas[pol] = delta
                consistent &= delta * model[pol] > 0
                displayed(delta, shown.at[pair, f"delta_{pol}_{angle}"], f"{pair}/{pol}/{angle}")
            contrast = deltas["PE"] - deltas["PET"]
            displayed(contrast, shown.at[pair, f"D_{angle}"], f"D {pair}/{angle}")
            contrasts.append(contrast)
            hits[angle] += int(contrast * expected > 0)
        if contrasts[0] * contrasts[1] < 0:
            flips.append(pair)
        if model["PE"] * model["PET"] < 0:
            opposite.append(pair)
            if consistent:
                matched.append(pair)
    print(f"S64 matched 84 placement entries from 672 profiles and 14 model contrasts. "
          f"Agreement at 0 and 36 degrees {hits['0']}/14 and {hits['36']}/14. "
          f"{len(flips)} sign reversals. {sum(edges.values())} minima at grid edges.")
    print(f"Both polymer signs match at both angles for {matched} of {len(opposite)} "
          "pairs with opposing predicted changes.")


def searches(support):
    """Table S65 uses ranked libraries. Table S66 uses per-fit summaries."""
    root = support / "Search"
    results = indexed(root / "S65_reported_aggregates.csv", "run")
    ranks = indexed(root / "S65_top250.csv", ["run", "rank_in_export"])
    require(len(results) == 6 and len(ranks) == 1500, "S65 sample sizes")
    for name, row in results.iterrows():
        ordered = ranks.loc[name].loc[[str(i) for i in range(1, 251)]]
        for col in ["recorded_PET", "unshifted_PET", "recorded_gap"]:
            displayed(sum(map(D, ordered[col].iloc[:100])) / 100, row[col], f"S65 {name}/{col}")

    folder = root / "S66_records"
    fits = indexed(folder / "argo_ablation_collected.csv", ["arm", "seed"])
    summary = indexed(folder / "S66_reported_aggregates.csv", "arm")
    seeds = list(range(42, 47))
    settings = {"full": (128, 128, 0.7, 0.5), "no_edit": (256, 0, 0.7, 0.5),
                "no_novelty": (128, 128, 0, 0.5), "no_diversity": (128, 128, 0.7, 0)}
    offset = float(indexed(root / "offset_units.csv", "surface").at["PET", "raw_offset"])
    require(len(fits) == 20 and set(summary.index) == set(settings), "S66 sample sizes")
    unshifted = {}
    for arm, spec in settings.items():
        values = []
        for seed in seeds:
            run = folder / "runs" / arm / f"seed{seed}"
            config = json.loads((run / "argo_run_settings.json").read_text(encoding="utf-8-sig"))
            controls = tuple(float(config[k]) for k in ("samples_per_round", "plm_edits_per_round",
                                                         "novelty_weight", "diversity_weight"))
            require(controls == spec and (config["arm"], config["seed"], config["rounds"]) ==
                    (arm, seed, 50), f"S66 configuration {arm}/{seed}")
            record, = table(run / "train42_method_summary.csv").itertuples(index=False)
            require(record.n_top == 250 and record.target_surface == "PET" and
                    record.calibration_used, f"S66 metadata {arm}/{seed}")
            row = fits.loc[(arm, str(seed))]
            pet = record.target_score_mean_topN - offset
            gap = record.selectivity_gap_mean_topN
            distance = record.pairwise_edit_distance_topN
            require(np.allclose([pet, gap, distance], [float(row.target_score_shift_removed),
                    float(row.selectivity_gap), float(row.pairwise_edit_distance)],
                    atol=1e-10, rtol=0), f"S66 fit {arm}/{seed}")
            values.append((pet, gap, distance))
        pet, gap, distance = np.asarray(values).T
        unshifted[arm] = pet
        derived = [pet.mean(), pet.std(ddof=1), pet.min(), pet.max(), gap.mean(), distance.mean()]
        cols = ["mean_unshifted_PET", "sd", "min", "max", "mean_off_target_contrast",
                "mean_edit_distance"]
        for col, value in zip(cols, derived):
            displayed(D(str(value)), summary.at[arm, col], f"S66 {arm}/{col}")
    diff = unshifted["no_edit"] - unshifted["full"]
    shown = indexed(root / "S66_reported_differences.csv", "order_in_SI")
    require(len(shown) == len(diff), "S66 paired differences")
    for i, value in enumerate(diff, 1):
        displayed(D(str(value)), shown.at[str(i), "no_edit_minus_full"], f"S66 seed {i+41}")
    null = np.array(list(product([-1, 1], repeat=len(diff)))) @ diff
    p = (abs(null) >= abs(diff.sum()) - 1e-12).mean()
    print(f"S65 matched six top-100 series. S66 matched 20 summaries and five paired "
          f"differences. No-edit minus full PET mean {diff.mean():.6f}, sign-flip P {p:.4f}.")


def local_panel(support):
    """Original and alternative job summaries have different sampling protocols."""
    root = support / "Table_S44"
    old = indexed(root / "scores_original.csv", "job_id")
    new = indexed(root / "scores_rerun.csv", "job_id")
    rows = indexed(support / "Matched_panel" / "S44_profile_rows.csv", "job")
    require(len(old) == len(new) == len(rows) == 192, "S44 job counts")
    for data in (old, new):
        ordered = data.loc[rows.index]
        require((ordered.Sequence == rows.peptide).all() and
                (ordered.target_surface == rows.polymer).all(), "S44 job identities")
    require(np.allclose(old.loc[rows.index].min_binding_Energy.astype(float),
                        rows.raw_local.astype(float), rtol=0, atol=1e-8), "S44 original minima")
    require((old.loc[rows.index].numeric_energyprofile_rows == rows.final_rows).all(),
            "S44 original row counts")

    winners = []
    for label, data in [("original", old), ("alternative", new)]:
        scores = data.pivot(index="Sequence", columns="target_surface",
                            values="min_binding_Energy").astype(float)
        require(scores.shape == (64, 3) and set(scores) == {"PE", "PP", "PET"} and
                np.isfinite(scores).all().all() and
                scores.eq(scores.min(axis=1), axis=0).sum(axis=1).eq(1).all(),
                f"S44 {label} missing scores or ties")
        winners.append(scores.idxmin(axis=1))
        d = data.min_peptide_surface_dist_A.astype(float)
        n = data.numeric_energyprofile_rows.eq("51").sum()
        print(f"S44 {label} distance {d.min():.3f} to {d.max():.3f} angstrom. "
              f"{n}/192 profiles with 51 rows.")
    print(f"S44 {(winners[0] == winners[1]).sum()}/64 unchanged minimum-score assignments.")


def heldout(support, atlas_file):
    """Join S59 to independently supplied source scores on the selected test keys."""
    atlas = pd.read_csv(atlas_file, usecols=["Sequence", "surface", "Score"])
    require(len(atlas) == 2077353 and np.isfinite(atlas.Score).all(), "Unexpected atlas")
    atlas = atlas.sort_values(["surface", "Sequence"]).reset_index(drop=True)
    h = sha256()
    for surface, sequence in zip(atlas.surface, atlas.Sequence):
        h.update(f"{surface}\t{sequence}\n".encode("ascii"))
    require(h.hexdigest() == "a6d0562ebd71e99764856471fbcfbb6fbe9a4b9c8e5d721baee7e5b4f9817bfa",
            "Atlas key order or identities differ")
    atlas.index += 1
    test = table(support / "Prediction_Calibration" / "primary_test.csv.gz")
    require(len(test) == test.atlas_id.nunique() == 311603, "Test IDs")
    selected = atlas.loc[test.atlas_id].reset_index(drop=True)
    require(selected.surface.eq(test.surface).all(), "Inconsistent test polymer")
    selected["prediction"] = test.predicted_score
    selected["draw"] = [sha256(f"20261217|{s}|{q}".encode("ascii")).hexdigest()
                        for s, q in zip(selected.surface, selected.Sequence)]
    selected = selected.sort_values("draw").groupby("surface").head(1024).copy()
    selected["sequence_key"] = selected.Sequence.map(lambda q: sha256(q.encode("ascii")).hexdigest())
    source = support / "Search"
    scores = table(source / "S59_predictions.csv")
    pairs = selected.merge(scores, on=["sequence_key", "surface", "draw"], validate="1:1")
    require(len(pairs) == len(scores) == 6144 and np.allclose(pairs.prediction,
            pairs.predicted_score, rtol=0, atol=2e-5), "S59 sample or score mismatch")
    metrics = indexed(source / "t6_metrics.csv", ["surface", "model"])
    groups = list(pairs.groupby("surface")) + [("equal_weight_6", pairs),
                                              ("equal_weight_5", pairs[pairs.surface != "PMMA"])]
    for name, group in groups:
        for model, field in [("deployed_t6", "generation_backtransformed"),
                             ("primary", "predicted_score"),
                             ("primary_pre_affine", "predicted_score_uncalibrated")]:
            observed = group.Score
            error = group[field] - observed
            mse = np.mean(error ** 2)
            values = [len(group), np.sqrt(mse), error.abs().mean(),
                      1 - mse / observed.var(ddof=0), observed.rank().corr(group[field].rank())]
            ref = metrics.loc[(name, model), ["n", "RMSE", "MAE", "R2", "rho"]].astype(float)
            # The external source labels and legacy prediction exports differ in precision.
            require(np.allclose(values, ref, rtol=0, atol=2e-5), f"S59 metrics {name}/{model}")
    print("S59 matched 6,144 selected keys and 24 sets of source-scale metrics.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Supporting Data ZIP or root")
    parser.add_argument("--atlas", type=Path, help="Optional six-polymer source atlas for S59")
    args = parser.parse_args()

    def check(root):
        support = root / "Supporting"
        local_panel(support)
        placements(support)
        searches(support)
        if args.atlas:
            heldout(support, args.atlas)
        else:
            print("S59 skipped. Supply --atlas to join external source labels.")

    if args.archive.is_dir():
        check(args.archive)
    else:
        with zipfile.ZipFile(args.archive) as archive:
            check(zipfile.Path(archive))


if __name__ == "__main__":
    main()
