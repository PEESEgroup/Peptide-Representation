"""Audit the held-out scorer and logged optimisation calls. No fitting or inference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .score_contract import DOMAIN, KEYS, SURFACES, physchem_penalty, require_keys, wide_scores
else:
    from score_contract import DOMAIN, KEYS, SURFACES, physchem_penalty, require_keys, wide_scores


OFF = [s for s in SURFACES if s != "PET"]
HISTORICAL = "calibrated_response_profile"
METHODS = ["train32_target_only", "response_profile", HISTORICAL, "cargo_flow"]
REWARD_SETTINGS = {
    "target_surface": "PET", "min_len": 8, "max_len": 18, "reward_beta": 1,
    "affinity_scale": 10, "selectivity_scale": 5, "penalty_weight": 1,
    "affinity_weight": 1, "selectivity_weight": .7,
    "novelty_weight": .7, "diversity_weight": .5,
}


def digest(value):
    return sha256(("20261217|" + value).encode("utf-8")).hexdigest()


def select_holdout(test, n):
    """Compute the same blind subset irrespective of CSV row order."""
    require_keys(test, SURFACES, DOMAIN)
    if n < 2 or set(test.surface) != set(SURFACES) or test.groupby("surface").size().min() < n:
        raise ValueError("Need at least n test records per polymer and n >= 2")
    order = (test.surface + "|" + test.Sequence).map(digest)
    return (test.assign(draw=order).sort_values(["surface", "draw"])
            .groupby("surface").head(n).reset_index(drop=True))


def heldout_metrics(selected, scores, stats):
    """Compare the frozen primary and deployed t6 procedures on matching source records."""
    require_keys(selected, SURFACES, DOMAIN)
    require_keys(scores, SURFACES, DOMAIN)
    if "z_pred" in scores:
        if "predicted_score" in scores and not np.allclose(
                scores.predicted_score, scores.z_pred, atol=1e-7, rtol=0):
            raise ValueError("Use identity-transform z_pred for deployed scores")
        scores = scores[KEYS + ["z_pred"]].rename(columns={"z_pred": "generation_z"})
    paired = selected.merge(scores[KEYS + ["generation_z"]], on=KEYS, how="inner", validate="1:1")
    if len(paired) != len(selected) or len(paired) != len(scores):
        raise ValueError("Search scores must match all and only the frozen test keys")
    for surface, part in paired.groupby("surface"):
        mu, sd = (float(stats[surface][key]) for key in ("mean", "std"))
        if not np.isfinite([mu, sd]).all() or sd <= 0:
            raise ValueError(f"Invalid training statistics for {surface}")
        if {"predicted_score_uncalibrated", "predicted_score_norm_uncalibrated"} <= set(part):
            if not np.allclose(part.predicted_score_uncalibrated,
                               mu + sd * part.predicted_score_norm_uncalibrated, atol=2e-5):
                raise ValueError(f"Statistics do not reproduce primary raw scale on {surface}")
        paired.loc[part.index, "label_z"] = (part.Score - mu) / sd
        paired.loc[part.index, "generation_raw"] = mu + sd * part.generation_z
    outputs = {"primary": ("predicted_score", "predicted_score_norm"),
               "deployed_t6": ("generation_raw", "generation_z")}
    if {"predicted_score_uncalibrated", "predicted_score_norm_uncalibrated"} <= set(paired):
        outputs["primary_pre_affine"] = ("predicted_score_uncalibrated", "predicted_score_norm_uncalibrated")
    rows = []
    groups = list(paired.groupby("surface"))
    groups.extend([("equal_weight_6", paired), ("equal_weight_5", paired[paired.surface.ne("PMMA")])])
    for surface, part in groups:
        for model, (raw, z) in outputs.items():
            row = dict(surface=surface, model=model, n=len(part))
            for prefix, label, estimate in [("", "Score", raw), ("z_", "label_z", z)]:
                true, prediction = part[label], part[estimate]
                denominator = ((true - true.mean()) ** 2).sum()
                if denominator <= 0 or not np.isfinite(part[[label, estimate]]).all().all():
                    raise ValueError(f"Undefined test metrics on {surface}")
                error = prediction - true
                row[prefix + "RMSE"] = np.sqrt((error ** 2).mean())
                row[prefix + "MAE"] = error.abs().mean()
                row[prefix + "R2"] = 1 - (error ** 2).sum() / denominator
            row["rho"] = part.Score.rank().corr(part[raw].rank()) if part[raw].nunique() > 1 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def reporting_scales(test):
    """Reporting uses the primary predictor's test outputs, separate from training statistics."""
    require_keys(test, SURFACES, DOMAIN)
    if not np.isfinite(test.predicted_score_norm).all():
        raise ValueError("Nonfinite primary test predictions")
    scales = test.groupby("surface").predicted_score_norm.agg(["mean", "std"]).reindex(SURFACES)
    if not np.isfinite(scales).all().all() or (scales["std"] <= 0).any():
        raise ValueError("Need a finite positive sample SD on every polymer")
    return scales


def classify(p, scales):
    # Use unshifted z predictions and the strongest competitor for reporting.
    util = -(p[SURFACES] - scales["mean"]) / scales["std"]
    p = p.copy()
    p["A"] = util.PET
    p["in_domain"] = p.index.str.fullmatch(DOMAIN)
    for count, competitors in [(5, OFF), (4, [s for s in OFF if s != "PMMA"])]:
        margin = util.PET - util[competitors].max(axis=1)
        p[f"M{count}"] = margin
        p[f"hit{count}"] = (util.PET >= 1) & (margin >= 1) & p.penalty.eq(0)
    return p


def matched_prefix(p, budget):
    """Charge repeated calls across rounds, then deduplicate only for the yield."""
    if not 0 < budget <= len(p):
        raise ValueError("Budget must be positive and available for every method")
    history = p.assign(tie=p.index.map(digest)).sort_values(["round", "tie"])
    prefix = history.head(budget)
    q = prefix[~prefix.index.duplicated(keep="first")]
    last = prefix["round"].iloc[-1]
    stats = dict(budget=budget, total=len(p), last_round0=last,
                 n_in_last_round=prefix["round"].eq(last).sum(), unique=len(q),
                 domain=q.in_domain.sum(), hits5=q.hit5.sum(), hits4=q.hit4.sum(),
                 domain_hits5=(q.hit5 & q.in_domain).sum(),
                 domain_hits4=(q.hit4 & q.in_domain).sum())
    return stats, prefix.drop(columns="tie")


def components(p, offsets, profile):
    """Only historical replay can supply nonzero shifts."""
    z = p[SURFACES] + offsets
    target = -z.PET / 10
    contrast = (z[OFF].mean(axis=1) - z.PET) / 5
    base = target.clip(-8, 8) - p.penalty
    if profile:
        base += .7 * contrast.clip(-8, 8)
    return target, contrast, base


def clipping(p, offsets, profile, edits):
    target, contrast, base = components(p, offsets, profile)
    # Reference and archive lengths <= 18, edit distance <= longer sequence length.
    upper = base + (1.2 * 18 / p.index.str.len() if edits else 0)
    shift = -offsets.PET / 10
    if profile:
        shift += .7 * (offsets[OFF].mean() - offsets.PET) / 5
    return dict(calls=len(p), target_at_clip=(target.abs() >= 8).sum(),
                profile_calls=len(p) if profile else 0,
                profile_at_clip=(contrast.abs() >= 8).sum() if profile else 0,
                exponent_clip_possible=((base <= -10) | (upper >= 10)).sum(),
                U_lower=base.min(), U_upper=upper.max(),
                relative_floor_upper=1e-8 * np.exp(-np.clip(base.min(), -10, 10)),
                unclipped_shift=shift)


def read_scores(path, verify_t6):
    if verify_t6:
        report = json.loads(path.with_suffix(".report.json").read_text(encoding="utf-8"))
        if (report["n_loaded_tensors"] != 109 or report["esm_model"] != "facebook/esm2_t6_8M_UR50D"
                or report["global_stats"] or report["raw_affine_calibration"]):
            raise ValueError(f"Unexpected archived scorer in {path.name}")
    p = wide_scores(pd.read_csv(path), SURFACES)
    if not p.index.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{8,18}").all():
        raise ValueError(f"Unexpected archived peptide length in {path.name}")
    p["penalty"] = p.index.map(physchem_penalty)
    return p


def read_settings(root):
    cfg = json.loads((root / "train42_config.json").read_text(encoding="utf-8"))
    if any(cfg[key] != value for key, value in REWARD_SETTINGS.items()):
        raise ValueError(f"{root.name} differs from the audited PET reward or length settings")
    if cfg["method"] != root.name or cfg["surfaces"].split(",") != SURFACES:
        raise ValueError("Wrong method or polymer set")
    profile = root.name != "train32_target_only"
    edits = root.name == "cargo_flow"
    active = cfg["method_config"]
    if (active["use_selectivity"], active["use_novelty"], active["use_diversity"]) != (profile, edits, edits):
        raise ValueError("Reward switches disagree with the run name")
    recorded = cfg["calibration_biases"]
    if recorded and set(recorded) != set(SURFACES):
        raise ValueError("Partial historical offsets")
    if active["use_calibration"] != bool(recorded):
        raise ValueError("Historical offset switch disagrees with the recorded biases")
    offsets = pd.Series({s: float(recorded.get(s, 0)) for s in SURFACES})
    if not np.isfinite(offsets).all():
        raise ValueError("Nonfinite logged offset")
    return cfg, offsets, profile, edits


def replay_final(root, p, offsets, profile, edits):
    final = pd.read_csv(root / "train42_final_samples.csv").set_index("Sequence")
    if not final.index.is_unique or set(final.index) != set(p.index):
        raise ValueError("Final log and scorer keys differ")
    final = final.loc[p.index]
    if not np.allclose(final.physchem_penalty, p.penalty, atol=1e-12, rtol=0):
        raise ValueError("Penalty mismatch in final log")
    def replay(bias):
        utility = components(p, bias, profile)[2]
        if edits:
            utility += .7 * final.novelty_to_reference + .5 * final.diversity_to_archive
        return utility, np.exp(utility.clip(-10, 10)) + 1e-8
    recorded, r = replay(offsets)
    zero, r0 = replay(offsets * 0)
    if (not np.allclose(recorded, final.reward_logit, atol=1e-10, rtol=0)
            or not np.allclose(r, final.reward, atol=0, rtol=1e-10)):
        raise ValueError(f"Final utility or reward mismatch for {root.name}")
    return dict(method=root.name, n=len(p), max_U_error=(recorded - final.reward_logit).abs().max(),
                shift_min=(recorded - zero).min(), shift_max=(recorded - zero).max(),
                fixed_set_TV=.5 * (r / r.sum() - r0 / r0.sum()).abs().sum())


def audit_runs(runs, test, reference, verify_t6=False):
    """The reference is used to verify the length bound for novelty."""
    if reference.empty or not reference.Sequence.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{1,18}", na=False).all():
        raise ValueError("The clipping bound requires nonempty reference sequences of length <= 18")
    scales = reporting_scales(test)
    calls, clips, finals = {}, [], []
    for method in METHODS:
        root = runs / method
        if method == HISTORICAL and not root.exists():
            continue
        cfg, offsets, profile, edits = read_settings(root)
        hist = pd.read_csv(root / "train42_training_history.csv")
        if cfg["rounds"] < 1 or list(hist["round"]) != list(range(cfg["rounds"])):
            raise ValueError(f"Missing or inconsistent rounds for {method}")
        frames = []
        for i, size in enumerate(hist.n_candidates_scored):
            path = root / "_scoring_tmp" / f"round{i:03}_{method}_scored.csv"
            p = read_scores(path, verify_t6)
            if len(p) != size:
                raise ValueError(f"Scored call count mismatch for {path.name}")
            for version, bias in [("executed", offsets), ("zero_offsets", offsets * 0)]:
                clips.append(dict(method=method, round=i, version=version,
                                  **clipping(p, bias, profile, edits)))
            frames.append(p.assign(round=i))
        calls[method] = classify(pd.concat(frames), scales)
        p = read_scores(root / "_scoring_tmp" / f"final_{method}_scored.csv", verify_t6)
        finals.append(replay_final(root, p, offsets, profile, edits))
    budget = min(map(len, calls.values()))
    counts, prefixes = [], []
    for method, p in calls.items():
        summary, prefix = matched_prefix(p, budget)
        counts.append(dict(method=method, **summary))
        prefixes.append(prefix.reset_index().assign(method=method))
    return {"effort": pd.DataFrame(counts), "clipping": pd.DataFrame(clips),
            "final_replay": pd.DataFrame(finals), "prefixes": pd.concat(prefixes, ignore_index=True),
            "reporting_scales": scales.reset_index()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("select", "metrics", "budget"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--test", type=Path, required=True, help="Full primary test predictions CSV")
        cmd.add_argument("--out", type=Path, required=True, help="Fresh CSV or, for budget, directory")
        if action != "budget":
            cmd.add_argument("--n", type=int, default=1024, help="Held-out rows per polymer")
        if action == "metrics":
            cmd.add_argument("--scores", type=Path, required=True, help="Unshifted t6 predictions")
            cmd.add_argument("--stats", type=Path, required=True, help="Training mean/SD by polymer (JSON)")
        if action == "budget":
            cmd.add_argument("--runs", type=Path, required=True, help="Train42 run directories")
            cmd.add_argument("--reference", type=Path, required=True, help="Actual novelty reference CSV")
            cmd.add_argument("--verify-t6", action="store_true", help="Check archived scorer report fields")
    args = parser.parse_args()
    test = pd.read_csv(args.test)
    if args.action == "budget":
        tables = audit_runs(args.runs, test, pd.read_csv(args.reference), args.verify_t6)
        args.out.mkdir(parents=True, exist_ok=False)
        for name, table in tables.items():
            table.to_csv(args.out / f"{name}.csv", index=False)
        return
    sample = select_holdout(test, args.n)
    result = sample[["surface", "Sequence", "draw"]]
    if args.action == "metrics":
        stats = json.loads(args.stats.read_text(encoding="utf-8"))
        stats = stats.get("surface_stats", stats.get("surface_target_stats", stats))
        result = heldout_metrics(sample, pd.read_csv(args.scores), stats)
    result.to_csv(args.out, mode="x", index=False)


if __name__ == "__main__":
    main()
