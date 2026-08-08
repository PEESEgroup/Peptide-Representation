from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from figure5_common import (
    DATA,
    REPORTS,
    SURFACE_DESC,
    SURFACE_FAMILY,
    SURFACES,
    ensure_dirs,
    write_json,
)

METHODS = ["Universal mean", "Surface-family mean", "Descriptor-conditioned"]
BANDWIDTHS = [0.5, 1.0, 2.0, 4.0]
SEED = 20260724


def motif_effects(raw: pd.DataFrame) -> pd.DataFrame:
    # First average all mutation rows within sequence/motif/surface. A sequence,
    # rather than a position or mutation, is the across-sequence statistical unit.
    seq = (
        raw.groupby(
            ["sequence_id", "surface", "motif_id", "stratum"], observed=True,
            as_index=False,
        )["delta_score"]
        .mean()
        .rename(columns={"delta_score": "sequence_effect"})
    )
    rows = []
    for (surface, motif), d in seq.groupby(["surface", "motif_id"], sort=False):
        strata = (
            d.groupby("stratum", observed=True)
            .agg(stratum_effect=("sequence_effect", "mean"), n_sequences=("sequence_id", "nunique"))
            .reset_index()
        )
        eligible = strata[strata["n_sequences"] >= 5]
        if len(eligible):
            effect = np.average(eligible["stratum_effect"], weights=eligible["n_sequences"])
            estimator = "controlled; eligible strata weighted by sequence count"
            support = int(eligible["n_sequences"].sum())
        else:
            effect = d.groupby("sequence_id")["sequence_effect"].mean().mean()
            estimator = "sequence-balanced unadjusted; no stratum reached n=5"
            support = int(d["sequence_id"].nunique())
        rows.append(
            {
                "surface": surface,
                "surface_family": SURFACE_FAMILY[surface],
                "motif_id": motif,
                "computed_cse": effect,
                "support_sequences": support,
                "effect_estimator": estimator,
                "eligible_strata": int(len(eligible)),
            }
        )
    return pd.DataFrame(rows)


def predict_for_surface(
    effects: pd.DataFrame,
    descriptors: pd.DataFrame,
    held: str,
    bandwidth: float,
) -> list[dict]:
    train_surfaces = [s for s in SURFACES if s != held]
    descriptor_cols = [c for c in descriptors.columns if c != "surface"]
    train_desc = descriptors.set_index("surface").loc[train_surfaces, descriptor_cols]
    mu, sd = train_desc.mean(), train_desc.std(ddof=0).replace(0, 1)
    z_train = (train_desc - mu) / sd
    z_held = (descriptors.set_index("surface").loc[held, descriptor_cols] - mu) / sd
    distance = np.sqrt(((z_train - z_held) ** 2).sum(axis=1))
    kernel = np.exp(-(distance.to_numpy() ** 2) / (2 * bandwidth**2))
    rows = []
    for motif in sorted(effects["motif_id"].unique()):
        train = effects[
            (effects["surface"].isin(train_surfaces)) & (effects["motif_id"] == motif)
        ].set_index("surface")
        truth = effects[
            (effects["surface"] == held) & (effects["motif_id"] == motif)
        ]["computed_cse"]
        if truth.empty or train.empty:
            continue
        universal = train["computed_cse"].mean()
        same_family = train[
            train["surface_family"] == SURFACE_FAMILY[held]
        ]["computed_cse"]
        family = same_family.mean() if len(same_family) else universal
        keep = [s for s in train_surfaces if s in train.index]
        weights = np.array([kernel[train_surfaces.index(s)] for s in keep])
        descriptor_pred = np.average(train.loc[keep, "computed_cse"], weights=weights)
        for method, pred in zip(METHODS, [universal, family, descriptor_pred]):
            rows.append(
                {
                    "heldout_surface": held,
                    "motif_id": motif,
                    "method": method,
                    "predicted_cse": pred,
                    "computed_cse": truth.iloc[0],
                    "bandwidth": bandwidth if method == "Descriptor-conditioned" else np.nan,
                    "descriptor_distance_min": float(distance.min()),
                    "within_training_descriptor_range": bool(
                        np.all(
                            (z_held.to_numpy() >= z_train.min().to_numpy())
                            & (z_held.to_numpy() <= z_train.max().to_numpy())
                        )
                    ),
                }
            )
    return rows


def choose_bandwidth(effects: pd.DataFrame, desc: pd.DataFrame, outer_held: str) -> float:
    available = [s for s in SURFACES if s != outer_held]
    scores = {}
    for bw in BANDWIDTHS:
        pred_rows = []
        for inner_held in available:
            restricted_effects = effects[effects["surface"] != outer_held]
            restricted_surfaces = [s for s in available if s != inner_held]
            cols = [c for c in desc.columns if c != "surface"]
            trd = desc.set_index("surface").loc[restricted_surfaces, cols]
            mu, sd = trd.mean(), trd.std(ddof=0).replace(0, 1)
            zh = (desc.set_index("surface").loc[inner_held, cols] - mu) / sd
            zt = (trd - mu) / sd
            dist = np.sqrt(((zt - zh) ** 2).sum(axis=1))
            weights_all = np.exp(-(dist.to_numpy() ** 2) / (2 * bw**2))
            for motif in effects["motif_id"].unique():
                tr = restricted_effects[
                    (restricted_effects.surface.isin(restricted_surfaces))
                    & (restricted_effects.motif_id == motif)
                ].set_index("surface")
                truth = restricted_effects[
                    (restricted_effects.surface == inner_held)
                    & (restricted_effects.motif_id == motif)
                ]["computed_cse"]
                keep = [s for s in restricted_surfaces if s in tr.index]
                if truth.empty or not keep:
                    continue
                w = np.array([weights_all[restricted_surfaces.index(s)] for s in keep])
                pred_rows.append((truth.iloc[0], np.average(tr.loc[keep, "computed_cse"], weights=w)))
        scores[bw] = np.mean([(a - b) ** 2 for a, b in pred_rows])
    return min(BANDWIDTHS, key=lambda b: scores[b])


def metric_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, d in pred.groupby("method", sort=False):
        rows.append(
            {
                "method": method,
                "n_surface_motif_pairs": len(d),
                "n_surfaces": d["heldout_surface"].nunique(),
                "rmse": np.sqrt(np.mean((d["computed_cse"] - d["predicted_cse"]) ** 2)),
                "spearman": spearmanr(d["computed_cse"], d["predicted_cse"]).statistic,
                "directional_accuracy": np.mean(
                    np.sign(d["computed_cse"]) == np.sign(d["predicted_cse"])
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    raw = pd.read_parquet(DATA / "counterfactual_effects_raw.parquet")
    raw = raw[raw["source_dataset"] == "six_surface_heldout_counterfactual"]
    effects = motif_effects(raw)
    desc = pd.read_csv(SURFACE_DESC)
    predictions = []
    selected = {}
    for held in SURFACES:
        bw = choose_bandwidth(effects, desc, held)
        selected[held] = bw
        predictions.extend(predict_for_surface(effects, desc, held, bw))
    pred = pd.DataFrame(predictions)
    metrics = metric_table(pred)

    rng = np.random.default_rng(SEED)
    boot_rows = []
    for b in range(2000):
        sampled = rng.choice(SURFACES, size=len(SURFACES), replace=True)
        d = pd.concat([pred[pred.heldout_surface == s] for s in sampled], ignore_index=True)
        tmp = metric_table(d)
        tmp["bootstrap"] = b
        boot_rows.append(tmp)
    boot = pd.concat(boot_rows, ignore_index=True)
    for metric in ["rmse", "spearman", "directional_accuracy"]:
        lookup = (
            boot.groupby("method")[metric]
            .quantile([0.025, 0.975])
            .unstack()
            .rename(columns={0.025: f"{metric}_ci_low", 0.975: f"{metric}_ci_high"})
        )
        metrics = metrics.merge(lookup, left_on="method", right_index=True, how="left")
    effects.to_csv(DATA / "fig5c_motif_surface_effects.csv", index=False)
    pred.to_csv(DATA / "fig5c_loso_predictions.csv", index=False)
    metrics.to_csv(DATA / "fig5c_transfer_metrics.csv", index=False)
    boot.to_parquet(DATA / "fig5c_transfer_bootstrap.parquet", index=False)
    rmse = metrics.set_index("method")["rmse"]
    transfer_supported = bool(
        rmse["Descriptor-conditioned"] < rmse["Universal mean"]
        and rmse["Descriptor-conditioned"] < rmse["Surface-family mean"]
    )
    report = {
        "surfaces": SURFACES,
        "n_surfaces": len(SURFACES),
        "motif_definition": "outcome-independent physicochemical class of a clipped local 3-mer",
        "descriptor_normalization": "fit on outer-LOSO training surfaces only",
        "bandwidth_selection": "inner leave-one-surface-out within each outer fold",
        "selected_bandwidths": selected,
        "bootstrap": "2000 surface-cluster replicates",
        "controlled_effect_pairs": int(
            effects["effect_estimator"].str.startswith("controlled").sum()
        ),
        "fallback_unadjusted_pairs": int(
            effects["effect_estimator"].str.startswith("sequence-balanced").sum()
        ),
        "descriptor_transfer_supported_by_rmse": transfer_supported,
        "extrapolation_claim_allowed": False,
    }
    write_json(REPORTS / "fig5c_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
