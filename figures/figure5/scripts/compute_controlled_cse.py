from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from figure5_common import (
    AA_SET,
    DATA,
    FIG2A_EFFECTS,
    FIG2A_EVIDENCE,
    FIG2D_EFFECTS,
    REPORTS,
    ensure_dirs,
    local_motif_class,
    region_for,
    sequence_properties,
)


def _prepare_six_surface() -> pd.DataFrame:
    raw = pd.read_parquet(FIG2A_EFFECTS).rename(
        columns={
            "Sequence": "sequence",
            "original_residue": "from_aa",
            "alternative_residue": "to_aa",
            "wildtype_prediction": "wildtype_score",
            "mutant_prediction": "mutant_score",
            "signed_delta": "delta_score",
        }
    )
    raw["sequence_id"] = "six_" + raw["sequence_id"].astype(str)
    raw["length"] = raw["sequence"].str.len()
    raw["normalized_position"] = (raw["position"] - 1) / (raw["length"] - 1)
    raw["region"] = [
        region_for(int(p), int(n)) for p, n in zip(raw["position"], raw["length"])
    ]
    evidence = pd.read_csv(FIG2A_EVIDENCE).rename(
        columns={"Sequence": "sequence", "evidence": "pooling_evidence"}
    )
    evidence["sequence_id"] = "six_" + evidence["sequence_id"].astype(str)
    evidence = evidence[
        [
            "sequence_id",
            "sequence",
            "surface",
            "position",
            "pooling_evidence",
            "evidence_decile",
        ]
    ]
    raw = raw.merge(
        evidence, on=["sequence_id", "sequence", "surface", "position"], how="left"
    )
    raw["motif_selected"] = raw["evidence_decile"].eq(10)
    raw["source_dataset"] = "six_surface_heldout_counterfactual"
    raw["split"] = "held-out sequence-disjoint test"
    return raw


def _prepare_matched() -> pd.DataFrame:
    raw = pd.read_parquet(FIG2D_EFFECTS).rename(
        columns={
            "original_residue": "from_aa",
            "alternative_residue": "to_aa",
            "wildtype_prediction": "wildtype_score",
            "mutant_prediction": "mutant_score",
            "signed_delta": "delta_score",
            "position_region": "region",
        }
    )
    raw["sequence_id"] = "matched_" + raw["sequence_id"].astype(str)
    raw["length"] = raw["sequence"].str.len()
    raw["pooling_evidence"] = np.nan
    raw["motif_selected"] = False
    raw["source_dataset"] = "matched_64_PE_PP_PET_counterfactual"
    raw["split"] = "sequence-disjoint external grammar validation"
    return raw


def _add_features(frame: pd.DataFrame) -> pd.DataFrame:
    props = {}
    for seq in frame["sequence"].unique():
        props[seq] = sequence_properties(seq)
    frame["net_charge"] = frame["sequence"].map(lambda x: props[x][0])
    frame["hydrophobic_fraction"] = frame["sequence"].map(lambda x: props[x][1])
    frame["length"] = frame["sequence"].map(lambda x: props[x][2]).astype(int)
    frame["motif_id"] = [
        local_motif_class(seq, int(pos))
        for seq, pos in zip(frame["sequence"], frame["position"])
    ]
    frame["charge_bin"] = np.floor(frame["net_charge"] / 1.0) * 1.0
    frame["hydrophobic_bin"] = (
        np.floor(frame["hydrophobic_fraction"] / 0.05) * 0.05
    ).round(2)
    frame["length_bin"] = np.floor(frame["length"] / 25.0).astype(int) * 25
    frame["stratum"] = (
        frame["charge_bin"].map(lambda x: f"q{x:g}")
        + "|h"
        + frame["hydrophobic_bin"].map(lambda x: f"{x:.2f}")
        + "|l"
        + frame["length_bin"].astype(str)
    )
    return frame


def sequence_edit_table(raw: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "source_dataset",
        "sequence_id",
        "sequence",
        "surface",
        "from_aa",
        "to_aa",
        "stratum",
        "net_charge",
        "hydrophobic_fraction",
        "length",
    ]
    return (
        raw.groupby(cols, as_index=False, observed=True)["delta_score"]
        .mean()
        .rename(columns={"delta_score": "sequence_mean_delta"})
    )


def controlled_estimate(
    values: pd.DataFrame, min_stratum: int = 5
) -> tuple[float, int, int, int]:
    strata = (
        values.groupby("stratum", observed=True)["sequence_mean_delta"]
        .agg(["mean", "size"])
        .reset_index()
    )
    eligible = strata[strata["size"] >= min_stratum]
    if eligible.empty:
        return np.nan, 0, int(strata["size"].sum()), 0
    estimate = float(np.average(eligible["mean"], weights=eligible["size"]))
    return (
        estimate,
        int(eligible["size"].sum()),
        int(strata["size"].sum()),
        int(len(eligible)),
    )


def compute_tables(seq_effects: pd.DataFrame, min_stratum: int = 5):
    results = []
    support_rows = []
    keys = ["source_dataset", "surface", "from_aa", "to_aa"]
    for key, group in seq_effects.groupby(keys, observed=True):
        est, eligible_n, total_n, eligible_strata = controlled_estimate(
            group, min_stratum=min_stratum
        )
        results.append(
            dict(
                zip(keys, key),
                controlled_cse=est,
                unadjusted_cse=float(group["sequence_mean_delta"].mean()),
                eligible_sequences=eligible_n,
                total_sequences=total_n,
                excluded_sequences=total_n - eligible_n,
                eligible_strata=eligible_strata,
                min_stratum_support=min_stratum,
                charge_bin_width=1.0,
                hydrophobic_bin_width=0.05,
                length_bin_width=25,
            )
        )
        strata = (
            group.groupby("stratum", observed=True)["sequence_mean_delta"]
            .agg(["mean", "size"])
            .reset_index()
        )
        for row in strata.itertuples(index=False):
            support_rows.append(
                dict(
                    zip(keys, key),
                    stratum=row.stratum,
                    stratum_mean_delta=float(row.mean),
                    sequence_support=int(row.size),
                    eligible=bool(row.size >= min_stratum),
                    min_stratum_support=min_stratum,
                )
            )
    return pd.DataFrame(results), pd.DataFrame(support_rows)


def main() -> None:
    ensure_dirs()
    raw = pd.concat([_prepare_six_surface(), _prepare_matched()], ignore_index=True)
    raw = _add_features(raw)
    required = [
        "sequence_id",
        "sequence",
        "surface",
        "position",
        "normalized_position",
        "region",
        "from_aa",
        "to_aa",
        "wildtype_score",
        "mutant_score",
        "delta_score",
        "motif_id",
        "motif_selected",
        "pooling_evidence",
        "net_charge",
        "hydrophobic_fraction",
        "length",
        "charge_bin",
        "hydrophobic_bin",
        "length_bin",
        "stratum",
        "split",
        "source_dataset",
        "mutant_sequence",
    ]
    if not raw["sequence"].map(lambda s: set(s) <= AA_SET).all():
        raise ValueError("Non-canonical amino acid found in existing effects.")
    raw[required].sort_values(
        ["source_dataset", "sequence_id", "surface", "position", "to_aa"]
    ).to_parquet(DATA / "counterfactual_effects_raw.parquet", index=False)

    seq_effects = sequence_edit_table(raw)
    seq_effects.to_parquet(DATA / "sequence_level_edit_effects.parquet", index=False)
    cse, support = compute_tables(seq_effects, min_stratum=5)
    cse.to_csv(DATA / "controlled_cse_all_surfaces.csv", index=False)
    support.to_csv(DATA / "cse_support_counts.csv", index=False)

    sensitivity = []
    for minimum in [3, 5, 8]:
        table, _ = compute_tables(seq_effects, min_stratum=minimum)
        sensitivity.append(table)
    pd.concat(sensitivity, ignore_index=True).to_csv(
        DATA / "controlled_cse_sensitivity.csv", index=False
    )

    interv = (
        cse.dropna(subset=["controlled_cse"])
        .groupby(["source_dataset", "surface", "from_aa"], as_index=False)
        .agg(
            intervenability_mean_abs=("controlled_cse", lambda x: float(np.mean(np.abs(x)))),
            beneficial_target_fraction=("controlled_cse", lambda x: float(np.mean(x > 0))),
            max_beneficial_cse=("controlled_cse", "max"),
            evaluated_alternatives=("to_aa", "nunique"),
            minimum_sequence_support=("eligible_sequences", "min"),
        )
    )
    interv.to_csv(DATA / "intervenability_all_surfaces.csv", index=False)

    report = {
        "raw_rows": int(len(raw)),
        "six_surface_rows": int(
            raw["source_dataset"].eq("six_surface_heldout_counterfactual").sum()
        ),
        "matched_rows": int(
            raw["source_dataset"].eq("matched_64_PE_PP_PET_counterfactual").sum()
        ),
        "unique_sequences": int(raw["sequence"].nunique()),
        "canonical_amino_acids_only": True,
        "sequence_level_repeated_residue_aggregation": "mean within sequence/edit/surface",
        "length_distribution": sorted(raw["length"].unique().tolist()),
        "length_stratification_effective": bool(raw["length"].nunique() > 1),
        "positional_tail_width_found": False,
        "region_definition": {
            "N-terminal residue": "position 1",
            "interior": "positions 2 through L-1",
            "C-terminal residue": "position L",
        },
        "motif_definition": (
            "fixed outcome-independent physicochemical class of clipped local 3-mer"
        ),
        "hard_model_selected_positions": False,
        "motif_selected_field": "top within-sequence pooling-evidence decile where available",
    }
    (REPORTS / "controlled_cse_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
