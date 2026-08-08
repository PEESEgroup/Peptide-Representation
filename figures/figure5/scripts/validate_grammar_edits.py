from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from figure5_common import DATA, METHOD_COLORS, PAIRED_SURFACES, REPORTS, ensure_dirs, write_json
from fit_conditional_grammar import add_features

SEED = 20260724
METHODS = [
    ("R0", "Random matched", None),
    ("R1", "Universal edit", "G0"),
    ("R2", "Surface-conditioned", "G1"),
    ("R3", "Conditional grammar", "G4"),
]


def score_outcome(
    lookup: pd.DataFrame,
    sequence_id: str,
    target: str,
    position: int,
    to_aa: str,
) -> dict:
    rows = lookup[
        (lookup.sequence_id == sequence_id)
        & (lookup.position == position)
        & (lookup.to_aa == to_aa)
    ].set_index("surface")
    target_row = rows.loc[target]
    others = [s for s in PAIRED_SURFACES if s != target]
    old_margin = target_row.wildtype_score - rows.loc[others, "wildtype_score"].max()
    new_margin = target_row.mutant_score - rows.loc[others, "mutant_score"].max()
    return {
        "realized_delta_target": target_row.delta_score,
        "old_margin": old_margin,
        "new_margin": new_margin,
        "margin_improvement": new_margin - old_margin,
        "beneficial_success": target_row.delta_score > 0,
        "margin_improved": new_margin - old_margin > 0,
    }


def summarize(outcomes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (code, method), d in outcomes.groupby(["method_code", "method"], sort=False):
        rows.append(
            {
                "method_code": code,
                "method": method,
                "n_sequence_surface_pairs": len(d),
                "n_sequences": d.sequence_id.nunique(),
                "median_realized_delta": d.realized_delta_target.median(),
                "beneficial_success_rate": d.beneficial_success.mean(),
                "margin_improvement_rate": d.margin_improved.mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    raw = pd.read_parquet(DATA / "counterfactual_effects_raw.parquet")
    train = raw[raw.source_dataset == "six_surface_heldout_counterfactual"]
    test = raw[raw.source_dataset == "matched_64_PE_PP_PET_counterfactual"].copy()
    overlap = set(train.sequence).intersection(test.sequence)
    if overlap:
        raise RuntimeError(f"Training/test sequence overlap detected: {len(overlap)}")
    # One candidate row per sequence/edit. Features are evaluated separately per target surface.
    candidates = test[test.surface == "PE"].copy()
    candidate_frames = []
    for target in PAIRED_SURFACES:
        d = candidates.copy()
        d["surface"] = target
        candidate_frames.append(d)
    candidates = add_features(pd.concat(candidate_frames, ignore_index=True))
    with (DATA / "fig5b_grammar_models.pkl").open("rb") as handle:
        models = pickle.load(handle)
    for code in ["G0", "G1", "G4"]:
        candidates[f"pred_{code}"] = models[code]["pipeline"].predict(candidates)

    selected = []
    rng = np.random.default_rng(SEED)
    for (seq_id, target), d in candidates.groupby(["sequence_id", "surface"], sort=True):
        chosen_g4 = d.loc[d.pred_G4.idxmax()]
        # Random matched edit: same original residue and region as the grammar edit,
        # sampled from the identical mutation universe without observing effects.
        pool = d[
            (d.from_aa == chosen_g4.from_aa)
            & (d.region == chosen_g4.region)
        ]
        random_row = pool.iloc[rng.integers(0, len(pool))]
        chosen = {
            "R0": random_row,
            "R1": d.loc[d.pred_G0.idxmax()],
            "R2": d.loc[d.pred_G1.idxmax()],
            "R3": chosen_g4,
        }
        for method_code, method, model_code in METHODS:
            row = chosen[method_code]
            selected.append(
                {
                    "sequence_id": seq_id,
                    "sequence": row.sequence,
                    "target_surface": target,
                    "method_code": method_code,
                    "method": method,
                    "position": int(row.position),
                    "region": row.region,
                    "motif_id": row.motif_id,
                    "from_aa": row.from_aa,
                    "to_aa": row.to_aa,
                    "edit": f"{row.from_aa}>{row.to_aa}",
                    "surrogate_predicted_delta": (
                        np.nan if model_code is None else row[f"pred_{model_code}"]
                    ),
                    "selection_rule": (
                        "random among edits matched to grammar-selected original residue, region and target"
                        if method_code == "R0"
                        else f"maximum prediction from {model_code}; training sequences only"
                    ),
                    "available_mutation_count": len(d),
                    "matched_random_pool_size": len(pool) if method_code == "R0" else np.nan,
                }
            )
    selected = pd.DataFrame(selected)
    outcomes = []
    for row in selected.itertuples(index=False):
        result = score_outcome(test, row.sequence_id, row.target_surface, row.position, row.to_aa)
        outcomes.append({**row._asdict(), **result})
    outcomes = pd.DataFrame(outcomes)
    summary = summarize(outcomes)

    by_sequence = {s: outcomes[outcomes.sequence_id == s] for s in outcomes.sequence_id.unique()}
    seqs = np.array(list(by_sequence))
    boot_rows = []
    for b in range(1000):
        sampled = rng.choice(seqs, size=len(seqs), replace=True)
        d = pd.concat([by_sequence[s] for s in sampled], ignore_index=True)
        tmp = summarize(d)
        tmp["bootstrap"] = b
        boot_rows.append(tmp)
    boot = pd.concat(boot_rows, ignore_index=True)
    for metric in [
        "median_realized_delta",
        "beneficial_success_rate",
        "margin_improvement_rate",
    ]:
        q = (
            boot.groupby("method_code")[metric]
            .quantile([0.025, 0.975])
            .unstack()
            .rename(columns={0.025: f"{metric}_ci_low", 0.975: f"{metric}_ci_high"})
        )
        summary = summary.merge(q, left_on="method_code", right_index=True, how="left")
    selected.to_csv(DATA / "fig5d_selected_edits.csv", index=False)
    outcomes.to_csv(DATA / "fig5d_binding_outcomes.csv", index=False)
    summary.to_csv(DATA / "fig5d_outcome_summary.csv", index=False)
    boot.to_csv(DATA / "fig5d_bootstrap.csv", index=False)
    g = summary.set_index("method_code")
    report = {
        "grammar_training_sequences": int(train.sequence_id.nunique()),
        "heldout_test_sequences": int(test.sequence_id.nunique()),
        "sequence_overlap": len(overlap),
        "target_surfaces": PAIRED_SURFACES,
        "allowed_edit_set_identical": True,
        "truth_used_during_selection": False,
        "bootstrap": "1000 sequence-cluster replicates; all target surfaces retained per sampled sequence",
        "grammar_vs_universal_median_delta": float(
            g.loc["R3", "median_realized_delta"] - g.loc["R1", "median_realized_delta"]
        ),
        "grammar_vs_universal_success_rate": float(
            g.loc["R3", "beneficial_success_rate"] - g.loc["R1", "beneficial_success_rate"]
        ),
        "grammar_outperformed_universal_on_both": bool(
            g.loc["R3", "median_realized_delta"] > g.loc["R1", "median_realized_delta"]
            and g.loc["R3", "beneficial_success_rate"] > g.loc["R1", "beneficial_success_rate"]
        ),
    }
    write_json(REPORTS / "fig5d_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
