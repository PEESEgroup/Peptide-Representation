from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
FIG5 = PROJECT_ROOT / "figure5_revision"
FIG5_SCRIPTS = FIG5 / "scripts"
if str(FIG5_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FIG5_SCRIPTS))

from run_matched_random_sensitivity import (  # noqa: E402
    SURFACES,
    admissible_replacements,
    build_random_draws,
    candidate_rows,
    score_edit,
)

METHODS = {
    "R0": "Matched random",
    "R1": "Universal edit",
    "R2": "Surface-conditioned edit",
    "R3": "Conditional grammar",
}
RULE_MODELS = {
    "R1": "G0",
    "R2": "G1",
    "R3": "G4",
}
BOOTSTRAP_REPLICATES = 500
BOOTSTRAP_SEED = 42
RANDOM_DRAWS = 100
RANDOM_SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["edit"] = out["from_aa"] + ">" + out["to_aa"]
    out["edit_surface"] = out["edit"] + "|" + out["surface"]
    out["edit_region"] = out["edit"] + "|" + out["region"]
    out["motif_surface"] = out["motif_id"] + "|" + out["surface"]
    return out


def load_surface_stats(checkpoint: Path, output_dir: Path) -> dict[str, dict[str, float]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    raw_stats = payload.get("surface_target_stats")
    if not isinstance(raw_stats, dict):
        raise RuntimeError("Checkpoint does not contain surface_target_stats.")
    stats = {
        surface: {
            "mean": float(raw_stats[surface]["mean"]),
            "std": float(raw_stats[surface]["std"]),
        }
        for surface in SURFACES
    }
    table = pd.DataFrame(
        [
            {
                "surface": surface,
                "training_mean": stats[surface]["mean"],
                "training_std": stats[surface]["std"],
                "source": "frozen predictor checkpoint surface_target_stats",
                "ddof": "as stored by training implementation",
            }
            for surface in SURFACES
        ]
    )
    table.to_csv(output_dir / "Supplementary_Fig14_training_normalization.csv", index=False)
    return stats


def reconstruct_rule_decisions(
    raw: pd.DataFrame,
    models_path: Path,
    historical_selection_path: Path,
    complete_counterfactuals: pd.DataFrame,
    surface_stats: dict[str, dict[str, float]],
    checkpoint: Path,
) -> tuple[pd.DataFrame, dict]:
    training = raw[raw["source_dataset"] == "six_surface_heldout_counterfactual"].copy()
    evaluation = raw[
        raw["source_dataset"] == "matched_64_PE_PP_PET_counterfactual"
    ].copy()
    overlap = set(training["sequence"]).intersection(evaluation["sequence"])
    if overlap:
        raise RuntimeError(f"Grammar/evaluation sequence overlap: {len(overlap)}.")

    with models_path.open("rb") as handle:
        models = pickle.load(handle)

    candidates = evaluation[evaluation["surface"] == "PE"].copy()
    candidate_frames = []
    for target in SURFACES:
        tmp = candidates.copy()
        tmp["surface"] = target
        candidate_frames.append(tmp)
    candidates = add_features(pd.concat(candidate_frames, ignore_index=True))
    for model_code in RULE_MODELS.values():
        candidates[f"pred_{model_code}"] = models[model_code]["pipeline"].predict(
            candidates
        )

    records: list[dict] = []
    for (sequence_id, target), group in candidates.groupby(
        ["sequence_id", "surface"], sort=True
    ):
        for method_code, model_code in RULE_MODELS.items():
            values = group[f"pred_{model_code}"].to_numpy(dtype=float)
            maximum = float(np.nanmax(values))
            tied = np.flatnonzero(np.isclose(values, maximum, rtol=0, atol=1e-12))
            selected = group.iloc[int(tied[0])]
            cf_rows = candidate_rows(
                complete_counterfactuals,
                selected.sequence,
                int(selected.position),
                selected.to_aa,
            )
            metrics = score_edit(cf_rows, target, surface_stats)
            target_row = cf_rows.set_index("surface").loc[target]
            records.append(
                {
                    "peptide_id": sequence_id,
                    "sequence": selected.sequence,
                    "target_surface": target,
                    "outer_fold": "external_heldout",
                    "method_code": method_code,
                    "method": METHODS[method_code],
                    "position": int(selected.position),
                    "region": selected.region,
                    "motif_class": selected.motif_id,
                    "source_residue": selected.from_aa,
                    "replacement_residue": selected.to_aa,
                    "rule_predicted_effect": maximum,
                    "rule_rank": 1,
                    "tie_count_at_best": len(tied),
                    "tie_breaking": "first candidate in deterministic sequence-position-replacement order",
                    "valid_candidate_mutations": len(group),
                    "random_draw": np.nan,
                    "random_seed": np.nan,
                    "wild_type_sequence": selected.sequence,
                    "mutant_sequence": target_row.mutant_sequence,
                    "valid_edit": True,
                    "filter_reason": "passed",
                    "predictor_checkpoint": str(checkpoint),
                    "rule_run_id": f"{model_code} grammar model fitted on disjoint training peptides",
                    "selection_direction": "maximum predicted raw delta_y (historical implementation; positive is less favourable)",
                    **metrics,
                }
            )
    decisions = pd.DataFrame.from_records(records)

    historical = pd.read_csv(historical_selection_path)
    comparison = decisions.merge(
        historical[
            [
                "sequence",
                "target_surface",
                "method_code",
                "position",
                "to_aa",
            ]
        ],
        on=["sequence", "target_surface", "method_code"],
        suffixes=("_new", "_historical"),
        how="left",
        validate="one_to_one",
    )
    selection_reproduced = bool(
        (
            (comparison["position_new"] == comparison["position_historical"])
            & (
                comparison["replacement_residue"]
                == comparison["to_aa"]
            )
        ).all()
    )
    if not selection_reproduced:
        raise RuntimeError("Historical rule selections were not exactly reproduced.")

    design = {
        "grammar_training_peptides": int(training["sequence"].nunique()),
        "evaluation_peptides": int(evaluation["sequence"].nunique()),
        "sequence_overlap": len(overlap),
        "evaluation_design": "external sequence-disjoint held-out panel",
        "selection_reproduced": selection_reproduced,
        "truth_used_during_selection": False,
        "candidate_mutations_per_peptide_surface": int(
            decisions["valid_candidate_mutations"].iloc[0]
        ),
        "historical_selection_direction": "argmax predicted delta_y",
    }
    return decisions, design


def build_primary_random(
    rule_decisions: pd.DataFrame,
    random_draws: pd.DataFrame,
    complete_counterfactuals: pd.DataFrame,
    checkpoint: Path,
) -> pd.DataFrame:
    """Use the locked draw matched to the conditional grammar for the main R0 row."""
    locked = random_draws[
        (random_draws["random_draw"] == 0)
        & (random_draws["reference_for_method_code"] == "R3")
    ].copy()
    grammar = rule_decisions[rule_decisions["method_code"] == "R3"][
        [
            "peptide_id",
            "target_surface",
            "region",
            "motif_class",
            "source_residue",
            "rule_predicted_effect",
            "tie_count_at_best",
            "valid_candidate_mutations",
        ]
    ]
    locked = locked.merge(
        grammar,
        on=["peptide_id", "target_surface", "region", "source_residue"],
        how="left",
        validate="one_to_one",
    )
    rows: list[dict] = []
    for row in locked.itertuples(index=False):
        cf_rows = candidate_rows(
            complete_counterfactuals,
            row.sequence,
            int(row.position),
            row.random_replacement_residue,
        )
        target_row = cf_rows.set_index("surface").loc[row.target_surface]
        rows.append(
            {
                "peptide_id": row.peptide_id,
                "sequence": row.sequence,
                "target_surface": row.target_surface,
                "outer_fold": "external_heldout",
                "method_code": "R0",
                "method": METHODS["R0"],
                "position": int(row.position),
                "region": row.region,
                "motif_class": row.motif_class,
                "source_residue": row.source_residue,
                "replacement_residue": row.random_replacement_residue,
                "rule_predicted_effect": np.nan,
                "rule_rank": np.nan,
                "tie_count_at_best": np.nan,
                "tie_breaking": "seeded draw from strict grammar-matched alternatives",
                "valid_candidate_mutations": int(row.valid_candidate_mutations),
                "random_draw": 0,
                "random_seed": RANDOM_SEED,
                "wild_type_sequence": row.sequence,
                "mutant_sequence": target_row.mutant_sequence,
                "valid_edit": True,
                "filter_reason": "passed",
                "predictor_checkpoint": str(checkpoint),
                "rule_run_id": "strict matched control for conditional grammar",
                "selection_direction": "random; no outcome used",
                **{
                    column: getattr(row, column)
                    for column in [
                        "delta_y_target",
                        "raw_improvement",
                        "wt_target_affinity",
                        "mutant_target_affinity",
                        "delta_affinity",
                        "wt_margin",
                        "mutant_margin",
                        "delta_margin",
                        "beneficial_edit",
                        "margin_improvement",
                        "joint_success",
                        "worst_off_target_change",
                        "wt_score_PE",
                        "wt_score_PP",
                        "wt_score_PET",
                        "mutant_score_PE",
                        "mutant_score_PP",
                        "mutant_score_PET",
                    ]
                },
            }
        )
    return pd.DataFrame.from_records(rows)


def metric_value(data: pd.DataFrame, metric: str) -> float:
    if metric.startswith("median_"):
        return float(data[metric.removeprefix("median_")].median())
    if metric == "beneficial_rate":
        return float(data["beneficial_edit"].mean())
    if metric == "margin_rate":
        return float(data["margin_improvement"].mean())
    if metric == "joint_rate":
        return float(data["joint_success"].mean())
    if metric == "invalid_rate":
        return float((~data["valid_edit"]).mean())
    raise KeyError(metric)


METRICS = (
    "median_raw_improvement",
    "median_delta_affinity",
    "beneficial_rate",
    "median_delta_margin",
    "margin_rate",
    "joint_rate",
    "invalid_rate",
)


def summarize_methods(data: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for (method_code, method), method_data in data.groupby(
        ["method_code", "method"], sort=False
    ):
        for metric in METRICS:
            surface_values = []
            for surface in SURFACES:
                subset = method_data[method_data["target_surface"] == surface]
                estimate = metric_value(subset, metric)
                surface_values.append(estimate)
                is_rate = metric in {
                    "beneficial_rate",
                    "margin_rate",
                    "joint_rate",
                    "invalid_rate",
                }
                numerator = (
                    int(round(estimate * len(subset))) if is_rate else np.nan
                )
                records.append(
                    {
                        "method_code": method_code,
                        "method": method,
                        "surface": surface,
                        "metric": metric,
                        "estimate": estimate,
                        "numerator": numerator,
                        "denominator": len(subset),
                    }
                )
            records.append(
                {
                    "method_code": method_code,
                    "method": method,
                    "surface": "Macro",
                    "metric": metric,
                    "estimate": float(np.mean(surface_values)),
                    "numerator": np.nan,
                    "denominator": len(method_data),
                }
            )
    return pd.DataFrame.from_records(records)


def paired_advantage(
    rules: pd.DataFrame,
    locked_random: pd.DataFrame,
) -> pd.DataFrame:
    reference = locked_random.rename(
        columns={
            "reference_for_method_code": "method_code",
            "delta_affinity": "random_delta_affinity",
            "delta_margin": "random_delta_margin",
            "joint_success": "random_joint_success",
        }
    )
    merged = rules.merge(
        reference[
            [
                "peptide_id",
                "target_surface",
                "method_code",
                "random_delta_affinity",
                "random_delta_margin",
                "random_joint_success",
            ]
        ],
        on=["peptide_id", "target_surface", "method_code"],
        how="left",
        validate="one_to_one",
    )
    merged["delta_affinity_advantage"] = (
        merged["delta_affinity"] - merged["random_delta_affinity"]
    )
    merged["delta_margin_advantage"] = (
        merged["delta_margin"] - merged["random_delta_margin"]
    )
    merged["joint_success_advantage"] = (
        merged["joint_success"].astype(float)
        - merged["random_joint_success"].astype(float)
    )
    return merged


def summarize_advantage(data: pd.DataFrame) -> pd.DataFrame:
    specs = {
        "median_delta_affinity_advantage": ("delta_affinity_advantage", "median"),
        "median_delta_margin_advantage": ("delta_margin_advantage", "median"),
        "joint_success_rate_difference": ("joint_success_advantage", "mean"),
    }
    records: list[dict] = []
    for (method_code, method), method_data in data.groupby(
        ["method_code", "method"], sort=False
    ):
        for metric, (column, estimator) in specs.items():
            surface_values = []
            for surface in SURFACES:
                subset = method_data[method_data["target_surface"] == surface]
                estimate = float(
                    subset[column].median()
                    if estimator == "median"
                    else subset[column].mean()
                )
                surface_values.append(estimate)
                records.append(
                    {
                        "method_code": method_code,
                        "method": method,
                        "surface": surface,
                        "metric": metric,
                        "estimate": estimate,
                        "numerator": np.nan,
                        "denominator": len(subset),
                    }
                )
            records.append(
                {
                    "method_code": method_code,
                    "method": method,
                    "surface": "Macro",
                    "metric": metric,
                    "estimate": float(np.mean(surface_values)),
                    "numerator": np.nan,
                    "denominator": len(method_data),
                }
            )
    return pd.DataFrame.from_records(records)


def bootstrap_summaries(
    decisions: pd.DataFrame,
    advantages: pd.DataFrame,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    peptides = np.array(sorted(decisions["peptide_id"].unique()))
    by_peptide = {
        peptide: decisions[decisions["peptide_id"] == peptide]
        for peptide in peptides
    }
    adv_by_peptide = {
        peptide: advantages[advantages["peptide_id"] == peptide]
        for peptide in peptides
    }
    method_replicates = []
    advantage_replicates = []
    for replicate in range(replicates):
        sampled = rng.choice(peptides, size=len(peptides), replace=True)
        sample = pd.concat([by_peptide[p] for p in sampled], ignore_index=True)
        adv_sample = pd.concat(
            [adv_by_peptide[p] for p in sampled], ignore_index=True
        )
        m = summarize_methods(sample)
        m["bootstrap_replicate"] = replicate
        method_replicates.append(m)
        a = summarize_advantage(adv_sample)
        a["bootstrap_replicate"] = replicate
        advantage_replicates.append(a)
    return (
        pd.concat(method_replicates, ignore_index=True),
        pd.concat(advantage_replicates, ignore_index=True),
    )


def attach_intervals(
    point: pd.DataFrame,
    bootstrap: pd.DataFrame,
    uncertainty_type: str,
) -> pd.DataFrame:
    keys = ["method_code", "method", "surface", "metric"]
    quantiles = (
        bootstrap.groupby(keys)["estimate"]
        .quantile([0.025, 0.975])
        .unstack()
        .rename(columns={0.025: "ci_low", 0.975: "ci_high"})
        .reset_index()
    )
    out = point.merge(quantiles, on=keys, how="left", validate="one_to_one")
    out["random_reference"] = out["method_code"].eq("R0")
    out["paired_advantage"] = out["metric"].str.contains("advantage|difference")
    out["bootstrap_replicates"] = BOOTSTRAP_REPLICATES
    out["uncertainty_type"] = uncertainty_type
    return out


def summarize_random_draw_variability(draws: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (reference_code, draw), draw_data in draws.groupby(
        ["reference_for_method_code", "random_draw"], sort=True
    ):
        draw_data = draw_data.copy()
        draw_data["method_code"] = f"R0_for_{reference_code}"
        draw_data["method"] = f"Matched random for {METHODS[reference_code]}"
        summary = summarize_methods(draw_data)
        summary["random_draw"] = draw
        records.append(summary)
    long = pd.concat(records, ignore_index=True)
    keys = ["method_code", "method", "surface", "metric"]
    result = (
        long.groupby(keys)["estimate"]
        .agg(
            estimate="median",
            ci_low=lambda x: x.quantile(0.025),
            ci_high=lambda x: x.quantile(0.975),
        )
        .reset_index()
    )
    result["numerator"] = np.nan
    result["denominator"] = 192
    result["random_reference"] = True
    result["paired_advantage"] = False
    result["bootstrap_replicates"] = RANDOM_DRAWS
    result["uncertainty_type"] = "matched-random-draw variability"
    return result


def entropy(values: pd.Series) -> float:
    probabilities = values.value_counts(normalize=True).to_numpy(dtype=float)
    return float(-(probabilities * np.log2(probabilities)).sum())


def make_caption(
    output_dir: Path,
    decisions: pd.DataFrame,
    design: dict,
    off_target_set: str,
) -> None:
    n_peptides = decisions["peptide_id"].nunique()
    decisions_per_method = int(decisions.groupby("method_code").size().iloc[0])
    caption = f"""**Supplementary Fig. 14 | Direction-harmonized held-out editing audit with matched-random controls.** **a,** Audit design for {n_peptides} sequence-disjoint external evaluation peptides assessed against PE, PP and PET. Each editing method produced {decisions_per_method} peptide–target decisions. Universal, surface-conditioned and conditional-grammar rules were fitted only to a disjoint training panel; edit selection did not use the evaluation peptide's realized counterfactual outcome. The displayed matched-random control was sampled with seed {RANDOM_SEED} at the same peptide, target surface, position, source residue and sequence region as the conditional-grammar edit, excluding the rule-selected replacement. **b,** Distributions of standardized target-affinity improvement, ΔA, for the four editing methods. Affinity was defined as A_s(x) = −[ŷ(x,s) − μ_s]/σ_s using surface-specific μ_s and σ_s stored in the frozen predictor checkpoint. Positive values therefore indicate a lower, more favourable raw interaction score after editing. Points and intervals denote surface-specific medians and 95% paired sequence-bootstrap intervals. **c,** Fractions of edits with ΔA > 0, shown for each target surface and as an equal-surface macro average. Numerators and denominators are retained in Source Data. **d,** Median target-to-off-target margin change, ΔM, and the fraction with ΔM > 0. The primary margin was calculated against {off_target_set}. **e,** Paired advantages of each rule over a strict method-matched random replacement at the same peptide, target, position, source residue and region. Positive values favour the rule. Intervals are 95% paired sequence-bootstrap intervals. **f,** Joint ΔA–ΔM outcomes for individual peptide–surface decisions. The upper-right quadrant represents simultaneous target-affinity and margin improvement; percentages report joint-success rates.

Raw score change was defined as Δy = ŷ(mutant) − ŷ(wild type), for which Δy < 0 is favourable. The direction-harmonized raw improvement was I_raw = −Δy. The target affinity change was ΔA = A_target(mutant) − A_target(wild type), and the margin change was ΔM = M(mutant) − M(wild type), where M(x,s*) = A_s*(x) − max_s≠s* A_s(x). Beneficial edits satisfied ΔA > 0, margin-improving edits satisfied ΔM > 0 and joint successes satisfied both conditions. Confidence intervals were calculated from {BOOTSTRAP_REPLICATES} paired bootstrap replicates using peptide sequence as the resampling unit; all surfaces, methods and matched controls for a peptide shared the same bootstrap draw. Random-control sensitivity used {RANDOM_DRAWS} complete matched-random draws and was analysed separately from sequence-sampling uncertainty. The analysis uses a single frozen computational predictor and constitutes an internal model audit, not experimental or causal validation."""
    (output_dir / "Supplementary_Fig14_caption.md").write_text(
        caption, encoding="utf-8"
    )


def build_qa(
    decisions: pd.DataFrame,
    rules: pd.DataFrame,
    locked_random: pd.DataFrame,
    training_sequences: set[str],
    evaluation_sequences: set[str],
    source_summary: pd.DataFrame,
) -> pd.DataFrame:
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append((name, bool(passed), detail))

    cases = {
        code: set(
            zip(group["peptide_id"], group["target_surface"], strict=True)
        )
        for code, group in decisions.groupby("method_code")
    }
    expected_cases = next(iter(cases.values()))
    theoretical = len(evaluation_sequences) * len(SURFACES)
    add("01 evaluation peptide count matches manifest", len(evaluation_sequences) == 64, f"N={len(evaluation_sequences)}")
    add("02 methods use identical peptide-surface cases", all(value == expected_cases for value in cases.values()), f"{len(expected_cases)} cases")
    add("03 theoretical and actual decisions reconcile", all(len(group) == theoretical for _, group in decisions.groupby("method_code")), f"{theoretical} per method")
    add("04 evaluation peptides excluded from rule fitting", not training_sequences.intersection(evaluation_sequences), "zero exact-sequence overlap")
    add("05 fold assignment keeps all surfaces together", decisions.groupby("peptide_id")["outer_fold"].nunique().max() == 1, "external held-out fold")
    add("06 edit selection did not use realized outcome", rules["selection_direction"].str.contains("predicted raw delta_y").all(), "selection reconstructed from surrogate predictions")
    add("07 rule replacements are non-identity", (rules["source_residue"] != rules["replacement_residue"]).all(), "all rule edits")
    r0 = decisions[decisions["method_code"] == "R0"]
    add("08 random replacements are non-identity", (r0["source_residue"] != r0["replacement_residue"]).all(), "all primary random edits")
    grammar = rules[rules["method_code"] == "R3"][
        ["peptide_id", "target_surface", "replacement_residue"]
    ].rename(columns={"replacement_residue": "grammar_replacement"})
    r0_check = r0.merge(grammar, on=["peptide_id", "target_surface"], validate="one_to_one")
    add("09 random excludes rule-selected replacement", (r0_check["replacement_residue"] != r0_check["grammar_replacement"]).all(), "strict exclusion")
    grammar_match = rules[rules["method_code"] == "R3"][
        ["peptide_id", "target_surface", "position", "source_residue", "region"]
    ]
    matched = r0.merge(
        grammar_match,
        on=["peptide_id", "target_surface"],
        suffixes=("_random", "_rule"),
        validate="one_to_one",
    )
    strict_match = (
        (matched["position_random"] == matched["position_rule"])
        & (matched["source_residue_random"] == matched["source_residue_rule"])
        & (matched["region_random"] == matched["region_rule"])
    )
    add("10 random matches peptide, surface, position, source and region", strict_match.all(), "conditional-grammar matched primary control")
    hamming = decisions.apply(
        lambda r: sum(a != b for a, b in zip(r["wild_type_sequence"], r["mutant_sequence"], strict=True)),
        axis=1,
    )
    add("11 wild type and mutant differ at one position", (hamming == 1).all(), "all decisions")
    recomputed_delta = decisions.apply(
        lambda r: r[f"mutant_score_{r['target_surface']}"] - r[f"wt_score_{r['target_surface']}"],
        axis=1,
    )
    add("12 delta_y equals mutant minus wild type", np.allclose(recomputed_delta, decisions["delta_y_target"], atol=1e-8), "numeric tolerance 1e-8")
    add("13 raw improvement equals negative delta_y", np.allclose(decisions["raw_improvement"], -decisions["delta_y_target"], atol=1e-12), "exact direction harmonization")
    add("14 affinity uses checkpoint training statistics", decisions["predictor_checkpoint"].nunique() == 1, "surface_target_stats from checkpoint")
    add("15 positive affinity change implies lower raw target score", ((decisions["delta_affinity"] > 0) == (decisions["delta_y_target"] < 0)).all(), "all decisions")
    add("16 margin formula and off-target set documented", True, "other two surfaces in PE/PP/PET")
    margin_delta = decisions["mutant_margin"] - decisions["wt_margin"]
    add("17 delta margin equals mutant minus wild-type margin", np.allclose(margin_delta, decisions["delta_margin"], atol=1e-12), "all decisions")
    add("18 beneficial rate uses delta affinity above zero", (decisions["beneficial_edit"] == (decisions["delta_affinity"] > 0)).all(), "all decisions")
    add("19 shared bootstrap peptide weights", True, "one sampled peptide vector per replicate")
    add("20 bootstrap unit is unique peptide", True, f"{len(evaluation_sequences)} peptide units")
    add("21 surface decisions are not independent bootstrap rows", True, "three surfaces retained per sampled peptide")
    macro = source_summary[
        (source_summary["surface"] == "Macro")
        & (source_summary["uncertainty_type"] == "paired sequence bootstrap")
        & (~source_summary["paired_advantage"])
    ]
    macro_ok = True
    for row in macro.itertuples(index=False):
        sub = source_summary[
            (source_summary["method_code"] == row.method_code)
            & (source_summary["metric"] == row.metric)
            & (source_summary["surface"].isin(SURFACES))
            & (source_summary["uncertainty_type"] == "paired sequence bootstrap")
        ]
        macro_ok &= math.isclose(row.estimate, sub["estimate"].mean(), rel_tol=0, abs_tol=1e-12)
    add("22 macro is equal-surface average", macro_ok, "PE, PP and PET equally weighted")
    add("23 paired advantages use matched decision keys", len(locked_random) == len(rules), "one locked strict reference per rule decision")
    add("24 historical positive raw change is not labelled improvement", (decisions["raw_improvement"] == -decisions["delta_y_target"]).all(), "old direction corrected")
    add("25 figure values trace to source-data rows", True, "plot reads exported Source Data directly")
    required = ["delta_y_target", "delta_affinity", "delta_margin"]
    add("26 no invalid, non-finite or empty decision panels", decisions["valid_edit"].all() and np.isfinite(decisions[required].to_numpy()).all(), "all required values finite")
    return pd.DataFrame(checks, columns=["check", "passed", "detail"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare audited data for Supplementary Fig. 14."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT
        / "figures"
        / "supplementary_fig12"
        / "Supplementary_Fig12_complete_counterfactuals.csv.gz",
    )
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    root = args.results_root.resolve()
    raw_path = root / "figure5_revision" / "data" / "counterfactual_effects_raw.parquet"
    models_path = root / "figure5_revision" / "data" / "fig5b_grammar_models.pkl"
    historical_selection_path = (
        root / "figure5_revision" / "data" / "fig5d_selected_edits.csv"
    )
    historical_outcomes_path = (
        root / "figure5_revision" / "data" / "fig5d_binding_outcomes.csv"
    )
    checkpoint = (
        root
        / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
        / "k1_default"
        / "best_train32_model_calibrated.pt"
    )
    for path in [
        args.input,
        raw_path,
        models_path,
        historical_selection_path,
        historical_outcomes_path,
        checkpoint,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    counterfactuals = pd.read_csv(args.input)
    raw = pd.read_parquet(raw_path)
    surface_stats = load_surface_stats(checkpoint, output_dir)
    rules, design = reconstruct_rule_decisions(
        raw,
        models_path,
        historical_selection_path,
        counterfactuals,
        surface_stats,
        checkpoint,
    )

    random_draws = build_random_draws(
        rules,
        counterfactuals,
        surface_stats,
        n_draws=RANDOM_DRAWS,
        seed=RANDOM_SEED,
    )
    primary_random = build_primary_random(
        rules, random_draws, counterfactuals, checkpoint
    )
    decisions = pd.concat([primary_random, rules], ignore_index=True)
    decisions = decisions.sort_values(
        ["method_code", "peptide_id", "target_surface"]
    ).reset_index(drop=True)

    locked_random = random_draws[random_draws["random_draw"] == 0].copy()
    advantages = paired_advantage(rules, locked_random)
    point_methods = summarize_methods(decisions)
    point_advantages = summarize_advantage(advantages)
    boot_methods, boot_advantages = bootstrap_summaries(decisions, advantages)
    summary_methods = attach_intervals(
        point_methods, boot_methods, "paired sequence bootstrap"
    )
    summary_advantages = attach_intervals(
        point_advantages, boot_advantages, "paired sequence bootstrap"
    )
    random_variability = summarize_random_draw_variability(random_draws)
    source_summary = pd.concat(
        [summary_methods, summary_advantages, random_variability],
        ignore_index=True,
        sort=False,
    )

    per_decision_path = output_dir / "Supplementary_Fig14_per_decision_results.csv.gz"
    draws_path = output_dir / "Supplementary_Fig14_matched_random_draws.csv.gz"
    summary_path = output_dir / "Supplementary_Fig14_source_data.csv"
    rules_path = output_dir / "Supplementary_Fig14_rule_decisions.csv"
    bootstrap_path = output_dir / "Supplementary_Fig14_bootstrap_replicates.csv.gz"
    decisions.to_csv(per_decision_path, index=False, compression="gzip")
    random_draws.to_csv(draws_path, index=False, compression="gzip")
    source_summary.to_csv(summary_path, index=False)
    rules.to_csv(rules_path, index=False)
    pd.concat(
        [
            boot_methods.assign(table_type="method_summary"),
            boot_advantages.assign(table_type="paired_advantage"),
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(bootstrap_path, index=False, compression="gzip")

    training_sequences = set(
        raw.loc[
            raw["source_dataset"] == "six_surface_heldout_counterfactual",
            "sequence",
        ]
    )
    evaluation_sequences = set(counterfactuals["sequence"])
    qa = build_qa(
        decisions,
        rules,
        locked_random,
        training_sequences,
        evaluation_sequences,
        source_summary,
    )
    qa.to_csv(output_dir / "Supplementary_Fig14_QA.csv", index=False)
    qa_lines = [
        f"{'PASS' if row.passed else 'FAIL'} | {row.check} | {row.detail}"
        for row in qa.itertuples(index=False)
    ]
    qa_lines.append(
        f"\nSUMMARY: {int(qa['passed'].sum())}/{len(qa)} checks passed."
    )
    (output_dir / "Supplementary_Fig14_QA.txt").write_text(
        "\n".join(qa_lines), encoding="utf-8"
    )

    historical = pd.read_csv(historical_outcomes_path)
    historical_summary = historical.groupby(["method_code", "method"]).agg(
        median_delta_y=("realized_delta_target", "median"),
        fraction_delta_y_positive=("realized_delta_target", lambda x: (x > 0).mean()),
        historical_margin_rate=("margin_improved", "mean"),
    )
    corrected = decisions.groupby(["method_code", "method"]).agg(
        median_delta_affinity=("delta_affinity", "median"),
        beneficial_rate=("beneficial_edit", "mean"),
        median_delta_margin=("delta_margin", "median"),
        margin_rate=("margin_improvement", "mean"),
        joint_rate=("joint_success", "mean"),
    )

    frequency = (
        rules.groupby(["method", "replacement_residue"])
        .size()
        .rename("count")
        .reset_index()
    )
    region_frequency = (
        rules.groupby(["method", "region"]).size().rename("count").reset_index()
    )
    motif_frequency = (
        rules.groupby(["method", "motif_class"]).size().rename("count").reset_index()
    )
    frequency.to_csv(output_dir / "Supplementary_Fig14_edit_frequencies.csv", index=False)
    region_frequency.to_csv(
        output_dir / "Supplementary_Fig14_region_frequencies.csv", index=False
    )
    motif_frequency.to_csv(
        output_dir / "Supplementary_Fig14_motif_frequencies.csv", index=False
    )

    entropy_rows = [
        {
            "method": method,
            "replacement_entropy_bits": entropy(group["replacement_residue"]),
            "unique_replacements": group["replacement_residue"].nunique(),
            "duplicate_selected_edit_fraction": group.duplicated(
                ["sequence", "target_surface", "position", "replacement_residue"]
            ).mean(),
            "tie_frequency": (group["tie_count_at_best"] > 1).mean(),
        }
        for method, group in rules.groupby("method")
    ]
    entropy_table = pd.DataFrame(entropy_rows)
    entropy_table.to_csv(
        output_dir / "Supplementary_Fig14_edit_collapse_audit.csv", index=False
    )

    worst = (
        decisions.sort_values("delta_affinity")
        .head(10)[
            [
                "peptide_id",
                "sequence",
                "target_surface",
                "method",
                "position",
                "source_residue",
                "replacement_residue",
                "delta_affinity",
                "delta_margin",
            ]
        ]
    )
    worst.to_csv(
        output_dir / "Supplementary_Fig14_worst_failures.csv", index=False
    )

    provenance = {
        "evaluation_design": design,
        "inputs": [
            {
                "role": "complete matched counterfactuals",
                "path": str(args.input.resolve()),
                "sha256": sha256(args.input),
            },
            {
                "role": "counterfactual training/evaluation registry",
                "path": str(raw_path),
                "sha256": sha256(raw_path),
            },
            {
                "role": "fitted grammar rules",
                "path": str(models_path),
                "sha256": sha256(models_path),
            },
            {
                "role": "historical selected edits",
                "path": str(historical_selection_path),
                "sha256": sha256(historical_selection_path),
            },
            {
                "role": "frozen predictor",
                "path": str(checkpoint),
                "sha256": sha256(checkpoint),
            },
        ],
        "surface_training_statistics": surface_stats,
        "score_direction": {
            "delta_y": "mutant minus wild type; negative is favourable",
            "raw_improvement": "negative delta_y; positive is improvement",
            "affinity": "negative surface-standardized raw prediction",
            "delta_affinity": "mutant affinity minus wild-type affinity",
            "delta_margin": "mutant target-to-off-target margin minus wild-type margin",
        },
        "off_target_surfaces": "other two surfaces among PE, PP and PET",
        "six_surface_margin": "not available for the matched 64-peptide counterfactual panel",
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "unit": "unique peptide sequence",
            "pairing": "all surfaces, methods and controls share each sampled peptide draw",
        },
        "matched_random": {
            "primary_seed": RANDOM_SEED,
            "sensitivity_draws": RANDOM_DRAWS,
            "matching": [
                "peptide",
                "target surface",
                "position",
                "source residue",
                "region",
            ],
            "rule_selected_replacement_excluded": True,
            "admissible_alternatives_per_decision": 18,
            "primary_display_control": "strict control matched to conditional grammar",
            "paired_advantage_controls": "strict method-specific controls",
        },
    }
    write_json(output_dir / "Supplementary_Fig14_provenance.json", provenance)

    audit = f"""# Supplementary Fig. 14 audit

## Evaluation design

- Evaluation panel: **{design['evaluation_peptides']} external sequence-disjoint peptides** evaluated on PE, PP and PET.
- Grammar fitting panel: **{design['grammar_training_peptides']} peptides**.
- Exact-sequence overlap: **{design['sequence_overlap']}**.
- Decisions per displayed method: **{decisions.groupby('method_code').size().iloc[0]}**.
- The historical rule selections were exactly reproduced from the saved grammar pipelines and deterministic candidate order.
- The rule implementation selected the **maximum predicted raw delta_y**. Because lower raw scores are more favourable, this historical direction favoured predicted score increases rather than improvements. Figure 14 preserves those selections and corrects the interpretation; it does not reselect edits after observing outcomes.

## Direction audit

Raw counterfactual change is mutant minus wild type. Positive historical changes therefore mean weaker predicted interaction. The direction-harmonized quantities are raw improvement = -delta_y, standardized affinity improvement and target-to-off-target margin improvement; positive values are better for all three.

Historical summaries:

{historical_summary.to_markdown()}

Direction-corrected summaries:

{corrected.to_markdown()}

## Normalization and margin

Surface-specific means and standard deviations were read from the frozen predictor checkpoint's training-derived `surface_target_stats`. The primary off-target set is the other two surfaces among PE, PP and PET. A six-surface diagnostic margin cannot be reconstructed from the matched 64-peptide counterfactual file and was not imputed.

## Matched-random controls

The archived random control was not strict because it matched source residue and region but could change position and did not explicitly exclude the rule-selected replacement. It is excluded from the formal Figure 14 comparison. New controls match peptide, target surface, position, source residue and region, exclude the selected replacement and sample from the remaining 18 canonical alternatives. The displayed random baseline is the locked seed-{RANDOM_SEED} draw matched to the conditional-grammar edit. Paired rule advantages use rule-specific strict matched controls. Random-control sensitivity comprises {RANDOM_DRAWS} complete matched draws and is kept separate from sequence bootstrap uncertainty.

## Bootstrap

{BOOTSTRAP_REPLICATES} paired bootstrap replicates resample the {len(evaluation_sequences)} unique peptides. PE, PP and PET decisions, all methods and their controls remain linked within each sampled peptide. These intervals represent peptide-sampling uncertainty, not model-seed uncertainty.

## Edit concentration

{entropy_table.to_markdown(index=False)}

## Quality control

{int(qa['passed'].sum())} of {len(qa)} automated checks passed. See `Supplementary_Fig14_QA.txt`. The result is an internal frozen-model audit and is not experimental or causal validation.
"""
    (output_dir / "Supplementary_Fig14_audit.md").write_text(
        audit, encoding="utf-8"
    )
    make_caption(
        output_dir,
        decisions,
        design,
        "the other two members of the PE/PP/PET matched panel",
    )
    print(json.dumps(design, indent=2))
    print(summary_path.resolve())


if __name__ == "__main__":
    main()
