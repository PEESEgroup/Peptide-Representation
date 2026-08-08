from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SURFACES = ("PE", "PP", "PET")


def score_edit(
    rows: pd.DataFrame,
    target_surface: str,
    surface_stats: dict[str, dict[str, float]],
) -> dict[str, float | bool]:
    """Score one single-site edit across the three matched surfaces."""
    by_surface = rows.set_index("surface")
    if set(by_surface.index) != set(SURFACES):
        raise ValueError("Each edit must have exactly one PE, PP and PET prediction.")

    wt_affinity: dict[str, float] = {}
    mutant_affinity: dict[str, float] = {}
    for surface in SURFACES:
        mean = surface_stats[surface]["mean"]
        std = surface_stats[surface]["std"]
        wt = float(by_surface.loc[surface, "wild_type_prediction"])
        mutant = float(by_surface.loc[surface, "mutant_prediction"])
        wt_affinity[surface] = -(wt - mean) / std
        mutant_affinity[surface] = -(mutant - mean) / std

    target = target_surface
    off_targets = [surface for surface in SURFACES if surface != target]
    delta_y = float(by_surface.loc[target, "delta_y"])
    raw_improvement = -delta_y
    delta_affinity = mutant_affinity[target] - wt_affinity[target]
    wt_margin = wt_affinity[target] - max(wt_affinity[s] for s in off_targets)
    mutant_margin = mutant_affinity[target] - max(
        mutant_affinity[s] for s in off_targets
    )
    delta_margin = mutant_margin - wt_margin
    worst_off_target_change = max(
        mutant_affinity[s] - wt_affinity[s] for s in off_targets
    )
    return {
        "delta_y_target": delta_y,
        "raw_improvement": raw_improvement,
        "wt_target_affinity": wt_affinity[target],
        "mutant_target_affinity": mutant_affinity[target],
        "delta_affinity": delta_affinity,
        "wt_margin": wt_margin,
        "mutant_margin": mutant_margin,
        "delta_margin": delta_margin,
        "beneficial_edit": delta_affinity > 0,
        "margin_improvement": delta_margin > 0,
        "joint_success": (delta_affinity > 0) and (delta_margin > 0),
        "worst_off_target_change": worst_off_target_change,
        **{
            f"wt_score_{surface}": float(
                by_surface.loc[surface, "wild_type_prediction"]
            )
            for surface in SURFACES
        },
        **{
            f"mutant_score_{surface}": float(
                by_surface.loc[surface, "mutant_prediction"]
            )
            for surface in SURFACES
        },
    }


def candidate_rows(
    counterfactuals: pd.DataFrame,
    sequence: str,
    position: int,
    replacement: str,
) -> pd.DataFrame:
    rows = counterfactuals[
        (counterfactuals["sequence"] == sequence)
        & (counterfactuals["position"] == position)
        & (counterfactuals["replacement_residue"] == replacement)
    ]
    if len(rows) != len(SURFACES):
        raise ValueError(
            f"Expected three surface rows for {sequence}, position {position}, "
            f"replacement {replacement}; found {len(rows)}."
        )
    return rows


def admissible_replacements(
    counterfactuals: pd.DataFrame,
    sequence: str,
    position: int,
    source_residue: str,
    selected_replacement: str,
) -> list[str]:
    rows = counterfactuals[
        (counterfactuals["sequence"] == sequence)
        & (counterfactuals["position"] == position)
        & (counterfactuals["source_residue"] == source_residue)
    ]
    replacements = sorted(set(rows["replacement_residue"]))
    replacements = [
        aa
        for aa in replacements
        if aa != source_residue and aa != selected_replacement
    ]
    if len(replacements) != 18:
        raise ValueError(
            f"Strict matched-random pool should contain 18 alternatives; "
            f"found {len(replacements)} for {sequence}:{position}."
        )
    return replacements


def build_random_draws(
    rule_decisions: pd.DataFrame,
    counterfactuals: pd.DataFrame,
    surface_stats: dict[str, dict[str, float]],
    n_draws: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate strict matched controls for every rule decision.

    Each draw is a complete matched-random audit dataset. Draws are not treated
    as independent peptides.
    """
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    ordered = rule_decisions.sort_values(
        ["method_code", "peptide_id", "target_surface"]
    ).reset_index(drop=True)
    for draw in range(n_draws):
        for row in ordered.itertuples(index=False):
            pool = admissible_replacements(
                counterfactuals,
                row.sequence,
                int(row.position),
                row.source_residue,
                row.replacement_residue,
            )
            replacement = pool[int(rng.integers(0, len(pool)))]
            cf_rows = candidate_rows(
                counterfactuals, row.sequence, int(row.position), replacement
            )
            metrics = score_edit(cf_rows, row.target_surface, surface_stats)
            records.append(
                {
                    "peptide_id": row.peptide_id,
                    "sequence": row.sequence,
                    "target_surface": row.target_surface,
                    "reference_for_method_code": row.method_code,
                    "reference_for_method": row.method,
                    "position": int(row.position),
                    "region": row.region,
                    "source_residue": row.source_residue,
                    "rule_replacement_residue": row.replacement_residue,
                    "random_replacement_residue": replacement,
                    "random_draw": draw,
                    "random_seed": seed,
                    "admissible_alternative_count": len(pool),
                    **metrics,
                }
            )
    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate strict matched-random sensitivity draws for Supplementary Fig. 14."
    )
    parser.add_argument("--rule-decisions", required=True, type=Path)
    parser.add_argument("--counterfactuals", required=True, type=Path)
    parser.add_argument("--normalization", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rule_decisions = pd.read_csv(args.rule_decisions)
    counterfactuals = pd.read_csv(args.counterfactuals)
    normalization = pd.read_csv(args.normalization).set_index("surface")
    stats = {
        surface: {
            "mean": float(normalization.loc[surface, "training_mean"]),
            "std": float(normalization.loc[surface, "training_std"]),
        }
        for surface in SURFACES
    }
    draws = build_random_draws(
        rule_decisions,
        counterfactuals,
        stats,
        n_draws=args.draws,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draws.to_csv(args.output, index=False, compression="gzip")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
