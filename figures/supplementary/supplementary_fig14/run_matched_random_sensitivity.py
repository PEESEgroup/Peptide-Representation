from __future__ import annotations

import numpy as np
import pandas as pd

import run_matched_random_sensitivity_legacy as _legacy
from run_matched_random_sensitivity_legacy import *  # noqa: F401,F403


def build_random_draws(
    rule_decisions: pd.DataFrame,
    counterfactuals: pd.DataFrame,
    surface_stats: dict[str, dict[str, float]],
    n_draws: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Indexed implementation of strict matched-random sensitivity draws."""
    rng = np.random.default_rng(seed)
    edit_lookup = {
        (sequence, int(position), replacement): group
        for (sequence, position, replacement), group in counterfactuals.groupby(
            ["sequence", "position", "replacement_residue"], sort=False
        )
    }
    replacement_lookup = {
        (sequence, int(position), source): sorted(set(group["replacement_residue"]))
        for (sequence, position, source), group in counterfactuals.groupby(
            ["sequence", "position", "source_residue"], sort=False
        )
    }
    records: list[dict] = []
    ordered = rule_decisions.sort_values(
        ["method_code", "peptide_id", "target_surface"]
    ).reset_index(drop=True)
    for draw in range(n_draws):
        for row in ordered.itertuples(index=False):
            pool = [
                aa
                for aa in replacement_lookup[
                    (row.sequence, int(row.position), row.source_residue)
                ]
                if aa != row.source_residue and aa != row.replacement_residue
            ]
            if len(pool) != 18:
                raise ValueError(
                    f"Expected 18 strict alternatives; found {len(pool)} for "
                    f"{row.sequence}:{row.position}."
                )
            replacement = pool[int(rng.integers(0, len(pool)))]
            cf_rows = edit_lookup[
                (row.sequence, int(row.position), replacement)
            ]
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
    _legacy.build_random_draws = build_random_draws
    _legacy.main()


if __name__ == "__main__":
    main()
