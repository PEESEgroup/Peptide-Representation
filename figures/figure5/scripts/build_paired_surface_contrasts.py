from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from compute_controlled_cse import controlled_estimate
from figure5_common import DATA, PAIRED_SURFACES, REPORTS, ensure_dirs

SOURCE = "matched_64_PE_PP_PET_counterfactual"
BOOTSTRAPS = 1000
SEED = 20260725


def _subset_edit(
    seq_effects: pd.DataFrame, from_aa: str, to_aa: str
) -> pd.DataFrame:
    return seq_effects[
        (seq_effects["from_aa"] == from_aa) & (seq_effects["to_aa"] == to_aa)
    ].copy()


def _surface_estimates(group: pd.DataFrame) -> dict[str, float]:
    out = {}
    for surface in PAIRED_SURFACES:
        est, _, _, _ = controlled_estimate(
            group[group["surface"] == surface], min_stratum=5
        )
        out[surface] = est
    return out


def main() -> None:
    ensure_dirs()
    seq = pd.read_parquet(DATA / "sequence_level_edit_effects.parquet")
    seq = seq[seq["source_dataset"] == SOURCE].copy()
    groups = seq["sequence_id"].drop_duplicates().sort_values().to_numpy()

    # Sequence-level stability selection: each held-out fold never contributes to
    # the discovery ranking that selected its candidate edit.
    selection = {}
    gkf = GroupKFold(n_splits=5)
    dummy = pd.DataFrame({"sequence_id": groups})
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(
        gkf.split(dummy, groups=groups), start=1
    ):
        discovery_ids = set(groups[train_idx])
        heldout_ids = set(groups[test_idx])
        disc = seq[seq["sequence_id"].isin(discovery_ids)]
        ranked = []
        for (from_aa, to_aa), edit in disc.groupby(
            ["from_aa", "to_aa"], observed=True
        ):
            effects, supports = {}, {}
            for surface in PAIRED_SURFACES:
                s = edit[edit["surface"] == surface]
                effects[surface] = float(s["sequence_mean_delta"].mean()) if len(s) else np.nan
                supports[surface] = int(s["sequence_id"].nunique())
            if min(supports.values()) < 5 or not all(
                np.isfinite(list(effects.values()))
            ):
                continue
            variance = float(np.var(list(effects.values()), ddof=0))
            ranked.append((variance, min(supports.values()), from_aa, to_aa))
        ranked.sort(reverse=True)
        selected = {(r[2], r[3]) for r in ranked[:16]}
        for edit in selected:
            selection[edit] = selection.get(edit, 0) + 1
        for from_aa, to_aa in sorted(selected):
            held = seq[
                seq["sequence_id"].isin(heldout_ids)
                & seq["from_aa"].eq(from_aa)
                & seq["to_aa"].eq(to_aa)
            ]
            for surface in PAIRED_SURFACES:
                s = held[held["surface"] == surface]
                fold_rows.append(
                    {
                        "fold": fold,
                        "from_aa": from_aa,
                        "to_aa": to_aa,
                        "surface": surface,
                        "heldout_mean_delta": (
                            float(s["sequence_mean_delta"].mean()) if len(s) else np.nan
                        ),
                        "heldout_support": int(s["sequence_id"].nunique()),
                    }
                )
    pd.DataFrame(fold_rows).to_csv(
        DATA / "fig5a_crossfit_fold_effects.csv", index=False
    )

    cse = pd.read_csv(DATA / "controlled_cse_all_surfaces.csv")
    cse = cse[
        (cse["source_dataset"] == SOURCE)
        & cse["surface"].isin(PAIRED_SURFACES)
        & cse["controlled_cse"].notna()
    ].copy()
    wide = cse.pivot_table(
        index=["from_aa", "to_aa"],
        columns="surface",
        values="controlled_cse",
        aggfunc="first",
    ).dropna(subset=PAIRED_SURFACES)
    support = cse.pivot_table(
        index=["from_aa", "to_aa"],
        columns="surface",
        values="eligible_sequences",
        aggfunc="first",
    ).reindex(wide.index)
    stable = wide.reset_index()
    stable["selection_count"] = [
        selection.get((f, t), 0) for f, t in zip(stable.from_aa, stable.to_aa)
    ]
    stable["selection_frequency"] = stable["selection_count"] / 5.0
    stable["interaction_variance"] = stable[PAIRED_SURFACES].var(axis=1, ddof=0)
    stable["minimum_support"] = support.min(axis=1).to_numpy()
    stable["sign_switch"] = (
        (stable[PAIRED_SURFACES].min(axis=1) < 0)
        & (stable[PAIRED_SURFACES].max(axis=1) > 0)
    )
    stable = stable.sort_values(
        ["selection_frequency", "interaction_variance", "minimum_support"],
        ascending=[False, False, False],
    ).head(14)
    stable["edit"] = stable["from_aa"] + r"$\rightarrow$" + stable["to_aa"]
    stable["rank"] = np.arange(1, len(stable) + 1)

    rng = np.random.default_rng(SEED)
    boot_rows = []
    for row in stable.itertuples(index=False):
        edit = _subset_edit(seq, row.from_aa, row.to_aa)
        wide_edit = (
            edit.pivot_table(
                index=["sequence_id", "stratum"],
                columns="surface",
                values="sequence_mean_delta",
                aggfunc="first",
            )
            .dropna(subset=PAIRED_SURFACES)
            .reset_index()
        )
        available_ids = wide_edit["sequence_id"].to_numpy()
        strata = wide_edit["stratum"].to_numpy()
        values = wide_edit[PAIRED_SURFACES].to_numpy(float)
        unique_strata = np.unique(strata)
        for b in range(BOOTSTRAPS):
            sampled_idx = rng.integers(0, len(available_ids), size=len(available_ids))
            sampled_strata = strata[sampled_idx]
            sampled_values = values[sampled_idx]
            eligible_mask = np.zeros(len(sampled_idx), dtype=bool)
            for stratum in unique_strata:
                mask = sampled_strata == stratum
                if int(mask.sum()) >= 5:
                    eligible_mask |= mask
            if eligible_mask.any():
                means = np.mean(sampled_values[eligible_mask], axis=0)
                estimates = dict(zip(PAIRED_SURFACES, means))
            else:
                estimates = {surface: np.nan for surface in PAIRED_SURFACES}
            boot_rows.append(
                {
                    "bootstrap": b,
                    "from_aa": row.from_aa,
                    "to_aa": row.to_aa,
                    **estimates,
                    "PE_minus_PP": estimates["PE"] - estimates["PP"],
                    "PE_minus_PET": estimates["PE"] - estimates["PET"],
                    "PP_minus_PET": estimates["PP"] - estimates["PET"],
                }
            )
    boot = pd.DataFrame(boot_rows)
    boot.to_parquet(DATA / "fig5a_bootstrap.parquet", index=False)

    effect_rows, contrast_rows = [], []
    for row in stable.itertuples(index=False):
        b = boot[(boot.from_aa == row.from_aa) & (boot.to_aa == row.to_aa)]
        cis = {}
        for surface in PAIRED_SURFACES:
            vals = b[surface].dropna()
            lo, hi = np.quantile(vals, [0.025, 0.975]) if len(vals) else (np.nan, np.nan)
            cis[surface] = (float(lo), float(hi))
            effect_rows.append(
                {
                    "edit": row.edit,
                    "rank": row.rank,
                    "from_aa": row.from_aa,
                    "to_aa": row.to_aa,
                    "surface": surface,
                    "controlled_cse": float(getattr(row, surface)),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "minimum_support": int(row.minimum_support),
                    "selection_frequency": float(row.selection_frequency),
                    "interaction_variance": float(row.interaction_variance),
                    "sign_switch": bool(row.sign_switch),
                }
            )
        contrast_defs = [
            ("PE-PP", "PE_minus_PP", "PE", "PP"),
            ("PE-PET", "PE_minus_PET", "PE", "PET"),
            ("PP-PET", "PP_minus_PET", "PP", "PET"),
        ]
        robust_any = False
        for label, col, a, c in contrast_defs:
            vals = b[col].dropna()
            lo, hi = np.quantile(vals, [0.025, 0.975]) if len(vals) else (np.nan, np.nan)
            estimate = float(getattr(row, a) - getattr(row, c))
            robust = bool(
                (
                    cis[a][0] > 0
                    and cis[c][1] < 0
                    and (lo > 0 or hi < 0)
                )
                or (
                    cis[c][0] > 0
                    and cis[a][1] < 0
                    and (lo > 0 or hi < 0)
                )
            )
            robust_any = robust_any or robust
            contrast_rows.append(
                {
                    "edit": row.edit,
                    "rank": row.rank,
                    "from_aa": row.from_aa,
                    "to_aa": row.to_aa,
                    "contrast": label,
                    "controlled_contrast": estimate,
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "robust_sign_reversal": robust,
                }
            )
        stable.loc[
            (stable.from_aa == row.from_aa) & (stable.to_aa == row.to_aa),
            "robust_sign_reversal",
        ] = robust_any

    effects = pd.DataFrame(effect_rows)
    contrasts = pd.DataFrame(contrast_rows)
    effects.to_csv(DATA / "fig5a_matched_cse.csv", index=False)
    contrasts.to_csv(DATA / "fig5a_surface_contrasts.csv", index=False)
    stable.to_csv(DATA / "fig5a_stable_edits.csv", index=False)

    report = {
        "matched_sequences": int(len(groups)),
        "complete_surface_pairing": True,
        "crossfit_folds": 5,
        "discovery_edits_per_fold": 16,
        "displayed_stable_edits": int(len(stable)),
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_unit": "sequence",
        "robust_sign_reversals": int(
            stable["robust_sign_reversal"].fillna(False).sum()
        ),
    }
    (REPORTS / "fig5a_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

