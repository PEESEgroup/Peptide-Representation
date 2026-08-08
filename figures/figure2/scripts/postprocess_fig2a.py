from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_fig2a import DATA, LOGS, N_BOOT, PLOTS, SEED, SURFACES, plot


def cluster_index(frame: pd.DataFrame) -> list[np.ndarray]:
    return [g.index.to_numpy() for _, g in frame.groupby("Sequence", sort=True)]


def fast_deciles(residue: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 1)
    groups = cluster_index(residue)
    sensitivity = residue["sensitivity"].to_numpy(float)
    records = []
    for control, col in [
        ("pooling evidence", "evidence_decile"),
        ("within-sequence permuted", "permuted_decile"),
    ]:
        decile = residue[col].to_numpy(int)
        point = residue.groupby(col, observed=True)["sensitivity"].median()
        boots = np.full((N_BOOT, 10), np.nan)
        for b in range(N_BOOT):
            chosen = rng.integers(0, len(groups), size=len(groups))
            idx = np.concatenate([groups[i] for i in chosen])
            for d in range(1, 11):
                mask = decile[idx] == d
                if mask.any():
                    boots[b, d - 1] = np.median(sensitivity[idx][mask])
        for d in range(1, 11):
            vals = boots[:, d - 1]
            records.append(
                {
                    "control": control,
                    "evidence_decile": d,
                    "median_sensitivity": float(point.loc[d]),
                    "ci_low": float(np.nanpercentile(vals, 2.5)),
                    "ci_high": float(np.nanpercentile(vals, 97.5)),
                    "n_positions": int((residue[col] == d).sum()),
                    "n_sequences": int(residue.loc[residue[col] == d, "Sequence"].nunique()),
                    "bootstrap_unit": "sequence",
                    "bootstrap_replicates": N_BOOT,
                }
            )
    return pd.DataFrame(records)


def fast_enrichment(residue: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 2)
    records = []
    for surface in SURFACES:
        sub = residue[residue["surface"] == surface].reset_index(drop=True)
        groups = cluster_index(sub)
        sens = sub["sensitivity"].to_numpy(float)
        top = sub["evidence_decile"].to_numpy(int) == 10

        def stat(idx: np.ndarray) -> float:
            return float(np.median(sens[idx][top[idx]]) / np.median(sens[idx]))

        all_idx = np.arange(len(sub))
        point = stat(all_idx)
        vals = np.empty(N_BOOT)
        for b in range(N_BOOT):
            chosen = rng.integers(0, len(groups), size=len(groups))
            vals[b] = stat(np.concatenate([groups[i] for i in chosen]))
        records.append(
            {
                "surface": surface,
                "top_evidence_definition": "within-sample evidence decile 10",
                "enrichment": point,
                "ci_low": float(np.percentile(vals, 2.5)),
                "ci_high": float(np.percentile(vals, 97.5)),
                "n_samples": int(sub["sequence_id"].nunique()),
                "n_sequences": int(sub["Sequence"].nunique()),
                "bootstrap_unit": "sequence",
                "bootstrap_replicates": N_BOOT,
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    residue = pd.read_csv(DATA / "fig2a_residue_evidence.csv")
    effects = pd.read_parquet(DATA / "fig2a_counterfactual_effects.parquet")
    deciles = fast_deciles(residue)
    enrichment = fast_enrichment(residue)
    deciles.to_csv(DATA / "fig2a_decile_summary.csv", index=False)
    enrichment.to_csv(DATA / "fig2a_surface_enrichment.csv", index=False)
    plot(deciles, enrichment)
    report = {
        "sampling": "2 rows per surface × observed-score decile, fixed seed 20260723",
        "n_samples": int(residue["sequence_id"].nunique()),
        "n_unique_sequences": int(residue["Sequence"].nunique()),
        "n_mutants": int(len(effects)),
        "evidence": "mean base_attn across four gated pooling queries",
        "sensitivity": "median absolute prediction delta across 19 alternatives",
        "permuted_control": "one deterministic within-sample evidence permutation",
        "bootstrap": {"unit": "sequence", "replicates": N_BOOT, "interval": "percentile 95%"},
        "completion_note": "Inference outputs were complete; bootstrap postprocessing was resumed with an equivalent indexed implementation.",
    }
    (LOGS / "fig2a_build_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
