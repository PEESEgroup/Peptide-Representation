from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figure2_revision"
DATA = OUT / "data"
FINAL = OUT / "final"
REPORTS = OUT / "reports"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    a_residue = pd.read_csv(DATA / "fig2a_residue_evidence.csv")
    a_effects = pd.read_parquet(DATA / "fig2a_counterfactual_effects.parquet")
    b_metrics = pd.read_csv(DATA / "fig2b_metrics.csv")
    c_metrics = pd.read_csv(DATA / "fig2c_metrics.csv").set_index("surface")
    d_effects = pd.read_parquet(DATA / "fig2d_counterfactual_effects.parquet")
    d_ranked = pd.read_csv(DATA / "fig2d_ranked_region_residues.csv")
    q = json.loads((OUT / "logs" / "fig2b_build_report.json").read_text(encoding="utf-8"))

    caption = f"""# Figure 2 | Surface-conditioned sequence modelling and model-derived substitution effects

**a, Pooling evidence tracks counterfactual sensitivity.** The analysis used {a_residue['sequence_id'].nunique()} peptide–surface samples selected before inference by deterministic stratification across six surfaces and observed-score deciles from the held-out, sequence-disjoint test split. Pooling evidence is the mean residue-level base-pooling weight across the model's four gated queries; it is not an attention attribution. Model-derived counterfactual sensitivity is the median absolute prediction change across the 19 alternative standard amino acids at each position. The dashed control permutes evidence within each peptide. Shaded bands and enrichment error bars are sequence-cluster percentile 95% confidence intervals from 2,000 bootstrap replicates. Surface enrichment is the median sensitivity in the highest within-peptide evidence decile divided by the median across all positions.

**b, Ablation performance across hard evaluation regimes.** Points show ΔRMSE = RMSE(global sequence–surface fusion) − RMSE(method), so positive values favour the indicated method. All variants use the same held-out test rows. Overall evaluation includes {int(b_metrics.loc[b_metrics['regime'].eq('Overall'), 'n_rows'].iloc[0]):,} observations; the hard-sequence regime contains {int(b_metrics.loc[b_metrics['regime'].eq('Hard sequence'), 'n_rows'].iloc[0]):,} sequences whose nearest training sequence is more than two Hamming substitutions away or has no comparable match; and the score-tail regime contains {int(b_metrics.loc[b_metrics['regime'].eq('Score tail'), 'n_rows'].iloc[0]):,} observations outside the training-score 10th–90th percentile interval ({q['training_q10']:.3f} to {q['training_q90']:.3f}). Error bars are paired sequence-cluster percentile 95% confidence intervals from 1,000 bootstrap replicates.

**c, Observed versus predicted scores across material surfaces.** Hexagonal bins show the held-out sequence-disjoint test predictions for PE, PP, PET, PVC, NYLON and PMMA with common axis limits and a common identity line. The descriptor-aware surface-conditioned motif–tail pooling model achieved overall $R^2$ = {c_metrics.loc['Overall','r2']:.4f}, RMSE = {c_metrics.loc['Overall','rmse']:.4f}, MAE = {c_metrics.loc['Overall','mae']:.4f} across $N$ = {int(c_metrics.loc['Overall','n']):,} peptide–surface observations.

**d, Matched peptides reveal surface-dependent substitution effects.** Saturation mutagenesis was performed in silico for 64 matched peptides evaluated on PE, PP and PET ({len(d_effects):,} peptide–surface–position–alternative effects). Values are model-predicted substitution effects, defined as mutant prediction minus wild-type prediction. The heat map reports median signed effects by position and paired surface contrasts computed for the same peptide, position and alternative amino acid. Because the fitted configuration does not define positional tail widths, regions were predeclared as the exact first residue, interior residues and exact last residue. The right panel shows the eight region × original-residue groups with the largest max–min range among paired surface medians, requiring at least five complete peptides; error bars are sequence-cluster percentile 95% confidence intervals from 2,000 bootstrap replicates. No multiple-comparison correction was applied; ranking is descriptive and predeclared.
"""
    (FINAL / "Figure2_caption.md").write_text(caption, encoding="utf-8")

    report = f"""# Figure 2 revision — build report

Generated: {datetime.now().isoformat(timespec='seconds')}

## Outcome

The revised Figure 2 was built from audited project results plus diagnostic inference on the local NVIDIA GeForce RTX 2060. No main model was retrained, no existing result was overwritten, and no experimental mutational or attribution claim was inferred from model outputs.

## Model and split identity

- Functional name used in the figure: **descriptor-aware surface-conditioned motif–tail pooling**.
- Checkpoint: `{(ROOT / 'seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp' / 'k1_default' / 'best_train32_model_calibrated.pt').resolve()}`
- Configuration: `{(ROOT / 'seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp' / 'k1_default' / 'train32_config.json').resolve()}`
- Stage-1 sequence encoder/adapter: `{(ROOT / 'seq2surface_runs_transf_6suf_real5d_train17_v2_cached_stronger' / 'stage1_best_adapter.pt').resolve()}`
- Test prediction source: `{(ROOT / 'seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp' / 'k1_default' / 'predicted_scores_train32_k1_default.csv').resolve()}`
- Dataset: `{(ROOT / 'sequence_surface_dataset_real5d_6surface.csv').resolve()}`
- Split: exact seed-42, 70/15/15 sequence-disjoint reconstruction; the prediction export matches the reconstructed test rows, order and observed scores.

Historical predictions were generated on a different GPU environment. Local RTX 2060 inference was therefore treated as a unified diagnostic recomputation environment. On the 36-row parity audit, the local path differed from the historical export by at most 0.0084997 score units, while enabling or disabling auxiliary evidence returned identical scores to machine precision. Pooling evidence summed to one over valid residues. This hardware-level provenance difference is recorded; no historical and local predictions were mixed within a counterfactual contrast.

## Panel provenance and results

### Figure 2a

- Existing held-out prediction file supplied the split, surface and observed-score strata.
- New RTX 2060 inference: {len(a_effects):,} single-substitution predictions from {a_residue['sequence_id'].nunique()} preselected peptide–surface samples; {len(a_residue):,} residue-level evidence rows.
- Evidence: actual `base_attn` pooling weights averaged over four gated queries. It is reported as pooling evidence, not continuous attention or causal attribution.
- Sensitivity: median absolute mutant-minus-wild-type score across 19 alternatives.
- Sequence-cluster bootstrap: 2,000 replicates.

### Figure 2b

- Existing prediction CSVs for eight common-split variants were used:
  `full_scmtp`, `no_high_tail`, `no_low_tail`, `no_surface_conditioned_attention`,
  `normal_motif_pooling`, `single_residue_only`, `no_cached_global_embedding`,
  and `no_motif_branch`.
- Code/config evidence maps `no_motif_branch` to the displayed global sequence–surface fusion baseline. All other run identities remain traceable in `reports/ablation_mapping.csv` and `data/fig2b_metrics.csv`.
- Hard sequence uses the existing `gt2_or_no_match` nearest-training Hamming-distance diagnostic.
- Score tail uses training-score q10={q['training_q10']:.6f} and q90={q['training_q90']:.6f}; thresholds were not selected on test performance.
- Paired sequence-cluster bootstrap: 1,000 replicates.

### Figure 2c

- Existing held-out test predictions only; no inference was needed.
- Observed column: `Score`; predicted column: `predicted_score`; arrays are distinct and exact duplicate exports are absent.
- Overall: R²={c_metrics.loc['Overall','r2']:.6f}, RMSE={c_metrics.loc['Overall','rmse']:.6f}, MAE={c_metrics.loc['Overall','mae']:.6f}, N={int(c_metrics.loc['Overall','n']):,}.
- Worst-surface R²: {c_metrics.drop(index='Overall')['r2'].min():.6f}.

### Figure 2d

- Matched set: 64 complete peptides × PE/PP/PET from `{(ROOT / 'train35C64_PE_PP_PET_export_20260623_1121' / 'tables' / 'train35C64_PE_PP_PET_scores_raw_and_calibrated.csv').resolve()}`.
- New RTX 2060 inference: {len(d_effects):,} model-predicted substitution effects.
- The six natural one-substitution peptide pairs in the 64-peptide collection were audited and judged insufficient as standalone replacement evidence. They were not used to select or validate the displayed signatures.
- The model configuration contains low/high **score** branches but no positional N/C-tail width. Figure regions therefore use exact residue 1, interior residues and exact residue L; no unverified tail width was invented.
- Ranking rule: descending max–min range of paired PE/PP/PET medians, at least five complete peptides; the first eight groups are displayed.
- Sequence-cluster bootstrap: 2,000 replicates.

## Missing or deliberately excluded evidence

- No uncertainty head, causal attribution, experimental mutational scan or calibrated attention result was found or claimed.
- Hard pooling selection flags were not used because the verified auxiliary output supplied continuous pooling weights.
- Natural one-mutant pairs were too sparse and positionally restricted for Figure 2d.
- No main model training was run.
- No multiple-comparison correction was applied to the descriptive region × residue ranking.

## Outputs

- `final/Figure2_SC_MTP.svg`
- `final/Figure2_SC_MTP.pdf`
- `final/Figure2_SC_MTP_600dpi.png`
- `final/Figure2_caption.md`
- Individual SVG/PDF/PNG panels in `plots/`
- Source CSV/Parquet files in `data/`
- Reproduction scripts in `scripts/`
- Inventory, provenance and mapping reports in `reports/`
"""
    (OUT / "BUILD_REPORT.md").write_text(report, encoding="utf-8")

    key_outputs = [
        FINAL / "Figure2_SC_MTP.svg",
        FINAL / "Figure2_SC_MTP.pdf",
        FINAL / "Figure2_SC_MTP_600dpi.png",
        DATA / "fig2a_residue_evidence.csv",
        DATA / "fig2a_counterfactual_effects.parquet",
        DATA / "fig2b_metrics.csv",
        DATA / "fig2b_bootstrap_samples.parquet",
        DATA / "fig2c_predictions_used.csv",
        DATA / "fig2c_metrics.csv",
        DATA / "fig2d_counterfactual_effects.parquet",
        DATA / "fig2d_position_summary.csv",
        DATA / "fig2d_surface_contrasts.csv",
        DATA / "fig2d_ranked_region_residues.csv",
    ]
    provenance = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "root": str(ROOT.resolve()),
        "local_inference_device": "NVIDIA GeForce RTX 2060",
        "main_model_retrained": False,
        "new_inference": {
            "fig2a_mutants": int(len(a_effects)),
            "fig2d_effects": int(len(d_effects)),
        },
        "outputs": [
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in key_outputs
        ],
    }
    (OUT / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
