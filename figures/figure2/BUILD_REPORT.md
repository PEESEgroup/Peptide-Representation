# Figure 2 revision — build report

Generated: 2026-07-23T22:04:46

## Outcome

The revised Figure 2 was built from audited project results plus diagnostic inference on the local NVIDIA GeForce RTX 2060. No main model was retrained, no existing result was overwritten, and no experimental mutational or attribution claim was inferred from model outputs.

## Model and split identity

- Functional name used in the figure: **descriptor-aware surface-conditioned motif–tail pooling**.
- Checkpoint: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\best_train32_model_calibrated.pt`
- Configuration: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\train32_config.json`
- Stage-1 sequence encoder/adapter: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train17_v2_cached_stronger\stage1_best_adapter.pt`
- Test prediction source: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\predicted_scores_train32_k1_default.csv`
- Dataset: `<ORIGINAL_PROJECT_ROOT>\sequence_surface_dataset_real5d_6surface.csv`
- Split: exact seed-42, 70/15/15 sequence-disjoint reconstruction; the prediction export matches the reconstructed test rows, order and observed scores.

Historical predictions were generated on a different GPU environment. Local RTX 2060 inference was therefore treated as a unified diagnostic recomputation environment. On the 36-row parity audit, the local path differed from the historical export by at most 0.0084997 score units, while enabling or disabling auxiliary evidence returned identical scores to machine precision. Pooling evidence summed to one over valid residues. This hardware-level provenance difference is recorded; no historical and local predictions were mixed within a counterfactual contrast.

## Panel provenance and results

### Figure 2a

- Existing held-out prediction file supplied the split, surface and observed-score strata.
- New RTX 2060 inference: 27,360 single-substitution predictions from 120 preselected peptide–surface samples; 1,440 residue-level evidence rows.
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
- Score tail uses training-score q10=-41.780000 and q90=-9.285755; thresholds were not selected on test performance.
- Paired sequence-cluster bootstrap: 1,000 replicates.

### Figure 2c

- Existing held-out test predictions only; no inference was needed.
- Observed column: `Score`; predicted column: `predicted_score`; arrays are distinct and exact duplicate exports are absent.
- Overall: R²=0.946408, RMSE=2.897798, MAE=2.067439, N=311,603.
- Worst-surface R²: 0.914874.

### Figure 2d

- Matched set: 64 complete peptides × PE/PP/PET from `<ORIGINAL_PROJECT_ROOT>\train35C64_PE_PP_PET_export_20260623_1121\tables\train35C64_PE_PP_PET_scores_raw_and_calibrated.csv`.
- New RTX 2060 inference: 43,776 model-predicted substitution effects.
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
