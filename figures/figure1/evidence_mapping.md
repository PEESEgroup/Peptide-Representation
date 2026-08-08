# Figure 1c-e evidence mapping

## Figure contract

- Core conclusion: sparse natural cross-surface coverage motivates surface-aware prediction; anchor-only adaptation partially recovers held-out-surface performance, and target-guided generation explores the resulting design space.
- Archetype: asymmetric quantitative composite.
- Backend: Python/matplotlib only.
- Export: editable SVG, TrueType-text PDF, and 600 dpi PNG at 180 mm combined width.
- Reviewer risks addressed: true/prediction identity checks, matched test sets, support/query sequence exclusion, no test-selected per-K adapter, and explicit four-surface scope for residual signatures.

## Figure 1c

- Atlas: `sequence_surface_dataset_real5d_6surface.csv`.
- Detected columns: `{"sequence": "Sequence", "surface": "surface", "score": "Score", "split": null}`.
- Descriptor columns: `surface_energy_dispersion_norm, surface_energy_polar_norm, hsp_deltaD_norm, hsp_deltaP_norm, hsp_deltaH_norm`.
- The atlas has no split column; test counts are taken from the existing descriptor-aware SC-MTP test prediction table rather than inferred.
- Matched response: `train35C64_PE_PP_PET_export_20260623_1121/tables/train35C64_PE_PP_PET_scores_raw_and_calibrated.csv`; 64 peptides × PE/PP/PET, all PASS, calibrated from parsed PepBD local scores.

## Figure 1d

- Prediction: descriptor-aware SC-MTP (`k1_default`) from `seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp/k1_default/predicted_scores_train32_k1_default.csv`.
- Ablation: exact architecture variant identities from `seq2surface_runs_transf_6suf_real5d_train31_ablation_scmtp/train31_train30_ablation_summary.csv`.
- Zero-shot initialization and few-shot adaptation: `seq2surface_runs_transf_6suf_real5d_train35A_bias_guaranteed_hybrid_adapter/train35A_all_results.csv`.
- Few-shot line: prediction-quantile anchors with a bias-guaranteed hybrid chosen only by anchor-support cross-validation; query rows exclude exact support sequences.

## Figure 1e

- Generation: six actual methods and their candidate-level outputs under `seq2surface_runs_transf_6suf_real5d_train42_cargo_flow_PET`.
- Common target score is lower-is-better; diversity is candidate distance to the evolving archive; selectivity is the calibrated off-target mean minus calibrated target score.
- Residual signature: `train10_nature_results/prediction_with_sequence_features.csv` using the existing high-versus-low absolute-error method.
- Scope limitation: four-surface diagnostic (PE/PET/PP/PS); this is not presented as a six-surface mechanistic result.
- PET molecular-dynamics outputs are excluded.
