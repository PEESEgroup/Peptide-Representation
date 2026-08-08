# Supplementary Fig. 6 model selection

## Selected model

- Frozen checkpoint: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\best_train32_model_calibrated.pt`
- Configuration: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\train32_config.json`
- Held-out prediction export: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\predicted_scores_train32_k1_default.csv`

## Selection evidence

The prediction export contains 311,603 sequence-disjoint test observations and matches the manuscript-facing performance (calibrated R² 0.946408, RMSE 2.897798 and MAE 2.067439). The checkpoint metadata identifies a single-residue motif bank, four surface-conditioned motif queries, low- and high-score correction branches and a gated global residual. The sequence keys, surfaces and observed scores match the reconstructed held-out split used by the existing diagnostic analysis.

## Local inference provenance

The 120-observation counterfactual analysis was recomputed consistently on an NVIDIA RTX 2060 using the frozen checkpoint, frozen sequence encoder/adapter, saved surface descriptors and saved affine calibration. A 36-row parity audit found a maximum absolute difference of approximately 0.0085 score units between the local inference path and the historical RTX 3080 export. Wild-type and mutant values were therefore never mixed across hardware paths; all local counterfactual contrasts and branch contributions use the same local inference environment.

## Hyperparameter comparison

Only the single-residue configuration and the surface-gated multi-span configuration belong to the same audited model lineage and share the same split and training budget. Other architecture ablations derive from a predecessor model and are not plotted as continuous hyperparameter sensitivity.
