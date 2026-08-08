# Figure 5 build report

## Outcome

The complete Figure 5 package was built from verified local assets without retraining the surface-aware model and without adding new counterfactual predictions. The proposed transfer claim was narrowed because descriptor conditioning did not outperform the surface-family baseline and the full grammar did not improve held-out-sequence cross-validation relative to simpler rules.

## Verified inputs

- Surface-aware checkpoint: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\best_train32_model_calibrated.pt`
- Configuration: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\train32_config.json`
- Historical predictions: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\predicted_scores_train32_k1_default.csv`
- Inference wrapper: `<ORIGINAL_PROJECT_ROOT>\train32_inference_wrapper_package_v2_seqfeatfix\train32_inference_wrapper_package\scripts\infer_train32_candidates.py`
- 64 × 3 paired source: `<ORIGINAL_PROJECT_ROOT>\train35C64_PE_PP_PET_export_20260623_1121\tables\train35C64_PE_PP_PET_scores_raw_and_calibrated.csv`
- Existing six-surface counterfactual effects: `<ORIGINAL_PROJECT_ROOT>\figure2_revision\data\fig2a_counterfactual_effects.parquet`
- Existing paired counterfactual effects: `<ORIGINAL_PROJECT_ROOT>\figure2_revision\data\fig2d_counterfactual_effects.parquet`
- Pooling evidence: `<ORIGINAL_PROJECT_ROOT>\figure2_revision\data\fig2a_residue_evidence.csv`
- Real-5D descriptors: `<ORIGINAL_PROJECT_ROOT>\sequence_surface_dataset_real5d_6surface_surface_descriptors.csv`
- GQP checkpoints: not found as a verifiable checkpoint/tokenizer/label-definition bundle.

## Inference validation

The existing 36-row parity audit reproduced auxiliary-on versus auxiliary-off predictions exactly, but the maximum absolute difference from historical calibrated predictions was 0.00809339, above the requested \(10^{-5}\) threshold. This is recorded as a strict parity failure, consistent with the historical RTX 3080/TF32 versus local RTX 2060 arithmetic difference. Per the requested stopping rule, new counterfactual inference was not run.

- New counterfactual predictions: **0**
- Reused mutation rows: **71,136**
- Unified sequences: **184**
- Six-surface grammar set: **120 sequence-disjoint test sequences**
- External PE/PP/PET validation set: **64 complete matched sequences**
- Sequence overlap between grammar and external validation: **0**

## Panel provenance and results

- **a:** `fig5a_matched_cse.csv`, `fig5a_surface_contrasts.csv` and `fig5a_stable_edits.csv`. Five-fold sequence-level stability selection retained 14 edits. There were no robust sign reversals under the pre-specified CI rule.
- **b:** `fig5b_grammar_cv_metrics.csv`, `fig5b_grammar_incremental_gain.csv` and `fig5b_grammar_coefficients.csv`. Nested grouped ridge CV used sequence-balanced weights. Full grammar minus surface-only \(R^2=-0.0337\); full grammar minus universal-edit \(R^2=-0.0406\). No independent motif/region gain is claimed.
- **c:** `fig5c_motif_surface_effects.csv`, `fig5c_loso_predictions.csv` and `fig5c_transfer_metrics.csv`. None of the 30 surface–motif groups had a controlled stratum with at least five sequences, so effects are explicitly labelled sequence-balanced unadjusted. Descriptor-conditioned LOSO RMSE was 0.844 versus 0.654 for surface-family mean; transfer remained variable.
- **d:** `fig5d_selected_edits.csv`, `fig5d_binding_outcomes.csv` and `fig5d_bootstrap.csv`. Selection used no test counterfactual truth. Conditional grammar improved median target-score change and beneficial-edit rate over the universal table, but had a lower margin-improvement rate (0.542 versus 0.557), so benefits are reported metric by metric.

The paired source values are PepBD-local computational energies, not experimental adsorption measurements. Existing counterfactual model scores, rather than PepBD energies, are used in the figure. Hard selected motif positions were unavailable (`selected_flag` was false); pooling evidence is not called attention and is not interpreted causally. The model configuration has no positional tail-width parameter, so regions use the exact first and last residues with all others interior. Length was uniformly 12, making length stratification ineffective.

## Exclusions

- New counterfactual inference: excluded after strict parity failure.
- Low-support edit/surface strata: excluded and weights renormalized; no silent imputation.
- Robust sign reversal: absent under the full CI criterion.
- Descriptor-transfer claim: narrowed because T2 did not beat T1.
- Independent motif/terminal gain: not claimed because G4 did not improve CV.
- Developability: omitted because GQP checkpoints, tokenizer and class directions could not all be verified; GRAVY was not substituted.
- Alternative evaluator: omitted because no compatible independent scorer with verified scale and surface coverage was found.
- PET MD pilot: excluded.

## Final files

- `<ORIGINAL_PROJECT_ROOT>\figure5_revision\final\Figure5_conditional_grammar.svg`
- `<ORIGINAL_PROJECT_ROOT>\figure5_revision\final\Figure5_conditional_grammar.pdf`
- `<ORIGINAL_PROJECT_ROOT>\figure5_revision\final\Figure5_conditional_grammar_600dpi.png`
- `<ORIGINAL_PROJECT_ROOT>\figure5_revision\final\Figure5_caption.md`
