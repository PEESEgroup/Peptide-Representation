# Figure 1c-e build report

Generated: 2026-07-23T11:11:52-04:00

## Outcome

All panels and the combined figure were rebuilt from existing CSV results. No model inference and no model training were run. Existing code and result files were not overwritten.

## Audit

- Keyword-matched artifacts inventoried: 10,098.
- Atlas rows: 2,077,353.
- Atlas columns: sequence=`Sequence`, surface=`surface`, score=`Score`.
- Split column: absent. Test-pair counts therefore come from the existing prediction-level test CSV.
- Cross-surface unique sequences: 52.
- Strict anchor few-shot aggregate files requested under the non-fast Train34C-v2 name were not found.
- A complete robust alternative was found: anchor-only CV-selected bias-guaranteed hybrid adaptation with exact support-sequence exclusion from query (10 repeats per K).
- Six-surface residue/position enrichment source data were not found. The existing four-surface diagnostic was rebuilt using its original 5% high/low absolute-error definition.

## Figure 1c — atlas and matched response

- Sources: six-surface atlas plus parsed PE/PP/PET PepBD anchor scores.
- Matched panel: 64 peptides × 3 surfaces = 192 pairs; no 64×6 claim is made.
- All 192 anchor rows passed QC and use the calibrated parsed score.
- Surface counts are in `source_data/fig1c_surface_counts.csv`; exact overlaps are in `source_data/fig1c_pairwise_overlap.csv`.

## Figure 1d — prediction, ablation, adaptation

- Prediction model shown in the artwork as “Descriptor-aware SC-MTP”; training-number labels are omitted.
- Overall test R² = 0.946408; RMSE = 2.897798; N = 311,603.
- Worst-surface R² = 0.914874 (PVC).
- True column = `Score`; prediction column = `predicted_score`; arrays are distinct.
- Ablations retain exact file identities such as `no_cached_global_embedding`.
- K=0 is the zero-shot initialization, not a few-shot model.
- K>0 uses the validation-selected bias-guaranteed hybrid adapter; selection uses anchor-support CV only.
- Macro R² changes from -0.529494 at K=0 to 0.405340 at K=128 (ΔR² = +0.934833).
- Macro RMSE changes from 13.824617 to 8.759177 (ΔRMSE = -5.065439).
- Interpretation: anchor-based calibration partially recovers held-out-surface performance, with gains depending on surface chemistry.

## Figure 1e — generation and residual signatures

- Six actual generation methods are included: Calibrated response, CARGO-Flow, H/A/C heuristic, Random, Response profile, Target-only SC-MTP.
- Candidate-level common PET target score is lower-is-better.
- Marker size encodes common selectivity gap; x encodes archive diversity.
- Residual signature scope: four-surface diagnostic (PE/PET/PP/PS).
- High/low groups: 15,841 rows each.
- No PET MD image, contact map, adsorption metric, or unfinished MD result is included.

## Missing or rejected evidence

- No complete non-fast strict Train34C-v2 aggregate table was found; no retraining was performed.
- The available fast strict-adaptation result was not selected because the robust bias-guaranteed adapter provides an explicit anchor-only CV selection rule.
- No six-surface residue-level enrichment table was found; the four-surface diagnostic is disclosed rather than generalized.
- Existing PNGs were not digitized. All plotted values come from CSVs.

## Validation

All 13 automated checks passed. Manual visual QA of the final 180 mm composite also passed after applying compact, panel-specific vertical layouts. Combined PNG dimensions: 4251 × 3070 px.

## Final outputs

- `panels/Fig1c_atlas_cross_surface.svg|pdf|png`
- `panels/Fig1d_prediction_ablation_fewshot.svg|pdf|png`
- `panels/Fig1e_generation_residual_motif.svg|pdf|png`
- `Figure1_cde_combined.svg`
- `Figure1_cde_combined.pdf`
- `Figure1_cde_combined_600dpi.png`
- `source_data/*.csv`
- `make_figure1_cde_from_existing_results.py`
- `run_figure1_cde.ps1`
- `validation_report.json`
