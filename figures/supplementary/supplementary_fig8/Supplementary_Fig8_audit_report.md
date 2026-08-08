# Supplementary Fig. 8 audit report

## Comparability

- Included models: 8
- Test observations per model: 311,603
- Exact test sequences: 311,594
- Surface counts: PE=107,189, PP=64,920, PET=57,130, PVC=31,387, nylon=21,622, PMMA=29,355
- Rowwise key mismatches: 0
- Observed-score mismatches: 0
- Duplicate peptide–surface keys: 0
- Non-finite predictions: 0

## Frozen subsets

- Hard sequences: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_distance_stratified\k1_default\predictions_with_distance.csv`; `nearest_train_hamming_bin == "gt2_or_no_match"`; n=5,205.
- Strong-binding tail: score at or below the surface-specific 10th percentile of the training partition; n=30,932.
- Weak-binding tail: score at or above the surface-specific 90th percentile of the training partition; n=31,261.
- Two-sided score tail: union of those tails; n=62,193.
- Historical aggregate analyses used pooled training thresholds. The present SI analysis follows the requested surface-specific definition; both threshold schemes are retained in the manifest for audit.

## Bootstrap

Five hundred paired Poisson bootstrap replicates were generated with seed 42. The resampling unit was exact peptide sequence; all observations for a sequence shared one Poisson(1) weight, and every model used the same weights. Intervals quantify held-out-sequence sampling uncertainty only. The suite contains one training seed per configuration, so training-seed uncertainty is not included.

## Key pooled results

- Full SC-MTP RMSE: 2.9497
- Single-residue motif RMSE: 2.8699 (delta vs Full: +0.0799)
- No cached global embedding RMSE: 2.9305 (delta vs Full: +0.0192)

## Assertions

All formal models passed identical-key, identical-observation, expected-count, finite-prediction, non-duplicated-key, pooled/macro separation, frozen-subset, delta-sign and reference-zero checks. Full SC-MTP delta values are exactly zero in point estimates and bootstrap replicates.

## Provenance

- Training/ablation implementation: `<ORIGINAL_PROJECT_ROOT>\train_sequence_surface_baseline31_train30_ablation.py`
- Frozen atlas: `<ORIGINAL_PROJECT_ROOT>\sequence_surface_dataset_real5d_6surface.csv`
- Hard-sequence diagnostic: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_distance_stratified\k1_default\predictions_with_distance.csv`
- Calibrated predictions and checkpoints: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train31_ablation_scmtp\variants`

## Output and reproducibility validation

- The deterministic pipeline was run repeatedly. SHA256 hashes of the surface metrics, bootstrap summary and 600-dpi PNG were identical (`Supplementary_Fig8_reproducibility_check.csv`).
- PDF: one-page 510.264 x 635.04 pt vector output, independently rendered with Poppler.
- SVG: editable text remains as text; no observation-level raster scatter was embedded.
- PNG: 4,252 x 5,292 pixels at 600 dpi, white background.
- All nine Source Data workbook sheets were rendered and visually checked; long model labels and metadata fields are fully visible.
- The final PDF render was inspected for overlap, clipping, panel alignment, colour-scale consistency and legibility; no remaining defects were observed.