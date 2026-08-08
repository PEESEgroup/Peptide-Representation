# Supplementary Fig. 12 audit report

## Formal inputs

- Frozen checkpoint: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\best_train32_model_calibrated.pt`
- Configuration: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\train32_config.json`
- Matched panel: `<ORIGINAL_PROJECT_ROOT>\train35C64_PE_PP_PET_export_20260623_1121\tables\train35C64_PE_PP_PET_scores_raw_and_calibrated.csv`
- Observation-level counterfactuals: `<ORIGINAL_PROJECT_ROOT>\figure2_revision\data\fig2d_counterfactual_effects.parquet`
- No new inference or training was performed. Existing predictions were reused because the historical parity audit exceeded the requested 1e-5 tolerance.

## Count reconciliation

- Matched peptides: **64**
- Surfaces: **3 (PE, PP, PET)**
- Length distribution: **[12]**
- Theoretical counterfactuals: **43,776**
- Valid counterfactuals: **43,776**
- Invalid/failed: **0**
- Duplicate mutant records: **0**
- Missing source residues: **C, P**. Their support is N=0 and values are not imputed.

## Estimator and support

Complete matrices use the unadjusted sequence-balanced mean. Repeated source residues are first averaged within peptide, surface and directed edit. Support is the number of unique peptide sequences. The prior controlled estimator bins charge at 1.0, hydrophobic fraction at 0.05 and length at 25, retaining strata with at least five sequences. All peptides are 12-mers, so length is constant. Only 152 directed edits per surface have a defined controlled estimate; using it for the complete matrix would silently discard 190 otherwise observed edits per surface. Controlled estimates and empirical weights are exported but do not fill missing cells.

## Bootstrap and sign states

- Replicates: **500**
- Seed: **42**
- Unit: **unique peptide sequence**
- Pairing: identical weights across PE, PP and PET
- Unique minimum-support point-switch substitutions: **113**
- Pairwise point switches: **226**
- Robust sign reversals: **7**

Robust reversal requires opposite point estimates, minimum support, opposite surface-specific 95% CIs excluding zero and a paired surface-difference CI excluding zero. No post-hoc threshold was added.

## Reconciliation with the manuscript display of 14 edits

All **14** stability-selected edits are traceable. They are a cross-fitted display set, not the count of all sign switches. Under the complete unadjusted estimator, **1** of those 14 switch sign, while the complete supported matrix contains **113** unique switch substitutions. The difference arises from the prior sparse-stratum controlled estimator and stability selection.

## Regions and interpretation

N-terminal is position 1, interior positions 2–11 and C-terminal position 12. Position means are averaged within sequence and region before across-sequence summaries. All effects are frozen model-derived counterfactual associations; negative Δy is more favourable and positive Δy is less favourable. They are not experimental or causal effects.

## QA

23 of 24 automated checks passed. See `Supplementary_Fig12_QA.txt`.

## Export and visual quality control

- Final size: **180 x 250 mm**.
- PNG: **4,251 x 5,905 pixels**, 599.9988 dpi.
- SVG: valid XML with **377 editable text elements**.
- Main PDF: one vector page; the complete labelled switch forest comprises five additional PDF pages.
- Poppler rendering and visual inspection found no clipped axes, labels, legends, colorbars or panel identifiers.
- Two consecutive plot builds produced the same PNG SHA256: `D476A541D8A57D97B2C1014D1B2233E11EF35F72C166F0D012165C3389646E13`.
