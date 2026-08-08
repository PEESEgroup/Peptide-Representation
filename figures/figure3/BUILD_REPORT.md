# Figure 3 build report

## Outcome

The requested inventory, model mapping, prediction audit, checkpoint routing export, paired statistics, four standalone panels, and assembled Figure 3 were generated without retraining or overwriting any pre-existing result.

The originally proposed few-shot and 10%/25%/100% label-efficiency claims were not supported by matched runs. The figure was therefore revised to an evidence-grounded comparison:

- **a:** strict held-out-material transfer on the four available LOSO surfaces;
- **b:** verified surface-conditioned routing from the existing auxiliary-pretrained expert checkpoint;
- **c:** auxiliary pretraining versus an architecture-matched random-capacity control;
- **d:** gain decomposition across standard sequence-disjoint, predeclared low-resource, and strict-LOSO regimes.

See `reports/missing_runs.md`.

## Model mapping and evidence

| Figure name | Actual run | Verified code evidence |
|---|---|---|
| Descriptor-aware SC-MTP | `train32_baseline` | downstream code builds no auxiliary branch |
| SC-MTP + surface-family experts | `train32_random_capacity` | same hierarchical-v2 expert/router architecture, `load_pretrained=False` |
| SC-MTP + experts + auxiliary pretraining | `train32_full_v2` | hierarchical-v2 expert/router branch loads the selected auxiliary checkpoint |

Primary architecture evidence:

- `train43_train32_aux_downstream_package/train43_train32_aux_downstream_package/src/train43_train32_aux_downstream.py`
- `.../src/train43_model.py`
- `.../src/aux_transfer_branches.py`
- per-run `train43_config.json`

Primary checkpoints:

- descriptor-aware SC-MTP: `seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp/k1_default/best_train32_model_calibrated.pt`
- auxiliary-pretrained downstream experts: `seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream/train32_full_v2/seed_42/standard/best_train43_model.pt`
- random-capacity control: corresponding `train32_random_capacity/seed_42` checkpoints
- selected auxiliary initialization: `surface_family_aux_adapter_v2/runs/multiseed_v2/selected/topk_averaged_aux_adapter_v2.pt`

Absolute paths and hashes are recorded in `reports/file_inventory.csv` and `reports/model_mapping.csv`.

## Prediction and split audit

- Standard sequence-disjoint test: 311,603 rows, 311,594 unique sequences.
- Strict LOSO: PE 715,508; PET 381,065; PVC 208,608; PMMA 196,071 rows.
- For every compared condition, row count, row order, sequence, surface, observed score, and all five surface descriptor columns matched exactly.
- Reconstructed deterministic split: 0 train/test sequence overlaps, 0 validation/test overlaps, and 0 test sequences outside the reconstructed test set.
- Observed and predicted columns were distinct.
- PP and NYLON strict LOSO runs were absent.
- Only downstream seed 42 was available.

## Checkpoint validation

The three standard checkpoints were reconstructed and evaluated on 36 stratified test rows using the saved 2,077,284-sequence embedding cache. CPU re-inference differed from the exported raw-score predictions by at most 0.0060, 0.0073, and 0.0089 score units for the baseline, random-capacity experts, and pretrained experts, respectively. This did **not** meet the requested strict 1e-5 parity target and is recorded in `logs/checkpoint_reinference_report.json`; therefore no counterfactual inference or new prediction-based panel was derived from this local path. All performance panels use the original exported prediction CSVs.

Checkpoint loading for routing was strict, and routing probability sums differed from one by less than 1e-6.

## Routing diagnostic

The checkpoint contains 13 experts. Routing is conditioned on surface context/descriptors, not peptide tokens. The post-standard-fine-tuning route remained diffuse (effective experts 7.60–8.34) and shared a common dominant Expert 13 / Expert 4 profile. Surface differences were modest, so the figure does not assign chemical expert names or claim causal specialization. Cross-seed Hungarian alignment was not applicable because there is one downstream seed.

## Main numerical results

- Standard sequence-disjoint RMSE: baseline 2.91696; random experts 2.91218; pretrained experts 2.91229.
- Combined strict-LOSO RMSE: baseline 12.75934; random experts 13.32714; pretrained experts 13.04066.
- Strict-LOSO total gain versus baseline was negative for all four available surfaces:
  - PE −0.03999
  - PET −0.04844
  - PVC −1.31446
  - PMMA −0.15602
- Relative to random expert capacity, auxiliary pretraining recovered RMSE on strict-LOSO PE (+0.16753) and PET (+0.93833), but not PVC (−0.07204) or PMMA (−0.06390).
- Low-resource surfaces were fixed as NYLON and PMMA using the lowest training-count quartile by rank.

Intervals use 500 paired Poisson sequence-cluster bootstrap replicates and recompute RMSE within every replicate. They quantify test-sequence sampling uncertainty only.

## Missing results and claim boundary

- No matched target-surface few-shot series for the three model conditions.
- No matched 10%/25%/100% label-fraction series.
- No PP or NYLON strict LOSO downstream results.
- No pretraining-without-experts condition; no factorial interaction or synergy claim is made.
- No chemically named expert can be validated.

## Training and inference

- Main-model retraining: **none**.
- Auxiliary-model retraining: **none**.
- Existing predictions reused: **yes**.
- New checkpoint diagnostic: **routing export**.
- New performance inference used in panels: **none**.

## Final files

- `figure3_revision/final/Figure3_transfer_experts.svg`
- `figure3_revision/final/Figure3_transfer_experts.pdf`
- `figure3_revision/final/Figure3_transfer_experts_600dpi.png`
- `figure3_revision/final/Figure3_caption.md`
- standalone SVG/PDF/PNG panels in `figure3_revision/plots/`
- source tables in `figure3_revision/data/`
