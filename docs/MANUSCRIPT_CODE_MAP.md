# Manuscript-to-code map

This table records the curated implementation associated with each manuscript result. Internal historical run identifiers are retained only where they are needed to trace a frozen result.

| Manuscript component | Primary code | Included evidence |
|---|---|---|
| Six-surface peptide–material atlas | `data_processing/build_six_surface_atlas.py` | Surface descriptor tables; Figure 1 count and overlap summaries |
| Surface-conditioned motif–tail pooling (SC-MTP) | `models/train_surface_conditioned_motif_tail_pooling.py` | Architecture code and final figure summaries |
| Architecture ablation | `models/train_architecture_ablations.py` | Figure 1/2 ablation source data and plotting code |
| Descriptor-aware six-surface predictor | `models/train_descriptor_aware_scmtp.py`; `models/infer_scmtp_candidates.py` | Compact metrics and parity-test rows; checkpoint is external |
| Strict held-out-material evaluation | `transfer/train_strict_loso_scmtp.py` | Figure 3 transfer summaries |
| Anchor-based adaptation | `transfer/run_strict_anchor_fewshot.py`; `transfer/run_formal_kshot_bias_loso.py` | Figure 1 few-shot summaries |
| Surface-family experts and auxiliary pretraining | `transfer/expert_models/`; `pretraining/` | Routing and gain summaries used in Figure 3 |
| CARGO-Flow generation | `generation/cargo_flow/`; `generation/formal_fixed12/` | Figure 4 candidate- and frontier-level source data |
| Counterfactual sensitivity and conditional grammar | `figures/figure2/scripts/`; `figures/figure5/scripts/` | Compact residue, positional, contrast, and grammar summaries |
| PET/peptide MD analysis | `md_analysis/` | Analysis and project-preparation code only; no trajectories or blinded identities |
| Main figures | `figures/figure1/` through `figures/figure5/` | Final plotting scripts, captions, provenance, and redistributable source data |
| Supplementary figures | `figures/supplementary/` | Final analysis/plotting scripts and audit records |

## Scope decisions

Included code had to satisfy at least one of these conditions: it directly implements a method described in the manuscript or Supplementary Information; it generated a final or supplementary figure; it validates a reported metric; or it is necessary for inference with a frozen model. Superseded attempts, ad hoc debugging code, intermediate rendered figures, browser/job records, and unrelated training branches were excluded.

