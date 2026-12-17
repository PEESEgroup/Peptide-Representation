# Manuscript and SI map

**Surface-conditioned modelling of peptide–microplastic interactions: shared aromatic preferences and positional effects at fixed composition**

Use this index with the matching revision. The original numbered folders in [figures](../figures/README.md) preserve older analyses. The table distinguishes reanalysis of stored predictions from inference and training.

| Location | Implementation or required export | Interpretation |
|---|---|---|
| §2.1, Tables S1–S3, S49 | [Atlas builder](../data_processing/build_six_surface_atlas.py), [source inventory](DATA_AND_CHECKPOINTS.md) | Retain the lowest score per sequence and polymer. The five descriptors are nominal polymer values. PMMA units and protocol remain unresolved. |
| Fig. 1, §§2.2 and 3.1, Fig. 2 | [Primary path](../models/score_frozen.py), [feature conventions](../models/README.md) | Train17 plus Train32 k1_default at epoch 106. Validation affine transform and polymer training statistics return source-scale scores. Split by exact sequence. Near neighbours can span partitions. |
| Fig. 2c, Table S15a | [Ablation fits](../models/train_architecture_ablations.py) | The single-residue fit had lower error on all three subsets. The global-vector ablation belongs to the multi-residue comparison. These are separate fits from the frozen predictor. |
| §§3.2 and 3.4, Tables S43–S44, S47, S51, S59 | [Source directions and local comparison](../validation/README.md) | Separate test pairs from training exposure. Local score minima compare two protocols on the same sequences. |
| §3.3, Fig. 3, Tables S17a,c, S50, S60 | [Downstream evaluation](../transfer/README.md) | Train34B fold predictions and Train35A draw summaries. The encoder saw all six polymers. The oracle offset uses all query labels. |
| Fig. 3b,c, Note S3.2 | [Expert extension](../transfer/expert_models/), [auxiliary pretraining](../pretraining/) | Optional routing and separate fits. Only random-expert gains on PE and PP had nominal favourable-tail intervals excluding zero on known polymers. |
| §§2.4 and 3.4, Fig. 4, Tables S33, S55–S58 | [Positional analysis](../interpretation/README.md) | Matched prediction archive, 18-residue primary alphabet, one correction family of 72 tests, paired polymer changes and scale sensitivity. The prespecified independent scoring panel has no completed scores here. |
| Table S60 | [Additive position baseline](../validation/position_baseline.py) | Fit on the original training partition by polymer and evaluate on exactly the frozen test keys. |
| §3.6, SI S5, Table S61 | [Experimental comparison](../validation/README.md) | Frozen primary predictions versus paired PE and PP pull-off forces for the eligible subset of ref. 41. |
| §§2.4 and 3.5, Fig. 5a,b, Tables S62–S64 | [Search scorer](../models/README.md), [audit](../generation/cargo_flow/README_Train42_CARGO_Flow.md) | Assess the archived t6 procedure separately. Compare fixed runs at a common count of complete scoring calls. A historical offset control remains only for audit. |
| §2.5, Fig. 5c–f, Tables S24, S29, S31–S32, SI S7 | [Fixed-length campaign](../generation/README.md), [trajectory analysis](../md_analysis/README.md) | Illustrative snapshots, pool predictions and 2 ns contacts of individual peptides have different endpoints. |

Score scales and prediction paths follow Table S64. The direction, anchor and bootstrap summaries condition on the supplied fits. They do not measure independent training variability. Historical plotting scripts and expert training utilities may require additional upstream files. No automated recreation of every published panel is implied.

