# Data, checkpoints and access

The repository contains implementations, tests, nominal descriptor tables and selected historical summaries. Full exports, weights and trajectories are external. No permanent deposit of these files is claimed here. Preserve the original export order, versions, data rights and checksums when reproducing an analysis.

## Source atlas

Methods S1 identifies the [six score files at the pinned LSTM-SA revision](https://github.com/PEESEgroup/LSTM-SA/tree/74fde7d3ae3116282f863cb8d9be2a423b05c688/Data). Place copies named PE.csv, PP.csv, PET.csv, PVC.csv, Nylon.csv and PMMA.csv in a clean working directory under `data2/`. Run the [builder](../data_processing/build_six_surface_atlas.py) from that working directory, specifying its full script path. It writes the long and wide tables and descriptors in the working directory. Inspect the resolved input paths in the log.

The atlas uses PE, PP, PET, PVC, NYLON and PMMA. PS is excluded. The lowest observed score for each peptide–polymer pair gives 2,077,353 records for 2,077,284 distinct sequences. The PMMA file supplies 196,071 labels without a verified scoring protocol or physical unit. Its inclusion preserves the training history. Excluding PMMA from a summary leaves the trained weights unchanged.

The original `sequence_surface_dataset_real5d_6surface.csv` SHA-256 is `dbb95ec4537e716e4e24df8a242f26095c84588e2e8473c1a5d5e4b573f343ac`. Re-exporting with another library version or changing line endings may change the digest. Exact row order matters for the seed-42 split. Group identical sequences across all six polymers before filtering. There are 1,454,142 training, 311,608 validation and 311,603 test pairs. An independent check of the original partition and the ref. 41 overlap is described in [validation](../validation/README.md).

## Required external artifacts

| Route | Required files |
|---|---|
| [Primary inference](../models/README.md) | Train17 encoder adapter and Train32 calibrated k1_default head. Their SHA-256 values and exact filenames are in the model instructions. |
| [Training and ablations](../models/README.md) | Frozen atlas, aligned embedding cache, initialisation checkpoints as applicable. Archive and fit identifiers matter. |
| [Downstream](../transfer/README.md) | Train34B six fold predictions and Train35A draw logs. Optional expert analyses require separate auxiliary inputs, checkpoints and predictions. |
| [Matched edits](../interpretation/README.md) | Parent-level substitution archive including polymer, site and score deltas. |
| [Source and external checks](../validation/README.md) | Primary predictions, paired differences, historical local energy-profile summaries and experimental endpoint exports. |
| [Generation](../generation/README.md) | Exact t6 snapshot or cache, Train32 head, reference test predictions and statistics, round logs and novelty reference. The fixed-length workflow has separate dependencies. |
| [Trajectory analysis](../md_analysis/README.md) | Original XTC segments, ordered molecule counts and matching CHARMM-GUI topology files. |

Before depositing any archive, record its byte size, SHA-256, provenance, access terms and code revision. Supply only checkpoints from trusted sources. Keep local paths, credentials, blinded identifiers and non-redistributable files outside Git.

