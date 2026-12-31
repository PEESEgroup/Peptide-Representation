# Data, checkpoints and access

## Public dataset

T. Wang and F. You, *Supporting data for “Surface-conditioned modelling of peptide–polymer interactions: positional effects at fixed composition”*, [Zenodo, version 5.13](https://doi.org/10.5281/zenodo.25846329), 2026. DOI [10.5281/zenodo.25846329](https://doi.org/10.5281/zenodo.25846329).

The data accompany manuscript v5.13 and Supplementary Information v5.14. Download `Zenodo_Data_MH_v5_13.zip` (167,739,073 bytes) from the DOI landing page. The SHA-256 digest of the ZIP is

```text
a86477b76cb6e7e2ace18b0b50e17e829320d267fc4f264803037e20097f6c22
```

After extraction, use `SHA256SUMS.txt` to verify the files, `SI_CROSSWALK.csv` to locate each figure or table and `FIELD_GUIDE.md` to interpret the variables. The analysis code is maintained separately in this repository.

The authors’ original data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party materials retain the licences and attribution requirements listed in `THIRD_PARTY_NOTICES.md`. The PepBD_Plastics surface structures retain their MIT licence. The [external workbook for Table S60](https://doi.org/10.1021/acscentsci.5c02193.s002) remains at its source under CC BY-NC 4.0. The Zenodo licence applies to the authors’ data only and grants no licence to the software here.

## Source atlas

Methods S1 identifies the [six score files at the pinned LSTM-SA revision](https://github.com/PEESEgroup/LSTM-SA/tree/74fde7d3ae3116282f863cb8d9be2a423b05c688/Data). Place copies named PE.csv, PP.csv, PET.csv, PVC.csv, Nylon.csv and PMMA.csv in a clean working directory under `data2/`. Run the [builder](../data_processing/build_six_surface_atlas.py) from that working directory, specifying its full script path. It writes the long and wide tables and descriptors in the working directory. Inspect the resolved input paths in the log.

The atlas uses PE, PP, PET, PVC, NYLON and PMMA. PS is excluded. The lowest observed score for each peptide–polymer pair gives 2,077,353 records for 2,077,284 distinct sequences. The PMMA file supplies 196,071 labels without a verified scoring protocol or physical unit. Its inclusion preserves the training history. Excluding PMMA from a summary leaves the trained weights unchanged.

The original `sequence_surface_dataset_real5d_6surface.csv` SHA-256 is `dbb95ec4537e716e4e24df8a242f26095c84588e2e8473c1a5d5e4b573f343ac`. Re-exporting with another library version or changing line endings may change the digest. Exact row order matters for the seed-42 split. Group identical sequences across all six polymers before filtering. There are 1,454,142 training, 311,608 validation and 311,603 test pairs. An independent check of the original partition and the ref. 41 overlap is described in [validation](../validation/README.md).

## Linking stored outputs to source labels

The archive omits the original atlas labels. The `atlas_id` keys in `Supporting/Prediction_Calibration/` use the **complete** six-polymer atlas sorted by uppercase polymer, then uppercase sequence in ascending ASCII order, starting at 1. The SHA-256 of the ordered ASCII lines `polymer<TAB>sequence<LF>` is `a6d0562ebd71e99764856471fbcfbb6fbe9a4b9c8e5d721baee7e5b4f9817bfa`. This order serves only to assign IDs. Reconstruct the training split from the original row order.

For sequence keys such as `aa1_key`, `u_terminal_key` and `sequence_key`, use the lowercase hexadecimal SHA-256 of the uppercase one-letter sequence encoded in ASCII, without whitespace or a trailing newline. Pair sequence keys with the polymer when joining scores. S59 also records a separate salted `draw` for sampling.

The primary export gives same-polymer training neighbour counts. The `neighbour_mean` entries are aggregate metrics in `primary_metrics.csv`. Recomputing the individual means requires the external training labels. Average the minimum source scores of distinct training sequences exactly one substitution away on the same polymer. Compare with the predictor only where at least one such neighbour exists.

## Scope of reanalysis

| Stored records | Supported calculation |
|---|---|
| `Prediction_Calibration/S17a.csv` and `Train35A_draw_logs.csv` | Recalculate anchor summaries from fixed-fold metrics and 300 paired draws. Individual anchor identities are unavailable in the summaries. |
| `Source_checks/`, `Matched_panel/` and `Table_S44/` | Check directions, partition exposure, matched minima and profile counts. The original pilot structures and executable would be needed to repeat that protocol. |
| `Residue_order/`, `Editing/` and `Table_S64/` | Compare stored substitutions and isomers, summarise bootstrap results and select the minimum total score over six gaps per rigid placement. |
| `Search/` | Compare recorded libraries, search budgets and policy summaries. S65 supplies ranked sequences. S66 supplies settings and per-fit summaries. |
| `Fixed12_MD/` | Recalculate common-window medians from per-frame observables. Raw trajectories and topology files are needed to recompute geometry from coordinates. |

`Supporting/Prediction_Calibration/Models/checkpoint_register.csv` identifies model files and their digests. Weights, embedding caches, simulation trajectories and force-field bundles are external. The archive links to third-party sources in `THIRD_PARTY_NOTICES.md`.

## Inputs for additional calculations

| Route | Required files |
|---|---|
| [Primary inference](../models/README.md) | Train17 encoder adapter and Train32 calibrated k1_default head. Their SHA-256 values and exact filenames are in the model instructions. |
| [Training and ablations](../models/README.md) | Frozen atlas, aligned embedding cache, initialisation checkpoints as applicable. Archive and fit identifiers matter. |
| [Downstream](../transfer/README.md) | Train34B six fold predictions and Train35A draw logs. Optional expert analyses require separate auxiliary inputs, checkpoints and predictions. |
| [Matched edits](../interpretation/README.md) | Parent-level substitution archive including polymer, site and score deltas. |
| [Source and external checks](../validation/README.md) | Primary predictions, paired differences, historical local energy-profile summaries and experimental endpoint exports. |
| [Generation](../generation/README.md) | Exact t6 snapshot or cache, Train32 head, reference test predictions and statistics, round logs and novelty reference. The fixed-length workflow has separate dependencies. |
| [Trajectory analysis](../md_analysis/README.md) | Original XTC segments, ordered molecule counts and matching CHARMM-GUI topology files. |

Supply only checkpoints from trusted sources. Keep local paths, credentials, blinded identifiers and non-redistributable files outside Git.
