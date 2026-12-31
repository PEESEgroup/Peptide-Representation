# Checks against external evidence

Run the commands from the repository root with NumPy and pandas installed. Download [the v5.13 dataset from Zenodo](https://doi.org/10.5281/zenodo.25846329). Replace `DATA` with the root of the extracted archive. Use new output paths under `runs/`. Only the optional position baseline fits a regression.

## Checks directly from the archive

```sh
python validation/supporting_checks.py --archive Zenodo_Data_MH_v5_13.zip
python validation/supporting_checks.py --archive DATA --atlas atlas.csv
```

The input can be a ZIP or an extracted directory. The second command adds the held-out comparison against the external atlas.

- **S44** joins the pilot and alternative scoring records to the original jobs. It compares profile lengths, initial distances and minimum-score assignments across the 64 triplets.
- **S59** uses the [external atlas](../docs/DATA_AND_CHECKPOINTS.md) only if supplied. It verifies the full atlas key digest, orders the primary test records by the frozen draw hash, then joins 1,024 records per polymer by sequence key, surface and draw. It checks the stored source-scale metrics for each scoring route without fitting or inference.
- **S64** parses the 672 fixed-width energy profiles and selects the gap with the lowest total score for each placement. The interaction score uses the van der Waals and electrostatic plus generalised Born terms at that gap. Subtract the internal-isomer score from the terminal-isomer score, then subtract the PET change from the PE change. The program compares all 84 placement entries and 14 model contrasts at the precision displayed in Table S64.
- **S65 and S66** summarise distinct searches. The first calculation averages ranks 1–100 within each of six historical exports. The second uses 20 recorded summaries and settings to compute paired-seed effects and the exact two-sided sign-flip test. See the [generation notes](../generation/README.md) for the scope of this comparison.

## Frozen atlas and sequence overlap

```sh
python validation/verify_atlas.py atlas.csv runs/atlas --ref41 table1.csv
```

Use the original atlas file and the 18 published entries with columns `published_name,Sequence`. The command verifies the byte digest, checks the sequence domain and descriptor values, reconstructs the exact-sequence split and writes `split_counts.csv` and `eligibility.csv`. Omit the optional argument to check the atlas alone. The external comparison below uses the companion eligibility table with the extra `ref41_name` and `ref41_SMFM` annotations.

## Source-score edits and swaps

```sh
python validation/evidence.py directions DATA/Supporting/Source_checks/direction_records.csv runs/directions.csv
python validation/evidence.py positions DATA/Supporting/Source_checks/S52_PE_differences.csv.gz runs/positions.csv
```

The archived direction table identifies both sequences by `aa1_key` and `aa2_key`. The program checks key format, exposure flags and score changes. Testing the sequence alphabet and the edit itself requires the original letters. Supplying `aa1,aa2` as full sequences enables those checks. Both routes use `surface,panel,p1,p2,source,model,family`. The two partition fields identify training, validation or test exposure. Use the same orientation for source and model changes.

The direction command reports combined and partition-specific summaries for Tables S43, S47 and S51. All archived pairs satisfy the 18-residue flag, so the two alphabet strata in `direction_summary.csv` coincide. It omits exact source ties only from the sign denominator. A predicted tie earns no directional hit. Compare the count with the majority sign in that sample and MAE with a prediction of zero change. Keep all ties in the error comparison. Neither reference is an estimate of physical selectivity.

The positions command reports Table S52 counts and point estimates for additional PE records. It groups `source_difference` by `background_key,a,b` before averaging directed exchanges within each background. The `u_terminal_key` and `v_interior_key` fields identify the two isomers. The archive gives block intervals separately in `PE_position_intervals.csv`.

## Historical common-protocol panel

```sh
python validation/evidence.py historical DATA/Supporting/Matched_panel/C14_paired_192_scores.csv runs/historical.csv --profiles DATA/Supporting/Matched_panel/S44_profile_rows.csv
```

With separate files, `--profiles` joins the final numeric row counts by peptide and polymer and checks paired minima. Alternatively, omit this option for one merged file with columns `sequence,surface,observed_local_score,predicted_atlas_score,primary_sequence_partition,numeric_rows`. Every sequence requires PE, PP and PET. Use the lowest observed total per local energy profile, never a sum of separately minimised components. The audit compares the two lowest-scoring polymer assignments and an always-PET reference. It also separates cases with 51 numeric rows on all three surfaces. That retrospective count restriction cannot ensure equivalent sampling. The deployed surface files and executable would be needed to reconstruct the original protocol. The 14-pair rigid-placement analysis in Table S64 uses a separate panel and calculation.

## Published pull-off forces

```sh
python validation/evidence.py reference DATA/Supporting/Source_checks/S60_endpoints.csv runs/forces.csv --eligibility DATA/Supporting/Source_checks/eligibility.csv --predictions DATA/Supporting/Source_checks/frozen_ref41.csv --forces forces.csv
```

Use [Bergman et al.](https://doi.org/10.1021/acscentsci.5c02193), Table 1, and the [associated experimental workbook](https://doi.org/10.1021/acscentsci.5c02193.s002). Retain the same published identifiers across the following exports.

- `eligibility.csv` contains `published_name,Sequence,atlas_polymer,eligible` for all 18 entries, together with the experimental annotations. The command checks the length and alphabet criteria and uses `absent` for sequences missing from the entire atlas. Independent overlap checks require the original atlas.
- `frozen_ref41.csv` contains `published_name,Sequence,surface,new_source_score` for the nine eligible sequences on PE and PP. These archived results use the calibrated `predicted_score` from [primary frozen inference](../models/README.md).
- The source of the experimental forces is the workbook linked above. Match `ref41_name` to worksheet `SMFM & MD Data`. Columns M and O contain the PE and PP means in pN. Supply a local `forces.csv` with `published_name,force_PE_pN,force_PP_pN` for the six measured eligible peptides only. The program checks the rounded scores in `S60_endpoints.csv` and uses unrounded predictions for ranking.
- For the original combined input format, omit `--forces` and supply a nine-row table with `published_name,Sequence,score_PE,score_PP,force_PE_pN,force_PP_pN`, leaving unavailable measurements blank.

The test compares negative source scores to mean pull-off force on the six complete pairs, separately for each polymer. It enumerates all permutations for two-sided Spearman tests, recomputes ranks after each omission and reports the four EDL/MCTS entries separately. The assay measures force under its experimental conditions. The comparisons exclude ref. 42 and the computational position exchanges.

## Polymer-conditioned residue-position regression

```sh
python validation/position_baseline.py atlas.csv predictions.csv runs/position_baseline
```

For Table S15b, use the original six-polymer atlas in frozen order with `Sequence,surface,Score` and the full primary test export with these fields and `predicted_score`. Join the archived test predictions by [atlas_id](../docs/DATA_AND_CHECKPOINTS.md) first. The script checks labels and test keys before fitting one additive least-squares model per polymer. Each position has a centred coefficient for each of the 18 amino acids. The five-target pooled summary excludes PMMA after splitting. This pooled comparison differs from equal weighting of polymers in downstream calibration.
