# Checks against external evidence

Run the commands from the repository root. Use new output paths under `runs/`. All inputs below are external CSVs. The checks use existing labels and predictions and never initiate a new model training run or a physical simulation. The position baseline fits its own additive regression.

## Frozen atlas and sequence overlap

```sh
python validation/verify_atlas.py atlas.csv runs/atlas --ref41 table1.csv
```

Use the original atlas file and the 18 published entries with columns `published_name,Sequence`. The command verifies the byte digest, checks the sequence domain and descriptor values, reconstructs the exact-sequence split and writes `split_counts.csv` and `eligibility.csv`. Omit the optional argument to check the atlas alone. The external comparison below can use this eligibility output.

## Source-score edits and swaps

```sh
python validation/evidence.py directions direction_records.csv runs/directions.csv
```

Supply one directed pair per record with columns `surface,panel,aa1,aa2,p1,p2,source,model,family`. Here aa1 and aa2 are the two full 12-mers, p1 and p2 are their original partitions (`train`, `validation` or `test`), and source and model are paired changes with the same orientation. Use S43 or S47 for single substitutions and S51 for fixed-composition exchanges. Preserve the original direction and sampling rule. Swapping both signs leaves agreement invariant but can change the majority reference.

The program reports the combined and partition-specific summaries used in S59. It omits exact source ties only from the sign denominator. A predicted tie earns no directional hit. Compare the count with the majority sign in that sample and MAE with a prediction of zero change. Keep all ties in the error comparison. Neither reference is an estimate of physical selectivity.

## Historical common-protocol panel

```sh
python validation/evidence.py historical historical_jobs.csv runs/historical.csv
```

Provide the columns `sequence,surface,observed_local_score,predicted_atlas_score,primary_sequence_partition,numeric_rows`. Every sequence requires PE, PP and PET. Use the lowest observed total per local energy profile, never a sum of separately minimised components. The audit compares the two lowest-scoring polymer assignments and an always-PET reference. It also separates cases with 51 numeric rows on all three surfaces. That retrospective count restriction cannot ensure equivalent sampling. The deployed surface files and executable would be needed to reconstruct the original protocol. This panel is independent of the proposed 14-pair study, for which this repository supplies no new PepBD scores.

## Published pull-off forces

```sh
python validation/evidence.py reference ref41_comparison.csv runs/forces.csv --eligibility eligibility.csv --predictions frozen_ref41.csv
```

Use [Bergman et al.](https://doi.org/10.1021/acscentsci.5c02193), Table 1, and the [associated experimental workbook](https://doi.org/10.1021/acscentsci.5c02193.s002). Retain the same published identifiers across the following exports.

- `eligibility.csv` contains `published_name,Sequence,atlas_polymer,eligible` for all 18 entries. Record absence from the entire six-polymer atlas as `absent`. This command checks the supplied overlap annotations and the alphabet and length filter. Generate those annotations against the frozen atlas first.
- `frozen_ref41.csv` contains `published_name,Sequence,surface,new_source_score` for the nine eligible sequences on PE and PP. Use [primary frozen inference](../models/README.md), join by sequence and polymer and retain calibrated `predicted_score` as `new_source_score`.
- `ref41_comparison.csv` contains `published_name,Sequence,score_PE,score_PP,force_PE_pN,force_PP_pN`. Leave missing mean force measurements empty.

The test compares negative source scores to mean pull-off force on the six complete pairs, separately for each polymer. It enumerates all permutations for two-sided Spearman tests, recomputes ranks after each omission and reports the four EDL/MCTS entries separately. The assay measures force under its experimental conditions. The comparisons exclude ref. 42 and the computational position exchanges.

## Polymer-conditioned residue-position regression

```sh
python validation/position_baseline.py atlas.csv predictions.csv runs/position_baseline
```

Use the original six-polymer atlas in frozen order with `Sequence,surface,Score` and the full primary test export with these fields and `predicted_score`. The script checks labels and test keys before fitting one additive least-squares model per polymer. Each position has a centred coefficient for each of the 18 amino acids. The five-target pooled summary excludes PMMA after splitting. This pooled comparison differs from equal weighting of polymers in downstream calibration.
