# Matched substitutions and positional isomers

## Check the deposited predictions

Download [the v5.13 dataset](https://doi.org/10.5281/zenodo.25846329) and keep the ZIP intact for the commands below. Run from the repository root with NumPy and pandas.

```sh
python -m interpretation.verify_fig4 --archive /path/to/Zenodo_Data_MH_v5_13.zip
python -m unittest discover -s tests -p test_positional.py
```

The first command also accepts an extracted directory containing `Supplementary_Data/` and `Supporting/`. It reads Supplementary Data 2 and the `Editing/` and `Residue_order/` tables under `Supporting/`. Add `--output runs/fig4` with Matplotlib installed to export CSV files and a numerical redraw of Fig. 4 as SVG and PNG. Use an empty or new output directory. The redraw uses text labels for the chemical examples and preserves the quantitative comparisons.

The workbook contains 43,776 predicted substitutions in 64 peptides on PE, PP and PET. The predictor saw 41 of those peptides in training, 17 in validation and six in testing. The 120 discovery peptides for the editing rules are disjoint from the 64 evaluation peptides. The verifier uses existing predictions and recorded decisions without refitting either the predictor or the editing rules.

| Panel | Data and calculation |
|---|---|
| 4a | Recalculate the support and mean of each substitution in `mutation_level`, averaging sites within a parent first. Compare the 1,026 supported means with the single-surface `matrix_summary` rows in `controlled_effects`. Plot the unadjusted `effect` and the nominal interval flags recorded in the workbook. |
| 4b | Use the peptide-weighted mean of polar-to-aromatic changes in Table S63a. Ser to Phe illustrates this category. |
| 4c,d | Use all 20 residues in `legacy72.csv`. Panel c gives C-terminal acidic and polar contrasts. Panel d displays 36 within-polymer effects and uses the joint correction over all 72 tests in Table S33. |
| 4e | Compute effects from `discovery_substitutions.csv.gz` and `mutation_level`. Average sites and then available polymers within a parent. Average over at least five parents per panel. Check the 342 shared edits against `edit_replication.csv` (284 with matching signs, Spearman ρ = 0.872). |
| 4f | Check all 576 decisions in `editing_audit` and `editing_decisions.csv.gz` against archived scores and `training_normalization.csv`. Compare each with the 18 same-site alternatives in `matched_random_alternatives.csv.gz`. Recalculate the 180 estimates and intervals in `editing_summary.csv` using `paired_sequence_bootstrap_weights.csv.gz`. Plot success-rate differences in percentage points. |

The universal and additive polymer rules make identical choices in 192/192 comparisons. Each lowers the target score in 148/192 and also increases the margin in 98/192. Treat the shared decisions as one set of outcomes.

## Residue-order tables

The verifier restores the single-precision values of `wild_type_score`, `mutant_score` and `delta_y` separately from their decimal representations, then uses double precision for aggregation. It removes zero padding from the matched identifiers for the bootstrap and matches editing records by sequence, position, polymer and replacement.

* **S33 and S58.** Subtract the mean internal effect from the terminal effect within each parent and exact edit. Average edits within each replacement class and parents within each contrast. The polymers share 500 resamples of 64 parents in lexicographic order of unpadded IDs (NumPy `default_rng(42)`). Each two-sided centred bootstrap test counts absolute deviations from the estimate at least as large as its magnitude and adds one to the numerator and denominator. Apply Benjamini–Hochberg separately to each family. Eight of 72 tests meet q < 0.05 with all 20 residues. Excluding Cys and Pro gives 39,168 substitutions and seven of 72 tests in `primary72_500.csv`. Also excluding Gly gives five of 60 tests. The 10,000-draw file is a sensitivity analysis.
* **S55.** Match identical starting residues at position 12 and positions 2–11. At each of 46 sites, compare Glu and Gln terminal and internal isomers on PE and PET. Average sites within each parent before computing D = δ(PE) − δ(PET). The 19 Glu exchanges with δ(PE) > 0 and δ(PET) < 0 come from 15 parents.
* **S56.** The 36 parents follow lexicographic sequence order in S55. Connect parents at Hamming distance ≤2 and order the 29 components by first appearance. For each scheme, initialise Python `random.Random(42)` and draw 29 clusters or 36 parents with replacement 20,000 times using `randrange`. Every occurrence of a cluster contributes all its members. Average over parent occurrences. Take the 501st and 19,501st ordered values for each of four statistics. The verifier compares all eight rows against `S56_intervals.csv`. These intervals describe between-parent variation conditional on the fitted predictor.
* **S57.** In `scale_sensitivity.csv`, the multiplier ratio is PET/PE. Table S57 uses its reciprocal. Count sign agreement in `thresholds.csv` only when both absolute contrasts exceed each threshold.
* **S63 and S63a.** At each N/Q/S/T site compare the mean of FWY with that of AVILM. For S63, average the 175 site contrasts per polymer. The adjusted estimate uses a regression at each site on an intercept, aromatic indicator, [Kyte–Doolittle hydropathy](https://web.expasy.org/protscale/pscale/Hydropath.Doolittle.html) and side-chain heavy-atom count. The size ranges are disjoint. For S63a, average the FWY effects within each peptide and give each of the 63 eligible peptides equal weight. `S63_weighting.csv` records both estimators.

## Optional analysis of an external scan

```sh
python -m interpretation.positional --input /path/to/original_predictions.csv.gz --output runs/position --plot
```

The raw-scan command accepts CSV, CSV.gz or Parquet (PyArrow required). A `source_dataset` column selects `matched_64_PE_PP_PET_counterfactual` unless overridden with `--panel`. Supply all 17 non-identity alternatives in the training alphabet or all 19 canonical alternatives to include the full 20-residue family. The optional `scan_diagnostics` plots cover the restricted alphabet, isomer contrasts and rescaling. The archive command above uses separate discovery and editing inputs for panels e and f.

Each row describes one directed, non-identity substitution. The fitted predictor and its score transformation remain fixed. The primary analysis requires a complete scan for each parent on PE, PP and PET.

| Column | Required content |
|---|---|
| `sequence_id`, `sequence` | Unique stable parent ID and its uppercase 12-mer. Bootstrap draws use lexicographically sorted string IDs. |
| `surface`, `position` | Polymer code and one-based residue position, from 1 through 12. |
| `from_aa`, `to_aa` | Single-letter starting and replacement residues. |
| `mutant_score`, `delta_score` | Mutant prediction and mutant minus parent prediction, both on the corresponding calibrated source scale. |
| `wildtype_score`, `mutant_sequence` | Optional checks on score arithmetic and edit identity. |

The complete analysis requires at least five parents per terminal contrast and non-zero paired contrasts for S56. Outputs include parent sequences. Check redistribution terms before sharing results.
