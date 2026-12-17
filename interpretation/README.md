# Matched substitutions and positional isomers

Run from the repository root with NumPy and pandas. Plotting uses Matplotlib. Parquet input additionally requires PyArrow.

```bash
python -m interpretation.positional --input /path/to/original_predictions.csv.gz --output runs/position --plot
python -m unittest discover -s tests -p test_positional.py
```

Use an empty or new output directory. The command accepts a matched-only CSV, a gzip-compressed CSV or the combined `counterfactual_effects_raw.parquet` archive. These are external inputs. A `source_dataset` column selects the exact label `matched_64_PE_PP_PET_counterfactual` by default. Set `--panel` to select another label. The output contains parent sequences and per-site results. Check redistribution terms before sharing it.

## Input contract

Each row describes one directed, non-identity substitution. The fitted predictor and its score transformation remain fixed. The primary analysis requires a complete scan for each parent on PE, PP and PET.

| Column | Required content |
|---|---|
| `sequence_id`, `sequence` | Unique stable parent ID and its uppercase 12-mer. Bootstrap draws use lexicographically sorted string IDs. |
| `surface`, `position` | Polymer code and one-based residue position, from 1 through 12. |
| `from_aa`, `to_aa` | Single-letter starting and replacement residues. |
| `mutant_score`, `delta_score` | Mutant prediction and mutant minus parent prediction, both on the corresponding calibrated source scale. |
| `wildtype_score`, `mutant_sequence` | Optional checks on score arithmetic and edit identity. |

Parents must use the training alphabet. Supply all 17 alternatives per site on that alphabet or all 19 canonical alternatives. The script rejects missing or duplicated observations. The primary analysis excludes Cys and Pro. A complete 20-residue archive also produces a separate historical sensitivity table pooling Gly/Pro and including Cys in the polar class.

## Outputs

| Study component | Files and interpretation |
|---|---|
| Fig. 4a,b and Table S58 | `matched_sites.csv` and `matched.csv` compare FWY with AVILM at identical N/Q/S/T sites. Means are taken over replacements, sites and then parents. The adjusted coefficient comes from a per-site linear fit to an intercept, aromatic indicator, [Kyte–Doolittle hydropathy](https://web.expasy.org/protscale/pscale/Hydropath.Doolittle.html) and side-chain heavy-atom count. The two size ranges are disjoint, so this adjustment extrapolates. |
| Fig. 4c,d and Table S33 | `primary72_500.csv` and `primary72_10000.csv` give both the original bootstrap depth and the higher-resolution check. `legacy72.csv` uses all canonical replacements when supplied. `primary_classes.csv` gives parent-weighted class means. |
| Fig. 4e and Table S55 | `isomer_sites.csv` and `parents.csv` pair identical starting residues at position 12 and positions 2–11. Each Glu or Gln contrast equals the terminal mutant score minus its internal counterpart. The double difference D is the PE contrast minus the PET contrast. |
| Table S56 | `clusters2.csv` and `clusters1.csv` use connected components of parents at Hamming distances up to two and one, respectively. `thresholds.csv` counts sign agreements where both absolute D values exceed each threshold. Exact ties have no sign. |
| Fig. 4f and Table S57 | `scale_sensitivity.csv` varies the relative PET multiplier. `parents.csv` gives the positive breakpoint for each parallel response. Use repeatable `--ratio` arguments for additional positive multipliers. |
| Provenance and optional graphics | `analysis.json` records the input SHA-256, software versions, seeds and retained sample sizes. `--plot` writes `fig4.png` and `fig4.svg`. |

For the terminal contrasts, internal sites are averaged within a parent and exact edit before pooling by replacement class. The same parent draws are used for all polymers. The two-sided centred bootstrap compares the absolute deviation of each bootstrap mean from the observed mean with the magnitude of the observed mean, adding one to the exceedance count and the number of valid draws. The 36 within-polymer and 36 between-polymer contrasts share one Benjamini–Hochberg adjustment. Each requires at least five contributing parents. Seed 42 controls parent resampling. The first 500 of 10,000 draws give the plotted terminal contrasts.

Parent sequences ending in Glu or Gln cannot supply both non-identity focal replacements and are excluded from the paired analysis. For each clustering threshold the bootstrap draws whole clusters with replacement 20,000 times using seed 20261217. Every sampled parent receives the multiplicity of its cluster. The intervals describe between-background variation conditional on a fixed predictor. The calculations do not provide independent adsorption or simulation evidence.
