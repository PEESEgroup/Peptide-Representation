# Supplementary calculation notes for the MH v4.4 analysis

These notes accompany the shortened supplementary methods. The section numbers here refer to the MH v4.4 analysis. The default repository guide uses a different manuscript layout. In particular, the original substitution scan allowed all 19 replacements of a given residue. A later training-alphabet restriction changes the comparison. Keep the corresponding denominators separate.

The [calculation notes](calculations.md) give the intermediate identities, dimensions and implementation conventions. The two Python files contain only arithmetic and synthetic test cases. They do not download models, access unpublished records or initiate simulations.

## Run the checks

From this directory, use Python 3.10 or later with the standard library.

```sh
python -m unittest -v test_paired_checks
```

Use paired numeric arrays with identical keys and orientation. Compute statistics separately for each polymer, fold or sampling unit before averaging.

```python
from paired_checks import direction_checks, positional_checks, score_checks

print(score_checks([1, 2, 4], [3, 4, 6]))
print(direction_checks([-1, 0, 2], [-2, 3, 4]))
print(positional_checks([4, 5], [2, 2], [1, 4], [2, 2]))
```

| Supplementary location | What to inspect |
|---|---|
| Methods S1–S3 | [Input representation and parameter accounting](calculations.md#input-representation-and-parameter-accounting) |
| Methods S4 and S8 | [Score transformations and uncertainty](calculations.md#score-transformations-and-uncertainty) and [downstream evaluation](../../transfer/README.md) |
| Methods S5 | [Paired substitutions](calculations.md#paired-substitutions) and the [arithmetic functions](paired_checks.py) |
| Methods S6 | [Historical search and library definitions](calculations.md#historical-search-and-library-definitions) and [search replay](../../generation/cargo_flow/README_Train42_CARGO_Flow.md) |
| Methods S7 | [Contact summaries](calculations.md#contact-summaries) and [common-window implementation](../../md_analysis/common_window.py) |

Use the [model-specific instructions](../../models/README.md) before comparing predictions. The search path and the primary inference path have different feature conventions. The scripts here check numerical identities and do not estimate adsorption free energies.
