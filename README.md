# Surface-conditioned modelling of peptide–polymer interactions: positional effects at fixed composition

At fixed amino-acid composition, moving Glu to the C terminus shifted the predicted preference towards PET in 24 of 36 backgrounds. In 15, the predicted score improved on PET and worsened on PE. In four, both scores worsened, with the larger penalty on PE. Reporting the two changes separately distinguishes these routes to the same relative preference. Rigid placements changed the sign of the PE–PET contrast upon rotation in ten of 14 pairs. The predicted direction therefore remains a hypothesis for experimental testing.

**Start with [the manuscript map](docs/MANUSCRIPT_CODE_MAP.md)** for current figures and SI tables. The original numbered figure directories preserve an earlier layout. The [data inventory](docs/DATA_AND_CHECKPOINTS.md) distinguishes included code from required external inputs. A checkout alone supports the tests below. Full scientific replay requires the corresponding archives.

## Install and check

Use Python 3.11 and an environment outside this checkout. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python tests/syntax_check.py
python tests/test_release_integrity.py
python tools/build_release_manifest.py --check
python -m pytest -q tests
```

The first three checks use the standard library. The test suite uses synthetic examples and requires neither training nor downloads of pretrained models. See [reproducibility](docs/REPRODUCIBILITY.md) for the release procedure.

## Reanalyse the supporting data

Download [the supporting data from Zenodo](https://doi.org/10.5281/zenodo.25846329) (version 5.13, DOI `10.5281/zenodo.25846329`). The archive accompanies manuscript v5.13 and Supplementary Information v5.14. It includes derived scores, input structures, search summaries and contact data.

The authors’ original data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party materials retain the licences and attribution requirements listed in `THIRD_PARTY_NOTICES.md`. The data licence does not cover the software in this repository.

Use the [data inventory](docs/DATA_AND_CHECKPOINTS.md) to identify the external inputs for each calculation. The following commands read the supplied ZIP without fitting a model or running molecular dynamics.

```sh
python -m interpretation.verify_fig4 --archive Zenodo_Data_MH_v5_13.zip
python validation/supporting_checks.py --archive Zenodo_Data_MH_v5_13.zip
```

The second command checks Tables S44 and S64–S66. Supply `--atlas atlas.csv` to compare the Table S59 predictions with external source labels. See [validation](validation/README.md), [downstream calibration](transfer/README.md) and [PET contacts](md_analysis/README.md) for the additional analyses available from extracted tables.

## Analyses

| Question | Entry point |
|---|---|
| Which predictions measure the source task? | [Frozen inference, feature conventions and scale](models/README.md) |
| How do downstream predictions change with target anchors? | [Withheld-target evaluation](transfer/README.md) |
| Which aromatic preferences are shared, and how does residue order affect each polymer? | [Matched substitutions, positional exchanges and Fig. 4](interpretation/README.md) |
| Which checks use source labels, local scores or experimental measurements? | [Validation and position baseline](validation/README.md) |
| How did the search scorer and historical search budgets differ? | [Generation and fixed-budget audit](generation/README.md) |
| Which MD results can be compared across peptides? | [Common production window](md_analysis/README.md) |

Within-polymer source scores have protocol-specific scales. The predictor produces point estimates. The fixed-composition findings are model predictions. The PET trajectories concern a separate fixed-length panel. The optional expert experiments and the exploratory variable-length search use distinct evaluation paths.

The [release checklist](docs/PUBLIC_RELEASE_CHECKLIST.md) records outstanding archival and licensing decisions.
