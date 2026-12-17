# Surface-conditioned modelling of peptide–microplastic interactions: shared aromatic preferences and positional effects at fixed composition

Across PE, PP and PET, replacing polar residues with aromatic residues at matched sites lowered the predicted interaction scores on average. A second analysis held amino-acid composition fixed and examined how exchanging residue positions changed the scores on PE and PET. Reporting both changes reveals when a relative shift towards PET arises from a larger loss on PE, even if the PET score also worsens.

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

