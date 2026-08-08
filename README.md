# Peptide–material interface foundation model

Research code accompanying the manuscript **Foundation model for peptide–material interfaces**. The repository contains the curated implementations used for the six-surface atlas, surface-conditioned motif–tail pooling (SC-MTP), held-out-material transfer, auxiliary pretraining, CARGO-Flow generation, model-derived counterfactual analyses, molecular-dynamics analysis, and the final manuscript figures.

This is a manuscript-scoped release, not a dump of every development run. Historical experiments, debug copies, raw trajectories, private blinded-study mappings, and superseded outputs are intentionally excluded.

## Repository map

- `data_processing/`: six-surface peptide–material atlas construction.
- `models/`: SC-MTP training, architecture ablations, and candidate inference.
- `transfer/`: strict leave-one-surface-out and anchor-based adaptation; expert-model code.
- `pretraining/`: auxiliary surface-family representation pretraining.
- `generation/`: CARGO-Flow and fixed-length candidate generation/scoring.
- `interpretation/`: interpretation utilities retained from the final analysis.
- `md_analysis/`: non-destructive trajectory-analysis and project-preparation utilities.
- `figures/`: final Figure 1–5 and Supplementary Figure analysis/plotting code, with compact source-data tables where redistribution is practical.
- `configs/`: surface descriptors and example configuration.
- `examples/`: small, non-sensitive example inputs.
- `manifests/`: release inventory, provenance, and exclusions.
- `tests/`: release-integrity and syntax checks.

See [`docs/MANUSCRIPT_CODE_MAP.md`](docs/MANUSCRIPT_CODE_MAP.md) for the paper-to-code mapping and [`docs/DATA_AND_CHECKPOINTS.md`](docs/DATA_AND_CHECKPOINTS.md) for external artifacts.

## Quick start

Python 3.10 or 3.11 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the lightweight release checks:

```powershell
.\run_release_checks.ps1
```

Model inference requires the separately distributed checkpoint and frozen ESM-2 dependency. Configure their locations as described in `configs/paths.env.example`; no model weights are committed to this repository.

## Reproducing analyses

The compact source-data tables needed to audit reported summary statistics are included where small enough. Full prediction-level exports, the 2.08-million-row atlas, model checkpoints, token caches, and MD trajectories must be obtained from the accompanying data repository. After placing them according to [`docs/DATA_AND_CHECKPOINTS.md`](docs/DATA_AND_CHECKPOINTS.md), use the per-figure scripts and runners under `figures/`.

The scripts preserve the manuscript model names and scientific definitions. Historical internal run numbers may appear only in provenance records where needed to identify a frozen artifact.

## Reproducibility and safety

- Random seeds and evaluation definitions are retained in the source scripts/configuration.
- Prediction and topology inputs are never synthesized by the release checks.
- MD utilities do not run simulation engines automatically.
- Generated scientific artifacts are written to new output locations by the original workflows.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`docs/PUBLIC_RELEASE_CHECKLIST.md`](docs/PUBLIC_RELEASE_CHECKLIST.md).

## Citation and license

Complete `CITATION.cff.template` with the final author list, DOI, and publication metadata before publication. No software license has been selected on the authors' behalf; choose and add a `LICENSE` file before making the GitHub repository public.

