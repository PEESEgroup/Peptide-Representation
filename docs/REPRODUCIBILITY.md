# Reproducibility guide

## Environment

Use Python 3.10–3.11 and install either `requirements.txt` or `environment.yml`. GPU inference was developed with PyTorch/CUDA, but most plotting and audit steps run on CPU. Exact CUDA wheels should be selected from the official PyTorch instructions for the target system.

## Levels of reproduction

1. **Integrity/syntax:** run `run_release_checks.ps1`; no external data are needed.
2. **Figure audit:** compact source-data CSVs included under `figures/` support reported summary values and plotting logic where the final script accepts those tables directly.
3. **Prediction reproduction:** obtain the frozen atlas, split/config, checkpoint, ESM-2 snapshot, and prediction exports from the companion data archive.
4. **Full retraining:** use the training scripts with the frozen data and recorded configuration. Retraining can vary across hardware/library versions; use multiple seeds and the manuscript evaluation definitions.

## Evaluation safeguards

- Preserve sequence-disjoint and leave-one-surface-out splits.
- Keep true and predicted columns distinct and verify sample identity before paired comparisons.
- Cluster bootstrap by sequence; do not split a sequence across bootstrap units.
- Do not select adaptation hyperparameters on the held-out test set.
- Treat counterfactual substitution effects as model-derived, not experimental or causal effects.
- Do not infer expert chemistry labels without descriptor and routing evidence.

## Molecular simulations

The public MD utilities prepare analysis inputs and summarize existing trajectories. They do not execute `grompp`, `mdrun`, or generated CHARMM-GUI scripts. Parameterized structures and trajectories must retain their original provenance and must not be silently edited.

