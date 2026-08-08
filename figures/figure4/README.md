# Figure 4 CARGO-Flow advantage reanalysis

This revision reuses the verified, equal-budget candidate predictions and changes the
evaluation emphasis from distribution medians to prespecified multi-objective tail
metrics.

Run from the project code directory:

```powershell
.\figure4_cargo_advantage_20260726\run_figure4_cargo_advantage.ps1
```

The build writes:

- clean source-data CSV files under `data/`;
- individual SVG/PDF/600 dpi PNG/TIFF panels under `plots/`;
- the assembled figure and revised caption/results text under `final/`;
- the figure contract, statistical analysis report and QA report under `reports/`;
- machine-readable provenance in `provenance.json`.

No model training, generator rerun or reward-weight tuning is performed.
