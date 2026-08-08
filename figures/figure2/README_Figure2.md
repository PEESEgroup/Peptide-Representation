# Revised Figure 2

This directory contains the audited source data, diagnostic inference outputs, statistical analyses, individual panels and final assembled Figure 2.

## Rebuild

From the project root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File '.\figure2_revision\run_figure2.ps1'
```

The default rebuild reuses the completed RTX 2060 counterfactual Parquet files and regenerates statistics, confidence intervals, panels, the combined figure, reports and QA outputs.

To recompute every mutant prediction on the local GPU:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File '.\figure2_revision\run_figure2.ps1' -RecomputeCounterfactuals
```

The full GPU path is substantially slower. It does not retrain the main model.

## Key outputs

- `final/Figure2_SC_MTP.svg`
- `final/Figure2_SC_MTP.pdf`
- `final/Figure2_SC_MTP_600dpi.png`
- `final/Figure2_caption.md`
- `BUILD_REPORT.md`
- `provenance.json`
- `reports/qa_report.json`

All displayed numbers are traceable to files in `data/`. Internal run identities remain in provenance reports and source-data tables but are not used as model names in the figure.
