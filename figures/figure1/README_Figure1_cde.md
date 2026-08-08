# Figure 1c-e reproducible build

Run from PowerShell:

```powershell
Set-Location -LiteralPath '<ORIGINAL_PROJECT_ROOT>'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\figure1_cde_final_20260723\run_figure1_cde.ps1'
```

The build reads existing project CSVs, regenerates all source-data tables and
figures, and validates file integrity, prediction-column identity, anchor
dimensions, few-shot support/query separation, scope consistency, editable SVG
text, and 600 dpi output. It does not train or run inference.

Artwork uses model/function names rather than training-number labels.
