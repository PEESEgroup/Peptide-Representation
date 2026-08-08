param(
    [string]$Python = "python",
    [string]$ParquetPython = "python",
    [string]$Node = "node"
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:MPLCONFIGDIR = $Here
$env:LOKY_MAX_CPU_COUNT = "12"
& $Python (Join-Path $Here "audit_auxiliary_pretraining.py") --out_dir $Here
& $ParquetPython -c "import pandas as pd; d=r'$Here\\'; pd.read_csv(d+'Supplementary_Fig10_representation_embeddings.csv').to_parquet(d+'Supplementary_Fig10_representation_embeddings.parquet',index=False); pd.read_csv(d+'Supplementary_Fig10_bootstrap_replicates.csv').to_parquet(d+'Supplementary_Fig10_bootstrap_replicates.parquet',index=False)"
& $Python (Join-Path $Here "plot_supplementary_fig10.py") --out_dir $Here
& $Node (Join-Path $Here "build_source_workbook.mjs")
