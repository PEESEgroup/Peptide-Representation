$ErrorActionPreference = "Stop"
$outputDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Resolve-Path (Join-Path $outputDirectory "..\..")
$python310 = "python"
$python311 = "python"
$node = "node"
$nodeModules = "$env:NODE_PATH"

$env:MPLCONFIGDIR = Join-Path $outputDirectory ".mplconfig"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

Push-Location $projectRoot
try {
    & $python310 (Join-Path $outputDirectory "plot_supplementary_fig8.py") --phase all
    & $python311 -c "import pandas as pd; p=r'$outputDirectory\Supplementary_Fig8_bootstrap_replicates.csv'; pd.read_csv(p).to_parquet(r'$outputDirectory\Supplementary_Fig8_bootstrap_replicates.parquet', index=False, compression='zstd')"
    $junction = Join-Path $outputDirectory "node_modules"
    if (-not (Test-Path $junction)) {
        New-Item -ItemType Junction -Path $junction -Target $nodeModules | Out-Null
    }
    try {
        & $node (Join-Path $outputDirectory "build_source_workbook.mjs")
    }
    finally {
        if (Test-Path $junction) {
            $item = Get-Item -LiteralPath $junction
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                [IO.Directory]::Delete($junction)
            }
        }
    }
}
finally {
    Pop-Location
}
