param(
    [string]$DataPython = "python",
    [string]$PlotPython = "python"
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $Here)
$env:PYTHONPATH = Join-Path $ProjectRoot "figure5_revision\vendor"
$env:MPLCONFIGDIR = $Here
& $DataPython (Join-Path $Here "prepare_supplementary_fig12_data.py") --out_dir $Here
& $PlotPython (Join-Path $Here "plot_supplementary_fig12.py") --out_dir $Here
