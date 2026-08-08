$ErrorActionPreference = 'Stop'

Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

$PythonExe = 'python'
$BuildDir = Join-Path (Get-Location) 'figure1_cde_final_20260723'

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python runtime not found: $PythonExe"
}

$env:MPLCONFIGDIR = Join-Path $BuildDir '.matplotlib'
& $PythonExe (Join-Path $BuildDir 'make_figure1_cde_from_existing_results.py')
if ($LASTEXITCODE -ne 0) {
    throw "Figure 1c-e build failed with exit code $LASTEXITCODE"
}
