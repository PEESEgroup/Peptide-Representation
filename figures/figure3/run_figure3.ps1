$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$Python = 'python'
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Bundled Python not found: $Python"
}

$LocalPackages = Join-Path $PSScriptRoot '.python_packages'
$TorchPackages = ''
$ScriptPath = Join-Path $PSScriptRoot 'scripts'
$env:PYTHONPATH = "$LocalPackages;$ScriptPath"
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot 'logs'

& $Python 'figure3_revision\scripts\inventory_figure3.py'
& $Python 'figure3_revision\scripts\prepare_provenance.py'
& $Python 'figure3_revision\scripts\validate_figure3_predictions.py'

if (Test-Path -LiteralPath (Join-Path $TorchPackages 'torch')) {
    $env:PYTHONPATH = "$TorchPackages;$LocalPackages;$ScriptPath"
    & $Python 'figure3_revision\scripts\export_routing_probabilities.py'
    & $Python 'figure3_revision\scripts\validate_checkpoint_reinference.py'
    $env:PYTHONPATH = "$LocalPackages;$ScriptPath"
}
elseif (-not (Test-Path -LiteralPath 'figure3_revision\data\fig3b_surface_expert_matrix.csv')) {
    throw 'PyTorch runtime is absent and no previously exported routing matrix is available.'
}

& $Python 'figure3_revision\scripts\prepare_gain_data.py'
& $Python 'figure3_revision\scripts\build_fig3a.py'
& $Python 'figure3_revision\scripts\build_fig3b.py'
& $Python 'figure3_revision\scripts\build_fig3c.py'
& $Python 'figure3_revision\scripts\build_fig3d.py'
& $Python 'figure3_revision\scripts\assemble_figure3.py'
& $Python 'figure3_revision\scripts\qa_figure3.py'

Write-Host 'Figure 3 rebuild complete.'
