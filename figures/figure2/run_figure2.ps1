param(
    [switch]$RecomputeCounterfactuals
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$Python = 'python'
if (-not (Test-Path -LiteralPath $Python)) {
    $Python = 'python'
}
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot 'logs'

$Fig2aEffects = Join-Path $PSScriptRoot 'data\fig2a_counterfactual_effects.parquet'
$Fig2dEffects = Join-Path $PSScriptRoot 'data\fig2d_counterfactual_effects.parquet'

if ($RecomputeCounterfactuals -or -not (Test-Path -LiteralPath $Fig2aEffects)) {
    & $Python 'figure2_revision\scripts\build_fig2a_final.py'
}
else {
    & $Python 'figure2_revision\scripts\postprocess_fig2a.py'
}

& $Python 'figure2_revision\scripts\build_fig2b.py'
& $Python 'figure2_revision\scripts\replot_fig2b_broken_axis_v2.py'
& $Python 'figure2_revision\scripts\build_fig2c.py'

if ($RecomputeCounterfactuals -or -not (Test-Path -LiteralPath $Fig2dEffects)) {
    & $Python 'figure2_revision\scripts\build_fig2d.py'
}
& $Python 'figure2_revision\scripts\replot_fig2d_v2.py'
& $Python 'figure2_revision\scripts\assemble_figure2_v9.py'
& $Python 'figure2_revision\scripts\finalize_figure2_reports.py'
& $Python 'figure2_revision\scripts\finalize_broken_axis_note.py'
& $Python 'figure2_revision\scripts\qa_figure2_v3.py'

Write-Host 'Figure 2 rebuild complete.'


