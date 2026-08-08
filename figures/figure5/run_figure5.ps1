param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$env:MPLBACKEND = "Agg"
$env:PYTHONPATH = "$ProjectRoot\figure5_revision\vendor;$ProjectRoot\figure5_revision\scripts"

& $Python figure5_revision\scripts\inventory_figure5.py
& $Python figure5_revision\scripts\validate_train32_inference.py
& $Python figure5_revision\scripts\generate_saturation_mutants.py
& $Python figure5_revision\scripts\run_counterfactual_inference.py
& $Python figure5_revision\scripts\compute_controlled_cse.py
& $Python figure5_revision\scripts\build_paired_surface_contrasts.py
& $Python figure5_revision\scripts\fit_conditional_grammar.py
& $Python figure5_revision\scripts\run_descriptor_loso.py
& $Python figure5_revision\scripts\validate_grammar_edits.py
& $Python figure5_revision\scripts\evaluate_developability_edits.py
& $Python figure5_revision\scripts\build_fig5a.py
& $Python figure5_revision\scripts\build_fig5b.py
& $Python figure5_revision\scripts\build_fig5c.py
& $Python figure5_revision\scripts\build_fig5d.py
& $Python figure5_revision\scripts\assemble_figure5.py
& $Python figure5_revision\scripts\quality_check_figure5.py
