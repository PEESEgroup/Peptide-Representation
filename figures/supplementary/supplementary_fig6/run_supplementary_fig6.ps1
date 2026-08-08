$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Python = "python"
$Node = "node"
$Modules = "$env:NODE_PATH"

Push-Location $Root
try {
    & $Python "$PSScriptRoot\audit_scmtp_implementation.py"
    & $Python "$PSScriptRoot\extract_scmtp_diagnostics.py"
    & $Python "$PSScriptRoot\run_scmtp_counterfactuals.py"
    & $Python "$PSScriptRoot\plot_supplementary_fig6.py"
    & $Python "$PSScriptRoot\prepare_source_workbook.py"
    $LocalModules = Join-Path $PSScriptRoot "node_modules"
    if (-not (Test-Path -LiteralPath $LocalModules)) {
        New-Item -ItemType Junction -Path $LocalModules -Target $Modules | Out-Null
    }
    & $Node "$PSScriptRoot\build_source_workbook.mjs"
}
finally {
    Pop-Location
}
