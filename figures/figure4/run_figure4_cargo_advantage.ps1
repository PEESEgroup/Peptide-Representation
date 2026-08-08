$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = 'python'
$Script = Join-Path $PSScriptRoot 'scripts\build_cargo_advantage.py'
$LogDir = Join-Path $PSScriptRoot 'logs'
$Log = Join-Path $LogDir 'build_figure4_cargo_advantage.log'

New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
Set-Location -LiteralPath $ProjectRoot

& $Python $Script *>&1 | Tee-Object -FilePath $Log
if ($LASTEXITCODE -ne 0) {
    throw "Figure 4 build failed with exit code $LASTEXITCODE"
}
