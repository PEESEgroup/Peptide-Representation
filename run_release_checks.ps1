param([string]$Python = "python")

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

& $Python tests/syntax_check.py
if ($LASTEXITCODE -ne 0) { throw "Python syntax check failed." }

& $Python tools/build_release_manifest.py --check
if ($LASTEXITCODE -ne 0) { throw "Manifest verification failed." }

& $Python tests/test_release_integrity.py
if ($LASTEXITCODE -ne 0) { throw "Release integrity tests failed." }

Write-Host "Release checks passed."

