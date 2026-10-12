$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $projectRoot '.venv-mlagents\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run Tools\MLAgents\setup.ps1 first.' }
Push-Location -LiteralPath $projectRoot
try {
    & $python -B (Join-Path $PSScriptRoot 'train.py') @args
    $resultCode = $LASTEXITCODE
} finally { Pop-Location }
exit $resultCode
