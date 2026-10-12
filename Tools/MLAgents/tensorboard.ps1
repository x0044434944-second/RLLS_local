$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $projectRoot '.venv-mlagents\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run Tools\MLAgents\setup.ps1 first.' }
& $python -B (Join-Path $PSScriptRoot 'launch_tensorboard.py') @args
exit $LASTEXITCODE
