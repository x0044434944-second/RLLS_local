param([string]$Python = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'))
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$stateDir = Join-Path $projectRoot '.mlagents'
$sourceDir = Join-Path $stateDir 'source'
$projectPython = Join-Path $projectRoot '.venv-mlagents\Scripts\python.exe'
$settings = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'settings.json') -Raw | ConvertFrom-Json
New-Item -ItemType Directory -Path $stateDir -Force | Out-Null
& $Python -B (Join-Path $PSScriptRoot 'prepare.py') --check-base
if ($LASTEXITCODE -ne 0) { throw 'Select the existing Python interpreter containing CUDA torch with -Python.' }

$saved = @{}
$scopedEnv = @{
    UV_CACHE_DIR = (Join-Path $stateDir 'uv-cache')
    UV_NO_CONFIG = '1'
    UV_PYTHON_DOWNLOADS = 'never'
    UV_LINK_MODE = 'copy'
    PYTHONDONTWRITEBYTECODE = '1'
    TEMP = (Join-Path $stateDir 'tmp')
    TMP = (Join-Path $stateDir 'tmp')
}
try {
    foreach ($name in $scopedEnv.Keys) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $scopedEnv[$name], 'Process')
    }
    New-Item -ItemType Directory -Path $scopedEnv.TEMP -Force | Out-Null
    if (-not (Test-Path -LiteralPath (Join-Path $sourceDir '.git'))) {
        & git init $sourceDir
        if ($LASTEXITCODE -ne 0) { throw 'Source repository initialization failed.' }
        & git -C $sourceDir remote add origin $settings.repository
        if ($LASTEXITCODE -ne 0) { throw 'Source remote configuration failed.' }
        & git -C $sourceDir sparse-checkout init --cone
        if ($LASTEXITCODE -ne 0) { throw 'Sparse checkout initialization failed.' }
        & git -C $sourceDir sparse-checkout set ml-agents ml-agents-envs config
        if ($LASTEXITCODE -ne 0) { throw 'Sparse checkout selection failed.' }
        & git -c http.sslBackend=openssl -C $sourceDir fetch --depth 1 --filter=blob:none origin $settings.commit
        if ($LASTEXITCODE -ne 0) { throw 'Pinned ML-Agents source download failed.' }
        & git -c http.sslBackend=openssl -C $sourceDir checkout --detach $settings.commit
        if ($LASTEXITCODE -ne 0) { throw 'Pinned source checkout failed.' }
    }
    $revision = & git -c "safe.directory=$($sourceDir.Replace('\', '/'))" -C $sourceDir rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $revision -ne $settings.commit) { throw 'ML-Agents source revision mismatch.' }
    $changes = & git -c "safe.directory=$($sourceDir.Replace('\', '/'))" -C $sourceDir status --porcelain
    if ($LASTEXITCODE -ne 0 -or $changes) { throw 'The upstream source must remain clean; adaptations belong in prepare.py.' }
    if (-not (Test-Path -LiteralPath $projectPython)) {
        & $Python -m venv (Join-Path $projectRoot '.venv-mlagents')
        if ($LASTEXITCODE -ne 0) { throw 'Isolated ML-Agents environment creation failed.' }
    }
    & $Python -B (Join-Path $PSScriptRoot 'prepare.py')
    if ($LASTEXITCODE -ne 0) { throw 'CUDA torch copy or compatibility preparation failed.' }

    $uv = Join-Path $stateDir 'bin\uv.exe'
    if (-not (Test-Path -LiteralPath $uv)) {
        $mcpUv = Join-Path $projectRoot '.unity-mcp\bootstrap\Scripts\uv.exe'
        if (Test-Path -LiteralPath $mcpUv) {
            New-Item -ItemType Directory -Path (Split-Path $uv) -Force | Out-Null
            Copy-Item -LiteralPath $mcpUv -Destination $uv
        } else {
            & $projectPython -m pip install --isolated --disable-pip-version-check --no-deps --cache-dir (Join-Path $stateDir 'bootstrap-cache') --index-url https://pypi.org/simple 'uv==0.10.8'
            if ($LASTEXITCODE -ne 0) { throw 'Project-local uv installation failed.' }
            New-Item -ItemType Directory -Path (Split-Path $uv) -Force | Out-Null
            Copy-Item -LiteralPath (Join-Path $projectRoot '.venv-mlagents\Scripts\uv.exe') -Destination $uv
        }
    }
    $uvVersion = & $uv --version
    if ($LASTEXITCODE -ne 0 -or $uvVersion -notmatch '^uv 0\.10\.8\b') { throw 'Expected uv 0.10.8.' }
    # No dependency resolution: this list excludes torch so it cannot be replaced.
    & $uv pip install --python $projectPython --no-deps --index-url https://pypi.org/simple -r (Join-Path $PSScriptRoot 'requirements.lock')
    if ($LASTEXITCODE -ne 0) { throw 'Pinned dependency installation failed.' }
    & $uv pip install --python $projectPython --no-deps --no-build-isolation -e (Join-Path $stateDir 'compat\ml-agents-envs') -e (Join-Path $stateDir 'compat\ml-agents')
    if ($LASTEXITCODE -ne 0) { throw 'Prepared ML-Agents installation failed.' }
    & $uv pip check --python $projectPython
    if ($LASTEXITCODE -ne 0) { throw 'Dependency validation failed.' }
    & $projectPython -B (Join-Path $PSScriptRoot 'check_environment.py')
    if ($LASTEXITCODE -ne 0) { throw 'CUDA or isolation validation failed.' }
} finally {
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
}
Write-Output 'ML-Agents 0.26.0 project compatibility environment is ready.'
Write-Output "CUDA torch retained: $($settings.torch); training endpoint: 127.0.0.1:$($settings.training_port)"
