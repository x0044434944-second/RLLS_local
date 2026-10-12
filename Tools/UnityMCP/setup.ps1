param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$stateDir = Join-Path $projectRoot '.unity-mcp'
$sourceDir = Join-Path $stateDir 'source'
$settings = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'settings.json') -Raw | ConvertFrom-Json
New-Item -ItemType Directory -Path $stateDir -Force | Out-Null
if (-not (Test-Path -LiteralPath (Join-Path $sourceDir '.git'))) {
    & git -c http.sslBackend=openssl clone --depth 1 --branch "v$($settings.version)" --single-branch $settings.repository $sourceDir
    if ($LASTEXITCODE -ne 0) { throw 'Unity MCP source download failed.' }
}
$revision = & git -c "safe.directory=$($sourceDir.Replace('\', '/'))" -C $sourceDir rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne $settings.commit) { throw 'Unity MCP source revision mismatch.' }
$bootstrapPython = Join-Path $stateDir 'bootstrap\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $bootstrapPython)) {
    & $Python -m venv (Join-Path $stateDir 'bootstrap')
    if ($LASTEXITCODE -ne 0) { throw 'Bootstrap environment creation failed.' }
}
$uv = Join-Path $stateDir 'bootstrap\Scripts\uv.exe'
if (-not (Test-Path -LiteralPath $uv)) {
    & $bootstrapPython -m pip install --isolated --disable-pip-version-check --cache-dir (Join-Path $stateDir 'bootstrap-cache') --index-url https://pypi.org/simple 'uv==0.10.8'
    if ($LASTEXITCODE -ne 0) { throw 'Project-local uv installation failed.' }
}
# Process-local variables: leave the user environment and global caches alone.
$saved = @{}
$scopedEnv = @{
    UV_PROJECT_ENVIRONMENT = (Join-Path $stateDir 'venv')
    UV_CACHE_DIR = (Join-Path $stateDir 'uv-cache')
    UV_PYTHON_DOWNLOADS = 'never'
    UV_NO_CONFIG = '1'
}
try {
    foreach ($name in $scopedEnv.Keys) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $scopedEnv[$name], 'Process')
    }
    & $uv sync --locked --no-dev --python $Python --project (Join-Path $sourceDir 'Server')
    if ($LASTEXITCODE -ne 0) { throw 'Locked Unity MCP environment installation failed.' }
    & $bootstrapPython (Join-Path $PSScriptRoot 'prepare.py')
    if ($LASTEXITCODE -ne 0) { throw 'Unity MCP package preparation failed.' }
} finally {
    foreach ($name in $saved.Keys) {
        if ([string]::IsNullOrEmpty($saved[$name])) {
            Remove-Item -LiteralPath "Env:\$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
        }
    }
}
Write-Output "Unity MCP $($settings.version) installed for $projectRoot"
Write-Output "Local endpoint: http://$($settings.host):$($settings.port)/mcp"
