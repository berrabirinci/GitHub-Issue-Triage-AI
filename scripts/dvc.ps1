param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$DvcArgs
)

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dvcDirectory = Join-Path $projectRoot ".dvc"

# Keep DVC config/cache paths within the project on Windows accounts that
# cannot write to C:\ProgramData\iterative.
$env:DVC_SYSTEM_CONFIG_DIR = Join-Path $dvcDirectory "system-config"
$env:DVC_GLOBAL_CONFIG_DIR = Join-Path $dvcDirectory "global-config"
$env:DVC_SITE_CACHE_DIR = Join-Path $dvcDirectory "site-cache"

Push-Location $projectRoot
try {
    poetry run dvc @DvcArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
