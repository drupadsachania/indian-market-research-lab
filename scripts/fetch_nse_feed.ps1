# Standalone NSE feed capture for Roughness v1 (§7 / §9.1).
# Runs independently of Claude desktop app at 08:50 and 19:00 IST.
param(
    [ValidateSet('0850', '1900', 'manual')]
    [string]$Slot = 'manual'
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$fetch = '.\rust\ingestion\target\release\imrl-fetch.exe'
$logDir = '.\storage\roughness'
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
$logFile = Join-Path $logDir 'capture_log.jsonl'

$exitCode = 0
$errMsg = $null
try {
    & $fetch snapshot --source nse_announcements --source nse_financial_results
    if ($LASTEXITCODE -ne 0) { throw "imrl-fetch exited with $LASTEXITCODE" }
    uv run --no-sync imrl register-raw
    if ($LASTEXITCODE -ne 0) { throw "imrl register-raw exited with $LASTEXITCODE" }
    uv run --no-sync python -c "from imrl.config import load_settings; from imrl import db; from imrl.loaders import news_rss; s = load_settings(); c = db.connect(s); print(news_rss.load_pending(s, c)); c.close()"
    if ($LASTEXITCODE -ne 0) { throw "news_rss.load_pending exited with $LASTEXITCODE" }
} catch {
    $exitCode = 1
    $errMsg = $_.Exception.Message
}

$utcNow = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
$istTz = [System.TimeZoneInfo]::FindSystemTimeZoneById('India Standard Time')
$istNow = [System.TimeZoneInfo]::ConvertTimeFromUtc((Get-Date).ToUniversalTime(), $istTz).ToString('yyyy-MM-ddTHH:mm:ss+05:30')
$entry = @{
    ts_utc = $utcNow
    ts_ist = $istNow
    slot = $Slot
    exit_code = $exitCode
    error = $errMsg
} | ConvertTo-Json -Compress
Add-Content -Path $logFile -Value $entry -Encoding UTF8

if ($exitCode -ne 0) {
    Write-Error $errMsg
    exit $exitCode
}
