# Canonical end-of-day (EOD) daily cycle: fetch market + news + reference data, register, load,
# validate, build analytics, events, alpha baskets, and refresh the dashboard.
# Usage (from the repository root):  .\scripts\daily_cycle.ps1
# For intraday news-only snapshots, use .\scripts\daily_news.ps1 instead.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$fetch = '.\rust\ingestion\target\release\imrl-fetch.exe'

& $fetch daily --source nse_index_close
& $fetch daily --source nse_cm_bhavcopy
& $fetch daily --source nse_fo_bhavcopy
& $fetch daily --source nse_pr_archive
& $fetch snapshot --group news
& $fetch snapshot --group reference

uv run --no-sync imrl register-raw
uv run --no-sync imrl load
uv run --no-sync imrl validate
uv run --no-sync imrl analytics
uv run --no-sync imrl news
uv run --no-sync imrl alpha
uv run --no-sync imrl roughness --action forecast
$roughnessExit = $LASTEXITCODE
uv run --no-sync imrl dashboard
uv run --no-sync imrl pulse

if ($roughnessExit -ne 0) {
    Write-Warning "No new roughness forecast was written (see its message above). The dashboard still shows the previous one."
    exit $roughnessExit
}
