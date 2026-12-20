# Intraday news-only snapshot cycle (Phase 5): fetch feed snapshots and reference lists, register,
# build events/graph/report. For full EOD runs (market + news + alpha + dashboard), use .\scripts\daily_cycle.ps1.
# Usage (from the repository root):  .\scripts\daily_news.ps1
# Safe to run several times a day: identical feed content is recorded as a duplicate, not stored again.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$fetch = '.\rust\ingestion\target\release\imrl-fetch.exe'
& $fetch snapshot --group news
& $fetch snapshot --group reference
uv run --no-sync imrl register-raw
uv run --no-sync imrl news
