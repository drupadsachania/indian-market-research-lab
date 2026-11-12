# Build or test the Rust fetcher (rust/ingestion) with the project-scoped MinGW-w64 binutils.
# Rust's GNU toolchain needs GNU `as` + `dlltool` for windows-sys import libraries; they come from
# WinLibs and are put on PATH for this process only (no global PATH change). See docs/architecture.md §4.
#   .\scripts\build_fetcher.ps1            -> release build (target\release\imrl-fetch.exe)
#   .\scripts\build_fetcher.ps1 -Action test
param([ValidateSet('build', 'test')][string]$Action = 'build')
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$mingw = if ($env:IMRL_MINGW_BIN) { $env:IMRL_MINGW_BIN } else {
    Join-Path $env:LOCALAPPDATA 'Programs\winlibs\gcc-16.2.0-ucrt-r3\mingw64\bin' }
if (-not (Test-Path (Join-Path $mingw 'as.exe'))) {
    throw "GNU binutils not found in $mingw. Set IMRL_MINGW_BIN or see docs/architecture.md section 4."
}
$env:Path = "$mingw;$env:USERPROFILE\.cargo\bin;$env:Path"

Push-Location (Join-Path $repo 'rust\ingestion')
try {
    if ($Action -eq 'test') { cargo test } else { cargo build --release }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
