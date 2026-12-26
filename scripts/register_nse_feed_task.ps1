# Register standalone Windows Scheduled Tasks for 08:50 and 19:00 IST NSE feed capture (§7).
# Usage (run once in PowerShell from repo root):  .\scripts\register_nse_feed_task.ps1
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$scriptPath = Join-Path $repoRoot 'scripts\fetch_nse_feed.ps1'

foreach ($pair in @(
    @{ Name = 'IMRL-NSE-Feed-0850'; Time = '08:50'; Slot = '0850' },
    @{ Name = 'IMRL-NSE-Feed-1900'; Time = '19:00'; Slot = '1900' }
)) {
    $arg = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$scriptPath`" -Slot $($pair.Slot)"
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $arg -WorkingDirectory $repoRoot
    $trigger = New-ScheduledTaskTrigger -Daily -At $pair.Time
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $pair.Name -Action $action -Trigger $trigger -Settings $settings -Description "IMRL standalone NSE feed snapshot ($($pair.Time) IST)" -Force | Out-Null
    Write-Host "Registered scheduled task $($pair.Name) at $($pair.Time) daily."
}
