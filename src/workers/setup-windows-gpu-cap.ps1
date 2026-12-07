#Requires -RunAsAdministrator
<#
.SYNOPSIS
  One-time setup for hardware GPU clock profiles used by the WSL2 media pipeline (src/pipeline.mjs).

.WHY
  Laptop power shutdowns during local AI generation are caused by fast GPU power *transients*
  (idle -> full boost spikes), not average wattage. Locking the GPU's maximum graphics clock
  (nvidia-smi -lgc) is enforced by the GPU firmware in microseconds, so it removes boost spikes
  completely while the GPU still runs at steady full utilization inside the lock.
  GPU wattage (TGP / Dynamic Boost) is intentionally left to G-Helper / vendor power tuning — this script never calls -pl.

.TASKS
  MediaGpuMax         -> lock GPU clocks to 210..$MaxClockMHz MHz        (~105-120W steady default)
  MediaGpuBackground  -> lock GPU clocks to 210..$BackgroundClockMHz MHz (~75-90W steady multitasking)
  MediaGpuQuiet       -> lock GPU clocks to 210..$QuietClockMHz MHz      (~55-65W high-headroom floor)
  MediaGpuUncap       -> reset GPU clocks to driver defaults (run automatically when the pipeline ends)

.EXAMPLE
  # Run once in an elevated (Admin) PowerShell window on Windows:
  powershell -ExecutionPolicy Bypass -File .\setup-windows-gpu-cap.ps1

  # Tune later (re-run with new values), or remove everything:
  powershell -ExecutionPolicy Bypass -File .\setup-windows-gpu-cap.ps1 -MaxClockMHz 1800 -BackgroundClockMHz 1500
  powershell -ExecutionPolicy Bypass -File .\setup-windows-gpu-cap.ps1 -Remove
#>
param(
  [ValidateRange(900, 3100)]
  [int]$MaxClockMHz = 1980,

  [ValidateRange(600, 2800)]
  [int]$BackgroundClockMHz = 1680,

  [ValidateRange(450, 2400)]
  [int]$QuietClockMHz = 1380,

  [switch]$Remove
)

$ErrorActionPreference = "Stop"
$NvSmi = "C:\Windows\System32\nvidia-smi.exe"
$MaxTask = "MediaGpuMax"
$BackgroundTask = "MediaGpuBackground"
$QuietTask = "MediaGpuQuiet"
$UncapTask = "MediaGpuUncap"
$LegacyTask = "MediaGpuCap"   # old 65 W / 1350 MHz task from the previous design

if (-not (Test-Path $NvSmi)) {
  throw "nvidia-smi.exe not found at $NvSmi — update the NVIDIA driver."
}

# Always clean up the legacy task
Unregister-ScheduledTask -TaskName $LegacyTask -Confirm:$false -ErrorAction SilentlyContinue

if ($Remove) {
  foreach ($t in @($MaxTask, $BackgroundTask, $QuietTask, $UncapTask)) {
    Unregister-ScheduledTask -TaskName $t -Confirm:$false -ErrorAction SilentlyContinue
  }
  & $NvSmi -rgc | Out-Null
  Write-Host "Removed media GPU tasks and reset GPU clocks to defaults." -ForegroundColor Green
  exit 0
}

if ($QuietClockMHz -gt $BackgroundClockMHz -or $BackgroundClockMHz -gt $MaxClockMHz) {
  throw "Clocks must satisfy QuietClockMHz ($QuietClockMHz) <= BackgroundClockMHz ($BackgroundClockMHz) <= MaxClockMHz ($MaxClockMHz)."
}

# Verify clock locking is supported on this GPU before registering anything
Write-Host "Testing clock lock support..." -ForegroundColor Cyan
$testOut = & $NvSmi -lgc "210,$BackgroundClockMHz" 2>&1 | Out-String
& $NvSmi -rgc | Out-Null
if ($LASTEXITCODE -ne 0 -or $testOut -match "not supported|Insufficient|ERROR") {
  Write-Host $testOut
  throw "This GPU/driver rejected 'nvidia-smi -lgc'. Use your laptop GPU clock limit slider instead."
}
Write-Host "  OK: $($testOut.Trim())"

function New-HiddenNvSmiAction([string]$nvArgs) {
  # conhost --headless keeps the console window from flashing when the task runs
  New-ScheduledTaskAction -Execute "C:\Windows\System32\conhost.exe" -Argument "--headless `"$NvSmi`" $nvArgs"
}

$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 1)
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Highest

Register-ScheduledTask -TaskName $MaxTask -Action (New-HiddenNvSmiAction "-lgc 210,$MaxClockMHz") -Settings $settings -Principal $principal -Force | Out-Null
Register-ScheduledTask -TaskName $BackgroundTask -Action (New-HiddenNvSmiAction "-lgc 210,$BackgroundClockMHz") -Settings $settings -Principal $principal -Force | Out-Null
Register-ScheduledTask -TaskName $QuietTask -Action (New-HiddenNvSmiAction "-lgc 210,$QuietClockMHz") -Settings $settings -Principal $principal -Force | Out-Null
Register-ScheduledTask -TaskName $UncapTask -Action (New-HiddenNvSmiAction "-rgc") -Settings $settings -Principal $principal -Force | Out-Null

Write-Host ""
Write-Host "Installed media GPU clock profiles:" -ForegroundColor Green
Write-Host "  - $MaxTask        -> GPU clocks locked to <= $MaxClockMHz MHz"
Write-Host "  - $BackgroundTask -> GPU clocks locked to <= $BackgroundClockMHz MHz"
Write-Host "  - $QuietTask      -> GPU clocks locked to <= $QuietClockMHz MHz"
Write-Host "  - $UncapTask      -> GPU clocks reset to driver defaults"
Write-Host ""
Write-Host "src/pipeline.mjs toggles these automatically. GPU wattage stays under G-Helper / system control." -ForegroundColor Cyan
