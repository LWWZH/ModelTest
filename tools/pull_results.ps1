# Pull benchmark results from the phone into results\device\<timestamp>\.
# Usage: .\tools\pull_results.ps1 [-Serial <adb-serial>]
param([string]$Serial = "")
$ErrorActionPreference = "Stop"
$adbArgs = @()
if ($Serial) { $adbArgs += @("-s", $Serial) }
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$dest = "results\device\$stamp"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Write-Host "pulling -> $dest"
& adb @adbArgs pull "/sdcard/Android/data/com.lwwzh.ttsbench/files/results" $dest
Write-Host "done: $dest"
