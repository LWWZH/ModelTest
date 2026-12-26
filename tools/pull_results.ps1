# Pull benchmark results from the phone into results\device\<timestamp>\.
#
# Primary route: the app writes results under external files/results (when
# available). Fallback: when the app used internal files/results instead,
# copy that tree out via run-as (debuggable build) through /data/local/tmp,
# mirroring push_pack.ps1 - an external pull alone would retrieve nothing.
#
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
$pulled = Get-ChildItem -Recurse -File $dest -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -eq "report.json" }
if (-not $pulled) {
    Write-Host "no results under external files/results - trying internal files/results via run-as ..."
    $tmpRemote = "/data/local/tmp/ttsbench-results"
    & adb @adbArgs shell "run-as com.lwwzh.ttsbench rm -rf $tmpRemote"
    & adb @adbArgs shell "run-as com.lwwzh.ttsbench cp -r files/results $tmpRemote"
    if ($LASTEXITCODE -ne 0) {
        throw "internal results copy failed (run-as needs a debuggable build); no results pulled"
    }
    & adb @adbArgs pull $tmpRemote $dest
    & adb @adbArgs shell "rm -rf $tmpRemote"
}
Write-Host "done: $dest"
