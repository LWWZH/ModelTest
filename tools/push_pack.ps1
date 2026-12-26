# Push an assembled model pack to the phone's app external files dir.
# Usage: .\tools\push_pack.ps1 [-Pack models\qwen3cv-int4] [-Serial <adb-serial>]
param(
    [string]$Pack = "models\qwen3cv-int4",
    [string]$Serial = ""
)
$ErrorActionPreference = "Stop"
$name = Split-Path -Leaf $Pack
$adbArgs = @()
if ($Serial) { $adbArgs += @("-s", $Serial) }
$remoteBase = "/sdcard/Android/data/com.lwwzh.ttsbench/files/packs/$name"
& adb @adbArgs shell "mkdir -p $remoteBase"
Write-Host "pushing $Pack -> $remoteBase"
& adb @adbArgs push "$Pack\." $remoteBase
Write-Host "done. In the app: tap Refresh packs."
