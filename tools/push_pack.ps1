# Push an assembled model pack to the phone.
#
# Why not straight into Android/data/<pkg>/files/packs? On modern Android the
# FUSE daemon isolates that tree by uid: files created by `adb push` (shell
# uid) are invisible/denied to the app even after chmod. Working route:
#   1) adb push to /data/local/tmp/<name>            (shell-readable)
#   2) run-as (debuggable app) copies into the app's INTERNAL files/packs/
# The app scans internal files/packs as a fallback root (external first).
# Requires the app installed as a debuggable build (installDebug).
#
# Usage: .\tools\push_pack.ps1 [-Pack models\qwen3cv-int4] [-Serial <adb-serial>]
param(
    [string]$Pack = "models\qwen3cv-int4",
    [string]$Serial = ""
)
$ErrorActionPreference = "Stop"
$name = Split-Path -Leaf $Pack
$adbArgs = @()
if ($Serial) { $adbArgs += @("-s", $Serial) }
$tmpRemote = "/data/local/tmp/$name"
Write-Host "pushing $Pack -> $tmpRemote"
& adb @adbArgs push "$Pack" $tmpRemote
Write-Host "copying into app internal files/packs via run-as ..."
& adb @adbArgs shell "run-as com.lwwzh.ttsbench mkdir -p files/packs"
& adb @adbArgs shell "run-as com.lwwzh.ttsbench cp -r $tmpRemote files/packs/"
& adb @adbArgs shell "run-as com.lwwzh.ttsbench ls files/packs/$name"
Write-Host "done. In the app: tap Refresh packs."
