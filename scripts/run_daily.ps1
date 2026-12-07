# Daily collection + preprocessing, for Windows Task Scheduler.
# Register once (from the repo folder, in PowerShell):
#   schtasks /Create /SC DAILY /ST 09:00 /TN "SMM daily collect" /TR "powershell -NoProfile -ExecutionPolicy Bypass -File `"$PWD\scripts\run_daily.ps1`""
# Remove:  schtasks /Delete /TN "SMM daily collect" /F
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
New-Item -ItemType Directory -Force (Join-Path $root "logs") | Out-Null
$log = Join-Path $root ("logs\collect_" + (Get-Date -Format "yyyyMMdd") + ".log")
& $python collect.py *>> $log
& $python preprocess.py *>> $log
