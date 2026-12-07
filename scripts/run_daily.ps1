# Daily collection + preprocessing, for Windows Task Scheduler.
# Register once (from the repo folder, in PowerShell):
#   schtasks /Create /SC DAILY /ST 21:00 /TN "SMM daily collect" /TR "powershell -NoProfile -ExecutionPolicy Bypass -File `"$PWD\scripts\run_daily.ps1`""
# Remove:  schtasks /Delete /TN "SMM daily collect" /F
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
New-Item -ItemType Directory -Force (Join-Path $root "logs") | Out-Null
$log = Join-Path $root ("logs\collect_" + (Get-Date -Format "yyyyMMdd") + ".log")

# Arabic text in the output would crash Python on the default Windows code page.
$env:PYTHONIOENCODING = "utf-8"
# Python logs to stderr; let cmd do the redirect so PowerShell doesn't treat it as an error.
cmd /c "`"$python`" collect.py >> `"$log`" 2>&1"
cmd /c "`"$python`" preprocess.py >> `"$log`" 2>&1"
