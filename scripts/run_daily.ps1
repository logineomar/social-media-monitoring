# Daily collection + preprocessing, for Windows Task Scheduler.
# Register once (from the repo folder, in PowerShell):
#   schtasks /Create /SC DAILY /ST 21:00 /TN "SMM daily collect" /TR "powershell -NoProfile -ExecutionPolicy Bypass -File `"$PWD\scripts\run_daily.ps1`""
# Remove:  schtasks /Delete /TN "SMM daily collect" /F
#
# After collect + preprocess, if both succeeded and the tests pass, the data files in
# data/processed/ (mentions, rejected, brand_metrics) are committed as "daily data <date>" and
# pushed, so teammates get them. Nothing else is committed. A failed push is logged, not retried.
# The log and the commit are named after the SCHEDULED day (scripts/daily_slot.ps1): a run of the
# 21:00 slot of 14 Dec that only starts at 00:41 on 15 Dec is still "daily data 2026-12-14".
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
New-Item -ItemType Directory -Force (Join-Path $root "logs") | Out-Null
. (Join-Path $PSScriptRoot "daily_slot.ps1")
$hour, $minute = Get-ScheduleTime
$day = Get-ScheduledDay -Now (Get-Date) -Hour $hour -Minute $minute
$log = Join-Path $root ("logs\collect_" + $day.Replace("-", "") + ".log")

function Write-Log([string]$msg) {
    Add-Content -Path $log -Encoding utf8 -Value ((Get-Date -Format "yyyy-MM-dd HH:mm:ss") + " DAILY " + $msg)
}

# Arabic text in the output would crash Python on the default Windows code page.
$env:PYTHONIOENCODING = "utf-8"
# Python logs to stderr; let cmd do the redirect so PowerShell doesn't treat it as an error.
cmd /c "`"$python`" collect.py >> `"$log`" 2>&1"
$collectCode = $LASTEXITCODE
cmd /c "`"$python`" preprocess.py >> `"$log`" 2>&1"
$preprocessCode = $LASTEXITCODE
if ($collectCode -ne 0 -or $preprocessCode -ne 0) {
    Write-Log "SKIP COMMIT: collect.py exit $collectCode, preprocess.py exit $preprocessCode"
    exit 1
}

# Own temp folder (logs/ is gitignored): pytest's shared one may belong to another logon session.
$pytestTmp = Join-Path $root "logs\pytest_tmp"
cmd /c "`"$python`" -m pytest -q -p no:cacheprovider --basetemp `"$pytestTmp`" >> `"$log`" 2>&1"
if ($LASTEXITCODE -ne 0) {
    Write-Log "SKIP COMMIT: tests failed (exit $LASTEXITCODE)"
    exit 1
}

# --- commit and push the data files only -------------------------------------------------
$git = (Get-Command git -ErrorAction SilentlyContinue).Source
if (-not $git) { $git = "C:\Program Files\Git\cmd\git.exe" }
if (-not (Test-Path $git)) { Write-Log "SKIP COMMIT: git not found"; exit 1 }
# Never wait for a password prompt: under the scheduled task nobody can answer it.
$env:GIT_TERMINAL_PROMPT = "0"
$env:GCM_INTERACTIVE = "never"

$branch = (& $git rev-parse --abbrev-ref HEAD).Trim()
if ($branch -ne "main") { Write-Log "SKIP COMMIT: on branch '$branch', not main"; exit 1 }

$dataFiles = @("data/processed/mentions.csv", "data/processed/mentions.jsonl",
               "data/processed/rejected.csv", "data/processed/brand_metrics.csv")
$paths = ($dataFiles | ForEach-Object { "`"$_`"" }) -join " "
cmd /c "`"$git`" add -- $paths >> `"$log`" 2>&1"
cmd /c "`"$git`" diff --cached --quiet -- $paths"
if ($LASTEXITCODE -eq 0) { Write-Log "NO COMMIT: the data files did not change"; exit 0 }

$msg = "daily data " + $day
# A commit with paths records only those paths, even if other changes are staged.
cmd /c "`"$git`" commit -q -m `"$msg`" -- $paths >> `"$log`" 2>&1"
if ($LASTEXITCODE -ne 0) { Write-Log "COMMIT FAILED (exit $LASTEXITCODE)"; exit 1 }
$sha = (& $git rev-parse --short HEAD).Trim()
Write-Log "COMMITTED $sha `"$msg`""

cmd /c "`"$git`" push origin main >> `"$log`" 2>&1"
if ($LASTEXITCODE -ne 0) {
    Write-Log "PUSH FAILED (exit $LASTEXITCODE) - not retried. Commit $sha stays local; push it by hand (git push origin main). Check git credentials for the scheduled task's logon type."
    exit 1
}
Write-Log "PUSHED $sha to origin/main"
