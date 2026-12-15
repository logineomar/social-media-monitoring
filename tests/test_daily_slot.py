"""scripts/daily_slot.ps1: run_daily.ps1 names its log and commit after the scheduled day.

Runs the PowerShell function itself; skipped where PowerShell is not installed (e.g. macOS).
"""
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "daily_slot.ps1"
SHELL = shutil.which("powershell") or shutil.which("pwsh")
pytestmark = pytest.mark.skipif(SHELL is None, reason="PowerShell not installed")


def scheduled_day(now: str, hour: int = 21, minute: int = 0) -> str:
    cmd = (f". '{SCRIPT}'; Get-ScheduledDay -Now ([datetime]::ParseExact('{now}', 'yyyy-MM-dd HH:mm', $null)) "
           f"-Hour {hour} -Minute {minute}")
    out = subprocess.run([SHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_on_time_and_late_runs_belong_to_the_scheduled_day():
    assert scheduled_day("2026-12-14 21:00") == "2026-12-14"     # on time
    assert scheduled_day("2026-12-14 23:59") == "2026-12-14"
    assert scheduled_day("2026-12-15 00:41") == "2026-12-14"     # the late run of 15 Dec 00:41
    assert scheduled_day("2026-12-15 20:59") == "2026-12-14"     # still before the next slot
    assert scheduled_day("2027-01-01 00:10") == "2026-12-31"     # across a year end


def test_other_schedule_time():
    assert scheduled_day("2026-12-15 06:29", hour=6, minute=30) == "2026-12-14"
    assert scheduled_day("2026-12-15 06:30", hour=6, minute=30) == "2026-12-15"
