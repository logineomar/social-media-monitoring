# Which daily run is this? Used by run_daily.ps1 to name its log and its commit.
#
# The task is scheduled for 21:00. A run that starts late (the laptop was asleep, and Task Scheduler
# starts the missed run when it wakes, e.g. at 00:41) belongs to the most recent 21:00 at or before
# the start time, so a run at 00:41 on 15 Dec is still the run of 14 Dec.

function Get-ScheduledDay([datetime]$Now, [int]$Hour = 21, [int]$Minute = 0) {
    $slot = $Now.Date.AddHours($Hour).AddMinutes($Minute)
    if ($Now -lt $slot) { $slot = $slot.AddDays(-1) }
    return $slot.ToString("yyyy-MM-dd")
}

# The task's own start time (hour and minute of its first trigger), or 21:00 if it cannot be read.
function Get-ScheduleTime([string]$TaskName = "SMM daily collect") {
    try {
        $start = [datetime](Get-ScheduledTask -TaskName $TaskName -ErrorAction Stop).Triggers[0].StartBoundary
        return @($start.Hour, $start.Minute)
    } catch {
        return @(21, 0)
    }
}
