# Single-shot runner for Windows Task Scheduler (every 5 minutes, 24/5 while XAU/USD is open)
# Mode: pure 9/15 EMA crossover + ADX(14) >= 20 alert (no trade entry alerts)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path "logs" | Out-Null

$now = Get-Date
$dow = $now.DayOfWeek
# Skip closed weekend market (Sunday + Saturday after 04:00 IST)
if ($dow -eq "Sunday") { exit 0 }
if (($dow -eq "Saturday") -and ($now.Hour -ge 4)) { exit 0 }

$ts = $now.ToString("yyyy-MM-dd HH:mm:ss")
try {
    $out = & ".\.venv\Scripts\python.exe" main.py --mode alert 2>&1 | Out-String
    "[$ts] $($out.Trim())" | Out-File -FilePath "logs\alert_scanner.log" -Append -Encoding utf8
} catch {
    "[$ts] ERROR: $($_.Exception.Message)" | Out-File -FilePath "logs\alert_scanner.log" -Append -Encoding utf8
}
