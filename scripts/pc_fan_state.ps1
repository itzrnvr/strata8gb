# READ-ONLY: is the fan stack alive, and which temperature files are fresh?
# Never writes to D:\FanControl, never touches OmenMon/OmenDash/the EC.
$now = Get-Date
Write-Output ("now: " + $now.ToString('yyyy-MM-dd HH:mm:ss'))
Write-Output '--- processes (python / OmenMon / OmenDash) ---'
$procs = Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|OmenMon|OmenDash' }
if (-not $procs) { Write-Output 'NONE RUNNING' }
foreach ($p in $procs) {
    $cl = if ($p.CommandLine) { $p.CommandLine } else { '' }
    $short = $cl.Substring(0, [Math]::Min(150, $cl.Length))
    Write-Output ("{0,-7} {1,-14} {2}" -f $p.ProcessId, $p.Name, $short)
}
Write-Output '--- newest files in D:\FanControl (by last write) ---'
Get-ChildItem 'D:\FanControl' -File | Sort-Object LastWriteTime -Descending | Select-Object -First 8 |
    ForEach-Object { Write-Output ("{0}  {1,10} bytes  {2}" -f $_.LastWriteTime.ToString('MM-dd HH:mm:ss'), $_.Length, $_.Name) }
Write-Output '--- status.json ---'
try {
    $s = Get-Content 'D:\FanControl\status.json' -Raw -ErrorAction Stop | ConvertFrom-Json
    $age = ($now - (Get-Item 'D:\FanControl\status.json').LastWriteTime).TotalMinutes
    Write-Output ("temp={0} rpm1={1} rpm2={2}  FILE AGE {3:N0} minutes (a file older than 5 minutes is NOT a live reading)" -f $s.temp, $s.rpm1, $s.rpm2, $age)
} catch { Write-Output ("status.json unreadable: " + $_.Exception.Message) }
Write-Output '--- gpu ---'
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used --format=csv,noheader
