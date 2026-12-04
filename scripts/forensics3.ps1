# Read-only forensics, third pass: debugger output, fan controller state, GPU users. Changes nothing.
$ErrorActionPreference = 'SilentlyContinue'
function L([string]$s) {
    $s = '' + $s
    if ($s.Length -gt 300) { $s = $s.Substring(0, 300) }
    '|' + $s
}
L ('NOW ' + (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))
L '=== CDB OUTPUT FILE ==='
$o = Get-Content 'D:\strata8gb-tools\cdb_out.txt'
L ('lines: ' + @($o).Count)
$o | Select-Object -First 45 | ForEach-Object { L $_ }
L '...'
$o | Select-Object -Last 45 | ForEach-Object { L $_ }
L '=== CDB ERR ==='
Get-Content 'D:\strata8gb-tools\cdb_err.txt' | Select-Object -First 10 | ForEach-Object { L $_ }
L '=== FAN CONTROLLER STATE ==='
foreach ($t in 'oc_fanctl', 'oc_fan_keeper', 'OmenSteward', 'OmenStewardKeepAlive') {
    $i = Get-ScheduledTaskInfo -TaskName $t
    $k = Get-ScheduledTask -TaskName $t
    $tr = ($k.Triggers | ForEach-Object { $_.CimClass.CimClassName }) -join ','
    L ($t + ' state ' + $k.State + ' last run ' + $i.LastRunTime + ' result ' + $i.LastTaskResult + ' next ' + $i.NextRunTime + ' triggers ' + $tr)
}
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'fanctl|fan-keeper|OmenMon|steward|vib_watchdog' } | ForEach-Object { L ($_.ProcessId.ToString() + ' ' + $_.Name + ' :: ' + $_.CommandLine) }
L '=== FAN CONFIG, first lines ==='
Get-Content 'D:\fanctl\config.json' | Select-Object -First 8 | ForEach-Object { L $_ }
L ('fan log last write: ' + (Get-Item 'D:\fanctl\fanctl.log').LastWriteTime)
L '=== GPU USERS NOW ==='
(& nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader 2>&1 | ForEach-Object { '' + $_ }) | ForEach-Object { L $_ }
(& nvidia-smi --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw,utilization.gpu --format=csv,noheader 2>&1 | ForEach-Object { '' + $_ }) | ForEach-Object { L $_ }
Get-Process strata8gb, cargo, ncu -ErrorAction SilentlyContinue | ForEach-Object { L ($_.Name + ' pid ' + $_.Id) }
L ('strata8gb.exe running: ' + [bool](Get-Process strata8gb -ErrorAction SilentlyContinue))
L '=== END ==='
