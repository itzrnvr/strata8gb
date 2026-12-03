# Read-only heat diagnosis: why is the PC not cooling at idle? One fan down. NO changes to fans/power.
$total = [int](Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction SilentlyContinue).CounterSamples.CookedValue
Write-Output ("TOTAL CPU %: " + $total)
Write-Output "--- top CPU processes (current %) ---"
try {
    $p = (Get-Counter '\Process(*)\% Processor Time' -ErrorAction Stop).CounterSamples |
        Where-Object { $_.InstanceName -ne '_total' -and $_.InstanceName -ne 'idle' -and $_.CookedValue -gt 1 } |
        Sort-Object CookedValue -Descending | Select-Object -First 8
    foreach ($s in $p) { Write-Output ("  " + $s.InstanceName + " : " + [int]$s.CookedValue + "%") }
} catch { Write-Output ("  counter err: " + $_.Exception.Message) }
Write-Output "--- fan steward / watchdog processes ---"
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*vib_watchdog*' -or $_.CommandLine -like '*watchdog*' -or $_.CommandLine -like '*steward*' -or $_.CommandLine -like '*OmenMon*' } |
    ForEach-Object { Write-Output ("  pid " + $_.ProcessId + " : " + ($_.CommandLine.Substring(0, [Math]::Min(90, $_.CommandLine.Length)))) }
Write-Output "--- right-fan parked flag ---"
if (Test-Path 'D:\FanControl\right_fan_parked.flag') { Get-Content 'D:\FanControl\right_fan_parked.flag' | ForEach-Object { Write-Output ("  " + $_) } } else { Write-Output "  no flag" }
Write-Output "--- GPU ---"
nvidia-smi --query-gpu=temperature.gpu,fan.speed,clocks.sm,power.draw,utilization.gpu --format=csv,noheader
Write-Output "--- CPU thermal zone ---"
try {
    (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
        ForEach-Object { Write-Output ("  " + $_.InstanceName + " : " + [int]($_.CookedValue - 273.15) + " C") }
} catch {}