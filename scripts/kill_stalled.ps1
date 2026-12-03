# Kill stalled basin_flat / test scripts and builds; report thermal state. One-fan safety.
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*basin_flat*' -or $_.CommandLine -like '*test_round*' } |
    ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }
Get-Process cargo, rustc, link -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
$n = (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*basin_flat*' }).Count
Write-Output ("basin_flat remaining: " + $n)
$c = 999
try {
    $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
        Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
    if ($s) { $c = [int][math]::Round($s.CookedValue - 273.15) }
} catch {}
$g = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
Write-Output ("cpu $c C, gpu $g C")