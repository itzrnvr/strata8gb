# Stops one round script of this toolset by name, with the engine it started, and releases the GPU lock.
# Cancelling the ssh call on the Mac does not stop a script on the PC; this does. It touches nothing else: no fan,
# power or clock process, and no engine that is not strata8gb.
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\stop_round.ps1 -Pattern basin_round"
param([Parameter(Mandatory = $true)][string]$Pattern)
$mine = $PID
$ps = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -like 'powershell*' -and $_.ProcessId -ne $mine -and $_.CommandLine -like ('*' + $Pattern + '*') -and $_.CommandLine -notlike '*stop_round*'
})
foreach ($p in $ps) {
    Write-Output ('stopping ' + $p.ProcessId + ': ' + $p.CommandLine.Substring(0, [Math]::Min(110, $p.CommandLine.Length)))
    & taskkill.exe /PID $p.ProcessId /T /F 2>&1 | Out-Null
}
Get-Process strata8gb -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
if (Test-Path 'D:\strata8gb-tools\gpu.lock') { Remove-Item 'D:\strata8gb-tools\gpu.lock' -Force; Write-Output 'gpu lock released' }
Start-Sleep -Seconds 2
$left = @(Get-Process strata8gb -ErrorAction SilentlyContinue)
Write-Output ('engine processes left: ' + $left.Count)
. D:\strata8gb-tools\guard.ps1
Write-Output ('cpu ' + (Get-CpuTemp) + ' C, gpu ' + (Get-GpuTemp) + ' C')
