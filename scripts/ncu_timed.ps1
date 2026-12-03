# Run ncu with a hard wall-clock limit, and ALWAYS undo its clock lock.
# ncu pins the GPU at its 510 MHz base clock while profiling and restores it only on a clean exit. A killed ncu
# leaves the lock behind (every later run is about 1.8x slower). nvidia-smi -rgc does not release it;
# "ncu --clock-control reset" does. This script runs that reset whenever it had to kill the profiler, and
# again at the end, so the GPU is never left locked.
# Kernels that walk host-mapped memory make ncu hang at their first launch; give this script a short -TimeoutSec.
param(
    [int]$TimeoutSec = 150,
    [string]$Out = 'D:\strata8gb\ncu_lim.csv',
    [string]$KernelRegex = 'ink_flash',
    [string]$Tokens = 'D:\perf500k\fixtures\ids-smoke2k.txt',
    [string]$MaxContext = '',
    [string]$Metrics = 'gpu__time_duration.sum',
    [int]$LaunchCount = 3000
)
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.1\ncu.bat'
$args = @('--target-processes', 'all', '-k', "regex:$KernelRegex", '--launch-count', "$LaunchCount", '--metrics', $Metrics, '--csv',
    'D:\strata8gb\target\release\strata8gb.exe', '--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96', '--tail-skip', '5',
    '--prefill-batch', '2048', '--no-think', '--max-new', '1', '--tokens-file', $Tokens)
if ($MaxContext -ne '') { $args += @('--max-context', $MaxContext) }
# cmd.exe hosts ncu.bat; killing the tree by its root pid also ends ncu.exe and the target.
$p = Start-Process -FilePath 'cmd.exe' -ArgumentList (@('/c', 'call', "`"$ncu`"") + $args) -RedirectStandardOutput $Out -RedirectStandardError "$Out.err" -PassThru -WindowStyle Hidden
$killed = $false
if (-not $p.WaitForExit($TimeoutSec * 1000)) {
    taskkill /T /F /PID $p.Id | Out-Null
    Get-Process ncu, strata8gb -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    $killed = $true
    Write-Output "KILLED after $TimeoutSec s (profiler hang)"
} else {
    Write-Output ("ncu exit " + $p.ExitCode)
}
if ($killed) {
    # The lock outlives a killed session: release it with the profiler's own undo.
    & cmd.exe /c "`"$ncu`" --clock-control reset" 2>&1 | ForEach-Object { "$_" } | Select-String 'PROF|error|Error' | ForEach-Object { $_.Line }
}
Write-Output ("gpu now: " + ((nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader) -join ' ') + "  (510 MHz under load would mean the clock is still locked)")
