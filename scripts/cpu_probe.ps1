# How much CPU the engine itself uses during a prefill, store by store (4 Dec 2026).  Issue 74 and the thermal bound.
# Starts the engine directly (stdout and stderr in files) and samples once a second: the engine process's own
# processor time (cores used = delta seconds a second), the whole PC's processor time, the CPU and GPU temperatures.
# The same stops as guard.ps1 (charger, CPU 87 C / GPU 82 C, a 120 s budget). The GPU lock is taken.
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\cpu_probe.ps1 -Branch master [-Store zha|basin]"
param(
    [string]$Branch = 'master',
    [ValidateSet('zha', 'basin')][string]$Store = 'zha',
    [string]$Fixture = 'D:\perf500k\fixtures\ids16k.txt',
    [string]$MaxContext = '32768',
    [string]$Owner = 'agent-minmax',
    [int]$Threads = 0
)
$ErrorActionPreference = 'Continue'
. D:\strata8gb-tools\bus.ps1
. D:\strata8gb-tools\guard.ps1
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$lock = 'D:\strata8gb-tools\gpu.lock'
$dir = 'D:\strata8gb\round'
$null = New-Item -ItemType Directory -Force -Path $dir
if (Test-Path $lock) { Write-Output 'RESULT: GPU lock held, not running'; exit 1 }
$fs = [System.IO.File]::Open($lock, 'CreateNew', 'Write', 'None'); $w = New-Object System.IO.StreamWriter($fs)
$w.Write((@{ owner = $Owner; at = (Get-Date).ToString('o'); branch = $Branch } | ConvertTo-Json)); $w.Close()
Emit-Event 'round-start' $Owner ($Branch + " (cpu probe, $Store)")
try {
    git -C D:\strata8gb fetch -q origin
    git -C D:\strata8gb checkout -q -f -B $Branch "origin/$Branch"
    if (-not (Wait-Cool -To 72 -CpuTo 73 -TimeoutSec 600)) { Write-Output 'NOT RUN: still hot'; exit 1 }
    if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 600)) { Write-Output 'NOT RUN: power source changes keep coming'; exit 1 }
    $storeArgs = if ($Store -eq 'basin') { @('--use-basin', '--basin-index', 'sphere') } else { @('--use-zha', '--zha-pool', '320') }
    $extra = @()
    if ($Threads -gt 0) { $extra = @('--threads', "$Threads") }
    $a = $storeArgs + @('--use-df2', '--tail-skip', '0', '--vram-reserve-mib', '96', '--prefill-batch', '2048', '--no-think',
         '--max-new', '1', '--max-context', $MaxContext, '--tokens-file', $Fixture) + $extra
    $p = Start-Process -FilePath $exe -ArgumentList (($a | ForEach-Object { ConvertTo-Arg $_ }) -join ' ') -RedirectStandardOutput "$dir\probe.txt" -RedirectStandardError "$dir\probe.err" -PassThru -NoNewWindow
    $null = $p.Handle
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $pc = Get-Counter '\Processor(_Total)\% Processor Time'
    $pcK = Get-Counter '\Processor Information(_Total)\% DPC Time'
    $lastP = [TimeSpan]::Zero
    if (-not $p.HasExited) { $lastP = $p.TotalProcessorTime }
    $lastT = 0.0
    $peak = 0
    Write-Output ("second  engine-cores  pc-cpu%  dpc%  cpuC  gpuC   (" + $Store + ', ' + (Split-Path $Fixture -Leaf) + ' ' + ($extra -join ' ') + ')')
    while (-not $p.HasExited -and $sw.Elapsed.TotalSeconds -lt 120) {
        Start-Sleep -Seconds 1
        if (-not (Test-AcOnline)) { Write-Output 'CHARGER: AC gone, stopping'; break }
        $c = Get-CpuTemp; $g = Get-GpuTemp
        if ($c -ge 87 -or $g -ge 82) { Write-Output ("HOT: cpu $c gpu $g, stopping"); break }
        if ($c -gt $peak) { $peak = $c }
        $pc = Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction SilentlyContinue
        $pcK = Get-Counter '\Processor Information(_Total)\% DPC Time' -ErrorAction SilentlyContinue
        $now = if ($p.HasExited) { $lastP } else { $p.TotalProcessorTime }
        $t = $sw.Elapsed.TotalSeconds
        $cores = if ($t - $lastT -gt 0) { ($now - $lastP).TotalSeconds / ($t - $lastT) } else { 0 }
        $lastP = $now; $lastT = $t
        $sys = 0; $dpc = 0
        try { $sys = [int]$pc.CounterSamples[0].CookedValue; $dpc = [int]$pcK.CounterSamples[0].CookedValue } catch {}
        Write-Output ('{0,6}  {1,12:N2}  {2,6}  {3,4}  {4,4}  {5,4}' -f [int]$t, $cores, $sys, $dpc, $c, $g)
    }
    if (-not $p.HasExited) { & taskkill.exe /PID $p.Id /T /F 2>&1 | Out-Null }
    $e = Get-Content "$dir\probe.err" -Raw -ErrorAction SilentlyContinue
    $pf = '?'; if ($e -match 'prefill=([\d.]+)ms') { $pf = $Matches[1] }
    Write-Output ("prefill $pf ms, peak cpu $peak C (" + $Store + ')')
} finally {
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
    Emit-Event 'round-end' $Owner ($Branch + " cpu probe $Store")
}
