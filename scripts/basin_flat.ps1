# BasinKV decode-flatness crux test (issue 74 A1) — ONE-FAN SAFE.
# Continuous in-run thermal watchdog: kills the engine the instant CPU/GPU crosses a safe margin or climbs too
# fast (hard power cut risk). Logs clock to flag throttling. Short decode. Cools low before each run.
param([int]$MaxNew = 64, [int]$RunBudgetSec = 240, [int]$CoolCpu = 68, [int]$CoolGpu = 60,
      [int]$AbortCpu = 85, [int]$AbortGpu = 78, [int]$PollSec = 4)
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
function TG {
    $c = 999
    try {
        $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
        if ($s) { $c = [int][math]::Round($s.CookedValue - 273.15) }
    } catch {}
    $g = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
    $clk = [int](nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits)
    return @($c, $g, $clk)
}
function Cool {
    for ($i = 0; $i -lt 120; $i++) {
        $t = TG
        if ($t[0] -lt $CoolCpu -and $t[1] -lt $CoolGpu) { return $true }
        Start-Sleep -Seconds 10
    }
    return $false
}
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/stop' -TimeoutSec 30 | Out-Null } catch {}
$runs = @(
    @{ name = '32K';  ctx = 65536;  fx = 'D:\perf500k\fixtures\ids32k.txt' },
    @{ name = '128K'; ctx = 139264; fx = 'D:\perf500k\fixtures\ids128k-diverse.txt' }
)
foreach ($r in $runs) {
    if (-not (Cool)) { Write-Output ("SKIP " + $r.name + ": still hot " + ((TG) -join '/')); continue }
    $start = TG
    $a = @('--use-basin', '--use-df2', '--basin-index', 'sphere', '--tail-skip', '0',
           '--vram-reserve-mib', '96', '--prefill-batch', '2048', '--no-think',
           '--max-new', $MaxNew, '--max-context', $r.ctx, '--tokens-file', $r.fx, '--profile')
    $out = 'D:\strata8gb\basinflat_' + $r.name + '.txt'
    $trace = 'D:\strata8gb\basinflat_trace_' + $r.name + '.csv'
    'sec,cpu,gpu,clk' | Set-Content $trace
    $p = Start-Process -FilePath $exe -ArgumentList $a -RedirectStandardOutput $out -RedirectStandardError 'D:\strata8gb\basinflat_err.txt' -PassThru -NoNewWindow
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $prevC = $start[0]; $fastRise = 0; $aborted = ''; $minClk = 9999; $maxC = 0; $maxG = 0
    while (-not $p.HasExited) {
        Start-Sleep -Seconds $PollSec
        $t = TG
        $sec = [int]$sw.Elapsed.TotalSeconds
        Add-Content $trace ("$sec," + $t[0] + "," + $t[1] + "," + $t[2])
        if ($t[0] -gt $maxC) { $maxC = $t[0] }
        if ($t[1] -gt $maxG) { $maxG = $t[1] }
        if ($t[2] -lt $minClk) { $minClk = $t[2] }
        if ($t[0] -ge $AbortCpu -or $t[1] -ge $AbortGpu) { $aborted = "HOT cpu=$($t[0]) gpu=$($t[1])"; break }
        if (($t[0] - $prevC) -ge 3) { $fastRise++ } else { $fastRise = 0 }
        if ($fastRise -ge 2) { $aborted = "FAST-RISE cpu=$($t[0])"; break }
        $prevC = $t[0]
        if ($sec -ge $RunBudgetSec) { $aborted = "BUDGET ${RunBudgetSec}s"; break }
    }
    if ($aborted) { if (-not $p.HasExited) { $p.Kill() }; Write-Output ("ABORT " + $r.name + ": " + $aborted + " (max cpu $maxC gpu $maxG, min clk $minClk)"); continue }
    $p.WaitForExit()
    $txt = Get-Content $out -Raw
    $tok = '?'; $kv = '?'; $slots = '?'; $pf = '?'
    if ($txt -match '\(([\d.]+) tok/s\)') { $tok = $Matches[1] }
    if ($txt -match 'prefill=([\d.]+)ms') { $pf = $Matches[1] }
    if ($txt -match 'KV=q8_0 \(([\d.]+) MiB VRAM') { $kv = $Matches[1] }
    if ($txt -match 'MoE GPU=(\d+)/') { $slots = $Matches[1] }
    $throttle = if ($minClk -lt 1300) { " THROTTLED(minclk=$minClk)" } else { "" }
    Write-Output ($r.name + " basin-sphere: decode=" + $tok + " tok/s prefill=" + $pf + "ms KV_VRAM=" + $kv + "MiB slots=" + $slots + " | cpu " + $start[0] + "->" + $maxC + " gpu " + $start[1] + "->" + $maxG + " minclk=" + $minClk + $throttle)
}
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/start' -TimeoutSec 90 | Out-Null } catch {}
Write-Output 'BASIN FLATNESS DONE'