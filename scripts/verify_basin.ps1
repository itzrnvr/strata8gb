# BasinKV bounded-branch verification: self-test-cuda + decode flatness 32K vs 64K. ONE-FAN SAFE.
# Continuous in-run thermal watchdog (abort CPU85/GPU78 or fast rise), clock-throttle log, short decode.
param([string]$Branch = 'wt/issue74-basinkv-1m', [int]$MaxNew = 64, [int]$RunBudgetSec = 200,
      [int]$CoolCpu = 68, [int]$CoolGpu = 60, [int]$AbortCpu = 85, [int]$AbortGpu = 78, [int]$PollSec = 4)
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
taskkill /f /im strata8gb.exe 2>$null | Out-Null
git -C D:\strata8gb fetch -q origin
git -C D:\strata8gb checkout -q -f -B $Branch "origin/$Branch"
cargo build --release --manifest-path D:\strata8gb\Cargo.toml 2>&1 | Select-String 'error|Finished' | ForEach-Object { $_.Line }
if (-not (Cool)) { Write-Output ('ABORT: too hot to start ' + ((TG) -join '/')); exit 2 }
$st = & $exe --self-test-cuda 2>&1 | ForEach-Object { "$_" }
$stpass = ($st | Select-String 'ALL CUDA SELF-TESTS PASSED').Count
$stline = ($st | Select-String 'SELF-TESTS:|basin|Basin|FAILED|panicked' | ForEach-Object { $_.Line }) -join ' | '
Write-Output ('SELFTEST pass=' + $stpass + ' :: ' + $stline)
$fx64 = 'D:\perf500k\fixtures\ids64k.txt'
if (-not (Test-Path $fx64)) { $c32 = Get-Content 'D:\perf500k\fixtures\ids32k.txt' -Raw; Set-Content $fx64 ($c32 + "`n" + $c32) -NoNewline }
$runs = @(
    @{ name = '32K'; ctx = 65536; fx = 'D:\perf500k\fixtures\ids32k.txt' },
    @{ name = '64K'; ctx = 73728; fx = $fx64 }
)
foreach ($r in $runs) {
    if (-not (Cool)) { Write-Output ('SKIP ' + $r.name + ': still hot ' + ((TG) -join '/')); continue }
    $start = TG
    $a = @('--use-basin', '--use-df2', '--basin-index', 'sphere', '--tail-skip', '0',
           '--vram-reserve-mib', '96', '--prefill-batch', '2048', '--no-think',
           '--max-new', $MaxNew, '--max-context', $r.ctx, '--tokens-file', $r.fx, '--profile')
    $out = 'D:\strata8gb\vb_' + $r.name + '.txt'
    $errf = 'D:\strata8gb\vb_err_' + $r.name + '.txt'
    $p = Start-Process -FilePath $exe -ArgumentList $a -RedirectStandardOutput $out -RedirectStandardError $errf -PassThru -NoNewWindow
    $sw = [System.Diagnostics.Stopwatch]::StartNew(); $prevC = $start[0]; $fast = 0; $ab = ''; $minClk = 9999; $maxC = 0; $maxG = 0
    while (-not $p.HasExited) {
        Start-Sleep -Seconds $PollSec; $t = TG; $sec = [int]$sw.Elapsed.TotalSeconds
        if ($t[0] -gt $maxC) { $maxC = $t[0] }; if ($t[1] -gt $maxG) { $maxG = $t[1] }; if ($t[2] -lt $minClk) { $minClk = $t[2] }
        if ($t[0] -ge $AbortCpu -or $t[1] -ge $AbortGpu) { $ab = "HOT cpu=$($t[0]) gpu=$($t[1])"; break }
        if (($t[0] - $prevC) -ge 3) { $fast++ } else { $fast = 0 }
        if ($fast -ge 2) { $ab = "FAST-RISE cpu=$($t[0])"; break }
        $prevC = $t[0]
        if ($sec -ge $RunBudgetSec) { $ab = "BUDGET"; break }
    }
    if ($ab) { if (-not $p.HasExited) { $p.Kill() }; Write-Output ('ABORT ' + $r.name + ': ' + $ab + " maxcpu=$maxC maxgpu=$maxG minclk=$minClk"); continue }
    $p.WaitForExit(); $txt = (Get-Content $out -Raw) + "`n" + (Get-Content $errf -Raw)
    $tok = '?'; $pf = '?'; $kv = '?'; $slots = '?'
    if ($txt -match '\(([\d.]+) tok/s\)') { $tok = $Matches[1] }
    if ($txt -match 'prefill=([\d.]+)ms') { $pf = $Matches[1] }
    if ($txt -match 'KV=q8_0 \(([\d.]+) MiB VRAM') { $kv = $Matches[1] }
    if ($txt -match 'MoE GPU=(\d+)/') { $slots = $Matches[1] }
    $th = if ($minClk -lt 1300) { " THROTTLED(minclk=$minClk)" } else { '' }
    Write-Output ($r.name + " basin: decode=$tok tok/s prefill=${pf}ms KV=${kv}MiB slots=$slots | cpu $($start[0])->$maxC gpu $($start[1])->$maxG minclk=$minClk$th")
}
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/start' -TimeoutSec 90 | Out-Null } catch {}
Write-Output 'VERIFY BASIN DONE'