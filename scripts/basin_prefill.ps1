# BasinKV PREFILL speed check (issue 74 hard core). SHORT: 16K prefill, max_new 1, watchdog, cool-gated.
param([string]$Branch = 'wt/issue74-basin-prefill', [int]$RunBudgetSec = 150,
      [int]$CoolCpu = 72, [int]$CoolGpu = 72, [int]$AbortCpu = 85, [int]$AbortGpu = 80, [int]$PollSec = 3)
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
function Cool { for ($i = 0; $i -lt 90; $i++) { $t = TG; if ($t[0] -lt $CoolCpu -and $t[1] -lt $CoolGpu) { return $true }; Start-Sleep -Seconds 10 }; return $false }
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/stop' -TimeoutSec 30 | Out-Null } catch {}
taskkill /f /im strata8gb.exe 2>$null | Out-Null
git -C D:\strata8gb fetch -q origin
git -C D:\strata8gb checkout -q -f -B $Branch "origin/$Branch"
cargo build --release --manifest-path D:\strata8gb\Cargo.toml 2>&1 | Select-String 'error|Finished' | ForEach-Object { $_.Line }
if (-not (Cool)) { Write-Output ('ABORT: too hot ' + ((TG) -join '/')); exit 2 }
$start = TG
$a = @('--use-basin', '--use-df2', '--basin-index', 'sphere', '--tail-skip', '0', '--vram-reserve-mib', '96',
       '--prefill-batch', '2048', '--no-think', '--max-new', '1', '--max-context', '32768',
       '--tokens-file', 'D:\perf500k\fixtures\ids16k.txt', '--profile')
$out = 'D:\strata8gb\bpf_out.txt'; $errf = 'D:\strata8gb\bpf_err.txt'
$p = Start-Process -FilePath $exe -ArgumentList $a -RedirectStandardOutput $out -RedirectStandardError $errf -PassThru -NoNewWindow
$sw = [System.Diagnostics.Stopwatch]::StartNew(); $prevC = $start[0]; $fast = 0; $ab = ''; $minClk = 9999; $maxC = 0; $maxG = 0
while (-not $p.HasExited) {
    Start-Sleep -Seconds $PollSec; $t = TG; $sec = [int]$sw.Elapsed.TotalSeconds
    if ($t[0] -gt $maxC) { $maxC = $t[0] }; if ($t[1] -gt $maxG) { $maxG = $t[1] }; if ($t[2] -lt $minClk) { $minClk = $t[2] }
    if ($t[0] -ge $AbortCpu -or $t[1] -ge $AbortGpu) { $ab = "HOT cpu=$($t[0]) gpu=$($t[1])"; break }
    if (($t[0] - $prevC) -ge 3) { $fast++ } else { $fast = 0 }
    if ($fast -ge 2) { $ab = "FAST-RISE"; break }
    $prevC = $t[0]
    if ($sec -ge $RunBudgetSec) { $ab = "BUDGET"; break }
}
if ($ab) { if (-not $p.HasExited) { $p.Kill() }; Write-Output ("ABORT 16K: $ab maxcpu=$maxC maxgpu=$maxG minclk=$minClk"); }
else {
    $p.WaitForExit(); $txt = (Get-Content $out -Raw) + "`n" + (Get-Content $errf -Raw)
    $pf = '?'; $kv = '?'; $slots = '?'
    if ($txt -match 'prefill=([\d.]+)ms') { $pf = $Matches[1] }
    if ($txt -match 'KV=q8_0 \(([\d.]+) MiB VRAM') { $kv = $Matches[1] }
    if ($txt -match 'MoE GPU=(\d+)/') { $slots = $Matches[1] }
    $th = if ($minClk -lt 1300) { " THROTTLED(minclk=$minClk)" } else { '' }
    Write-Output ("16K basin PREFILL=${pf}ms KV=${kv}MiB slots=$slots | cpu $($start[0])->$maxC gpu $($start[1])->$maxG minclk=$minClk$th")
}
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/start' -TimeoutSec 90 | Out-Null } catch {}
Write-Output 'BPF DONE'