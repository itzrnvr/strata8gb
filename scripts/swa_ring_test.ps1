# Ring overflow test for the sliding-window layers (found 4 Dec 2026).
# The same 2K prompt, greedy, 64 new tokens, prefill batch 512 against 2048. On a correct engine the two texts
# match up to rounding. With the ring bug the 2048 run reads overwritten keys and its text comes out different.
# Short runs, light thermal watchdog. Merges and changes nothing.
param([int]$CoolCpu = 75, [int]$CoolGpu = 72, [int]$AbortCpu = 85, [int]$AbortGpu = 80, [int]$BudgetSec = 200)
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
$ErrorActionPreference = 'SilentlyContinue'
function L([string]$s) {
    $s = '' + $s
    if ($s.Length -gt 400) { $s = $s.Substring(0, 400) }
    '|' + $s
}
function TG {
    $c = 999
    $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
    if ($s) { $c = [int][math]::Round($s.CookedValue - 273.15) }
    $g = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
    return @($c, $g)
}
git -C D:\strata8gb fetch -q origin
git -C D:\strata8gb checkout -q -f -B master origin/master
cargo build --release --manifest-path D:\strata8gb\Cargo.toml 2>&1 | Select-String 'error|Finished' | ForEach-Object { L ('build: ' + $_.Line) }
if (-not (Test-Path $exe)) { L 'ABORT: no engine exe'; exit 2 }
L ('engine built from ' + (git -C D:\strata8gb log --oneline -n 1))
foreach ($pb in 512, 2048) {
    $t0 = TG
    for ($i = 0; $i -lt 60; $i++) {
        if ($t0[0] -lt $CoolCpu -and $t0[1] -lt $CoolGpu) { break }
        Start-Sleep -Seconds 10
        $t0 = TG
    }
    if ($t0[0] -ge $CoolCpu -or $t0[1] -ge $CoolGpu) { L ("SKIP batch $pb : still hot " + ($t0 -join '/')); continue }
    $a = @('--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96', '--tail-skip', '0',
           '--no-think', '--max-new', '64', '--max-context', '4096', '--prefill-batch', "$pb",
           '--tokens-file', 'D:\perf500k\fixtures\ids-smoke2k.txt')
    $o = "D:\strata8gb\swa_$pb.txt"
    $p = Start-Process -FilePath $exe -ArgumentList $a -RedirectStandardOutput $o -RedirectStandardError "$o.err" -PassThru -NoNewWindow
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $why = ''
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 3
        $t = TG
        if ($t[0] -ge $AbortCpu -or $t[1] -ge $AbortGpu) { $why = "HOT cpu=$($t[0]) gpu=$($t[1])"; break }
        if ($sw.Elapsed.TotalSeconds -gt $BudgetSec) { $why = "BUDGET $BudgetSec s"; break }
    }
    if ($why) {
        if (-not $p.HasExited) { $p.Kill() }
        L ("batch $pb ABORT: $why")
        continue
    }
    $txt = (Get-Content $o -Raw) + "`n" + (Get-Content "$o.err" -Raw)
    $line = ''
    if ($txt -match 'prompt=\d+ \(reused=\d+\) prefill=[\d.]+ms \| gen=\d+ decode=[\d.]+ms \([\d.]+ tok/s\)[^\r\n]*') { $line = $Matches[0] }
    L ("batch $pb :: " + $line)
    $tl = @(Get-Content $o | Where-Object { $_ -notmatch '^\s' -and $_ -notmatch '^\[' -and $_ -notmatch 'prompt=' -and $_.Trim() -ne '' })
    $joined = ($tl -join ' ')
    $w = @([regex]::Matches($joined.ToLower(), '[a-z0-9]+') | ForEach-Object { $_.Value })
    $distinct = @($w | Sort-Object -Unique).Count
    $q = @{}
    for ($i = 0; $i + 3 -lt $w.Count; $i++) { $q[($w[$i..($i + 3)] -join ' ')] = 1 }
    L ("batch $pb :: text lines " + $tl.Count + " :: words " + $w.Count + ", distinct " + $distinct + " :: 4-word phrases " + [Math]::Max(0, $w.Count - 3) + ", distinct " + $q.Count + " :: temp now " + ((TG) -join '/'))
    $tl | Select-Object -First 3 | ForEach-Object { L ("  text: " + $_) }
}
L 'SWA RING TEST DONE'
