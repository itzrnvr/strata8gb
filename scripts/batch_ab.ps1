# Prefill batch size against speed, on one binary and one prompt. Issue #79 round, 4 Dec 2026.
#
# The prefill scratch is sized by --prefill-batch, so a larger batch leaves fewer expert slots for decode: master
# showed 1,129 slots at 512 and 954 at 2,048 for the same model. A larger batch also prefillises a prompt in fewer,
# fuller visits. This measures both sides on one binary: for each batch size, one cold run of the prompt with a
# 256-token greedy decode, and the prefill time, the decode rate, the slot count, the temperatures and the GPU clock.
# One cold run is the number (no repeats); timings here are without STRATA8GB_PF_HASH.
#
# Every engine run goes through guard.ps1 (charger, CPU 85 C / GPU 80 C, a budget). The GPU lock is taken.
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\batch_ab.ps1 -Branch wt/issue79-ring-tiles"
param(
    [string]$Branch = 'wt/issue79-ring-tiles',
    [int[]]$Batches = @(256, 512, 1024, 2048),
    [int]$Tokens = 256,
    [string]$Fixture = 'D:\perf500k\fixtures\ids-smoke2k.txt',
    [string]$MaxContext = '4096',
    [string]$Owner = 'agent-minmax',
    [int]$LockMinutes = 25,
    [switch]$NoBuild
)
$ErrorActionPreference = 'Continue'
. D:\strata8gb-tools\bus.ps1
. D:\strata8gb-tools\guard.ps1
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$lock = 'D:\strata8gb-tools\gpu.lock'
$pri = 'D:\strata8gb-tools\gpu.priority'
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
$dir = 'D:\strata8gb\round'
$null = New-Item -ItemType Directory -Force -Path $dir

function Say([string]$s) {
    $s = '' + $s
    if ($s.Length -gt 600) { $s = $s.Substring(0, 600) }
    Write-Output ('| ' + $s)
}
function Take-Lock {
    for ($i = 0; $i -lt 90; $i++) {
        try {
            $fs = [System.IO.File]::Open($lock, 'CreateNew', 'Write', 'None')
            $w = New-Object System.IO.StreamWriter($fs)
            $w.Write((@{ owner = $Owner; at = (Get-Date).ToString('o'); branch = $Branch } | ConvertTo-Json))
            $w.Close()
            return $true
        } catch {
            $stale = $false
            try {
                $j = Get-Content $lock -Raw | ConvertFrom-Json
                $age = ((Get-Date) - [datetime]$j.at).TotalMinutes
                if ($age -ge $LockMinutes) { $stale = $true }
                else { Say ("gpu lock held by " + $j.owner + " (" + $j.branch + "), " + [int]$age + " min old; waiting") }
            } catch { $stale = $true }
            if ($stale) { Remove-Item $lock -Force -ErrorAction SilentlyContinue; continue }
            Start-Sleep -Seconds 10
        }
    }
    return $false
}
function Premium-Holder {
    if (Test-Path $pri) {
        try { $j = Get-Content $pri -Raw | ConvertFrom-Json; if ($j.owner -ne $Owner) { return $j.owner } } catch {}
    }
    return $null
}
function Done([int]$code) {
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
    exit $code
}

$h0 = Premium-Holder
if ($h0) { Say "POSTPONED: premium GPU hold by $h0."; exit 1 }
if (-not (Take-Lock)) { Say 'RESULT: GPU LOCK TIMEOUT (another agent is running)'; exit 1 }
Emit-Event 'round-start' $Owner ($Branch + ' (batch A/B)')
Say ("=== BATCH A/B " + $Branch + "  owner=" + $Owner + "  " + (Get-Date -Format 'HH:mm:ss') + " ===")

if (-not $NoBuild) {
    git -C D:\strata8gb fetch -q origin
    if ($LASTEXITCODE -ne 0) { Say 'GIT FETCH FAILED'; Done 1 }
    git -C D:\strata8gb checkout -q -f -B $Branch "origin/$Branch"
    if ($LASTEXITCODE -ne 0) { Say ("GIT CHECKOUT FAILED (" + $Branch + ")"); Done 1 }
    $b = Start-Guarded -FilePath 'cargo.exe' -ArgumentList @('build', '--release', '--manifest-path', 'D:\strata8gb\Cargo.toml') -StdOut "$dir\build.out" -StdErr "$dir\build.err" -BudgetSec 900
    Get-Content "$dir\build.out", "$dir\build.err" -ErrorAction SilentlyContinue | Select-String 'error|warning: unused|Finished' | Select-Object -First 12 | ForEach-Object { Say ("build: " + $_.Line) }
    $buildOk = ($b.why -eq '' -and $b.code -eq 0 -and (Test-Path $exe))
    Say ("build: " + $(if ($buildOk) { 'done, exit 0' } else { 'FAILED, exit ' + $b.code + ' ' + $b.why }) + "  " + $b.seconds + " s")
    if (-not $buildOk) { Say 'RESULT: BUILD FAILED'; Done 1 }
}
Say ("commit: " + (git -C D:\strata8gb log --oneline -n 1) + "   exe built " + (Get-Item $exe).LastWriteTime.ToString('HH:mm:ss'))

$bad = 0
$rows = @()
foreach ($pb in $Batches) {
    $h = Premium-Holder
    if ($h) { Say "PREEMPTED by premium hold ($h)"; Done 1 }
    if (-not (Wait-Cool -To 72 -CpuTo 75 -TimeoutSec 900)) { Say ("b$pb :: NOT RUN: still hot (cpu $(Get-CpuTemp) C, gpu $(Get-GpuTemp) C)"); $bad++; continue }
    if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { Say "b$pb :: NOT RUN: power source changes keep coming"; $bad++; continue }
    $tag = "ab-b$pb"
    $a = @('--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96', '--tail-skip', '0', '--no-think', '--temp', '0',
           '--max-new', "$Tokens", '--max-context', $MaxContext, '--prefill-batch', "$pb", '--tokens-file', $Fixture, '--profile')
    $r = Start-Guarded -FilePath $exe -ArgumentList $a -StdOut "$dir\$tag.txt" -StdErr "$dir\$tag.err" -BudgetSec 120
    $err = Get-Content "$dir\$tag.err" -Raw -ErrorAction SilentlyContinue
    $pf = '?'; $tok = '?'; $slots = '?'; $tiled = 'no'
    if ($err -match 'prefill=([\d.]+)ms') { $pf = $Matches[1] }
    if ($err -match '\(([\d.]+) tok/s\)') { $tok = $Matches[1] }
    if ($err -match 'MoE GPU=(\d+)/') { $slots = $Matches[1] }
    if ($err -match 'stored in tiles just before they are attended') { $tiled = 'yes' }
    $clk = (nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | Select-Object -First 1).Trim()
    Say ("b$pb :: prefill $pf ms, decode $tok tok/s over $Tokens tokens, GPU experts $slots, tiled path $tiled :: " + $r.seconds + " s, peak cpu " + $r.peak_cpu + " C, gpu " + $r.peak_gpu + " C, ac drops " + $r.ac_drops + $(if ($r.why -ne '') { ' STOPPED: ' + $r.why } else { '' }))
    if ($r.why -ne '' -or $pf -eq '?' -or $tok -eq '?') { $bad++ }
    $rows += [pscustomobject]@{ batch = $pb; prefill_ms = $pf; decode_toks = $tok; slots = $slots; peak_gpu = $r.peak_gpu }
}
$rows | Format-Table -AutoSize | Out-String -Width 200 | ForEach-Object { $_.Trim() } | ForEach-Object { Say $_ }
Say ("=== END " + $Branch + "  cpu " + (Get-CpuTemp) + " C, gpu " + (Get-GpuTemp) + " C ===")
if ($bad -gt 0) { Emit-Event 'round-end' $Owner ($Branch + " batch A/B: $bad problem(s)"); Say ("RESULT: " + $bad + ' problem(s)'); Done 1 }
Emit-Event 'round-end' $Owner ($Branch + ' batch A/B OK')
Say 'RESULT: batch A/B complete'
Done 0
