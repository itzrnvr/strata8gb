# BasinKV prefill and decode on one binary, in the branch's three prefill modes (issue #74, PR 77). 4 Dec 2026.
#
# STRATA8GB_BASIN_PF on wt/issue74-basin-prefill: 1 = 64-row tiles, the classic scorer and attention, the promote
# in-stream (the default); 2 = the tiles on the classic kernels, the promote as master did it (must equal 1 bit for
# bit); 0 = master's 8-row loop.  One cold run a point, each through guard.ps1 with a 120 s budget:
#   - the 16K prompt in all three modes: prefill time, and the greedy text of 1 against 2
#   - the 32K prompt in all three modes: prefill time and 64 decode tokens
#   - -Long: the 64K prompt in mode 1, the next rung of the ladder, if it fits the budget
# Master before the branch (4 Dec, batch 2048, thermally throttled): 32K prefill 61.1 s, 64K 131.8 s, decode 38.8 tok/s.
# The switch's own line from the engine's stderr is printed with every run, so a mode that silently did not apply shows.
#
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\basin_round.ps1 -Branch wt/issue74-basin-prefill [-Long] [-NoBuild]"
param(
    [string]$Branch = 'wt/issue74-basin-prefill',
    [switch]$Long,
    [switch]$NoBuild,
    [string[]]$Fixtures = @('16K', '32K'),
    [switch]$List,
    [string]$Modes = '',
    [int]$Tokens = 64,
    [string]$Owner = 'agent-minmax',
    [int]$LockMinutes = 25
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
function Get-TextHash([string]$s) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $h = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($s))
    return (($h | ForEach-Object { $_.ToString('x2') }) -join '')
}
function Get-Text([string]$tag) {
    $tl = @(Get-Content "$dir\$tag.txt" -ErrorAction SilentlyContinue | Where-Object { $_ -notmatch '^\s' -and $_ -notmatch '^\[' -and $_ -notmatch 'prompt=' -and $_.Trim() -ne '' })
    return ((($tl -join ' ') -replace '\s+', ' ').Trim())
}

$h0 = Premium-Holder
if ($h0) { Say "POSTPONED: premium GPU hold by $h0."; exit 1 }
if (-not (Take-Lock)) { Say 'RESULT: GPU LOCK TIMEOUT (another agent is running)'; exit 1 }
Emit-Event 'round-start' $Owner ($Branch + ' (basin round)')
Say ("=== BASIN ROUND " + $Branch + "  owner=" + $Owner + "  " + (Get-Date -Format 'HH:mm:ss') + " ===")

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

$fx64 = 'D:\perf500k\fixtures\ids64k.txt'
if ($Long -and -not (Test-Path $fx64)) {
    $c32 = Get-Content 'D:\perf500k\fixtures\ids32k.txt' -Raw
    Set-Content $fx64 ($c32 + "`n" + $c32) -NoNewline
}
# powershell -File hands "16K,32K" over as one string
$want = @()
foreach ($f in $Fixtures) { $want += @($f.Split(',') | Where-Object { $_ -ne '' }) }
$all = @{
    '16K' = @{ name = '16K'; ctx = '32768'; fx = 'D:\perf500k\fixtures\ids16k.txt'; pf = @('1', '2', '0') }
    '32K' = @{ name = '32K'; ctx = '65536'; fx = 'D:\perf500k\fixtures\ids32k.txt'; pf = @('1', '2', '0') }
    '64K' = @{ name = '64K'; ctx = '73728'; fx = $fx64; pf = @('1') }
}
# $sched, not $fixtures: variable names ignore case in PowerShell, so $fixtures would be the [string[]] parameter
# above, and every fixture would become the text "System.Collections.Hashtable" (4 Dec 2026, a round that ran nothing)
# -Modes 1 runs the default prefill mode only; empty is every mode of the fixture.  STRATA8GB_RING_TILED in the
# environment reaches the engine unchanged (set it in cmd before this script).
# $pfWanted, not $modes: variable names ignore case in PowerShell, so $modes would be the [string] parameter above
# and `@().Split(',')` on the empty list handed back one empty word that matched no mode (4 Dec 2026, two rounds that
# ran nothing)
$pfWanted = @()
foreach ($m in $Modes.Split(',')) { if ($m.Trim() -ne '') { $pfWanted += $m.Trim() } }
$sched = @()
foreach ($f in $want) {
    if (-not $all.ContainsKey($f)) { Say ("unknown fixture " + $f); Done 1 }
    $item = $all[$f]
    if ($pfWanted.Count -gt 0) { $item = @{ name = $item.name; ctx = $item.ctx; fx = $item.fx; pf = @($item.pf | Where-Object { $pfWanted -contains $_ }) } }
    $sched += $item
}
Say ("schedule: " + (($sched | ForEach-Object { $_['name'] + ' in modes ' + ($_.pf -join '/') }) -join '; '))
if ($List) { Done 0 }

$bad = 0
$rows = @()
$hashes = @{}
foreach ($fx in $sched) {
    foreach ($pf in $fx.pf) {
        $h = Premium-Holder
        if ($h) { Say "PREEMPTED by premium hold ($h)"; Done 1 }
        $tag = 'basin-' + $fx.name + '-pf' + $pf
        if (-not (Wait-Cool -To 72 -CpuTo 73 -TimeoutSec 900)) { Say ("$tag :: NOT RUN: still hot (cpu $(Get-CpuTemp) C, gpu $(Get-GpuTemp) C)"); $bad++; continue }
        if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { Say "$tag :: NOT RUN: power source changes keep coming"; $bad++; continue }
        $env:STRATA8GB_BASIN_PF = $pf
        $a = @('--use-basin', '--use-df2', '--basin-index', 'sphere', '--tail-skip', '0', '--vram-reserve-mib', '96', '--prefill-batch', '2048',
               '--no-think', '--temp', '0', '--max-new', "$Tokens", '--max-context', $fx.ctx, '--tokens-file', $fx.fx, '--profile')
        $r = Start-Guarded -FilePath $exe -ArgumentList $a -StdOut "$dir\$tag.txt" -StdErr "$dir\$tag.err" -BudgetSec 120
        Remove-Item env:STRATA8GB_BASIN_PF -ErrorAction SilentlyContinue
        $err = Get-Content "$dir\$tag.err" -Raw -ErrorAction SilentlyContinue
        $ms = '?'; $tok = '?'; $dec = '?'; $kv = '?'; $slots = '?'; $acc = ''
        if ($err -match 'prefill=([\d.]+)ms') { $ms = [double]$Matches[1] }
        if ($err -match 'Prefill total\s*:\s*[\d.]+ ms \(([\d.]+) tok/s\)') { $tok = $Matches[1] }
        if ($err -match '\(([\d.]+) tok/s\)') { $dec = $Matches[1] }
        if ($err -match 'KV=q8_0 \(([\d.]+) MiB VRAM') { $kv = $Matches[1] }
        if ($err -match 'MoE GPU=(\d+)/') { $slots = $Matches[1] }
        if ($err -match 'dflash2=(\d+)/(\d+)') { $acc = $Matches[1] + '/' + $Matches[2] }
        $sw = @(Get-Content "$dir\$tag.err" -ErrorAction SilentlyContinue | Select-String 'BASIN_PF' | Select-Object -First 1)
        $swLine = ''
        if ($sw.Count -gt 0) { $swLine = $sw[0].Line.Trim(); if ($swLine.Length -gt 150) { $swLine = $swLine.Substring(0, 150) } }
        $text = Get-Text $tag
        $hashes[$tag] = Get-TextHash $text
        Say ("$tag :: prefill $ms ms ($tok tok/s) | decode $dec tok/s, drafts $acc | KV $kv MiB | GPU experts $slots :: " + $r.seconds + " s, peak cpu " + $r.peak_cpu + " C, gpu " + $r.peak_gpu + " C, min clock " + $r.min_clock + " MHz, ac drops " + $r.ac_drops + $(if ($r.why -ne '') { ' STOPPED: ' + $r.why } else { ' [' + $swLine + ']' }))
        Say ("$tag :: text: " + $text.Substring(0, [Math]::Min(110, $text.Length)))
        if ($r.why -ne '' -or $ms -eq '?') { $bad++ }
        $rows += [pscustomobject]@{ run = $fx.name + ' pf' + $pf; prefill_ms = $ms; prefill_toks = $tok; decode_toks = $dec; kv_mib = $kv; slots = $slots; min_clock = $r.min_clock }
    }
}
$rows | Format-Table -AutoSize | Out-String -Width 200 | ForEach-Object { $_.Trim() } | ForEach-Object { Say $_ }
foreach ($n in @('16K', '32K')) {
    $a = 'basin-' + $n + '-pf1'
    $b = 'basin-' + $n + '-pf2'
    if ($hashes.ContainsKey($a) -and $hashes.ContainsKey($b)) {
        $same = $hashes[$a] -eq $hashes[$b]
        Say ("COMPARE $n, pf 1 against pf 2 :: same text: " + $same + "  (must be the same bit for bit)")
        if (-not $same) { $bad++ }
    }
}
Say ("=== END " + $Branch + "  cpu " + (Get-CpuTemp) + " C, gpu " + (Get-GpuTemp) + " C ===")
if ($bad -gt 0) { Emit-Event 'round-end' $Owner ($Branch + " basin round: $bad problem(s)"); Say ("RESULT: " + $bad + ' problem(s): read the lines above'); Done 1 }
Emit-Event 'round-end' $Owner ($Branch + ' basin round OK')
Say 'RESULT: basin round complete'
Done 0
