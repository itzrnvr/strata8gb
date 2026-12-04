# Issue #79 round, on the PC: the ring wrap (master) and the tile fix (the branch), in the least GPU time that shows it.
#
# With -Branch master it is the proof of the bug: the same prompt prefilled at batch 512 and at batch 2048. On master the
# 2048 run stores the whole batch into the sliding-window ring before attending it, and rows 0..1518 of each batch read
# the keys of the batch's last rows, so the two texts differ at once.
# With the fix branch it is the proof of the fix, in three runs a fixture:
#   b512        --prefill-batch 512                       (master's path, launch for launch)
#   b2048       --prefill-batch 2048                      (the rows stored and attended in tiles)
#   b2048-big   STRATA8GB_RING_TILED=0, batch 2048        (the rings sized for the batch instead: the A/B)
#   b2048 and b2048-big must be the same text bit for bit (sha256).  b512 must agree with them up to rounding.
#   --self-test-cuda runs first and its three ring lines must pass (2b in src/main.rs).
# -Long adds the 16K prompt at --max-context 32768: there ZHA's prompt passes read an 848-cell ring, the second ring.
#
# Safety: the GPU lock (CreateNew), the premium hold, the charger (no run inside 5 minutes of a power source change, a
# run is killed when AC stays away for more than 3 s), CPU 85 C / GPU 80 C stops, cool to 72 C between runs, and a
# 120 s budget a run (the owner, 4 Dec 2026: keep every GPU run under 2 minutes). Studio is not restarted: the owner
# keeps it off. No CUDA graphs anywhere.
#
# Run it as:
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\ring_round.ps1 -Branch master"
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\ring_round.ps1 -Branch wt/issue79-ring-tiles [-Long]"
param(
    [string]$Branch = 'wt/issue79-ring-tiles',
    [switch]$Long,
    [switch]$NoBuild,
    [switch]$SelfTestOnly,
    [string]$Owner = 'agent-minmax',
    [int]$LockMinutes = 25,
    [int]$Tokens = 64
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
function Get-CommonPrefix([string[]]$a, [string[]]$b) {
    $i = 0
    while ($i -lt $a.Length -and $i -lt $b.Length -and $a[$i] -ceq $b[$i]) { $i++ }
    return $i
}

$h0 = Premium-Holder
if ($h0) { Emit-Event 'round-postponed' $Owner ($Branch + " by " + $h0); Say "POSTPONED: premium GPU hold by $h0."; exit 1 }
if (-not (Take-Lock)) { Say 'RESULT: GPU LOCK TIMEOUT (another agent is running)'; exit 1 }
Emit-Event 'round-start' $Owner ($Branch + ' (issue 79 ring round)')
Say ("=== RING ROUND " + $Branch + "  owner=" + $Owner + "  " + (Get-Date -Format 'HH:mm:ss') + " ===")

git -C D:\strata8gb fetch -q origin
if ($LASTEXITCODE -ne 0) { Say 'GIT FETCH FAILED'; Done 1 }
git -C D:\strata8gb checkout -q -f -B $Branch "origin/$Branch"
if ($LASTEXITCODE -ne 0) { Say ("GIT CHECKOUT FAILED (" + $Branch + ")"); Done 1 }
Say ("commit: " + (git -C D:\strata8gb log --oneline -n 1))

if (-not $NoBuild) {
    # the build is the PC's CPU, watched like a run: charger and temperatures, a budget
    $b = Start-Guarded -FilePath 'cargo.exe' -ArgumentList @('build', '--release', '--manifest-path', 'D:\strata8gb\Cargo.toml') -StdOut "$dir\build.out" -StdErr "$dir\build.err" -BudgetSec 900
    Get-Content "$dir\build.out", "$dir\build.err" -ErrorAction SilentlyContinue | Select-String 'error|warning: unused|Finished' | Select-Object -First 12 | ForEach-Object { Say ("build: " + $_.Line) }
    $buildOk = ($b.why -eq '' -and $b.code -eq 0 -and (Test-Path $exe))
    Say ("build: " + $(if ($buildOk) { 'done, exit 0' } else { 'FAILED, exit ' + $b.code + ' ' + $b.why }) + "  " + $b.seconds + " s, peak cpu " + $b.peak_cpu + " C, gpu " + $b.peak_gpu + " C")
    if (-not $buildOk) { Say 'RESULT: BUILD FAILED'; Done 1 }
}

# one engine run: args, a tag for its files, a time budget
function Run-Engine([string]$tag, [string[]]$a, [int]$BudgetSec) {
    $h = Premium-Holder
    if ($h) { return @{ skipped = "PREEMPTED by premium hold ($h)" } }
    if (-not (Wait-Cool -To 72 -CpuTo 75 -TimeoutSec 900)) { return @{ skipped = "still hot (cpu $(Get-CpuTemp) C, gpu $(Get-GpuTemp) C)" } }
    if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { return @{ skipped = 'power source changes keep coming' } }
    $r = Start-Guarded -FilePath $exe -ArgumentList $a -StdOut "$dir\$tag.txt" -StdErr "$dir\$tag.err" -BudgetSec $BudgetSec
    return $r
}
function Get-Timing([string]$tag) {
    $e = Get-Content "$dir\$tag.err" -Raw -ErrorAction SilentlyContinue
    if ($e -match 'prompt=\d+ \(reused=\d+\) prefill=[\d.]+ms \| gen=\d+ decode=[\d.]+ms \([\d.]+ tok/s\)') { return $Matches[0] }
    return 'no timing line'
}
function Get-Text([string]$tag) {
    # what swa_ring_test.ps1 reads: stdout's lines that are not indented, not a [..] note, not the timing line
    $tl = @(Get-Content "$dir\$tag.txt" -ErrorAction SilentlyContinue | Where-Object { $_ -notmatch '^\s' -and $_ -notmatch '^\[' -and $_ -notmatch 'prompt=' -and $_.Trim() -ne '' })
    return ((($tl -join ' ') -replace '\s+', ' ').Trim())
}

# From the engine's [pfhash] lines (STRATA8GB_PF_HASH=1): per layer, the L1 norm of the MoE delta summed over the
# prompt's chunks and divided by their rows, i.e. the mean size of a value of that layer's output over the whole prompt.
# Two prefills of the same prompt at different batch sizes must agree on it up to rounding.
function Get-PfMean([string]$tag) {
    $sum = @{}
    $rsum = @{}
    foreach ($line in (Get-Content "$dir\$tag.err" -ErrorAction SilentlyContinue)) {
        if ($line -match '\[pfhash\] pos0=(\d+) L(\d+) rows=(\d+) h=[0-9a-f]+ l1=([0-9.eE+-]+)') {
            $l = [int]$Matches[2]
            $v = [double]::Parse($Matches[4], [Globalization.CultureInfo]::InvariantCulture)
            if ($sum.ContainsKey($l)) { $sum[$l] += $v; $rsum[$l] += [int]$Matches[3] } else { $sum[$l] = $v; $rsum[$l] = [int]$Matches[3] }
        }
    }
    $m = @{}
    foreach ($l in $sum.Keys) { $m[$l] = $sum[$l] / $rsum[$l] }
    return $m
}
# the largest relative difference of the per-layer means, and the layer it is on
function Get-PfGap($a, $b) {
    $worst = 0.0
    $worstL = -1
    foreach ($l in $a.Keys) {
        if ($b.ContainsKey($l) -and $b[$l] -ne 0.0) {
            $r = [Math]::Abs($a[$l] - $b[$l]) / $b[$l]
            if ($r -gt $worst) { $worst = $r; $worstL = $l }
        }
    }
    return @{ rel = $worst; layer = $worstL; layers = $a.Count }
}

if ($Branch -ne 'master') {
    Say '--- self-test-cuda (the ring lines are 2b in src/main.rs) ---'
    if (-not (Wait-Cool -To 72 -CpuTo 75 -TimeoutSec 900)) { Say 'RESULT: still hot before the self-test'; Done 1 }
    $r = Start-Guarded -FilePath $exe -ArgumentList @('--self-test-cuda') -StdOut "$dir\selftest.txt" -StdErr "$dir\selftest.err" -BudgetSec 120
    $st = @(Get-Content "$dir\selftest.txt", "$dir\selftest.err" -ErrorAction SilentlyContinue)
    $st | Select-String 'CUDA ring|SELF-TESTS|FAILED|panicked' | ForEach-Object { Say $_.Line }
    Say ("self-test: " + $r.seconds + " s, exit " + $r.code + ", " + $r.why + "peak cpu " + $r.peak_cpu + " C, gpu " + $r.peak_gpu + " C")
    # 5 KV formats for the store, and the tiles and the wrap for 2 attention kernels on sm_86: 9 ring lines
    $ringLines = @($st | Select-String 'CUDA ring')
    $okRing = ($ringLines.Count -ge 9) -and [bool]($st | Select-String 'ALL CUDA SELF-TESTS PASSED')
    if (-not $okRing) { Say 'RESULT: SELF-TEST FAILED (or a ring line is missing)'; Done 1 }
    if ($SelfTestOnly) { Say ("=== END " + $Branch + "  cpu " + (Get-CpuTemp) + " C, gpu " + (Get-GpuTemp) + " C ==="); Emit-Event 'round-end' $Owner ($Branch + ' ring round: self-test OK'); Done 0 }
}

$common = @('--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96', '--tail-skip', '0', '--no-think', '--temp', '0', '--max-new', "$Tokens")
$fixtures = @(@{ name = '2K'; file = 'D:\perf500k\fixtures\ids-smoke2k.txt'; ctx = '4096' })
if ($Long) { $fixtures += @{ name = '16K'; file = 'D:\perf500k\fixtures\ids16k.txt'; ctx = '32768' } }
$bad = 0
foreach ($fx in $fixtures) {
    $runs = @(@{ tag = 'b512'; pb = '512'; tiled = '1' }, @{ tag = 'b2048'; pb = '2048'; tiled = '1' })
    if ($Branch -ne 'master') { $runs += @{ tag = 'b2048-big'; pb = '2048'; tiled = '0' } }
    $res = @{}
    Say ("--- " + $fx.name + " prompt, --max-context " + $fx.ctx + ", " + $Tokens + " greedy tokens ---")
    foreach ($run in $runs) {
        $tag = $fx.name + '-' + $run.tag
        $env:STRATA8GB_RING_TILED = $run.tiled
        $env:STRATA8GB_PF_HASH = '1'
        $a = $common + @('--max-context', $fx.ctx, '--prefill-batch', $run.pb, '--tokens-file', $fx.file)
        $r = Run-Engine $tag $a 120
        Remove-Item env:STRATA8GB_RING_TILED -ErrorAction SilentlyContinue
        Remove-Item env:STRATA8GB_PF_HASH -ErrorAction SilentlyContinue
        if ($r.ContainsKey('skipped')) {
            if ($r.skipped -like 'PREEMPTED*') { Say ($tag + ' :: ' + $r.skipped); Done 1 }
            $bad++
            Say ($tag + ' :: NOT RUN: ' + $r.skipped)
            continue
        }
        $text = Get-Text $tag
        $err = Get-Content "$dir\$tag.err" -Raw -ErrorAction SilentlyContinue
        $tiledNote = [bool]($err -match 'stored in tiles just before they are attended')
        $words = @([regex]::Matches($text, '\S+') | ForEach-Object { $_.Value })
        $err2 = Get-Content "$dir\$tag.err" -Raw -ErrorAction SilentlyContinue
        $slots = 'no slot line'
        if ($err2 -match 'MoE GPU=(\d+)/(\d+) slots') { $slots = 'GPU experts ' + $Matches[1] + ' of ' + $Matches[2] }
        $res[$run.tag] = @{ text = $text; words = $words; hash = (Get-TextHash $text); note = $tiledNote; mean = (Get-PfMean $tag) }
        Say ("$tag :: " + (Get-Timing $tag))
        Say ("$tag :: words " + $words.Count + ", distinct " + @($words | Sort-Object -Unique).Count + ", sha256 " + $res[$run.tag].hash.Substring(0, 16) + ", tiled-path line " + $tiledNote + " :: " + $r.seconds + " s, peak cpu " + $r.peak_cpu + " C, gpu " + $r.peak_gpu + " C, ac drops " + $r.ac_drops + $(if ($r.why -ne '') { ' :: STOPPED: ' + $r.why } else { '' }))
        Say ("$tag :: " + $slots + " :: text: " + $text.Substring(0, [Math]::Min(150, $text.Length)))
        if ($r.why -ne '') { $bad++ }
        if ($Branch -ne 'master') {
            $wantNote = ($run.tag -eq 'b2048')
            if ($tiledNote -ne $wantNote) { $bad++ }
        }
    }
    # the number that decides: the per-layer mean output of the whole prompt, one batch size against another.
    # Rounding keeps it near 1e-5. Wrong keys move it by percent (sliding-window layers: 1,519 of 2,048 rows).
    foreach ($pair in @(@('b512', 'b2048'), @('b2048-big', 'b2048'), @('b512', 'b2048-big'))) {
        if (-not ($res.ContainsKey($pair[0]) -and $res.ContainsKey($pair[1]))) { continue }
        $gap = Get-PfGap $res[$pair[0]].mean $res[$pair[1]].mean
        $k = Get-CommonPrefix $res[$pair[0]].words $res[$pair[1]].words
        $n = [Math]::Max($res[$pair[0]].words.Count, $res[$pair[1]].words.Count)
        $same = $res[$pair[0]].hash -eq $res[$pair[1]].hash
        $verdict = 'agrees up to rounding'
        if ($gap.rel -ge 1e-2) { $verdict = 'DIFFERENT: not rounding' }
        elseif ($gap.rel -ge 3e-3) { $verdict = 'between: read the texts' }
        Say ("COMPARE " + $pair[0] + " against " + $pair[1] + " :: per-layer mean output, largest relative difference " + $gap.rel.ToString('e2') + " on layer " + $gap.layer + " of " + $gap.layers + " :: " + $verdict)
        Say ("COMPARE " + $pair[0] + " against " + $pair[1] + " :: same text: " + $same + ", common leading words " + $k + " of " + $n)
        if ($Branch -ne 'master' -and $gap.rel -ge 1e-2) { $bad++ }
    }
}
Say ("=== END " + $Branch + "  cpu " + (Get-CpuTemp) + " C, gpu " + (Get-GpuTemp) + " C ===")
if ($bad -gt 0) { Emit-Event 'round-end' $Owner ($Branch + ' ring round: ' + $bad + ' problem(s)'); Say ("RESULT: " + $bad + ' problem(s): read the lines above'); Done 1 }
Emit-Event 'round-end' $Owner ($Branch + ' ring round OK')
Say 'RESULT: round complete: read the COMPARE lines'
Done 0
