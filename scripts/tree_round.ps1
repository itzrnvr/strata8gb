# ZHA's second index level against the one-level route, on one binary (issue #73, PR 78). 4 Dec 2026.
#
# STRATA8GB_ZHA_TREE=0 is the one-level route (byte for byte the path before the branch); =1 routes a decode tile
# top-down: the level-2 nodes are scored, the best 64 are kept, and only their chunks are scored at level 1. Up to
# about 67.6K tokens there are at most 64 nodes, so nothing is pruned and the text must be the same with the tree on
# and off; what is measured there is the route's own latency (decode tok/s) on top of the one-level route.
# For each prompt: one cold run with the tree off and one with it on, 64 greedy tokens, each through guard.ps1 with a
# 120 s budget. The texts' SHA-256 is compared, and the engine's own line that says the tree is on is printed.
#
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\tree_round.ps1 -Branch wt/issue73-zha-tree [-NoBuild]"
param(
    [string]$Branch = 'wt/issue73-zha-tree',
    [string[]]$Prompts = @('16K', '64K'),
    [string]$TreeModes = '0,1',
    [int]$Tokens = 64,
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
Emit-Event 'round-start' $Owner ($Branch + ' (tree round)')
Say ("=== TREE ROUND " + $Branch + "  owner=" + $Owner + "  " + (Get-Date -Format 'HH:mm:ss') + " ===")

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
if ($Prompts -contains '64K' -and -not (Test-Path $fx64)) {
    $c32 = Get-Content 'D:\perf500k\fixtures\ids32k.txt' -Raw
    Set-Content $fx64 ($c32 + "`n" + $c32) -NoNewline
}
$fixtures = @{
    '16K' = @{ ctx = '32768'; fx = 'D:\perf500k\fixtures\ids16k.txt' }
    '32K' = @{ ctx = '65536'; fx = 'D:\perf500k\fixtures\ids32k.txt' }
    '64K' = @{ ctx = '73728'; fx = $fx64 }
}
# powershell -File hands "0,1" over as one string.  One mode a call keeps a 64K pair under the 3-minute command limit.
$tmodes = @()
foreach ($m in $TreeModes.Split(',')) { if ($m.Trim() -ne '') { $tmodes += $m.Trim() } }
$bad = 0
$rows = @()
$hashes = @{}
foreach ($name in $Prompts) {
    $fx = $fixtures[$name]
    foreach ($tree in $tmodes) {
        $h = Premium-Holder
        if ($h) { Say "PREEMPTED by premium hold ($h)"; Done 1 }
        $tag = "tree-$name-on$tree"
        if (-not (Wait-Cool -To 72 -CpuTo 75 -TimeoutSec 900)) { Say ("$tag :: NOT RUN: still hot (cpu $(Get-CpuTemp) C, gpu $(Get-GpuTemp) C)"); $bad++; continue }
        if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { Say "$tag :: NOT RUN: power source changes keep coming"; $bad++; continue }
        $env:STRATA8GB_ZHA_TREE = $tree
        $a = @('--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96', '--tail-skip', '0', '--no-think', '--temp', '0',
               '--max-new', "$Tokens", '--max-context', $fx.ctx, '--prefill-batch', '2048', '--tokens-file', $fx.fx, '--profile')
        $r = Start-Guarded -FilePath $exe -ArgumentList $a -StdOut "$dir\$tag.txt" -StdErr "$dir\$tag.err" -BudgetSec 120
        Remove-Item env:STRATA8GB_ZHA_TREE -ErrorAction SilentlyContinue
        $err = Get-Content "$dir\$tag.err" -Raw -ErrorAction SilentlyContinue
        $pf = '?'; $tok = '?'; $slots = '?'; $acc = ''
        if ($err -match 'prefill=([\d.]+)ms') { $pf = $Matches[1] }
        if ($err -match '\(([\d.]+) tok/s\)') { $tok = $Matches[1] }
        if ($err -match 'MoE GPU=(\d+)/') { $slots = $Matches[1] }
        if ($err -match 'dflash2=(\d+)/(\d+)') { $acc = $Matches[1] + '/' + $Matches[2] }
        $tl = @(Get-Content "$dir\$tag.txt" -ErrorAction SilentlyContinue | Where-Object { $_ -notmatch '^\s' -and $_ -notmatch '^\[' -and $_ -notmatch 'prompt=' -and $_.Trim() -ne '' })
        $text = ((($tl -join ' ') -replace '\s+', ' ').Trim())
        $sha = [System.Security.Cryptography.SHA256]::Create()
        $hashes[$tag] = (($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($text)) | ForEach-Object { $_.ToString('x2') }) -join '')
        $on = @(Get-Content "$dir\$tag.err" -ErrorAction SilentlyContinue | Select-String 'ZHA tree \(issue|through the tree' | Select-Object -First 2 | ForEach-Object { $l = $_.Line.Trim(); if ($l.Length -gt 100) { $l.Substring(0, 100) } else { $l } })
        $onLine = ($on -join ' && ')
        Say ("$tag :: prefill $pf ms, decode $tok tok/s over $Tokens tokens, drafts $acc, GPU experts $slots :: " + $r.seconds + " s, peak cpu " + $r.peak_cpu + " C, gpu " + $r.peak_gpu + " C, min clock " + $r.min_clock + " MHz, ac drops " + $r.ac_drops + $(if ($r.why -ne '') { ' STOPPED: ' + $r.why } else { '' }))
        Say ("$tag :: text " + $hashes[$tag].Substring(0, 16) + ": " + $text.Substring(0, [Math]::Min(90, $text.Length)) + "   [" + $onLine + "]")
        if ($r.why -ne '' -or $pf -eq '?' -or $tok -eq '?') { $bad++ }
        $rows += [pscustomobject]@{ run = "$name tree $tree"; prefill_ms = $pf; decode_toks = $tok; drafts = $acc; slots = $slots; min_clock = $r.min_clock }
    }
}
foreach ($name in $Prompts) {
    $a = "tree-$name-on0"
    $b = "tree-$name-on1"
    if ($hashes.ContainsKey($a) -and $hashes.ContainsKey($b)) {
        $same = $hashes[$a] -eq $hashes[$b]
        Say ("COMPARE $name, tree off against tree on :: same text: " + $same + "  (expected the same up to about 67.6K tokens)")
        if (-not $same) { $bad++ }
    }
}
$rows | Format-Table -AutoSize | Out-String -Width 200 | ForEach-Object { $_.Trim() } | ForEach-Object { Say $_ }
Say ("=== END " + $Branch + "  cpu " + (Get-CpuTemp) + " C, gpu " + (Get-GpuTemp) + " C ===")
if ($bad -gt 0) { Emit-Event 'round-end' $Owner ($Branch + " tree round: $bad problem(s)"); Say ("RESULT: " + $bad + ' problem(s)'); Done 1 }
Emit-Event 'round-end' $Owner ($Branch + ' tree round OK')
Say 'RESULT: tree round complete'
Done 0
