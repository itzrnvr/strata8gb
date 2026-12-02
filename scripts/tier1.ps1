# Tier 1 gate: build-independent checks the manager runs after every Tier 0.
# 1) 2K prefill profile (the benchmark number)
# 2) PROSE TEXT GATE (the honesty check): greedy 48 tokens on real prose must LOOK like prose.
#    Numbers alone never pass a round - a garbage loop shows 100% acceptance and high tok/s
#    (incident, 2 Dec 2026: a partial expert fill produced '!' loops at 94 tok/s "100% accepted").
param(
    [string]$Exe = 'D:\strata8gb\target\release\strata8gb.exe',
    [int]$PrefillBatch = 2048,
    [string]$Prose = (Join-Path (Split-Path -Parent $PSScriptRoot) 'bench\prose.txt')
)
$common = @('--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96', '--tail-skip', '5',
            '--prefill-batch', "$PrefillBatch", '--no-think')

Write-Output '--- 2K prefill profile ---'
& $Exe @common --max-new 64 --profile --tokens-file 'D:\perf500k\fixtures\ids-smoke2k.txt' 2>&1 |
    Select-String 'prompt=|Prefill total|miss_copy|res_moe|route\+pack|dense\+attn|panicked|invariant'

Write-Output '--- prose text gate (greedy, 48 tokens) ---'
$p = [System.IO.File]::ReadAllText($Prose)
$raw = (& $Exe @common --max-new 48 --temp 0 --prompt $p 2>&1) -join "`n"
$gen = ($raw -split "`n" | Where-Object { $_ -notmatch '^\[strata8gb\]|WARNING|store now|openssh|System.Management.Automation|^\s*$' }) -join ' '
$alpha = ([regex]::Matches($gen, '[A-Za-z]')).Count / [Math]::Max(1, $gen.Length)
$run = ([regex]::Match($gen, '(.)\1{5,}')).Success
$words = ($gen -split '\s+' | Where-Object { $_.Length -gt 2 } | Sort-Object -Unique).Count
$raw -split "`n" | Select-String 'prompt=|panicked'
if ($alpha -lt 0.5 -or $run -or $words -lt 10) {
    Write-Output "TEXT GATE FAIL  alpha=$([math]::Round($alpha,2)) same-char-run=$run distinct-words=$words"
    Write-Output $gen
    exit 1
}
Write-Output "TEXT GATE PASS  alpha=$([math]::Round($alpha,2)) distinct-words=$words"
Write-Output ($gen.Substring(0, [Math]::Min(220, $gen.Length)) + ' ...')
exit 0
