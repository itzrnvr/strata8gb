# VRAM against the configured context, with a short prompt (issue 73 A3 and issue 74 A3). 4 Dec 2026.
#
# The KV stores are allocated from --max-context, not from the prompt, so one 2K prompt run at each context reads the
# real allocation from the engine's load line: KV VRAM, ZHA host RAM, the expert slots left and the free VRAM. That is
# the VRAM ladder up to 1M without a long prefill. -Store zha (the default) or basin; STRATA8GB_ZHA_TREE=1 adds level 2.
# Every engine run goes through guard.ps1 with a 120 s budget; the GPU lock is taken.
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\vram_ladder.ps1 -Branch master [-NoBuild] [-Store basin]"
param(
    [string]$Branch = 'master',
    [string]$Store = 'zha',
    [string]$Contexts = '4096,32768,131072,262144,524288,1048576',
    [int]$Tokens = 8,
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
Emit-Event 'round-start' $Owner ($Branch + ' (VRAM ladder, ' + $Store + ')')
Say ("=== VRAM LADDER " + $Branch + "  owner=" + $Owner + "  " + (Get-Date -Format 'HH:mm:ss') + " ===")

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

# powershell -File hands "4096,32768" over as one string
$ctxs = @()
foreach ($c in $Contexts.Split(',')) { if ($c.Trim() -ne '') { $ctxs += $c.Trim() } }
$storeArgs = if ($Store -eq 'basin') { @('--use-basin', '--basin-index', 'sphere') } else { @('--use-zha', '--zha-pool', '320') }
$bad = 0
$rows = @()
foreach ($ctx in $ctxs) {
    $h = Premium-Holder
    if ($h) { Say "PREEMPTED by premium hold ($h)"; Done 1 }
    if (-not (Wait-Cool -To 72 -CpuTo 75 -TimeoutSec 900)) { Say ("ctx $ctx :: NOT RUN: still hot (cpu $(Get-CpuTemp) C, gpu $(Get-GpuTemp) C)"); $bad++; continue }
    if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { Say "ctx $ctx :: NOT RUN: power source changes keep coming"; $bad++; continue }
    $tag = "vram-$Store-$ctx"
    $a = $storeArgs + @('--use-df2', '--tail-skip', '0', '--vram-reserve-mib', '96', '--prefill-batch', '2048', '--no-think', '--temp', '0',
         '--max-new', "$Tokens", '--max-context', "$ctx", '--tokens-file', 'D:\perf500k\fixtures\ids-smoke2k.txt')
    $r = Start-Guarded -FilePath $exe -ArgumentList $a -StdOut "$dir\$tag.txt" -StdErr "$dir\$tag.err" -BudgetSec 120
    $err = Get-Content "$dir\$tag.err" -Raw -ErrorAction SilentlyContinue
    $kv = '?'; $ram = '?'; $slots = '?'; $freeV = '?'; $pf = '?'
    if ($err -match 'KV=q8_0 \(([\d.]+) MiB VRAM, ([\d.]+) MiB ZHA RAM') { $kv = $Matches[1]; $ram = $Matches[2] }
    if ($err -match 'MoE GPU=(\d+)/\d+ slots \(([\d.]+) MiB free VRAM remaining\)') { $slots = $Matches[1]; $freeV = $Matches[2] }
    if ($err -match 'prefill=([\d.]+)ms') { $pf = $Matches[1] }
    $extra = @(Get-Content "$dir\$tag.err" -ErrorAction SilentlyContinue | Select-String 'ZHA VRAM at|ZHA tree \(issue|BasinKV visit' | Select-Object -First 2 | ForEach-Object { $l = $_.Line.Trim(); if ($l.Length -gt 210) { $l.Substring(0, 210) } else { $l } })
    Say ("ctx $ctx ($Store) :: KV VRAM $kv MiB, host RAM $ram MiB, GPU experts $slots, free VRAM $freeV MiB | prefill $pf ms | " + $r.seconds + " s, peak cpu " + $r.peak_cpu + " C, gpu " + $r.peak_gpu + " C" + $(if ($r.why -ne '') { ' STOPPED: ' + $r.why } else { '' }))
    foreach ($l in $extra) { Say ("   " + $l) }
    if ($r.why -ne '' -or $kv -eq '?') { $bad++ }
    $rows += [pscustomobject]@{ context = $ctx; kv_vram_mib = $kv; host_ram_mib = $ram; gpu_experts = $slots; free_vram_mib = $freeV }
}
$rows | Format-Table -AutoSize | Out-String -Width 200 | ForEach-Object { $_.Trim() } | ForEach-Object { Say $_ }
Say ("=== END " + $Branch + "  cpu " + (Get-CpuTemp) + " C, gpu " + (Get-GpuTemp) + " C ===")
if ($bad -gt 0) { Emit-Event 'round-end' $Owner ($Branch + " VRAM ladder: $bad problem(s)"); Say ("RESULT: " + $bad + ' problem(s)'); Done 1 }
Emit-Event 'round-end' $Owner ($Branch + ' VRAM ladder OK')
Say 'RESULT: VRAM ladder complete'
Done 0
