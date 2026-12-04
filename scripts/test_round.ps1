# Manager/owner test round for ONE branch, on the PC.  Tier 0 (build + CPU and CUDA self-tests), Tier 1 (2K prefill
# + prose gate + acceptance parity), then the 512-token greedy decode with the profile.  -Long adds 16K and 32K.
#
# GPU PROTOCOL (any agent may run this; the lock makes it safe):
#   1. takes D:\strata8gb-tools\gpu.lock atomically (CreateNew). If another owner holds it and it is younger than
#      -LockMinutes, waits. A lock older than that is treated as stale and removed.
#   2. stops the live Studio engine (it shares the GPU and would corrupt the measurement).
#   3. runs the round, cooling to 72 C between runs, stopping above CPU 88 C / GPU 83 C.
#   4. releases the lock and restarts the Studio engine on EVERY exit path, including failures.
#   Every engine run goes through guard.ps1 (4 Dec 2026): no start inside 5 minutes of a power source change
#   (Kernel-Power 105), a kill of the run's tree when AC stays away for more than 3 s or at CPU 85 C / GPU 80 C,
#   a time budget. Both crashes of 28 and 29 Nov followed a charger loss that stayed.
# Run it as:
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\test_round.ps1 -Branch wt/issue63-expert-parity -Owner agent63"
# Env switches: set them in cmd BEFORE the call (a quoted -EnvVars list splits wrong through ssh+cmd):
#   ssh winpc "set STRATA8GB_VRAM_LEAN=2&& powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\test_round.ps1 -Branch ... -Owner agent63"
# and CHECK the load line prints the level you asked for before trusting the round.
param(
    [Parameter(Mandatory = $true)][string]$Branch,
    [int]$DecodeTokens = 512,
    [switch]$SkipDecode,
    [switch]$NoBuild,
    [switch]$Long,
    [string]$EnvVars = '',
    # acceptance fingerprint: master b6afc05 at tail_skip 0 gives 48/81 on the 2K fixture, 64 tokens
    [int]$AcceptBase = 48,
    [string]$Owner = 'agent-main',
    [int]$LockMinutes = 25,
    [int]$RunBudget = 120
)
$ErrorActionPreference = 'Continue'
. D:\strata8gb-tools\bus.ps1
. D:\strata8gb-tools\guard.ps1
$dir = 'D:\strata8gb\round'
$null = New-Item -ItemType Directory -Force -Path $dir
$script:GuardStops = 0
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$lock = 'D:\strata8gb-tools\gpu.lock'
$pri = 'D:\strata8gb-tools\gpu.priority'
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
$common = @('--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96',
            '--prefill-batch', '2048', '--no-think', '--tail-skip', '0')   # EXPLICIT: every branch measured at the owner's setting, not its own default
$keep = 'prompt=|Prefill total|TEXT GATE|SELF-TESTS|FAILED|panicked|Total decode wall|eval_rows wall|attn_proj|attn_kernel|moe_gpu|bell_wait|CPU Bell MoE wall|Host sample|logits|swap|VRAM hit|issue-47 stages|STG=|stager|ACCEPTANCE PARITY|CLOCK CANARY|DF2='

function Gpu-Temp { [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits) }
function Cpu-Temp {
    try {
        $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
        if ($s) { [int][math]::Round($s.CookedValue - 273.15) } else { -1 }
    } catch { -1 }
}
function Cool([int]$to = 72) {
    $t = Gpu-Temp; $c = Cpu-Temp
    # one fan: cool the CPU to 75, not 84, or runs are heat-inflated
    for ($i = 0; $i -lt 120 -and ($t -gt $to -or $c -gt 75); $i++) { Start-Sleep -Seconds 3; $t = Gpu-Temp; $c = Cpu-Temp }
    return $t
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
                else { Write-Output ("gpu lock held by " + $j.owner + " (" + $j.branch + "), " + [int]$age + " min old; waiting") }
            } catch { $stale = $true }
            if ($stale) { Remove-Item $lock -Force -ErrorAction SilentlyContinue; continue }
            Start-Sleep -Seconds 10
        }
    }
    return $false
}
function Done([int]$code) {
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
    if (-not (Premium-Held)) {
        try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/start' -TimeoutSec 90 | Out-Null } catch {}
    }
    exit $code
}
# PREMIUM preemption: the owner's agent holds the GPU exclusively. While its hold exists, every other round
# stops, unloads and postpones; nothing restarts Studio until the hold is released.
function Premium-Held {
    if (Test-Path $pri) {
        try { $j = Get-Content $pri -Raw | ConvertFrom-Json; if ($j.owner -ne $Owner) { return $j.owner } } catch {}
    }
    return $null
}
function Check-Preempt {
    $h = Premium-Held
    if ($h) {
        Emit-Event 'round-preempted' $Owner ($Branch + " by " + $h)
        Write-Output "PREEMPTED by premium hold ($h): this round stops and unloads; postponed until release"
        Get-Process strata8gb -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Remove-Item $lock -Force -ErrorAction SilentlyContinue
        exit 1
    }
}
function Run-Engine([string[]]$a) {
    if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { Write-Output 'CHARGER: power source changes keep coming, run skipped'; return }
    $r = Start-Guarded -FilePath $exe -ArgumentList $a -StdOut "$dir\run.out" -StdErr "$dir\run.err" -BudgetSec $RunBudget
    Get-Content "$dir\run.out", "$dir\run.err" -ErrorAction SilentlyContinue | Select-String $keep | ForEach-Object { $_.Line }
    $note = "guarded run: " + $r.seconds + " s, peak cpu " + $r.peak_cpu + " C, gpu " + $r.peak_gpu + " C, ac drops " + $r.ac_drops
    if ($r.why -ne '') { $note += ' STOPPED: ' + $r.why; $script:GuardStops++ }
    Write-Output $note
}

if ($EnvVars -ne '') {
    foreach ($kv in $EnvVars.Split(';')) {
        $p = $kv.Trim().Trim("'").Trim('"').Split('=', 2)
        if ($p.Count -eq 2) { Set-Item -Path ("env:" + $p[0].Trim()) -Value $p[1].Trim(); Write-Output ("env " + $p[0].Trim() + "=" + $p[1].Trim()) }
    }
}
$h0 = Premium-Held
if ($h0) { Emit-Event 'round-postponed' $Owner ($Branch + " by " + $h0); Write-Output "POSTPONED: premium GPU hold by $h0. Nothing runs until it is released (gpu_premium.ps1 -Release)."; exit 1 }
if (-not (Take-Lock)) { Write-Output 'RESULT: GPU LOCK TIMEOUT (another agent is running); try again later'; exit 1 }
Emit-Event 'round-start' $Owner $Branch
Write-Output "=== ROUND $Branch  owner=$Owner  $(Get-Date -Format 'HH:mm:ss') ==="
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/stop' -TimeoutSec 30 | Out-Null } catch {}
Start-Sleep -Seconds 4

git -C D:\strata8gb fetch -q origin
if ($LASTEXITCODE -ne 0) { Write-Output 'GIT FETCH FAILED'; Done 1 }
git -C D:\strata8gb checkout -q -f -B $Branch "origin/$Branch"
if ($LASTEXITCODE -ne 0) { Write-Output "GIT CHECKOUT FAILED ($Branch)"; Done 1 }
Write-Output ("commit: " + (git -C D:\strata8gb log --oneline -n 1))

if (-not $NoBuild) {
    $b = cargo build --release --manifest-path D:\strata8gb\Cargo.toml 2>&1 | ForEach-Object { "$_" } |
        Select-String 'error|warning: unused|Finished'
    $b | Select-Object -First 12 | ForEach-Object { $_.Line }
    if (-not ($b | Select-String 'Finished')) { Write-Output 'RESULT: BUILD FAILED'; Done 1 }
}

Check-Preempt
if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { Write-Output 'RESULT: CHARGER: power source changes keep coming'; Done 1 }
Write-Output '--- Tier 0: CPU self-tests (kernel A/B) ---'
$sc = & $exe --self-test-cpu 2>&1 | ForEach-Object { "$_" }
$sc | Select-String 'CPU kernel|SELF-TEST FAILED|panicked' | ForEach-Object { $_.Line }
if ($LASTEXITCODE -ne 0) { Write-Output 'RESULT: CPU SELF-TESTS FAILED'; Done 1 }

Check-Preempt
Write-Output '--- Tier 0: CUDA self-tests ---'
$t = Cool
if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { Write-Output 'RESULT: CHARGER: power source changes keep coming'; Done 1 }
$g = Start-Guarded -FilePath $exe -ArgumentList @('--self-test-cuda') -StdOut "$dir\selftest.out" -StdErr "$dir\selftest.err" -BudgetSec 120
$st = @(Get-Content "$dir\selftest.out", "$dir\selftest.err" -ErrorAction SilentlyContinue)
$st | Select-String 'SELF-TESTS|FAILED|panicked' | ForEach-Object { $_.Line }
if ($g.why -ne '') { Write-Output ("self-test STOPPED by the guard: " + $g.why) }
Write-Output ("self-test lines: " + $st.Count + "  (max_err lines: " + ($st | Select-String 'max_err').Count + ')')
if (-not ($st | Select-String 'ALL CUDA SELF-TESTS PASSED')) { Write-Output 'RESULT: SELF-TESTS FAILED'; Done 1 }

Check-Preempt
Write-Output '--- Tier 1: 2K prefill + prose gate + acceptance parity ---'
$t = Cool
if (-not (Wait-ChargerQuiet -Minutes 5 -TimeoutSec 900)) { Write-Output 'RESULT: CHARGER: power source changes keep coming'; Done 1 }
# tier1.ps1 runs the engine itself: watched as a tree
$g = Start-Guarded -FilePath 'powershell.exe' -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'D:\strata8gb\scripts\tier1.ps1') -StdOut "$dir\tier1.out" -StdErr "$dir\tier1.err" -BudgetSec 120
$p1 = @(Get-Content "$dir\tier1.out", "$dir\tier1.err" -ErrorAction SilentlyContinue) | ForEach-Object { "$_" } |
    Where-Object { $_ -match 'prompt=|Prefill total|TEXT GATE|panicked' }
if ($g.why -ne '') { Write-Output ("tier1 STOPPED by the guard: " + $g.why); Write-Output 'RESULT: TIER 1 STOPPED'; Done 1 }
$p1 | ForEach-Object { $_ }
$m = [regex]::Match(($p1 -join ' '), 'prefill=(\d+\.\d+)ms')
if ($m.Success) {
    $ms = [double]$m.Groups[1].Value
    if ($ms -gt 3000) { Write-Output "CLOCK CANARY: 2K prefill $ms ms is far over master (2,164-2,284 ms). A killed profiler leaves the GPU locked at 510 MHz; undo with: ncu --clock-control reset" }
}
if (-not ($p1 | Select-String 'TEXT GATE PASS')) { Write-Output 'RESULT: TEXT GATE FAILED'; Done 1 }
$am = [regex]::Match(($p1 -join ' '), 'dflash2=(\d+)/(\d+)')
if ($am.Success) {
    $acc = [int]$am.Groups[1].Value; $tot = [int]$am.Groups[2].Value
    $ok = [math]::Abs($acc - $AcceptBase) -le 2
    Write-Output ("ACCEPTANCE PARITY: {0}/{1} (baseline {2}/86) {3}" -f $acc, $tot, $AcceptBase, $(if ($ok) { 'OK' } else { 'MOVED - a slot-count or numeric change; interpret, do not auto-bounce' }))
}
Write-Output ("gpu $(Gpu-Temp) C")

if (-not $SkipDecode) {
    Check-Preempt
Write-Output "--- decode: 2K fixture, $DecodeTokens greedy tokens ---"
    $t = Cool
    Run-Engine ($common + @('--max-new', "$DecodeTokens", '--profile', '--tokens-file', 'D:\perf500k\fixtures\ids-smoke2k.txt')) | ForEach-Object { $_ }
    $t2 = Gpu-Temp; $c2 = Cpu-Temp
    Write-Output "after decode: cpu $c2 C, gpu $t2 C"
    if ($t2 -gt 83 -or $c2 -gt 88) { Write-Output "RESULT: STOP - over the temperature limits (cpu $c2, gpu $t2)"; Done 1 }
}
if ($Long) {
    Check-Preempt
Write-Output '--- Tier 2/3: 16K and 32K prefill (same binary) ---'
    foreach ($lc in @(@('16K', 'D:\perf500k\fixtures\ids16k.txt', '32768'), @('32K', 'D:\perf500k\fixtures\ids32k.txt', '65536'))) {
Check-Preempt
        $t = Cool
        $ph = $env:STRATA8GB_PHASES
        $env:STRATA8GB_PHASES = '1'
        Run-Engine ($common + @('--max-context', $lc[2], '--max-new', '1', '--tokens-file', $lc[1])) | ForEach-Object { $_ }
        if ($null -eq $ph) { Remove-Item env:STRATA8GB_PHASES -ErrorAction SilentlyContinue } else { $env:STRATA8GB_PHASES = $ph }
        Write-Output ("$($lc[0]) done: cpu $(Cpu-Temp) C, gpu $(Gpu-Temp) C")
        if ((Gpu-Temp) -gt 83 -or (Cpu-Temp) -gt 88) { Write-Output 'RESULT: STOP - over the temperature limits'; Done 1 }
    }
}
if ($script:GuardStops -gt 0) { Emit-Event 'round-end' $Owner ($Branch + " " + $script:GuardStops + " run(s) stopped by the guard"); Write-Output ("RESULT: " + $script:GuardStops + ' run(s) stopped by the guard'); Done 1 }
Emit-Event 'round-end' $Owner ($Branch + " OK")
Write-Output ("=== END $Branch  cpu $(Cpu-Temp) C, gpu $(Gpu-Temp) C ===")
Done 0
