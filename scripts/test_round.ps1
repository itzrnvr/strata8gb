# Manager test round for ONE branch, on the PC.  Tier 0 (build + CUDA self-tests), Tier 1 (2K prefill + prose
# gate), then the 512-token greedy decode on the 2K id fixture with the decode profile.
# Guards built in: the live Studio engine is stopped first (it would share the GPU); the GPU cools to 72 C
# before each run and the round stops above 83 C; a CLOCK CANARY compares the 2K prefill with master, because
# a profiler run that was killed leaves the GPU locked at its 510 MHz base clock (3 Dec 2026 incident).
param(
    [Parameter(Mandatory = $true)][string]$Branch,
    [int]$DecodeTokens = 512,
    [switch]$SkipDecode,
    [switch]$NoBuild,
    [switch]$Long,
    [string]$EnvVars = '',
    [int]$AcceptBase = 46
)
$ErrorActionPreference = 'Continue'
if ($EnvVars -ne '') {
    foreach ($kv in $EnvVars.Split(';')) {
        $p = $kv.Trim().Trim("'").Trim('"').Split('=', 2)
        if ($p.Count -eq 2) { Set-Item -Path ("env:" + $p[0].Trim()) -Value $p[1].Trim(); Write-Output ("env " + $p[0].Trim() + "=" + $p[1].Trim()) }
    }
}
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
$common = @('--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96', '--tail-skip', '5',
            '--prefill-batch', '2048', '--no-think')
$keep = 'prompt=|Prefill total|TEXT GATE|SELF-TESTS|FAILED|panicked|Total decode wall|eval_rows wall|attn_proj|attn_kernel|moe_gpu|bell_wait|CPU Bell MoE wall|Host sample|logits|swap|VRAM hit|issue-47 stages|STG=|stager'

function Gpu-Temp { [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits) }
function Cpu-Temp {
    # the live Windows thermal zone (D:\FanControl\status.json is stale); -1 when the counter cannot be read
    try {
        $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
        if ($s) { [int][math]::Round($s.CookedValue - 273.15) } else { -1 }
    } catch { -1 }
}
function Cool([int]$to = 72) {
    $t = Gpu-Temp; $c = Cpu-Temp
    for ($i = 0; $i -lt 80 -and ($t -gt $to -or $c -gt 84); $i++) { Start-Sleep -Seconds 3; $t = Gpu-Temp; $c = Cpu-Temp }
    return $t
}
function Run-Engine([string[]]$a) {
    & $exe @a 2>&1 | ForEach-Object { "$_" } | Select-String $keep | ForEach-Object { $_.Line }
}

Write-Output "=== ROUND $Branch  $(Get-Date -Format 'HH:mm:ss') ==="
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/stop' -TimeoutSec 30 | Out-Null } catch {}
Start-Sleep -Seconds 4

git -C D:\strata8gb fetch -q origin
if ($LASTEXITCODE -ne 0) { Write-Output 'GIT FETCH FAILED'; exit 1 }
git -C D:\strata8gb checkout -q -f -B $Branch "origin/$Branch"
if ($LASTEXITCODE -ne 0) { Write-Output "GIT CHECKOUT FAILED ($Branch)"; exit 1 }
Write-Output ("commit: " + (git -C D:\strata8gb log --oneline -n 1))

if (-not $NoBuild) {
    $b = cargo build --release --manifest-path D:\strata8gb\Cargo.toml 2>&1 | ForEach-Object { "$_" } |
        Select-String 'error|warning: unused|Finished'
    $b | Select-Object -First 12 | ForEach-Object { $_.Line }
    if (-not ($b | Select-String 'Finished')) { Write-Output 'RESULT: BUILD FAILED'; exit 1 }
}

Write-Output '--- Tier 0: CPU self-tests (kernel A/B, issue 46 hooks) ---'
$sc = & $exe --self-test-cpu 2>&1 | ForEach-Object { "$_" }
$sc | Select-String 'CPU kernel|SELF-TEST FAILED|panicked' | ForEach-Object { $_.Line }
if ($LASTEXITCODE -ne 0) { Write-Output 'RESULT: CPU SELF-TESTS FAILED'; exit 1 }

Write-Output '--- Tier 0: CUDA self-tests ---'
$t = Cool
$st = & $exe --self-test-cuda 2>&1 | ForEach-Object { "$_" }
$st | Select-String 'SELF-TESTS|FAILED|panicked' | ForEach-Object { $_.Line }
Write-Output ("self-test lines: " + $st.Count + "  (max_err lines: " + ($st | Select-String 'max_err').Count + ')')
if (-not ($st | Select-String 'ALL CUDA SELF-TESTS PASSED')) { Write-Output 'RESULT: SELF-TESTS FAILED'; exit 1 }

Write-Output '--- Tier 1: 2K prefill + prose gate (scripts/tier1.ps1) ---'
$t = Cool
$p1 = & powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb\scripts\tier1.ps1 2>&1 | ForEach-Object { "$_" } |
    Where-Object { $_ -match 'prompt=|Prefill total|TEXT GATE|panicked' }
$p1 | ForEach-Object { $_ }
$m = [regex]::Match(($p1 -join ' '), 'prefill=(\d+\.\d+)ms')
if ($m.Success) {
    $ms = [double]$m.Groups[1].Value
    if ($ms -gt 3000) { Write-Output "CLOCK CANARY: 2K prefill $ms ms is far over master (2,164-2,284 ms). Check for a stuck profiler clock lock: ncu --clock-control reset" }
}
if (-not ($p1 | Select-String 'TEXT GATE PASS')) { Write-Output 'RESULT: TEXT GATE FAILED'; exit 1 }
# Acceptance parity: the engine is deterministic (issues 52, 56), so the 64-token draft acceptance on this fixed
# fixture is a fingerprint of the numerics. Master bf74a28 gives 46/86. A drop means a numeric regression
# (issue 59's drafter read fell to 42/92 here and to 36.4 percent at 512 tokens). Update -AcceptBase only when a
# change is INTENDED to move the numerics, and say so in the PR.
$am = [regex]::Match(($p1 -join ' '), 'dflash2=(\d+)/(\d+)')
if ($am.Success) {
    $acc = [int]$am.Groups[1].Value; $tot = [int]$am.Groups[2].Value
    $ok = [math]::Abs($acc - $AcceptBase) -le 2
    Write-Output ("ACCEPTANCE PARITY: {0}/{1} (baseline {2}/86) {3}" -f $acc, $tot, $AcceptBase, $(if ($ok) { 'OK' } else { 'FAIL - numeric regression' }))
    if (-not $ok) { Write-Output 'RESULT: ACCEPTANCE PARITY FAILED'; exit 1 }
}
Write-Output ("gpu $(Gpu-Temp) C")

if (-not $SkipDecode) {
    Write-Output "--- decode: 2K fixture, $DecodeTokens greedy tokens ---"
    $t = Cool
    Run-Engine ($common + @('--max-new', "$DecodeTokens", '--profile', '--tokens-file', 'D:\perf500k\fixtures\ids-smoke2k.txt')) | ForEach-Object { $_ }
    $t2 = Gpu-Temp; $c2 = Cpu-Temp
    Write-Output "after decode: cpu $c2 C, gpu $t2 C"
    if ($t2 -gt 83 -or $c2 -gt 88) { Write-Output "RESULT: STOP - over the temperature limits (cpu $c2, gpu $t2)"; exit 1 }
}
if ($Long) {
    Write-Output '--- Tier 2/3: 16K and 32K prefill (same binary) ---'
    foreach ($lc in @(@('16K', 'D:\perf500k\fixtures\ids16k.txt', '32768'), @('32K', 'D:\perf500k\fixtures\ids32k.txt', '65536'))) {
        $t = Cool
        $ph = $env:STRATA8GB_PHASES
        $env:STRATA8GB_PHASES = '1'
        Run-Engine ($common + @('--max-context', $lc[2], '--max-new', '1', '--tokens-file', $lc[1])) | ForEach-Object { $_ }
        if ($null -eq $ph) { Remove-Item env:STRATA8GB_PHASES -ErrorAction SilentlyContinue } else { $env:STRATA8GB_PHASES = $ph }
        Write-Output ("$($lc[0]) done: cpu $(Cpu-Temp) C, gpu $(Gpu-Temp) C")
        if ((Gpu-Temp) -gt 83 -or (Cpu-Temp) -gt 88) { Write-Output 'RESULT: STOP - over the temperature limits'; exit 1 }
    }
}
Write-Output ("=== END $Branch  cpu $(Cpu-Temp) C, gpu $(Gpu-Temp) C ===")
exit 0
