# Clean prefill A/B across branches. Prefill is immune to the looping-text confound (the prompt is fixed ids),
# so this is the trustworthy comparison for slot-count changes. Cools the CPU before EVERY run and prints temps.
param(
    [string[]]$Branches = @('master', 'wt/issue59-df2-pack', 'wt/issue58-dn-half'),
    [int]$CpuMax = 68,
    [int]$GpuMax = 62
)
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
$common = @('--use-df2', '--use-zha', '--zha-pool', '320', '--vram-reserve-mib', '96', '--prefill-batch', '2048',
            '--no-think', '--max-new', '1', '--tail-skip', '0')
function Temps {
    $c = 999
    try {
        $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
        if ($s) { $c = [int][math]::Round($s.CookedValue - 273.15) }
    } catch {}
    $g = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
    return "cpu $c C, gpu $g C"
}
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/stop' -TimeoutSec 30 | Out-Null } catch {}
foreach ($b in $Branches) {
    git -C D:\strata8gb fetch -q origin
    git -C D:\strata8gb checkout -q -f -B $b "origin/$b"
    if ($LASTEXITCODE -ne 0) { Write-Output "CHECKOUT FAILED $b"; continue }
    $null = cargo build --release --manifest-path D:\strata8gb\Cargo.toml 2>&1
    Write-Output ("=== " + $b + "  " + (git -C D:\strata8gb log --oneline -n 1))
    foreach ($fx in @(@('2K', 'D:\perf500k\fixtures\ids-smoke2k.txt', '4096'), @('16K', 'D:\perf500k\fixtures\ids16k.txt', '32768'))) {
        # cool before every run
        for ($i = 0; $i -lt 120; $i++) {
            $t = Temps
            if ($t -match 'cpu (\d+) C, gpu (\d+)') { if ([int]$Matches[1] -lt $CpuMax -and [int]$Matches[2] -lt $GpuMax) { break } }
            Start-Sleep -Seconds 10
        }
        $before = Temps
        $out = & $exe @common --max-context $fx[2] --tokens-file $fx[1] 2>&1 | ForEach-Object { "$_" }
        $line = ($out | Select-String 'prompt=' | ForEach-Object { $_.Line }) -join ' '
        $slots = ($out | Select-String 'MoE GPU=' | ForEach-Object { $_.Line }) -join ' '
        if ($slots -match 'MoE GPU=(\d+)/') { $slots = $Matches[1] } else { $slots = '?' }
        Write-Output ("  " + $fx[0] + " slots=" + $slots + " before[" + $before + "] after[" + (Temps) + "]")
        Write-Output ("  " + $line)
    }
}
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/start' -TimeoutSec 90 | Out-Null } catch {}
Write-Output 'PREFILL AB DONE'
