# BasinKV decode-flatness crux test (issue 74 A1). SHORT, timeout-guarded, cools before each run.
# Does decode tok/s stay flat as context grows (OasisKV claim) on THIS card's PCIe? Kills any run over budget.
param([int]$MaxNew = 96, [int]$RunTimeoutSec = 300, [int]$CpuMax = 72, [int]$GpuMax = 64)
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
function Temps {
    $c = 999
    try {
        $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
        if ($s) { $c = [int][math]::Round($s.CookedValue - 273.15) }
    } catch {}
    $g = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
    return @($c, $g)
}
function Cool {
    for ($i = 0; $i -lt 90; $i++) {
        $t = Temps
        if ($t[0] -lt $CpuMax -and $t[1] -lt $GpuMax) { return $true }
        Start-Sleep -Seconds 10
    }
    return $false
}
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/stop' -TimeoutSec 30 | Out-Null } catch {}
$runs = @(
    @{ name = '32K';  ctx = 65536;  fx = 'D:\perf500k\fixtures\ids32k.txt' },
    @{ name = '128K'; ctx = 139264; fx = 'D:\perf500k\fixtures\ids128k-diverse.txt' }
)
foreach ($r in $runs) {
    if (-not (Cool)) { Write-Output ("SKIP " + $r.name + ": still hot " + ((Temps) -join '/')); continue }
    $before = Temps
    $args = @('--use-basin', '--use-df2', '--basin-index', 'sphere', '--tail-skip', '0',
              '--vram-reserve-mib', '96', '--prefill-batch', '2048', '--no-think',
              '--max-new', $MaxNew, '--max-context', $r.ctx, '--tokens-file', $r.fx, '--profile')
    $out = 'D:\strata8gb\basinflat_' + $r.name + '.txt'
    $p = Start-Process -FilePath $exe -ArgumentList $args -RedirectStandardOutput $out -RedirectStandardError 'D:\strata8gb\basinflat_err.txt' -PassThru -NoNewWindow
    if (-not $p.WaitForExit($RunTimeoutSec * 1000)) { $p.Kill(); Write-Output ("KILLED " + $r.name + ": over " + $RunTimeoutSec + "s budget"); continue }
    $txt = Get-Content $out -Raw
    $tok = '?'; $kv = '?'; $slots = '?'; $pf = '?'
    if ($txt -match '\(([\d.]+) tok/s\)') { $tok = $Matches[1] }
    if ($txt -match 'prefill=([\d.]+)ms') { $pf = $Matches[1] }
    if ($txt -match 'KV=q8_0 \(([\d.]+) MiB VRAM') { $kv = $Matches[1] }
    if ($txt -match 'MoE GPU=(\d+)/') { $slots = $Matches[1] }
    $after = Temps
    Write-Output ($r.name + " basin-sphere: decode=" + $tok + " tok/s  prefill=" + $pf + "ms  KV_VRAM=" + $kv + "MiB  slots=" + $slots + "  temp " + ($before -join '/') + "->" + ($after -join '/'))
}
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/start' -TimeoutSec 90 | Out-Null } catch {}
Write-Output 'BASIN FLATNESS DONE'