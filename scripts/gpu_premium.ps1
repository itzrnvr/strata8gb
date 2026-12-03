# PREMIUM GPU ACCESS for the owner's agent. Preempts everything else. Emits events on the bus.
#   -Acquire : writes the priority hold, KILLS any running engine/profiler/build, stops Studio, removes the normal
#              lock, waits until VRAM is actually free, grants. Other agents postpone until -Release.
#   -Release : removes the hold (only the holder may). Restarts Studio unless -NoStudio.
#   -Status  : prints the hold, the round lock, VRAM, running processes.
param(
    [switch]$Acquire, [switch]$Release, [switch]$Status,
    [string]$Owner = 'owner-agent',
    [switch]$NoStudio
)
. D:\strata8gb-tools\bus.ps1
$pri = 'D:\strata8gb-tools\gpu.priority'
$lock = 'D:\strata8gb-tools\gpu.lock'
$Action = if ($Acquire) { 'Acquire' } elseif ($Release) { 'Release' } else { 'Status' }

function Show {
    Write-Output ("GPU now: " + (Who-Holds-Gpu))
    if (Test-Path $pri) {
        $j = Get-Content $pri -Raw | ConvertFrom-Json
        Write-Output ("PREMIUM HOLD: owner=" + $j.owner + " since " + $j.at + " (" + [int]((Get-Date) - [datetime]$j.at).TotalMinutes + " min)")
    } else { Write-Output 'PREMIUM: none' }
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    Get-Process strata8gb, ncu -ErrorAction SilentlyContinue | ForEach-Object { Write-Output ("running: " + $_.Name + " pid " + $_.Id) }
}

if ($Action -eq 'Status') { Show; exit 0 }

if ($Action -eq 'Acquire') {
    @{ owner = $Owner; at = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content $pri
    Emit-Event 'gpu-premium-acquire' $Owner 'preempting: kill engine/profiler/build, stop Studio, unload VRAM'
    Write-Output ("premium requested by " + $Owner + "; preempting")
    try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/stop' -TimeoutSec 20 | Out-Null } catch {}
    Get-Process strata8gb, ncu -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Get-Process cargo, rustc -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
    $free = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 2
        $u = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        if ($u -lt 600) { $free = $true; break }
    }
    if (-not $free) { Write-Output 'WARNING: VRAM still occupied after 120 s; check nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv' }
    Emit-Event 'gpu-premium-granted' $Owner ("VRAM used " + (nvidia-smi --query-gpu=memory.used --format=csv,noheader))
    Write-Output ("PREMIUM GRANTED to " + $Owner + "; VRAM used " + (nvidia-smi --query-gpu=memory.used --format=csv,noheader) + ". Others postponed until -Release.")
    exit 0
}

if ($Action -eq 'Release') {
    if (Test-Path $pri) {
        $j = Get-Content $pri -Raw | ConvertFrom-Json
        if ($j.owner -ne $Owner) { Write-Output ("REFUSED: hold belongs to " + $j.owner + ", not " + $Owner); exit 1 }
        Remove-Item $pri -Force
        Emit-Event 'gpu-premium-release' $Owner 'other agents may run now'
        Write-Output ("PREMIUM RELEASED by " + $Owner + "; other agents may run")
    } else { Write-Output 'no premium hold to release' }
    if (-not $NoStudio) {
        try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/start' -TimeoutSec 90 | Out-Null; Write-Output 'Studio engine restarted' } catch {}
    }
    exit 0
}
