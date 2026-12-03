# PREMIUM GPU ACCESS for the owner's agent. Preempts everything else.
#   -Acquire : writes the priority hold, KILLS any running engine/profiler/build, stops the Studio engine,
#              removes the normal lock, waits until VRAM is actually free, then grants.
#   -Release : removes the hold. Only then may other agents run. Restarts Studio unless -NoStudio.
#   -Status  : prints who holds what.
# Other agents' round script checks the hold before starting and between steps, and postpones while it exists.
param(
    [ValidateSet('Acquire', 'Release', 'Status')][string]$Action = 'Status',
    [string]$Owner = 'owner-agent',
    [switch]$NoStudio
)
$pri = 'D:\strata8gb-tools\gpu.priority'
$lock = 'D:\strata8gb-tools\gpu.lock'

function Show {
    if (Test-Path $pri) {
        $j = Get-Content $pri -Raw | ConvertFrom-Json
        Write-Output ("PREMIUM HOLD: owner=" + $j.owner + " since " + $j.at + " (" + [int]((Get-Date) - [datetime]$j.at).TotalMinutes + " min)")
    } else { Write-Output 'PREMIUM: none' }
    if (Test-Path $lock) {
        $k = Get-Content $lock -Raw | ConvertFrom-Json
        Write-Output ("round lock: owner=" + $k.owner + " branch=" + $k.branch)
    } else { Write-Output 'round lock: free' }
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    Get-Process strata8gb, ncu -ErrorAction SilentlyContinue | ForEach-Object { Write-Output ("running: " + $_.Name + " pid " + $_.Id) }
}

if ($Action -eq 'Status') { Show; exit 0 }

if ($Action -eq 'Acquire') {
    @{ owner = $Owner; at = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content $pri
    Write-Output ("premium requested by " + $Owner + "; preempting")
    # stop the served engine first (it holds ~7 GB), then kill any benchmark engine, profiler or build
    try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/stop' -TimeoutSec 20 | Out-Null } catch {}
    Get-Process strata8gb, ncu -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Get-Process cargo, rustc -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
    # wait until the card is actually unloaded
    $free = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 2
        $u = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        if ($u -lt 600) { $free = $true; break }
    }
    if (-not $free) { Write-Output 'WARNING: VRAM still occupied after 120 s; check nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv' }
    Write-Output ("PREMIUM GRANTED to " + $Owner + "; VRAM used " + (nvidia-smi --query-gpu=memory.used --format=csv,noheader) + ". Other agents are postponed until -Release.")
    exit 0
}

if ($Action -eq 'Release') {
    if (Test-Path $pri) {
        $j = Get-Content $pri -Raw | ConvertFrom-Json
        if ($j.owner -ne $Owner) { Write-Output ("REFUSED: hold belongs to " + $j.owner + ", not " + $Owner); exit 1 }
        Remove-Item $pri -Force
        Write-Output ("PREMIUM RELEASED by " + $Owner + "; other agents may run")
    } else { Write-Output 'no premium hold to release' }
    if (-not $NoStudio) {
        try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/api/engine/start' -TimeoutSec 90 | Out-Null; Write-Output 'Studio engine restarted' } catch {}
    }
    exit 0
}
