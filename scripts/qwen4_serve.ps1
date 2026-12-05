# Qwen4 OpenAI-compatible server (issue 81) with a watchdog: stops the engine at CPU >= 88 C, GPU >= 83 C,
# or when the charger has been gone for more than 3 s. Default env QWEN4_NO_KVSTAGE=1: per-layer K/V staging breaks the
# second and later prefills of a server process (issue 81 notes). Logs: q4serve.log (watchdog), q4serve.err (engine).
param([int]$Ctx = 500000, [int]$Port = 8092, [string]$Extra = '--mtp', [string]$Env = 'QWEN4_NO_KVSTAGE=1')
foreach ($kv in ($Env -split ';')) { if ($kv) { $p2 = $kv -split '=', 2; Set-Item -Path "Env:$($p2[0])" -Value $p2[1] } }
. D:\strata8gb-tools\guard.ps1
$dir = 'C:\Users\babys\qwen4-issue81'
$log = "$dir\q4serve.log"
$exe = 'D:\strata8gb-qwen4\target\release\strata8gb.exe'
$args = @('--qwen4', "$dir\Qwen4-35B-A3B-abliterated-Mix-33G.gguf", '--serve', '--host', '127.0.0.1', '--port', "$Port", '--ctx', "$Ctx") + ($Extra -split ' ' | ? { $_ })
"$(Get-Date -Format s) start ctx $Ctx port $Port $Extra env $Env" | Out-File $log -Append
$p = Start-Process -FilePath $exe -ArgumentList $args -PassThru -WindowStyle Hidden -RedirectStandardOutput "$dir\q4serve.out" -RedirectStandardError "$dir\q4serve.err"
$p.Id | Out-File "$dir\q4serve.pid"
$acGone = $null
while (-not $p.HasExited) {
    Start-Sleep -Seconds 2
    $g = Get-GpuTemp; $c = Get-CpuTemp
    $why = $null
    if ($g -ge 83) { $why = "GPU $g C" } elseif ($c -ge 88) { $why = "CPU $c C" }
    if (Test-AcOnline) { $acGone = $null } else {
        if (-not $acGone) { $acGone = Get-Date; "$(Get-Date -Format s) charger drop" | Out-File $log -Append }
        elseif (((Get-Date) - $acGone).TotalSeconds -gt 3) { $why = 'charger gone > 3 s' }
    }
    if ($why) { Stop-Process -Id $p.Id -Force; "$(Get-Date -Format s) STOPPED: $why" | Out-File $log -Append; break }
}
"$(Get-Date -Format s) engine ended (exit $($p.ExitCode))" | Out-File $log -Append
