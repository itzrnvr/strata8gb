# Prose sampling check: real prose at a real temperature (the number that matters for regular use).
# Reports acceptance and decode tok/s; prints the first 200 chars so the text is eyeballed every time.
param(
    [string]$Exe = 'D:\strata8gb\target\release\strata8gb.exe',
    [double]$Temp = 0.7,
    [int]$MaxNew = 256,
    [int]$PrefillBatch = 2048,
    [string]$Prose = (Join-Path (Split-Path -Parent $PSScriptRoot) 'bench\prose.txt')
)
$p = [System.IO.File]::ReadAllText($Prose)
$raw = (& $Exe --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --tail-skip 5 --prefill-batch $PrefillBatch --no-think --max-new $MaxNew --temp $Temp --prompt $p 2>&1) -join "`n"
$raw -split "`n" | Select-String 'prompt=|invariant|ERROR|panicked'
$gen = ($raw -split "`n" | Where-Object { $_ -notmatch '^\[strata8gb\]|WARNING|store now|openssh|RemoteException|^\s*$' }) -join ' '
Write-Output ($gen.Substring(0, [Math]::Min(200, $gen.Length)) + ' ...')
