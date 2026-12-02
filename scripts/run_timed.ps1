# Hang-safe engine run: kills the process after -TimeoutSec and says so. Use for every branch test.
param(
    [string]$Exe = 'D:\strata8gb\target\release\strata8gb.exe',
    [int]$TimeoutSec = 150,
    [string]$Pattern = 'invariant|prompt=|Prefill total|moe_span|dense_span|stager|fill|fence|pack|panic|ERROR|PASSED|FAILED',
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$EngineArgs
)
$err_f = 'D:\strata8gb\run_timed.err'
$out_f = 'D:\strata8gb\run_timed.out'
$p = Start-Process -FilePath $Exe -ArgumentList $EngineArgs -RedirectStandardError $err_f -RedirectStandardOutput $out_f -PassThru -WindowStyle Hidden
if (-not $p.WaitForExit($TimeoutSec * 1000)) {
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    Write-Output "TIMEOUT after $TimeoutSec s (process killed)"
}
Get-Content $err_f, $out_f -ErrorAction SilentlyContinue | Select-String -Pattern $Pattern | Select-Object -Last 40 | ForEach-Object { $_.Line }
