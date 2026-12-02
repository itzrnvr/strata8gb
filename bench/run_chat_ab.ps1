# Chat A/B runner: starts the engine in --serve mode, fires two generative chat requests, stops it.
param([int]$Dcap = 1, [string]$Tag = "dcap")
if ($Dcap -eq 1) { $env:STRATA8GB_DCAP = "1" } else { Remove-Item Env:STRATA8GB_DCAP -ErrorAction SilentlyContinue }
$exe = 'D:\strata8gb\target\release\strata8gb.exe'
$a = @('--use-df2','--use-zha','--zha-pool','320','--vram-reserve-mib','96','--tail-skip','5','--prefill-batch','2048',
       '--max-context','8192','--serve','--host','127.0.0.1','--port','8099')
$p = Start-Process -FilePath $exe -ArgumentList $a -RedirectStandardError "D:\strata8gb\chat_$Tag.err" -RedirectStandardOutput "D:\strata8gb\chat_$Tag.out" -PassThru -WindowStyle Hidden
for ($i = 0; $i -lt 160; $i++) {
    try { $null = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8099/health -TimeoutSec 2; break } catch { Start-Sleep -Milliseconds 500 }
}
Start-Sleep -Seconds 2
& C:\Python313\python.exe D:\strata8gb\bench\chat_bench.py 8099
& C:\Python313\python.exe D:\strata8gb\bench\chat_bench.py 8099
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
Get-Content "D:\strata8gb\chat_$Tag.err" | Select-String 'dflash2' | Select-Object -Last 2 | ForEach-Object { $_.Line }
