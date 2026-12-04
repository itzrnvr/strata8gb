# Test of guard.ps1 without the engine and without the GPU: the argument quoting through Start-Process, the watchdog
# loop, the kill on a budget. A Python sleep stands in for the engine. Run it on the PC:
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\guard_test.ps1"
. D:\strata8gb-tools\guard.ps1
$dir = 'D:\strata8gb\round'
$null = New-Item -ItemType Directory -Force -Path $dir
$fail = 0

# 0. both scripts must parse (a comment between a statement header and its body, a stray quote: cheap to catch here)
foreach ($f in @('D:\strata8gb-tools\guard.ps1', 'D:\strata8gb-tools\ring_round.ps1', 'D:\strata8gb-tools\guard_test.ps1', 'D:\strata8gb-tools\test_round.ps1', 'D:\strata8gb-tools\tier1.ps1', 'D:\strata8gb-tools\cpu_run.ps1')) {
    if (-not (Test-Path $f)) { Write-Output ('PARSE: missing ' + $f); $fail++; continue }
    $tokens = $null
    $errors = $null
    $null = [System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$tokens, [ref]$errors)
    if ($errors.Count -eq 0) { Write-Output ('0. parse OK: ' + $f) }
    else {
        $fail++
        Write-Output ('0. PARSE ERRORS in ' + $f)
        $errors | Select-Object -First 6 | ForEach-Object { Write-Output ('   line ' + $_.Extent.StartLineNumber + ': ' + $_.Message) }
    }
}

Write-Output ('AC online: ' + (Test-AcOnline))
$last = Get-LastPowerChange
if ($null -eq $last) { Write-Output 'last power source change (Kernel-Power 105): none in the System log' }
else { Write-Output ('last power source change (Kernel-Power 105): ' + $last.ToString('yyyy-MM-dd HH:mm:ss') + '  (' + [int]((Get-Date) - $last).TotalMinutes + ' min ago)') }
Write-Output ('temperatures now: cpu ' + (Get-CpuTemp) + ' C, gpu ' + (Get-GpuTemp) + ' C')

# 1. argument quoting: the program prints its arguments back as JSON
$py = 'C:\Python313\python.exe'
$code = 'import sys, json, time; print(json.dumps(sys.argv[1:])); sys.stdout.flush(); time.sleep(float(sys.argv[1]))'
$r = Start-Guarded -FilePath $py -ArgumentList @('-I', '-c', $code, '2', 'a b', 'c"d', 'e\f', '', 'x;y&z') -StdOut "$dir\guardtest.out" -StdErr "$dir\guardtest.err" -BudgetSec 60
$back = (Get-Content "$dir\guardtest.out" -Raw).Trim()
$want = '["2", "a b", "c\"d", "e\\f", "", "x;y&z"]'
Write-Output ('1. arguments back: ' + $back)
if ($back -ceq $want) { Write-Output '   quoting OK' } else { Write-Output ('   QUOTING WRONG, wanted ' + $want); $fail++ }
Write-Output ('   ended by itself: why="' + $r.why + '" code=' + $r.code + ' seconds=' + $r.seconds + ' ac_drops=' + $r.ac_drops)

# 2. the budget: a 30 s sleep with a 4 s budget must be killed
$r2 = Start-Guarded -FilePath $py -ArgumentList @('-I', '-c', $code, '30', 'budget') -StdOut "$dir\guardtest2.out" -StdErr "$dir\guardtest2.err" -BudgetSec 4
Write-Output ('2. budget 4 s on a 30 s sleep: why="' + $r2.why + '" code=' + $r2.code + ' seconds=' + $r2.seconds)
if ($r2.why -like 'BUDGET*' -and $r2.seconds -lt 12) { Write-Output '   kill OK' } else { Write-Output '   KILL FAILED'; $fail++ }
# only this test's own children: the fan stack runs Python too and is never touched (the guard kills by its own handle)
$left = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.ParentProcessId -eq $PID })
Write-Output ('   python children of this test still running: ' + $left.Count)
if ($left.Count -ne 0) { $fail++ }

# 3. the thermal stop, against limits far under the present temperatures (the kill path, not a real limit)
$r3 = Start-Guarded -FilePath $py -ArgumentList @('-I', '-c', $code, '30', 'hot') -StdOut "$dir\guardtest3.out" -StdErr "$dir\guardtest3.err" -AbortCpu 1 -AbortGpu 1 -BudgetSec 60
Write-Output ('3. limits of 1 C: why="' + $r3.why + '" seconds=' + $r3.seconds)
if ($r3.why -like 'HOT*' -and $r3.seconds -lt 12) { Write-Output '   kill OK' } else { Write-Output '   KILL FAILED'; $fail++ }

if ($fail -eq 0) { Write-Output 'GUARD TEST PASSED'; exit 0 }
Write-Output ('GUARD TEST FAILED: ' + $fail)
exit 1
