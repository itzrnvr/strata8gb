# Read-only follow-up forensics for the 4 Dec 2026 freezes: WER kernel reports, fan log, debugger presence.
# It changes nothing on the PC. It reads the crash dump with cdb only if a debugger is already installed.
$ErrorActionPreference = 'SilentlyContinue'
function L([string]$s) {
    $s = '' + $s
    if ($s.Length -gt 300) { $s = $s.Substring(0, 300) }
    '|' + $s
}
L ('NOW ' + (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))
$c = 999
$ts = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
if ($ts) { $c = [int][math]::Round($ts.CookedValue - 273.15) }
L ('CPU temp now ' + $c + ' C :: GPU ' + ((& nvidia-smi --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader 2>&1 | ForEach-Object { '' + $_ }) -join ' '))
L '=== FAN LOG, last 10 lines ==='
Get-Content 'D:\fanctl\fanctl.log' -Tail 10 | ForEach-Object { L $_ }
L '=== PYTHON PROCESSES ==='
Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' } | ForEach-Object { L ($_.ProcessId.ToString() + ' ' + $_.CommandLine) }
L ('right-fan parked flag present: ' + (Test-Path 'D:\FanControl\right_fan_parked.flag'))
L '=== WER KERNEL REPORTS, newest first ==='
$dirs = Get-ChildItem 'C:\ProgramData\Microsoft\Windows\WER\ReportQueue', 'C:\ProgramData\Microsoft\Windows\WER\ReportArchive' -Directory | Where-Object { $_.Name -match '^Kernel_|^BlueScreen|^LiveKernelEvent' } | Sort-Object LastWriteTime -Descending | Select-Object -First 16
if (-not $dirs) { L 'no kernel report folders found' }
foreach ($d in $dirs) {
    $f = Join-Path $d.FullName 'Report.wer'
    if (-not (Test-Path $f)) { L ($d.LastWriteTime.ToString('MM-dd HH:mm:ss') + ' :: ' + $d.Name + ' :: no Report.wer'); continue }
    $lines = Get-Content $f -Encoding Unicode
    if (-not ($lines | Where-Object { $_ -match '^EventType=' })) { $lines = Get-Content $f }
    $kv = @{}
    $lines | ForEach-Object { $i = $_.IndexOf('='); if ($i -gt 0) { $kv[$_.Substring(0, $i)] = $_.Substring($i + 1) } }
    $t = '?'
    if ($kv['EventTime']) { $t = ([datetime]::FromFileTime([int64]$kv['EventTime'])).ToString('MM-dd HH:mm:ss') }
    $sig = @()
    foreach ($n in 0..4) {
        $k = 'Sig[' + $n + '].Name'
        if ($kv[$k]) { $sig += $kv[$k] + '=' + $kv['Sig[' + $n + '].Value'] }
    }
    L ($d.LastWriteTime.ToString('MM-dd HH:mm:ss') + ' :: ' + $d.Name + ' :: ' + $kv['EventType'] + ' happened ' + $t + ' :: ' + ($sig -join ' ; '))
}
L '=== DEBUGGER AND DUMPS ==='
$dbg = @('C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\cdb.exe', 'C:\Program Files\Windows Kits\10\Debuggers\x64\cdb.exe')
foreach ($p in $dbg) { L ($p + ' :: present ' + (Test-Path $p)) }
$pkg = Get-ChildItem 'C:\Program Files\WindowsApps' -Directory -Filter 'Microsoft.WinDbg*' | Sort-Object Name -Descending | Select-Object -First 1
if ($pkg) { L ('WinDbg package ' + $pkg.FullName) } else { L 'WinDbg package: none visible' }
$dumps = Get-ChildItem 'C:\Windows\Minidump\*.dmp' | Sort-Object LastWriteTime -Descending | Select-Object -First 5
foreach ($m in $dumps) { L ('minidump ' + $m.Name + ' ' + $m.LastWriteTime.ToString('MM-dd HH:mm:ss') + ' ' + [int]($m.Length / 1KB) + ' KB') }
$cdb = $dbg | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $cdb -and $pkg) {
    $c2 = Get-ChildItem $pkg.FullName -Recurse -Filter 'cdb.exe' | Select-Object -First 1
    if ($c2) { $cdb = $c2.FullName }
}
if ($cdb -and $dumps) {
    L ('=== CDB on the newest dump, no symbol downloads, 120 s cap: ' + $cdb)
    $pr = Start-Process -FilePath $cdb -ArgumentList @('-z', $dumps[0].FullName, '-c', '!analyze -v; q') -RedirectStandardOutput 'D:\strata8gb-tools\cdb_out.txt' -RedirectStandardError 'D:\strata8gb-tools\cdb_err.txt' -PassThru -NoNewWindow
    if (-not $pr.WaitForExit(120000)) { $pr.Kill(); L 'cdb stopped at 120 s' }
    $o = Get-Content 'D:\strata8gb-tools\cdb_out.txt'
    $o | Where-Object { $_ -match '^(BUGCHECK|MODULE_NAME|IMAGE_NAME|PROCESS_NAME|FAILURE_BUCKET_ID|SYMBOL_NAME|STACK_COMMAND|OS_VERSION|EXCEPTION_CODE|FAULTING_IP|ERROR_CODE| Arg[1-4]|BUCKET_ID|DEFAULT_BUCKET_ID|READ_ADDRESS|WRITE_ADDRESS|IP_ON_HEAP|BAD_STACK|ANALYSIS_SESSION_HOST)' } | Select-Object -First 40 | ForEach-Object { L $_ }
    $i = 0
    foreach ($ln in $o) { if ($ln -match '^STACK_TEXT:') { break }; $i++ }
    if ($i -lt $o.Count) { $o[$i..([Math]::Min($i + 14, $o.Count - 1))] | ForEach-Object { L $_ } }
}
L '=== END ==='
