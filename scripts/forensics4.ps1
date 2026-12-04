# Read-only: run the installed debugger on the newest crash dump with local symbols only. Changes nothing.
$ErrorActionPreference = 'SilentlyContinue'
function L([string]$s) {
    $s = '' + $s
    if ($s.Length -gt 300) { $s = $s.Substring(0, 300) }
    '|' + $s
}
$cdb = 'C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\cdb.exe'
$dump = (Get-ChildItem 'C:\Windows\Minidump\*.dmp' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
$sym = ''
foreach ($d in 'C:\symbols', 'C:\ProgramData\dbg\sym', 'C:\symcache') {
    if (Test-Path $d) { $sym = $d; break }
}
$env:_NT_SYMBOL_PATH = $sym
L ('NOW ' + (Get-Date).ToString('yyyy-MM-dd HH:mm:ss') + ' :: dump ' + $dump + ' :: symbols: "' + $sym + '" local only')
$pr = Start-Process -FilePath $cdb -ArgumentList @('-z', $dump, '-cf', 'D:\strata8gb-tools\cdb_cmds.txt', '-logo', 'D:\strata8gb-tools\cdb_full.txt') -PassThru -NoNewWindow -RedirectStandardOutput 'D:\strata8gb-tools\cdb_out.txt' -RedirectStandardError 'D:\strata8gb-tools\cdb_err.txt'
if (-not $pr.WaitForExit(150000)) { $pr.Kill(); L 'cdb stopped at 150 s' } else { L ('cdb exit code ' + $pr.ExitCode) }
$o = Get-Content 'D:\strata8gb-tools\cdb_full.txt'
L ('log lines: ' + @($o).Count)
$o | Where-Object { $_ -match '^(BUGCHECK_CODE|BUGCHECK_P[1-4]|MODULE_NAME|IMAGE_NAME|PROCESS_NAME|FAILURE_BUCKET_ID|SYMBOL_NAME|STACK_COMMAND| Arg[1-4]|FOLLOWUP_NAME|IMAGE_VERSION|EXCEPTION_CODE)' } | Select-Object -First 24 | ForEach-Object { L $_ }
$i = 0
foreach ($ln in $o) { if ($ln -match '^STACK_TEXT:') { break }; $i++ }
if ($i -lt $o.Count) { $o[$i..([Math]::Min($i + 16, $o.Count - 1))] | ForEach-Object { L $_ } }
$a = 0
foreach ($ln in $o) { if ($ln -match '====POWER THREAD====') { break }; $a++ }
$b = 0
foreach ($ln in $o) { if ($ln -match '====DONE====') { break }; $b++ }
L ('power thread section: ' + ($b - $a - 1) + ' lines')
if ($a -lt $b -and $a -lt $o.Count) { $o[($a + 1)..([Math]::Min($b - 1, $a + 80))] | ForEach-Object { L $_ } }
L '=== END ==='
