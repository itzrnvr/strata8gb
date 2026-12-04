# Read-only forensics after the freezes of 4 Dec 2026. Reads event logs, lists processes and startup items.
# It changes nothing on the PC: no fan, power, service, task or driver is touched. The only GPU call is an
# nvidia-smi status query.
$ErrorActionPreference = 'SilentlyContinue'
function First-Lines([string]$m, [int]$n) {
    if (-not $m) { return '' }
    $l = ($m -split "`r?`n") | Where-Object { $_.Trim() -ne '' } | Select-Object -First $n
    $s = ($l -join ' | ') -replace '\s+', ' '
    return $s
}
function Row($e, [int]$n, [bool]$withProps) {
    $t = ''
    if ($e.TimeCreated) { $t = $e.TimeCreated.ToString('MM-dd HH:mm:ss') }
    $s = $t + ' L' + $e.Level + ' ' + $e.ProviderName + ' id=' + $e.Id + ' ' + (First-Lines $e.Message $n)
    if ($withProps) {
        $p = ($e.Properties | ForEach-Object { '' + $_.Value }) -join ','
        if ($p) { $s = $s + '  PROPS=' + $p }
    }
    return $s
}
$now = Get-Date
$since = $now.AddHours(-7)
$os = Get-CimInstance Win32_OperatingSystem
$out = New-Object System.Collections.Generic.List[string]
$out.Add('NOW ' + $now.ToString('yyyy-MM-dd HH:mm:ss') + '   LAST BOOT ' + $os.LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss') + '   Windows ' + $os.Version)
$out.Add('=== GPU NOW ===')
$g = & nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm,memory.used,driver_version --format=csv,noheader 2>&1
$out.Add('nvidia-smi exit ' + $LASTEXITCODE + ' :: ' + (($g | ForEach-Object { '' + $_ }) -join ' ; '))
$c = & nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader 2>&1
$out.Add('compute apps holding the GPU now: ' + (($c | ForEach-Object { '' + $_ }) -join ' ; '))
$out.Add('=== PROCESSES NOW ===')
Get-Process | Where-Object { $_.Name -match 'strata8gb|parsec|python|node|OmenMon|fanctl|cargo|dwm|LogonUI' } | Sort-Object StartTime | ForEach-Object {
    $st = '?'
    if ($_.StartTime) { $st = $_.StartTime.ToString('HH:mm:ss') }
    $out.Add($_.Name + ' pid ' + $_.Id + ' started ' + $st)
}
$out.Add('=== STUDIO ===')
try {
    $h = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8080/api/health' -TimeoutSec 5
    $out.Add('health: ' + $h.Content)
} catch {
    $out.Add('health: not answering')
}
$out.Add('=== SYSTEM EVENTS SINCE ' + $since.ToString('MM-dd HH:mm') + ' ===')
$sys = Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $since }
$out.Add('rows total: ' + @($sys).Count)
$out.Add('-- counts by provider and level, top 25 --')
$sys | Group-Object ProviderName, Level | Sort-Object Count -Descending | Select-Object -First 25 | ForEach-Object { $out.Add('  ' + $_.Count + '  ' + $_.Name) }
$out.Add('-- critical and error rows, newest first, max 45 --')
$sys | Where-Object { $_.Level -le 2 } | Select-Object -First 45 | ForEach-Object { $out.Add((Row $_ 2 $false)) }
$out.Add('-- power, boot, shutdown, display, GPU, thermal rows, newest first, max 45 --')
$sys | Where-Object { ($_.Id -in 41, 105, 107, 4101, 6005, 6006, 6008, 12, 13, 1074, 109, 187, 506, 507, 161) -or ($_.ProviderName -match 'nvlddmkm|Display|WHEA|BugCheck|Kernel-Power|Kernel-Boot|Kernel-General|Thermal|Kernel-Processor-Power') } | Select-Object -First 45 | ForEach-Object { $out.Add((Row $_ 1 $true)) }
$out.Add('=== APPLICATION EVENTS, errors, warnings and crash ids, max 35 ===')
$app = Get-WinEvent -FilterHashtable @{ LogName = 'Application'; StartTime = $since }
$app | Where-Object { ($_.Level -le 3) -or ($_.Id -in 1000, 1001, 1002, 1005) } | Select-Object -First 35 | ForEach-Object { $out.Add((Row $_ 3 $false)) }
$out.Add('=== RELIABILITY RECORDS, max 20 ===')
Get-CimInstance Win32_ReliabilityRecords | Where-Object { $_.TimeGenerated -gt $since } | Sort-Object TimeGenerated -Descending | Select-Object -First 20 | ForEach-Object { $out.Add($_.TimeGenerated.ToString('MM-dd HH:mm:ss') + ' ' + $_.SourceName + ' id ' + $_.EventIdentifier + ' ' + $_.ProductName + ' :: ' + (First-Lines $_.Message 2)) }
$out.Add('=== DUMPS AND ERROR REPORTS, last 7h ===')
Get-ChildItem 'C:\Windows\Minidump\*.dmp' | Where-Object { $_.LastWriteTime -gt $since } | Sort-Object LastWriteTime -Descending | Select-Object -First 6 | ForEach-Object { $out.Add('minidump ' + $_.Name + ' ' + $_.LastWriteTime.ToString('MM-dd HH:mm:ss') + ' ' + [int]($_.Length / 1KB) + ' KB') }
Get-Item 'C:\Windows\MEMORY.DMP' | Where-Object { $_.LastWriteTime -gt $since } | ForEach-Object { $out.Add('MEMORY.DMP ' + $_.LastWriteTime.ToString('MM-dd HH:mm:ss')) }
Get-ChildItem 'C:\Windows\LiveKernelReports' -Recurse -Filter '*.dmp' | Where-Object { $_.LastWriteTime -gt $since } | Sort-Object LastWriteTime -Descending | Select-Object -First 8 | ForEach-Object { $out.Add('livekernel ' + $_.FullName + ' ' + $_.LastWriteTime.ToString('MM-dd HH:mm:ss') + ' ' + [int]($_.Length / 1KB) + ' KB') }
Get-ChildItem 'C:\ProgramData\Microsoft\Windows\WER\ReportArchive', 'C:\ProgramData\Microsoft\Windows\WER\ReportQueue' -Directory | Where-Object { $_.LastWriteTime -gt $since } | Sort-Object LastWriteTime | Select-Object -First 20 | ForEach-Object { $out.Add('wer ' + $_.LastWriteTime.ToString('MM-dd HH:mm:ss') + ' ' + $_.Name) }
$out.Add('=== STARTUP ITEMS, things that start our engine or use the GPU at boot ===')
Get-CimInstance Win32_StartupCommand | Where-Object { ('' + $_.Command + ' ' + $_.Name) -match 'strata8gb|proxy|fanctl|steward|watchdog|kernel-build|image-server|parsec|node' } | ForEach-Object { $out.Add($_.Location + ' :: ' + $_.Name + ' :: ' + $_.Command) }
Get-ScheduledTask | Where-Object { (($_.Actions | ForEach-Object { '' + $_.Execute + ' ' + $_.Arguments }) -join ' ; ') -match 'strata8gb|proxy|fanctl|steward|watchdog|kernel-build|image-server|parsec|oc-fan' } | ForEach-Object { $out.Add('task ' + $_.TaskPath + $_.TaskName + ' [' + $_.State + '] ' + (($_.Actions | ForEach-Object { '' + $_.Execute + ' ' + $_.Arguments }) -join ' ; ')) }
$out.Add('=== END ===')
$out | Set-Content -Path 'D:\strata8gb-tools\forensics.txt' -Encoding UTF8
$out | ForEach-Object {
    $s = '' + $_
    if ($s.Length -gt 250) { $s = $s.Substring(0, 250) }
    '|' + $s
}
