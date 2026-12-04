# Guarded engine runs for the PC. Dot-source it:  . D:\strata8gb-tools\guard.ps1
#
# Written 4 Dec 2026 for the issue #79 round, after two freezes that day: the second (WIN32K_POWER_WATCHDOG_TIMEOUT)
# came right after a power source change, and the saved crash of 29 Nov did too. Until then no round script looked at
# the charger. Read-only towards the PC: it changes no power, fan or clock setting; it starts the engine and stops it.
#
#   Start-Guarded      starts a program with stdout and stderr in files and watches it once a second
#   Wait-Cool          sleeps until CPU and GPU are under a temperature (72 C between runs)
#   Wait-ChargerQuiet  sleeps until no power source change (Kernel-Power 105) in the last N minutes
#
# What stops a guarded run:
#   - the charger: AC gone for longer than -AcLossSeconds (3). Shorter drops are counted, not fatal: most are blips of
#     1 to 3 s that GPU load itself provokes. The two crashes of 28 and 29 Nov followed a loss that stayed.
#   - CPU at or above -AbortCpu (87) or GPU at or above -AbortGpu (82): one degree under the owner's stops (88 / 83).
#     Until 4 Dec 14:40 the defaults were 85 and 80 (the earlier agent's); a BasinKV prefill takes the CPU from 75 to
#     85 C in 38 s, which stopped a 32K run at 38 s.
#   - a time budget: a run past its budget is killed, not repeated.
# Nothing here uses CUDA graphs (banned on this PC).

Add-Type -AssemblyName System.Windows.Forms

function Get-GpuTemp {
    $g = 999
    try { $g = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | Select-Object -First 1) } catch {}
    return $g
}

# The GPU's SM clock in MHz. Normal under load on this PC: 1,400 to 1,530. A reading of 510 under load means a killed
# profiler left the clock locked (undo: ncu --clock-control reset); lower than 1,300 under load is thermal throttling.
function Get-GpuClock {
    $c = 0
    try { $c = [int](nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | Select-Object -First 1) } catch {}
    return $c
}

function Get-CpuTemp {
    $c = 999
    try {
        $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
        if ($s) { $c = [int][math]::Round($s.CookedValue - 273.15) }
    } catch {}
    return $c
}

# True while the PC is on AC. "Unknown" (no battery reported) counts as AC: nothing is lost, nothing is watched.
function Test-AcOnline {
    try {
        return ([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -ne [System.Windows.Forms.PowerLineStatus]::Offline)
    } catch {
        return $true
    }
}

# The newest power source change in the System log (Kernel-Power 105), or $null when the log has none.
function Get-LastPowerChange {
    $e = Get-WinEvent -FilterHashtable @{ LogName = 'System'; ProviderName = 'Microsoft-Windows-Kernel-Power'; Id = 105 } -MaxEvents 1 -ErrorAction SilentlyContinue
    if ($e) { return $e.TimeCreated }
    return $null
}

function Wait-ChargerQuiet([int]$Minutes = 5, [int]$TimeoutSec = 900) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        $last = Get-LastPowerChange
        if ($null -eq $last) { return $true }
        $age = ((Get-Date) - $last).TotalMinutes
        if ($age -ge $Minutes) { return $true }
        Start-Sleep -Seconds 15
    }
    return $false
}

# Sleeps until both temperatures are under $To. Returns $true when they are, $false at the timeout.
function Wait-Cool([int]$To = 72, [int]$CpuTo = 75, [int]$TimeoutSec = 900) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $c = Get-CpuTemp
    $g = Get-GpuTemp
    while (($c -gt $CpuTo -or $g -gt $To) -and $sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        Start-Sleep -Seconds 5
        $c = Get-CpuTemp
        $g = Get-GpuTemp
    }
    if ($c -gt $CpuTo -or $g -gt $To) { return $false }
    return $true
}

# One argument as a Windows command line wants it: the rules of the MS C runtime, which Rust's std::env::args follows
# too (the engine is a Rust program). Plain words stay plain; anything with a space, a quote or nothing at all goes in
# double quotes, with backslashes doubled before a quote.
function ConvertTo-Arg([string]$a) {
    if ($a -ne '' -and $a -notmatch '[\s"]') { return $a }
    $s = '"'
    $bs = 0
    foreach ($ch in $a.ToCharArray()) {
        if ($ch -eq [char]92) { $bs++; continue }
        if ($ch -eq [char]34) { $s += ('\' * (2 * $bs + 1)); $s += '"'; $bs = 0; continue }
        $s += ('\' * $bs)
        $s += $ch
        $bs = 0
    }
    $s += ('\' * (2 * $bs))
    $s += '"'
    return $s
}

# Starts $FilePath and watches it. Returns a hashtable: why ("" when the program ended by itself), ac_drops, the peak
# temperatures, min_clock (the lowest GPU SM clock seen while it ran, sampled with the temperatures), seconds, and the
# program's exit code. The program's output is in $StdOut and $StdErr, never in the pipeline, so nothing the engine
# prints is lost or interleaved.
function Start-Guarded {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$ArgumentList = @(),
        [Parameter(Mandatory = $true)][string]$StdOut,
        [Parameter(Mandatory = $true)][string]$StdErr,
        [int]$AbortCpu = 87,
        [int]$AbortGpu = 82,
        [int]$BudgetSec = 600,
        [int]$AcLossSeconds = 3
    )
    $argLine = ($ArgumentList | ForEach-Object { ConvertTo-Arg $_ }) -join ' '
    $p = Start-Process -FilePath $FilePath -ArgumentList $argLine -RedirectStandardOutput $StdOut -RedirectStandardError $StdErr -PassThru -NoNewWindow
    $null = $p.Handle
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $acGoneAt = $null
    $acDrops = 0
    $why = ''
    $peakCpu = 0
    $peakGpu = 0
    $c = Get-CpuTemp
    $g = Get-GpuTemp
    $minClock = 99999
    $tick = 0
    while (-not $p.HasExited) {
        Start-Sleep -Milliseconds 1000
        $tick++
        $ac = Test-AcOnline
        if (-not $ac) {
            if ($null -eq $acGoneAt) { $acGoneAt = $sw.Elapsed.TotalSeconds }
            elseif ($sw.Elapsed.TotalSeconds - $acGoneAt -gt $AcLossSeconds) {
                $why = "CHARGER: AC gone for more than $AcLossSeconds s"
                break
            }
        } else {
            if ($null -ne $acGoneAt) { $acDrops++ }
            $acGoneAt = $null
        }
        if ($tick % 3 -eq 0) {
            $c = Get-CpuTemp
            $g = Get-GpuTemp
            if ($c -gt $peakCpu) { $peakCpu = $c }
            if ($g -gt $peakGpu) { $peakGpu = $g }
            $cl = Get-GpuClock
            if ($cl -gt 0 -and $cl -lt $minClock) { $minClock = $cl }
            if ($c -ge $AbortCpu -or $g -ge $AbortGpu) {
                $why = "HOT: cpu $c C, gpu $g C"
                break
            }
        }
        if ($sw.Elapsed.TotalSeconds -gt $BudgetSec) {
            $why = "BUDGET: $BudgetSec s"
            break
        }
    }
    if ($why -ne '' -and -not $p.HasExited) {
        # the tree, not only the program: tier1.ps1 runs the engine as its child. Only this process's own tree.
        & taskkill.exe /PID $p.Id /T /F 2>&1 | Out-Null
        $null = $p.WaitForExit(10000)
    }
    $code = -1
    if ($p.HasExited) { $code = $p.ExitCode }
    if ($minClock -eq 99999) { $minClock = 0 }
    return @{ why = $why; ac_drops = $acDrops; peak_cpu = $peakCpu; peak_gpu = $peakGpu; min_clock = $minClock; seconds = [int]$sw.Elapsed.TotalSeconds; code = $code }
}
