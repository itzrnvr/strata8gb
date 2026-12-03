# Blocks until the PC is cool enough to measure, then EXITS so the harness resumes the agent.
# CPU < 70 C and GPU < 62 C. One fan, so heat soak after long runs is real; measuring hot inflates every number.
param([int]$CpuMax = 70, [int]$GpuMax = 62, [int]$TimeoutSec = 3600, [int]$EverySec = 15)
$deadline = (Get-Date).AddSeconds($TimeoutSec)
$t = 999; $g = 999
while ((Get-Date) -lt $deadline) {
    try {
        $s = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -like '*thrm*' } | Select-Object -First 1
        if ($s) { $t = [int][math]::Round($s.CookedValue - 273.15) }
    } catch {}
    $g = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
    if ($t -lt $CpuMax -and $g -lt $GpuMax) { Write-Output ("COOL: cpu $t C, gpu $g C - safe to measure"); exit 0 }
    Start-Sleep -Seconds $EverySec
}
Write-Output ("STILL HOT after $TimeoutSec s: cpu $t C, gpu $g C")
exit 2
