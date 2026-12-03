# READ-ONLY: live temperatures without the retired D:\FanControl\status.json (stale since 2 Dec 2026 12:32).
# Sources: the Windows thermal-zone performance counter, the ACPI thermal zones, and nvidia-smi.
# A reading is only trusted when it changes between two samples a few seconds apart.
param([int]$Samples = 2, [int]$GapSeconds = 3)
for ($i = 0; $i -lt $Samples; $i++) {
    if ($i -gt 0) { Start-Sleep -Seconds $GapSeconds }
    $parts = @()
    try {
        $z = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples
        $parts += ($z | ForEach-Object { '{0}={1:N1}C' -f ($_.InstanceName -replace '.*\\', ''), ($_.CookedValue - 273.15) }) -join ' '
    } catch { $parts += ('counter: ' + $_.Exception.Message) }
    try {
        $a = Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction Stop
        $parts += 'acpi: ' + (($a | ForEach-Object { '{0:N1}C' -f ($_.CurrentTemperature / 10 - 273.15) }) -join ' ')
    } catch { $parts += ('acpi: ' + $_.Exception.Message) }
    $parts += 'gpu: ' + (nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)
    Write-Output ((Get-Date -Format 'HH:mm:ss') + '  ' + ($parts -join ' | '))
}
