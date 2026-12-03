# Read the event bus: who holds the GPU, recent PR/issue/round events.
#   powershell -File D:\strata8gb-tools\events.ps1            # last 25 events + current holder
#   powershell -File D:\strata8gb-tools\events.ps1 -N 60
param([int]$N = 25)
. D:\strata8gb-tools\bus.ps1
Write-Output ("GPU now: " + (Who-Holds-Gpu))
Show-Events $N
