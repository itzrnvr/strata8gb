# CPU-only compile check of source trees that are not on a branch: a trial merge, a worktree copy.
# For each -Tree NAME=PATH (a folder holding Cargo.toml, Cargo.lock and src/main.rs): cargo check with the CPU
# checkout's target dir, then the engine's CUDA source through NVRTC and ptxas (nvrtc_check.py, the kernels that are
# not on master). No GPU, no driver, no checkout touched. Example: a draft PR merged on top of another branch, to know
# before a round whether it still compiles there.
#   ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\tree_check.ps1 -Tree p77=D:\strata8gb-tools\trial\p77,p78=D:\strata8gb-tools\trial\p78"
param([Parameter(Mandatory = $true)][string[]]$Tree)
. D:\strata8gb-tools\bus.ps1
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
# its own target dir, emptied first: a check that reuses another tree's fingerprint proves nothing (4 Dec 2026:
# two trial trees were reported fresh in 0.01 s after a touch that did not take)

$srcs = @('--src', 'master=D:\strata8gb-tools\nvrtc\master.rs')
$bad = 0
# powershell -File hands "a,b" over as one string, so a comma list is split here
$trees = @()
foreach ($t in $Tree) { $trees += @($t.Split(',') | Where-Object { $_ -ne '' }) }
foreach ($t in $trees) {
    $name, $path = $t.Split('=', 2)
    # one emptied target dir a tree: cargo's fingerprint does not tell two folders with the same package name apart
    $target = "D:\strata8gb-tools\trial\target-$name"
    if (Test-Path $target) { Remove-Item $target -Recurse -Force -ErrorAction SilentlyContinue }
    $env:CARGO_TARGET_DIR = $target
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $o = & cargo check --release --manifest-path "$path\Cargo.toml" 2>&1 | ForEach-Object { "$_" }
    $ok = [bool]($o | Select-String 'Finished')
    $o | Select-String -Pattern 'error' -Context 0, 7 | Select-Object -First 4 | ForEach-Object { $_.Line; $_.Context.PostContext }
    $o | Select-String 'Finished|warning: unused' | Select-Object -First 3 | ForEach-Object { $_.Line }
    Write-Output ("$name cargo check: " + $(if ($ok) { 'OK' } else { 'FAILED' }) + "  (" + [int]$sw.Elapsed.TotalSeconds + " s)")
    if (-not $ok) { $bad++ }
    $srcs += @('--src', "$name=$path\src\main.rs")
}
& C:\Python313\python.exe -I D:\strata8gb-tools\nvrtc_check.py --out D:\strata8gb-tools\nvrtc\out @srcs --base master
if ($LASTEXITCODE -ne 0) { $bad++ }
Emit-Event 'cpu-check' 'agent-minmax' ('tree check ' + $(if ($bad -eq 0) { 'OK' } else { 'FAILED' }) + ' ' + ($trees -join ', '))
exit $(if ($bad -eq 0) { 0 } else { 1 })
