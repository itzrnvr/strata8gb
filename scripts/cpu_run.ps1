# CPU-only run for a worker's CPU-RUN REQUEST (issue comment). Runs in D:\strata8gb-cpu, a separate worktree
# with its own target dir, so it never disturbs a GPU round in D:\strata8gb.
# CPU-only = cargo check / cargo build. --self-test-cpu creates a CUDA context, so it is NOT run here.
param(
    [Parameter(Mandatory = $true)][string]$Branch,
    [ValidateSet('check', 'build')][string]$Cmd = 'check',
    [string]$Owner = 'agent-main'
)
. D:\strata8gb-tools\bus.ps1
$env:PATH = 'C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;' + $env:PATH
$env:CARGO_TARGET_DIR = 'D:\strata8gb-cpu\target'
$w = 'D:\strata8gb-cpu'
$sw = [Diagnostics.Stopwatch]::StartNew()
git -C $w fetch -q origin
# detached: a named branch here would block the GPU checkout of the same branch in D:\strata8gb
git -C $w checkout -q --detach "origin/$Branch"
if ($LASTEXITCODE -ne 0) { Write-Output "CHECKOUT FAILED: $Branch"; exit 1 }
Write-Output ("cpu-run " + $Branch + "  " + (git -C $w log --oneline -n 1))
$out = & cargo $Cmd --release --manifest-path "$w\Cargo.toml" 2>&1 | ForEach-Object { "$_" }
$out | Select-String -Pattern 'error' -Context 0, 7 | Select-Object -First 4 | ForEach-Object { $_.Line; $_.Context.PostContext }
$out | Select-String 'Finished|warning: unused' | Select-Object -First 4 | ForEach-Object { $_.Line }
$ok = [bool]($out | Select-String 'Finished')
Emit-Event 'cpu-check' $Owner ($Branch + " " + $Cmd + " " + $(if ($ok) { "OK" } else { "FAILED" }))
Write-Output ("RESULT: " + $(if ($ok) { 'OK' } else { 'FAILED' }) + "  (" + [int]$sw.Elapsed.TotalSeconds + " s)")
exit $(if ($ok) { 0 } else { 1 })
