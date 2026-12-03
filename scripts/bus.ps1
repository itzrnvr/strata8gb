# Shared event bus. Dot-source it: . D:\strata8gb-tools\bus.ps1
# Every actor (manager, workers, the owner's premium agent) emits state changes here and reads it before acting.
$bus = 'D:\strata8gb-tools\events.jsonl'
function Emit-Event([string]$kind, [string]$who, [string]$what) {
    $e = @{ at = (Get-Date).ToString('o'); kind = $kind; who = $who; what = $what } | ConvertTo-Json -Compress
    Add-Content -Path $bus -Value $e -Encoding UTF8
    # push-visible notification: important transitions also go to the coordination issue, so any agent watching
    # GitHub learns immediately. A gh failure must never break a run.
    $notify = @('gpu-premium-acquire', 'gpu-premium-granted', 'gpu-premium-release', 'round-preempted', 'pr-open', 'pr-merge', 'issue-claim')
    if ($notify -contains $kind) {
        try {
            $body = "[bus] $kind | $who | $what"
            & gh issue comment 65 --repo itzrnvr/strata8gb --body $body 2>$null | Out-Null
        } catch {}
    }
}
function Show-Events([int]$n = 25) {
    if (Test-Path $bus) { Get-Content $bus -Tail $n } else { Write-Output 'no events yet' }
}
function Who-Holds-Gpu {
    $pri = 'D:\strata8gb-tools\gpu.priority'; $lock = 'D:\strata8gb-tools\gpu.lock'
    if (Test-Path $pri) { $j = Get-Content $pri -Raw | ConvertFrom-Json; return ("PREMIUM " + $j.owner) }
    if (Test-Path $lock) { $k = Get-Content $lock -Raw | ConvertFrom-Json; return ("round " + $k.owner + " " + $k.branch) }
    return 'free'
}
