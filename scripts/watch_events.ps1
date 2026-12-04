# Event watcher: blocks until something happens, then EXITS so the harness resumes the agent immediately.
# No manual polling by the agent: launch this in the background and act on its output when it returns.
# Watches: the local event bus (others' entries), new comments on the coordination issue and the open work
# issues, and remote branch head changes (worker/agent-prem pushes).
param(
    [int]$TimeoutSec = 1800,
    [int]$EverySec = 10,
    [string]$Self = 'agent-main',
    [string]$Issues = '65,62,63,58,59'
)
$repo = 'itzrnvr/strata8gb'
$bus = 'D:\strata8gb-tools\events.jsonl'
$deadline = (Get-Date).AddSeconds($TimeoutSec)

function Bus-Count { if (Test-Path $bus) { (Get-Content $bus).Count } else { 0 } }
function Comment-Ids([string]$n) {
    try { return (& gh api "repos/$repo/issues/$n/comments" --jq '.[].id' 2>$null) } catch { return @() }
}
function Heads { try { return (& git ls-remote --heads https://github.com/$repo 2>$null | Where-Object { $_ -notmatch 'refs/heads/master$' }) } catch { return @() } }

$busBase = Bus-Count
$cBase = @{}
foreach ($n in $Issues.Split(',')) { $cBase[$n] = @(Comment-Ids $n) }
$hBase = @(Heads)
Write-Output ("watching: bus>" + $busBase + " issues " + $Issues + " heads " + $hBase.Count + " (timeout " + $TimeoutSec + "s)")

while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds $EverySec
    # 1. bus entries by others
    $now = Bus-Count
    if ($now -gt $busBase) {
        $new = Get-Content $bus | Select-Object -Skip $busBase
        $mine = $new | Where-Object { $_ -notmatch ('"who":"' + $Self + '"') }
        if ($mine) { Write-Output 'EVENT bus:'; $mine | ForEach-Object { Write-Output $_ }; exit 0 }
        $busBase = $now
    }
    # 2. new comments on the watched issues
    foreach ($n in $Issues.Split(',')) {
        $ids = @(Comment-Ids $n)
        $fresh = $ids | Where-Object { $cBase[$n] -notcontains $_ }
        if ($fresh) {
            $other = @()
            foreach ($id in $fresh) {
                $body = $null
                try { $body = (& gh api "repos/$repo/issues/comments/$id" --jq '.body' 2>$null) } catch {}
                if ($body -and $body.StartsWith('[agent-main]')) { $cBase[$n] += $id; continue }
                $other += $id
            }
            if ($other) {
                Write-Output ("EVENT comment on issue " + $n + ":")
                foreach ($id in $other) {
                    try { & gh api "repos/$repo/issues/comments/$id" --jq '"[" + .user.login + "] " + .body' 2>$null } catch {}
                }
                exit 0
            }
        }
    }
    # 3. branch head changes
    $h = @(Heads)
    if (($h -join "`n") -ne ($hBase -join "`n")) {
        Write-Output 'EVENT branch heads changed:'
        Compare-Object $hBase $h | ForEach-Object { Write-Output ($_.SideIndicator + " " + $_.InputObject) }
        exit 0
    }
}
Write-Output 'WATCH TIMEOUT: no events'
exit 2
