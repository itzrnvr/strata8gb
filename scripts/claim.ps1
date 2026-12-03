# ATOMIC issue claim. The file is the authority; GitHub labels/comments are a mirror, not the lock.
# Two agents reading "free" at the same moment cannot both win: creation is CreateNew (fails if it exists).
#   -Claim   : take an issue. Refuses if a fresh claim by another owner exists. Stale (> -TtlMin) may be taken.
#   -Renew   : heartbeat, holder only. Agents renew at every round or every ~20 min of work.
#   -Release : holder only.
#   -Status  : list all claims.
# Emits bus events and mirrors to the issue (comment + label) best-effort; a gh failure never blocks a claim.
param(
    [int]$Issue = 0,
    [ValidateSet('Claim', 'Renew', 'Release', 'Status')][string]$Action = 'Status',
    [string]$Owner = 'agent-main',
    [string]$Branch = '',
    [int]$TtlMin = 60
)
. D:\strata8gb-tools\bus.ps1
$dir = 'D:\strata8gb-tools\claims'
if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
$f = Join-Path $dir ("issue-" + $Issue + ".json")

function Read-Claim {
    if (Test-Path $f) { try { return (Get-Content $f -Raw | ConvertFrom-Json) } catch { return $null } }
    return $null
}
function Mirror([string]$text) {
    try { & gh issue comment $Issue --repo itzrnvr/strata8gb --body $text 2>$null | Out-Null } catch {}
}

if ($Action -ne 'Status' -and $Issue -le 0) { Write-Output 'Issue number required'; exit 1 }
if ($Action -eq 'Status') {
    Get-ChildItem $dir -Filter 'issue-*.json' | ForEach-Object {
        $j = Get-Content $_.FullName -Raw | ConvertFrom-Json
        $age = [int]((Get-Date) - [datetime]$j.at).TotalMinutes
        Write-Output ("issue " + $j.issue + "  owner=" + $j.owner + "  branch=" + $j.branch + "  age=" + $age + " min" + $(if ($age -ge $TtlMin) { "  STALE" } else { "" }))
    }
    if (-not (Get-ChildItem $dir -Filter 'issue-*.json')) { Write-Output 'no claims' }
    exit 0
}

$j = Read-Claim
if ($Action -eq 'Claim') {
    if ($j) {
        $age = ((Get-Date) - [datetime]$j.at).TotalMinutes
        if ($j.owner -eq $Owner) { Write-Output ("ALREADY YOURS: issue " + $Issue + " (renew to heartbeat)"); exit 0 }
        if ($age -lt $TtlMin) {
            Write-Output ("REFUSED: issue " + $Issue + " is claimed by " + $j.owner + " (" + $j.branch + "), " + [int]$age + " min ago. Pick another issue or ask on #65.")
            exit 1
        }
        Write-Output ("claim by " + $j.owner + " is STALE (" + [int]$age + " min); taking over")
        Remove-Item $f -Force
    }
    try {
        $fs = [System.IO.File]::Open($f, 'CreateNew', 'Write', 'None')
        $w = New-Object System.IO.StreamWriter($fs)
        $w.Write((@{ issue = $Issue; owner = $Owner; branch = $Branch; at = (Get-Date).ToString('o') } | ConvertTo-Json))
        $w.Close()
    } catch {
        Write-Output ("REFUSED: lost the race for issue " + $Issue + "; another agent created the claim first")
        exit 1
    }
    Emit-Event 'issue-claim' $Owner ("issue " + $Issue + " " + $Branch)
    Mirror ("[claim] " + $Owner + " claimed issue " + $Issue + " (branch " + $Branch + "). Atomic claim file is the authority; another agent cannot take it until release or " + $TtlMin + " min without a heartbeat.")
    try { & gh issue edit $Issue --repo itzrnvr/strata8gb --add-label 'status/in-worktree' 2>$null | Out-Null } catch {}
    Write-Output ("CLAIMED issue " + $Issue + " by " + $Owner)
    exit 0
}

if (-not $j) { Write-Output ("no claim on issue " + $Issue); exit 1 }
if ($j.owner -ne $Owner) { Write-Output ("REFUSED: claim belongs to " + $j.owner + ", not " + $Owner); exit 1 }
if ($Action -eq 'Renew') {
    $j.at = (Get-Date).ToString('o')
    $j | ConvertTo-Json | Set-Content $f
    Write-Output ("renewed issue " + $Issue + " by " + $Owner)
    exit 0
}
if ($Action -eq 'Release') {
    Remove-Item $f -Force
    Emit-Event 'issue-release' $Owner ("issue " + $Issue)
    Mirror ("[claim] " + $Owner + " released issue " + $Issue + "; it is free to claim.")
    Write-Output ("RELEASED issue " + $Issue + " by " + $Owner)
    exit 0
}
