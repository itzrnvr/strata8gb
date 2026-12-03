# One coordination board for strata8gb: owner, status, complexity. Updated in the same action as the labels.
$owner = 'itzrnvr'
$repo = 'itzrnvr/strata8gb'
$p = gh project create --owner $owner --title 'strata8gb coordination' --format json | ConvertFrom-Json
$num = $p.number
Write-Output ("project " + $num + " " + $p.url)
gh project field-create $num --owner $owner --name 'Owner' --data-type SINGLE_SELECT --single-select-options 'agent-main,agent-prem,worker,owner' | Out-Null
gh project field-create $num --owner $owner --name 'Status' --data-type SINGLE_SELECT --single-select-options 'ready,in-work,blocked,escalated,done' | Out-Null
gh project field-create $num --owner $owner --name 'Complexity' --data-type SINGLE_SELECT --single-select-options 'low,medium,high' | Out-Null
$fields = gh project field-list $num --owner $owner --format json | ConvertFrom-Json
function Fld([string]$n) { ($fields.fields | Where-Object { $_.name -eq $n }).id }
function Opt([string]$n, [string]$v) { (($fields.fields | Where-Object { $_.name -eq $n }).options | Where-Object { $_.name -eq $v }).id }
$items = @(
    @{ url = "https://github.com/$repo/issues/47"; o = 'agent-main'; s = 'in-work';   c = 'low' },
    @{ url = "https://github.com/$repo/issues/58"; o = 'agent-main'; s = 'blocked';   c = 'low' },
    @{ url = "https://github.com/$repo/issues/59"; o = 'agent-main'; s = 'blocked';   c = 'low' },
    @{ url = "https://github.com/$repo/issues/62"; o = 'agent-prem'; s = 'escalated'; c = 'high' },
    @{ url = "https://github.com/$repo/issues/63"; o = 'agent-prem'; s = 'escalated'; c = 'high' },
    @{ url = "https://github.com/$repo/issues/65"; o = 'agent-main'; s = 'in-work';   c = 'low' },
    @{ url = "https://github.com/$repo/pull/66";   o = 'agent-prem'; s = 'in-work';   c = 'high' }
)
foreach ($it in $items) {
    $r = gh project item-add $num --owner $owner --url $it.url --format json | ConvertFrom-Json
    gh project item-edit --id $r.id --project-id $p.id --field-id (Fld 'Owner') --single-select-option-id (Opt 'Owner' $it.o) | Out-Null
    gh project item-edit --id $r.id --project-id $p.id --field-id (Fld 'Status') --single-select-option-id (Opt 'Status' $it.s) | Out-Null
    gh project item-edit --id $r.id --project-id $p.id --field-id (Fld 'Complexity') --single-select-option-id (Opt 'Complexity' $it.c) | Out-Null
    Write-Output ("added " + $it.url + " owner=" + $it.o + " status=" + $it.s + " complexity=" + $it.c)
}
Write-Output ("BOARD " + $p.url)
