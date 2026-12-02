param()
foreach($pair in @(@(7,'status/in-worktree'),@(6,'status/in-worktree'),@(1,'status/in-worktree'),@(3,'status/in-worktree'),@(4,'status/done'))) {
  gh issue edit $pair[0] --repo itzrnvr/strata8gb --add-label $pair[1] 2>&1 | Out-Null
  Write-Output "issue $($pair[0]) -> $($pair[1])"
}
gh issue view 7 --repo itzrnvr/strata8gb --json labels --jq ".labels | map(.name) | join(chr(44))"
