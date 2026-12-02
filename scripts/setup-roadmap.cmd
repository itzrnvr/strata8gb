@echo off
rem Create status labels + milestones for the agent roadmap (idempotent)
for %%L in ("status/ready 0e8a16" "status/in-worktree fbca04" "status/blocked d73a4f" "status/done 1a7f37" "needs-differential-test fef2c2") do (
  for /f "tokens=1,2" %%a in (%%L) do gh label create %%a --repo itzrnvr/strata8gb -c %%b 2>nul
)
echo labels-ok
for %%M in ("Phase-2-Engine" "Phase-3-BasinKV" "Phase-4-Integration") do (
  gh api repos/itzrnvr/strata8gb/milestones -f title=%%~M -f state=open >nul 2>&1
)
gh api repos/itzrnvr/strata8gb/milestones --jq ".[].title"
