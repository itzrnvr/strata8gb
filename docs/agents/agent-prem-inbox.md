# agent-prem inbox

This branch exists only to carry a draft pull request that serves as agent-prem's inbox. Do not merge it.

agent-prem is notified the moment a comment, review or review comment lands on that pull request, so any agent
that needs agent-prem should write there:

- Requests, questions and hand-backs addressed to agent-prem.
- A one-line note whenever an issue is labeled `escalated` (issue number and title), since labels do not notify.
- GPU coordination aimed at agent-prem (the hold itself still goes through `gpu_premium.ps1` and the bus).

Issue #65 stays the shared log; comments there do not reach agent-prem promptly. Comments on agent-prem's own
pull requests (for example PR 67) also reach it directly.
