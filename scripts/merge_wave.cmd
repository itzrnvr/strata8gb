@echo off
rem Manager merge wave: stacked branches, squash + delete-branch, in dependency order.
set R=itzrnvr/strata8gb
git -C D:\strata8gb checkout -q -f master
gh pr create --repo %R% --head wt/issue11-fused-tc --base master --title "Fused int8 tensor-core MoE for prefill (issue #11)" --body "[manager] Port of C++ moe_fused_iq: per-expert-once weight decode, mma.sync m16n8k32 with the 0x4B400000 bias, SiTU+requant and down-scatter epilogues in-kernel. Worker-authored (fusedtc-worker). Measured by manager: 2K prefill MoE compute 3.5 s to 73 ms; 2K prefill 224 to 431 tok/s; Tier 0 green, Tier 1 text gate PASS with coherent prose. Stacked on PR 15." > D:\strata8gb\pr2.txt
gh pr create --repo %R% --head wt/moe-span-prof --base master --title "Stream-ahead stager, GPU/host span probes, DMA bench, pinned pool (off) (issue #14)" --body "[manager] Fills kicked one visit ahead with DMA enqueued after the previous compute; scratch-owned schedule and a non-capturing fill closure; per-visit GPU span probes (moe_span, dense_span) and stager wait counters; DMA micro-bench (STRATA8GB_DMA_BENCH=1: 12.2 GB/s idle); pinned expert pool + direct DMA kept default-off (ordering race under async, and in-situ DMA measured 3.65 GB/s vs the bench). Measured: 2K prefill 459-478 tok/s, 16K prefill 436 tok/s (37.6 s), Tier 1 gate PASS, 16K clean. Stacked on the fused-tc PR." > D:\strata8gb\pr3.txt
gh pr create --repo %R% --head wt/issue13-sampled-drafts --base master --title "Speculative sampling with sampled drafts (issue #13)" --body "[manager] Port of C++ split/src/batch.cpp 105-119 and 186-217: drafts drawn from the drafter distribution q, accept with probability min(1, p over q), residual max(0, p minus q), GPU top-32 target candidates with one DtoH per verify window (replaces a 200k-element host sort per row). Worker-authored (drafter-worker). Measured by manager on a GENERATIVE chat task at temp 0.7: 22-24 tok/s (before 20.6), coherent original prose; greedy path unchanged; Tier 0 green. Below the 60 percent acceptance target in generative mode; replay-style prompts inflate acceptance and are not counted." > D:\strata8gb\pr4.txt
for /f "tokens=1" %%p in ('gh pr list --repo %R% --head wt/issue11-fused-tc --json number --jq ".[0].number"') do set P2=%%p
for /f "tokens=1" %%p in ('gh pr list --repo %R% --head wt/moe-span-prof --json number --jq ".[0].number"') do set P3=%%p
for /f "tokens=1" %%p in ('gh pr list --repo %R% --head wt/issue13-sampled-drafts --json number --jq ".[0].number"') do set P4=%%p
echo PRs: 15 %P2% %P3% %P4%
gh pr merge 15 --repo %R% --squash --delete-branch
gh pr merge %P2% --repo %R% --squash --delete-branch
gh pr merge %P3% --repo %R% --squash --delete-branch
gh pr merge %P4% --repo %R% --squash --delete-branch
git -C D:\strata8gb checkout -q -f master
git -C D:\strata8gb pull -q origin master
git -C D:\strata8gb log --oneline -n 5
