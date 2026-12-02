@echo off
rem Manager: land integration PR 20 and close the wave with measured numbers on every issue.
set R=itzrnvr/strata8gb
gh pr merge 20 --repo %R% --squash --delete-branch
gh pr close 17 --repo %R% --comment "[manager] Landed through PR 20 (integration merge with #19); closing this PR."
gh pr close 18 --repo %R% --comment "[manager] Landed through PR 20 (integration merge with #19); closing this PR."
gh issue close 10 --repo %R% --comment "[manager] Landed via PR 15 (cherry-picked 5bab73f). Measured: the pack itself is now multi-block and deterministic and the system fence is gone; the route+pack bucket did not shrink on its own because it held MoE compute time behind the barrier (see issue 11)."
gh issue close 11 --repo %R% --comment "[manager] Landed via PR 20. Measured: MoE compute for a 2K prompt went from 3.5-7 s to 53-73 ms of GPU time; 2K prefill 224 to 431-472 tok/s. Open note for a follow-up: grid.z chunks re-read weights from VRAM instead of L2."
gh issue close 14 --repo %R% --comment "[manager] Landed via PR 15 and PR 20. Measured: 2K prefill 173 to 472 tok/s; 16K prefill 436 tok/s (37.6 s). Staging is still the wall: 15.9 GB per 2K prompt moves at 3.6-3.9 GB/s in situ while the DMA bench (STRATA8GB_DMA_BENCH=1) measures 12.2 GB/s - follow-up issue filed. The pinned expert pool and its direct-DMA path are in master but default off (ordering race under async, no gain yet)."
gh issue comment 13 --repo %R% --body "[manager] Landed via PR 19. Measured on a GENERATIVE chat task (original essay, chat template, temp 0.7, 350 tokens): 22-24 tok/s vs 20.6 before; greedy path unchanged; coherent original prose. Below the 60 percent acceptance target for generative output. Soft-capping the drafter candidates (STRATA8GB_DCAP, in the branch, off by default) only inflated copy-replay acceptance (90 percent on a verbatim replay) and made no difference on generative output (20.4 and 23.8 vs 22.0 and 23.2 tok/s). Replay-style prompts are not a valid acceptance benchmark."
gh issue comment 12 --repo %R% --comment "[manager] Branch built and ran, but its phase buckets printed 0.0 (event marks did not land); the two-event span probes now in master (moe_span, dense_span) supersede them: per 2K prompt the GPU spends 53-73 ms in MoE and 15-37 ms in dense/attn/route/pack. The structural findings in the handoff stand (attention one row per block vs the reference 64-row tiles, serial conv ports) and matter at long context, where the dense section is about 16 s of the 16K prefill - filed as a follow-up."
gh issue close 16 --repo %R% --comment "[manager] Falsified by A/B: raising the cuBLAS cap to 4096x4096 left dense+attn+conv at 1545.6 ms (before 1543-1547). Branch not merged."
gh issue close 12 --repo %R% --comment "[manager] Instrumentation superseded (buckets read zero); structural port filed as a follow-up issue. Closing."
gh issue close 13 --repo %R% --comment "[manager] Landed below target (22-24 tok/s generative); remaining drafter gap filed as a follow-up."
git -C D:\strata8gb checkout -q -f master
git -C D:\strata8gb clean -fdq bench scripts
git -C D:\strata8gb pull -q origin master
git -C D:\strata8gb log --oneline -n 4
