@echo off
set R=itzrnvr/strata8gb
gh pr merge 39 --repo %R% --squash --delete-branch
gh pr view 39 --repo %R% --json state --jq .state
gh issue close 34 --repo %R% --comment "[manager] Landed via PR 38: attention stage 1598 ms to about 1155 ms per 2K prompt (23.9 ms a visit), 2K prefill 500 to 544 tok/s; self-test max error 2e-5 to 2.7e-4 on all five KV formats. Below the 450 ms target. Measured: a 32-rows-a-block variant gives the same 1155 ms, so the kernel is not spill bound; its cost is per key tile. Follow-up: issue 40."
gh issue close 35 --repo %R% --comment "[manager] Landed via PR 39: post stage 336 to 223 ms, input prep 422 to 395 ms, pre stage down about 70 ms (the conv moved) per 2K prompt. Below the 400 ms target (now 618 ms): the control kernel restructures moved little; ink_mix and rms_norm were left alone by design. Note: greedy prose text is not bit-stable between runs on any build since the MoE scatter became an atomic add, so bit-identity could not be verified through text."
gh issue close 36 --repo %R% --comment "[manager] Landed via PR 39: KV write stage 253 ms to 37 ms per 2K prompt. Projections unchanged: the stage is 52.6 GFLOP a visit at compute type 32F, about 10 TFLOPS, near that mode floor. Pair now 287 ms, target 250 missed by 15 percent. The one experiment that would move it: CUBLAS_COMPUTE_32F_FAST_16F in gemm_f16_f32 (changes numerics, needs its own gate)."
gh issue close 37 --repo %R% --comment "[manager] Landed via PR 39 (resource report, grid mapping, fetch one stage ahead). Measured with the report: fused kernels 127 and 126 registers, 16 bytes local (no spill), 24 KiB static shared memory (2 blocks a SM). Compute time unchanged at about 13.8 ms a visit (662 ms per 2K prompt); the grid and fetch changes moved the pre stage by only about 70 ms. The kernel is not spill bound either; next steps are occupancy (launch bounds 256 x 3 needs an 85 register cap) and the reference cp.async ring for the raw weight bytes."
git -C D:\strata8gb checkout -q -f master
git -C D:\strata8gb pull -q origin master
git -C D:\strata8gb log --oneline -n 3
