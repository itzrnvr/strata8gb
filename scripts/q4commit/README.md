# The commit of a verify window, checked on this Mac

`QWEN4_COMMIT` (issue #81) undoes a rejected draft by running the kept rows again through three CUDA kernels instead of
copying a snapshot back. Those kernels are PTX strings that the engine compiles at run time, and the control desk has no
GPU, so these two scripts run what can be run here. Both only read the worktree; what they build goes to `$TMPDIR`.

## `host.py`: the kernels' own text as C++

```
python3 scripts/q4commit/host.py check  <engine worktree> [--quick] [--base origin/wt/q4-hybrid8]
python3 scripts/q4commit/host.py mutate <engine worktree>
```

`extract.py` cuts `q4_gdn_conv_l2`, `q4_gdn_rec2_body`, `q4_gdn_rec2` and `q4_ple_apply` out of `src/qwen4.rs` verbatim,
from the worktree and from the base branch, and prints every line that differs between the two. `emu.cpp` compiles them
as C++ with clang, a CUDA block emulated by one OS thread a CUDA thread: `__syncthreads()` is a barrier over the block, a
warp shuffle an exchange over the warp's 32 lanes, the blocks of a grid one at a time. The full run takes about 3 minutes
(one OS thread a CUDA thread: 512 a block for the recurrence); `--quick` runs two small windows in about 10 s.

`check` compares, word for word:

- the base's kernels with `nsnap` 0, 1, 3 and T against the worktree's: outputs, states and snapshots (the switch off);
- `nsnap -1`: slot 0 against the state before the window, the outputs and the final state against the base's;
- the commit: slot 0 back, rows 0..keep-1 run again, against the state the base's kernels leave after row keep-1
  (what issue #120's snapshots hold), for every count of kept rows; the PLE history the same way.

`mutate` plants 13 defects one at a time (11 in the kernel lines, 2 in the commit's own steps: no restore, and a replay
from row 1) and counts the comparisons that fail.

The float functions are the host's (`expf`, `rsqrtf`), so this says whether the kernels' logic does what the commit
needs. It says nothing about what the card's floats compute, nor about NVRTC compiling the text.

## `pure.py`: the unit tests of `src/qwen4.rs`

```
python3 scripts/q4commit/pure.py cut    <engine worktree>
python3 scripts/q4commit/pure.py mutate <engine worktree>
```

The engine compiles for Windows only. `cut` copies the test module `commit_tests` and the pure helpers it reads verbatim
into a scratch crate and runs `cargo test` there. `mutate` plants 39 defects one at a time in the helper lines and counts
the tests that fail; a defect no test sees would mean the tests are blind to it.

## On the card

`QWEN4_COMMIT_CHECK=1` is the check in a real run: the window keeps issue #120's snapshots as well, and every commit
compares the state it replayed with the snapshot of the row it kept (`docs/handoffs/issue81-commit.md`).
