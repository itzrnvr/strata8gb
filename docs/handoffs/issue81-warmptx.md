# Issue #81 — the PTX cache outside the temp folder, and `--warm-ptx`

Branch `wt/q4-warmptx`, base `wt/q4-hybrid8` `5814944`. Worker-measured numbers: on this Mac only (no GPU here).

## Decisions
- **The folder is chosen by a pure function**: `ptx_cache::cache_dir(local_app_data, temp)` (`src/ptx_cache.rs:36`) gives `%LOCALAPPDATA%\strata8gb_ptx_cache` when the variable has a value, else the old place. The caller reads the environment and passes the two values, so the choice is tested on any OS.
- **The old folder is read once and copied** (`ptx_cache::load`, `:116`): a key the new folder lacks and `%TEMP%\strata8gb_ptx_cache` has is read there and written to the new folder. It saves the compile of a source whose text did not change; a changed source compiles once, as it must.
- **Key and file name as they were** (`ptx_cache::key`, `file_name`, `:25`, `:30`): FNV-1a over the source, then the arch; `<name>_<arch>_<16 hex>.ptx`.
- **`compile_or_load_ptx` returns `Ptx { bytes, path, write_err }`** (`src/main.rs:571`): a run takes `.bytes`, the switch reads the rest. The two call sites changed by that, and by taking their source from one builder each (`CudaKernels::inkling_ptx_source` `:13543`, `qwen4::resident_ptx_source` `src/qwen4.rs:8821`), which the switch calls too.
- **`--warm-ptx` makes no context**: `CudaApi::device_arch` (`src/main.rs:621`) is `cuInit`, `cuDeviceGet` and the two attribute reads `CuContextState::new` takes. No `cuCtxCreate`, stream, cuBLAS handle or model file (`warm_ptx`, `:13868`). Accepted as `strata8gb --warm-ptx` and `strata8gb --qwen4 <model> --warm-ptx`.
- **A unit test pins the compile sites** (`ptx_cache::compile_asks`, `:128`): which files of `src` call the compile, and how often. A third call site fails `cargo test` until two things are done: its source is listed in `warm_ptx`, and the counted number in the test (`the_warm_lists_every_ask_for_a_ptx`) is changed. Listed alone, the site still fails the test.
- **Results on stdout, the failure on stderr, exit 0 or 1**, as `--self-test-cuda` does. The line is made by `ptx_cache::warm_check` (`:79`) from the read-back (`warm_line`, `:150`): a test pins its five fields and the path after them.
- **A cache file that cannot be written is said** (`ptx_not_cached`, `:636`); it was silent.
- **Every source is tried, and a line prints only after the read-back** (`warm_ptx`, `src/main.rs:13868`), since the review of 7 Dec: a source that fails is collected and the next is still compiled; all failures come back joined, as `PTX WARM FAILED: ...` and exit 1 in both command forms (`src/main.rs:29322`, `:29343`).
- **A cache file is now written whole**: through a temporary file and a rename (`ptx_cache::write_whole`, `:60`), at both places a file is written (`compile_or_load_ptx`, `src/main.rs:611`, and `load`), so an engine that reads during a write gets the old file or the new one, never half of one.
- **A file with a zeroed tail is not whole** (`ptx_cache::whole`, `:53`): the PTX is text with one NUL, its last. Before, a file a crash had zeroed passed as whole, the driver refused it, and every later start failed the same way; now it is compiled again.

## Measured vs inferred
- Mac, run again after the review of 7 Dec: `cargo check --target x86_64-pc-windows-msvc --tests` ends with no error: the base's 16 warnings and no other. apitest: 76 passed, as the base (the first worker's run; it includes a file this branch's review did not change).
- Mac, a scratch crate with `src/ptx_cache.rs` by path, not committed (`target/ptx-scratch`, its `mutants.py` with it): 18 passed, 13 of them the first worker's. 19 defects planted one at a time in the lines the review changed each fail a named test; the first worker's 26 were not planted again. Nothing runs here for the lines of `main.rs`: they are type-checked only.
- Mac, the two builder functions cut out verbatim and run: their keys on `compute_86` are the base's (`keys.py`: an FNV-1a of its own over the raw strings of 5814944, joined as its two call sites join them). `strata8gb_all` `35272e057ae647d0`, `qwen4_resident` `d93fdb08b29024eb`.
- Read in NVIDIA's documentation, not measured: `nvrtcGetPTXSize` counts the trailing NULL, so a cut file fails the last-byte check; a context is made by `cuCtxCreate` after `cuInit`.
- Nothing ran on the card: no PTX was compiled here and no folder under `%LOCALAPPDATA%` was written.

## Untested risks
- **The switch on the PC, first run**: read `nvidia-smi --query-gpu=memory.used --format=csv,noheader` before and during it, and `nvidia-smi --query-compute-apps`: the warm process must not appear. A failure is `PTX WARM FAILED: <why>` on stderr and exit 1, in both command forms (`--warm-ptx` and `--qwen4 <model> --warm-ptx`), one `<why>` for each source that failed.
- **The no-NUL rule on a file of this engine**: no PTX was compiled or read here. The five CUDA texts have no `printf` and no quoted literal with a NUL escape (read), but if NVRTC's text has a NUL before its last byte, no file is ever whole: every start compiles, and `--warm-ptx` ends with `no whole file is there to read`. No GPU is needed to see it first: the two files in `%TEMP%\strata8gb_ptx_cache` must each hold one NUL, the last byte.
- **The rename on the PC**: read in the documentation of `std::fs::rename`, not run. A cache file that another program holds open without share-delete makes the write fail, said by the `ptx cache:` line as before; the first start's stderr shows it.
- **`LOCALAPPDATA` unset in a session** (an ssh shell): the cache stays in the temp folder, as before. The line prints the real folder: read it once.
- **Three control-desk scripts read `$env:TEMP\strata8gb_ptx_cache`** and will miss the new files: `q_ptx.ps1:5`, `q_tools.ps1:13`, `q_sass1.ps1:4`. They need `$env:LOCALAPPDATA`.
- **apitest does not run the new tests** (`sync.sh` includes `qwen4_api.rs` only). On the PC they run in `cargo test --bin strata8gb`: 17 more (the 18th is Unix-only and is not built there), and one reads `src\*.rs` while it runs.
- **The compile beside the server**: about 62 s of one core; NVRTC's memory use was not measured. After a build of the server's binary the reload compiles for those 62 s unless the new binary got `--warm-ptx` first.
- **Without the switch** the kernels compile and load at the same call sites as before. What differs: the folder; the copy of a file the old folder still has; the line printed when a cache file cannot be written; and since the review, the whole-file write and the refusal of a zeroed tail.

## Next step
On the PC, beside the running server: `<new exe> --warm-ptx`, twice. First about 15 s and 47 s (0.0 s for a source the old folder still has); second two lines at 0.0 s and exit 0, with both files under `%LOCALAPPDATA%\strata8gb_ptx_cache`. Then the first arm of a window loads without a compile.
