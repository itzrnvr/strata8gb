# Issue #81 — the PTX cache outside the temp folder, and `--warm-ptx`

Branch `wt/q4-warmptx`, base `wt/q4-hybrid8` `5814944`. Worker-measured numbers: on this Mac only (no GPU here).

## Decisions
- **The folder is chosen by a pure function**: `ptx_cache::cache_dir(local_app_data, temp)` (`src/ptx_cache.rs:36`) gives `%LOCALAPPDATA%\strata8gb_ptx_cache` when the variable has a value, else the old place. The caller reads the environment and passes the two values, so the choice is tested on any OS.
- **The old folder is read once and copied** (`ptx_cache::load`, `:72`): a key the new folder lacks and `%TEMP%\strata8gb_ptx_cache` has is read there and written to the new folder. It saves the compile of a source whose text did not change; a changed source compiles once, as it must.
- **Key and file name as they were** (`ptx_cache::key`, `file_name`, `:25`, `:30`): FNV-1a over the source, then the arch; `<name>_<arch>_<16 hex>.ptx`.
- **`compile_or_load_ptx` returns `Ptx { bytes, path, write_err }`** (`src/main.rs:571`): a run takes `.bytes`, the switch reads the rest. The two call sites changed by that, and by taking their source from one builder each (`CudaKernels::inkling_ptx_source` `:13543`, `qwen4::resident_ptx_source` `src/qwen4.rs:8821`), which the switch calls too.
- **`--warm-ptx` makes no context**: `CudaApi::device_arch` (`src/main.rs:621`) is `cuInit`, `cuDeviceGet` and the two attribute reads `CuContextState::new` takes. No `cuCtxCreate`, stream, cuBLAS handle or model file (`warm_ptx`, `:13867`). Accepted as `strata8gb --warm-ptx` and `strata8gb --qwen4 <model> --warm-ptx`.
- **A unit test pins the compile sites** (`ptx_cache::compile_asks`, `:84`): which files of `src` call the compile, and how often. A third call site fails `cargo test` until it is in `warm_ptx`.
- **Results on stdout, the failure on stderr, exit 0 or 1**, as `--self-test-cuda` does. The line is made by `ptx_cache::warm_line` (`:106`): a test pins its five fields and the path after them.
- **A cache file that cannot be written is said** (`ptx_not_cached`, `:636`); it was silent.

## Measured vs inferred
- Mac: `cargo check --target x86_64-pc-windows-msvc --tests` ends with no error: the base's 16 warnings and no other. apitest: 76 passed, as the base.
- Mac, a scratch crate with `src/ptx_cache.rs` by path: its 13 unit tests pass (15 with the scratch crate's two). 26 planted defects in those lines each fail a named test; none survives.
- Mac, the two builder functions cut out verbatim and run: their keys on `compute_86` are the base's (`keys.py`: an FNV-1a of its own over the raw strings of 5814944, joined as its two call sites join them). `strata8gb_all` `35272e057ae647d0`, `qwen4_resident` `d93fdb08b29024eb`.
- Read in NVIDIA's documentation, not measured: `nvrtcGetPTXSize` counts the trailing NULL, so a cut file fails the last-byte check; a context is made by `cuCtxCreate` after `cuInit`.
- Nothing ran on the card: no PTX was compiled here and no folder under `%LOCALAPPDATA%` was written.

## Untested risks
- **The switch on the PC, first run**: read `nvidia-smi --query-gpu=memory.used --format=csv,noheader` before and during it, and `nvidia-smi --query-compute-apps`: the warm process must not appear. A failure is `PTX WARM FAILED` on stderr and exit 1.
- **`LOCALAPPDATA` unset in a session** (an ssh shell): the cache stays in the temp folder, as before. The line prints the real folder: read it once.
- **Three control-desk scripts read `$env:TEMP\strata8gb_ptx_cache`** and will miss the new files: `q_ptx.ps1:5`, `q_tools.ps1:13`, `q_sass1.ps1:4`. They need `$env:LOCALAPPDATA`.
- **apitest does not run the new tests** (`sync.sh` includes `qwen4_api.rs` only). On the PC they run in `cargo test --bin strata8gb`: 13 more, and one reads `src\*.rs` while it runs.
- **The compile beside the server**: about 62 s of one core; NVRTC's memory use was not measured. After a build of the server's binary the reload compiles for those 62 s unless the new binary got `--warm-ptx` first.
- **Without the switch** two things differ from before: the folder, and the line when a cache file cannot be written.

## Next step
On the PC, beside the running server: `<new exe> --warm-ptx`, twice. First about 15 s and 47 s (0.0 s for a source the old folder still has); second two lines at 0.0 s and exit 0, with both files under `%LOCALAPPDATA%\strata8gb_ptx_cache`. Then the first arm of a window loads without a compile.
