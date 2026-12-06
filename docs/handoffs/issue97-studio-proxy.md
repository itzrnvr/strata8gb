# Issue 97 — Studio proxy owns the Qwen4 engine family

## Decisions
- One `engine` key (`inkling` default, `qwen4`) and one `build_args` dispatcher; every existing endpoint and JSON key is unchanged, and the flat Inkling keys keep their names and types.
- `qwen4` merges one level on `POST /api/config`, so the current UI (which only posts flat keys) cannot wipe the block; unknown keys are ignored and an unknown `engine` value falls back to inkling.
- Family comes from the GGUF header (`general.architecture`; `qwen4exp` → qwen4, anything else → inkling). An unreadable header lists as inkling, never drops the model; `sidecar` is a bool for qwen4 (`<model>.gguf.ple-*.bin`) and `null` otherwise.
- `/api/models` scans `model_dirs` recursively and caches 10 s (`?fresh=1` bypasses); `id` is the sha1 of the path.
- The guard is the pure function `guard_step(state, sample, now, running)`; the thread only samples and applies the verdict, so the rules are unit-tested.
- A guard stop keeps `stop_reason` and drops `_want_running`, so the old 5 s crash watchdog cannot restart past the 15/10/15 cooling gate; a crash retry passes `record=False` and never consumes the 3-start cap.
- Guard restarts use `engine_start(wait=False)` so sampling continues through the 60–80 s Qwen4 load; manual starts wait 180 s (qwen4) / 30 s (Inkling).
- `engine_start` checks the binary and the family's model first and refuses with `<what> is missing: <path>` before spawning or recording anything (on the PC the default binary exists, so a test could otherwise start it).
- A start that exits during the health wait returns `exit_code` and this run's last `engine.log` line in `error`; the log offset is taken at spawn so a stale line is never shown.
- Sensors, all in-process now: one PDH query (`PdhAddEnglishCounterW` on `\Thermal Zone Information(*)\Temperature`, `\Processor(_Total)\% Processor Time`, `\Processor Information(_Total)\% Processor Performance`) opened lazily under a lock, collected once per guard tick and once per sampler cycle (~1.5 ms); CPU temperature is the zone containing `thrm` (`\_TZ.THRM`), K − 273.15; GPU temperature is NVML (`nvmlInit_v2` + `nvmlDeviceGetTemperature`, ~0.003 ms); AC is `GetSystemPowerStatus` via ctypes. `guard.cpu_source`/`gpu_source` say `pdh`/`nvml` or `none`. No PowerShell and no `nvidia-smi` on the guard path; `/api/stats.gpu` (util/memory/power) still comes from one `nvidia-smi` per sampler cycle, as before.

## Measured vs inferred
- Measured here (macOS, Python 3.13.3): 58 unittest cases pass, `py_compile` clean, the HTTP smoke test shows `/api/stats.guard` with the two new source keys; `pdh_sample()`, `nvml_gpu_temp()` and `_ac_online()` all answer None and start nothing.
- Measured by the manager on the PC (their run of the ported snippet): PDH sample 1.49 ms, NVML 0.003 ms, CPU zone `_TZ.THRM` 58.9 C (`_TZ.TZ01` is not the CPU), GPU 55 C, SM 1515 MHz, 28,851 mW — against 1,714 ms per PowerShell sample and 50 ms per `nvidia-smi` sample.
- Verified against the source: `--qwen4` must be argv[1] (src/main.rs:29221), the qwen4 flags (src/qwen4.rs:2462-2504), the GGUF layout (src/main.rs:3838-3883), the sidecar name (src/qwen4_ple.rs:391).
- Inferred, not measured: my wrappers around PDH/NVML (lazy open, error handling, `PdhGetFormattedCounterValue` for utilization) have not run on Windows.

## Untested risks
- My PDH wrapper has never run on Windows: if `PdhAddEnglishCounterW` or the 8 KB array read fails there, `cpu_source` stays `none`, the guard stops the engine after 3 s of unknown and will not restart it. Test round: `guard.cpu_c`, `guard.cpu_source`, `cpu.util` in /api/stats on the first two ticks.
- The utilization path uses `PdhGetFormattedCounterValue` (the manager's snippet only exercised the array read), so `cpu.util`/`perf_pct` may read null until two collections ≥1 s apart have landed — a missing value there is cosmetic, not a guard input.
- `nvml.dll` is loaded by name (System32); a driver that moves it or denies access leaves `gpu_source: none`.
- `STRATA_ENGINE_PORT` must stay 8092; managed qwen4 and the standalone `q4serve.ps1`/`q4keep.ps1` pair must not both own the engine.
- A start that dies at once is still retried by the 5 s watchdog (pre-existing), so a wrong binary repeats its error in engine.log; the POST result shows it once.

## Next step
Re-run the manager's round: `python -m unittest` on the PC must pass with no engine in the task list, then confirm `/api/stats` shows `cpu_source: pdh`, `gpu_source: nvml`, a live `guard.cpu_c` and `cpu.util`, and no extra PowerShell process beside the engine.
