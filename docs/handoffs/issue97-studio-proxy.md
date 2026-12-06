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
- Sensors, all in-process: one PDH query (thermal zones + two processor counters, lazy, locked) and one NVML handle (`nvmlInit_v2` + device 0). CPU temperature is the zone containing `thrm` (`\_TZ.THRM`), K − 273.15; GPU temperature is `nvmlDeviceGetTemperature`; AC is `GetSystemPowerStatus`. `guard.cpu_source`/`gpu_source` say `pdh`/`nvml` or `none`. No PowerShell anywhere in the proxy.
- The `/api/stats` GPU card is NVML too: `nvmlDeviceGetUtilizationRates`, the versioned `nvmlDeviceGetMemoryInfo_v2` (the unversioned call reports used/free swapped on this PC), `nvmlDeviceGetPowerUsage`, `nvmlDeviceGetTemperature`; same five keys and units (MiB, W, C). `nvidia-smi` runs only when the NVML setup itself fails; once NVML is up a failed read leaves the card null. `gpu_card_source` says `nvml` / `nvidia-smi` / `none`.

## Measured vs inferred
- Measured here (macOS, Python 3.13.3): 63 unittest cases pass, `py_compile` clean; off Windows `_gpu()` → `(None, "none")`, `nvml_gpu_card()` → None, and the unit test proves the card reader starts no process (`subprocess.run`/`Popen` patched to fail).
- Measured by the manager on the PC: 58 tests green at 95c65ea with no engine started, `guard_sample()` = 57.9 C / 54 C / AC True in 1.44 ms, `_cpu()` util None then 11.4; NVML card agrees with nvidia-smi (util 0/0, 29085 mW, SM 1515 MHz, 54 C, 7577 MiB of 8192).
- Verified against the source: `--qwen4` must be argv[1] (src/main.rs:29221), the qwen4 flags (src/qwen4.rs:2462-2504), the GGUF layout (src/main.rs:3838-3883), the sidecar name (src/qwen4_ple.rs:391).
- Inferred, not measured: my wrappers' Windows paths (PDH lazy open, `PdhGetFormattedCounterValue`, NVML `UTIL`/`MEM2` structs, `nvmlDeviceGetMemoryInfo_v2` version field) have not run on Windows.

## Untested risks
- My NVML card reader has never run on Windows: if the `MEM2` struct/version or a call is wrong there, the card becomes null and — by the rule — nvidia-smi does not take over. Test round: `/api/stats.gpu_card_source` must read `nvml` and `gpu` must be non-null with the same numbers as `nvidia-smi`.
- `nvml.dll` is loaded by name (System32); a driver that moves it leaves the card to nvidia-smi and `gpu_source: none`.
- `guard.cpu_source`/`gpu_source` must read `pdh`/`nvml`; if PDH fails the guard stops the engine after 3 s of unknown and will not restart it.
- `STRATA_ENGINE_PORT` must stay 8092; managed qwen4 and the standalone `q4serve.ps1`/`q4keep.ps1` pair must not both own the engine.
- A start that dies at once is still retried by the 5 s watchdog (pre-existing), so a wrong binary repeats its error in engine.log; the POST result shows it once.

## Next step
Re-run the round: with Studio open and no engine, the task list must show no `nvidia-smi` and no PowerShell, `/api/stats` must carry `gpu_card_source: nvml` with the card numbers equal to `nvidia-smi`'s, and `guard.cpu_source`/`gpu_source` must be `pdh`/`nvml`.
