# Issue 97 — Studio proxy owns the Qwen4 engine family

## Decisions
- One `engine` key (`inkling` default, `qwen4`) and one `build_args` dispatcher; every existing endpoint and JSON key is unchanged, and the flat Inkling keys keep their names and types.
- `qwen4` merges one level on `POST /api/config`, so the current UI (which only posts flat keys) cannot wipe the block; unknown keys are ignored and an unknown `engine` value falls back to inkling.
- Family comes from the GGUF header (`general.architecture`; `qwen4exp` → qwen4, anything else → inkling). An unreadable header lists as inkling, never drops the model; `sidecar` is a bool for qwen4 (`<model>.gguf.ple-*.bin`) and `null` otherwise.
- `/api/models` scans `model_dirs` recursively and caches 10 s (`?fresh=1` bypasses); `id` is the sha1 of the path.
- The guard is the pure function `guard_step(state, sample, now, running)`; the thread only samples and applies the verdict, so the rules are unit-tested.
- A guard stop keeps `stop_reason` and drops `_want_running`, so the old 5 s crash watchdog cannot restart past the 15/10/15 cooling gate; a crash retry passes `record=False` and never consumes the 3-start cap.
- Guard restarts use `engine_start(wait=False)` so sampling continues through the 60–80 s Qwen4 load; manual starts wait 180 s (qwen4) / 30 s (Inkling).
- Fix-up: `engine_start` checks the binary and the family's model first and refuses with `<what> is missing: <path>` before spawning or recording anything — on the PC the default binary exists, so the old tests could start it.
- A start that exits during the health wait returns `exit_code` and this run's last `engine.log` line in `error`; the 10 s case the issue names is the common one, any exit during the wait gets the same treatment.
- Temperature sources: CPU rides on the sampler's existing PowerShell call (one process per ~3–4 s cycle, two `Get-Counter`s in it: `\Thermal Zone Information(*)\Temperature`, instance `*thrm*`, K − 273.15, sample valid 10 s); GPU is `nvidia-smi` once per guard tick; AC is `GetSystemPowerStatus` through ctypes, in-process, once per tick.

## Measured vs inferred
- Measured here (macOS, Python 3.13.3): 53 unittest cases pass, `py_compile` clean, an HTTP smoke test of /api/models, /api/config (GET/POST), /api/stats, /api/health, and a harmless shell-script "engine" that exits 3 — the result carried `exit_code 3` and its last log line.
- Verified against the source: `--qwen4` must be argv[1] (src/main.rs:29221), the qwen4 flags (src/qwen4.rs:2462-2504), the GGUF layout (src/main.rs:3838-3883), the sidecar name (src/qwen4_ple.rs:391).
- The manager's PC run found the one real defect here: a unit test spawned the installed engine and later made `engine_proc.managed` true. The preflight now refuses before `Popen`, and a regression test fails if `Popen` is called.
- Inferred, not measured: everything on the PC — no engine, nvidia-smi, thermal counter, taskkill or charger event was run by this worker.

## Untested risks
- The thermal-zone expression and `GetSystemPowerStatus` never ran on Windows. If the counter reads nothing, the guard stops the engine after 3 s of unknown and will not restart it (unknown is not "under 84 C"). Test round: watch `guard.cpu_c` in /api/stats.
- The guard tick is ~1.1 s plus nvidia-smi, and the CPU sample is only as fresh as the sampler (~3–4 s): the 3 s charger rule can fire one tick late.
- `STRATA_ENGINE_PORT` must stay 8092, or the proxy starts the engine on 8091 and forwards to 8092; managed mode needs the qwen4-capable `STRATA_EXE`.
- Managed qwen4 and the standalone `q4serve.ps1` / `q4keep.ps1` pair must not both own the engine.
- A start that dies at once is still retried by the 5 s watchdog (pre-existing), so a wrong binary repeats its error in engine.log; the POST result shows it once.

## Next step
Re-run the manager's round: `python -m unittest` on the PC must pass with no engine in the task list, then POST a qwen4 config and check the UI shows `exit_code` plus the last log line when the binary refuses the flags, and that `/api/stats` carries live `guard.cpu_c` / `gpu_c` / `ac_online`.
