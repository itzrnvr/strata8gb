# Issue 97 — Studio proxy owns the Qwen4 engine family

## Decisions
- One `engine` key (`inkling` default, `qwen4`) and one `build_args` dispatcher; every existing endpoint and JSON key is unchanged, and the flat Inkling keys keep their names and types.
- `qwen4` merges one level on `POST /api/config`, so the current UI (which only posts flat keys) cannot wipe the block; unknown keys are ignored and an unknown `engine` value falls back to inkling.
- Family comes from the GGUF header (`general.architecture`; `qwen4exp` → qwen4, anything else → inkling). A model whose header cannot be read is listed as inkling and never dropped; `sidecar` is a bool for qwen4 (`<model>.gguf.ple-*.bin` next to it) and `null` otherwise.
- `/api/models` scans `model_dirs` recursively and caches the result for 10 s (`?fresh=1` bypasses it); `id` is the sha1 of the path.
- The guard is the pure function `guard_step(state, sample, now, running)`; the thread only samples and applies the verdict, which is what the unit tests exercise.
- A guard stop keeps `stop_reason` and drops `_want_running`, so the old 5 s crash watchdog cannot restart the engine past the 15/10/15 cooling gate; that gate runs only while a guard stop is pending.
- A watchdog crash retry passes `record=False`: it neither consumes nor unpauses the 3-start cap, so crash recovery behaves exactly as before.
- Guard restarts call `engine_start(manual=False, wait=False)` so temperature monitoring keeps running during the 60–80 s Qwen4 load; manual starts keep the blocking wait (180 s for qwen4, 30 s for Inkling).
- CPU temperature rides on the sampler's existing PowerShell call (one process, `\Thermal Zone Information(*)\Temperature`, instance `*thrm*`, K − 273.15); a sample counts for 10 s, then it is unknown and the fail-safe 3 s rule applies.
- A requested start clears the stop reason and unpauses auto restart; every start attempt (a failed `Popen` too) counts toward 3 in 30 minutes.

## Measured vs inferred
- Measured here (macOS, Python 3.13.3): 46 unittest cases pass, `py_compile` clean, and an HTTP smoke test of `/api/models`, `/api/config` (GET/POST), `/api/stats`, `/api/health` returned the contract shapes.
- Verified against the source: `--qwen4` must be argv[1] (src/main.rs:29221), the qwen4 flags (src/qwen4.rs:2462-2504), the GGUF layout (src/main.rs:3838-3883), the sidecar name (src/qwen4_ple.rs:391).
- Inferred, not measured: everything on the PC — no engine, `nvidia-smi`, thermal counter, `taskkill` or charger event was run by this worker.

## Untested risks
- The thermal-zone expression and `GetSystemPowerStatus` never ran on Windows. If the counter reads nothing, the guard stops the engine after 3 s of unknown and will not restart it (unknown is not "under 84 C"). Test round: watch `guard.cpu_c` in `/api/stats` while an engine runs.
- The guard tick is ~1.1 s plus `nvidia-smi`, and the CPU sample is only as fresh as the sampler (~2–3 s): the 3 s charger rule can fire one tick late.
- `STRATA_ENGINE_PORT` must stay 8092 as in today's external deployment, or the proxy starts the engine on 8091 and forwards to 8092.
- Managed qwen4 mode and the standalone `q4keep.ps1` / `q4serve.ps1` pair would both own the engine; run only one of them.
- A qwen4 file with a broken header is listed (and started) as Inkling. Test round: `/api/models` on the PC shows the owner's file as `qwen4` with `sidecar` true.
- The qwen4 command line is asserted by tests, not by a running process: check the manager's round with `wmic process` for `--qwen4`, `--ctx 500000`, `--mtp`, `--threads`.

## Next step
Run the guard on the PC against the real engine: confirm `guard.cpu_c` / `gpu_c` / `ac_online` in `/api/stats`, pull the charger for 2 s (expect one blip, no stop) and for 5 s (expect a stop, then an automatic restart once the engine has been gone 15 s, AC has been back 10 s and both temperatures have been under the limits for 15 s).
