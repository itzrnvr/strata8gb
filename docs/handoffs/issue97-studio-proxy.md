# Issue 97 — Studio proxy owns the Qwen4 engine family

## Decisions
- One `engine` key (`inkling` default, `qwen4`) and one `build_args` dispatcher; every existing endpoint and JSON key is unchanged, and the flat Inkling keys keep their names and types.
- `qwen4` merges one level on `POST /api/config`, so the current UI (which only posts flat keys) cannot wipe the block; unknown keys are ignored and an unknown `engine` value falls back to inkling.
- Family comes from the GGUF header (`general.architecture`; `qwen4exp` → qwen4, anything else → inkling). An unreadable header lists as inkling, never drops the model; `sidecar` is a bool for qwen4 (`<model>.gguf.ple-*.bin`) and `null` otherwise.
- `/api/models` scans `model_dirs` recursively and caches 10 s (`?fresh=1` bypasses); `id` is the sha1 of the path.
- The guard is the pure function `guard_step(state, sample, now, running)`; the loop only samples and applies the verdict, so the rules are unit-tested.
- One automatic start path: the guard loop. `_watchdog` only records why the engine is gone (`_engine_ended`), it never starts one. A crash, a kill by another program, a failed automatic launch and a guard stop all end in `guard_step`'s single gate: engine gone 15 s, AC online 10 s, CPU < 84 and GPU < 80 for 15 s, fewer than 3 automatic starts in 30 minutes.
- The reason of a non-guard end is `{"what": "ended", "detail": "engine ended after 12.3 s (exit code 3): <last line of this run's log>", "at": now}`; an adopted engine says it was already running when the proxy started.
- Only automatic starts count toward the 3-in-30 cap; a requested start (the Start button, a config restart, autostart) is always allowed and resets the budget, which lifts `auto_restart: paused`.
- At proxy start an engine that already holds the engine port is adopted instead of started again: `running` follows the port (a busy engine still accepts a connection), `managed` is false, Stop ends it by image name, and once the port closes rule 1 applies.
- Guard restarts use `engine_start(wait=False)` so sampling continues through the 60–80 s Qwen4 load; manual starts wait 180 s (qwen4) / 30 s (Inkling).
- `engine_start` refuses with `<what> is missing: <path>` before spawning or recording; a start that exits during the health wait returns `exit_code` and this run's last log line in `error`.
- Sensors, all in-process: one PDH query (thermal zones + two processor counters) and one NVML handle (temperature, utilization, memory v2, power). `guard.cpu_source`/`gpu_source` say `pdh`/`nvml` or `none`; the `/api/stats` GPU card keeps its five keys and units, with `gpu_card_source` = `nvml`/`nvidia-smi`/`none` and `nvidia-smi` only when the NVML setup fails.

## Measured vs inferred
- Measured here (macOS, Python 3.13.3): 74 unittest cases pass, `py_compile` clean, and two scripted runs with a fake `engine.sh` proved the lifecycle: exit 3 → `ended` (code + last log line) → no restart before the gates → one restart, recorded → three automatic starts → `paused` → a requested start resets the budget; and a socket-backed adopted engine stayed running while its port was open, then went `ended` and was restarted by the guard.
- Measured by the manager on the PC at 2d390d4: 63 tests green, no engine started, `guard_sample()` 1.32 ms, `_gpu()` from NVML in 0.011 ms.
- Verified against the source: `--qwen4` must be argv[1] (src/main.rs:29221), the qwen4 flags (src/qwen4.rs:2462-2504), the GGUF layout (src/main.rs:3838-3883), the sidecar name (src/qwen4_ple.rs:391).
- Inferred, not measured: the Windows side of PDH/NVML and the TCP port probe on Windows loopback.

## Untested risks
- The port probe runs on every `engine_running()` in managed mode (1–2 connects a second while adopted). On Windows loopback a refused connect is immediate; a firewall rule could delay it, so check `engine_proc.running` for the adopted engine in the round.
- Adoption treats any process holding the engine port as the engine (a loading engine does not answer `/v1/kv/status` yet). If the port is something else, the proxy will not start its engine until that port frees.
- The guard stops an adopted engine too (safety first: 88/83 C, charger) and then restarts its own; the standalone `q4serve.ps1`/`q4keep.ps1` pair must not run beside it.
- A crash loop is bounded by the cap; after three automatic starts `auto_restart` stays `paused` for 30 minutes unless someone presses Start.
- A start that dies at once still writes its error to `engine.log` on every attempt; the POST result shows it once.

## Next step
Re-run the round: with Studio open, kill the engine from Task Manager — `/api/stats` must show `stop_reason.what: ended` with the exit code and log line, then the engine must come back once the 15/10/15 gate holds; then restart the proxy while the engine runs — it must adopt it (`running: true`, `managed: false`) and start no second engine.
