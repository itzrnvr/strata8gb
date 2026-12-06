# strata8gb

Single-file Rust + CUDA (NVRTC) inference engine for **Inkling 2 Mini**, built for and measured on an
RTX 3070 Ti Laptop 8 GB + Ryzen 6 6800H, Windows, WDDM, **no CUDA graphs** (banned on this machine — they hard-crash it).

Zero crates: std + Win32 FFI + runtime-loaded CUDA/cuBLAS. Model files are separate (not in this repo):
`Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf` + `inkling-dflash2-q4.pack`.

## Build

```
cargo build --release
```

## Run

```
strata8gb.exe --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --prefill-batch 256 --no-think --max-new 64 --tokens-file <ids.csv> --profile
strata8gb.exe --serve --port 8091 [options]        # OpenAI-compatible SSE server + /v1/kv endpoints
strata8gb.exe --self-test-cpu / --self-test-cuda   # full test suite (all must pass)
strata8gb.exe --warm-ptx                           # compile the CUDA kernels into the PTX cache, then exit (no model, no GPU memory)
```

KV formats: `fp16 fp8 q8_0 k8v4 q4_0`. BasinKV-style host/NVMe KV offload: `--use-basin` (WHT-INT4 host slabs,
quest/sphere index, 1M addressing). Speculative decoding: DFlash2 (`--use-df2`).

## Strata Studio (ui/)

Dark 3-pane dashboard: sessions, streaming chat (SSE + reasoning disclosure), bench presets, engine
Load/Unload/Reload + full config, and a live observability rail (TPS chart, phase, context meter, KV hit-rate,
MoE residency, DFlash2 acceptance, GPU/CPU telemetry). Built with Vite + React + shadcn/Base UI.

```
cd ui && npm install && npm run build   # dist/ is served by server/proxy.py
python ui/server/proxy.py               # 0.0.0.0:8080: static + /v1 proxy + engine manager + watchdog
```

`ui/server/ladder.py` — supervised long-context benchmark runner with thermal watchdog (CPU 88C / GPU 83C).
`ui/server/paced_run.py` — chunked paced long-context prefill (thermal pacing, no policy changes).

## Status (measured; see docs/FINAL_STATUS.md)

| workload | strata8gb | C++ reference |
|---|---|---|
| short decode | ~75 tok/s | ~45-47 |
| 2K prefill | 148 tok/s | ~672 |
| 32K prefill | 124 tok/s | - |
| 2K decode | ~22 tok/s, DF2 accept ~30% | ~39, accept ~68% |

Self-tests green. Greedy-token parity vs the C++ engine at 2K: 16/16 identical tokens.

## Layout

```
src/main.rs        the entire engine (one file)
ui/                Strata Studio (source + server scripts)
docs/              FINAL_STATUS.md, BasinKV phase-2 research notes
tools/neon-patch/  patch engine: verbatim anchor/replacement JSON + apply script
```

## Branches

- `master` — stable, measured baseline
- `perf/grouped-prefill` — grouped-quantized prefill MoE (in progress)
- `perf/drafter-accept` — DFlash2 long-context acceptance (in progress)
- `perf/pipeline-overlap` — GPU/CPU pipeline overlap (in progress)

## Workflow used

Master receives only orchestrator merges. Agents (external models or subagents) deliver
anchor/replacement patch-specs against a named snapshot; the orchestrator applies them to per-item
branches, then runs ONE build + self-test + A/B measurement round on the target hardware before merging.
