# Issue 81 — Studio UX stage 1 (correctness)

## Decisions
- One derivation point: `ui/src/lib/engineInfo.ts` (`useEngineInfo`) turns `/api/stats` into model id, display name, chip, external flag, max context, KV format, MTP/session-cache capability. Every label imports it; no component knows a model name.
- Name lookup is a two-entry map (`qwen4-35b-a3b`, `inkling*`); unknown ids print raw. Managed Inkling names come from the status `model` file stem, so managed mode keeps showing "Inkling 2 Mini · IQ3_M".
- Proxy is the authority: `external`, `engine_port`, `engine_base`, `config_source`, `models` (only fetched in external mode) added to `/api/stats`; `external`/`engine_port` added to `/api/health`. External `/api/stats.config` is `null` because the stored config describes no live process.
- Capability, not value: the rail hides parked sessions/checkpoints/prefix rows unless the engine reports a reusable cache (`session_reuse`, `zha_enabled`, non-empty arrays or non-zero prefix counters).
- `mtp` field presence (Qwen4) switches the drafter card to "MTP drafting" and the message badge to `mtp`; absent (Inkling) keeps "DFlash2"/`df2`.
- Markdown via `react-markdown` + `remark-gfm`, no `rehype-raw`: HTML in model output stays text. User bubbles stay verbatim (not markdown) so what the user typed is what is shown.
- Last reported model id is remembered in the store so an engine restart does not blank the chip mid-session.

## Measured vs inferred
- Measured against the live Qwen4 engine (via the PC proxy): `/v1/kv/status` fields (`model`, `max_context` 500000, `kv_format` "K q8_0 / V q8_0", `mtp`, `moe_gpu_slots`/`moe_total_experts`), `/v1/models` (`id`, `created`, `max_model_len`), token-by-token SSE through the Vite proxy, streamed markdown answer, code block + Copy, Config card, offline banner, 502 error + Retry (shim), mobile 390x844.
- Managed mode was verified only against a simulated Inkling payload (fault shim, no Inkling engine on this Mac): chip, title, Load/Unload/Reload, path fields, prefix/parked rows all still render.
- Proxy managed path: read, not run (no `strata8gb.exe` here).
- Inferred: Qwen4 accept-rate = `dflash2_accepted / dflash2_drafts` (same arithmetic as before, relabelled).

## Untested risks
- Real managed Inkling engine never polled: a field the shim did not send would surface as a missing row or a dash. Test round: load Inkling, check chip/footer/rail.
- `STRATA_ENGINE_HOST` is new; the PC deployment still runs `127.0.0.1`, so nothing changes there unless set.
- Markdown re-parses on every SSE chunk; a 512-token answer stayed smooth here but a very long answer may cost CPU.
- Recharts logs `width(-1)` warnings on every stats poll (pre-existing, not fixed).

## Next step
Visual-polish pass: message spacing, heading scale (h1–h3 read too similar), the Config card's double gap, the offline rail's "— tok" label, and the user bubble's literal `**` next to rendered assistant markdown.
