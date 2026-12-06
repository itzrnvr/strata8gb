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

## Stage 2 — visual/UX polish (studio-ux-worker, `perf/qwen4-studio-ux`)

### Decisions
- Chat is the only always-on column (max 42 rem ≈ 72 ch). Sessions is inline from `md`, Engine from `xl`, both remembered in the store; below those widths the same header buttons open sheets.
- `MessageItem` is memoised and no longer reads stats: model name and drafting flag arrive as props, so the 1.5 s poll cannot re-render the thread.
- SSE chunks are coalesced into one store write per animation frame while streaming.
- `ResponsiveContainer` is gone: `MiniArea` measures itself with a ResizeObserver and renders an explicit-width `AreaChart`.
- A unit lives inside its value string ("58 °C", "498k tok"), so a missing reading renders nothing rather than a stranded unit.
- Offline uses the warning tone, not destructive: an external engine restart is routine.

### Measured vs inferred
- Measured at 1440/1024/390 through a same-origin iframe harness (media queries honour the iframe width): empty state, streamed markdown (headings, table, code), hover actions, stop mid-stream, edit-and-resend, rename, confirmed delete, simulated offline + retry, both drawers.
- 60-message thread: scroll to top/bottom/mid ≤ 0.1 ms; 20 keystrokes 26.5 ms; 0 DOM mutations in the thread across 5.2 s of 1.5 s polls; console clean; no Recharts `width(-1)` warnings.
- Streaming: 1 long task / 59 ms in a 14 s run, 4 / 229 ms in a 20 s reasoning-heavy run. Not an A/B against the pre-rAF build.
- Inferred: "smooth" is judged from those numbers plus eyeballing; no frame trace was captured.

### Untested risks
- Managed Inkling never ran here: the Reuse card, DF2 labels and Load/Unload path are reasoned, not clicked.
- The live proxy sends no `external`, so Config shows the managed card for the Qwen4 engine (pre-existing, untouched).
- Reasoning effort is a native `<select>`: the dropdown is the OS menu, not the shadcn one.
- Touch targets were set in CSS but only desktop Chrome with a mouse was used.

### Next step
Test round on the PC: load Inkling and check the Reuse card, chip and Config, then one 500K-context session to size the streaming markdown cost.
