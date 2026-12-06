# Issue 111 — Studio without presets: reasoning effort and temperature, Qwen's fixed values

## Decisions
- No presets; two sampling settings (effort, temperature). `Params` keeps only temperature, max_tokens, seed, reasoning_effort, mtp, so no component can send a sampler value of its own.
- `fixedSampling(family, thinking)` is the only home of the table; `paramBody(p, family)` spreads it into every request and `fixedSamplingLine` is built from it — the panel line and the wire cannot drift.
- Temperature defaults to the model card's 1.0 (thinking on) / 0.7 (off) and changes only when the reader crosses the On/Off line; Low↔High keeps their number.
- Efforts are the model's four levels Off, Low, High, X-High; a saved `minimal`/`medium` maps to the nearest level (low/high) — the model has no such levels.
- Qwen4's seed defaults to −1 (fresh per request) — at temperature 1.0 a fixed seed makes Regenerate repeat the same answer. Inkling keeps 42.
- Inkling: no effort control, thinking counts as off, temperature 0, its old values fixed; the body says `reasoning_effort: "none"` with `enable_thinking: false` — "no reasoning" stated on the wire, a word the effort menu already allowed.
- Migration: a save that still names a preset loads as the family's defaults (the brief's Focused case); `custom` and pre-preset saves keep the temperature and seed the reader chose.
- The serving family comes from the proxy's stats (`engine_family ?? config.engine`, else qwen4) through `useEngineInfo().family`; it picks the defaults, the menu and the wire values.
- The rail's Reset is now "Reset temp" (back to the mode's default). There is no preset to return to; it also recovers a preset-era save on Inkling.
- Bench prompt buttons renamed and "Pick a preset above" reworded, so the word preset is gone from the interface; no icon, colour or decoration was added.

## Measured vs inferred
- Measured here: `npm run build` and `npm run lint` clean; `npm test` 21/21 (10 kept + 11 new in `ui/tests/sampling.test.ts`); headless Chrome against a fake same-origin proxy 37/37 at 1440/1024/390 — effort list Off/Low/High/X-High, temperature 1.00 → 0.70 on Off → 1.00 on X-High, the fixed line for both modes and Inkling, captured bodies for Qwen4 on/off and Inkling, no preset word in the page, `scrollWidth == clientWidth` at all three widths, 0 console errors.
- Inferred: no live engine or real proxy in this round; the model card's numbers are taken from the issue's table, not re-read from the card.

## Untested risks
- A preset-era save made while Inkling was served migrates with Qwen4's 1.0 (the reload merge has no family yet); the live round on a browser that used Inkling shows the number, and Reset temp fixes it.
- The server takes a sent sampler value as sent (proxy issue 110); a real thinking-off answer is where top-p 0.80 with presence penalty 1.5 shows whether the engine honours them.
- Inkling receiving `reasoning_effort: "none"`: within what the effort menu already allowed, but a live Inkling reply is the confirmation.
- The BENCH tab's body is the chat body (`runCompletion`), checked only through `paramBody` unit tests here; one bench run shows the values on the wire.

## Next step
Browser round against the live server: capture the three bodies (Qwen4 thinking on, off, Inkling), switch effort both ways and read the panel, then deploy the built `dist/` in a proxy stop/reload window.
