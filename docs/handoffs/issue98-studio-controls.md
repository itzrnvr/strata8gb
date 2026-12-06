# Issue 98 — Studio model manager, model settings and sampling controls

## Decisions
- One left column, two lists: Sessions | Models tabs in the same rail; below `md` the same tabs live in the sheet. No extra column, so 1024 keeps the chat wide and the phone keeps three header buttons.
- `lib/models.ts` normalizes `/api/models` and `/api/config` tolerantly (missing keys, bare or `{models}`/`{data}` list); an older proxy gets the read-only line instead of an error.
- `lib/sampling.ts` owns the presets and labels; `paramBody` is the one place that turns `Params` into the #96 body (seed −1 becomes a fresh seed here; `mtp` omitted for "model default").
- Defaults stay today's greedy values, labelled Focused, so Bench and saved params keep their behaviour; a saved set matching no preset becomes Custom, measured against Balanced.
- Sampling is per served model (`paramsByModel`, keyed by the `/api/models` id else the engine name) in zustand's localStorage; model-settings drafts are per selected model in `strata.model-settings.v1`.
- The proxy config is the truth for settings: the unsaved bar compares real leaf changes, Apply is enabled only when dirty, and a clean form adopts the polled config.
- Load posts exactly #97's bodies; Apply posts the full family block with `restart: true`. A stopped engine has nothing loaded, so rows show Load; the saved model is still the default selection.
- Engine operations live in the store and poll `/api/stats` for up to 180 s; the proxy's "not healthy in 30s" stays visible while the UI keeps waiting (real loads are 60–80 s), and every load shows seconds.
- The guard banner replaces the generic offline banner only when `guard.stop_reason` exists, so they never stack; Start posts `/api/engine/start` in both auto-restart states.
- Fold, never hide: Memory/Environment (Qwen4) and Advanced engine settings (Inkling) are collapsed with a one-line summary; every control stays one click away.
- Issue 111 removed the presets and Focused's greedy default: effort and temperature are the only sampling settings, everything else is Qwen's fixed value for the mode.

## Measured vs inferred
- Measured in headless Chrome against the fake same-origin proxy `evidence/issue98/harness.mjs`, driven by `check.mjs`: 36/36 checks, 0 console errors, 0 page errors at 1440×900, 1024×768 and 390×844. Evidence: `evidence/issue98/results.json`, `run.log`, screenshots `shots/{1440,1024,390}-*.png`, request bodies `requests/*.json`.
- Covered: list/search/loaded default, Load and Unload bodies, Qwen4 apply body (262144, q4_0, mtp false, 12 threads, 24 GB cache, env pair), 6-setting unsaved count, apply progress, all #96 sampling fields with a random seed ≠ −1, preset → Custom summary, `mtp` absent when default, per-model storage, Inkling body + form switch, guard banner/Start/seconds, apply and load errors, early proxy timeout then success, older-proxy and external read-only, no horizontal scroll, 0 DOM mutations in the thread over 5.2 s of polls.
- Inferred: real proxy/engine behaviour beyond the contract, the real model-folder scan, path casing, guard readings and Inkling's response to unchanged settings.

## Untested risks
- A real 60–80 s load: only the PC confirms the proxy's POST timing, the interim warning and the success line.
- Windows path matching (case/separators) decides Loaded and the default row; a miss would show Load on the loaded model.
- Apply sends the Qwen4 block without `chunk` (the proxy merge keeps it) and a cleaned `env`; confirm the process command line on the PC.
- The guard banner hides on an unknown `stop_reason.what`; the proxy's exact strings need the live check.
- External mode reads values from `GET /api/config`; a proxy without it shows defaults. A short window scrolls inside the sampling panel; touch was not tried on a phone.

## Next step
PC round: load Qwen4 and Inkling through the Models rail, watch one full 60–80 s load, apply a context/KV/MTP change and read the engine's command line, then let the guard stop it and check the banner's reason and Start.
