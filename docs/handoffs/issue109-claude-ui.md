# Issue 109 — Studio on the Claude desktop design system

## Review revision

The revised shell has one header and a centered empty composer. A fresh profile starts with metrics closed. Open metrics stays docked at 768 CSS pixels and above. Chrome checks covered seven widths and a two-turn simulated stream with reasoning replay. Screenshots use a simulated online engine. Issue #111 tracks the remaining sampling preset and effort changes.

## Original design pass

### Decisions
- Tokens are vendored verbatim as `ui/src/theme/tokens.css` from `itzrnvr/designs@6ea2207`; `src/index.css` maps them onto the shadcn names the app already uses, so no component API changed.
- The kit's `src/base.css` holds the three font stacks and the 435 interface weight; those four values are repeated in `index.css` so the token file stays byte-identical (a test checks every `--ds-*` read is defined).
- Theme is one store field (`themeMode`, default `dark`) plus `localStorage["strata-theme"]` and a pre-paint script in `index.html`; `applyTheme` writes `data-mode`, `.dark` and `color-scheme` together.
- Geist was removed: the kit ships no Anthropic fonts and asks for the system stacks. Serif stays on the greeting only; mono on code and measurements.
- Native range inputs in `SamplingControls` became the shared Base UI slider: `accent-color` on a native range ignored the palette and drew a black thumb in dark mode.
- Status colour is a tint with role text; the danger fill is used only on the destructive button. The composer keeps its normal ring when the engine is offline — the banner already carries that alarm.
- Kept `content-visibility` for long threads but added a ResizeObserver that re-pins the scroll while the reader is at the bottom: estimated heights made a restored thread land mid-page.

## Measured vs inferred
- Measured: `npm run build`, `npm run lint`, `npm test` (7/7); screenshots at 390 / 768 / 1280 / 1440 in both modes; `scrollWidth == clientWidth` at all four; theme switch live and after reload; the theme menu and the reasoning fold opened with real mouse events.
- Inferred: the kit's contrast pairs are taken as shipped, not re-measured here; no live engine was used, so the numbers in the screenshots are seeded sample text.

## Untested risks
- Real SSE streaming against the engine: the caret, per-frame writes and the new bottom pin were not run on a live answer. The streaming code is unchanged except for the observer.
- Very long sessions (100+ messages): the observer re-pins only while sticking, but the interaction with `content-visibility` estimates is not measured at that size.
- `hsl(from …)`, `color-mix` and `field-sizing-content` need a current browser; older engines fall back to unstyled swatches.
- Deployment is not part of this branch: `D:\strata8gb-ui` still serves the old build until a deploy window.

## Next step
Run one live round against the owner's Qwen4 server (stream a real answer; check caret, scroll pin and reasoning), then deploy `dist/` to `D:\strata8gb-ui` through the proxy stop/reload window.
