# Strata Studio (ui/)

The browser front end for the Qwen4 / Inkling engine: sessions, streaming chat with a reasoning
disclosure, bench runs, engine and model settings, and a live metrics rail. Vite + React +
TypeScript, shadcn/ui on Base UI, Tailwind CSS 4.

```
npm install
npm run dev          # vite on :5173, /api and /v1 proxied to STRATA_UPSTREAM (default 127.0.0.1:8080)
npm run build        # tsc -b && vite build -> dist/
npm run lint         # oxlint
npm test             # node --test tests/*.test.ts
```

`dist/` is served by `server/proxy.py` in production. The proxy and the engine scripts are not
part of this front end and are unchanged by design work.

## The Claude desktop design system

The interface is built on the design kit in
[`itzrnvr/designs` → `design-systems/claude-desktop`](https://github.com/itzrnvr/designs/tree/main/design-systems/claude-desktop),
taken at commit **`6ea2207`**.

- `src/theme/tokens.css` is the kit's `design-system/css/tokens.css`, **verbatim**. Do not edit
  it; re-copy it when the kit moves.
- `src/index.css` maps those tokens onto the names shadcn/ui already uses (`--background`,
  `--primary`, `--border`, …) and sets the base type, focus and scrollbar rules. Components read
  only the mapped roles, so a token change flows through the whole app.
- The rules are in the kit's `docs/PRINCIPLES.md`, `docs/COMPONENTS.md`, `docs/CONTENT.md` and
  `docs/THEMING.md`; `showcase.html` shows every component in both modes.

Things worth keeping when you add a component:

- Grey builds the page; colour marks meaning (accent for links, selection and live state; status
  tints for success, warning and danger). One primary action per view.
- Four surfaces, numbered from darkest; cards are `--ds-surface-3` with a 1 px hairline, and only
  floating layers (menus, tooltips, the composer) get a shadow.
- Controls are 28 px tall (24 small, 40 on touch), radius 8; cards 12; the composer and popovers
  14. Spacing steps are 8 / 12 / 16 / 20 / 28.
- Interface and answers use the system sans stack: 14/20 for the interface, 15/21 for answers.
  The serif is used for the greeting only. Code and numbers use the mono stack.
- Sentence case labels, no full stops on labels; helper text is a full sentence.

## Theme modes

Dark (the default), Light and System. `data-mode` on `<html>` switches the tokens, the `.dark` class keeps
shadcn's variants in step, and `color-scheme` follows so native controls match. The choice lives
in `localStorage["strata-theme"]` and in the persisted store (`themeMode`); a small script in
`index.html` applies it before first paint, so a reload never flashes the wrong mode. System mode
listens to `prefers-color-scheme` live.

Change it from the header (the sun/moon button) or from Config → Appearance.

## Layout

```
src/index.css              tokens import, token -> shadcn mapping, base styles
src/theme/tokens.css       vendored Claude tokens (verbatim)
src/lib/theme.ts           mode resolution, storage and the <html> writer (+ tests)
src/components/ui/         shadcn primitives, restyled to the kit (button, input, tabs, …)
src/components/            shell, chat, rails, Config, Bench
tests/                     token provenance and theme-switch tests
```

## Tests

`npm test` runs Node's built-in test runner over `tests/*.test.ts` (Node 22+ strips the types,
no bundler needed):

- `theme.test.ts` — mode resolution, the three-way `<html>` write, and rejection of unknown values.
- `design-system.test.ts` — the tokens file is the generated Claude file; every `--ds-*` token the
  app reads is defined; no colour literals live outside the vendored file.

The build and lint are the other gates: `npm run build && npm run lint && npm test`.
