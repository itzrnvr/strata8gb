import { create } from "zustand";
import { persist } from "zustand/middleware";
import { engineAction, getConfig, getModels, getStats, postConfig, type ConfigResponse, type EngineResponse } from "./api";
import { loadedModel, normalizeProxyConfig } from "./models";
import { normalizeParams } from "./sampling";
import { DEFAULT_THEME, persistThemeMode, type ThemeMode } from "./theme";
import type { BenchRun, ChatMessage, Params, Phase, ProxyConfig, Session, Stats, StudioModel } from "./types";
import { DEFAULT_PARAMS } from "./types";

const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);

export interface TpsPoint {
  t: number;
  tps: number;
}

export type EngineOpKind = "load" | "apply" | "start" | "stop" | "reload";

/** One engine action in flight (or the last one that finished, so its error stays readable). */
export interface EngineOp {
  kind: EngineOpKind;
  /** Epoch ms of the request; the banner counts seconds from here. */
  startedAt: number;
  /** Model name for a load/apply, "engine" otherwise. */
  label: string;
  /** Model id to select when a load succeeds. */
  selectModelId?: string;
  done: boolean;
  error: string | null;
  note: string | null;
}

type EngineRequest = () => Promise<ConfigResponse | EngineResponse>;

interface StudioState {
  sessions: Session[];
  activeId: string;
  params: Params;
  /** `localStorage` key of `params`: the model id from /api/models, else the engine's model name. */
  paramsKey: string | null;
  /** Sampling choices kept per model (see lib/sampling.ts). */
  paramsByModel: Record<string, Params>;
  stats: Stats | null;
  /** Last model id the engine reported; kept so a restart does not blank the UI's model name. */
  lastModelId: string | null;
  engineUp: boolean;
  phase: Phase;
  liveTps: number;
  tpsHistory: TpsPoint[];
  bench: BenchRun[];
  centerTab: "chat" | "bench" | "config";
  /** Light, dark, or the operating system setting. */
  themeMode: ThemeMode;
  setThemeMode: (mode: ThemeMode) => void;
  showReasoning: boolean;
  systemPrompt: string;
  /** Desktop side panels. Remembered across reloads; phones use drawers instead. */
  panels: { sessions: boolean; obs: boolean };
  /** Which list the left rail shows. */
  leftTab: "sessions" | "models";
  /** Phone: the left rail is a drawer. */
  railDrawer: boolean;
  /** Composer text, kept here so switching to Bench/Config does not lose a draft. */
  draft: string;
  setDraft: (d: string) => void;
  togglePanel: (k: "sessions" | "obs") => void;
  setLeftTab: (t: "sessions" | "models") => void;
  /** Open the left rail on a tab (the drawer on phones). */
  openRail: (t: "sessions" | "models") => void;
  setRailDrawer: (open: boolean) => void;

  /** Models found on disk by the proxy's `GET /api/models`. */
  models: StudioModel[];
  modelDirs: string[];
  modelsError: string | null;
  /** An older proxy has no `/api/models`: the list stays empty and read-only. */
  modelsUnsupported: boolean;
  modelsLoading: boolean;
  selectedModelId: string | null;
  /** True once a row was clicked (or a load picked one); until then the loaded model stays selected. */
  selectedByUser: boolean;
  /** The proxy's saved config, used before the stats poll carries one. */
  engineConfig: ProxyConfig | null;
  engineOp: EngineOp | null;

  newSession: () => string;
  selectSession: (id: string) => void;
  deleteSession: (id: string) => void;
  renameSession: (id: string, title: string) => void;
  active: () => Session | undefined;
  addMessage: (sid: string, m: ChatMessage) => void;
  patchMessage: (sid: string, mid: string, patch: Partial<ChatMessage>) => void;
  /** Drop a message and everything after it (edit-and-resend). */
  truncateFrom: (sid: string, mid: string) => void;
  setParams: (p: Partial<Params>) => void;
  /** Move the live params onto another model's saved set (no-op when already there). */
  bindParams: (key: string) => void;
  setStats: (s: Stats | null) => void;
  setEngineUp: (b: boolean) => void;
  /** Poll /api/stats once and fold the answer into the store (used by the 1.5 s poll and Retry). */
  refreshStats: () => Promise<Stats | null>;
  /** True while a refresh is in flight. */
  refreshing: boolean;
  setPhase: (p: Phase) => void;
  setLiveTps: (n: number) => void;
  pushTps: (n: number) => void;
  resetTps: () => void;
  addBench: (b: BenchRun) => void;
  clearBench: () => void;
  setCenterTab: (t: "chat" | "bench" | "config") => void;
  toggleReasoning: () => void;
  setSystemPrompt: (s: string) => void;

  /** `GET /api/models`; keeps the selection when it still exists. */
  loadModels: () => Promise<void>;
  /** Fall back to (or refresh from) `GET /api/config`. */
  refreshConfig: () => Promise<ProxyConfig | null>;
  selectModel: (id: string) => void;
  /** Pick the loaded model (or the first one) when nothing valid is selected. */
  syncSelection: () => void;
  /**
   * Run an engine action and wait for the engine to answer. A start that outlives the
   * proxy's own wait is not a failure here: the UI keeps polling, because loading a
   * model takes 60 to 80 s.
   */
  runEngineOp: (kind: EngineOpKind, request: EngineRequest, opts?: { label?: string; selectModelId?: string }) => Promise<boolean>;
  dismissEngineOp: () => void;
}

/** First message -> session title: one line, no markdown noise, ~40 characters at a word edge. */
export function titleFrom(text: string): string {
  const clean = text
    .replace(/[`*_#>]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (clean.length <= 40) return clean;
  const cut = clean.slice(0, 40);
  const space = cut.lastIndexOf(" ");
  return `${(space > 24 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

function freshSession(): Session {
  const now = Date.now();
  return { id: uid(), title: "New session", messages: [], createdAt: now, updatedAt: now };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function errorText(e: unknown): string {
  const raw = e instanceof Error ? e.message : typeof e === "string" ? e : "Request failed";
  return raw.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim().slice(0, 240);
}

function normalizeParamsMap(raw: unknown): Record<string, Params> {
  if (!raw || typeof raw !== "object") return {};
  const out: Record<string, Params> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) out[k] = normalizeParams(v);
  return out;
}

export const useStudio = create<StudioState>()(
  persist(
    (set, get) => {
      const first = freshSession();
      return {
        sessions: [first],
        activeId: first.id,
        params: { ...DEFAULT_PARAMS },
        paramsKey: null,
        paramsByModel: {},
        stats: null,
        lastModelId: null,
        engineUp: false,
        refreshing: false,
        phase: "idle",
        liveTps: 0,
        tpsHistory: [],
        bench: [],
        centerTab: "chat",
        themeMode: DEFAULT_THEME,
        setThemeMode: (mode) => {
          persistThemeMode(mode);
          set({ themeMode: mode });
        },
        showReasoning: true,
        systemPrompt: "",
        panels: { sessions: true, obs: false },
        leftTab: "sessions",
        railDrawer: false,
        draft: "",
        models: [],
        modelDirs: [],
        modelsError: null,
        modelsUnsupported: false,
        modelsLoading: false,
        selectedModelId: null,
        selectedByUser: false,
        engineConfig: null,
        engineOp: null,
        setDraft: (d) => set({ draft: d }),
        togglePanel: (k) => set((st) => ({ panels: { ...st.panels, [k]: !st.panels[k] } })),
        setLeftTab: (t) => set({ leftTab: t }),
        openRail: (t) => set({ leftTab: t, railDrawer: true }),
        setRailDrawer: (open) => set({ railDrawer: open }),

        newSession: () => {
          // An untouched session is already a blank page: select it instead of stacking "New session" rows.
          const cur = get().sessions.find((s) => s.id === get().activeId);
          if (cur && cur.messages.length === 0) {
            set({ phase: "idle", liveTps: 0, tpsHistory: [] });
            return cur.id;
          }
          const s = freshSession();
          set((st) => ({ sessions: [s, ...st.sessions], activeId: s.id, phase: "idle", liveTps: 0, tpsHistory: [] }));
          return s.id;
        },
        selectSession: (id) => set({ activeId: id, phase: "idle", liveTps: 0, tpsHistory: [] }),
        deleteSession: (id) =>
          set((st) => {
            const left = st.sessions.filter((s) => s.id !== id);
            if (left.length === 0) {
              const s = freshSession();
              return { sessions: [s], activeId: s.id };
            }
            return { sessions: left, activeId: st.activeId === id ? left[0].id : st.activeId };
          }),
        renameSession: (id, title) =>
          set((st) => ({ sessions: st.sessions.map((s) => (s.id === id ? { ...s, title } : s)) })),
        active: () => get().sessions.find((s) => s.id === get().activeId),
        addMessage: (sid, m) =>
          set((st) => ({
            sessions: st.sessions.map((s) =>
              s.id === sid
                ? {
                    ...s,
                    messages: [...s.messages, m],
                    updatedAt: Date.now(),
                    title: s.messages.length === 0 && m.role === "user" ? titleFrom(m.content) : s.title,
                  }
                : s,
            ),
          })),
        patchMessage: (sid, mid, patch) =>
          set((st) => ({
            sessions: st.sessions.map((s) =>
              s.id === sid
                ? { ...s, messages: s.messages.map((m) => (m.id === mid ? { ...m, ...patch } : m)), updatedAt: Date.now() }
                : s,
            ),
          })),
        truncateFrom: (sid, mid) =>
          set((st) => ({
            sessions: st.sessions.map((s) => {
              if (s.id !== sid) return s;
              const i = s.messages.findIndex((m) => m.id === mid);
              return i < 0 ? s : { ...s, messages: s.messages.slice(0, i), updatedAt: Date.now() };
            }),
          })),
        setParams: (patch) =>
          set((st) => {
            const next: Params = { ...st.params, ...patch };
            const touchesSampler =
              "temperature" in patch ||
              "top_p" in patch ||
              "top_k" in patch ||
              "min_p" in patch ||
              "repeat_penalty" in patch ||
              "presence_penalty" in patch ||
              "frequency_penalty" in patch;
            // A hand-tuned sampler value leaves the preset; request choices (length, seed, MTP) do not.
            if (touchesSampler && patch.preset === undefined) {
              next.preset = "custom";
              next.basePreset = st.params.preset === "custom" ? (st.params.basePreset ?? "balanced") : st.params.preset;
            }
            const paramsByModel = st.paramsKey ? { ...st.paramsByModel, [st.paramsKey]: next } : st.paramsByModel;
            return { params: next, paramsByModel };
          }),
        bindParams: (key) =>
          set((st) => {
            if (st.paramsKey === key) return {};
            const paramsByModel = st.paramsKey ? { ...st.paramsByModel, [st.paramsKey]: st.params } : st.paramsByModel;
            const params = paramsByModel[key] ? normalizeParams(paramsByModel[key]) : normalizeParams(DEFAULT_PARAMS);
            return { paramsKey: key, paramsByModel, params };
          }),
        setStats: (s) => set({ stats: s }),
        setEngineUp: (b) => set({ engineUp: b }),
        refreshStats: async () => {
          set({ refreshing: true });
          try {
            const raw = await getStats();
            // One shape for every reader: the config a stats poll carries is normalized like GET /api/config.
            const s = raw ? { ...raw, config: raw.config ? normalizeProxyConfig(raw.config) : raw.config } : null;
            const reported = s?.models?.data?.[0]?.id ?? s?.engine?.model ?? null;
            set((st) => ({
              stats: s,
              engineUp: !!s?.engine_up,
              lastModelId: reported ?? st.lastModelId,
            }));
            return s;
          } finally {
            set({ refreshing: false });
          }
        },
        setPhase: (p) => set({ phase: p }),
        setLiveTps: (n) => set({ liveTps: n }),
        pushTps: (n) =>
          set((st) => {
            const t = Date.now();
            const hist = [...st.tpsHistory, { t, tps: n }].slice(-120);
            return { tpsHistory: hist, liveTps: n };
          }),
        resetTps: () => set({ tpsHistory: [], liveTps: 0 }),
        addBench: (b) => set((st) => ({ bench: [b, ...st.bench].slice(0, 100) })),
        clearBench: () => set({ bench: [] }),
        setCenterTab: (t) => set({ centerTab: t }),
        toggleReasoning: () => set((st) => ({ showReasoning: !st.showReasoning })),
        setSystemPrompt: (s) => set({ systemPrompt: s }),

        loadModels: async () => {
          set({ modelsLoading: true });
          try {
            const res = await getModels();
            if (!res.ok) {
              set({
                models: [],
                modelDirs: [],
                modelsUnsupported: res.unsupported,
                modelsError: res.error,
                modelsLoading: false,
              });
            } else {
              set({
                models: res.data.models,
                modelDirs: res.data.dirs,
                modelsError: res.data.error,
                modelsUnsupported: false,
                modelsLoading: false,
              });
            }
            get().syncSelection();
          } catch (e) {
            set({ modelsLoading: false, modelsError: errorText(e) });
          }
        },
        refreshConfig: async () => {
          const c = await getConfig();
          if (c) set({ engineConfig: c });
          return c;
        },
        selectModel: (id) => set({ selectedModelId: id, selectedByUser: true }),
        syncSelection: () =>
          set((st) => {
            const loaded = loadedModel(st.models, st.stats)?.id ?? null;
            const valid = !!st.selectedModelId && st.models.some((m) => m.id === st.selectedModelId);
            if (valid && st.selectedByUser) return {};
            const next = loaded ?? (valid ? st.selectedModelId : (st.models[0]?.id ?? null));
            return next === st.selectedModelId ? {} : { selectedModelId: next };
          }),
        dismissEngineOp: () => set({ engineOp: null }),
        runEngineOp: async (kind, request, opts) => {
          const current = get().engineOp;
          if (current && !current.done) return false;
          const startedAt = Date.now();
          const label = opts?.label ?? "engine";
          const patchOp = (patch: Partial<EngineOp>) =>
            set((st) => (st.engineOp ? { engineOp: { ...st.engineOp, ...patch } } : {}));
          set({
            engineOp: {
              kind,
              startedAt,
              label,
              selectModelId: opts?.selectModelId,
              done: false,
              error: null,
              note: null,
            },
          });

          let res: ConfigResponse | EngineResponse | null = null;
          try {
            res = await request();
          } catch (e) {
            patchOp({ done: true, error: errorText(e) });
            await get().refreshStats();
            return false;
          }

          if (kind === "stop") {
            await get().refreshStats();
            await get().refreshConfig();
            await get().loadModels();
            patchOp({ done: true, note: "Engine unloaded." });
            return true;
          }

          // The proxy's own POST can give up before a 60-80 s load finishes ("did not become
          // healthy in 30s"): say so, keep watching, and clear it if the engine comes up.
          const early =
            res && res.ok === false
              ? (res.error ?? "the proxy refused the request")
              : ((res as ConfigResponse | null)?.engine?.error ?? null);
          if (early) patchOp({ error: early });

          // The proxy's own POST can give up before a 60-80 s load finishes; keep watching.
          const deadline = Date.now() + 180_000;
          let up = false;
          for (;;) {
            await sleep(1500);
            const s = await get().refreshStats();
            if (s?.engine_up) {
              up = true;
              break;
            }
            if (Date.now() > deadline) break;
          }

          if (up) {
            await get().refreshConfig();
            await get().loadModels();
            if (opts?.selectModelId) set({ selectedModelId: opts.selectModelId, selectedByUser: true });
            const note =
              kind === "apply"
                ? "Settings saved and the engine restarted."
                : kind === "start"
                  ? "Engine started."
                  : kind === "reload"
                    ? "Engine reloaded."
                    : `Engine started with ${label}.`;
            patchOp({ done: true, error: null, note });
            return true;
          }
          patchOp({
            done: true,
            error: early ?? "The engine did not answer within 3 minutes.",
          });
          return false;
        },
      };
    },
    {
      name: "strata-studio",
      merge: (persisted, current) => {
        const p = (persisted && typeof persisted === "object" ? persisted : {}) as Partial<StudioState>;
        return {
          ...current,
          ...p,
          // Older saves miss the fields this issue added: normalize instead of spreading undefined.
          params: normalizeParams(p.params ?? current.params),
          paramsByModel: normalizeParamsMap(p.paramsByModel),
        };
      },
      partialize: (s) => ({
        sessions: s.sessions,
        activeId: s.activeId,
        params: s.params,
        paramsKey: s.paramsKey,
        paramsByModel: s.paramsByModel,
        bench: s.bench,
        themeMode: s.themeMode,
        showReasoning: s.showReasoning,
        systemPrompt: s.systemPrompt,
        lastModelId: s.lastModelId,
        panels: s.panels,
        leftTab: s.leftTab,
        selectedModelId: s.selectedModelId,
      }),
    },
  ),
);

export { uid, engineAction, postConfig };
