import { create } from "zustand";
import { persist } from "zustand/middleware";
import { getStats } from "./api";
import type { BenchRun, ChatMessage, Params, Phase, Session, Stats } from "./types";
import { DEFAULT_PARAMS } from "./types";

const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);

export interface TpsPoint {
  t: number;
  tps: number;
}

interface StudioState {
  sessions: Session[];
  activeId: string;
  params: Params;
  stats: Stats | null;
  /** Last model id the engine reported; kept so a restart does not blank the UI's model name. */
  lastModelId: string | null;
  engineUp: boolean;
  phase: Phase;
  liveTps: number;
  tpsHistory: TpsPoint[];
  bench: BenchRun[];
  centerTab: "chat" | "bench" | "config";
  showReasoning: boolean;
  systemPrompt: string;
  /** Desktop side panels. Remembered across reloads; phones use drawers instead. */
  panels: { sessions: boolean; obs: boolean };
  /** Composer text, kept here so switching to Bench/Config does not lose a draft. */
  draft: string;
  setDraft: (d: string) => void;
  togglePanel: (k: "sessions" | "obs") => void;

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

export const useStudio = create<StudioState>()(
  persist(
    (set, get) => {
      const first = freshSession();
      return {
        sessions: [first],
        activeId: first.id,
        params: { ...DEFAULT_PARAMS },
        stats: null,
        lastModelId: null,
        engineUp: false,
        refreshing: false,
        phase: "idle",
        liveTps: 0,
        tpsHistory: [],
        bench: [],
        centerTab: "chat",
        showReasoning: true,
        systemPrompt: "",
        panels: { sessions: true, obs: true },
        draft: "",
        setDraft: (d) => set({ draft: d }),
        togglePanel: (k) => set((st) => ({ panels: { ...st.panels, [k]: !st.panels[k] } })),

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
        setParams: (p) => set((st) => ({ params: { ...st.params, ...p } })),
        setStats: (s) => set({ stats: s }),
        setEngineUp: (b) => set({ engineUp: b }),
        refreshStats: async () => {
          set({ refreshing: true });
          try {
            const s = await getStats();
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
      };
    },
    {
      name: "strata-studio",
      partialize: (s) => ({ sessions: s.sessions, activeId: s.activeId, params: s.params, bench: s.bench, showReasoning: s.showReasoning, systemPrompt: s.systemPrompt, lastModelId: s.lastModelId, panels: s.panels }),
    },
  ),
);

export { uid };
