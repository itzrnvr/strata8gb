import { create } from "zustand";
import { persist } from "zustand/middleware";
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
  engineUp: boolean;
  phase: Phase;
  liveTps: number;
  tpsHistory: TpsPoint[];
  bench: BenchRun[];
  centerTab: "chat" | "bench" | "config";
  showReasoning: boolean;
  systemPrompt: string;

  newSession: () => string;
  selectSession: (id: string) => void;
  deleteSession: (id: string) => void;
  renameSession: (id: string, title: string) => void;
  active: () => Session | undefined;
  addMessage: (sid: string, m: ChatMessage) => void;
  patchMessage: (sid: string, mid: string, patch: Partial<ChatMessage>) => void;
  setParams: (p: Partial<Params>) => void;
  setStats: (s: Stats | null) => void;
  setEngineUp: (b: boolean) => void;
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
        engineUp: false,
        phase: "idle",
        liveTps: 0,
        tpsHistory: [],
        bench: [],
        centerTab: "chat",
        showReasoning: true,
        systemPrompt: "",

        newSession: () => {
          const s = freshSession();
          set((st) => ({ sessions: [s, ...st.sessions], activeId: s.id, phase: "idle", liveTps: 0, tpsHistory: [] }));
          return s.id;
        },
        selectSession: (id) => set({ activeId: id, phase: "idle", liveTps: 0, tpsHistory: [] }),
        deleteSession: (id) =>
          set((st) => {
            const sessions = st.sessions.filter((s) => s.id !== id);
            const activeId = st.activeId === id ? (sessions[0]?.id ?? get().newSession()) : st.activeId;
            return { sessions, activeId };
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
                    title: s.messages.length === 0 && m.role === "user" ? m.content.slice(0, 42) : s.title,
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
        setParams: (p) => set((st) => ({ params: { ...st.params, ...p } })),
        setStats: (s) => set({ stats: s }),
        setEngineUp: (b) => set({ engineUp: b }),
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
      partialize: (s) => ({ sessions: s.sessions, activeId: s.activeId, params: s.params, bench: s.bench, showReasoning: s.showReasoning, systemPrompt: s.systemPrompt }),
    },
  ),
);

export { uid };
