import { useEffect } from "react";
import { TooltipProvider } from "@/components/ui/tooltip";
import { StudioShell } from "@/components/StudioShell";
import { useStudio } from "@/lib/store";
import { applyTheme } from "@/lib/theme";

export default function App() {
  const refreshStats = useStudio((s) => s.refreshStats);
  const themeMode = useStudio((s) => s.themeMode);

  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const loop = async () => {
      if (!alive) return;
      try {
        await refreshStats();
      } finally {
        if (alive) {
          const st = useStudio.getState().stats;
          const active = !!(st?.engine?.busy || st?.live_requests?.active);
          timer = setTimeout(loop, active ? 750 : 1500);
        }
      }
    };
    void loop();
    return () => {
      alive = false;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [refreshStats]);

  /* Light, dark or the system setting. index.html applies the same value before first paint. */
  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      applyTheme(document.documentElement, themeMode, media.matches);
    };
    apply();
    if (themeMode !== "system") return;
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, [themeMode]);

  return (
    <TooltipProvider>
      <StudioShell />
    </TooltipProvider>
  );
}
