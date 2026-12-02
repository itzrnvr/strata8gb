import { useEffect } from "react";
import { TooltipProvider } from "@/components/ui/tooltip";
import { StudioShell } from "@/components/StudioShell";
import { useStudio } from "@/lib/store";
import { getStats } from "@/lib/api";

export default function App() {
  const setStats = useStudio((s) => s.setStats);
  const setEngineUp = useStudio((s) => s.setEngineUp);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      const s = await getStats();
      if (!alive) return;
      setStats(s);
      setEngineUp(!!s?.engine_up);
    };
    poll();
    const id = setInterval(poll, 1500);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [setStats, setEngineUp]);

  return (
    <TooltipProvider>
      <StudioShell />
    </TooltipProvider>
  );
}
