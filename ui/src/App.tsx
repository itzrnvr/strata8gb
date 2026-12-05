import { useEffect } from "react";
import { TooltipProvider } from "@/components/ui/tooltip";
import { StudioShell } from "@/components/StudioShell";
import { useStudio } from "@/lib/store";

export default function App() {
  const refreshStats = useStudio((s) => s.refreshStats);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      if (!alive) return;
      await refreshStats();
    };
    void poll();
    const id = setInterval(poll, 1500);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [refreshStats]);

  return (
    <TooltipProvider>
      <StudioShell />
    </TooltipProvider>
  );
}
