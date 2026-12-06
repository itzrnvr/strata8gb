import { useEffect, useState } from "react";

/**
 * Whole seconds since `since`, ticking once a second while `active`. Used by every
 * place that shows a load in progress, because loading a model takes 60 to 80 s.
 */
export function useElapsed(since: number | null, active: boolean): number {
  const [, tick] = useState(0);
  useEffect(() => {
    if (!active || !since) return;
    const id = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [since, active]);
  return since && active ? Math.max(0, Math.floor((Date.now() - since) / 1000)) : 0;
}
