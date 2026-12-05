import { useState } from "react";
import { Plus, MessageSquare, Trash2, Pencil, Check, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Input } from "@/components/ui/input";
import { useStudio } from "@/lib/store";
import { cn } from "cn";

export function SessionsRail({ onNavigate }: { onNavigate?: () => void }) {
  const sessions = useStudio((s) => s.sessions);
  const activeId = useStudio((s) => s.activeId);
  const newSession = useStudio((s) => s.newSession);
  const selectSession = useStudio((s) => s.selectSession);
  const deleteSession = useStudio((s) => s.deleteSession);
  const renameSession = useStudio((s) => s.renameSession);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");

  return (
    <div className="flex h-full w-full flex-col border-r border-border/60 bg-sidebar/40 max-md:border-r-0">
      <div className="p-3">
        <Button onClick={() => newSession()} className="w-full justify-start gap-2" size="sm">
          <Plus className="size-4" /> New session
        </Button>
      </div>
      <div className="px-3 pb-1 text-[11px] uppercase tracking-wider text-muted-foreground/70">Sessions</div>
      <ScrollArea className="flex-1">
        <div className="space-y-0.5 px-2 pb-3">
          {sessions.map((s) => (
            <div
              key={s.id}
              className={cn(
                "group flex items-center gap-2 rounded-lg px-2.5 py-2 text-sm transition-colors",
                s.id === activeId ? "bg-sidebar-accent text-foreground" : "text-muted-foreground hover:bg-sidebar-accent/50 hover:text-foreground",
              )}
            >
              <MessageSquare className="size-3.5 shrink-0 opacity-60" />
              {editing === s.id ? (
                <Input
                  autoFocus
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      renameSession(s.id, draft || "Untitled");
                      setEditing(null);
                    }
                    if (e.key === "Escape") setEditing(null);
                  }}
                  className="h-6 flex-1 px-1.5 text-xs"
                />
              ) : (
                <button
                  onClick={() => {
                    selectSession(s.id);
                    onNavigate?.();
                  }}
                  className="min-w-0 flex-1 truncate text-left"
                >
                  {s.title || "Untitled"}
                </button>
              )}
              {editing === s.id ? (
                <div className="flex items-center gap-0.5">
                  <button
                    onClick={() => {
                      renameSession(s.id, draft || "Untitled");
                      setEditing(null);
                    }}
                    className="rounded p-0.5 text-muted-foreground hover:text-success"
                  >
                    <Check className="size-3.5" />
                  </button>
                  <button onClick={() => setEditing(null)} className="rounded p-0.5 text-muted-foreground hover:text-foreground">
                    <X className="size-3.5" />
                  </button>
                </div>
              ) : (
                <div className="flex items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100">
                  <button
                    onClick={() => {
                      setEditing(s.id);
                      setDraft(s.title);
                    }}
                    className="rounded p-0.5 text-muted-foreground hover:text-foreground"
                  >
                    <Pencil className="size-3" />
                  </button>
                  <button onClick={() => deleteSession(s.id)} className="rounded p-0.5 text-muted-foreground hover:text-destructive">
                    <Trash2 className="size-3" />
                  </button>
                </div>
              )}
            </div>
          ))}
        </div>
      </ScrollArea>
      <div className="border-t border-border/50 p-3 text-[11px] text-muted-foreground/60">
        <span className="metric">{sessions.length}</span> sessions · stored locally
      </div>
    </div>
  );
}
