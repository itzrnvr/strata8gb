import { useState } from "react";
import { Check, MessageSquare, Pencil, Plus, Trash2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useStudio } from "@/lib/store";
import { cn } from "cn";

/** "just now" / "4m" / "2h" / "3d" — enough to tell two sessions apart at a glance. */
function relTime(ts: number): string {
  const mins = Math.floor((Date.now() - ts) / 60000);
  if (mins < 1) return "now";
  if (mins < 60) return `${mins}m`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h`;
  return `${Math.floor(hours / 24)}d`;
}

/** Small square icon button: 28 px on the rail, 40 px on phones. */
function RowAction({
  label,
  onClick,
  tone = "muted",
  children,
}: {
  label: string;
  onClick: () => void;
  tone?: "muted" | "danger" | "success";
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={(e) => {
        e.stopPropagation();
        onClick();
      }}
      className={cn(
        "flex size-7 items-center justify-center rounded-md transition-colors focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none max-md:size-10",
        tone === "danger"
          ? "text-muted-foreground hover:bg-destructive/15 hover:text-destructive"
          : tone === "success"
            ? "text-muted-foreground hover:bg-success/15 hover:text-success"
            : "text-muted-foreground hover:bg-muted hover:text-foreground",
      )}
    >
      {children}
    </button>
  );
}

export function SessionsRail({ onNavigate }: { onNavigate?: () => void }) {
  const sessions = useStudio((s) => s.sessions);
  const activeId = useStudio((s) => s.activeId);
  const newSession = useStudio((s) => s.newSession);
  const selectSession = useStudio((s) => s.selectSession);
  const deleteSession = useStudio((s) => s.deleteSession);
  const renameSession = useStudio((s) => s.renameSession);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [confirming, setConfirming] = useState<string | null>(null);

  const commit = (id: string) => {
    const t = draft.trim();
    if (t) renameSession(id, t);
    setEditing(null);
  };

  return (
    <div className="flex h-full w-full flex-col">
      <div className="flex shrink-0 flex-col gap-2 px-2.5 pt-3 pb-2">
        <Button
          variant="outline"
          onClick={() => {
            newSession();
            onNavigate?.();
          }}
          className="h-9 w-full justify-start gap-2 border-border/70 bg-transparent text-[13px] font-medium hover:bg-muted/60"
        >
          <Plus className="size-4" /> New session
        </Button>
        <div className="flex items-baseline justify-between px-0.5">
          <span className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">Sessions</span>
          <span className="metric text-[10.5px] text-muted-foreground/70">{sessions.length}</span>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain pb-3">
        <ul className="flex flex-col gap-0.5 px-1.5">
          {sessions.map((s) => {
            const active = s.id === activeId;
            const confirmingDelete = confirming === s.id;
            return (
              <li key={s.id}>
                <div
                  className={cn(
                    "group/row relative flex items-center gap-1 rounded-lg pr-1 transition-colors",
                    active ? "bg-sidebar-accent text-foreground" : "text-muted-foreground hover:bg-sidebar-accent/50",
                  )}
                >
                  {active ? (
                    <span className="absolute top-1/2 left-0 h-5 w-[2px] -translate-y-1/2 rounded-full bg-primary" />
                  ) : null}

                  {editing === s.id ? (
                    <div className="flex w-full items-center gap-1 px-2 py-1.5">
                      <input
                        autoFocus
                        value={draft}
                        onChange={(e) => setDraft(e.target.value)}
                        onBlur={() => commit(s.id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") commit(s.id);
                          if (e.key === "Escape") setEditing(null);
                        }}
                        aria-label="Session name"
                        className="h-7 min-w-0 flex-1 rounded-md border border-primary/40 bg-background/70 px-2 text-[13px] text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:outline-none"
                      />
                      <RowAction label="Save name" tone="success" onClick={() => commit(s.id)}>
                        <Check className="size-3.5" />
                      </RowAction>
                    </div>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() => {
                          selectSession(s.id);
                          onNavigate?.();
                        }}
                        className="flex min-w-0 flex-1 flex-col items-start gap-0.5 rounded-lg py-2 pl-2.5 text-left focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none"
                      >
                        <span className={cn("w-full truncate text-[13px]", active && "font-medium")}>
                          {s.title || "Untitled"}
                        </span>
                        <span className="flex items-center gap-1 text-[10.5px] text-muted-foreground/75">
                          <MessageSquare className="size-2.5" />
                          {s.messages.length === 0
                            ? "empty"
                            : `${s.messages.filter((m) => m.role === "user").length} msg`}
                          <span aria-hidden>·</span>
                          {relTime(s.updatedAt)}
                        </span>
                      </button>

                      {confirmingDelete ? (
                        <div className="flex items-center gap-0.5 pl-1">
                          <span className="text-[10.5px] text-destructive">Delete?</span>
                          <RowAction
                            label="Confirm delete"
                            tone="danger"
                            onClick={() => {
                              deleteSession(s.id);
                              setConfirming(null);
                            }}
                          >
                            <Check className="size-3.5" />
                          </RowAction>
                          <RowAction label="Keep session" onClick={() => setConfirming(null)}>
                            <X className="size-3.5" />
                          </RowAction>
                        </div>
                      ) : (
                        <div className="flex items-center gap-0.5 opacity-100 transition-opacity md:opacity-0 md:group-hover/row:opacity-100 md:group-focus-within/row:opacity-100">
                          <RowAction
                            label="Rename session"
                            onClick={() => {
                              setEditing(s.id);
                              setDraft(s.title);
                            }}
                          >
                            <Pencil className="size-3.5" />
                          </RowAction>
                          <RowAction label="Delete session" onClick={() => setConfirming(s.id)}>
                            <Trash2 className="size-3.5" />
                          </RowAction>
                        </div>
                      )}
                    </>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      </div>

      <div className="shrink-0 border-t border-border/50 px-3 py-2 text-[10.5px] text-muted-foreground/70">
        Stored in this browser only
      </div>
    </div>
  );
}
