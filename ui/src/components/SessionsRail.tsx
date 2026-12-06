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

/** Small square icon button: 24 px on the rail, 40 px on phones. */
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
        "flex size-6 items-center justify-center rounded-sm transition-colors focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link max-md:size-10",
        tone === "danger"
          ? "text-[var(--ds-text-secondary)] hover:bg-danger-tint hover:text-danger-text"
          : tone === "success"
            ? "text-[var(--ds-text-secondary)] hover:bg-success-tint hover:text-success"
            : "text-[var(--ds-text-secondary)] hover:bg-[var(--ds-fill-ghost-hover)] hover:text-foreground",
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
          variant="secondary"
          onClick={() => {
            newSession();
            onNavigate?.();
          }}
          className="h-7 w-full justify-start gap-2 px-2 text-[13px] max-md:h-10"
        >
          <Plus className="size-3.5" /> New session
        </Button>
        <div className="flex items-baseline justify-between px-1">
          <span className="text-[12px] font-medium text-[var(--ds-text-secondary)]">Recent</span>
          <span className="metric text-[12px] text-[var(--ds-text-muted)]">{sessions.length}</span>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain pb-3">
        <ul className="flex flex-col gap-px px-1.5">
          {sessions.map((s) => {
            const active = s.id === activeId;
            const confirmingDelete = confirming === s.id;
            return (
              <li key={s.id}>
                <div
                  className={cn(
                    "group/row relative flex min-h-8 items-center gap-1 rounded-lg pr-1 transition-colors",
                    active
                      ? "bg-[var(--ds-fill-ghost-selected)] text-foreground"
                      : "text-[var(--ds-text-secondary)] hover:bg-[var(--ds-fill-ghost-hover)]",
                  )}
                >
                  {editing === s.id ? (
                    <div className="flex w-full items-center gap-1 px-2 py-1">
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
                        className="h-7 min-w-0 flex-1 rounded-md border border-line-accent bg-[var(--ds-surface-1)] px-2 text-[13px] text-foreground focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link"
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
                        className="flex min-w-0 flex-1 flex-col items-start gap-0.5 rounded-lg py-1.5 pl-2 text-left focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link"
                      >
                        <span className={cn("w-full truncate text-[13px]", active && "font-medium text-foreground")}>
                          {s.title || "Untitled"}
                        </span>
                        <span className="flex items-center gap-1 text-[12px] text-[var(--ds-text-muted)]">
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
                          <span className="text-[12px] text-danger-text">Delete?</span>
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

      <div className="shrink-0 border-t border-border px-3 py-2 text-[12px] text-[var(--ds-text-muted)]">
        Stored in this browser only
      </div>
    </div>
  );
}
