import { ChevronDown } from "lucide-react";
import { useStudio } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import { EFFORTS } from "@/lib/types";
import { EFFORT_LABEL } from "./SamplingControls";
import { DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel, DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuTrigger } from "./ui/dropdown-menu";

export function ModelMenu({ side = "top", onManage }: { side?: "top" | "bottom"; onManage?: () => void }) {
  const engine = useEngineInfo();
  const params = useStudio((s) => s.params);
  const setParams = useStudio((s) => s.setParams);
  const openRail = useStudio((s) => s.openRail);
  const effort = params.enable_thinking ? params.reasoning_effort : "none";
  const setEffort = (v: string) => {
    if (v === "none") setParams({ reasoning_effort: "none", enable_thinking: false });
    else setParams({ reasoning_effort: v, enable_thinking: true });
  };

  const trigger = "flex h-9 min-w-0 items-center gap-1 rounded-lg px-2 text-[13px] hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring max-sm:h-10";

  return (
    <div className="flex min-w-0 items-center gap-0.5">
      <DropdownMenu>
        <DropdownMenuTrigger aria-label="Select model" className={trigger}>
          <span className="max-w-[min(28vw,12rem)] truncate font-medium">{engine.displayName ?? "Model"}</span>
          <ChevronDown className="size-3 shrink-0 text-muted-foreground" />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" side={side}>
          {engine.modelId && <DropdownMenuRadioGroup value={engine.modelId}>
            <DropdownMenuRadioItem closeOnClick value={engine.modelId} className="min-h-9">
              {engine.displayName ?? engine.modelId}
            </DropdownMenuRadioItem>
          </DropdownMenuRadioGroup>}
          <DropdownMenuItem className="min-h-9" onClick={() => { onManage?.(); openRail("models"); }}>Manage models</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>

      <DropdownMenu>
        <DropdownMenuTrigger aria-label="Reasoning effort" className={trigger}>
          <span className="truncate text-muted-foreground">{EFFORT_LABEL[effort] ?? effort}</span>
          <ChevronDown className="size-3 shrink-0 text-muted-foreground" />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" side={side}>
          <DropdownMenuGroup>
            <DropdownMenuLabel>Reasoning effort</DropdownMenuLabel>
            <DropdownMenuRadioGroup value={effort} onValueChange={setEffort}>
              {EFFORTS.map((level) => (
                <DropdownMenuRadioItem key={level} value={level} closeOnClick className="min-h-9">
                  {EFFORT_LABEL[level] ?? level}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
          </DropdownMenuGroup>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
