import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ATTN_REQUANT, INKLING_DEFAULTS, INKLING_KV_FORMATS, kvLabel } from "@/lib/models";
import type { InklingConfig } from "@/lib/types";
import { Fold, NumberField, PathField, ToggleRow } from "./Fields";

/** The Inkling engine's settings: the fields the Config card had before this issue. */
export function InklingForm({
  value,
  onChange,
  disabled,
}: {
  value: InklingConfig;
  onChange: (patch: Partial<InklingConfig>) => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex flex-col gap-4">
      <PathField
        label="Model path"
        value={value.model}
        onChange={(model) => onChange({ model })}
        placeholder="D:\\models\\inkling-unbound\\model.gguf"
        hint="Weights the engine loads at startup. The file is read once."
        disabled={disabled}
      />
      <PathField
        label="Draft model path"
        value={value.draft_model}
        onChange={(draft_model) => onChange({ draft_model })}
        placeholder="D:\\models\\inkling-unbound\\inkling-dflash2-q4.pack"
        hint="DFlash2 drafter pack. Only used when Use DF2 drafter is on."
        disabled={disabled}
      />
      <PathField
        label="ZHA model path"
        value={value.zha}
        onChange={(zha) => onChange({ zha })}
        placeholder="Optional ZHA checkpoint"
        hint="Optional. Empty leaves the engine on its built-in ZHA path."
        disabled={disabled}
      />

      <div className="grid grid-cols-1 gap-x-4 gap-y-4 @min-[420px]:grid-cols-2">
        <div className="flex flex-col gap-2">
          <span className="text-[11px] font-normal tracking-wider text-muted-foreground uppercase">KV format</span>
          <Select value={value.kv} onValueChange={(v) => onChange({ kv: v ?? INKLING_DEFAULTS.kv })} disabled={disabled}>
            <SelectTrigger className="w-full" aria-label="KV format">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {INKLING_KV_FORMATS.map((k) => (
                <SelectItem key={k} value={k}>
                  {kvLabel(k)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="flex flex-col gap-2">
          <span className="text-[11px] font-normal tracking-wider text-muted-foreground uppercase">
            Attention requant
          </span>
          <Select
            value={value.attn_requant}
            onValueChange={(v) => onChange({ attn_requant: v ?? INKLING_DEFAULTS.attn_requant })}
            disabled={disabled}
          >
            <SelectTrigger className="w-full" aria-label="Attention requant">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {ATTN_REQUANT.map((a) => (
                <SelectItem key={a} value={a}>
                  {a}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      <NumberField
        label="Max context"
        value={value.max_context}
        onChange={(max_context) => onChange({ max_context })}
        min={1}
        hint="Tokens the KV cache can hold. Larger values need more VRAM."
        disabled={disabled}
      />

      <Fold
        title="Advanced engine settings"
        summary={`ZHA pool ${value.zha_pool} · batch ${value.prefill_batch} · threads ${value.threads} · draft ${value.max_draft}`}
      >
        <div className="grid grid-cols-1 gap-x-4 gap-y-4 @min-[420px]:grid-cols-2">
          <NumberField
            label="ZHA pool"
            value={value.zha_pool}
            onChange={(zha_pool) => onChange({ zha_pool })}
            min={0}
            disabled={disabled}
          />
          <NumberField
            label="ZHA max sel"
            value={value.zha_max_sel}
            onChange={(zha_max_sel) => onChange({ zha_max_sel })}
            min={0}
            disabled={disabled}
          />
          <NumberField
            label="VRAM reserve (MiB)"
            value={value.vram_reserve_mib}
            onChange={(vram_reserve_mib) => onChange({ vram_reserve_mib })}
            min={0}
            disabled={disabled}
          />
          <NumberField
            label="Tail skip (0 = off; not recommended)"
            value={value.tail_skip}
            onChange={(tail_skip) => onChange({ tail_skip })}
            min={0}
            disabled={disabled}
          />
          <NumberField
            label="Prefill batch"
            value={value.prefill_batch}
            onChange={(prefill_batch) => onChange({ prefill_batch })}
            min={1}
            disabled={disabled}
          />
          <NumberField
            label="Threads"
            value={value.threads}
            onChange={(threads) => onChange({ threads })}
            min={1}
            disabled={disabled}
          />
          <NumberField
            label="GPU experts"
            value={value.gpu_experts}
            onChange={(gpu_experts) => onChange({ gpu_experts })}
            min={0}
            hint="0 keeps the automatic choice."
            disabled={disabled}
          />
          <NumberField
            label="Max draft"
            value={value.max_draft}
            onChange={(max_draft) => onChange({ max_draft })}
            min={0}
            disabled={disabled}
          />
        </div>

        <NumberField
          label="Draft confidence"
          value={value.draft_conf}
          onChange={(draft_conf) => onChange({ draft_conf })}
          min={0}
          max={1}
          step={0.01}
          hint="Accept threshold for a drafted token, 0 to 1."
          disabled={disabled}
        />

        <div className="grid grid-cols-1 gap-2 @min-[420px]:grid-cols-2">
          <ToggleRow
            label="Use DF2 drafter"
            checked={value.use_df2}
            onChange={(use_df2) => onChange({ use_df2 })}
            hint="Speculative decoding with the draft pack."
            disabled={disabled}
          />
          <ToggleRow
            label="Use ZHA"
            checked={value.use_zha}
            onChange={(use_zha) => onChange({ use_zha })}
            hint="ZHA attention path."
            disabled={disabled}
          />
          <ToggleRow
            label="Expert swaps"
            checked={value.expert_swaps}
            onChange={(expert_swaps) => onChange({ expert_swaps })}
            hint="Swap experts in and out of VRAM."
            disabled={disabled}
          />
          <ToggleRow
            label="Loop BF16"
            checked={value.loop_bf16}
            onChange={(loop_bf16) => onChange({ loop_bf16 })}
            hint="Run the loop in BF16. Costs VRAM."
            disabled={disabled}
          />
        </div>
      </Fold>
    </div>
  );
}
