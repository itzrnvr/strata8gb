/**
 * Pure row-building for the Metrics memory breakdowns (GPU card, engine RAM card, KV location
 * line). Every input is optional: a field the running engine does not report (older engine, or a
 * proxy that could not read the process) yields no row, never a row of zeros. The one exception is
 * the N-gram (PLE) cache, whose reported 0 is itself the fact (cache off), so a present 0 still
 * shows. Unknown processes and missing driver totals simply omit the remainder rows.
 */

export interface MemoryRow {
  key: string;
  label: string;
  bytes: number;
  /** Short trailing annotation: "pinned", "evictable", "(6.64 GiB max)", "65,536 cells". */
  note?: string;
}

export interface MemoryRowsInput {
  denseVramBytes?: number | null;
  expertCacheVramBytes?: number | null;
  kvVramBytes?: number | null;
  kvVramCells?: number | null;
  indexerVramBytes?: number | null;
  workspaceVramBytes?: number | null;
  lockedExpertBytes?: number | null;
  prefaultBytes?: number | null;
  hostKvNowBytes?: number | null;
  hostKvCapacityBytes?: number | null;
  hostKvCellsNow?: number | null;
  pkHostBytes?: number | null;
  pfStageBytes?: number | null;
  pleCacheBytes?: number | null;
  /** Driver-reported VRAM in use (the GPU card's mem_used), the bar and remainder denominator. */
  gpuUsedBytes?: number | null;
  /** Per-process NVML VRAM bytes for the engine (when available). */
  processVramBytes?: number | null;
  processWsBytes?: number | null;
  processPrivateBytes?: number | null;
}

export interface MemoryRows {
  vramRows: MemoryRow[];
  ramRows: MemoryRow[];
  /** Engine VRAM total (per-process NVML when known, else itemized engine buffers). */
  engineVramBytes: number | null;
  /** Sum of pinned/budgeted engine RAM rows (locked experts + host KV + host indexer + staging). */
  pinnedRamBytes: number;
  /** Working set when known, else private commit; null when the proxy reported neither. */
  ramHeadlineBytes: number | null;
  /** "X GiB in VRAM (N cells) + Y GiB pinned in host RAM now (Z GiB max)", or null. */
  kvLocation: string | null;
}

const GIB = 1024 ** 3;

/** `1_610_612_736` -> "1.50 GiB". Matches the panel's gib() formatting. */
export function fmtGiB(bytes: number): string {
  return `${(bytes / GIB).toFixed(2)} GiB`;
}

function fmtCells(cells: number): string {
  return cells.toLocaleString("en-US");
}

function present(v: number | null | undefined): v is number {
  return v != null && Number.isFinite(v);
}

/** A present, positive byte count; missing, null and 0 all mean no row. */
function positive(v: number | null | undefined): number | null {
  return present(v) && v > 0 ? v : null;
}

export function buildMemoryRows(input: MemoryRowsInput): MemoryRows {
  const vramRows: MemoryRow[] = [];
  const item = (key: string, label: string, bytes: number | null | undefined, note?: string) => {
    const b = positive(bytes);
    if (b != null) vramRows.push({ key, label, bytes: b, ...(note ? { note } : {}) });
    return b ?? 0;
  };
  let itemized = 0;
  itemized += item("dense", "Dense weights", input.denseVramBytes);
  itemized += item("experts", "Expert cache", input.expertCacheVramBytes);
  itemized += item(
    "kv",
    "KV cache",
    input.kvVramBytes,
    present(input.kvVramCells) && input.kvVramCells > 0 ? `${fmtCells(input.kvVramCells)} cells` : undefined,
  );
  itemized += item("indexer", "Indexer", input.indexerVramBytes);
  const procVram = positive(input.processVramBytes);
  const wsInput = positive(input.workspaceVramBytes);
  const effectiveWs =
    procVram != null
      ? Math.max(0, procVram - itemized)
      : wsInput ?? 0;
  const clampedWs = procVram != null && wsInput != null ? Math.min(wsInput, effectiveWs) : effectiveWs;
  itemized += item("workspace", "Workspace and CUDA", clampedWs > 0 ? clampedWs : null);
  const engineVramBytes = procVram ?? (itemized > 0 ? itemized : null);
  // Remainder against the driver total, clamped: the engine's itemized bytes can exceed the
  // driver's used figure when another reader sampled between polls, and never below zero.
  const gpuUsed = positive(input.gpuUsedBytes);
  if (gpuUsed != null && engineVramBytes != null) {
    const other = Math.max(0, gpuUsed - engineVramBytes);
    if (other > 0) {
      vramRows.push({
        key: "other",
        label: procVram != null ? "Other apps & display" : "Other and reserved",
        bytes: other,
      });
    }
  }

  const ramRows: MemoryRow[] = [];
  let pinnedSum = 0;
  const pinned = (key: string, label: string, bytes: number | null | undefined, note?: string) => {
    const b = positive(bytes);
    if (b != null) {
      ramRows.push({ key, label, bytes: b, ...(note ? { note } : {}) });
      pinnedSum += b;
    }
    return b ?? 0;
  };
  pinned("locked", "Locked experts", input.lockedExpertBytes, "pinned");
  {
    const now = positive(input.hostKvNowBytes);
    if (now != null) {
      const cap = positive(input.hostKvCapacityBytes);
      pinned("hostkv", "Host KV cache now", now, cap != null ? `(${fmtGiB(cap)} max)` : undefined);
    }
  }
  pinned("pkhost", "Host indexer now", input.pkHostBytes, "pinned");
  pinned("staging", "Pinned staging", input.pfStageBytes, "pinned");
  {
    const b = positive(input.prefaultBytes);
    if (b != null) ramRows.push({ key: "prefault", label: "Prefaulted model pages", bytes: b, note: "evictable" });
  }
  if (present(input.pleCacheBytes)) {
    ramRows.push({ key: "ple", label: "N-gram cache", bytes: input.pleCacheBytes });
  }
  const priv = present(input.processPrivateBytes) ? input.processPrivateBytes : null;
  if (priv != null) {
    // Locked and pinned bytes are not all private commit (locked file pages are working set,
    // not private), so this remainder clamps at 0 rather than going negative.
    const other = Math.max(0, priv - pinnedSum);
    if (other > 0) ramRows.push({ key: "other-private", label: "Other private memory", bytes: other });
  }

  const ramHeadlineBytes = present(input.processWsBytes)
    ? input.processWsBytes
    : priv;

  const parts: string[] = [];
  const kvVram = positive(input.kvVramBytes);
  if (kvVram != null) {
    const cells = present(input.kvVramCells) && input.kvVramCells > 0 ? ` (${fmtCells(input.kvVramCells)} cells)` : "";
    parts.push(`${fmtGiB(kvVram)} in VRAM${cells}`);
  }
  const hostNow = positive(input.hostKvNowBytes);
  if (hostNow != null) {
    const cap = positive(input.hostKvCapacityBytes);
    parts.push(`${fmtGiB(hostNow)} pinned in host RAM now${cap != null ? ` (${fmtGiB(cap)} max)` : ""}`);
  }

  return {
    vramRows,
    ramRows,
    engineVramBytes,
    pinnedRamBytes: pinnedSum,
    ramHeadlineBytes,
    kvLocation: parts.length > 0 ? parts.join(" + ") : null,
  };
}
