/**
 * Guided registry of every `QWEN4_*` environment variable the Rust engine reads.
 *
 * Source of truth: `src/qwen4.rs`, `src/qwen4_serve.rs`, `src/qwen4_ple.rs`,
 * `src/qwen4_trace.rs`, `src/qwen4_cpu.rs`, `src/qwen4_cpu_dot.rs` and
 * `src/qwen4_api.rs` (via `envv("QWEN4_…")` / `std::env::var`). A unit test
 * compares this list against the literals in those files, so adding a new
 * engine variable without adding a row here fails the test suite.
 *
 * Serialization contract (the form relies on it):
 * - toggle ON sets the entry's `onValue` (usually `"1"`; the handful of
 *   switches the engine treats as "on unless set to 0" use `"0"` with a
 *   label phrased as the action turning ON performs);
 * - toggle OFF removes the key;
 * - a toggle with `defaultOn` is on when the variable is unset: the form
 *   shows it ON, and turning it OFF writes its `offValue` (`"0"`), the only
 *   value the engine reads as off;
 * - an empty number, path, text or select value removes the key;
 * - editing a known variable merges into the existing env object and never
 *   drops unknown (custom) keys.
 */

export type Qwen4EnvKind = "toggle" | "number" | "path" | "text" | "select" | "readonly";

export interface Qwen4EnvVar {
  /** The exact environment key, e.g. `QWEN4_NO_KVSTAGE`. */
  key: string;
  /** Human label shown in the form. For toggles, the action ON performs. */
  label: string;
  kind: Qwen4EnvKind;
  /** What happens when the variable is unset (or empty). Plain language. */
  unsetBehavior: string;
  /** One or two short sentences a non-engineer can follow; jargon explained inline. */
  explanation: string;
  /** Group heading in the panel. */
  group: string;
  /** Value written when a toggle is turned ON. Defaults to `"1"`. */
  onValue?: string;
  /** True when the engine checks the exact `onValue` (e.g. only `"1"` counts). */
  exactOnValue?: boolean;
  /** True when the engine turns this toggle on when the variable is unset. The form shows it ON; OFF writes `offValue`. */
  defaultOn?: boolean;
  /** The value written when a `defaultOn` toggle is turned OFF. Defaults to `"0"`. */
  offValue?: string;
  /** Choices for `kind: "select"`. Unset means the engine default choice. */
  options?: readonly string[];
  /** Shown inside an empty input, usually the engine's built-in default. */
  placeholder?: string;
}

/** Panel group order. Everyday settings first, internal switches last. */
export const QWEN4_ENV_GROUPS = [
  "Everyday settings",
  "Expert cache and memory",
  "Word-lookup cache (PLE)",
  "Draft tokens (MTP)",
  "Long prompts (prefill)",
  "Attention, memory cache and recurrent layers",
  "Diagnostics and benchmarks",
  "Internal kernel switches",
] as const;

const EVERYDAY = "Everyday settings";
const MEMORY = "Expert cache and memory";
const PLE = "Word-lookup cache (PLE)";
const MTP = "Draft tokens (MTP)";
const PREFILL = "Long prompts (prefill)";
const ATTENTION = "Attention, memory cache and recurrent layers";
const DIAG = "Diagnostics and benchmarks";
const INTERNAL = "Internal kernel switches";

/* ------------------------------------------------------------------ *
 * Toggle helpers
 * ------------------------------------------------------------------ */

/** The value a toggle writes when turned ON (`"1"` unless the entry says otherwise). */
export function toggleOnValue(entry: Qwen4EnvVar): string {
  return entry.onValue ?? "1";
}

/** The value a toggle that is on by default writes when turned OFF (`"0"` unless the entry says otherwise). */
export function toggleOffValue(entry: Qwen4EnvVar): string {
  return entry.offValue ?? "0";
}

/** Whether a toggle reads as ON for the current env object. */
export function envToggleChecked(env: Record<string, string>, entry: Qwen4EnvVar): boolean {
  const raw = env[entry.key];
  if (raw === undefined) return entry.defaultOn === true;
  if (entry.defaultOn) return raw !== toggleOffValue(entry);
  if (toggleOnValue(entry) === "0") return raw === "0";
  if (entry.exactOnValue) return raw === toggleOnValue(entry);
  return true;
}

/**
 * New env object with a toggle turned on (`"1"`, or the entry's `onValue`) or off. Off removes the key, except for a
 * toggle that is on by default: there it writes `offValue`, because an unset variable would leave the toggle on.
 */
export function withEnvToggle(
  env: Record<string, string>,
  entry: Qwen4EnvVar,
  on: boolean,
): Record<string, string> {
  const next = { ...env };
  if (on) next[entry.key] = toggleOnValue(entry);
  else if (entry.defaultOn) next[entry.key] = toggleOffValue(entry);
  else delete next[entry.key];
  return next;
}

/** New env object with `key` set to `value`; an empty (or blank) value removes the key. */
export function withEnvValue(
  env: Record<string, string>,
  key: string,
  value: string,
): Record<string, string> {
  const next = { ...env };
  const trimmed = value.trim();
  if (trimmed === "") delete next[key];
  else next[key] = trimmed;
  return next;
}

/* ------------------------------------------------------------------ *
 * Known vs custom split (the free-form editor edits only custom keys)
 * ------------------------------------------------------------------ */

export const QWEN4_ENV_VARS: readonly Qwen4EnvVar[] = [
  /* ---------------- Everyday settings ---------------- */
  {
    key: "QWEN4_NO_KVSTAGE",
    label: "Turn off KV staging between prompts",
    kind: "toggle",
    group: EVERYDAY,
    unsetBehavior:
      "Unset: staging is on. Studio normally saves this as 1, because a second prompt can break without it.",
    explanation:
      "When a new prompt arrives, the engine normally stages the KV cache (the saved keys and values for earlier tokens) through host RAM. Turning this on skips that staging step.",
  },
  {
    key: "QWEN4_KV_DISK_DIR",
    label: "Disk prompt cache folder",
    kind: "path",
    group: EVERYDAY,
    placeholder: "D:\\kv-cache",
    unsetBehavior: "Unset or empty: the disk prompt cache is off and every prompt is worked out from scratch.",
    explanation:
      "Folder where the engine saves prompt checkpoints on the SSD. With a folder set, a later prompt that starts the same way can resume from the saved checkpoint instead of redoing all the work.",
  },
  {
    key: "QWEN4_KV_DISK_GB",
    label: "Disk prompt cache size limit (GB)",
    kind: "number",
    group: EVERYDAY,
    placeholder: "16",
    unsetBehavior: "Unset: 16 GB. Anything that is not a number also falls back to 16 GB.",
    explanation:
      "The most disk space, in gigabytes, the prompt cache folder may use. Least-recently-used checkpoints are dropped when the folder grows past this.",
  },
  {
    key: "QWEN4_KV_DISK_MIN_TOKENS",
    label: "Disk prompt cache minimum tokens",
    kind: "number",
    group: EVERYDAY,
    placeholder: "2048",
    unsetBehavior: "Unset: 2048 tokens. Shorter prompts skip SSD persistence.",
    explanation:
      "Minimum prompt or turn length (in tokens) before the engine saves a whole-state checkpoint to the SSD cache.",
  },
  {
    key: "QWEN4_PLE_CACHE_ROWS",
    label: "Word-lookup cache size (rows)",
    kind: "number",
    group: EVERYDAY,
    placeholder: "262144",
    unsetBehavior:
      "Unset: 262144 rows are cached in RAM. Set 0 to turn the row cache off completely.",
    explanation:
      "PLE is the word-lookup table the model reads for groups of recent tokens (n-grams). This setting sizes the RAM cache for those rows: 0 means the n-gram row cache is OFF, so all n-gram reads go straight to the SSD file instead of RAM.",
  },
  {
    key: "QWEN4_LOCK_FREE_GB",
    label: "Free RAM kept for Windows (GB)",
    kind: "readonly",
    group: EVERYDAY,
    unsetBehavior:
      "Read-only and automatic. When the RAM limit above is set, the proxy writes total RAM minus that limit here. When the RAM limit is 0 (automatic), the engine keeps 10 GB free by itself.",
    explanation:
      "How much RAM, in gigabytes, stays free for Windows and other apps while expert weights are locked in memory. The proxy works this out from the RAM limit, so it is shown here for information only and cannot be typed in.",
  },
  {
    key: "QWEN4_EFFORT_DEFAULT",
    label: "Default thinking effort",
    kind: "select",
    group: EVERYDAY,
    options: ["high", "xhigh", "low", "off"],
    unsetBehavior: "Unset or any other word: high. This is the effort used when a request does not ask for one.",
    explanation:
      "How much thinking time the model spends before answering when the chat does not choose. High is the usual setting; off skips thinking entirely.",
  },
  {
    key: "QWEN4_IGNORE_EOS",
    label: "Generate the full length anyway",
    kind: "toggle",
    group: EVERYDAY,
    unsetBehavior: "Unset: generation stops at the end-of-turn token, as normal.",
    explanation:
      "The end-of-turn token is the model's stop sign. Turning this on ignores that stop sign, so a command-line run always writes the full number of tokens requested. Mostly useful for speed tests.",
  },
  {
    key: "QWEN4_CTX_FULL",
    label: "Always use the full context size",
    kind: "toggle",
    group: EVERYDAY,
    unsetBehavior:
      "Unset: command-line runs shrink the context to fit the prompt. The server always uses the full context either way.",
    explanation:
      "The context is the room the engine sets aside for the conversation. Turning this on forces the full room even for short command-line prompts, which uses more memory up front.",
  },
  {
    key: "QWEN4_CPU_THREADS",
    label: "Engine worker threads",
    kind: "number",
    group: EVERYDAY,
    placeholder: "8",
    unsetBehavior: "Unset: 8 threads. The CPU threads field above normally sets the thread count instead.",
    explanation:
      "How many CPU threads the engine may use for work that happens off the GPU (the graphics card). More threads can help when many experts run on the CPU.",
  },

  /* ---------------- Expert cache and memory ---------------- */
  {
    key: "QWEN4_PROMOTE_MIN",
    label: "Misses before an expert is promoted (count)",
    kind: "number",
    group: MEMORY,
    placeholder: "4",
    unsetBehavior: "Unset: 4.",
    explanation:
      "Experts are the model's specialist sub-networks. When one keeps being needed on the CPU, the engine promotes (copies) it into fast GPU memory after this many recent misses instead of the usual catch-up rule.",
  },
  {
    key: "QWEN4_NO_PROMOTE",
    label: "Turn off expert promotion",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: promotion is on, so busy CPU experts get copied into GPU memory.",
    explanation:
      "Promotion copies a hard-working expert from slow system RAM into fast GPU memory. Turning this off keeps every expert where it started, which some speed tests compare against.",
  },
  {
    key: "QWEN4_EVICT",
    label: "Expert cache eviction rule",
    kind: "select",
    group: MEMORY,
    options: ["lfu"],
    unsetBehavior: "Unset, or any value other than exactly lfu: the standard rule (least recently used) is used.",
    explanation:
      "When GPU memory is full, something must be evicted (thrown out) to make room. The lfu choice tracks how often each expert was used; the standard rule tracks only how recently it was used.",
  },
  {
    key: "QWEN4_HOST_TIER",
    label: "Allow a host-RAM expert tier",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: no separate host tier is created, unless the CPU tier is already on.",
    explanation:
      "A tier is one level of storage. This allows a middle tier in system RAM for experts that do not fit in GPU memory, instead of recomputing or reloading them from disk each time.",
  },
  {
    key: "QWEN4_MISS_IO",
    label: "Read missing experts from disk",
    kind: "select",
    group: MEMORY,
    options: ["read"],
    unsetBehavior: "Unset, or any value other than exactly read: experts are loaded the standard way at start-up.",
    explanation:
      "A miss means the engine needed an expert that was not in memory. The read choice loads such experts straight from the model file on demand.",
  },
  {
    key: "QWEN4_NO_CPU",
    label: "Turn off CPU expert computation",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: the CPU may compute experts that do not fit in GPU memory.",
    explanation:
      "Experts that do not fit in GPU memory can run on the CPU instead. Turning this off forces everything onto the GPU, which only works when the whole model fits there.",
  },
  {
    key: "QWEN4_NO_CPUSHARE",
    label: "Turn off shared CPU weight reads",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: several tokens needing the same expert share one read of its weights from RAM.",
    explanation:
      "When several tokens need the same expert in one step, the weights can be read from RAM once and shared. Turning this off makes each token read them separately.",
  },
  {
    key: "QWEN4_CPU_DOT",
    label: "CPU expert maths kernel",
    kind: "select",
    group: MEMORY,
    options: ["int8", "ntload", "rows", "hidden"],
    unsetBehavior:
      "Unset, empty or an unknown word: the engine's built-in kernel is used, and the engine writes one line to its log saying so.",
    explanation:
      "A kernel is the small, fast maths routine that multiplies numbers. These four choices are alternative versions of the routine the CPU uses for expert maths; they should all give identical answers.",
  },
  {
    key: "QWEN4_CPU_MULTI",
    label: "Multi-token CPU expert maths",
    kind: "number",
    group: MEMORY,
    placeholder: "1",
    unsetBehavior: "Unset or any value but 0: on. Exactly 0 turns it off.",
    explanation:
      "When several tokens of one step need the same expert, the CPU unpacks each weight row once and multiplies it with all of them. The answers are bit for bit the same; a check pass of 8 tokens spends about 10% less time on CPU experts.",
  },
  {
    key: "QWEN4_CPU_PF",
    label: "CPU expert prefetch distance",
    kind: "number",
    group: MEMORY,
    placeholder: "0",
    unsetBehavior: "Unset: 0, no software prefetch. At most 8.",
    explanation:
      "Asks the CPU to start loading the weights of a row this many rows ahead. Measured on the PC with no gain, so it is off by default.",
  },
  {
    key: "QWEN4_CPU_PIN",
    label: "Pin CPU expert threads",
    kind: "number",
    group: MEMORY,
    placeholder: "0",
    unsetBehavior: "Unset or 0: the operating system places the threads.",
    explanation:
      "Pins each CPU expert worker to its own core, this many logical processors apart (2 means one per physical core), at a raised priority. Measured on the PC with no gain at 8 rows and a loss at 2 rows, so it is off by default.",
  },
  {
    key: "QWEN4_PCIE_SPLIT",
    label: "Missed experts over PCIe too (experiment)",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Off: the CPU computes every expert missing from GPU memory.",
    explanation:
      "Part of the experts missing from GPU memory are computed on the card, which reads their weights straight from RAM over PCIe, while the CPU computes the rest. The model file's expert pages are registered with the GPU driver for this.",
  },
  {
    key: "QWEN4_PCIE_SLOTS",
    label: "PCIe split: most experts a layer on the card",
    kind: "number",
    group: MEMORY,
    placeholder: "12",
    unsetBehavior: "Unset: 12, at most 16.",
    explanation: "How many missed experts of one layer the card may compute from RAM at once.",
  },
  {
    key: "QWEN4_PCIE_REG_GB",
    label: "PCIe split registration budget (GB)",
    kind: "number",
    group: MEMORY,
    placeholder: "12",
    unsetBehavior: "Unset: 12 GB of expert weights, layer by layer from the first.",
    explanation: "How much of the expert weights in RAM is registered for direct copies. Layers beyond it keep every miss on the CPU.",
  },
  {
    key: "QWEN4_PCIE_CPU_US",
    label: "PCIe split: CPU cost of an expert (us)",
    kind: "number",
    group: MEMORY,
    placeholder: "75",
    unsetBehavior: "Unset: 75 microseconds.",
    explanation: "The cost model's time for the CPU to compute one missed expert. With the two below it decides how many experts of a layer go over PCIe.",
  },
  {
    key: "QWEN4_PCIE_DMA_US",
    label: "PCIe split: bus cost of an expert (us)",
    kind: "number",
    group: MEMORY,
    placeholder: "160",
    unsetBehavior: "Unset: 160 microseconds.",
    explanation: "The cost model's time for the card to read one expert from RAM over PCIe.",
  },
  {
    key: "QWEN4_PCIE_FIXED_US",
    label: "PCIe split: fixed cost a layer (us)",
    kind: "number",
    group: MEMORY,
    placeholder: "40",
    unsetBehavior: "Unset: 40 microseconds.",
    explanation: "The cost model's fixed time of a layer's split (the wait and two kernel launches).",
  },
  {
    key: "QWEN4_NO_WARM",
    label: "Turn off expert warm-up at load",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: warm-up runs at load when every expert has a slot ready.",
    explanation:
      "Warm-up touches every expert once while the model loads, so the first prompt does not pay the loading cost. Turning it off makes start-up quicker but the first prompt slower.",
  },
  {
    key: "QWEN4_SYNC_WARM",
    label: "Skip synchronous warm-up",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: CPU warm-up waits for each piece to finish before moving on.",
    explanation:
      "Warm-up is the once-over every expert gets at load. Turning this on skips the waiting version of that step while the CPU experts warm up.",
  },
  {
    key: "QWEN4_NO_PREFAULT",
    label: "Turn off weight pre-touching at load",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: model weights are touched once at load so they are resident in RAM.",
    explanation:
      "Pre-touching reads each weight page once at start-up, which brings it into RAM early. Turning this off leaves that cost to whenever the weight is first used.",
  },
  {
    key: "QWEN4_FORCE_PREFAULT",
    label: "Force weight pre-touching under RAM limit",
    kind: "toggle",
    group: MEMORY,
    exactOnValue: true,
    unsetBehavior: "Unset: when --ram-limit-gb is set, pre-touching all 18.8 GB of experts is skipped.",
    explanation:
      "When a RAM budget is active, only locked experts are faulted in. Setting this to 1 forces the full pre-touch walk anyway.",
  },
  {
    key: "QWEN4_NO_LOCK",
    label: "Turn off memory locking",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: locked (pinned) memory is used when possible, keeping the free-RAM rule above.",
    explanation:
      "Locked memory cannot be swapped out to disk by Windows, so data moves to the GPU quickly. Turning this off also turns off the related locking step at load.",
  },
  {
    key: "QWEN4_NO_PREALLOC",
    label: "Turn off prefill buffer pre-allocation",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: prefill buffers are allocated at load, before the first prompt.",
    explanation:
      "Prefill is reading a long prompt for the first time. Pre-allocating its buffers at load avoids a pause on the first prompt. Turning this off delays that work until it is needed.",
  },
  {
    key: "QWEN4_BELL",
    label: "Overlap CPU expert work with the GPU",
    kind: "toggle",
    group: MEMORY,
    defaultOn: true,
    unsetBehavior: "Unset: on (the engine's default since 15 Dec 2026). Only the exact value 0 turns it off.",
    explanation:
      "Experts are small parts of the model that live in RAM when they do not fit on the GPU. The GPU works out which of them a layer is missing and rings a bell in shared memory; a separate CPU thread then computes them while the GPU carries on with the rest of the layer. Off, the engine thread waits and computes them itself, which is slower. Turn it off only to compare the two ways.",
  },
  {
    key: "QWEN4_HYB_ROWS",
    label: "Rows per hybrid step (1 to 8)",
    kind: "number",
    group: MEMORY,
    placeholder: "8",
    unsetBehavior: "Unset or not a number: 8. Values are clamped to the range 1 to 8.",
    explanation:
      "A row is one token being worked on. When some experts run on the CPU and some on the GPU in the same step (the hybrid path), this caps how many tokens one step may carry.",
  },
  {
    key: "QWEN4_UNFUSED",
    label: "Turn off the fused expert combine",
    kind: "toggle",
    group: MEMORY,
    unsetBehavior: "Unset: the fused combine reads CPU results itself, in one step.",
    explanation:
      "After CPU experts finish, their results are combined back into the GPU result. The fused version does that read inside the combine step; this switch goes back to the older two-step way.",
  },
  {
    key: "QWEN4_TAB",
    label: "Turn off the expert table look-ahead",
    kind: "toggle",
    group: MEMORY,
    onValue: "0",
    unsetBehavior: "Unset: the look-ahead table is on. This switch works by setting the value 0, not 1.",
    explanation:
      "The engine keeps a small table of which experts are already in GPU memory, so it can look ahead while routing. Turning this switch on (value 0) turns that table off.",
  },
  {
    key: "QWEN4_PRED",
    label: "Next-layer expert prediction (count)",
    kind: "number",
    group: MEMORY,
    placeholder: "0",
    unsetBehavior: "Unset: 0, so no prediction. Values are capped at 16.",
    explanation:
      "While finishing one layer, the engine can guess which experts the next layer will want and start bringing them in early. This many predictions are made per token; 0 turns the guessing off.",
  },

  /* ---------------- Word-lookup cache (PLE) ---------------- */
  {
    key: "QWEN4_PLE_READERS",
    label: "Extra word-lookup file readers (count)",
    kind: "number",
    group: PLE,
    placeholder: "4",
    unsetBehavior: "Unset: 4 readers in total. Only used when the sidecar file is on.",
    explanation:
      "The word-lookup table is a large file the engine reads pieces of in parallel. This sets how many parallel readers open it, so several pieces can be fetched at once.",
  },
  {
    key: "QWEN4_PLE_SIDECAR",
    label: "Turn off the word-lookup sidecar file",
    kind: "toggle",
    group: PLE,
    onValue: "0",
    unsetBehavior: "Unset: a sidecar file next to the model is used. This switch works by setting the value 0, not 1.",
    explanation:
      "A sidecar is a small extra file holding just the word-lookup rows, laid out for fast parallel reads. Turning this switch on (value 0) reads those rows from the model file itself instead.",
  },
  {
    key: "QWEN4_PLE_PERSISTENT",
    label: "Turn off the background word-lookup worker",
    kind: "toggle",
    group: PLE,
    onValue: "0",
    unsetBehavior: "Unset: a background worker thread fetches word lookups ahead of time. This switch works by setting the value 0, not 1.",
    explanation:
      "While generating, a background thread can fetch upcoming word lookups before they are needed. Turning this switch on (value 0) removes that worker, so lookups happen on the main thread.",
  },
  {
    key: "QWEN4_PLE_PRE",
    label: "Start word lookups earlier in prefill",
    kind: "toggle",
    group: PLE,
    unsetBehavior: "Unset: word lookups start at the usual point in each layer.",
    explanation:
      "Prefill is the first read of a long prompt. Turning this on starts fetching word-lookup rows for a layer sooner, overlapping the fetch with other work.",
  },
  {
    key: "QWEN4_PLE_NOSTREAM",
    label: "Gather word lookups without streaming",
    kind: "toggle",
    group: PLE,
    unsetBehavior: "Unset: lookups are gathered through the streaming channel, piece by piece.",
    explanation:
      "Streaming hands pieces over as they arrive from disk. Turning this on gathers each lookup in place, waiting for the whole piece before using any of it.",
  },
  {
    key: "QWEN4_PLE_SYNC",
    label: "Force synchronous word lookups",
    kind: "toggle",
    group: PLE,
    unsetBehavior: "Unset: large lookups stream asynchronously (in the background) where possible.",
    explanation:
      "Synchronous means wait for the disk read to finish before carrying on. Turning this on waits for every word lookup, which is simpler but can stall the GPU.",
  },
  {
    key: "QWEN4_NO_SSD_AWAKE",
    label: "Turn off keeping the SSD awake",
    kind: "toggle",
    group: PLE,
    unsetBehavior: "Unset: while the word-lookup table is in use, the SSD is kept awake.",
    explanation:
      "An SSD (solid-state drive) that sleeps adds a wake-up delay to the next read. Turning this off lets the drive sleep between uses, which can make occasional lookups slower.",
  },
  {
    key: "QWEN4_SSD_US",
    label: "SSD wait delay (microseconds)",
    kind: "number",
    group: PLE,
    placeholder: "300",
    unsetBehavior: "Unset: 300 microseconds.",
    explanation:
      "A microsecond is one millionth of a second. This is the short wait the engine uses while checking whether the SSD is ready before reading word lookups.",
  },
  {
    key: "QWEN4_EMB_CPU",
    label: "Turn off CPU token embedding lookup",
    kind: "toggle",
    group: PLE,
    unsetBehavior: "Unset: token embeddings are looked up on the CPU in the prefill path this guards.",
    explanation:
      "A token embedding is the vector of numbers representing one word. This switch turns off the CPU lookup shortcut for the common packed file type, leaving the standard path.",
  },
  {
    key: "QWEN4_EMB_THREADS",
    label: "Embedding lookup threads (count)",
    kind: "number",
    group: PLE,
    placeholder: "8",
    unsetBehavior: "Unset: 8 threads.",
    explanation:
      "When many token embeddings are fetched at once during prefill, this many CPU threads share the work. More threads help on machines with many cores.",
  },
  {
    key: "QWEN4_EMBED_DECODE_GPU",
    label: "Turn off GPU token embedding while generating",
    kind: "toggle",
    group: PLE,
    onValue: "0",
    unsetBehavior: "Unset: the GPU embedding path is available for short steps. This switch works by setting the value 0, not 1.",
    explanation:
      "For one or two tokens at a time, the GPU can look up token embeddings itself instead of waiting for a CPU copy. Turning this switch on (value 0) turns that GPU path off.",
  },

  /* ---------------- Draft tokens (MTP) ---------------- */
  {
    key: "QWEN4_MTP_DRAFTS",
    label: "Draft tokens per step (1 to 7)",
    kind: "number",
    group: MTP,
    placeholder: "1",
    unsetBehavior: "Unset: the draft count from the start-up flag is used (1 by default). Values outside 1 to 7 make a command-line run stop with an error.",
    explanation:
      "Drafting means guessing the next few tokens, then checking them all at once. This setting overrides the start-up flag: 1 is one guess at a time, higher numbers guess further ahead.",
  },
  {
    key: "QWEN4_MTP_PMIN",
    label: "Stop chained drafts below this confidence",
    kind: "number",
    group: MTP,
    placeholder: "0",
    unsetBehavior: "Unset, 0, or not a number: 0, meaning the early stop is off. Values above 1 are treated as 1.",
    explanation:
      "When drafting several tokens in a chain, each guess has a confidence score between 0 and 1. If a guess scores below this number, the chain stops there instead of wasting time on unlikely tokens.",
  },
  {
    key: "QWEN4_DF2_PMIN",
    label: "DFlash2 confidence threshold",
    kind: "number",
    group: MTP,
    placeholder: "0.5",
    unsetBehavior: "Unset or outside 0–1: 0.5. Exactly 0 verifies every proposed position.",
    explanation:
      "Verify the first proposal, then skip the remaining suffix at the first candidate below this threshold. With sampling the confidence is the drafter's probability of the token it drew. Leaves target sampling settings unchanged.",
  },
  {
    key: "QWEN4_DF2_SAMPLE",
    label: "DFlash2 drafts drawn from the drafter",
    kind: "number",
    group: MTP,
    placeholder: "1",
    unsetBehavior: "Unset or any value but 0: on when the temperature is above 0. Exactly 0: the drafter's best token.",
    explanation:
      "Each draft token is drawn from the drafter's own probabilities, and the check keeps it with probability min(1, p/q), drawing a replacement from what is left of the model's probabilities. The output follows the model's sampling exactly either way.",
  },
  {
    key: "QWEN4_DF2_QTEMP",
    label: "DFlash2 drafter temperature scale",
    kind: "number",
    group: MTP,
    placeholder: "1",
    unsetBehavior: "Unset or not above 0: 1, the request's own temperature.",
    explanation:
      "Multiplies the temperature at which DFlash2 draws its drafts. Below 1 the drafts are bolder guesses at the most likely token. The output follows the model's sampling exactly whatever the value.",
  },
  {
    key: "QWEN4_DF2_DISK_CACHE",
    label: "Experimental DFlash2 SSD resume",
    kind: "toggle",
    group: MTP,
    unsetBehavior: "Off by default.",
    explanation:
      "Save and restore the DFlash2 ring in the configured SSD prompt cache. A restored run has differed from fresh prefill with the same sampling seed.",
  },
  {
    key: "QWEN4_MTP_MARGIN",
    label: "Skip unsure drafts (margin)",
    kind: "number",
    group: MTP,
    placeholder: "",
    unsetBehavior: "Unset or not a number: no margin gate. Only applies at temperature 0, in single-draft runs.",
    explanation:
      "The margin is the gap between the best and second-best guess. If that gap is smaller than this number, the draft is skipped and time is not spent checking a coin-flip guess. The number is in log-score units, so small values are typical.",
  },
  {
    key: "QWEN4_MTP_MARGIN_STATS",
    label: "Print draft margin statistics",
    kind: "toggle",
    group: MTP,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: no margin statistics are gathered.",
    explanation:
      "This switch turns on the bookkeeping that records how unsure the drafts were, bucketed by margin size. It is for studying draft quality, and only the exact value 1 enables it.",
  },
  {
    key: "QWEN4_COMMIT",
    label: "Rollback verify windows by replay",
    kind: "toggle",
    group: MTP,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than 1: each draft row keeps its own recurrent snapshot.",
    explanation:
      "Keeps only one snapshot row before the verify window and undoes rejected drafts by replaying the kept rows, saving 66 MB of VRAM per extra draft.",
  },
  {
    key: "QWEN4_COMMIT_CHECK",
    label: "Verify replay rollback against snapshots",
    kind: "toggle",
    group: MTP,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than 1: replay results are not compared against per-row snapshots.",
    explanation:
      "Test switch: keeps both the pre-window snapshot and per-row snapshots, comparing every replayed state word-for-word against the snapshot of the row it kept.",
  },
  {
    key: "QWEN4_MTP_CPU",
    label: "Compute draft experts on the CPU",
    kind: "toggle",
    group: MTP,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: draft experts stay on the GPU.",
    explanation:
      "Drafting uses a small extra copy of the model. Turning this on runs that copy's experts on the CPU, which can be faster while expert promotion is off, and slower while it is on.",
  },
  {
    key: "QWEN4_MTP_CHUNKED",
    label: "Use the older chunked drafting path",
    kind: "toggle",
    group: MTP,
    unsetBehavior: "Unset: the layer-major drafting path is used when it applies.",
    explanation:
      "Layer-major means working through the whole prompt one layer at a time. Turning this on goes back to the older chunked way of filling the drafting copy's memory during prefill.",
  },
  {
    key: "QWEN4_DRAFT_VOCAB",
    label: "Vocabulary scored for drafts (rows)",
    kind: "number",
    group: MTP,
    placeholder: "32768",
    unsetBehavior: "Unset: 32768. Set 0 to score the model's full vocabulary.",
    explanation:
      "Scoring a draft means checking every word the model might say next (its vocabulary). Limiting that check to the most likely rows is much faster; 0 checks every word.",
  },
  {
    key: "QWEN4_VERIFY_SHARE_EXPERTS",
    label: "Share experts when checking drafts",
    kind: "toggle",
    group: MTP,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: draft checking uses the standard expert path.",
    explanation:
      "Checking a draft means running the guessed tokens through the model. Grouping tokens that need the same expert shares expert work between them. Only the exact value 1 enables it.",
  },

  /* ---------------- Long prompts (prefill) ---------------- */
  {
    key: "QWEN4_NO_LM",
    label: "Turn off layer-major prefill",
    kind: "toggle",
    group: PREFILL,
    unsetBehavior: "Unset: layer-major prefill is used for prompts at or past the length threshold below.",
    explanation:
      "Prefill reads the prompt a chunk at a time. Layer-major prefill instead works through the whole prompt one layer at a time, which avoids copying missed experts mid-prompt.",
  },
  {
    key: "QWEN4_SERVE_LM",
    label: "Prompt length for layer-major prefill (tokens)",
    kind: "number",
    group: PREFILL,
    placeholder: "256",
    unsetBehavior: "Unset: 256 tokens.",
    explanation:
      "Prompts at least this long use the layer-major reading method in the server. Shorter prompts use the standard method, which has less overhead for small inputs.",
  },
  {
    key: "QWEN4_SUBMAX",
    label: "Largest prefill sub-batch (tokens)",
    kind: "number",
    group: PREFILL,
    placeholder: "512",
    unsetBehavior: "Unset: 512, further limited by the call's own size.",
    explanation:
      "Long prompts are read in sub-batches. Larger sub-batches use more GPU memory at once; smaller ones are gentler but carry more overhead.",
  },
  {
    key: "QWEN4_LM_WIN",
    label: "Experts per prefill window",
    kind: "number",
    group: PREFILL,
    placeholder: "32",
    unsetBehavior: "Unset: windows of 32 experts when a prompt needs more than one piece without them; a shorter prompt reads a whole layer at once. 0 always reads whole layers (what the engine did before 15 Dec 2026).",
    explanation:
      "A long prompt is read in pieces, and each piece reads every expert of every layer. Reading a layer in small windows takes less GPU memory per piece, so one piece holds more tokens and the prompt needs fewer pieces. A short prompt does not need this and is a little faster with whole layers, so the engine chooses by prompt length. A number here (16, 32, 64, 128) always uses windows of that size; one that does not divide the layer's expert count is ignored.",
  },
  {
    key: "QWEN4_PF_SUB",
    label: "Dense tokens a pass in the prefill",
    kind: "number",
    group: PREFILL,
    placeholder: "0",
    unsetBehavior: "Unset, 0, empty, or a number up to the engine's own batch (128 at 4 GB): the engine's own batch, as before. A larger number makes each pass longer, with work buffers borrowed from the expert cache while the prompt is read.",
    explanation:
      "The dense part of the prefill (everything except the experts) reads the prompt in passes. A pass has a fixed cost, so fewer, longer passes are faster. Longer passes need bigger work buffers. They are borrowed from the expert cache only while the prompt is read, so a piece of the prompt then holds fewer tokens. Measured so far only as a direction: halving the batch made the prefill 34% slower.",
  },
  {
    key: "QWEN4_KERNEL_INFO",
    label: "Print what the compiler made of each kernel",
    kind: "toggle",
    group: DIAG,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: nothing is printed.",
    explanation:
      "For every GPU kernel the engine loads, prints one line with its name, how many registers it uses a thread, how many bytes it spills to local memory, and its shared memory. For finding a kernel that is slow because it spills. It is a test aid.",
  },
  {
    key: "QWEN4_PF_STREAM",
    label: "Stream the context once a layer during prefill (experimental)",
    kind: "number",
    group: PREFILL,
    placeholder: "0",
    unsetBehavior: "Unset, 0, or not a power of two from 8,192 to 262,144: the attention reads the context block by block, as before.",
    explanation:
      "Cells a tile holds when the attention of a long prompt copies the context's data from RAM to the GPU once a layer a piece, instead of many small reads. Try 65536. It turns on the two-half attention, costs about 62 KB of GPU memory a token of the piece plus two tiles, and adds up the positions in another order, so its result can differ from the old path by rounding.",
  },
  {
    key: "QWEN4_PF_STREAM_CHECK",
    label: "Compare the streamed attention with the old path",
    kind: "toggle",
    group: DIAG,
    exactOnValue: true,
    unsetBehavior: "Unset: no comparison.",
    explanation:
      "With the streamed attention on, the first attention layer of the first piece is also computed the old way, and the engine prints the largest difference between the two results for each sub-chunk. It is a test aid and slows that piece down.",
  },
  {
    key: "QWEN4_PF_ATTN2",
    label: "Attention of a piece in two halves (experimental)",
    kind: "toggle",
    group: PREFILL,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: one pass a sub-chunk, as before.",
    explanation:
      "For a long prompt read in pieces, this runs the projection and the position-picking of every token of a piece first, and the attention of every token after that. It changes no result and is not faster by itself. It prepares a later change that reads the context's data from RAM once a layer instead of many times. It costs about 61 KB of GPU memory a token of the piece, so a piece holds fewer tokens.",
  },
  {
    key: "QWEN4_LM_WINBUF",
    label: "Expert window buffers in the prefill",
    kind: "number",
    group: INTERNAL,
    placeholder: "1",
    unsetBehavior: "Unset: two buffers when the prompt fits in one piece with them, else one (without expert windows: two whole-layer buffers when they fit). 2 always asks for two, 0 or 1 for one.",
    explanation:
      "Two buffers let the GPU hold the next window's experts while it works on the current one. On the owner's PC at 4 GB a 4,041-token prompt read in 3.39 s with two against 3.99 s with one. The second buffer leaves less room for the piece itself, so a longer prompt, which needs several pieces, keeps one.",
  },
  {
    key: "QWEN4_PRE_S",
    label: "Prefill staging cap (rows)",
    kind: "number",
    group: PREFILL,
    placeholder: "",
    unsetBehavior: "Unset: no extra cap beyond the built-in one. Larger values are cut down to that built-in cap.",
    explanation:
      "Staging means lining prompts up in host memory before sending them to the GPU. This number caps how many rows are staged at once; it can only lower the built-in cap, never raise it.",
  },
  {
    key: "QWEN4_PREFILL_COMPACT",
    label: "Compact prefill expert lists",
    kind: "toggle",
    group: PREFILL,
    defaultOn: true,
    unsetBehavior: "Unset: on (the engine's default since 15 Dec 2026). Only the exact value 0 turns it off.",
    explanation:
      "Prefill is the first read of a prompt. During it, tokens are grouped by the expert they need. Turning this on packs those groups tighter and drops a scratch buffer, so a prompt needs fewer passes over the experts. Turn it off only to compare the two ways.",
  },
  {
    key: "QWEN4_PREFILL_DMA_OVERLAP",
    label: "Overlap expert transfers with prefill",
    kind: "toggle",
    group: PREFILL,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: transfers wait for the prefill step to finish.",
    explanation:
      "DMA is the direct memory transfer between RAM and the GPU, bypassing the CPU. Turning this on lets expert transfers run alongside prefill work instead of queueing behind it.",
  },
  {
    key: "QWEN4_PREFILL_DIRECT_X",
    label: "Read prefill inputs directly",
    kind: "toggle",
    group: PREFILL,
    defaultOn: true,
    unsetBehavior: "Unset: on (the engine's default since 15 Dec 2026). Only the exact value 0 turns it off.",
    explanation:
      "During prefill, the expert step can read each token's input row straight from the buffer it was written to, instead of keeping a second packed copy. That copy costs GPU memory, and without it a prompt needs fewer passes over the experts. It needs the compact expert lists, and the engine leaves it off on its own with QWEN4_MMA6 or QWEN4_MOE_IQ4XS.",
  },
  {
    key: "QWEN4_PREFILL_LDMATRIX",
    label: "Prefill matrix-load mode (advanced)",
    kind: "number",
    group: PREFILL,
    placeholder: "0",
    unsetBehavior: "Unset: 0, standard matrix loads. Only the lowest bits of the number are ever read.",
    explanation:
      "Matrix loads bring tiles of numbers into fast GPU cache. This sets how many loads of that kind prefill uses; it is a kernel-tuning knob mainly for benchmark sweeps.",
  },
  {
    key: "QWEN4_EARLY1",
    label: "Start prefill uploads earlier",
    kind: "toggle",
    defaultOn: true,
    group: PREFILL,
    unsetBehavior: "Unset: on (the engine's default since 15 Dec 2026; with expert windows it is always on). Only the exact value 0 turns it off.",
    explanation:
      "Uploading means copying expert weights from RAM to the GPU. Turning this on asks for the second transfer at the very start, so it follows the first without a pause. The cost is a slightly slower start of the token-embedding build, because the CPU threads share the work.",
  },
  {
    key: "QWEN4_MOE_SUB",
    label: "Turn off sorted prefill expert batches",
    kind: "toggle",
    group: PREFILL,
    unsetBehavior: "Unset: prefill experts are sorted into batches before running.",
    explanation:
      "Sorting groups tokens by expert so each expert runs once per batch. Turning this off keeps the unsorted order, which some kernel variants require for comparison.",
  },
  {
    key: "QWEN4_NO_SILUFUSE",
    label: "Turn off fused SiLU in prefill",
    kind: "toggle",
    group: PREFILL,
    unsetBehavior: "Unset: the fused SiLU runs when the layer sizes line up (multiples of 64).",
    explanation:
      "SiLU is a maths curve applied to activations (the numbers flowing through the network). Fusing applies it inside the neighbouring step instead of as a separate pass.",
  },

  /* ---------------- Attention, memory cache and recurrent layers ---------------- */
  {
    key: "QWEN4_KVC",
    label: "Host KV cache cells (0 = off)",
    kind: "number",
    group: ATTENTION,
    placeholder: "4096",
    unsetBehavior: "Unset: 4096 cells. Set 0 to turn the host KV cache off entirely.",
    explanation:
      "The KV cache holds the keys and values (K and V) computed for earlier tokens, so they need not be recomputed. This sets how many such cells may live in host RAM; 0 means no host cache at all.",
  },
  {
    key: "QWEN4_KVC_PF",
    label: "Prefetch KV cache blocks",
    kind: "toggle",
    group: ATTENTION,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: no prefetching.",
    explanation:
      "While attention runs, the blocks it will need next can be fetched early. Turning this on does that fetching ahead of time for short steps. Only the exact value 1 enables it.",
  },
  {
    key: "QWEN4_KVC_FUSE",
    label: "Fuse KV cache reads",
    kind: "toggle",
    group: ATTENTION,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: KV reads use the standard path.",
    explanation:
      "Fusing joins two nearby steps into one kernel (one GPU program), saving a round trip. This turns on the fused reading path for short steps. Only the exact value 1 enables it.",
  },
  {
    key: "QWEN4_KV_FIRST_CELLS",
    label: "First KV store size (cells)",
    kind: "number",
    group: ATTENTION,
    placeholder: "65536",
    unsetBehavior: "Unset: 65536 cells. Values below 256 are treated as 256.",
    explanation:
      "For long contexts the KV cache lives in locked host memory and doubles in size when it fills. This sets the starting size, so small conversations do not lock the full context up front.",
  },
  {
    key: "QWEN4_KV_GROW",
    label: "Lock the full context up front",
    kind: "toggle",
    group: ATTENTION,
    onValue: "0",
    unsetBehavior: "Unset: the KV store starts small and grows as needed. This switch works by setting the value 0, not 1.",
    explanation:
      "Growing means starting small and doubling the locked memory when the conversation outgrows it. Turning this switch on (value 0) locks the whole context size at once instead, as the engine originally did.",
  },
  {
    key: "QWEN4_PK_HOST",
    label: "Keep pooled indexer keys in host RAM",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: --vram-limit-gb moves pooled indexer keys to host RAM automatically when VRAM is tight.",
    explanation:
      "Moves the pooled sparse-attention indexer keys (~0.74 GB at 1M context) from VRAM into growing pinned host RAM. Value 1 forces host RAM; 0 forces VRAM.",
  },
  {
    key: "QWEN4_ATTN_PER",
    label: "Attention rows per pass (advanced)",
    kind: "number",
    group: ATTENTION,
    placeholder: "32",
    unsetBehavior: "Unset: 32.",
    explanation:
      "Attention compares each new token against earlier ones in batches. This sets how many rows one such batching pass handles; it is a GPU kernel tuning knob.",
  },
  {
    key: "QWEN4_ATC_WIN",
    label: "Attention window size (advanced)",
    kind: "number",
    group: ATTENTION,
    placeholder: "10240",
    unsetBehavior: "Unset: 10240.",
    explanation:
      "The tensor-core attention path works on windows of past tokens. This sets the window size in cells; it is a tuning knob for that kernel, not the model's context length.",
  },
  {
    key: "QWEN4_ATC_NS",
    label: "Attention window splits (advanced)",
    kind: "number",
    group: ATTENTION,
    placeholder: "2",
    unsetBehavior: "Unset: 2 splits, never fewer than 1.",
    explanation:
      "Splitting the attention window lets the GPU work on several pieces at once. This sets how many pieces the tensor-core path cuts the window into; it is a tuning knob.",
  },
  {
    key: "QWEN4_ATC1",
    label: "Use the first attention tile kernel",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: the second tile kernel (tc2) is used where it applies.",
    explanation:
      "A tile kernel processes the attention maths in blocks on tensor cores (the GPU's matrix units). Turning this on selects the first version of that kernel instead of the second.",
  },
  {
    key: "QWEN4_ATTN_HEAD",
    label: "Turn off the per-head attention path",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: the per-head path is used when there are 8 query heads per KV head.",
    explanation:
      "Attention runs one comparison set per head (an independent slice of the model). The per-head path handles those slices one by one. Turning this off falls back to the grouped path.",
  },
  {
    key: "QWEN4_ATTN2P",
    label: "Use a larger attention score buffer",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: a tiny 16-value score buffer is used.",
    explanation:
      "Attention scores are the weights saying how much each past token matters. This switch allocates a full-size buffer for them (sized by the context) instead of the tiny default scratch space.",
  },
  {
    key: "QWEN4_SCBIG",
    label: "Use the large attention score buffer (variant)",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: a tiny 16-value score buffer is used.",
    explanation:
      "Same large score buffer as the switch above, reached through a second name the kernel sweeps use. Turning either one on allocates the full-size buffer for attention scores.",
  },
  {
    key: "QWEN4_GDN_FUSE",
    label: "Turn off the fused gated-delta convolution",
    kind: "toggle",
    group: ATTENTION,
    onValue: "0",
    unsetBehavior: "Unset: the fused convolution and its spare buffer are on. This switch works by setting the value 0, not 1.",
    explanation:
      "Three of every four layers use a gated-delta network (GDN), a compact memory layer, and its convolution step can be fused with the next step. Turning this switch on (value 0) turns that fusion off.",
  },
  {
    key: "QWEN4_GDN2",
    label: "Turn off the GDN v2 path",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: the v2 path runs for multi-token steps with the common layer size.",
    explanation:
      "Versioned paths are alternative GPU programs for the same maths, kept for testing. Turning this off keeps the engine on the standard GDN path for these steps.",
  },
  {
    key: "QWEN4_GDN5",
    label: "Turn off the GDN v5 path",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: v5 is the default GDN path (the variable named v4 in the code).",
    explanation:
      "The v5 path is the current default program for the gated-delta layers. Turning this switch off leaves the older path as the only choice, which is useful when comparing the two.",
  },
  {
    key: "QWEN4_GDN6",
    label: "Try the GDN v6 path",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: v6 is off, even when v5 is on.",
    explanation:
      "The v6 path removes per-token synchronisation barriers from the gated-delta layers, so the GPU waits less. Measured about the same as v5 in the engine's own notes; this switch opts in.",
  },
  {
    key: "QWEN4_GDN_CK",
    label: "Try the chunked GDN kernel",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: the chunked kernel is off, unless a tensor-core chunked variant below is on.",
    explanation:
      "Chunking processes the recurrent layer in blocks, which suits long prompts. Turning this on uses that block kernel when the buffers are large enough.",
  },
  {
    key: "QWEN4_GDN_CK_TC",
    label: "Chunked GDN with tensor cores",
    kind: "toggle",
    group: ATTENTION,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: off.",
    explanation:
      "The chunked gated-delta kernel variant that uses tensor cores (the GPU's matrix units). Only the exact value 1 enables it, and only where the sizes line up.",
  },
  {
    key: "QWEN4_GDN_CK_TC1",
    label: "Chunked GDN tensor-core variant 1",
    kind: "toggle",
    group: ATTENTION,
    exactOnValue: true,
    unsetBehavior: "Unset, or any value other than exactly 1: off.",
    explanation:
      "A second tensor-core variant of the chunked gated-delta kernel, kept for comparison sweeps. Only the exact value 1 enables it.",
  },
  {
    key: "QWEN4_CONV_SEQ",
    label: "Turn off the sequential convolution path",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: the sequential convolution path runs for longer steps.",
    explanation:
      "The gated-delta layers include a short convolution over recent tokens. The sequential path does it one token at a time in order. Turning this off selects the parallel alternative.",
  },
  {
    key: "QWEN4_ISEL1",
    label: "Turn off two-step block selection",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: two-step selection is used for short steps over long contexts.",
    explanation:
      "For long contexts, attention first picks the most relevant blocks of past tokens, then reads them. The two-step version scores first and gathers second, in separate passes.",
  },
  {
    key: "QWEN4_NO_IDXTC",
    label: "Turn off tensor-core index selection",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: tensor-core index selection is on where the head sizes line up.",
    explanation:
      "Choosing which past blocks to read (index selection) can itself run on tensor cores. Turning this off uses the plain selection code instead.",
  },
  {
    key: "QWEN4_NO_ATTN_TC",
    label: "Turn off tensor-core attention",
    kind: "toggle",
    group: ATTENTION,
    unsetBehavior: "Unset: tensor-core attention is on for wide steps with the common head size.",
    explanation:
      "Tensor cores are the GPU units built for matrix maths, which is what attention scores are. Turning this off keeps attention on the regular GPU cores.",
  },

  /* ---------------- Diagnostics and benchmarks ---------------- */
  {
    key: "QWEN4_TRACE",
    label: "Routing trace log file",
    kind: "path",
    group: DIAG,
    placeholder: "D:\\trace.log",
    unsetBehavior: "Unset or empty: no trace file is written.",
    explanation:
      "The trace appends one line per token, per layer: which experts were picked and whether each was already in GPU memory. It is the raw material for cache simulations. A file that cannot be opened is reported once and the engine carries on.",
  },
  {
    key: "QWEN4_DMTP_T1_FIXTURE",
    label: "DMTP test fixture output file",
    kind: "path",
    group: INTERNAL,
    placeholder: "D:\\dmtp-t1.bin",
    unsetBehavior: "Unset: no fixture file is written.",
    explanation:
      "For testing the DMTP drafter, a separate small model that guesses the next tokens. When this is set, the engine writes one test file with its inner state at the first sampled token of a one-draft answer, then carries on as usual. The file must not exist yet.",
  },
  {
    key: "QWEN4_PPT",
    label: "Time each prefill part (0, 1 or 2)",
    kind: "number",
    group: DIAG,
    placeholder: "0",
    unsetBehavior: "Unset or 0: off, with no timing lines. 1 prints whole-prompt totals; 2 also splits by layer kind.",
    explanation:
      "Per-part timing measures how long each piece of reading a prompt takes. Levels 1 and 2 add GPU synchronisations (waits) around the work, so timed runs read slower than untimed ones.",
  },
  {
    key: "QWEN4_GPUTIME",
    label: "Measure GPU time per step",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset, or set to exactly 0: off. Any other value turns it on.",
    explanation:
      "GPU time uses hardware timers on the graphics card to split one decode step into phases (dense layers, routing, experts, copying). It shows whether the GPU is waiting on the CPU. Off by default: no timers, no extra lines.",
  },
  {
    key: "QWEN4_PROF",
    label: "Print CPU timing breakdown",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no extra timing lines are printed (some always-on counters still print at exit).",
    explanation:
      "This turns on the host-side profile: how the CPU's time splits across layer kinds, expert uploads, word lookups and copying, printed as milliseconds and percentages when a run ends.",
  },
  {
    key: "QWEN4_PROGRESS",
    label: "Print progress while working",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no progress lines. The engine still prints its usual start-up and summary lines.",
    explanation:
      "Progress lines report how far prefill and generation have got, for example one line per hundred tokens generated. Useful when watching a long prompt on the standard-output log.",
  },
  {
    key: "QWEN4_BENCH",
    label: "Run expert micro-benchmark at load",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no benchmark runs; the model loads normally.",
    explanation:
      "A micro-benchmark times the routed-expert GPU kernels on real weights during model loading (eight distinct experts versus one expert eight times). Its timings go to the log.",
  },
  {
    key: "QWEN4_BENCHMV",
    label: "Benchmark GEMV kernels, then exit",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no benchmark; the run continues normally.",
    explanation:
      "GEMV is matrix-times-vector maths, the main cost of generating one token at a time. Turning this on runs those kernel timings and exits the command-line run instead of answering.",
  },
  {
    key: "QWEN4_BENCHGEMM",
    label: "Benchmark GEMM kernels, then exit",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no benchmark; the run continues normally.",
    explanation:
      "GEMM is matrix-times-matrix maths, the main cost of reading a prompt many tokens at a time. Turning this on runs those kernel timings and exits the command-line run instead of answering.",
  },
  {
    key: "QWEN4_BENCHDOWN",
    label: "Benchmark the down-projection kernel",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: the down-projection timings are not printed.",
    explanation:
      "The down projection is the last maths step inside each expert. Turning this on adds its kernel timings to the exit summary of a command-line run.",
  },
  {
    key: "QWEN4_BENCH_EX",
    label: "Benchmark expert subsets (count)",
    kind: "number",
    group: DIAG,
    placeholder: "32",
    unsetBehavior: "Unset: 32 experts are sampled for the benchmark.",
    explanation:
      "Inside the down-projection benchmark, this many real experts are picked to time. It only matters while a benchmark switch above is on.",
  },
  {
    key: "QWEN4_BENCH_ROWS",
    label: "Benchmark token rows (count)",
    kind: "number",
    group: DIAG,
    placeholder: "256",
    unsetBehavior: "Unset: 256 rows are timed per sampled expert.",
    explanation:
      "A row is one token's numbers. This sets how many token rows the down-projection benchmark runs per expert. It only matters while a benchmark switch above is on.",
  },
  {
    key: "QWEN4_CMP5",
    label: "Compare against the MMA5 kernel (benchmark)",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: the MMA6 kernel is the comparison target.",
    explanation:
      "MMA versions are alternative GPU matrix kernels. In the benchmark harness, this switch picks the older MMA5 kernel as the one to compare against instead of MMA6.",
  },
  {
    key: "QWEN4_CMP7",
    label: "Compare against the MMA7 kernel (benchmark)",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: the MMA6 kernel is the comparison target (unless MMA5 above is on).",
    explanation:
      "MMA versions are alternative GPU matrix kernels. In the benchmark harness, this switch picks the newer MMA7 kernel as the one to compare against instead of MMA6.",
  },
  {
    key: "QWEN4_TIMEDOWN",
    label: "Time the down projection",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no extra timing is taken around the down projection.",
    explanation:
      "Timing here measures only the expert down-projection kernel, separately from the rest of the layer. It adds small timing overhead while on.",
  },
  {
    key: "QWEN4_KVC_STATS",
    label: "Print KV cache statistics",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: KV cache statistics are not printed at exit.",
    explanation:
      "At the end of a command-line run, this prints how the host KV cache (the RAM copy of past tokens' keys and values) was used: hits, misses and sizes.",
  },
  {
    key: "QWEN4_PFHASH",
    label: "Print prefill hash diagnostics",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no hash diagnostics are printed.",
    explanation:
      "A hash is a short fingerprint of numbers. Turning this on prints fingerprints of prefill results, so two runs can be checked for giving identical answers.",
  },
  {
    key: "QWEN4_GEN_IDS",
    label: "Print generated token IDs and hash",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: generated token IDs and their hash are not printed.",
    explanation:
      "At the end of a command-line run, prints the generated token IDs and their FNV-1a hash so two runs can be checked for identical greedy output.",
  },
  {
    key: "QWEN4_FAKE_HIT",
    label: "Count expert misses as hits (benchmark only)",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: misses behave normally.",
    explanation:
      "Benchmark only: when an expert is missing from GPU memory, this pretends it was there. That removes copy time from measurements so the rest of the cost can be seen cleanly. Answers are unaffected.",
  },
  {
    key: "QWEN4_PFT",
    label: "Print prefill timing lines",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no per-call prefill timing lines.",
    explanation:
      "This adds timing prints around prefill calls, showing how long reading the prompt took in each spot. It is part of the engine's timing toolkit alongside the per-part timer above.",
  },
  {
    key: "QWEN4_ATC_CHECK",
    label: "Print attention tile checks",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no check lines (the maths still runs the same way).",
    explanation:
      "Checks compare a kernel's answers against a trusted reference and print any mismatch. This one covers the tensor-core attention tiles, only for wide steps past token 8192.",
  },
  {
    key: "QWEN4_FPTC_CHECK",
    label: "Print tensor-core prefill checks",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no check lines. Also needs the tensor-core prefill switch on.",
    explanation:
      "Checks compare a kernel's answers against a trusted reference and print any mismatch (at most a few lines). This one covers the tensor-core floating-point prefill path.",
  },
  {
    key: "QWEN4_GDN_CHECK",
    label: "Print chunked GDN checks",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no check lines. Also needs a chunked GDN kernel on.",
    explanation:
      "Checks compare the chunked gated-delta kernel's answers against a trusted reference and print any mismatch, a few lines at most.",
  },
  {
    key: "QWEN4_GDN6_CHECK",
    label: "Print GDN v6 checks",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no check lines. Also needs the v5 and v6 paths on.",
    explanation:
      "Checks compare the experimental v6 gated-delta path against the reference and print any mismatch, a few lines at most.",
  },
  {
    key: "QWEN4_IDX_CHECK",
    label: "Print index-selection checks",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no check lines.",
    explanation:
      "Checks verify that block index selection for long contexts picks the same blocks as the trusted reference. Prints only past token 16384, only a few lines.",
  },
  {
    key: "QWEN4_ISEL_CHECK",
    label: "Print two-step selection checks",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no check lines.",
    explanation:
      "Checks verify the two-step block-selection maths against a trusted reference and print any mismatch, a few lines at most.",
  },
  {
    key: "QWEN4_SILU_CHECK",
    label: "Print SiLU fusion checks",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no check lines.",
    explanation:
      "SiLU is a maths curve applied to activations. This check compares the fused version (inside the neighbouring step) against doing it separately, and reports the difference during prefill.",
  },
  {
    key: "QWEN4_SORT_CHECK",
    label: "Print expert-sort checks",
    kind: "toggle",
    group: DIAG,
    unsetBehavior: "Unset: no check lines.",
    explanation:
      "During prefill, tokens are sorted by expert. This check verifies that sorting against a trusted order and prints any mismatch.",
  },

  /* ---------------- Internal kernel switches ---------------- */
  {
    key: "QWEN4_NO_GEMM",
    label: "Turn off GEMM prefill kernels",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the int8 GEMM kernels run for wide prefill steps.",
    explanation:
      "Internal test switch. GEMM (matrix-times-matrix) kernels speed up reading prompts; turning this off forces the older paths, to measure the difference. Leave it off unless you are reproducing a specific test.",
  },
  {
    key: "QWEN4_NO_GEMMFP",
    label: "Turn off floating-point GEMM prefill",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the floating-point GEMM path runs for full-precision weights.",
    explanation:
      "Internal test switch. Some dense weights are stored at full precision, and GEMM handles those. Turning this off falls back to the plain kernels for them.",
  },
  {
    key: "QWEN4_NO_Q8RH",
    label: "Turn off the Q8R hybrid GEMM",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the Q8R hybrid kernel is available for wide prefill steps.",
    explanation:
      "Internal test switch. Q8R is a tiled 8-bit weight layout the fast prefill kernel expects. Turning this off keeps prefill on the generic kernels.",
  },
  {
    key: "QWEN4_NO_Q8RI8",
    label: "Turn off the Q8R int8 GEMM pairing",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: Q8R weights may pair with int8 inputs in prefill.",
    explanation:
      "Internal test switch. This disables one input pairing of the tiled 8-bit prefill kernel while leaving the others available.",
  },
  {
    key: "QWEN4_Q8R_F32",
    label: "Turn off the Q8R float fallback",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: float inputs may use the Q8R kernel's fallback path.",
    explanation:
      "Internal test switch. When prefill inputs arrive as plain floats, the Q8R kernel has a fallback for them. Turning this off removes that fallback.",
  },
  {
    key: "QWEN4_NO_MIXQ8",
    label: "Turn off the Q8 mixer kernel",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the Q8 mixer kernel runs for wide steps.",
    explanation:
      "Internal test switch. The mixer is the dense part of each layer (the non-expert maths). This turns off its 8-bit kernel variant for wide steps.",
  },
  {
    key: "QWEN4_NO_COMBRES",
    label: "Turn off the combined residual path",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the combined residual path runs in prefill expert steps.",
    explanation:
      "Internal test switch. A residual is the running sum each layer adds to. The combined path folds that addition into the expert step; turning this off does it separately.",
  },
  {
    key: "QWEN4_NO_FUSE2",
    label: "Turn off the second fusion",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the second fusion runs when sizes line up (small mixes, F32 gate).",
    explanation:
      "Internal test switch. Fusing joins the gate, up-projection and activation maths into fewer kernels. This turns off the second of those fusions.",
  },
  {
    key: "QWEN4_FP2",
    label: "Use the FP2 kernel variant",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the FP3 kernel is preferred where it applies, else the standard path.",
    explanation:
      "Internal test switch. FP2 and FP3 are floating-point prefill kernel variants. Turning this on selects FP2 where FP3 does not apply.",
  },
  {
    key: "QWEN4_FP_NOSPLIT",
    label: "Turn off split floating-point prefill",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: wide float layers may split across more blocks to fill the GPU.",
    explanation:
      "Internal test switch. Splitting spreads one matrix multiply over more GPU blocks. Turning this off keeps the unsplit shape, for comparison.",
  },
  {
    key: "QWEN4_FPTC",
    label: "Use tensor-core floating-point prefill",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: float prefill uses the regular cores.",
    explanation:
      "Internal test switch. Tensor cores are the GPU's matrix units; this routes floating-point prefill multiplies through them where the sizes allow.",
  },
  {
    key: "QWEN4_NO_FP3",
    label: "Turn off the FP3 kernel",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: FP3 runs where output sizes line up and tensor-core float mode is off.",
    explanation:
      "Internal test switch. FP3 is a floating-point prefill kernel variant. Turning this off leaves FP2 (above) or the standard path.",
  },
  {
    key: "QWEN4_MMA2",
    label: "Use the MMA2 kernel variant",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: aligned experts use MMA3, others MMA2.",
    explanation:
      "Internal test switch. MMA versions are alternative GPU matrix kernels for experts. Turning this on forces MMA2 even where MMA3 would normally be picked.",
  },
  {
    key: "QWEN4_MMA6",
    label: "Turn off the MMA6 kernel path",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: MMA6 is available for aligned prefill shapes.",
    explanation:
      "Internal test switch. MMA6 is a newer expert matrix kernel used in prefill under narrow conditions. Turning this off keeps prefill on the older kernels.",
  },
  {
    key: "QWEN4_MMA8",
    label: "Enable Expert GEMM v8 prefill kernels",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: prefill uses the default MMA3/MMA6 expert kernels.",
    explanation:
      "Opt-in schedule change for the prefill expert GEMM (bit-exact with MMA3) that loads weights with ordinary loads two stages ahead into registers.",
  },
  {
    key: "QWEN4_NO_CARVEOUT",
    label: "Leave default shared-memory carveout for MMA8",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: MMA8 kernels request the maximum shared-memory carveout so two blocks fit per SM.",
    explanation:
      "Internal benchmark switch that skips setting the shared-memory carveout attribute on MMA8 kernels.",
  },
  {
    key: "QWEN4_CARVEOUT_OLD",
    label: "Request 100% shared-memory carveout for MMA3/Q8R",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: older MMA3 and Q8R kernels keep the driver default shared-memory carveout.",
    explanation:
      "Internal benchmark switch that applies the shared-memory carveout attribute to older MMA3 and Q8R prefill kernels.",
  },
  {
    key: "QWEN4_MOE_MMA1",
    label: "Use the MMA1 expert kernel",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the standard expert kernels are used.",
    explanation:
      "Internal test switch. MMA1 is an early tensor-core kernel for routed experts, kept in the harness for comparison against the current kernels.",
  },
  {
    key: "QWEN4_MOE_IQ4XS",
    label: "Use the IQ4_XS expert kernel variant",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: IQ4_XS experts (a packed 4-bit file type) use the standard kernel.",
    explanation:
      "Internal test switch. For experts stored in the IQ4_XS packed format, this selects a dedicated kernel variant instead of the generic one.",
  },
  {
    key: "QWEN4_I8V1",
    label: "Turn off the int8 v1 kernel path",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the int8 v1 path is available for even-sized inputs.",
    explanation:
      "Internal test switch. Turning this off keeps wide prefill on the other int8 kernel versions.",
  },
  {
    key: "QWEN4_HC_F16",
    label: "Load HC weights as fp16 (more VRAM)",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: HC weights are stored in VRAM as compact Q8R (half the bytes of fp16).",
    explanation:
      "HC (hyper-connection) weights are the mixing weights used in every layer. Turning this on keeps them at full fp16 precision in GPU memory, at roughly double the memory cost.",
  },
  {
    key: "QWEN4_NO_HCPERM",
    label: "Turn off the permuted HC upload order",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: HC up-projections upload in stream-minor (per-stream grouped) order.",
    explanation:
      "Internal test switch. Upload order decides how the four HC streams are laid out in GPU memory. Turning this off keeps the model's file order instead.",
  },
  {
    key: "QWEN4_DENSE_Q8_0",
    label: "Turn off Q8 dense mixer matrices",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: dense mixer matrices use the Q8R layout for the tiled int8 prefill kernel.",
    explanation:
      "Internal test switch. Dense (non-expert) matrices can be repacked into the tiled 8-bit Q8R layout at load. Turning this off keeps the file layout.",
  },
  {
    key: "QWEN4_V1",
    label: "Use the v1 mixer path",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: v1 is used only when the layer shape requires it (not the Q8R layout).",
    explanation:
      "Internal test switch. V1 is the original mixer kernel path. Turning this on selects it more often, for comparing old and new mixer maths.",
  },
  {
    key: "QWEN4_V1MIX",
    label: "Use the v1 mixer variant",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: v1 mixing follows the same narrow condition as the v1 path above.",
    explanation:
      "Internal test switch. A second name that also selects the v1 mixer path, used by the kernel sweeps.",
  },
  {
    key: "QWEN4_V1COMB",
    label: "Turn off the v1 combine path",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the v1 combine runs when neither v1 switch above is on.",
    explanation:
      "Internal test switch. The combine adds expert results back into the running sum. This turns off the v1 version of that step.",
  },
  {
    key: "QWEN4_IDS1",
    label: "Turn off ids-first expert routing",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: routing works ids-first (token ids grouped before weights).",
    explanation:
      "Internal test switch. Ids-first routing groups tokens by expert id before any weight maths. Turning this off uses the other routing order in the hybrid path.",
  },
  {
    key: "QWEN4_FULL_LOGITS",
    label: "Keep full output logits",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: only the needed logits are produced, except for single-row full-vocabulary calls.",
    explanation:
      "Logits are the model's raw scores for every possible next word. Turning this on keeps the full score row around longer, which the drafting checks need. It costs memory and time.",
  },
  {
    key: "QWEN4_HOST_SORT",
    label: "Turn off on-GPU expert sorting",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: prefill experts are sorted on the GPU.",
    explanation:
      "Internal test switch. Sorting tokens by expert can happen on the GPU or be sent back to the CPU. Turning this off uses the host (CPU) sorting.",
  },
  {
    key: "QWEN4_PREFETCH",
    label: "Prefetch prefill rows to pinned memory",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: no pinned prefetch buffer is allocated for wide steps.",
    explanation:
      "Internal test switch. Pinned memory is RAM locked for fast GPU transfers. Turning this on stages upcoming prefill rows there early.",
  },
  {
    key: "QWEN4_ROWS_HTOD",
    label: "Turn off direct row transfers",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: CPU result rows are copied straight to the GPU (host-to-device) in the hybrid path.",
    explanation:
      "Internal test switch. When experts run on the CPU, their result rows must reach the GPU. Turning this off leaves those rows to the slower combined path.",
  },
  {
    key: "QWEN4_NOTILES",
    label: "Turn off tiled expert batches",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: prefill experts run in tiles (blocks).",
    explanation:
      "Internal test switch. Tiling processes experts in blocks that fit GPU cache. Turning this off runs them untiled, for comparison.",
  },
  {
    key: "QWEN4_DOWN2",
    label: "Use the second down-projection kernel",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: the standard down-projection kernel is used.",
    explanation:
      "Internal test switch. The down projection is the last maths step inside each expert. This selects its second kernel variant where the harness offers both.",
  },
  {
    key: "QWEN4_XN_EAGER",
    label: "Turn off eager HC mixing",
    kind: "toggle",
    group: INTERNAL,
    unsetBehavior: "Unset: eager HC mixing is allowed where the sizes line up.",
    explanation:
      "Internal test switch. HC (hyper-connection) mixing blends the four streams each layer carries. Eager mixing does that blend as soon as the inputs are ready; turning this off always waits for the standard path.",
  },
];

/* ------------------------------------------------------------------ *
 * Lookup and known/custom split
 * ------------------------------------------------------------------ */

const BY_KEY = new Map(QWEN4_ENV_VARS.map((entry) => [entry.key, entry]));

/** The registry entry for `key`, or undefined for a custom/unknown key. */
export function qwen4EnvVar(key: string): Qwen4EnvVar | undefined {
  return BY_KEY.get(key);
}

/** True when `key` is one of the known engine variables above. */
export function isKnownQwen4EnvKey(key: string): boolean {
  return BY_KEY.has(key);
}

/** Every known key, for filtering the free-form editor down to custom keys. */
export const KNOWN_QWEN4_ENV_KEYS: ReadonlySet<string> = new Set(BY_KEY.keys());

/**
 * Split an env object into the known (guided) part and the custom
 * (free-form editor) part. The two parts are disjoint, so merging them
 * back with `{ ...known, ...custom }` reproduces the original object.
 */
export function splitQwen4Env(env: Record<string, string>): {
  known: Record<string, string>;
  custom: Record<string, string>;
} {
  const known: Record<string, string> = {};
  const custom: Record<string, string> = {};
  for (const [key, value] of Object.entries(env)) {
    if (isKnownQwen4EnvKey(key)) known[key] = value;
    else custom[key] = value;
  }
  return { known, custom };
}
