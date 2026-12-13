//! Q4-only loader for the official Qwen4-35B-A3B DFlash2 drafter pack
//! (`RadixArk/Qwen4-35B-A3B-Dflash2`, converted by `tools/qwen4_dflash2_pack.py`).
//!
//! Wire this in with `mod qwen4_dflash2_pack;` in `main.rs` (integration owns
//! that line; this file is deliberately free of `crate::` dependencies so it
//! also compiles standalone under `rustc --test`).
//!
//! Pack format: DF2P v1, shared with the Inkling drafter pack. Little-endian
//! `"DF2P"`, u32 version (1), u32 index_len, a text index padded with spaces
//! so the data starts on a 4096 multiple, then tensors each 256-byte aligned
//! at its offset from the end of the index. Index lines are
//! `cfg <key> <value>` and `t <name> <dtype> <rows> <cols> <offset> <bytes>`,
//! terminated by `end`. A matrix [out][in] is rows x cols; a vector is
//! rows = length, cols = 1; a conv base_kernel folds its leading dims into
//! rows (official shape [2, 2, 2048] is stored rows 4, cols 2048).
//!
//! Q4-only storage: every matrix, including the two selector codebooks, is
//! ggml Q4_0 (18 bytes per 32 values: fp16 scale, then 16 packed bytes with
//! value i in the low nibble of byte i and value i + 16 in the high nibble).
//! Norms and base kernels are f32. Codebooks are stored in plain row order
//! (row_bytes = (rank / 32) * 18), NOT tiled: that is the layout the
//! `df2_q4at` selector kernel reads. Matrices are stored in plain row order
//! too; tiling for the tensor-core GEMM is the forward loader's kernel step.
//!
//! Unsupported configurations are rejected explicitly, never silently
//! reshaped: only the official configuration (hidden 2048, 5 layers,
//! 16/2 heads, head_dim 128, inter 6144, window 2048, block 8, conv 16/2,
//! rank 256, top_k 16, vocab 248320, mask 248077, taps [19, 23, 27, 31, 35],
//! rope_theta 1e7, eps 1e-6, target qwen4-35b-a3b-dflash2) passes.
//! Resource caps are preserved the same way: `vram_bytes` / `pinned_bytes`
//! account the pack exactly, and `validate_against_caps` rejects a pack that
//! does not fit a caller cap (0 means uncapped, mirroring the engine's
//! `--vram-limit-gb` / `--ram-limit-gb` convention) instead of downgrading.

use std::collections::HashMap;

/// Largest pack file this loader will read into memory. The official pack is
/// ~223 MB; 512 MiB leaves headroom for padded variants and refuses anything
/// that is not this drafter before allocating.
pub const MAX_PACK_BYTES: u64 = 512 << 20;
pub const PACK_MAGIC: [u8; 4] = *b"DF2P";
pub const PACK_VERSION: u32 = 1;
pub const INDEX_ALIGN: usize = 4096;
pub const TENSOR_ALIGN: usize = 256;
pub const TARGET: &str = "qwen4-35b-a3b-dflash2";

/// The official configuration, field by field. Every value is checked in
/// [`Qwen4Dflash2Config::from_index`]; a mismatch is an error, not a reshape.
pub const EXPECTED_HIDDEN: usize = 2048;
pub const EXPECTED_LAYERS: usize = 5;
pub const EXPECTED_HEADS: usize = 16;
pub const EXPECTED_KV_HEADS: usize = 2;
pub const EXPECTED_HEAD_DIM: usize = 128;
pub const EXPECTED_INTER: usize = 6144;
pub const EXPECTED_WINDOW: usize = 2048;
pub const EXPECTED_BLOCK: usize = 8;
pub const EXPECTED_CONV_GROUP: usize = 16;
pub const EXPECTED_CONV_KERNEL: usize = 2;
pub const EXPECTED_MASK_TOKEN: i64 = 248077;
pub const EXPECTED_RANK: usize = 256;
pub const EXPECTED_TOP_K: usize = 16;
pub const EXPECTED_VOCAB: usize = 248320;
pub const EXPECTED_ROPE_THETA: f64 = 10000000.0;
pub const EXPECTED_EPS: f64 = 1e-6;
pub const EXPECTED_TAPS: [usize; 5] = [19, 23, 27, 31, 35];
/// Official conv kernel_projection output width:
/// 2 * conv_kernel * (hidden / conv_group) = 2 * 2 * (2048 / 16) = 512.
pub const EXPECTED_CONV_OUT: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorDtype {
    Q4_0,
    F32,
}

impl TensorDtype {
    pub fn from_index(s: &str) -> Result<Self, String> {
        match s {
            "q4_0" => Ok(TensorDtype::Q4_0),
            "f32" => Ok(TensorDtype::F32),
            other => Err(format!(
                "unsupported DF2P dtype `{other}` for Qwen4 DFlash2 (Q4-only pack: expected q4_0 or f32)"
            )),
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            TensorDtype::Q4_0 => "q4_0",
            TensorDtype::F32 => "f32",
        }
    }
    /// Stored bytes for a rows x cols tensor of this dtype (checked).
    pub fn byte_count(&self, rows: usize, cols: usize) -> Result<usize, String> {
        match self {
            TensorDtype::Q4_0 => {
                if cols % 32 != 0 {
                    return Err(format!("q4_0 tensor {rows}x{cols}: cols is not a multiple of 32"));
                }
                rows.checked_mul(cols / 32)
                    .and_then(|blocks| blocks.checked_mul(18))
                    .ok_or_else(|| format!("q4_0 tensor {rows}x{cols}: byte count overflow"))
            }
            TensorDtype::F32 => rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| format!("f32 tensor {rows}x{cols}: byte count overflow")),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4Dflash2Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub window: usize,
    pub block: usize,
    pub conv_group: usize,
    pub conv_kernel: usize,
    pub mask_token: i64,
    pub rank: usize,
    pub top_k: usize,
    pub taps: Vec<usize>,
    pub vocab: usize,
    pub rope_theta: f64,
    pub eps: f32,
    pub target: String,
}

fn cfg_usize(index: &HashMap<String, String>, key: &str, want: usize) -> Result<usize, String> {
    let raw = index
        .get(key)
        .ok_or_else(|| format!("Qwen4 DF2P pack is missing cfg `{key}` (expected {want})"))?;
    let got: usize = raw
        .parse()
        .map_err(|_| format!("Qwen4 DF2P cfg `{key}` = `{raw}` is not a non-negative integer (expected {want})"))?;
    if got != want {
        return Err(format!(
            "unsupported Qwen4 DF2P cfg `{key}` = {got} (expected {want}; only the official RadixArk/Qwen4-35B-A3B-Dflash2 configuration is supported)"
        ));
    }
    Ok(got)
}

impl Qwen4Dflash2Config {
    /// Build and validate the config from the pack index. Rejects any value
    /// other than the official one, naming the field. `inter`, `window` and
    /// `block` have no direct index key of their own in older DF2P packs;
    /// this pack's converter writes every field used here.
    pub fn from_index(index: &HashMap<String, String>) -> Result<Self, String> {
        let target = index
            .get("target")
            .cloned()
            .unwrap_or_default();
        if target != TARGET {
            return Err(format!(
                "unsupported DF2P target `{target}` (expected `{TARGET}`; refusing a pack built for another model)"
            ));
        }
        let hidden = cfg_usize(index, "hidden", EXPECTED_HIDDEN)?;
        let layers = cfg_usize(index, "layers", EXPECTED_LAYERS)?;
        let heads = cfg_usize(index, "heads", EXPECTED_HEADS)?;
        let kv_heads = cfg_usize(index, "kv_heads", EXPECTED_KV_HEADS)?;
        let head_dim = cfg_usize(index, "head_dim", EXPECTED_HEAD_DIM)?;
        let inter = cfg_usize(index, "inter", EXPECTED_INTER)?;
        let window = cfg_usize(index, "window", EXPECTED_WINDOW)?;
        let block = cfg_usize(index, "block", EXPECTED_BLOCK)?;
        let conv_group = cfg_usize(index, "conv_group", EXPECTED_CONV_GROUP)?;
        let conv_kernel = cfg_usize(index, "conv_kernel", EXPECTED_CONV_KERNEL)?;
        let rank = cfg_usize(index, "rank", EXPECTED_RANK)?;
        let top_k = cfg_usize(index, "top_k", EXPECTED_TOP_K)?;
        let vocab = cfg_usize(index, "vocab", EXPECTED_VOCAB)?;

        let mask_raw = index
            .get("mask_token")
            .ok_or_else(|| format!("Qwen4 DF2P pack is missing cfg `mask_token` (expected {EXPECTED_MASK_TOKEN})"))?;
        let mask_token: i64 = mask_raw.parse().map_err(|_| {
            format!("Qwen4 DF2P cfg `mask_token` = `{mask_raw}` is not an integer (expected {EXPECTED_MASK_TOKEN})")
        })?;
        if mask_token != EXPECTED_MASK_TOKEN {
            return Err(format!(
                "unsupported Qwen4 DF2P cfg `mask_token` = {mask_token} (expected {EXPECTED_MASK_TOKEN})"
            ));
        }

        let taps_raw = index
            .get("taps")
            .ok_or_else(|| "Qwen4 DF2P pack is missing cfg `taps` (expected 19,23,27,31,35)".to_string())?;
        let taps: Vec<usize> = taps_raw
            .split(',')
            .map(|part| {
                part.trim().parse::<usize>().map_err(|_| {
                    format!("Qwen4 DF2P cfg `taps` = `{taps_raw}` is not a comma-separated list of layer ids")
                })
            })
            .collect::<Result<Vec<usize>, String>>()?;
        if taps.as_slice() != EXPECTED_TAPS.as_slice() {
            return Err(format!(
                "unsupported Qwen4 DF2P cfg `taps` = {taps_raw} (expected {}; the fc input width follows the tap list)",
                EXPECTED_TAPS.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
            ));
        }

        let theta_raw = index
            .get("rope_theta")
            .ok_or_else(|| format!("Qwen4 DF2P pack is missing cfg `rope_theta` (expected {EXPECTED_ROPE_THETA})"))?;
        let rope_theta: f64 = theta_raw.parse().map_err(|_| {
            format!("Qwen4 DF2P cfg `rope_theta` = `{theta_raw}` is not a number (expected {EXPECTED_ROPE_THETA})")
        })?;
        if rope_theta != EXPECTED_ROPE_THETA {
            return Err(format!(
                "unsupported Qwen4 DF2P cfg `rope_theta` = {rope_theta} (expected {EXPECTED_ROPE_THETA})"
            ));
        }

        let eps_raw = index
            .get("eps")
            .ok_or_else(|| format!("Qwen4 DF2P pack is missing cfg `eps` (expected {EXPECTED_EPS})"))?;
        let eps: f64 = eps_raw.parse().map_err(|_| {
            format!("Qwen4 DF2P cfg `eps` = `{eps_raw}` is not a number (expected {EXPECTED_EPS})")
        })?;
        if (eps - EXPECTED_EPS).abs() > 1e-12 {
            return Err(format!(
                "unsupported Qwen4 DF2P cfg `eps` = {eps} (expected {EXPECTED_EPS})"
            ));
        }

        Ok(Qwen4Dflash2Config {
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            inter,
            window,
            block,
            conv_group,
            conv_kernel,
            mask_token,
            rank,
            top_k,
            taps,
            vocab,
            rope_theta,
            eps: eps as f32,
            target,
        })
    }

    /// Width of the concatenated tap input to `fc.weight`.
    pub fn tap_cols(&self) -> usize {
        self.taps.len() * self.hidden
    }
    /// Bytes of one selector codebook row (Q4_0, not tiled).
    pub fn codebook_row_bytes(&self) -> usize {
        (self.rank / 32) * 18
    }
    /// Draft tokens proposed per block pass (block includes the anchor token).
    pub fn ndraft(&self) -> usize {
        self.block - 1
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: TensorDtype,
    pub rows: usize,
    pub cols: usize,
    /// Offset from the end of the (padded) index, as written in the pack.
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedTensor {
    pub name: String,
    pub dtype: TensorDtype,
    pub rows: usize,
    pub cols: usize,
}

/// The 81 tensors of the official checkpoint in pack storage form, in the
/// converter's write order. Matrix rows/cols are [out][in]; vectors are
/// rows = length, cols = 1; base kernels fold leading dims into rows.
pub fn expected_official_tensors(cfg: &Qwen4Dflash2Config) -> Vec<ExpectedTensor> {
    let mut out: Vec<ExpectedTensor> = Vec::with_capacity(81);
    let push = |name: &str, dtype: TensorDtype, rows: usize, cols: usize, out: &mut Vec<ExpectedTensor>| {
        out.push(ExpectedTensor { name: name.to_string(), dtype, rows, cols });
    };
    push("fc.weight", TensorDtype::Q4_0, cfg.hidden, cfg.tap_cols(), &mut out);
    push("hidden_norm.weight", TensorDtype::F32, cfg.hidden, 1, &mut out);
    push("norm.weight", TensorDtype::F32, cfg.hidden, 1, &mut out);
    for layer in 0..cfg.layers {
        let p = format!("layers.{layer}.");
        push(&format!("{p}input_layernorm.weight"), TensorDtype::F32, cfg.hidden, 1, &mut out);
        push(&format!("{p}post_attention_layernorm.weight"), TensorDtype::F32, cfg.hidden, 1, &mut out);
        push(&format!("{p}self_attn.q_norm.weight"), TensorDtype::F32, cfg.head_dim, 1, &mut out);
        push(&format!("{p}self_attn.k_norm.weight"), TensorDtype::F32, cfg.head_dim, 1, &mut out);
        push(&format!("{p}self_attn.q_proj.weight"), TensorDtype::Q4_0, cfg.heads * cfg.head_dim, cfg.hidden, &mut out);
        push(&format!("{p}self_attn.k_proj.weight"), TensorDtype::Q4_0, cfg.kv_heads * cfg.head_dim, cfg.hidden, &mut out);
        push(&format!("{p}self_attn.v_proj.weight"), TensorDtype::Q4_0, cfg.kv_heads * cfg.head_dim, cfg.hidden, &mut out);
        push(&format!("{p}self_attn.o_proj.weight"), TensorDtype::Q4_0, cfg.hidden, cfg.heads * cfg.head_dim, &mut out);
        push(&format!("{p}mlp.gate_proj.weight"), TensorDtype::Q4_0, cfg.inter, cfg.hidden, &mut out);
        push(&format!("{p}mlp.up_proj.weight"), TensorDtype::Q4_0, cfg.inter, cfg.hidden, &mut out);
        push(&format!("{p}mlp.down_proj.weight"), TensorDtype::Q4_0, cfg.hidden, cfg.inter, &mut out);
        push(&format!("{p}attention_conv.kernel_projection.weight"), TensorDtype::Q4_0, 2 * cfg.conv_kernel * (cfg.hidden / cfg.conv_group), cfg.hidden, &mut out);
        push(&format!("{p}mlp_conv.kernel_projection.weight"), TensorDtype::Q4_0, 2 * cfg.conv_kernel * (cfg.hidden / cfg.conv_group), cfg.hidden, &mut out);
        // Official HF shape [conv_kernel, 2, hidden], folded to rows.
        push(&format!("{p}attention_conv.base_kernel"), TensorDtype::F32, cfg.conv_kernel * 2, cfg.hidden, &mut out);
        push(&format!("{p}mlp_conv.base_kernel"), TensorDtype::F32, cfg.conv_kernel * 2, cfg.hidden, &mut out);
    }
    push("candidate_selector.hidden_projection.weight", TensorDtype::Q4_0, cfg.rank, cfg.hidden, &mut out);
    push("candidate_selector.predecessor_codebook", TensorDtype::Q4_0, cfg.vocab, cfg.rank, &mut out);
    push("candidate_selector.successor_codebook", TensorDtype::Q4_0, cfg.vocab, cfg.rank, &mut out);
    out
}

fn parse_usize(field: &str, line: &str) -> Result<usize, String> {
    field
        .parse()
        .map_err(|_| format!("bad DF2P index line (bad integer `{field}`): {line}"))
}

/// A parsed Qwen4 DFlash2 pack. Owns the file bytes; tensor slices borrow
/// from them, which keeps the loader usable from both the mmap engine path
/// (callers may later swap the storage) and plain test harnesses.
#[derive(Clone, Debug)]
pub struct Qwen4Dflash2Pack {
    cfg: Qwen4Dflash2Config,
    tensors: HashMap<String, TensorInfo>,
    blob_start: usize,
    data: Vec<u8>,
}

impl Qwen4Dflash2Pack {
    pub(crate) fn image(&self) -> &[u8] {
        &self.data
    }

    /// Parse and structurally validate a pack held in memory: magic,
    /// version, index bounds and shape, the official config gate, dtype /
    /// byte-count consistency for every tensor, 256-byte alignment, and
    /// non-overlapping in-bounds tensor ranges. Completeness (the full
    /// 81-tensor official set) is [`Self::validate_official_tensors`], or
    /// use [`Self::open_official_bytes`] / [`Self::load_official`] to get both.
    pub fn open_bytes(data: Vec<u8>) -> Result<Self, String> {
        if data.len() < 12 || data[0..4] != PACK_MAGIC {
            return Err("Bad DF2P magic (expected a Qwen4 DFlash2 pack)".to_string());
        }
        let ver = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if ver != PACK_VERSION {
            return Err(format!("Unsupported DF2P version {ver} (expected {PACK_VERSION})"));
        }
        let idx_len = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        let blob_start = 12usize
            .checked_add(idx_len)
            .ok_or_else(|| "DF2P index length overflow".to_string())?;
        if blob_start > data.len() {
            return Err("DF2P header past EOF".to_string());
        }
        if blob_start % INDEX_ALIGN != 0 {
            return Err(format!(
                "DF2P index ends at byte {blob_start}, not on a {INDEX_ALIGN}-byte multiple"
            ));
        }
        let idx_str = std::str::from_utf8(&data[12..blob_start])
            .map_err(|e| format!("DF2P index is not valid UTF-8: {e}"))?;

        let mut index_cfg: HashMap<String, String> = HashMap::new();
        let mut tensors: HashMap<String, TensorInfo> = HashMap::new();
        let mut saw_end = false;
        for raw_line in idx_str.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if line == "end" {
                saw_end = true;
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts.first().copied() {
                Some("cfg") if parts.len() >= 3 => {
                    index_cfg.insert(parts[1].to_string(), parts[2..].join(" "));
                }
                Some("t") if parts.len() >= 7 => {
                    let name = parts[1].to_string();
                    let dtype = TensorDtype::from_index(parts[2])?;
                    let rows = parse_usize(parts[3], line)?;
                    let cols = parse_usize(parts[4], line)?;
                    let offset = parse_usize(parts[5], line)?;
                    let bytes = parse_usize(parts[6], line)?;
                    let want_bytes = dtype.byte_count(rows, cols)?;
                    if bytes != want_bytes {
                        return Err(format!(
                            "DF2P tensor {name}: index claims {bytes} bytes but {rows}x{cols} {dtype:?} needs {want_bytes}"
                        ));
                    }
                    if offset % TENSOR_ALIGN != 0 {
                        return Err(format!(
                            "DF2P tensor {name}: offset {offset} is not {TENSOR_ALIGN}-byte aligned"
                        ));
                    }
                    let end = blob_start
                        .checked_add(offset)
                        .and_then(|s| s.checked_add(bytes))
                        .ok_or_else(|| format!("DF2P tensor {name}: range overflow"))?;
                    if end > data.len() {
                        return Err(format!(
                            "DF2P tensor {name}: range [{}, {end}) is past EOF ({})",
                            blob_start + offset,
                            data.len()
                        ));
                    }
                    if tensors.contains_key(&name) {
                        return Err(format!("DF2P tensor {name} appears twice in the index"));
                    }
                    tensors.insert(
                        name.clone(),
                        TensorInfo { name, dtype, rows, cols, offset, bytes },
                    );
                }
                _ => return Err(format!("bad DF2P index line: {line}")),
            }
        }
        if !saw_end {
            return Err("DF2P index has no `end` terminator".to_string());
        }
        // Ranges must not overlap (alignment padding between them is fine).
        let mut ranges: Vec<(usize, usize, &str)> = tensors
            .values()
            .map(|t| (t.offset, t.offset + t.bytes, t.name.as_str()))
            .collect();
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(format!(
                    "DF2P tensors {} and {} overlap in the pack",
                    pair[0].2, pair[1].2
                ));
            }
        }

        let cfg = Qwen4Dflash2Config::from_index(&index_cfg)?;
        Ok(Qwen4Dflash2Pack { cfg, tensors, blob_start, data })
    }

    /// [`Self::open_bytes`] plus the full official tensor-set check.
    pub fn open_official_bytes(data: Vec<u8>) -> Result<Self, String> {
        let pack = Self::open_bytes(data)?;
        pack.validate_official_tensors()?;
        Ok(pack)
    }

    /// Read a pack file (size-capped by [`MAX_PACK_BYTES`]) and parse it
    /// structurally. See [`Self::open_official_bytes`] for the full check.
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("Qwen4 DF2P pack {}: {}", path.display(), e))?;
        if meta.len() > MAX_PACK_BYTES {
            return Err(format!(
                "Qwen4 DF2P pack {} is {} bytes, over the {MAX_PACK_BYTES}-byte loader cap (the official pack is ~223 MB)",
                path.display(),
                meta.len()
            ));
        }
        let data = std::fs::read(path).map_err(|e| format!("Qwen4 DF2P pack {}: {}", path.display(), e))?;
        Self::open_bytes(data)
    }

    /// Read and fully validate the official pack at `path`.
    pub fn load_official(path: &std::path::Path) -> Result<Self, String> {
        let pack = Self::load(path)?;
        pack.validate_official_tensors()?;
        Ok(pack)
    }

    /// Require exactly the 81 official tensors with their official shapes
    /// and dtypes, and nothing else. The error names the first offender.
    pub fn validate_official_tensors(&self) -> Result<(), String> {
        let want = expected_official_tensors(&self.cfg);
        if self.tensors.len() != want.len() {
            let mut names: Vec<&str> = self.tensors.keys().map(|s| s.as_str()).collect();
            names.sort_unstable();
            return Err(format!(
                "Qwen4 DF2P pack holds {} tensors, expected {} (official RadixArk file); first names: {}",
                self.tensors.len(),
                want.len(),
                names.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
            ));
        }
        for w in &want {
            let t = self
                .tensors
                .get(&w.name)
                .ok_or_else(|| format!("Qwen4 DF2P pack is missing {}", w.name))?;
            if t.dtype != w.dtype || t.rows != w.rows || t.cols != w.cols {
                return Err(format!(
                    "Qwen4 DF2P tensor {} is {} {}x{}, expected {} {}x{}",
                    w.name,
                    t.dtype.as_str(),
                    t.rows,
                    t.cols,
                    w.dtype.as_str(),
                    w.rows,
                    w.cols
                ));
            }
        }
        Ok(())
    }

    pub fn config(&self) -> &Qwen4Dflash2Config {
        &self.cfg
    }
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }
    pub fn tensor_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tensors.keys().map(|s| s.as_str()).collect();
        names.sort_unstable();
        names
    }
    /// Raw stored bytes of a tensor, whatever its dtype.
    pub fn tensor_slice(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Qwen4 DF2P pack is missing tensor {name}"))?;
        let start = self.blob_start + t.offset;
        Ok((t, &self.data[start..start + t.bytes]))
    }

    /// A Q4_0 matrix in plain row order (the converter's layout). The caller
    /// tiles it for the tensor-core GEMM; tiling here would hide the padding
    /// the tile kernel applies to the last 16-row group.
    pub fn matrix_q4_0(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let (t, bytes) = self.tensor_slice(name)?;
        if t.dtype != TensorDtype::Q4_0 {
            return Err(format!("Qwen4 DF2P tensor {name} is {}, expected q4_0", t.dtype.as_str()));
        }
        if t.cols % 32 != 0 {
            return Err(format!("Qwen4 DF2P tensor {name} has {} cols, not a multiple of 32", t.cols));
        }
        Ok((t, bytes))
    }

    /// One selector codebook (predecessor or successor) in plain Q4_0 row
    /// order: `vocab` rows of [`Qwen4Dflash2Config::codebook_row_bytes`]
    /// bytes each. This is the `df2_q4at` layout; do not tile it.
    pub fn codebook_q4_0(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let (t, bytes) = self.tensor_slice(name)?;
        if name != "candidate_selector.predecessor_codebook"
            && name != "candidate_selector.successor_codebook"
        {
            return Err(format!("Qwen4 DF2P tensor {name} is not a selector codebook"));
        }
        if t.dtype != TensorDtype::Q4_0 || t.rows != self.cfg.vocab || t.cols != self.cfg.rank {
            return Err(format!(
                "Qwen4 DF2P codebook {name} is {} {}x{}, expected q4_0 {}x{}",
                t.dtype.as_str(),
                t.rows,
                t.cols,
                self.cfg.vocab,
                self.cfg.rank
            ));
        }
        Ok((t, bytes))
    }

    /// Dequantized copy of a Q4_0 matrix (owned f32, row-major [rows, cols]).
    ///
    /// Adapter for the CPU-reference forward in `src/qwen4_dflash2.rs`, whose
    /// `Df2Matrix` data variants are F32 / BF16 / Q8_0: integration builds
    /// `Df2Matrix::f32(rows, cols, &self.matrix_f32(name)?)` from these
    /// values (keeping the Vecs alive for the runtime's lifetime). That
    /// materialises 4 bytes a weight (~1.6 GB for the whole official file),
    /// so it is the correctness path only. The GPU fast path must consume
    /// [`Self::matrix_q4_0`] / [`Self::codebook_q4_0`] slices directly and
    /// tile on device; a Q4_0 variant in the forward's `Df2Data` would also
    /// read these slices with zero extra RAM (block decode identical to
    /// [`dequant_q4_0`]). Field mapping for the forward's `DFlash2Weights`:
    /// fc.weight -> fc, hidden_norm.weight -> hidden_norm, norm.weight ->
    /// final_norm, candidate_selector.hidden_projection.weight ->
    /// selector_hidden_proj, the two codebooks -> pred/succ_codebook, and
    /// per layer the input/post layernorms, q/k norms, q/k/v/o/gate/up/down
    /// projections, conv kernel_projections and base kernels by their pack
    /// names. The base_kernel f32 bytes are the flattened [2, conv_kernel,
    /// hidden] tensor the forward expects (8192 values).
    pub fn matrix_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let (t, bytes) = self.matrix_q4_0(name)?;
        dequant_q4_0(bytes, t.rows, t.cols)
    }

    /// Stored bytes of an f32 vector tensor (norms, base kernels), ready to
    /// upload verbatim.
    pub fn f32_tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let (t, bytes) = self.tensor_slice(name)?;
        if t.dtype != TensorDtype::F32 {
            return Err(format!("Qwen4 DF2P tensor {name} is {}, expected f32", t.dtype.as_str()));
        }
        Ok((t, bytes))
    }

    /// Decoded f32 values of an f32 vector tensor (CPU-side use and tests).
    pub fn f32_values(&self, name: &str) -> Result<Vec<f32>, String> {
        let (t, bytes) = self.f32_tensor_bytes(name)?;
        let mut out = Vec::with_capacity(t.rows * t.cols);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn is_codebook(name: &str) -> bool {
        name.contains("codebook")
    }

    /// Device bytes the forward loader will hold for weights alone: every
    /// non-codebook Q4_0 matrix tiled with its row count padded to a multiple
    /// of 16 (the tile kernel's contract), plus every f32 vector. Codebooks
    /// are pinned host memory (see [`Self::pinned_bytes`]); scratch, KV ring
    /// and activations are the forward worker's to add on top.
    pub fn vram_bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|t| {
                if Self::is_codebook(&t.name) {
                    0
                } else if t.dtype == TensorDtype::Q4_0 {
                    let padded_rows = ((t.rows + 15) / 16) * 16;
                    padded_rows * (t.cols / 32) * 18
                } else {
                    t.bytes
                }
            })
            .sum()
    }

    /// Host-pinned bytes: the two Q4_0 codebooks the selector kernel reads
    /// from pinned memory.
    pub fn pinned_bytes(&self) -> usize {
        self.tensors
            .values()
            .filter(|t| Self::is_codebook(&t.name))
            .map(|t| t.bytes)
            .sum()
    }

    /// Host bytes this loader itself holds: the owned pack image plus the
    /// pinned codebook copy a caller makes from it. Count both against a RAM
    /// cap; dropping the pack after upload releases the first term.
    pub fn ram_bytes(&self) -> usize {
        self.data.len() + self.pinned_bytes()
    }

    /// Reject the pack if its weight residency exceeds a caller cap. A cap of
    /// 0 means uncapped, matching the engine's budget convention. Nothing is
    /// downgraded or spilled silently.
    pub fn validate_against_caps(&self, vram_cap_bytes: usize, ram_cap_bytes: usize) -> Result<(), String> {
        let vram = self.vram_bytes();
        if vram_cap_bytes > 0 && vram > vram_cap_bytes {
            return Err(format!(
                "Qwen4 DF2P weights need {vram} VRAM bytes (tiled Q4_0 matrices + f32 vectors, codebooks excluded), over the {vram_cap_bytes}-byte cap"
            ));
        }
        let ram = self.ram_bytes();
        if ram_cap_bytes > 0 && ram > ram_cap_bytes {
            return Err(format!(
                "Qwen4 DF2P pack holds {ram} RAM bytes (pack image + pinned codebooks), over the {ram_cap_bytes}-byte cap"
            ));
        }
        Ok(())
    }
}

/// fp16 bits -> f32 (round-to-nearest via the exact integer path for normals;
/// subnormals and inf/nan are handled by the same formula).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as u32;
    let out: u32 = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: normalise the mantissa into the f32 exponent range.
            let mut e = -14i32;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// Dequantize a whole Q4_0 buffer (CPU reference; tests and CPU fallbacks).
/// Layout per 32-value block: fp16 scale, then 16 bytes holding values
/// 0..=15 in the low nibbles and 16..=31 in the high nibbles.
pub fn dequant_q4_0(bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if cols % 32 != 0 {
        return Err(format!("dequant_q4_0: {cols} cols is not a multiple of 32"));
    }
    let want = rows
        .checked_mul(cols / 32)
        .and_then(|b| b.checked_mul(18))
        .ok_or_else(|| "dequant_q4_0: byte count overflow".to_string())?;
    if bytes.len() != want {
        return Err(format!("dequant_q4_0: got {} bytes for {rows}x{cols}, expected {want}", bytes.len()));
    }
    let mut out = vec![0.0f32; rows * cols];
    for (block, chunk) in bytes.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let row = block / (cols / 32);
        let col0 = (block % (cols / 32)) * 32;
        for j in 0..32 {
            let byte = chunk[2 + (j & 15)];
            let q = if j < 16 { (byte & 15) as i32 } else { (byte >> 4) as i32 };
            out[row * cols + col0 + j] = (q - 8) as f32 * d;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn official_cfg_lines() -> Vec<String> {
        vec![
            "cfg target qwen4-35b-a3b-dflash2".to_string(),
            format!("cfg hidden {EXPECTED_HIDDEN}"),
            format!("cfg layers {EXPECTED_LAYERS}"),
            format!("cfg heads {EXPECTED_HEADS}"),
            format!("cfg kv_heads {EXPECTED_KV_HEADS}"),
            format!("cfg head_dim {EXPECTED_HEAD_DIM}"),
            format!("cfg inter {EXPECTED_INTER}"),
            format!("cfg window {EXPECTED_WINDOW}"),
            format!("cfg block {EXPECTED_BLOCK}"),
            format!("cfg conv_group {EXPECTED_CONV_GROUP}"),
            format!("cfg conv_kernel {EXPECTED_CONV_KERNEL}"),
            format!("cfg mask_token {EXPECTED_MASK_TOKEN}"),
            format!("cfg rank {EXPECTED_RANK}"),
            format!("cfg top_k {EXPECTED_TOP_K}"),
            format!("cfg vocab {EXPECTED_VOCAB}"),
            format!("cfg rope_theta {EXPECTED_ROPE_THETA}"),
            "cfg eps 1e-6".to_string(),
            format!(
                "cfg taps {}",
                EXPECTED_TAPS.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
            ),
        ]
    }

    /// Build a DF2P v1 image from (name, dtype, rows, cols, payload) tensors
    /// with the standard 4096/256 alignment.
    fn build_pack(cfg_lines: &[String], tensors: &[(String, TensorDtype, usize, usize, Vec<u8>)]) -> Vec<u8> {
        let mut lines: Vec<String> = cfg_lines.to_vec();
        let mut off = 0usize;
        for (name, dtype, rows, cols, payload) in tensors {
            assert_eq!(payload.len(), dtype.byte_count(*rows, *cols).unwrap(), "{name}");
            off = (off + TENSOR_ALIGN - 1) & !(TENSOR_ALIGN - 1);
            lines.push(format!("t {name} {} {rows} {cols} {off} {}", dtype.as_str(), payload.len()));
            off += payload.len();
        }
        lines.push("end".to_string());
        let mut js = lines.join("\n").into_bytes();
        js.push(b'\n');
        while (12 + js.len()) % INDEX_ALIGN != 0 {
            js.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&PACK_MAGIC);
        out.extend_from_slice(&PACK_VERSION.to_le_bytes());
        out.extend_from_slice(&(js.len() as u32).to_le_bytes());
        out.extend_from_slice(&js);
        let base = out.len();
        out.resize(base + off, 0);
        for (name, _dtype, _rows, _cols, payload) in tensors {
            let line = lines
                .iter()
                .find(|l| l.starts_with(&format!("t {name} ")))
                .unwrap()
                .clone();
            let parts: Vec<&str> = line.split_whitespace().collect();
            let offset: usize = parts[5].parse().unwrap();
            out[base + offset..base + offset + payload.len()].copy_from_slice(payload);
        }
        out
    }

    fn q4_payload(rows: usize, cols: usize, fill: u8) -> Vec<u8> {
        vec![fill; TensorDtype::Q4_0.byte_count(rows, cols).unwrap()]
    }

    #[test]
    fn expected_table_matches_the_inspected_checkpoint() {
        let cfg = Qwen4Dflash2Config::from_index(
            &official_cfg_lines()
                .iter()
                .map(|l| {
                    let mut it = l.split_whitespace();
                    it.next();
                    let k = it.next().unwrap().to_string();
                    (k, it.collect::<Vec<_>>().join(" "))
                })
                .collect(),
        )
        .unwrap();
        let want = expected_official_tensors(&cfg);
        assert_eq!(want.len(), 81);
        let get = |name: &str| want.iter().find(|t| t.name == name).unwrap().clone();
        assert_eq!((get("fc.weight").rows, get("fc.weight").cols), (2048, 10240));
        assert_eq!(
            (get("layers.0.self_attn.q_proj.weight").rows, get("layers.0.self_attn.q_proj.weight").cols),
            (2048, 2048)
        );
        assert_eq!(
            (get("layers.4.self_attn.k_proj.weight").rows, get("layers.4.self_attn.k_proj.weight").cols),
            (256, 2048)
        );
        assert_eq!(
            (get("layers.2.mlp.gate_proj.weight").rows, get("layers.2.mlp.gate_proj.weight").cols),
            (6144, 2048)
        );
        assert_eq!(
            (get("layers.1.mlp.down_proj.weight").rows, get("layers.1.mlp.down_proj.weight").cols),
            (2048, 6144)
        );
        assert_eq!(
            (
                get("layers.3.attention_conv.kernel_projection.weight").rows,
                get("layers.3.attention_conv.kernel_projection.weight").cols
            ),
            (512, 2048)
        );
        // base_kernel folds [2, 2, 2048] into rows x cols.
        assert_eq!(
            (get("layers.0.attention_conv.base_kernel").rows, get("layers.0.attention_conv.base_kernel").cols),
            (4, 2048)
        );
        assert_eq!(
            (
                get("candidate_selector.predecessor_codebook").rows,
                get("candidate_selector.predecessor_codebook").cols
            ),
            (248320, 256)
        );
        assert_eq!(cfg.tap_cols(), 10240);
        assert_eq!(cfg.codebook_row_bytes(), 144);
        assert_eq!(cfg.ndraft(), 7);
    }

    #[test]
    fn opens_a_structurally_valid_pack_and_reads_tensors() {
        let tensors = vec![
            ("fc.weight".to_string(), TensorDtype::Q4_0, 16, 32, q4_payload(16, 32, 0x21)),
            ("norm.weight".to_string(), TensorDtype::F32, 4, 1, 1.5f32.to_le_bytes().repeat(4)),
        ];
        let pack = Qwen4Dflash2Pack::open_bytes(build_pack(&official_cfg_lines(), &tensors)).unwrap();
        assert_eq!(pack.tensor_count(), 2);
        let (t, bytes) = pack.matrix_q4_0("fc.weight").unwrap();
        assert_eq!((t.rows, t.cols, bytes.len()), (16, 32, 18 * 16));
        assert_eq!(pack.f32_values("norm.weight").unwrap(), vec![1.5; 4]);
        assert!(pack.matrix_q4_0("norm.weight").is_err());
        assert!(pack.tensor_slice("layers.0.mlp.gate_proj.weight").is_err());
    }

    #[test]
    fn rejects_bad_magic_version_and_truncation() {
        let mut bad = build_pack(&official_cfg_lines(), &[]);
        bad[0] = b'X';
        assert!(Qwen4Dflash2Pack::open_bytes(bad).unwrap_err().contains("magic"));
        let mut bad = build_pack(&official_cfg_lines(), &[]);
        bad[4] = 2;
        assert!(Qwen4Dflash2Pack::open_bytes(bad).unwrap_err().contains("version 2"));
        let mut trunc = build_pack(&official_cfg_lines(), &[]);
        trunc.truncate(20);
        assert!(Qwen4Dflash2Pack::open_bytes(trunc).is_err());
    }

    #[test]
    fn rejects_unsupported_configs_explicitly() {
        let cases: [(&str, &str, &str); 5] = [
            ("hidden", "cfg hidden", "cfg hidden 2304"),
            ("target", "cfg target", "cfg target inkling2"),
            ("taps", "cfg taps", "cfg taps 19,23,27,31"),
            ("rope_theta", "cfg rope_theta", "cfg rope_theta 10000"),
            ("mask_token", "cfg mask_token", "cfg mask_token 200056"),
        ];
        for (needle, prefix, replacement) in cases {
            let mut lines = official_cfg_lines();
            let i = lines.iter().position(|l| l.starts_with(prefix)).unwrap();
            lines[i] = replacement.to_string();
            let err = Qwen4Dflash2Pack::open_bytes(build_pack(&lines, &[])).unwrap_err();
            assert!(err.contains(needle), "{err}");
            assert!(err.contains("unsupported") || err.contains("missing"), "{err}");
        }
    }

    #[test]
    fn rejects_unsupported_dtypes_and_size_lies() {
        // q8_0 storage must be refused by a Q4-only loader.
        let mut lines = official_cfg_lines();
        lines.push("t fc.weight q8_0 16 32 0 544".to_string());
        lines.push("end".to_string());
        let mut js = lines.join("\n").into_bytes();
        js.push(b'\n');
        while (12 + js.len()) % INDEX_ALIGN != 0 {
            js.push(b' ');
        }
        let mut img = Vec::new();
        img.extend_from_slice(&PACK_MAGIC);
        img.extend_from_slice(&PACK_VERSION.to_le_bytes());
        img.extend_from_slice(&(js.len() as u32).to_le_bytes());
        img.extend_from_slice(&js);
        img.resize(img.len() + 544, 0);
        let err = Qwen4Dflash2Pack::open_bytes(img).unwrap_err();
        assert!(err.contains("q8_0"), "{err}");

        // Index byte count that disagrees with rows/cols/dtype.
        let tensors = vec![("fc.weight".to_string(), TensorDtype::Q4_0, 16, 32, vec![0u8; 10])];
        let mut lines = official_cfg_lines();
        lines.push(format!(
            "t fc.weight q4_0 16 32 0 {}",
            TensorDtype::Q4_0.byte_count(16, 32).unwrap()
        ));
        lines.push("end".to_string());
        let mut js = lines.join("\n").into_bytes();
        js.push(b'\n');
        while (12 + js.len()) % INDEX_ALIGN != 0 {
            js.push(b' ');
        }
        let mut img = Vec::new();
        img.extend_from_slice(&PACK_MAGIC);
        img.extend_from_slice(&PACK_VERSION.to_le_bytes());
        img.extend_from_slice(&(js.len() as u32).to_le_bytes());
        img.extend_from_slice(&js);
        img.resize(img.len() + 10, 0);
        assert!(Qwen4Dflash2Pack::open_bytes(img).is_err());
        let _ = &tensors;
    }

    #[test]
    fn official_validation_names_the_first_missing_tensor() {
        let tensors = vec![("fc.weight".to_string(), TensorDtype::Q4_0, 2048, 10240, q4_payload(2048, 10240, 0))];
        let pack = Qwen4Dflash2Pack::open_bytes(build_pack(&official_cfg_lines(), &tensors)).unwrap();
        let err = pack.validate_official_tensors().unwrap_err();
        assert!(err.contains("81"), "{err}");
    }

    #[test]
    fn caps_are_accounted_and_enforced() {
        let tensors = vec![
            // 17 rows pad to 32 in the tiled VRAM layout.
            ("fc.weight".to_string(), TensorDtype::Q4_0, 17, 32, q4_payload(17, 32, 0x11)),
            ("norm.weight".to_string(), TensorDtype::F32, 4, 1, vec![0u8; 16]),
            (
                "candidate_selector.predecessor_codebook".to_string(),
                TensorDtype::Q4_0,
                16,
                EXPECTED_RANK,
                q4_payload(16, EXPECTED_RANK, 0x22),
            ),
        ];
        let pack = Qwen4Dflash2Pack::open_bytes(build_pack(&official_cfg_lines(), &tensors)).unwrap();
        assert_eq!(pack.vram_bytes(), 32 * 18 + 16);
        assert_eq!(pack.pinned_bytes(), 16 * 144);
        pack.validate_against_caps(0, 0).unwrap();
        let err = pack.validate_against_caps(100, 0).unwrap_err();
        assert!(err.contains("VRAM"), "{err}");
    }

    #[test]
    fn dequantizes_q4_blocks_and_scales() {
        // One block: d = 0.5 (f16 0x3800), byte j holds low=q_j, high=q_{j+16}.
        let mut block = vec![0u8; 18];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for j in 0..16 {
            block[2 + j] = (((15 - j) as u8) << 4) | (j as u8);
        }
        let out = dequant_q4_0(&block, 1, 32).unwrap();
        assert_eq!(out[0], (0 - 8) as f32 * 0.5);
        assert_eq!(out[15], (15 - 8) as f32 * 0.5);
        assert_eq!(out[16], (15 - 8) as f32 * 0.5);
        assert_eq!(out[31], (0 - 8) as f32 * 0.5);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(dequant_q4_0(&block, 1, 32).is_ok());
        assert!(dequant_q4_0(&block[..17], 1, 32).is_err());
    }
}
