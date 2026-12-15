//! Official Qwen4 DFlash2 drafter: CPU reference forward pass (context ring + block draft + candidate selector).
//!
//! Checkpoint: `RadixArk/Qwen4-35B-A3B-Dflash2` (BF16 safetensors, 81 tensors, no embed/head of its own).
//! Config values below are the file's `config.json` read from Hugging Face, cross-checked against the
//! safetensors header shapes. Forward semantics follow z-lab/dflash `model.py` (`DFlash2DraftModel`,
//! `CandidateSelector`, `GroupedDynamicCausalConv`) as honoured by SGLang (`models/dflash.py`):
//! explicit `is_causal=true` in the official config makes block attention causal, and the 2048 sliding
//! window masks `query_pos - key_pos >= 2048`. This differs from the Inkling drafter in `main.rs`,
//! whose reference uses a non-causal `abs(pos - kpos) < window` mask. Do not copy that mask here.
//!
//! # Integration contract (loader / engine glue)
//!
//! This module owns no files and no GPU state. The loader supplies every weight tensor as a borrowed
//! slice through [`Df2Matrix`] (F32 or GGML Q4_0 only, row-major `[out, in]`; norms always F32) and
//! fills [`DFlash2Weights`]. The engine supplies target embed/head rows through [`DFlash2Embedder`] /
//! [`DFlash2Head`]. Module wiring (`mod qwen4_dflash2;`) and the GPU fast path are the integration
//! agent's work; nothing here may be benchmarked as a PC speed number (CPU reference only).
//!
//! Tap contract: the taps for a target position are the concatenated hidden states *after* target
//! layers `target_layers` (0-based; hidden state entering layer `id + 1`), one `hidden`-vector per
//! tap, in tap order. For Qwen4 with hyper-connections the integration side must capture the
//! hc-mixed state at that boundary (the same point the engine feeds the next layer's block input).
//! Context rows recorded here are the positions of committed (accepted) target tokens only, and a
//! draft at anchor position `s` reads context positions `< s`. After a verify rejection the caller
//! must [`DFlash2Runtime::truncate`] to the first rejected position before drafting again.
//!
//! Resource caps, enforced in [`DFlash2Runtime::new`] and [`DFlash2Config::validate`]: the ring holds
//! exactly `window + 16` slots per layer (never grows), a block is at most `block` (8) rows, tensor
//! shapes must match the official checkpoint exactly, and any other config is rejected with
//! [`DFlash2Error::UnsupportedConfig`] naming the field. Stored-weight bytes per dtype for the
//! official file: Q4_0 about 222 MB (18 B per 32 weights), F32 about 1.58 GB; the ring
//! at BF16 equivalence is `n_layer * ring_slots * n_kv * head_dim * 2 (K+V) * 2 B` = 5,120 B a token.

use std::fmt;

/// Target layers (0-based) whose post-layer hidden states are the drafter taps, official config order.
pub const OFFICIAL_TARGET_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
/// Slack slots past the sliding window, matching the reference ring size (2048 + 16 = 2064).
pub const RING_SLACK: usize = 16;

#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Config {
    pub hidden: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub window: usize,
    pub block: usize,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub vocab: usize,
    pub mask_token: i32,
    pub rope_theta: f32,
    pub eps: f32,
    pub target_layers: Vec<usize>,
    pub output_multiplier: f32,
}

impl DFlash2Config {
    /// The official `RadixArk/Qwen4-35B-A3B-Dflash2` config.
    pub fn official() -> Self {
        Self {
            hidden: 2048,
            n_layer: 5,
            n_head: 16,
            n_kv: 2,
            head_dim: 128,
            intermediate: 6144,
            window: 2048,
            block: 8,
            conv_kernel: 2,
            conv_group: 16,
            selector_rank: 256,
            selector_top_k: 16,
            vocab: 248320,
            mask_token: 248077,
            rope_theta: 10_000_000.0,
            eps: 1e-6,
            target_layers: OFFICIAL_TARGET_LAYERS.to_vec(),
            output_multiplier: 1.0,
        }
    }

    pub fn n_taps(&self) -> usize {
        self.target_layers.len()
    }

    pub fn conv_groups(&self) -> usize {
        self.hidden / self.conv_group
    }

    pub fn ring_slots(&self) -> usize {
        self.window + RING_SLACK
    }

    /// Reject anything but the official supported geometry, naming the first offending field.
    pub fn validate(&self) -> Result<(), DFlash2Error> {
        let want = Self::official();
        let field = |name: &'static str, got: String, want: String| -> DFlash2Error {
            DFlash2Error::UnsupportedConfig { field: name, got, want }
        };
        if self.hidden != want.hidden {
            return Err(field("hidden", self.hidden.to_string(), want.hidden.to_string()));
        }
        if self.n_layer != want.n_layer {
            return Err(field("n_layer", self.n_layer.to_string(), want.n_layer.to_string()));
        }
        if self.n_head != want.n_head {
            return Err(field("n_head", self.n_head.to_string(), want.n_head.to_string()));
        }
        if self.n_kv != want.n_kv {
            return Err(field("n_kv", self.n_kv.to_string(), want.n_kv.to_string()));
        }
        if self.head_dim != want.head_dim {
            return Err(field("head_dim", self.head_dim.to_string(), want.head_dim.to_string()));
        }
        if self.intermediate != want.intermediate {
            return Err(field("intermediate", self.intermediate.to_string(), want.intermediate.to_string()));
        }
        if self.window != want.window {
            return Err(field("window", self.window.to_string(), want.window.to_string()));
        }
        if self.block != want.block {
            return Err(field("block", self.block.to_string(), want.block.to_string()));
        }
        if self.conv_kernel != want.conv_kernel {
            return Err(field("conv_kernel", self.conv_kernel.to_string(), want.conv_kernel.to_string()));
        }
        if self.conv_group != want.conv_group {
            return Err(field("conv_group", self.conv_group.to_string(), want.conv_group.to_string()));
        }
        if self.selector_rank != want.selector_rank {
            return Err(field("selector_rank", self.selector_rank.to_string(), want.selector_rank.to_string()));
        }
        if self.selector_top_k != want.selector_top_k {
            return Err(field("selector_top_k", self.selector_top_k.to_string(), want.selector_top_k.to_string()));
        }
        if self.vocab != want.vocab {
            return Err(field("vocab", self.vocab.to_string(), want.vocab.to_string()));
        }
        if self.mask_token != want.mask_token {
            return Err(field("mask_token", self.mask_token.to_string(), want.mask_token.to_string()));
        }
        if self.rope_theta != want.rope_theta {
            return Err(field("rope_theta", self.rope_theta.to_string(), want.rope_theta.to_string()));
        }
        if self.eps != want.eps {
            return Err(field("eps", self.eps.to_string(), want.eps.to_string()));
        }
        if self.target_layers != want.target_layers {
            return Err(field("target_layers", format!("{:?}", self.target_layers), format!("{:?}", want.target_layers)));
        }
        if self.output_multiplier != want.output_multiplier {
            return Err(field("output_multiplier", self.output_multiplier.to_string(), want.output_multiplier.to_string()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum DFlash2Error {
    UnsupportedConfig { field: &'static str, got: String, want: String },
    ShapeMismatch { what: &'static str, got: usize, want: usize },
    MatrixShape { name: &'static str, got: (usize, usize), want: (usize, usize) },
    TokenOutOfRange { token: i32 },
    DraftWidth { got: usize, max: usize },
    PositionOverflow,
    HeadShape { got: usize, want: usize },
    TensorLength { name: &'static str, got: usize, want: usize },
}

impl fmt::Display for DFlash2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedConfig { field, got, want } => {
                write!(f, "unsupported DFlash2 config field {field}: got {got}, want {want} (official RadixArk/Qwen4-35B-A3B-Dflash2)")
            }
            Self::ShapeMismatch { what, got, want } => write!(f, "DFlash2 shape mismatch for {what}: got length {got}, want {want}"),
            Self::MatrixShape { name, got, want } => write!(f, "DFlash2 matrix {name} shape mismatch: got {got:?}, want {want:?}"),
            Self::TokenOutOfRange { token } => write!(f, "DFlash2 token {token} out of vocab range"),
            Self::DraftWidth { got, max } => write!(f, "DFlash2 draft width {got} unsupported: want 1..={max}"),
            Self::PositionOverflow => write!(f, "DFlash2 position overflow"),
            Self::HeadShape { got, want } => write!(f, "target head hidden length {got}, want {want}"),
            Self::TensorLength { name, got, want } => write!(f, "DFlash2 tensor {name} byte/element length {got}, want {want}"),
        }
    }
}

impl std::error::Error for DFlash2Error {}

/// One drafter matrix as the loader stored it. Row-major `[rows, cols]`; `matvec` computes `W @ x`.
#[derive(Clone, Copy, Debug)]
pub struct Df2Matrix<'a> {
    pub rows: usize,
    pub cols: usize,
    pub data: Df2Data<'a>,
}

#[derive(Clone, Copy, Debug)]
pub enum Df2Data<'a> {
    F32(&'a [f32]),
    /// GGML Q4_0 blocks: 18 B per 32 weights (f16 scale, then 16 bytes of nibbles;
    /// low nibble holds values 0..16, high nibble 16..32, value is `(nibble - 8) * scale`).
    Q4_0(&'a [u8]),
}

impl<'a> Df2Matrix<'a> {
    pub fn f32(rows: usize, cols: usize, data: &'a [f32]) -> Result<Self, DFlash2Error> {
        if data.len() != rows * cols {
            return Err(DFlash2Error::TensorLength { name: "f32 matrix", got: data.len(), want: rows * cols });
        }
        Ok(Self { rows, cols, data: Df2Data::F32(data) })
    }

    pub fn q4_0(rows: usize, cols: usize, data: &'a [u8]) -> Result<Self, DFlash2Error> {
        if cols % 32 != 0 {
            return Err(DFlash2Error::ShapeMismatch { what: "q4_0 cols (multiple of 32)", got: cols % 32, want: 0 });
        }
        let want = rows * (cols / 32) * 18;
        if data.len() != want {
            return Err(DFlash2Error::TensorLength { name: "q4_0 matrix", got: data.len(), want });
        }
        Ok(Self { rows, cols, data: Df2Data::Q4_0(data) })
    }

    /// Stored bytes of this matrix in the loader's dtype (the resource-cap accounting unit).
    pub fn stored_bytes(&self) -> usize {
        match self.data {
            Df2Data::F32(d) => d.len() * 4,
            Df2Data::Q4_0(d) => d.len(),
        }
    }

    fn elem(&self, idx: usize) -> f32 {
        match self.data {
            Df2Data::F32(d) => d[idx],
            Df2Data::Q4_0(d) => {
                let within = idx % 32;
                let base = (idx / 32) * 18;
                let scale = f16_to_f32(u16::from_le_bytes([d[base], d[base + 1]]));
                let byte = d[base + 2 + (within & 15)];
                let nibble = if within < 16 { byte & 0x0f } else { byte >> 4 } as i32;
                scale * (nibble - 8) as f32
            }
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<(), DFlash2Error> {
        if x.len() != self.cols || out.len() != self.rows {
            return Err(DFlash2Error::MatrixShape {
                name: "matvec",
                got: (out.len(), x.len()),
                want: (self.rows, self.cols),
            });
        }
        for (r, dst) in out.iter_mut().enumerate() {
            let base = r * self.cols;
            let mut sum = 0.0f64;
            for (c, &xv) in x.iter().enumerate() {
                sum += f64::from(self.elem(base + c) * xv);
            }
            *dst = sum as f32;
        }
        Ok(())
    }

    /// Copy one row (codebook gathers) dequantized into `out`.
    pub fn row_into(&self, row: usize, out: &mut [f32]) -> Result<(), DFlash2Error> {
        if row >= self.rows || out.len() != self.cols {
            return Err(DFlash2Error::MatrixShape {
                name: "row_into",
                got: (self.rows, out.len()),
                want: (row + 1, self.cols),
            });
        }
        let base = row * self.cols;
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.elem(base + i);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DFlash2LayerWeights<'a> {
    pub in_ln: &'a [f32],
    pub post_ln: &'a [f32],
    /// [2, conv_kernel, hidden]: side major, then tap, then channel (`base_kernel[side]`).
    pub attn_conv_base: &'a [f32],
    /// [2*conv_kernel*conv_groups, hidden] (`kernel_projection.weight`).
    pub attn_conv_kernel_proj: Df2Matrix<'a>,
    pub mlp_conv_base: &'a [f32],
    pub mlp_conv_kernel_proj: Df2Matrix<'a>,
    pub q_proj: Df2Matrix<'a>,
    pub k_proj: Df2Matrix<'a>,
    pub v_proj: Df2Matrix<'a>,
    pub o_proj: Df2Matrix<'a>,
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub gate_proj: Df2Matrix<'a>,
    pub up_proj: Df2Matrix<'a>,
    pub down_proj: Df2Matrix<'a>,
}

/// All loader-owned drafter tensors, borrowed. Norms are F32 of length `hidden` (layers) or
/// `head_dim` (q/k norms); every matrix is `[out, in]` row-major.
#[derive(Clone, Copy, Debug)]
pub struct DFlash2Weights<'a> {
    /// [hidden, n_taps * hidden] (`fc.weight`).
    pub fc: Df2Matrix<'a>,
    pub hidden_norm: &'a [f32],
    pub final_norm: &'a [f32],
    /// [selector_rank, hidden] (`candidate_selector.hidden_projection.weight`).
    pub selector_hidden_proj: Df2Matrix<'a>,
    /// [vocab, selector_rank] (`candidate_selector.predecessor_codebook.weight`).
    pub pred_codebook: Df2Matrix<'a>,
    /// [vocab, selector_rank] (`candidate_selector.successor_codebook.weight`).
    pub succ_codebook: Df2Matrix<'a>,
    pub layers: &'a [DFlash2LayerWeights<'a>],
}

impl<'a> DFlash2Weights<'a> {
    fn expect(&self, name: &'static str, m: &Df2Matrix<'_>, rows: usize, cols: usize) -> Result<(), DFlash2Error> {
        if (m.rows, m.cols) != (rows, cols) {
            return Err(DFlash2Error::MatrixShape { name, got: (m.rows, m.cols), want: (rows, cols) });
        }
        Ok(())
    }

    pub fn validate(&self, cfg: &DFlash2Config) -> Result<(), DFlash2Error> {
        let h = cfg.hidden;
        let groups = cfg.conv_groups();
        let kv_w = cfg.n_kv * cfg.head_dim;
        let q_w = cfg.n_head * cfg.head_dim;
        self.expect("fc", &self.fc, h, cfg.n_taps() * h)?;
        self.expect("candidate_selector.hidden_projection", &self.selector_hidden_proj, cfg.selector_rank, h)?;
        self.expect("candidate_selector.predecessor_codebook", &self.pred_codebook, cfg.vocab, cfg.selector_rank)?;
        self.expect("candidate_selector.successor_codebook", &self.succ_codebook, cfg.vocab, cfg.selector_rank)?;
        if self.hidden_norm.len() != h {
            return Err(DFlash2Error::TensorLength { name: "hidden_norm", got: self.hidden_norm.len(), want: h });
        }
        if self.final_norm.len() != h {
            return Err(DFlash2Error::TensorLength { name: "norm", got: self.final_norm.len(), want: h });
        }
        if self.layers.len() != cfg.n_layer {
            return Err(DFlash2Error::ShapeMismatch { what: "layers", got: self.layers.len(), want: cfg.n_layer });
        }
        for w in self.layers.iter() {
            if w.in_ln.len() != h {
                return Err(DFlash2Error::TensorLength { name: "input_layernorm", got: w.in_ln.len(), want: h });
            }
            if w.post_ln.len() != h {
                return Err(DFlash2Error::TensorLength { name: "post_attention_layernorm", got: w.post_ln.len(), want: h });
            }
            let conv_base_len = 2 * cfg.conv_kernel * h;
            if w.attn_conv_base.len() != conv_base_len {
                return Err(DFlash2Error::TensorLength { name: "attention_conv.base_kernel", got: w.attn_conv_base.len(), want: conv_base_len });
            }
            if w.mlp_conv_base.len() != conv_base_len {
                return Err(DFlash2Error::TensorLength { name: "mlp_conv.base_kernel", got: w.mlp_conv_base.len(), want: conv_base_len });
            }
            self.expect("attention_conv.kernel_projection", &w.attn_conv_kernel_proj, 2 * cfg.conv_kernel * groups, h)?;
            self.expect("mlp_conv.kernel_projection", &w.mlp_conv_kernel_proj, 2 * cfg.conv_kernel * groups, h)?;
            self.expect("self_attn.q_proj", &w.q_proj, q_w, h)?;
            self.expect("self_attn.k_proj", &w.k_proj, kv_w, h)?;
            self.expect("self_attn.v_proj", &w.v_proj, kv_w, h)?;
            self.expect("self_attn.o_proj", &w.o_proj, h, q_w)?;
            self.expect("mlp.gate_proj", &w.gate_proj, cfg.intermediate, h)?;
            self.expect("mlp.up_proj", &w.up_proj, cfg.intermediate, h)?;
            self.expect("mlp.down_proj", &w.down_proj, h, cfg.intermediate)?;
            if w.q_norm.len() != cfg.head_dim {
                return Err(DFlash2Error::TensorLength { name: "self_attn.q_norm", got: w.q_norm.len(), want: cfg.head_dim });
            }
            if w.k_norm.len() != cfg.head_dim {
                return Err(DFlash2Error::TensorLength { name: "self_attn.k_norm", got: w.k_norm.len(), want: cfg.head_dim });
            }
        }
        Ok(())
    }

    /// Total stored bytes across every tensor (loader dtype accounting).
    pub fn stored_bytes(&self) -> usize {
        let mut total = self.fc.stored_bytes()
            + self.selector_hidden_proj.stored_bytes()
            + self.pred_codebook.stored_bytes()
            + self.succ_codebook.stored_bytes()
            + (self.hidden_norm.len() + self.final_norm.len()) * 4;
        for w in self.layers {
            total += w.attn_conv_kernel_proj.stored_bytes()
                + w.mlp_conv_kernel_proj.stored_bytes()
                + w.q_proj.stored_bytes()
                + w.k_proj.stored_bytes()
                + w.v_proj.stored_bytes()
                + w.o_proj.stored_bytes()
                + w.gate_proj.stored_bytes()
                + w.up_proj.stored_bytes()
                + w.down_proj.stored_bytes()
                + (w.in_ln.len() + w.post_ln.len() + w.attn_conv_base.len() + w.mlp_conv_base.len() + w.q_norm.len() + w.k_norm.len()) * 4;
        }
        total
    }
}

/// Target embedding lookup for block rows. `out` has length `hidden`.
pub trait DFlash2Embedder {
    fn embed_row(&self, token: i32, out: &mut [f32]) -> Result<(), DFlash2Error>;
}

/// Target LM head over the full draft vocabulary. `hidden` has length `hidden`, `out` length `vocab`.
/// The runtime applies `output_multiplier` and does top-k itself, so adapters over subset heads must
/// expand to full-vocab rows or be rejected here explicitly rather than silently truncated.
pub trait DFlash2Head {
    fn logits_row(&self, hidden: &[f32], out: &mut [f32]) -> Result<(), DFlash2Error>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct DraftOutput {
    /// Selector-walked draft tokens, length `n_drafts`.
    pub tokens: Vec<i32>,
    /// Selector softmax probability of each picked token (confidence, for adaptive width).
    pub probs: Vec<f32>,
    /// Head argmax per draft row, independent of the selector walk.
    pub top1: Vec<i32>,
    /// Top-k candidate token ids per draft row (for non-greedy verification bookkeeping).
    pub candidates: Vec<Vec<i32>>,
    /// Head logits of those candidates per draft row, aligned with `candidates`.
    pub candidate_logits: Vec<Vec<f32>>,
}

pub struct DFlash2Runtime<'a> {
    cfg: DFlash2Config,
    weights: DFlash2Weights<'a>,
    inv_freq: Vec<f32>,
    /// Per layer, ring slot major: [layer][slot][kv_head][head_dim].
    ring_k: Vec<f32>,
    ring_v: Vec<f32>,
    slot_pos: Vec<i64>,
}

impl<'a> DFlash2Runtime<'a> {
    /// Validating constructor: official config only, official tensor shapes only.
    pub fn new(cfg: DFlash2Config, weights: DFlash2Weights<'a>) -> Result<Self, DFlash2Error> {
        cfg.validate()?;
        weights.validate(&cfg)?;
        Ok(Self::from_parts_unchecked(cfg, weights))
    }

    fn from_parts_unchecked(cfg: DFlash2Config, weights: DFlash2Weights<'a>) -> Self {
        let inv_freq = (0..cfg.head_dim / 2)
            .map(|i| cfg.rope_theta.powf(-2.0 * i as f32 / cfg.head_dim as f32))
            .collect::<Vec<f32>>();
        let slots = cfg.ring_slots();
        let per_layer = slots * cfg.n_kv * cfg.head_dim;
        let total = per_layer * cfg.n_layer;
        Self {
            cfg,
            weights,
            inv_freq,
            ring_k: vec![0.0; total],
            ring_v: vec![0.0; total],
            slot_pos: vec![-1; slots],
        }
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    pub fn stored_weight_bytes(&self) -> usize {
        self.weights.stored_bytes()
    }

    pub fn reset(&mut self) {
        self.slot_pos.fill(-1);
    }

    /// Roll back recorded context at `pos` and after (call after a verify rejection).
    pub fn truncate(&mut self, pos: usize) {
        let p = pos as i64;
        for stored in self.slot_pos.iter_mut() {
            if *stored >= p {
                *stored = -1;
            }
        }
    }

    /// Record committed context rows. `taps` is `[n, n_taps * hidden]` row-major for consecutive
    /// positions starting at `start_pos`. An empty slice is a no-op.
    pub fn record_context(&mut self, taps: &[f32], start_pos: usize) -> Result<(), DFlash2Error> {
        let row = self.cfg.n_taps() * self.cfg.hidden;
        if taps.is_empty() {
            return Ok(());
        }
        if taps.len() % row != 0 {
            return Err(DFlash2Error::ShapeMismatch { what: "taps row length", got: taps.len() % row, want: row });
        }
        let n = taps.len() / row;
        if start_pos.checked_add(n).is_none() || start_pos > i64::MAX as usize {
            return Err(DFlash2Error::PositionOverflow);
        }
        let h = self.cfg.hidden;
        let slots = self.cfg.ring_slots();
        let mut projected = vec![0.0f32; h];
        let mut kv = vec![0.0f32; self.cfg.n_kv * self.cfg.head_dim];
        for (i, tap) in taps.chunks_exact(row).enumerate() {
            let pos = start_pos + i;
            self.weights.fc.matvec(tap, &mut projected)?;
            rms_norm_inplace(&mut projected, self.weights.hidden_norm, self.cfg.eps);
            for (l, layer) in self.weights.layers.iter().enumerate() {
                layer.k_proj.matvec(&projected, &mut kv)?;
                headwise_rms_norm_inplace(&mut kv, layer.k_norm, self.cfg.head_dim, self.cfg.eps);
                for head in kv.chunks_exact_mut(self.cfg.head_dim) {
                    rope_inplace(head, pos, &self.inv_freq);
                }
                let off = ring_offset(&self.cfg, l, pos % slots);
                self.ring_k[off..off + kv.len()].copy_from_slice(&kv);
                layer.v_proj.matvec(&projected, &mut kv)?;
                self.ring_v[off..off + kv.len()].copy_from_slice(&kv);
            }
            self.slot_pos[pos % slots] = pos as i64;
        }
        Ok(())
    }

    /// One block-diffusion draft pass. `anchor` is the certain token at position `pos`;
    /// rows `1..=n_drafts` are mask-token rows. Returns the selector path; acceptance and
    /// rollback of the target window stay with the caller.
    pub fn draft<E: DFlash2Embedder, H: DFlash2Head>(
        &self,
        anchor: i32,
        pos: usize,
        n_drafts: usize,
        embedder: &E,
        head: &H,
    ) -> Result<DraftOutput, DFlash2Error> {
        let cfg = &self.cfg;
        let max_drafts = cfg.block - 1;
        if n_drafts == 0 || n_drafts > max_drafts {
            return Err(DFlash2Error::DraftWidth { got: n_drafts, max: max_drafts });
        }
        if anchor < 0 || anchor as usize >= cfg.vocab {
            return Err(DFlash2Error::TokenOutOfRange { token: anchor });
        }
        if pos > i64::MAX as usize {
            return Err(DFlash2Error::PositionOverflow);
        }
        let b = n_drafts + 1;
        let hsz = cfg.hidden;
        let kv_w = cfg.n_kv * cfg.head_dim;
        let q_w = cfg.n_head * cfg.head_dim;
        let rep = cfg.n_head / cfg.n_kv;

        let mut hbuf = vec![0.0f32; b * hsz];
        for t in 0..b {
            let token = if t == 0 { anchor } else { cfg.mask_token };
            embedder.embed_row(token, &mut hbuf[t * hsz..(t + 1) * hsz])?;
        }

        let ctx = self.context_entries(pos);
        let mut xbuf = vec![0.0f32; b * hsz];
        let mut pbuf = vec![0.0f32; b * hsz];
        let mut dynbuf = vec![0.0f32; b * 2 * cfg.conv_kernel * cfg.conv_groups()];
        let mut qbuf = vec![0.0f32; b * q_w];
        let mut kbuf = vec![0.0f32; b * kv_w];
        let mut vbuf = vec![0.0f32; b * kv_w];
        let mut abuf = vec![0.0f32; b * q_w];
        let mut obuf = vec![0.0f32; b * hsz];
        let dyn_row_len = 2 * cfg.conv_kernel * cfg.conv_groups();
        let mut finished = vec![0.0f32; b * hsz];
        let mut gate = vec![0.0f32; cfg.intermediate];
        let mut up = vec![0.0f32; cfg.intermediate];

        for (l, layer) in self.weights.layers.iter().enumerate() {
            // Attention sublayer: rms -> conv prepare -> q/k/v (norm + rope) -> causal sliding
            // attention over ring context plus the block's own rows -> o -> conv finish -> residual.
            for t in 0..b {
                let row = &mut xbuf[t * hsz..(t + 1) * hsz];
                row.copy_from_slice(&hbuf[t * hsz..(t + 1) * hsz]);
                rms_norm_inplace(row, layer.in_ln, cfg.eps);
            }
            for t in 0..b {
                let dyn_row = &mut dynbuf[t * dyn_row_len..(t + 1) * dyn_row_len];
                layer.attn_conv_kernel_proj.matvec(&xbuf[t * hsz..(t + 1) * hsz], dyn_row)?;
            }
            grouped_conv(
                &xbuf, b, cfg, &dynbuf, 0, &layer.attn_conv_base[..cfg.conv_kernel * hsz], &mut pbuf,
            );
            for t in 0..b {
                let src = &pbuf[t * hsz..(t + 1) * hsz];
                let qrow = &mut qbuf[t * q_w..(t + 1) * q_w];
                layer.q_proj.matvec(src, qrow)?;
                headwise_rms_norm_inplace(qrow, layer.q_norm, cfg.head_dim, cfg.eps);
                for head in qrow.chunks_exact_mut(cfg.head_dim) {
                    rope_inplace(head, pos + t, &self.inv_freq);
                }
                let krow = &mut kbuf[t * kv_w..(t + 1) * kv_w];
                layer.k_proj.matvec(src, krow)?;
                headwise_rms_norm_inplace(krow, layer.k_norm, cfg.head_dim, cfg.eps);
                for head in krow.chunks_exact_mut(cfg.head_dim) {
                    rope_inplace(head, pos + t, &self.inv_freq);
                }
                layer.v_proj.matvec(src, &mut vbuf[t * kv_w..(t + 1) * kv_w])?;
            }
            let scale = 1.0 / (cfg.head_dim as f32).sqrt();
            let mut scores: Vec<f32> = Vec::with_capacity(ctx.len() + b);
            for t in 0..b {
                let qpos = pos + t;
                // Visible keys: recorded context (pos < anchor pos, within the window behind this
                // query) then this block's rows up to and including t (causal). Future block rows
                // are not keys, matching is_causal=true in the official config.
                let ctx_visible: Vec<usize> = ctx
                    .iter()
                    .filter(|&&(p, _)| qpos - p < cfg.window)
                    .map(|&(_, slot)| slot)
                    .collect();
                for nh in 0..cfg.n_head {
                    let kvh = nh / rep;
                    let q = &qbuf[t * q_w + nh * cfg.head_dim..t * q_w + (nh + 1) * cfg.head_dim];
                    scores.clear();
                    let mut max = f32::NEG_INFINITY;
                    for &slot in &ctx_visible {
                        let off = ring_offset(cfg, l, slot) + kvh * cfg.head_dim;
                        let s = dot(&self.ring_k[off..off + cfg.head_dim], q) * scale;
                        scores.push(s);
                        max = max.max(s);
                    }
                    for j in 0..=t {
                        let off = j * kv_w + kvh * cfg.head_dim;
                        let s = dot(&kbuf[off..off + cfg.head_dim], q) * scale;
                        scores.push(s);
                        max = max.max(s);
                    }
                    let mut denom = 0.0f64;
                    let mut weights: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
                    for &w in &weights {
                        denom += f64::from(w);
                    }
                    for w in &mut weights {
                        *w = ((*w as f64) / denom) as f32;
                    }
                    let out = &mut abuf[t * q_w + nh * cfg.head_dim..t * q_w + (nh + 1) * cfg.head_dim];
                    out.fill(0.0);
                    for (i, &slot) in ctx_visible.iter().enumerate() {
                        let off = ring_offset(cfg, l, slot) + kvh * cfg.head_dim;
                        add_scaled(out, &self.ring_v[off..off + cfg.head_dim], weights[i]);
                    }
                    for j in 0..=t {
                        let off = j * kv_w + kvh * cfg.head_dim;
                        add_scaled(out, &vbuf[off..off + cfg.head_dim], weights[ctx_visible.len() + j]);
                    }
                }
            }
            for t in 0..b {
                layer.o_proj.matvec(&abuf[t * q_w..(t + 1) * q_w], &mut obuf[t * hsz..(t + 1) * hsz])?;
            }
            grouped_conv(
                &obuf, b, cfg, &dynbuf, 1, &layer.attn_conv_base[cfg.conv_kernel * hsz..2 * cfg.conv_kernel * hsz], &mut finished,
            );
            for t in 0..b {
                for (dst, &v) in hbuf[t * hsz..(t + 1) * hsz].iter_mut().zip(&finished[t * hsz..(t + 1) * hsz]) {
                    *dst += v;
                }
            }

            // MLP sublayer: rms -> conv prepare -> silu(gate) * up -> down -> conv finish -> residual.
            for t in 0..b {
                let row = &mut xbuf[t * hsz..(t + 1) * hsz];
                row.copy_from_slice(&hbuf[t * hsz..(t + 1) * hsz]);
                rms_norm_inplace(row, layer.post_ln, cfg.eps);
            }
            for t in 0..b {
                let dyn_row = &mut dynbuf[t * dyn_row_len..(t + 1) * dyn_row_len];
                layer.mlp_conv_kernel_proj.matvec(&xbuf[t * hsz..(t + 1) * hsz], dyn_row)?;
            }
            grouped_conv(
                &xbuf, b, cfg, &dynbuf, 0, &layer.mlp_conv_base[..cfg.conv_kernel * hsz], &mut pbuf,
            );
            for t in 0..b {
                let src = &pbuf[t * hsz..(t + 1) * hsz];
                layer.gate_proj.matvec(src, &mut gate)?;
                layer.up_proj.matvec(src, &mut up)?;
                for (g, &u) in gate.iter_mut().zip(&up) {
                    *g = silu(*g) * u;
                }
                layer.down_proj.matvec(&gate, &mut obuf[t * hsz..(t + 1) * hsz])?;
            }
            grouped_conv(
                &obuf, b, cfg, &dynbuf, 1, &layer.mlp_conv_base[cfg.conv_kernel * hsz..2 * cfg.conv_kernel * hsz], &mut finished,
            );
            for t in 0..b {
                for (dst, &v) in hbuf[t * hsz..(t + 1) * hsz].iter_mut().zip(&finished[t * hsz..(t + 1) * hsz]) {
                    *dst += v;
                }
            }
        }

        // Final norm, then head + selector over draft rows 1..b.
        for t in 1..b {
            rms_norm_inplace(&mut hbuf[t * hsz..(t + 1) * hsz], self.weights.final_norm, cfg.eps);
        }
        let mut logits = vec![0.0f32; cfg.vocab];
        let mut candidates: Vec<Vec<i32>> = Vec::with_capacity(n_drafts);
        let mut candidate_logits: Vec<Vec<f32>> = Vec::with_capacity(n_drafts);
        let mut top1: Vec<i32> = Vec::with_capacity(n_drafts);
        let mut hp = vec![0.0f32; n_drafts * cfg.selector_rank];
        for i in 0..n_drafts {
            let row = &hbuf[(i + 1) * hsz..(i + 2) * hsz];
            head.logits_row(row, &mut logits)?;
            if cfg.output_multiplier != 1.0 {
                for v in &mut logits {
                    *v *= cfg.output_multiplier;
                }
            }
            let (mut toks, mut vals) = (vec![0i32; cfg.selector_top_k], vec![0.0f32; cfg.selector_top_k]);
            topk(&logits, cfg.selector_top_k, &mut toks, &mut vals);
            top1.push(argmax(&logits));
            candidates.push(toks);
            candidate_logits.push(vals);
            let hp_row = &mut hp[i * cfg.selector_rank..(i + 1) * cfg.selector_rank];
            self.weights.selector_hidden_proj.matvec(row, hp_row)?;
        }
        let (tokens, probs) = selector_walk(
            anchor,
            &candidates,
            &candidate_logits,
            &hp,
            cfg.selector_rank,
            &self.weights.pred_codebook,
            &self.weights.succ_codebook,
            cfg.vocab,
        )?;
        Ok(DraftOutput { tokens, probs, top1, candidates, candidate_logits })
    }
}

fn ring_offset(cfg: &DFlash2Config, layer: usize, slot: usize) -> usize {
    ((layer * cfg.ring_slots()) + slot) * cfg.n_kv * cfg.head_dim
}

impl<'a> DFlash2Runtime<'a> {
    /// Recorded context positions strictly before `before_pos`, ascending by position.
    fn context_entries(&self, before_pos: usize) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self
            .slot_pos
            .iter()
            .enumerate()
            .filter_map(|(slot, &p)| {
                if p >= 0 && (p as usize) < before_pos {
                    Some((p as usize, slot))
                } else {
                    None
                }
            })
            .collect();
        out.sort_unstable();
        out
    }
}

/// Grouped dynamic causal convolution over block rows. `x` is `[b, hidden]`, `dyn` is
/// `[b, 2, conv_kernel, groups]` (side major), `base_side` is `[conv_kernel, hidden]`.
/// `out[t, c] = sum_o (base[o, c] + dyn[t, side, o, group(c)]) * x[t - o, c]`, zero before row 0.
fn grouped_conv(
    x: &[f32],
    b: usize,
    cfg: &DFlash2Config,
    dynbuf: &[f32],
    side: usize,
    base_side: &[f32],
    out: &mut [f32],
) {
    let hsz = cfg.hidden;
    let groups = cfg.conv_groups();
    let ks = cfg.conv_kernel;
    for t in 0..b {
        for c in 0..hsz {
            let g = c / cfg.conv_group;
            let mut sum = 0.0f32;
            for o in 0..ks {
                if t >= o {
                    let kernel = base_side[o * hsz + c] + dynbuf[((t * 2 + side) * ks + o) * groups + g];
                    sum += kernel * x[(t - o) * hsz + c];
                }
            }
            out[t * hsz + c] = sum;
        }
    }
}

/// Exact top-k over a full logits row: value descending, lower token id first on ties.
fn topk(logits: &[f32], k: usize, tokens: &mut [i32], vals: &mut [f32]) {
    debug_assert_eq!(tokens.len(), k);
    debug_assert_eq!(vals.len(), k);
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    for i in 0..k {
        tokens[i] = idx[i] as i32;
        vals[i] = logits[idx[i]];
    }
}

fn argmax(logits: &[f32]) -> i32 {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i].total_cmp(&logits[best]) == std::cmp::Ordering::Greater {
            best = i;
        }
    }
    best as i32
}

/// Candidate-selector walk: `score_i(c) = unary_i(c) + B[c] . (A[pred] * hp_i)`, argmax per row
/// left to right, `pred` starting at the anchor. Probability is the softmax over the row's scores.
#[allow(clippy::too_many_arguments)]
fn selector_walk(
    anchor: i32,
    candidates: &[Vec<i32>],
    unary: &[Vec<f32>],
    hp: &[f32],
    rank: usize,
    pred_codebook: &Df2Matrix<'_>,
    succ_codebook: &Df2Matrix<'_>,
    vocab: usize,
) -> Result<(Vec<i32>, Vec<f32>), DFlash2Error> {
    let mut tokens = Vec::with_capacity(candidates.len());
    let mut probs = Vec::with_capacity(candidates.len());
    let mut pred = anchor;
    let mut a_row = vec![0.0f32; rank];
    let mut b_row = vec![0.0f32; rank];
    for (i, cands) in candidates.iter().enumerate() {
        if pred < 0 || pred as usize >= vocab {
            return Err(DFlash2Error::TokenOutOfRange { token: pred });
        }
        pred_codebook.row_into(pred as usize, &mut a_row)?;
        let hp_row = &hp[i * rank..(i + 1) * rank];
        let mut scores = Vec::with_capacity(cands.len());
        for (j, &cand) in cands.iter().enumerate() {
            if cand < 0 || cand as usize >= vocab {
                return Err(DFlash2Error::TokenOutOfRange { token: cand });
            }
            succ_codebook.row_into(cand as usize, &mut b_row)?;
            let mut bilinear = 0.0f64;
            for r in 0..rank {
                bilinear += f64::from(b_row[r] * (a_row[r] * hp_row[r]));
            }
            scores.push(unary[i][j] + bilinear as f32);
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = scores.iter().map(|&s| f64::from((s - max).exp())).collect();
        let denom: f64 = exps.iter().sum();
        let mut pick = 0usize;
        for j in 1..scores.len() {
            if scores[j] > scores[pick] {
                pick = j;
            }
        }
        probs.push((exps[pick] / denom) as f32);
        pred = cands[pick];
        tokens.push(pred);
    }
    Ok((tokens, probs))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += scale * s;
    }
}

fn silu(x: f32) -> f32 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        x * e / (1.0 + e)
    }
}

fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|&v| f64::from(v * v)).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    for (xi, &wi) in x.iter_mut().zip(w) {
        *xi = (*xi as f64 * scale) as f32 * wi;
    }
}

fn headwise_rms_norm_inplace(x: &mut [f32], w: &[f32], head_dim: usize, eps: f32) {
    for head in x.chunks_exact_mut(head_dim) {
        rms_norm_inplace(head, w, eps);
    }
}

fn rope_inplace(x: &mut [f32], pos: usize, inv_freq: &[f32]) {
    let half = inv_freq.len();
    let posf = pos as f32;
    for i in 0..half {
        let angle = posf * inv_freq[i];
        let (sin, cos) = angle.sin_cos();
        let a = x[i];
        let b = x[i + half];
        x[i] = a * cos - b * sin;
        x[i + half] = b * cos + a * sin;
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let negative = h & 0x8000 != 0;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let magnitude = if exp == 0 {
        // Zero or subnormal: frac * 2^-24 (covers 2^-14 * 2^-10), exact in f32 here.
        (frac as f32) * f32::powi(2.0, -24)
    } else if exp == 31 {
        if frac == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        f32::from_bits((((exp + 112) as u32) << 23) | (frac << 13))
    };
    if negative { -magnitude } else { magnitude }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> DFlash2Config {
        DFlash2Config {
            hidden: 16,
            n_layer: 2,
            n_head: 2,
            n_kv: 1,
            head_dim: 8,
            intermediate: 32,
            window: 4,
            block: 4,
            conv_kernel: 2,
            conv_group: 4,
            selector_rank: 4,
            selector_top_k: 3,
            vocab: 10,
            mask_token: 9,
            rope_theta: 10_000.0,
            eps: 1e-6,
            target_layers: vec![0, 1],
            output_multiplier: 1.0,
        }
    }

    fn leak(v: Vec<f32>) -> &'static [f32] {
        Box::leak(v.into_boxed_slice())
    }

    fn mat(rows: usize, cols: usize, fill: impl Fn(usize, usize) -> f32) -> Df2Matrix<'static> {
        let mut v = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                v[r * cols + c] = fill(r, c);
            }
        }
        Df2Matrix::f32(rows, cols, leak(v)).unwrap()
    }

    fn tiny_weights() -> DFlash2Weights<'static> {
        let cfg = tiny_cfg();
        let h = cfg.hidden;
        let ones = leak(vec![1.0f32; h]);
        let head_ones = leak(vec![1.0f32; cfg.head_dim]);
        let conv_base = leak(vec![0.0f32; 2 * cfg.conv_kernel * h]);
        let mut layers = Vec::new();
        for _ in 0..cfg.n_layer {
            layers.push(DFlash2LayerWeights {
                in_ln: ones,
                post_ln: ones,
                attn_conv_base: conv_base,
                attn_conv_kernel_proj: mat(2 * cfg.conv_kernel * cfg.conv_groups(), h, |_, _| 0.0),
                mlp_conv_base: conv_base,
                mlp_conv_kernel_proj: mat(2 * cfg.conv_kernel * cfg.conv_groups(), h, |_, _| 0.0),
                q_proj: mat(cfg.n_head * cfg.head_dim, h, |_, _| 0.0),
                k_proj: mat(cfg.n_kv * cfg.head_dim, h, |_, _| 0.0),
                v_proj: mat(cfg.n_kv * cfg.head_dim, h, |_, _| 0.0),
                o_proj: mat(h, cfg.n_head * cfg.head_dim, |_, _| 0.0),
                q_norm: head_ones,
                k_norm: head_ones,
                gate_proj: mat(cfg.intermediate, h, |_, _| 0.0),
                up_proj: mat(cfg.intermediate, h, |_, _| 0.0),
                down_proj: mat(h, cfg.intermediate, |_, _| 0.0),
            });
        }
        DFlash2Weights {
            // fc: first tap block is the identity, second tap block is zero.
            fc: mat(h, cfg.n_taps() * h, |r, c| if c == r { 1.0 } else { 0.0 }),
            hidden_norm: ones,
            final_norm: ones,
            selector_hidden_proj: mat(cfg.selector_rank, h, |_, _| 0.0),
            pred_codebook: mat(cfg.vocab, cfg.selector_rank, |_, _| 0.0),
            succ_codebook: mat(cfg.vocab, cfg.selector_rank, |_, _| 0.0),
            layers: Box::leak(layers.into_boxed_slice()),
        }
    }

    struct TinyEmbedder;
    impl DFlash2Embedder for TinyEmbedder {
        fn embed_row(&self, token: i32, out: &mut [f32]) -> Result<(), DFlash2Error> {
            for (i, v) in out.iter_mut().enumerate() {
                *v = ((token as i32 + i as i32) % 7 - 3) as f32 * 0.1;
            }
            out[(token as usize) % out.len()] += 1.0;
            Ok(())
        }
    }

    struct TinyHead;
    impl DFlash2Head for TinyHead {
        fn logits_row(&self, hidden: &[f32], out: &mut [f32]) -> Result<(), DFlash2Error> {
            for (v, dst) in out.iter_mut().enumerate() {
                *dst = hidden[v % hidden.len()] * (1.0 + (v % 3) as f32 * 0.01);
            }
            Ok(())
        }
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn official_config_validates_and_mutations_are_rejected_by_field() {
        assert!(DFlash2Config::official().validate().is_ok());
        let mut bad = DFlash2Config::official();
        bad.hidden = 1024;
        assert!(matches!(bad.validate(), Err(DFlash2Error::UnsupportedConfig { field: "hidden", .. })));
        let mut bad = DFlash2Config::official();
        bad.mask_token = 248_076;
        assert!(matches!(bad.validate(), Err(DFlash2Error::UnsupportedConfig { field: "mask_token", .. })));
        let mut bad = DFlash2Config::official();
        bad.target_layers = vec![35, 31, 27, 23, 19];
        assert!(matches!(bad.validate(), Err(DFlash2Error::UnsupportedConfig { field: "target_layers", .. })));
        let mut bad = DFlash2Config::official();
        bad.window = 4096;
        assert!(matches!(bad.validate(), Err(DFlash2Error::UnsupportedConfig { field: "window", .. })));
    }

    #[test]
    fn validating_constructor_rejects_non_official_geometry() {
        let err = DFlash2Runtime::new(tiny_cfg(), tiny_weights()).err().expect("tiny cfg must be rejected");
        assert!(matches!(err, DFlash2Error::UnsupportedConfig { field: "hidden", .. }));
    }

    #[test]
    fn grouped_conv_matches_hand_computed_rows() {
        let cfg = tiny_cfg();
        let b = 3;
        let h = cfg.hidden;
        let mut x = vec![0.0f32; b * h];
        for t in 0..b {
            for c in 0..h {
                x[t * h + c] = (t * 10 + c) as f32;
            }
        }
        let mut dynbuf = vec![0.0f32; b * 2 * cfg.conv_kernel * cfg.conv_groups()];
        // side 0, tap 1, group 0, row 2: extra 2.0 on the delayed tap for channels 0..4.
        dynbuf[((2 * 2 + 0) * cfg.conv_kernel + 1) * cfg.conv_groups()] = 2.0;
        let mut base = vec![0.0f32; cfg.conv_kernel * h];
        for c in 0..h {
            base[c] = 1.0;
            base[h + c] = 0.5;
        }
        let mut out = vec![0.0f32; b * h];
        grouped_conv(&x, b, &cfg, &dynbuf, 0, &base, &mut out);
        assert!(approx(out[0], 0.0)); // row 0, c0: x=0
        assert!(approx(out[h], 10.0 + 0.5 * 0.0)); // row 1, c0
        assert!(approx(out[h + 1], 11.0 + 0.5 * 1.0)); // row 1, c1
        assert!(approx(out[2 * h], 20.0 + 2.5 * 10.0)); // row 2, c0 (group 0 delayed kernel = 2.5)
        assert!(approx(out[2 * h + 4], 24.0 + 0.5 * 14.0)); // row 2, c4 (group 1 delayed kernel = 0.5)
    }

    #[test]
    fn rope_is_identity_at_zero_and_rotates_halves() {
        let cfg = tiny_cfg();
        let inv: Vec<f32> = (0..cfg.head_dim / 2)
            .map(|i| cfg.rope_theta.powf(-2.0 * i as f32 / cfg.head_dim as f32))
            .collect();
        let mut x = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let orig = x.clone();
        rope_inplace(&mut x, 0, &inv);
        assert_eq!(x, orig);
        rope_inplace(&mut x, 3, &inv);
        // i=0 angle is 3 rad: out0 = cos3, out4 = sin3 (x4 was 0, x0 was 1).
        assert!(approx(x[0], 3.0f32.cos()));
        assert!(approx(x[4], 3.0f32.sin()));
        // i=1 angle is 0.3 rad: out1 = -sin(0.3) (x1 was 0, x5 was 1), out5 = cos(0.3).
        assert!(approx(x[1], -0.3f32.sin()));
        assert!(approx(x[5], 0.3f32.cos()));
    }

    #[test]
    fn selector_walk_bilinear_term_can_overrule_unary_top1() {
        // A[anchor=0] = [1, 0]; B[2] = [10, 0], other B rows zero; hp = [1, 0].
        let a = mat(6, 2, |r, c| if r == 0 && c == 0 { 1.0 } else { 0.0 });
        let bmat = mat(6, 2, |r, c| if r == 2 && c == 0 { 10.0 } else { 0.0 });
        let candidates = vec![vec![1, 2, 3]];
        let unary = vec![vec![5.0, 0.0, 4.0]];
        let hp = vec![1.0, 0.0];
        let (tokens, probs) = selector_walk(0, &candidates, &unary, &hp, 2, &a, &bmat, 6).unwrap();
        assert_eq!(tokens, vec![2]);
        let expected = (10.0f64.exp()) / (5.0f64.exp() + 10.0f64.exp() + 4.0f64.exp());
        assert!((f64::from(probs[0]) - expected).abs() < 1e-6);
    }

    #[test]
    fn q4_0_matvec() {
        // One Q4_0 block: f16 scale 0.5, every nibble 10 -> each weight (10 - 8) * 0.5 = 1.0.
        let mut raw = vec![0xAAu8; 18];
        raw[0] = 0x00;
        raw[1] = 0x38; // f16 0.5
        let q4 = Df2Matrix::q4_0(1, 32, Box::leak(raw.clone().into_boxed_slice())).unwrap();
        let mut out = vec![0.0f32; 1];
        q4.matvec(&vec![1.0f32; 32], &mut out).unwrap();
        assert!(approx(out[0], 32.0));
        assert_eq!(q4.stored_bytes(), 18);

        // First byte 0x90: elem 0 is the low nibble (0 -> -8 * 0.5 = -4),
        // elem 16 is the high nibble (9 -> 1 * 0.5 = 0.5).
        raw[2] = 0x90;
        let q4 = Df2Matrix::q4_0(1, 32, Box::leak(raw.into_boxed_slice())).unwrap();
        let mut probe = vec![0.0f32; 32];
        probe[0] = 1.0;
        q4.matvec(&probe, &mut out).unwrap();
        assert!(approx(out[0], -4.0));
        probe[0] = 0.0;
        probe[16] = 1.0;
        q4.matvec(&probe, &mut out).unwrap();
        assert!(approx(out[0], 0.5));

        assert!(Df2Matrix::q4_0(1, 16, &[0u8; 9]).is_err()); // cols not a multiple of 32
        assert!(Df2Matrix::q4_0(1, 32, &[0u8; 17]).is_err()); // short block
        assert!(Df2Matrix::f32(2, 2, &[1.0]).is_err());
    }

    #[test]
    fn tiny_end_to_end_draft_and_ring_truncate() {
        let weights = tiny_weights();
        let mut rt = DFlash2Runtime::from_parts_unchecked(tiny_cfg(), weights);
        // Record two context rows at positions 98, 99; shape errors are explicit.
        assert!(rt.record_context(&vec![0.0f32; 33], 98).is_err());
        let taps = vec![0.25f32; 2 * 2 * 16];
        rt.record_context(&taps, 98).unwrap();
        let slots = rt.cfg.ring_slots();
        assert_eq!(rt.slot_pos[98 % slots], 98);
        assert_eq!(rt.slot_pos[99 % slots], 99);

        // Zero layers + zero selector projection: draft tokens follow the head top-1.
        let out = rt.draft(3, 100, 3, &TinyEmbedder, &TinyHead).unwrap();
        assert_eq!(out.tokens.len(), 3);
        assert_eq!(out.tokens, out.top1);
        assert!(out.probs.iter().all(|&p| p > 0.0 && p <= 1.0));
        assert!(out.candidates.iter().all(|c| c.len() == 3));

        // Width and anchor checks are explicit errors, not clamps.
        assert!(matches!(
            rt.draft(3, 100, 0, &TinyEmbedder, &TinyHead),
            Err(DFlash2Error::DraftWidth { got: 0, .. })
        ));
        assert!(matches!(
            rt.draft(3, 100, 4, &TinyEmbedder, &TinyHead),
            Err(DFlash2Error::DraftWidth { got: 4, .. })
        ));
        assert!(matches!(
            rt.draft(10, 100, 1, &TinyEmbedder, &TinyHead),
            Err(DFlash2Error::TokenOutOfRange { token: 10 })
        ));

        rt.truncate(99);
        assert_eq!(rt.slot_pos[99 % slots], -1);
        assert_eq!(rt.slot_pos[98 % slots], 98);
        rt.reset();
        assert!(rt.slot_pos.iter().all(|&p| p == -1));
    }
}
