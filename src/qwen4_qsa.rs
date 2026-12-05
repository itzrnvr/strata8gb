//! Single-sequence CPU reference for Qwen4's QSA layers.
//!
//! Follows llama.cpp qwen4exp at 74e7f446: score completed pools, select up
//! to budget / ratio pools, and keep the whole incomplete tail. The pools
//! are indexer keys only. Attention reads each selected token's own K and V.
//! Cache precision is configurable, with F16 defaults and f64 reference
//! accumulation. Arithmetic and tie order can differ from ggml backends.
//!
//! Text positions share all IMRoPE axes, so the rotary prefix reduces to
//! split-half RoPE. This module supports default and linear frequency
//! scaling. Call the same step in token order for prefill and decode.

use std::{fmt, io};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaCachePrecision {
    F16,
    F32,
}

#[derive(Clone, Copy, Debug)]
pub struct QsaConfig {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub index_query_heads: usize,
    pub index_head_dim: usize,
    pub pool_size: usize,
    /// Token budget for completed pools. The incomplete tail is additional.
    pub index_budget: usize,
    pub rms_epsilon: f32,
    /// Width of the rotary prefix in both attention and indexer heads.
    pub rotary_dim: usize,
    pub rope_base: f64,
    /// Multiplier on rotary frequencies. Use 1.0 for default RoPE.
    pub rope_freq_scale: f64,
    /// Absolute text position of the first token. Pooling starts at token 0.
    pub position_base: u32,
    /// Attention logit scale. None uses 1 / sqrt(head_dim).
    pub attention_scale: Option<f32>,
    pub kv_precision: QsaCachePrecision,
    /// Storage precision of both raw and completed indexer keys.
    pub index_precision: QsaCachePrecision,
}

impl QsaConfig {
    /// Defaults from Qwen/Qwen4-35B-A3B text_config.
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            query_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            index_query_heads: 4,
            index_head_dim: 128,
            pool_size: 4,
            index_budget: 2048,
            rms_epsilon: 1e-6,
            rotary_dim: 64,
            rope_base: 10_000_000.0,
            rope_freq_scale: 1.0,
            position_base: 0,
            attention_scale: None,
            kv_precision: QsaCachePrecision::F16,
            index_precision: QsaCachePrecision::F16,
        }
    }

    fn validate(&self) -> Result<(), QsaError> {
        if self.query_heads == 0
            || self.kv_heads == 0
            || self.query_heads % self.kv_heads != 0
            || self.head_dim == 0
            || self.index_query_heads == 0
            || self.index_head_dim == 0
        {
            return Err(QsaError::Config("invalid attention or indexer head geometry"));
        }
        if self.pool_size < 2
            || self.index_budget == 0
            || self.index_budget % self.pool_size != 0
        {
            return Err(QsaError::Config("index budget must be a positive multiple of pool size >= 2"));
        }
        if self.rotary_dim % 2 != 0
            || self.rotary_dim > self.head_dim.min(self.index_head_dim)
            || !self.rope_base.is_finite()
            || self.rope_base < 1.0
            || !self.rope_freq_scale.is_finite()
            || self.rope_freq_scale <= 0.0
            || !(self.rope_freq_scale * f64::from(u32::MAX)).is_finite()
        {
            return Err(QsaError::Config("invalid text RoPE parameters"));
        }
        if !self.rms_epsilon.is_finite()
            || self.rms_epsilon <= 0.0
            || self.attention_scale.is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
        {
            return Err(QsaError::Config("normalization and attention scales must be finite and positive"));
        }
        let max_f32_len = isize::MAX as usize / size_of::<f32>();
        for (heads, width, stride) in [
            (self.query_heads, self.head_dim, 2),
            (self.kv_heads, self.head_dim, 1),
            (self.index_query_heads, self.index_head_dim, 1),
        ] {
            if heads
                .checked_mul(width)
                .and_then(|n| n.checked_mul(stride))
                .is_none_or(|n| n > max_f32_len)
            {
                return Err(QsaError::Config("projection size overflow"));
            }
        }
        Ok(())
    }
}

/// RMSNorm weights shared across the heads of each projection. The constructor
/// copies these four small vectors into the per-layer state.
pub struct QsaNorms<'a> {
    pub query: &'a [f32],
    pub key: &'a [f32],
    pub index_query: &'a [f32],
    pub index_key: &'a [f32],
}

pub struct QsaProjections<'a> {
    /// attn_q, flattened [query_heads][2 * head_dim] with Q then gate per head.
    pub query_gate: &'a [f32],
    /// attn_k, flattened [kv_heads][head_dim], before RMSNorm and RoPE.
    pub key: &'a [f32],
    /// attn_v, flattened [kv_heads][head_dim].
    pub value: &'a [f32],
    /// indexer.q_proj, flattened [index_query_heads][index_head_dim], before RMSNorm and RoPE.
    pub index_query: &'a [f32],
    /// indexer.k_proj, a single raw [index_head_dim] row, before pooling.
    pub index_key: &'a [f32],
}

#[derive(Debug)]
pub struct QsaOutput<'a> {
    /// Head-major gated activation for the host's attn_output projection.
    pub activation: &'a [f32],
    /// Selected zero-based token IDs in ascending order.
    pub selected_tokens: &'a [usize],
}

#[derive(Debug)]
pub enum QsaError {
    Config(&'static str),
    Shape {
        input: &'static str,
        expected: usize,
        actual: usize,
    },
    NonFinite(&'static str),
    PositionOverflow,
    Storage(io::Error),
}

impl fmt::Display for QsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) => f.write_str(msg),
            Self::Shape { input, expected, actual } => {
                write!(f, "{input} has {actual} elements, expected {expected}")
            }
            Self::NonFinite(input) => write!(f, "{input} contains a non-finite value"),
            Self::PositionOverflow => f.write_str("QSA text position exceeds u32"),
            Self::Storage(error) => write!(f, "QSA K/V storage: {error}"),
        }
    }
}

impl std::error::Error for QsaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}

/// Storage for one layer and one sequence, initially empty. Rows are
/// [kv_heads][head_dim]. Keys are normalized and rotated. The state applies
/// the configured precision before handing over rows as f32, and reads must
/// reproduce those values exactly. An append that errors must leave the
/// logical cache unchanged so the caller can retry the token.
pub trait QsaKvStorage {
    fn append(&mut self, key: &[f32], value: &[f32]) -> io::Result<()>;
    fn read(&mut self, token: usize, key_out: &mut [f32], value_out: &mut [f32]) -> io::Result<()>;
}

/// The default in-memory cache. F16 mode uses actual two-byte elements.
pub struct CpuQsaKv {
    rows: CpuRows,
}

enum CpuRows {
    F16(Vec<u16>),
    F32(Vec<f32>),
}

impl QsaKvStorage for CpuQsaKv {
    fn append(&mut self, key: &[f32], value: &[f32]) -> io::Result<()> {
        match &mut self.rows {
            CpuRows::F16(rows) => rows.extend(key.iter().chain(value).copied().map(to_f16_bits)),
            CpuRows::F32(rows) => {
                rows.extend_from_slice(key);
                rows.extend_from_slice(value);
            }
        }
        Ok(())
    }

    fn read(&mut self, token: usize, key_out: &mut [f32], value_out: &mut [f32]) -> io::Result<()> {
        let stride = key_out.len() + value_out.len();
        let start = token * stride;
        let end = start + stride;
        match &self.rows {
            CpuRows::F16(rows) => {
                for (dst, &bits) in key_out.iter_mut().chain(value_out).zip(&rows[start..end]) {
                    *dst = from_f16_bits(bits);
                }
            }
            CpuRows::F32(rows) => {
                let middle = start + key_out.len();
                key_out.copy_from_slice(&rows[start..middle]);
                value_out.copy_from_slice(&rows[middle..end]);
            }
        }
        Ok(())
    }
}

/// Owns one QSA layer's index, K/V storage, and scratch for one sequence.
pub struct QsaState<S = CpuQsaKv> {
    config: QsaConfig,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    index_query_norm: Vec<f32>,
    index_key_norm: Vec<f32>,
    frequencies: Vec<f64>,
    attention_scale: f64,
    len: usize,
    storage: S,
    selected_keys: Vec<f32>,
    selected_values: Vec<f32>,
    pooled_keys: Vec<f32>,
    index_tail_sum: Vec<f64>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    index_key: Vec<f32>,
    index_query: Vec<f32>,
    pooled_key: Vec<f32>,
    angles: Vec<(f64, f64)>,
    block_scores: Vec<(usize, f64)>,
    selected_tokens: Vec<usize>,
    logits: Vec<f64>,
    accumulator: Vec<f64>,
    activation: Vec<f32>,
}

impl QsaState<CpuQsaKv> {
    pub fn new(config: QsaConfig, norms: QsaNorms<'_>) -> Result<Self, QsaError> {
        let rows = match config.kv_precision {
            QsaCachePrecision::F16 => CpuRows::F16(Vec::new()),
            QsaCachePrecision::F32 => CpuRows::F32(Vec::new()),
        };
        Self::with_storage(config, norms, CpuQsaKv { rows })
    }
}

impl<S: QsaKvStorage> QsaState<S> {
    pub fn with_storage(config: QsaConfig, norms: QsaNorms<'_>, storage: S) -> Result<Self, QsaError> {
        config.validate()?;
        let d = config.head_dim;
        let index_d = config.index_head_dim;
        check_vector("attn_q_norm", norms.query, d)?;
        check_vector("attn_k_norm", norms.key, d)?;
        check_vector("indexer.q_norm", norms.index_query, index_d)?;
        check_vector("indexer.k_norm", norms.index_key, index_d)?;
        let frequencies = (0..config.rotary_dim / 2)
            .map(|i| {
                config.rope_freq_scale
                    * config.rope_base.powf(-2.0 * i as f64 / config.rotary_dim as f64)
            })
            .collect();
        Ok(Self {
            config,
            query_norm: norms.query.to_vec(),
            key_norm: norms.key.to_vec(),
            index_query_norm: norms.index_query.to_vec(),
            index_key_norm: norms.index_key.to_vec(),
            frequencies,
            attention_scale: config
                .attention_scale
                .map(f64::from)
                .unwrap_or_else(|| (d as f64).sqrt().recip()),
            len: 0,
            storage,
            selected_keys: Vec::new(),
            selected_values: Vec::new(),
            pooled_keys: Vec::new(),
            index_tail_sum: vec![0.0; index_d],
            query: vec![0.0; config.query_heads * d],
            key: vec![0.0; config.kv_heads * d],
            value: vec![0.0; config.kv_heads * d],
            index_key: vec![0.0; index_d],
            index_query: vec![0.0; config.index_query_heads * index_d],
            pooled_key: vec![0.0; index_d],
            angles: vec![(0.0, 0.0); config.rotary_dim / 2],
            block_scores: Vec::new(),
            selected_tokens: Vec::new(),
            logits: Vec::new(),
            accumulator: vec![0.0; d],
            activation: vec![0.0; config.query_heads * d],
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Append one token, attend causally through this token, and apply its gate.
    /// Invalid input or a storage error leaves the index and token position
    /// unchanged. The storage implementation owns the atomic append contract.
    ///
    /// All projections are raw and come from the same attention-layer input.
    /// The host consumes the borrowed result before the next step.
    pub fn step(&mut self, input: QsaProjections<'_>) -> Result<QsaOutput<'_>, QsaError> {
        let c = self.config;
        let d = c.head_dim;
        let index_d = c.index_head_dim;
        check_vector("attn_q", input.query_gate, self.query.len() * 2)?;
        check_vector("attn_k", input.key, self.key.len())?;
        check_vector("attn_v", input.value, self.key.len())?;
        check_vector("indexer.q_proj", input.index_query, self.index_query.len())?;
        check_vector("indexer.k_proj", input.index_key, index_d)?;
        let position = u32::try_from(self.len)
            .ok()
            .and_then(|i| c.position_base.checked_add(i))
            .ok_or(QsaError::PositionOverflow)?;
        let next_len = self.len.checked_add(1).ok_or(QsaError::PositionOverflow)?;
        let completes_block = next_len % c.pool_size == 0;

        rope_angles(&self.frequencies, position, &mut self.angles);
        for (q, raw) in self.query.chunks_exact_mut(d).zip(input.query_gate.chunks_exact(2 * d)) {
            q.copy_from_slice(&raw[..d]);
            normalize_rotate(q, &self.query_norm, c.rms_epsilon, &self.angles);
        }
        self.key.copy_from_slice(input.key);
        for k in self.key.chunks_exact_mut(d) {
            normalize_rotate(k, &self.key_norm, c.rms_epsilon, &self.angles);
        }
        self.index_query.copy_from_slice(input.index_query);
        for q in self.index_query.chunks_exact_mut(index_d) {
            normalize_rotate(q, &self.index_query_norm, c.rms_epsilon, &self.angles);
        }
        check_finite("normalized attention query", &self.query)?;
        check_finite("normalized indexer query", &self.index_query)?;
        apply_precision(&mut self.key, c.kv_precision, "attention cache key")?;
        self.value.copy_from_slice(input.value);
        apply_precision(&mut self.value, c.kv_precision, "attention cache value")?;
        self.index_key.copy_from_slice(input.index_key);
        apply_precision(&mut self.index_key, c.index_precision, "raw indexer key")?;

        if completes_block {
            for ((mean, &sum), &key) in self
                .pooled_key
                .iter_mut()
                .zip(&self.index_tail_sum)
                .zip(&self.index_key)
            {
                *mean = ((sum + f64::from(key)) / c.pool_size as f64) as f32;
            }
            // The pool uses the first member's position, even for a nonzero position base.
            let first = position - (c.pool_size - 1) as u32;
            rope_angles(&self.frequencies, first, &mut self.angles);
            normalize_rotate(&mut self.pooled_key, &self.index_key_norm, c.rms_epsilon, &self.angles);
            apply_precision(&mut self.pooled_key, c.index_precision, "pooled indexer key")?;
        }

        self.select_tokens(next_len, completes_block);
        self.gather()?;
        self.storage.append(&self.key, &self.value).map_err(QsaError::Storage)?;
        if completes_block {
            self.pooled_keys.extend_from_slice(&self.pooled_key);
            self.index_tail_sum.fill(0.0);
        } else {
            for (sum, &key) in self.index_tail_sum.iter_mut().zip(&self.index_key) {
                *sum += f64::from(key);
            }
        }
        self.len = next_len;
        self.attend(input.query_gate);
        Ok(QsaOutput {
            activation: &self.activation,
            selected_tokens: &self.selected_tokens,
        })
    }

    fn select_tokens(&mut self, next_len: usize, completes_block: bool) {
        self.selected_tokens.clear();
        let c = self.config;
        let completed = next_len / c.pool_size;
        let keep = c.index_budget / c.pool_size;
        if completed <= keep {
            self.selected_tokens.extend(0..next_len);
            return;
        }

        // Score once per completed pool and partition in linear time.
        // Order by ascending block ID at ties and restore chronological order.
        self.block_scores.clear();
        let scale = (c.index_head_dim as f64).sqrt().recip();
        let pools = self.pooled_keys.chunks_exact(c.index_head_dim);
        let new_pool = completes_block.then_some(self.pooled_key.as_slice());
        for (block, key) in pools.chain(new_pool).enumerate() {
            let score = self
                .index_query
                .chunks_exact(c.index_head_dim)
                .map(|query| dot(query, key).max(0.0) * scale)
                .sum();
            self.block_scores.push((block, score));
        }
        let (best, _, _) = self.block_scores.select_nth_unstable_by(keep, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        best.sort_unstable_by_key(|&(block, _)| block);
        for &(block, _) in best.iter() {
            let first = block * c.pool_size;
            self.selected_tokens.extend(first..first + c.pool_size);
        }
        self.selected_tokens.extend(completed * c.pool_size..next_len);
    }

    fn gather(&mut self) -> Result<(), QsaError> {
        let width = self.key.len();
        let count = self.selected_tokens.len().checked_mul(width)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
            .ok_or(QsaError::Config("selected K/V size overflow"))?;
        self.selected_keys.resize(count, 0.0);
        self.selected_values.resize(count, 0.0);
        let rows = self.selected_keys.chunks_exact_mut(width)
            .zip(self.selected_values.chunks_exact_mut(width));
        for (&token, (key, value)) in self.selected_tokens.iter().zip(rows) {
            if token == self.len {
                key.copy_from_slice(&self.key);
                value.copy_from_slice(&self.value);
            } else {
                self.storage.read(token, key, value).map_err(QsaError::Storage)?;
            }
        }
        check_finite("selected cache key", &self.selected_keys)?;
        check_finite("selected cache value", &self.selected_values)
    }

    fn attend(&mut self, query_gate: &[f32]) {
        let c = self.config;
        let d = c.head_dim;
        let kv_stride = c.kv_heads * d;
        let group_size = c.query_heads / c.kv_heads;
        for (head, (query, out)) in self
            .query
            .chunks_exact(d)
            .zip(self.activation.chunks_exact_mut(d))
            .enumerate()
        {
            let offset = (head / group_size) * d;
            self.logits.clear();
            let mut max_logit = f64::NEG_INFINITY;
            for key in self.selected_keys.chunks_exact(kv_stride) {
                let logit = dot(query, &key[offset..offset + d]) * self.attention_scale;
                max_logit = max_logit.max(logit);
                self.logits.push(logit);
            }

            let mut weight_sum = 0.0;
            self.accumulator.fill(0.0);
            for (value, &logit) in self.selected_values.chunks_exact(kv_stride).zip(&self.logits) {
                let weight = (logit - max_logit).exp();
                weight_sum += weight;
                for (acc, &value) in self.accumulator.iter_mut().zip(&value[offset..offset + d]) {
                    *acc += weight * f64::from(value);
                }
            }

            let gate = &query_gate[(2 * head + 1) * d..(2 * head + 2) * d];
            for ((out, &value_sum), &gate) in out.iter_mut().zip(&self.accumulator).zip(gate) {
                let sigmoid = (1.0 + (-f64::from(gate)).exp()).recip();
                *out = ((value_sum / weight_sum) * sigmoid) as f32;
            }
        }
    }
}

fn check_vector(input: &'static str, values: &[f32], expected: usize) -> Result<(), QsaError> {
    if values.len() != expected {
        return Err(QsaError::Shape { input, expected, actual: values.len() });
    }
    check_finite(input, values)
}

fn check_finite(input: &'static str, values: &[f32]) -> Result<(), QsaError> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(QsaError::NonFinite(input))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

fn rope_angles(frequencies: &[f64], position: u32, angles: &mut [(f64, f64)]) {
    for (angle, &freq) in angles.iter_mut().zip(frequencies) {
        *angle = (f64::from(position) * freq).sin_cos();
    }
}

fn normalize_rotate(row: &mut [f32], weights: &[f32], epsilon: f32, angles: &[(f64, f64)]) {
    let inv_rms = (dot(row, row) / row.len() as f64 + f64::from(epsilon)).sqrt().recip();
    for (x, &gamma) in row.iter_mut().zip(weights) {
        *x = (f64::from(*x) * inv_rms * f64::from(gamma)) as f32;
    }
    let (low, high) = row[..2 * angles.len()].split_at_mut(angles.len());
    for ((x, y), &(sin, cos)) in low.iter_mut().zip(high).zip(angles) {
        let (a, b) = (f64::from(*x), f64::from(*y));
        *x = (a * cos - b * sin) as f32;
        *y = (a * sin + b * cos) as f32;
    }
}

fn apply_precision(row: &mut [f32], precision: QsaCachePrecision, name: &'static str) -> Result<(), QsaError> {
    if precision == QsaCachePrecision::F16 {
        for value in row.iter_mut() {
            *value = from_f16_bits(to_f16_bits(*value));
        }
    }
    check_finite(name, row)
}

// IEEE binary16, round to nearest with ties to even.
fn to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    let fraction = bits & 0x007f_ffff;
    if exponent == 128 {
        return sign | if fraction == 0 { 0x7c00 } else { 0x7e00 };
    }
    if exponent > 15 {
        return sign | 0x7c00;
    }
    if exponent < -25 {
        return sign;
    }
    let rounded = |n: u32, shift: u32| {
        let halfway = 1 << (shift - 1);
        (n + halfway - 1 + ((n >> shift) & 1)) >> shift
    };
    if exponent < -14 {
        return sign | rounded(fraction | 0x0080_0000, (-exponent - 1) as u32) as u16;
    }
    sign | ((((exponent + 15) as u32) << 10) + rounded(fraction, 13)) as u16
}

fn from_f16_bits(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let fraction = u32::from(bits & 0x03ff);
    if exponent == 0 {
        let magnitude = fraction as f32 * (1.0 / 16_777_216.0);
        return f32::from_bits(sign | magnitude.to_bits());
    }
    let biased = if exponent == 31 { 255 } else { exponent + 112 };
    f32::from_bits(sign | (biased << 23) | (fraction << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> QsaConfig {
        QsaConfig {
            query_heads: 1,
            kv_heads: 1,
            head_dim: 2,
            index_query_heads: 1,
            index_head_dim: 2,
            pool_size: 2,
            index_budget: 2,
            rotary_dim: 0,
            kv_precision: QsaCachePrecision::F32,
            index_precision: QsaCachePrecision::F32,
            ..QsaConfig::qwen4_35b_a3b()
        }
    }

    fn unit_norms<'a>(attention: &'a [f32], index: &'a [f32]) -> QsaNorms<'a> {
        QsaNorms {
            query: attention,
            key: attention,
            index_query: index,
            index_key: index,
        }
    }

    fn close(actual: f32, expected: f64) {
        assert!((f64::from(actual) - expected).abs() < 1e-5, "{actual} != {expected}");
    }

    #[test]
    fn ranks_pools_by_rectified_heads_and_attends_to_original_rows_and_tail() {
        let c = QsaConfig {
            index_query_heads: 2,
            attention_scale: Some(0.5),
            ..tiny()
        };
        let mut state = QsaState::new(c, unit_norms(&[1.0; 2], &[1.0; 2])).unwrap();
        // Pool 0 has direction +y. Pool 1's raw mean points along +x.
        // RMSNorm before the mean would almost cancel pool 1. ReLU after
        // head reduction would also lose pool 1 to pool 0.
        let index_keys = [[0.0, 1.0], [0.0, 1.0], [100.0, 0.0], [-1.0, 0.0], [0.0, 1.0]];
        let kv_keys = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]];
        let values = [[999.0, 999.0], [999.0, 999.0], [2.0, 20.0], [8.0, 80.0], [14.0, 140.0]];
        let expected_ids: [&[usize]; 5] = [&[0], &[0, 1], &[0, 1, 2], &[2, 3], &[2, 3, 4]];
        for token in 0..5 {
            let out = state.step(QsaProjections {
                query_gate: &[1.0, 0.0, 0.0, 0.0],
                key: &kv_keys[token],
                value: &values[token],
                index_query: &[1.0, 0.0, -1.0, 1.0],
                index_key: &index_keys[token],
            }).unwrap();
            assert_eq!(out.selected_tokens, expected_ids[token]);
            if token == 4 {
                let logit = 0.5 / (0.5 + f64::from(c.rms_epsilon));
                let (up, down) = (logit.exp(), (-logit).exp());
                let expected = 0.5 * (2.0 * up + 8.0 * down + 14.0) / (up + down + 1.0);
                close(out.activation[0], expected);
                close(out.activation[1], 10.0 * expected);
            }
        }
    }

    #[test]
    fn groups_query_heads_contiguously_and_uses_per_head_gate() {
        let c = QsaConfig { query_heads: 4, kv_heads: 2, ..tiny() };
        let mut state = QsaState::new(c, unit_norms(&[1.0; 2], &[1.0; 2])).unwrap();
        let log3 = 3.0_f32.ln();
        let out = state.step(QsaProjections {
            query_gate: &[
                1.0, 2.0, 0.0, log3,
                3.0, 4.0, -log3, 0.0,
                5.0, 6.0, log3, -log3,
                7.0, 8.0, 0.0, 0.0,
            ],
            key: &[1.0, 0.0, 0.0, 1.0],
            value: &[2.0, 4.0, 10.0, 20.0],
            index_query: &[0.0; 2],
            index_key: &[0.0; 2],
        }).unwrap();
        for (&actual, expected) in out.activation.iter().zip([1.0, 3.0, 0.5, 2.0, 7.5, 5.0, 5.0, 10.0]) {
            close(actual, expected);
        }
    }

    #[test]
    fn weighted_norm_and_partial_text_rope_use_the_first_pool_position() {
        let c = QsaConfig {
            head_dim: 5,
            index_head_dim: 5,
            rotary_dim: 4,
            rope_base: 16.0,
            rope_freq_scale: 0.5,
            position_base: 3,
            ..tiny()
        };
        let gamma = [1.0, 2.0, 3.0, 4.0, 5.0];
        let raw = [1.0, 2.0, 0.0, 0.0, 3.0];
        let mut state = QsaState::new(c, unit_norms(&gamma, &gamma)).unwrap();
        for i in 0..2 {
            state.step(QsaProjections {
                query_gate: &[0.0; 10],
                key: &raw,
                value: &[1.0; 5],
                index_query: &raw,
                index_key: &raw,
            }).unwrap();
            if i == 0 {
                assert!(state.pooled_keys.is_empty());
            }
        }

        let norm = (14.0 / 5.0 + f64::from(c.rms_epsilon)).sqrt();
        for (row, position) in [
            (&state.pooled_keys[..], 3.0_f64),
            (&state.key[..], 4.0),
            (&state.index_query[..], 4.0),
        ] {
            let t0 = position * 0.5;
            let t1 = position * 0.125;
            let expected = [t0.cos(), 4.0 * t1.cos(), t0.sin(), 4.0 * t1.sin(), 15.0];
            for (&actual, value) in row.iter().zip(expected) {
                close(actual, value / norm);
            }
        }
    }

    #[test]
    fn qwen4_budget_keeps_a_full_tail_above_2048_and_breaks_pool_ties_by_age() {
        let c = QsaConfig {
            head_dim: 1,
            index_head_dim: 1,
            pool_size: 4,
            index_budget: 2048,
            ..tiny()
        };
        let mut state = QsaState::new(c, unit_norms(&[1.0], &[1.0])).unwrap();
        for tokens in 1..=2055 {
            let out = state.step(QsaProjections {
                query_gate: &[0.0, 0.0],
                key: &[0.0],
                value: &[2.0],
                index_query: &[0.0],
                index_key: &[0.0],
            }).unwrap();
            if tokens <= 2051 {
                assert!(out.selected_tokens.iter().copied().eq(0..tokens));
            } else {
                let tail = tokens / 4 * 4;
                assert!(out.selected_tokens.iter().copied().eq((0..2048).chain(tail..tokens)));
            }
            assert_eq!(out.activation, &[1.0]);
        }
    }

    #[test]
    fn default_qwen4_shape_and_f16_storage() {
        let c = QsaConfig::qwen4_35b_a3b();
        assert_eq!((c.query_heads, c.kv_heads, c.head_dim, c.rotary_dim), (16, 2, 256, 64));
        let mut state = QsaState::new(c, unit_norms(&[1.0; 256], &[1.0; 128])).unwrap();
        for token in 0..5 {
            let out = state.step(QsaProjections {
                query_gate: &[0.0; 16 * 2 * 256],
                key: &[1.0007; 2 * 256],
                value: &[1.0007; 2 * 256],
                index_query: &[0.0; 4 * 128],
                index_key: &[1.0007; 128],
            }).unwrap();
            assert!(out.selected_tokens.iter().copied().eq(0..=token));
            assert!(out.activation.iter().all(|&x| x == 0.50048828125_f32));
        }
        let CpuRows::F16(rows) = &state.storage.rows else { panic!("expected physical F16"); };
        assert_eq!(rows.len(), 5 * 2 * 2 * 256);
        assert_eq!(rows[2 * 256], 0x3c01);
        assert_eq!(state.index_tail_sum[0], 1.0009765625);
        assert_eq!(state.pooled_keys[0], 1.0);
    }

    #[test]
    fn binary16_round_trips_and_rounds_ties_to_even() {
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 != 0x7c00 {
                assert_eq!(to_f16_bits(from_f16_bits(bits)), bits);
            }
        }
        assert_eq!(to_f16_bits(1.0 + 2.0_f32.powi(-11)), 0x3c00);
        assert_eq!(to_f16_bits(1.0 + 3.0 * 2.0_f32.powi(-11)), 0x3c02);
        assert_eq!(to_f16_bits(2.0_f32.powi(-25)), 0);
        assert_eq!(to_f16_bits(3.0 * 2.0_f32.powi(-25)), 2);
        assert_eq!(to_f16_bits(65_519.0), 0x7bff);
        assert_eq!(to_f16_bits(65_520.0), 0x7c00);
    }

    #[derive(Default)]
    struct TestStorage {
        rows: Vec<(Vec<f32>, Vec<f32>)>,
        reads: Vec<usize>,
        fail_read: bool,
        fail_append: bool,
    }

    impl QsaKvStorage for TestStorage {
        fn append(&mut self, key: &[f32], value: &[f32]) -> io::Result<()> {
            if self.fail_append {
                return Err(io::Error::other("injected append failure"));
            }
            self.rows.push((key.to_vec(), value.to_vec()));
            Ok(())
        }

        fn read(&mut self, token: usize, key: &mut [f32], value: &mut [f32]) -> io::Result<()> {
            if self.fail_read {
                return Err(io::Error::other("injected read failure"));
            }
            self.reads.push(token);
            let (stored_key, stored_value) = &self.rows[token];
            key.copy_from_slice(stored_key);
            value.copy_from_slice(stored_value);
            Ok(())
        }
    }

    #[test]
    fn custom_storage_reads_once_and_failed_steps_can_retry_block_completion() {
        let c = QsaConfig { query_heads: 2, ..tiny() };
        let mut state = QsaState::with_storage(c, unit_norms(&[1.0; 2], &[1.0; 2]), TestStorage::default()).unwrap();
        let projection = || QsaProjections {
            query_gate: &[0.0; 8],
            key: &[0.0; 2],
            value: &[2.0; 2],
            index_query: &[0.0; 2],
            index_key: &[1.0; 2],
        };
        assert!(state.is_empty());
        state.step(projection()).unwrap();
        state.storage.fail_read = true;
        assert!(matches!(state.step(projection()), Err(QsaError::Storage(_))));
        state.storage.fail_read = false;
        state.storage.fail_append = true;
        assert!(matches!(state.step(projection()), Err(QsaError::Storage(_))));
        assert_eq!(state.len(), 1);
        assert_eq!(state.storage.rows.len(), 1);
        assert!(state.pooled_keys.is_empty());
        assert_eq!(state.index_tail_sum, [1.0, 1.0]);

        state.storage.fail_append = false;
        state.storage.reads.clear();
        let out = state.step(projection()).unwrap();
        assert_eq!(out.activation, &[1.0; 4]);
        assert_eq!(state.storage.reads, [0]);
        assert_eq!(state.storage.rows.len(), 2);
        assert_eq!(state.pooled_keys.len(), 2);
        assert_eq!(state.index_tail_sum, [0.0, 0.0]);
    }

    #[test]
    fn malformed_inputs_do_not_advance_state() {
        let c = QsaConfig { kv_precision: QsaCachePrecision::F16, ..tiny() };
        let mut state = QsaState::new(c, unit_norms(&[1.0; 2], &[1.0; 2])).unwrap();
        let projection = |value| QsaProjections {
            query_gate: &[0.0; 4],
            key: &[0.0; 2],
            value,
            index_query: &[0.0; 2],
            index_key: &[0.0; 2],
        };
        assert!(matches!(state.step(projection(&[0.0])), Err(QsaError::Shape { input: "attn_v", .. })));
        assert!(matches!(state.step(projection(&[f32::NAN, 0.0])), Err(QsaError::NonFinite("attn_v"))));
        assert!(matches!(state.step(projection(&[65_520.0, 0.0])), Err(QsaError::NonFinite("attention cache value"))));
        assert!(state.is_empty());
        assert_eq!(state.step(projection(&[1.0, 2.0])).unwrap().selected_tokens, &[0]);
    }
}
