//! Qwen4 hyper-connection CPU reference for a single token.
//!
//! Follows llama.cpp's qwen4exp graph at 74e7f446 (build_hc_mix and
//! build_hc_combine). GGUF stores the folded gamma (1 + checkpoint weight).
//! These operations use the scalar CPU reduction order. SIMD and GPU
//! backends can round their reductions and nonlinearities differently.
//! Use the matvec callbacks for packed weights such as Q8_0 and Q5_K.

use std::convert::Infallible;

/// Select the packed tensor for a raw matvec. Outputs are unscaled logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcProjection {
    /// [width * streams, rank].
    Down,
    /// [width * streams, streams].
    Inject,
    /// [width * streams, rank + streams], down rows first.
    DownInject,
    /// [rank, width * streams].
    Up,
}

/// How the layer stores its down and injection rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcDownLayout {
    Separate,
    Merged,
}

/// A contiguous GGUF matrix, with one complete input row per output.
///
/// For down and injection rows the input is the full stream stack. For up
/// rows it is the bottleneck. BF16 weights use GGML CPU's BF16 input
/// conversion at the matmul boundary.
#[derive(Clone, Copy, Debug)]
pub enum HcMatrix<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
}

impl<'a> HcMatrix<'a> {
    fn len(self) -> usize {
        match self {
            Self::F32(weights) => weights.len(),
            Self::Bf16(weights) => weights.len(),
        }
    }

    fn split_at(self, offset: usize) -> (Self, Self) {
        match self {
            Self::F32(weights) => {
                let (down, inject) = weights.split_at(offset);
                (Self::F32(down), Self::F32(inject))
            }
            Self::Bf16(weights) => {
                let (down, inject) = weights.split_at(offset);
                (Self::Bf16(down), Self::Bf16(inject))
            }
        }
    }

    fn project(self, input: &[f32], rounded: &mut [f32], output: &mut [f32]) {
        match self {
            Self::F32(weights) => {
                for (row, dst) in weights.chunks_exact(input.len()).zip(output) {
                    let sum = row
                        .iter()
                        .zip(input)
                        .map(|(&w, &x)| f64::from(w * x))
                        .sum::<f64>();
                    *dst = sum as f32;
                }
            }
            Self::Bf16(weights) => {
                for (dst, &x) in rounded.iter_mut().zip(input) {
                    *dst = round_to_bf16(x);
                }
                for (row, dst) in weights.chunks_exact(input.len()).zip(output) {
                    let sum = row
                        .iter()
                        .zip(rounded.iter())
                        .map(|(&w, &x)| f64::from(bf16_to_f32(w) * x))
                        .sum::<f64>();
                    *dst = sum as f32;
                }
            }
        }
    }
}

/// Weights shared by a layer mixer and an output head.
#[derive(Clone, Copy, Debug)]
pub struct HcWeights<'a> {
    /// Folded per-stream RMSNorm gamma, contiguous GGUF [width, streams].
    pub norm: &'a [f32],
    /// GGUF [width * streams, rank].
    pub down: HcMatrix<'a>,
    /// GGUF [rank, width * streams].
    pub up: HcMatrix<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcShape {
    width: usize,
    streams: usize,
    rank: usize,
    stack: usize,
}

/// Reuse one workspace for sequential operations of the same geometry.
pub struct HcScratch {
    shape: HcShape,
    normalized: Vec<f32>,
    down_and_inject: Vec<f32>,
    gate: Vec<f32>,
    rounded: Vec<f32>,
}

impl HcScratch {
    pub fn new(shape: HcShape) -> Self {
        Self {
            shape,
            normalized: vec![0.0; shape.stack],
            down_and_inject: vec![0.0; shape.rank + shape.streams],
            gate: vec![0.0; shape.stack],
            rounded: vec![0.0; shape.stack.max(shape.rank)],
        }
    }
}

impl HcShape {
    /// Construct from embedding width, hyper-connection count and low rank.
    /// All three dimensions must be positive.
    pub fn new(width: usize, streams: usize, rank: usize) -> Self {
        assert!(width > 0 && streams > 0 && rank > 0, "empty HC geometry");
        let stack = width.checked_mul(streams).expect("HC stack size overflow");
        let merged_rows = rank.checked_add(streams).expect("HC row count overflow");
        stack
            .checked_mul(merged_rows)
            .expect("HC matrix size overflow");
        Self {
            width,
            streams,
            rank,
            stack,
        }
    }

    pub fn stack_len(self) -> usize {
        self.stack
    }

    /// View GGUF [width * streams, rank + streams] as down then injection.
    /// The result borrows the original rows without copying or transposing.
    pub fn split_down_inject(self, merged: HcMatrix<'_>) -> (HcMatrix<'_>, HcMatrix<'_>) {
        assert_eq!(merged.len(), self.stack * (self.rank + self.streams));
        merged.split_at(self.stack * self.rank)
    }

    /// Initialize the stream-major residual by repeating the embedding.
    pub fn expand(self, embedding: &[f32], residual: &mut [f32]) {
        assert_eq!(embedding.len(), self.width);
        assert_eq!(residual.len(), self.stack);
        for stream in residual.chunks_exact_mut(self.width) {
            stream.copy_from_slice(embedding);
        }
    }

    /// Read the residual before attention or FFN. The returned injection
    /// logits have already been divided by the stream count. Pass them as-is
    /// to combine after evaluating the block on mixed.
    pub fn mix(
        self,
        residual: &[f32],
        weights: HcWeights<'_>,
        inject_weight: HcMatrix<'_>,
        eps: f32,
        scratch: &mut HcScratch,
        mixed: &mut [f32],
        inject: &mut [f32],
    ) {
        assert_eq!(inject_weight.len(), self.stack * self.streams);
        self.check_weights(weights);
        self.read(
            residual,
            weights.norm,
            eps,
            scratch,
            mixed,
            Some((HcDownLayout::Separate, inject)),
            |op, x, y, rounded| {
                let matrix = match op {
                    HcProjection::Down => weights.down,
                    HcProjection::Inject => inject_weight,
                    HcProjection::Up => weights.up,
                    HcProjection::DownInject => unreachable!(),
                };
                matrix.project(x, rounded, y);
                Ok::<_, Infallible>(())
            },
        )
        .unwrap();
    }

    /// Read one token using the caller's packed-matrix engine.
    ///
    /// The callback receives the normalized F32 stack for Down, Inject, or
    /// DownInject and the scaled, SiLU-activated bottleneck for Up. It must
    /// fill the entire F32 output slice with the raw matvec result before
    /// returning. For Merged the first call is DownInject; for Separate the
    /// calls are Down then Inject. Up follows in either layout.
    ///
    /// The returned injection logits have already been divided by the
    /// stream count and can be passed directly to combine.
    pub fn mix_with<E>(
        self,
        residual: &[f32],
        norm: &[f32],
        eps: f32,
        layout: HcDownLayout,
        scratch: &mut HcScratch,
        mixed: &mut [f32],
        inject: &mut [f32],
        mut matvec: impl FnMut(HcProjection, &[f32], &mut [f32]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.read(
            residual,
            norm,
            eps,
            scratch,
            mixed,
            Some((layout, inject)),
            |op, x, y, _| matvec(op, x, y),
        )
    }

    /// Write a block's output back into the original, unnormalized residual.
    pub fn combine(self, residual: &mut [f32], block_out: &[f32], inject: &[f32]) {
        assert_eq!(residual.len(), self.stack);
        assert_eq!(block_out.len(), self.width);
        assert_eq!(inject.len(), self.streams);
        for (stream, &logit) in residual.chunks_exact_mut(self.width).zip(inject) {
            let weight = 2.0 * sigmoid(logit);
            for (dst, &value) in stream.iter_mut().zip(block_out) {
                *dst += value * weight;
            }
        }
    }

    /// Final learned collapse for the trunk or MTP head. The result goes
    /// straight to the vocabulary projection.
    pub fn collapse(
        self,
        residual: &[f32],
        weights: HcWeights<'_>,
        eps: f32,
        scratch: &mut HcScratch,
        output: &mut [f32],
    ) {
        self.check_weights(weights);
        self.read(
            residual,
            weights.norm,
            eps,
            scratch,
            output,
            None,
            |op, x, y, rounded| {
                let matrix = match op {
                    HcProjection::Down => weights.down,
                    HcProjection::Up => weights.up,
                    _ => unreachable!(),
                };
                matrix.project(x, rounded, y);
                Ok::<_, Infallible>(())
            },
        )
        .unwrap();
    }

    /// Final collapse using the caller's packed-matrix engine. The callback
    /// receives Down then Up. Output feeds the vocabulary projection.
    pub fn collapse_with<E>(
        self,
        residual: &[f32],
        norm: &[f32],
        eps: f32,
        scratch: &mut HcScratch,
        output: &mut [f32],
        mut matvec: impl FnMut(HcProjection, &[f32], &mut [f32]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.read(residual, norm, eps, scratch, output, None, |op, x, y, _| {
            matvec(op, x, y)
        })
    }

    fn inv_streams(self) -> f32 {
        1.0 / self.streams as f32
    }

    fn check_weights(self, weights: HcWeights<'_>) {
        assert_eq!(weights.down.len(), self.stack * self.rank);
        assert_eq!(weights.up.len(), self.rank * self.stack);
    }

    fn read<E>(
        self,
        residual: &[f32],
        norm: &[f32],
        eps: f32,
        scratch: &mut HcScratch,
        mixed: &mut [f32],
        injection: Option<(HcDownLayout, &mut [f32])>,
        mut project: impl FnMut(HcProjection, &[f32], &mut [f32], &mut [f32]) -> Result<(), E>,
    ) -> Result<(), E> {
        assert_eq!(scratch.shape, self);
        assert_eq!(residual.len(), self.stack);
        assert_eq!(mixed.len(), self.width);
        assert_eq!(norm.len(), self.stack);
        assert!(eps.is_finite() && eps >= 0.0, "invalid HC RMS epsilon");
        if let Some((_, inject)) = &injection {
            assert_eq!(inject.len(), self.streams);
        }

        for ((input, gamma), normalized) in residual
            .chunks_exact(self.width)
            .zip(norm.chunks_exact(self.width))
            .zip(scratch.normalized.chunks_exact_mut(self.width))
        {
            let sum = input.iter().map(|&x| f64::from(x * x)).sum::<f64>();
            let mean = (sum / self.width as f64) as f32;
            let scale = 1.0 / (mean + eps).sqrt();
            for ((dst, &x), &w) in normalized.iter_mut().zip(input).zip(gamma) {
                *dst = (x * scale) * w;
            }
        }

        let normalized = &scratch.normalized;
        let rounded = &mut scratch.rounded;
        if matches!(&injection, Some((HcDownLayout::Merged, _))) {
            project(
                HcProjection::DownInject,
                normalized,
                &mut scratch.down_and_inject,
                rounded,
            )?;
        } else {
            let (low, logits) = scratch.down_and_inject.split_at_mut(self.rank);
            project(HcProjection::Down, normalized, low, rounded)?;
            if injection.is_some() {
                project(HcProjection::Inject, normalized, logits, rounded)?;
            }
        }

        let (low, logits) = scratch.down_and_inject.split_at_mut(self.rank);
        let inv_streams = self.inv_streams();
        for value in low.iter_mut() {
            let x = *value * inv_streams;
            *value = x / (1.0 + (-x).exp());
        }
        project(HcProjection::Up, low, &mut scratch.gate, rounded)?;

        if let Some((_, inject)) = injection {
            for (dst, &logit) in inject.iter_mut().zip(logits.iter()) {
                *dst = logit * inv_streams;
            }
        }

        let mut streams = scratch
            .normalized
            .chunks_exact(self.width)
            .zip(scratch.gate.chunks_exact(self.width));
        let (first, first_gate) = streams.next().expect("HC shape has a stream");
        for ((dst, &x), &logit) in mixed.iter_mut().zip(first).zip(first_gate) {
            *dst = x * sigmoid(logit);
        }
        for (stream, gate) in streams {
            for ((dst, &x), &logit) in mixed.iter_mut().zip(stream).zip(gate) {
                *dst += x * sigmoid(logit);
            }
        }
        for dst in mixed {
            *dst *= inv_streams;
        }
        Ok(())
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn round_to_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    if x.is_nan() {
        return f32::from_bits((bits & 0xffff_0000) | 0x0040_0000);
    }
    let tie = (bits >> 16) & 1;
    f32::from_bits(bits.wrapping_add(0x7fff + tie) & 0xffff_0000)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;
    const RESIDUAL: [f32; 6] = [3.0, -1.0, 0.5, 2.0, 8.0, -4.0];
    const NORM: [f32; 6] = [1.25, 0.75, -0.5, 2.0, 0.25, -1.5];
    const DOWN: [f32; 12] = [
        0.25, -0.5, 0.75, 1.0, -0.125, 0.5, -0.75, 0.125, 0.5, 0.25, 1.0, -0.25,
    ];
    const UP: [f32; 12] = [
        0.25, -1.0, -0.5, 1.25, 0.75, 0.25, 0.5, -0.25, -1.5, 0.125, 1.5, 0.75,
    ];
    fn weights<'a>(down: HcMatrix<'a>, up: HcMatrix<'a>) -> HcWeights<'a> {
        HcWeights {
            norm: &NORM,
            down,
            up,
        }
    }

    const INJECT: [f32; 18] = [
        -1.0, 0.25, 0.5, -0.5, 0.125, 0.5, -0.75, 0.125, 0.5, 0.25, 1.0, -0.25, 0.25, -0.5, 0.75,
        1.0, -0.125, 0.5,
    ];

    fn near(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
            assert!((got - want).abs() < 2e-6, "index {i}: {got} != {want}");
        }
    }

    #[test]
    fn expand_and_zero_logit_combine() {
        let shape = HcShape::new(2, 3, 2);
        let mut residual = [f32::NAN; 6];
        assert_eq!(shape.stack_len(), residual.len());
        shape.expand(&[3.0, -4.0], &mut residual);
        assert_eq!(residual, [3.0, -4.0, 3.0, -4.0, 3.0, -4.0]);
        shape.combine(&mut residual, &[1.0, 2.0], &[0.0; 3]);
        assert_eq!(residual, [4.0, -2.0, 4.0, -2.0, 4.0, -2.0]);
    }

    #[test]
    fn asymmetric_layer_and_final_head_match_scalar_oracle() {
        // Independently evaluated in Python from the GGUF row layouts.
        let shape = HcShape::new(2, 3, 2);
        let mut scratch = HcScratch::new(shape);
        let mut residual = RESIDUAL;
        let mut mixed = [f32::NAN; 2];
        let mut inject = [f32::NAN; 3];
        let w = weights(HcMatrix::F32(&DOWN), HcMatrix::F32(&UP));
        shape.mix(
            &residual,
            w,
            HcMatrix::F32(&INJECT),
            EPS,
            &mut scratch,
            &mut mixed,
            &mut inject,
        );
        near(&mixed, &[0.30743515, 0.7774114]);
        near(&inject, &[-0.90158874, -0.20680422, 1.2123759]);
        shape.combine(&mut residual, &[2.0, -1.5], &inject);
        near(
            &residual,
            &[
                4.1548963, -1.8661723, 2.2939296, 0.6545527, 11.082876, -6.312157,
            ],
        );
        shape.collapse(&residual, w, EPS, &mut scratch, &mut mixed);
        near(&mixed, &[0.21908414, 0.28173608]);
    }

    #[test]
    fn bf16_matmuls_round_activations_without_rounding_the_residual() {
        let shape = HcShape::new(2, 3, 2);
        let mut scratch = HcScratch::new(shape);
        let mut residual = RESIDUAL;
        let mut mixed = [f32::NAN; 2];
        let mut inject = [f32::NAN; 3];
        let encode = |x: f32| (x.to_bits() >> 16) as u16;
        let down = DOWN.map(encode);
        let up = UP.map(encode);
        let wi = INJECT.map(encode);
        let w = weights(HcMatrix::Bf16(&down), HcMatrix::Bf16(&up));
        shape.mix(
            &residual,
            w,
            HcMatrix::Bf16(&wi),
            EPS,
            &mut scratch,
            &mut mixed,
            &mut inject,
        );
        near(&mixed, &[0.3074374, 0.77802867]);
        near(&inject, &[-0.9034831, -0.20703125, 1.214681]);
        shape.combine(&mut residual, &[2.0, -1.5], &inject);
        shape.collapse(&residual, w, EPS, &mut scratch, &mut mixed);
        near(&mixed, &[0.21916692, 0.28161925]);

        assert_eq!(
            round_to_bf16(f32::from_bits(0x3f80_8000)).to_bits(),
            0x3f80_0000
        );
        assert_eq!(
            round_to_bf16(f32::from_bits(0xbf81_8000)).to_bits(),
            0xbf82_0000
        );
    }

    #[test]
    fn callback_dispatches_packed_rows_and_preserves_matvec_errors() {
        use HcProjection::{Down, DownInject, Inject, Up};
        let shape = HcShape::new(2, 3, 2);
        let mut scratch = HcScratch::new(shape);
        let merged = [DOWN.as_slice(), INJECT.as_slice()].concat();
        let mut calls = Vec::new();
        let mut mock_matvec = |op, x: &[f32], y: &mut [f32]| {
            calls.push(op);
            let (matrix, cols, rows) = match op {
                Down => (DOWN.as_slice(), 6, 2),
                Inject => (INJECT.as_slice(), 6, 3),
                DownInject => (merged.as_slice(), 6, 5),
                Up => (UP.as_slice(), 2, 6),
            };
            assert_eq!(x.len(), cols);
            assert_eq!(y.len(), rows);
            for (row, dst) in matrix.chunks_exact(cols).zip(y) {
                *dst = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }
            Ok::<_, &'static str>(())
        };

        let mut mixed = [0.0; 2];
        let mut inject = [0.0; 3];
        for layout in [HcDownLayout::Merged, HcDownLayout::Separate] {
            shape
                .mix_with(
                    &RESIDUAL,
                    &NORM,
                    EPS,
                    layout,
                    &mut scratch,
                    &mut mixed,
                    &mut inject,
                    &mut mock_matvec,
                )
                .unwrap();
            near(&mixed, &[0.30743515, 0.7774114]);
            near(&inject, &[-0.90158874, -0.20680422, 1.2123759]);
        }
        shape
            .collapse_with(&RESIDUAL, &NORM, EPS, &mut scratch, &mut mixed, mock_matvec)
            .unwrap();
        near(&mixed, &[0.30743515, 0.7774114]);
        assert_eq!(calls, [DownInject, Up, Down, Inject, Up, Down, Up]);

        let failure = shape.mix_with(
            &RESIDUAL,
            &NORM,
            EPS,
            HcDownLayout::Merged,
            &mut scratch,
            &mut mixed,
            &mut inject,
            |op, _, _| {
                assert_eq!(op, DownInject);
                Err("matvec failed")
            },
        );
        assert_eq!(failure, Err("matvec failed"));
        near(&mixed, &[0.30743515, 0.7774114]);
        near(&inject, &[-0.90158874, -0.20680422, 1.2123759]);
    }

    #[test]
    fn merged_rows_match_separate_weights_without_copying() {
        let shape = HcShape::new(2, 3, 2);
        let merged = [DOWN.as_slice(), INJECT.as_slice()].concat();
        let (down, inject) = shape.split_down_inject(HcMatrix::F32(&merged));
        let HcMatrix::F32(down_rows) = down else {
            unreachable!()
        };
        let HcMatrix::F32(inject_rows) = inject else {
            unreachable!()
        };
        assert_eq!(down_rows, DOWN);
        assert_eq!(inject_rows, INJECT);
        assert_eq!(down_rows.as_ptr(), merged.as_ptr());
        assert_eq!(inject_rows.as_ptr(), merged[DOWN.len()..].as_ptr());

        let mut scratch = HcScratch::new(shape);
        let mut mixed = [0.0; 2];
        let mut logits = [0.0; 3];
        shape.mix(
            &RESIDUAL,
            weights(down, HcMatrix::F32(&UP)),
            inject,
            EPS,
            &mut scratch,
            &mut mixed,
            &mut logits,
        );
        let mut separate_mixed = [f32::NAN; 2];
        let mut separate_logits = [f32::NAN; 3];
        shape.mix(
            &RESIDUAL,
            weights(HcMatrix::F32(&DOWN), HcMatrix::F32(&UP)),
            HcMatrix::F32(&INJECT),
            EPS,
            &mut scratch,
            &mut separate_mixed,
            &mut separate_logits,
        );
        assert_eq!(mixed, separate_mixed);
        assert_eq!(logits, separate_logits);
    }
}
