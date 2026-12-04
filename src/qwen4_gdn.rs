//! Reference gated-delta recurrence for Qwen4's linear-attention blocks.

pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let exp = x.exp();
        exp / (1.0 + exp)
    }
}

pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn l2_normalize(row: &mut [f32], epsilon: f32) {
    let square_sum = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    let inverse = (square_sum + f64::from(epsilon)).sqrt().recip() as f32;
    row.iter_mut().for_each(|x| *x *= inverse);
}

pub(crate) struct GdnWeights<'a> {
    pub conv: &'a [f32],
    pub dt: &'a [f32],
    /// GGUF stores the negative exponential of the checkpoint's A_log.
    pub a: &'a [f32],
    pub norm: &'a [f32],
    pub epsilon: f32,
}

pub(crate) struct GdnState {
    key_heads: usize,
    value_heads: usize,
    width: usize,
    taps: usize,
    history: Vec<f32>,
    recurrent: Vec<f32>,
}

impl GdnState {
    pub fn new(key_heads: usize, value_heads: usize, width: usize, taps: usize) -> Self {
        assert!(key_heads > 0 && value_heads % key_heads == 0 && width > 0 && taps > 0);
        let channels = (2 * key_heads + value_heads) * width;
        Self {
            key_heads, value_heads, width, taps,
            history: vec![0.0; channels * (taps - 1)],
            recurrent: vec![0.0; value_heads * width * width],
        }
    }

    pub fn step(
        &mut self,
        qkv: &[f32],
        z: &[f32],
        beta: &[f32],
        alpha: &[f32],
        weights: &GdnWeights<'_>,
    ) -> Result<Vec<f32>, String> {
        let width = self.width;
        let q_width = self.key_heads * width;
        let value_width = self.value_heads * width;
        let channels = 2 * q_width + value_width;
        if qkv.len() != channels || z.len() != value_width
            || beta.len() != self.value_heads || alpha.len() != self.value_heads
            || weights.conv.len() != channels * self.taps
            || weights.dt.len() != self.value_heads || weights.a.len() != self.value_heads
            || weights.norm.len() != width
        {
            return Err("Qwen4 GDN projection shape mismatch".into());
        }
        let mut conv = Vec::with_capacity(channels);
        for (i, (&current, filter)) in qkv.iter().zip(weights.conv.chunks_exact(self.taps)).enumerate() {
            let past = &mut self.history[i * (self.taps - 1)..(i + 1) * (self.taps - 1)];
            let result = past.iter().zip(filter).fold(0.0, |sum, (&x, &w)| sum + x * w);
            conv.push(silu(result + current * filter[self.taps - 1]));
            if !past.is_empty() {
                past.rotate_left(1);
                past[self.taps - 2] = current;
            }
        }
        for row in conv[..2 * q_width].chunks_exact_mut(width) {
            l2_normalize(row, weights.epsilon);
        }
        let output_scale = (width as f32).sqrt().recip();
        let (qk, values) = conv.split_at(2 * q_width);
        let (queries, keys) = qk.split_at(q_width);
        let mut output = vec![0.0; value_width];
        for (head, matrix) in self.recurrent.chunks_exact_mut(width * width).enumerate() {
            // The converter reorders value heads to match ggml's repeated Q/K heads.
            let source = head % self.key_heads;
            let q = &queries[source * width..(source + 1) * width];
            let k = &keys[source * width..(source + 1) * width];
            let out = &mut output[head * width..(head + 1) * width];
            let v = &values[head * width..(head + 1) * width];
            let decay = (weights.a[head] * softplus(alpha[head] + weights.dt[head])).exp();
            let strength = sigmoid(beta[head]);
            for (value_lane, state) in matrix.chunks_exact_mut(width).enumerate() {
                let mut predicted = 0.0;
                for (s, &key) in state.iter_mut().zip(k) {
                    *s *= decay;
                    predicted += *s * key;
                }
                let delta = strength * (v[value_lane] - predicted);
                let mut read = 0.0;
                for ((s, &key), &query) in state.iter_mut().zip(k).zip(q) {
                    *s += delta * key;
                    read += *s * query;
                }
                out[value_lane] = read * output_scale;
            }
            let mean_square = (out.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / width as f64) as f32;
            let inv = (mean_square + weights.epsilon).sqrt().recip();
            for (lane, y) in out.iter_mut().enumerate() {
                *y = (*y * inv) * weights.norm[lane] * sigmoid(z[head * width + lane]); // Qwen4: sigmoid gate (llama.cpp build_norm_gated)
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrent_history_and_conv_taps_survive_token_boundaries() {
        let mut state = GdnState::new(1, 1, 1, 2);
        let weights = GdnWeights { conv: &[0.0, 1.0, 0.0, 1.0, 1.0, 0.0], dt: &[0.0], a: &[-1.0], norm: &[1.0], epsilon: 1e-6 };
        let run = |s: &mut GdnState| s.step(&[1.0, 1.0, 2.0], &[1.0], &[0.0], &[0.0], &weights).unwrap()[0];
        assert_eq!(run(&mut state), 0.0);
        assert!((run(&mut state) - silu(1.0)).abs() < 1e-5);
        assert_eq!(run(&mut GdnState::new(1, 1, 1, 2)), 0.0);
    }
}
