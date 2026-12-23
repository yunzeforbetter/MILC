//! Shared, stream-exact kernels for the three pixel probability models.
use super::squash;

// Evaluate independent activations together, preserving the scalar polynomial,
// rounding boundaries and division. Do not use approximate reciprocals or FMA.
#[inline]
pub(super) fn squash4(values: [f32; 4]) -> [f32; 4] {
    #[cfg(not(target_arch = "x86_64"))]
    {
        values.map(squash)
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let mut values = values;
        // SAFETY: SSE2 is baseline on x86-64. Both unaligned operations
        // access exactly the four initialized, exclusively owned floats.
        unsafe {
            let v = _mm_loadu_ps(values.as_ptr());
            let splat = |x| _mm_set1_ps(x);
            let sign = splat(-0.);
            let x = _mm_xor_ps(sign, _mm_min_ps(splat(20.), _mm_max_ps(splat(-20.), v)));
            let scaled = _mm_mul_ps(x, splat(std::f32::consts::LOG2_E));
            let offset = _mm_or_ps(_mm_and_ps(sign, scaled), splat(super::ROUND_OFFSET));
            let exponent = _mm_cvttps_epi32(_mm_add_ps(scaled, offset));
            let k = _mm_cvtepi32_ps(exponent);
            let r = _mm_sub_ps(
                _mm_sub_ps(x, _mm_mul_ps(k, splat(super::LN2_HI))),
                _mm_mul_ps(k, splat(super::LN2_LO)),
            );
            let mut p = splat(1. / 720.);
            for c in super::EXP_COEFS {
                p = _mm_add_ps(splat(c), _mm_mul_ps(r, p));
            }
            let scale = _mm_slli_epi32::<23>(_mm_add_epi32(exponent, _mm_set1_epi32(127)));
            let exp = _mm_mul_ps(p, _mm_castsi128_ps(scale));
            _mm_storeu_ps(
                values.as_mut_ptr(),
                _mm_div_ps(splat(1.), _mm_add_ps(splat(1.), exp)),
            );
        }
        values
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Interval<T> {
    parent: usize,
    pub(super) bounds: [T; 3],
}

impl<T: Copy> Interval<T> {
    #[inline]
    pub(super) fn reset(&mut self) {
        self.parent = 0;
    }

    // Only direct children inherit endpoints. A confident base prediction
    // may skip any number of splits, including the root of a new symbol.
    #[inline]
    pub(super) fn split(self, cur: usize, start: i32, half: i32, mass: impl Fn(i32) -> T) -> Self {
        let (lo, hi) = if self.parent != 0 && self.parent == cur >> 1 {
            let child = cur & 1;
            (self.bounds[child], self.bounds[child + 1])
        } else {
            (mass(start), mass(start + 2 * half))
        };
        Self {
            parent: cur,
            bounds: [lo, mass(start + half), hi],
        }
    }
}

impl Interval<u32> {
    // The caller keeps the same histogram for all eight decisions. A new
    // root (cur == 1) never matches a stored parent. Optional predictors
    // which can miss the root must reset at the start of the symbol.
    #[inline]
    pub(super) fn counts(
        &mut self,
        bit: usize,
        cur: usize,
        mass: impl Fn(usize) -> u32,
    ) -> (u32, u32) {
        let start = ((cur << (8 - bit)) - 256) as i32;
        *self = self.split(cur, start, 128 >> bit, |n| mass(n as usize));
        let [a, b, c] = self.bounds;
        (b - a, c - b)
    }
}

// Four independently gated rows use the same input. Keep every dot product
// left-to-right, including the final eight-term residual. Reassociation or
// fused multiply-add would change the arithmetic coder's probability.
#[derive(Clone, Default)]
pub(super) struct Layer {
    rows: [usize; 4],
    output: usize,
    probability: [f32; 4],
    z: [f32; 8],
    prediction: f32,
}

impl Layer {
    #[inline]
    pub(super) fn predict<const N: usize>(
        &mut self,
        hidden: &[[f32; N]],
        rows: [usize; 4],
        input: &[f32; N],
        prior: f32,
        limit: f32,
    ) {
        self.rows = rows;
        let [a, b, c, d] = rows.map(|i| &hidden[i]);
        let mut delta = [0.0; 4];
        for j in 0..N {
            let x = input[j];
            delta[0] += a[j] * x;
            delta[1] += b[j] * x;
            delta[2] += c[j] * x;
            delta[3] += d[j] * x;
        }
        self.probability = squash4(delta.map(|v| prior + v));
        self.z[..4].copy_from_slice(&delta.map(|v| v.clamp(-limit, limit)));
    }

    #[inline]
    pub(super) fn fuse(
        &mut self,
        output: &[[f32; 8]],
        row: usize,
        prior: f32,
        extra: [f32; 4],
    ) -> u32 {
        self.output = row;
        self.z[4..].copy_from_slice(&extra);
        let mut score = prior;
        for (i, &w) in output[row].iter().enumerate() {
            score += self.z[i] * (w + if i < 4 { 0.25 } else { 0.0 });
        }
        self.prediction = squash(score);
        ((self.prediction * 65536.0) as u32).clamp(1, 65535)
    }

    #[inline]
    pub(super) fn update<const N: usize>(
        &self,
        bit: u32,
        input: &[f32; N],
        hidden: &mut [[f32; N]],
        output: &mut [[f32; 8]],
        rate: f32,
        limit: f32,
    ) {
        for i in 0..4 {
            let step = (bit as f32 - self.probability[i]) * rate;
            adapt(&mut hidden[self.rows[i]], input, step, limit);
        }
        adapt(
            &mut output[self.output],
            &self.z,
            (bit as f32 - self.prediction) * 0.002,
            4.0,
        );
    }
}

#[inline]
pub(super) fn adapt<const N: usize>(
    weights: &mut [f32; N],
    input: &[f32; N],
    step: f32,
    limit: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if N % 4 == 0 {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline on x86-64. Each chunk spans exactly
        // four floats. Keep the sum as operand two to preserve signed zero.
        unsafe {
            let lo = _mm_set1_ps(-limit);
            let hi = _mm_set1_ps(limit);
            let rate = _mm_set1_ps(step);
            for (w, x) in weights.chunks_exact_mut(4).zip(input.chunks_exact(4)) {
                let delta = _mm_mul_ps(_mm_loadu_ps(x.as_ptr()), rate);
                let sum = _mm_add_ps(_mm_loadu_ps(w.as_ptr()), delta);
                _mm_storeu_ps(w.as_mut_ptr(), _mm_min_ps(hi, _mm_max_ps(lo, sum)));
            }
        }
        return;
    }
    for (w, &x) in weights.iter_mut().zip(input) {
        *w = (*w + x * step).clamp(-limit, limit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_activations_match_scalar_bits() {
        let check = |values: [f32; 4]| {
            assert_eq!(
                squash4(values).map(f32::to_bits),
                values.map(squash).map(f32::to_bits)
            );
        };
        check([0., -0., f32::MIN, f32::MAX]);
        check([f32::NEG_INFINITY, f32::INFINITY, -20., 20.]);
        for k in 0..=30 {
            let halfway = (k as f32 + 0.5) * std::f32::consts::LN_2;
            for bits in halfway.to_bits() - 16..=halfway.to_bits() + 16 {
                let x = f32::from_bits(bits);
                let y = f32::from_bits(bits + 1);
                check([x, -x, y, -y]);
            }
        }
        for i in -32768..32768 {
            let x = i as f32 / 1024.;
            check([x, -x, x * 0.15, x * 0.03125]);
        }
    }

    #[test]
    fn four_neurons_keep_the_scalar_accumulation_order() {
        fn check<const N: usize>(limit: f32, bound: f32, rate: f32) {
            let mut layer = Layer::default();
            let mut hidden = [[0.0; N]; 8];
            let mut output = [[0.0; 8]; 2];
            let mut expected = hidden;
            let mut head = output;
            for step in 0..512 {
                let prior = (step % 15) as f32 - 7.;
                let input: [f32; N] = std::array::from_fn(|i| {
                    let r = super::super::mix((step * N + i) as u32);
                    (r & 65535) as f32 / 8192. - 4.
                });
                let rows = std::array::from_fn(|i| 2 * i + ((step >> i) & 1));
                let row = step % 2;
                let bit = (step % 3 != 0) as u32;
                let mut z = [0.; 8];
                for (i, r) in rows.into_iter().enumerate() {
                    let mut d = 0.0;
                    for j in 0..N {
                        d += input[j] * expected[r][j];
                    }
                    z[i] = d.clamp(-limit, limit);
                    let delta = (bit as f32 - squash(prior + d)) * rate;
                    for j in 0..N {
                        expected[r][j] = (expected[r][j] + input[j] * delta).clamp(-bound, bound);
                    }
                }
                let extra = [1., prior * 0.35, input[0], input[1]];
                z[4..].copy_from_slice(&extra);
                let mut s = prior;
                for j in 0..8 {
                    s += z[j] * (head[row][j] + if j < 4 { 0.25 } else { 0. });
                }
                let p = squash(s);
                for j in 0..8 {
                    head[row][j] =
                        (head[row][j] + z[j] * ((bit as f32 - p) * 0.002)).clamp(-4., 4.);
                }
                layer.predict(&hidden, rows, &input, prior, limit);
                assert_eq!(
                    layer.fuse(&output, row, prior, extra),
                    ((p * 65536.) as u32).clamp(1, 65535)
                );
                layer.update(bit, &input, &mut hidden, &mut output, rate, bound);
                assert_eq!(hidden, expected);
                assert_eq!(output, head);
            }
        }
        check::<32>(6., 8., 0.005);
        check::<36>(8., 12., 0.004);
    }

    #[test]
    fn reuse_only_direct_children_even_after_skips_and_symbol_changes() {
        use std::cell::Cell;
        let mut cache = Interval::default();
        for rank in 0..256 {
            for skip in 0..256 {
                cache.reset();
                let mut cur = 1;
                let mut previous = None;
                for bit in 0..8 {
                    let half = 128 >> bit;
                    if skip & (1 << bit) == 0 {
                        let start = (cur as i32 * 2 * half) - 256;
                        let calls = Cell::new(0);
                        cache = cache.split(cur, start, half, |v| {
                            calls.set(calls.get() + 1);
                            v + rank
                        });
                        assert_eq!(calls.get(), if previous == Some(cur >> 1) { 1 } else { 3 });
                        assert_eq!(
                            cache.bounds,
                            [start, start + half, start + 2 * half].map(|v| v + rank)
                        );
                        previous = Some(cur);
                    }
                    cur = cur * 2 + usize::from(rank & half != 0);
                }
            }
        }
    }
}
