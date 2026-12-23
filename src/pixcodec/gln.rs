//! Gaussian and Bernoulli gated linear networks for folded residuals.
//! Adapted from DeepMind's GLN implementations (Copyright 2020 DeepMind
//! Technologies Limited, Apache-2.0). See THIRD-PARTY.md and LICENSE.
//! MILC changes: tied input variances, causal gates, residual logits, bounded local SGD in Rust,
//! deterministic activation and no external parameters or runtime.
use super::{
    ilog2,
    probability::{adapt, Interval, Layer},
    restore,
};

const WIDTH: usize = 36;
const UNITS: usize = 4;
const GROUPS: usize = 32;
const ROWS: usize = GROUPS * UNITS * 16;
type Input = [f32; WIDTH];

// Each local neuron mixes equal-variance Gaussian experts with weights
// constrained to sum to one. The implicit anchor has the remaining weight.
// A normalized gradient step fits the conditional mean. Estimate spread
// separately with a capped innovation so one edge cannot dominate a row.
const DIMS: usize = 20;
#[derive(Clone)]
struct Gaussian {
    weights: [f32; DIMS],
    variance: f32,
}

impl Gaussian {
    fn mean(&self, anchor: i32, input: &[f32; DIMS]) -> f32 {
        let mut value = anchor as f32;
        for (w, x) in self.weights.iter().zip(input) {
            value += w * x;
        }
        value.clamp(0.0, 255.0)
    }

    fn learn(&mut self, input: &[f32; DIMS], step: f32, error: f32) {
        let energy = (error * error).min(16.0 * self.variance + 4.0);
        self.variance = (self.variance + 0.012 * (energy - self.variance)).clamp(0.125, 16384.0);
        let step = step * error;
        adapt(&mut self.weights, input, step, 3.0);
    }
}

#[derive(Clone)]
struct Continuous {
    models: Vec<Gaussian>,
    input: [f32; DIMS],
    step: f32,
    row: [usize; UNITS],
    mean: [f32; UNITS],
    width: [f32; UNITS],
    interval: Interval<[f32; UNITS]>,
}

impl Continuous {
    fn new() -> Self {
        Self {
            models: vec![
                Gaussian {
                    weights: [0.0; DIMS],
                    variance: 9.0
                };
                4 * UNITS * 16
            ],
            input: [0.0; DIMS],
            step: 0.0,
            row: [0; UNITS],
            mean: [0.0; UNITS],
            width: [1.0; UNITS],
            interval: Interval::default(),
        }
    }

    fn prepare(&mut self, anchor: i32, channel: usize, gates: [usize; UNITS], raw: [i32; DIMS]) {
        self.interval.reset();
        self.input = raw.map(|v| v as f32);
        let mut norm = 16.0;
        for x in self.input {
            norm += x * x;
        }
        self.step = 0.12 / norm;
        for (i, gate) in gates.into_iter().enumerate() {
            self.row[i] = (channel * UNITS + i) * 16 + gate;
            let model = &self.models[self.row[i]];
            self.mean[i] = model.mean(anchor, &self.input);
            self.width[i] = model.variance.sqrt();
        }
    }

    fn observe(&mut self, value: u8) {
        for i in 0..UNITS {
            self.models[self.row[i]].learn(&self.input, self.step, value as f32 - self.mean[i]);
        }
    }

    // Integrate a heavy-tailed density over the folded support. The first
    // n ranks form one interval, shifted at the two channel boundaries.
    #[inline]
    fn mass(&self, base: i32, n: i32) -> [f32; UNITS] {
        if n == 0 {
            return [0.0; UNITS];
        }
        let lo = (base - n / 2).clamp(0, 256 - n);
        std::array::from_fn(|i| {
            let cdf = |v: i32| {
                let x = v as f32 - 0.5 - self.mean[i];
                let a = x / (self.width[i] + x.abs());
                a * (2.0 - a.abs())
            };
            cdf(lo + n) - cdf(lo)
        })
    }

    #[inline]
    fn votes(
        &mut self,
        base: i32,
        cur: usize,
        start: i32,
        half: i32,
        st: &[f32; 4096],
    ) -> [f32; UNITS] {
        self.interval = self
            .interval
            .split(cur, start, half, |n| self.mass(base, n));
        let [a, b, c] = self.interval.bounds;
        std::array::from_fn(|i| {
            let prob = ((c[i] - b[i] + 0.00001) / (c[i] - a[i] + 0.00002)).clamp(0.0, 1.0);
            st[(prob * 4095.0) as usize] * 0.35
        })
    }
}

#[derive(Clone)]
pub(super) struct Network {
    continuous: Continuous,
    hidden: Vec<Input>,
    output: Vec<[f32; 8]>,
    context: [usize; UNITS],
    channel: usize,
    base: i32,
    centres: [i32; 16],
    x: Input,
    layer: Layer,
}

impl Network {
    pub(super) fn new() -> Self {
        Self {
            continuous: Continuous::new(),
            hidden: vec![[0.0; WIDTH]; ROWS],
            output: vec![[0.0; 8]; GROUPS * 2],
            context: [0; UNITS],
            channel: 0,
            base: 0,
            centres: [0; 16],
            x: [0.0; WIDTH],
            layer: Layer::default(),
        }
    }

    // Neighbours are expressed in the current green coordinate system for
    // chroma channels. Keep quarter-sample precision for weak colour edges.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        channel: usize,
        phase: usize,
        base: i32,
        green: i32,
        pairs: [(i32, i32); 12],
        other: [i32; 4],
        priors: [i32; 4],
        scales: [i32; 3],
    ) {
        self.channel = channel;
        self.base = base;
        let chroma = channel >= 2;
        let [(gw, l), (gn, n), _, _, ..] = pairs;
        let [a, b, c, d, e, f, h, i, j, m, ..] = pairs.map(|(g, v)| v - if chroma { g } else { 0 });
        let [u, v, w, t] = other;
        let [fit, joint, med, diagonal] = priors;
        self.centres = [
            4 * a,
            4 * b,
            4 * c,
            4 * d,
            4 * (a + b - c),
            4 * (2 * a - e),
            4 * (2 * b - f),
            2 * (a + d),
            2 * (a + b),
            2 * (a + b) + (d - c) + (a - e) + (b - f),
            4 * fit,
            4 * joint,
            4 * med,
            4 * diagonal,
            4 * l,
            4 * n,
        ];
        let horizontal = (a - e).abs() + (b - c).abs() + (d - b).abs() + (d - i).abs();
        let vertical = (a - c).abs() + (b - f).abs() + (c - j).abs() + (d - m).abs();
        let direction = if horizontal * 2 < vertical {
            0
        } else if vertical * 2 < horizontal {
            1
        } else if (a - d).abs() + (c - f).abs() < (a - h).abs() + (b - j).abs() {
            2
        } else {
            3
        };
        let [activity, cond, scale] = scales;
        let level = |s: i32| (s as usize / 2).min(3);
        let band = level((ilog2((horizontal + vertical) as u32) - 1).max(0));
        self.context = [
            phase * 4 + band,
            direction * 4 + band,
            level(cond) * 4 + level(activity),
            level(scale) * 4
                + usize::from(base == 0 || base == 255)
                + 2 * usize::from(green == base),
        ];
        let anchor = base;
        self.continuous.prepare(
            anchor,
            channel,
            self.context,
            [
                a - anchor,
                b - anchor,
                c - anchor,
                d - anchor,
                e - anchor,
                f - anchor,
                h - anchor,
                i - anchor,
                j - anchor,
                m - anchor,
                fit - anchor,
                joint - anchor,
                med - anchor,
                diagonal - anchor,
                u,
                v,
                w,
                t,
                gw,
                gn,
            ],
        );
        let soft = |x: i32| x as f32 / (x.abs() + 3) as f32;
        self.x[16..24].copy_from_slice(&[
            soft(u),
            soft(v),
            soft(u + v - w),
            soft(t),
            soft(-gw),
            soft(-gn),
            soft(2 * base - a - b),
            soft((a - c) - (b - d)),
        ]);
    }

    #[inline]
    pub(super) fn predict(
        &mut self,
        base_p: u32,
        detail: u32,
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
        evidence: [f32; 5],
    ) -> u32 {
        let start = ((cur << (8 - bit)) - 256) as i32;
        let half = 128 >> bit;
        // At the final split the two leaves can be on opposite sides of the
        // centre. For earlier splits compare radial distances to the split.
        if bit == 7 {
            let a = 4 * i32::from(restore(start as u32, self.base));
            let b = 4 * i32::from(restore(start as u32 + 1, self.base));
            for (x, &v) in self.x.iter_mut().zip(&self.centres) {
                let u = (a - v).abs();
                let w = (b - v).abs();
                *x = (u - w) as f32 / (1 + u.min(w) + (u - w).abs()) as f32;
            }
        } else {
            let radius = 2 * (start + half);
            for (x, &v) in self.x.iter_mut().zip(&self.centres) {
                let d = (v - 4 * self.base).abs() - radius;
                *x = d as f32 / (d.abs() + half + 2) as f32;
            }
        }
        let prior = st[(detail >> 4) as usize];
        let baseline = st[(base_p >> 4) as usize];
        self.x[32..].copy_from_slice(&self.continuous.votes(self.base, cur, start, half, st));
        self.x[24..32].copy_from_slice(&[
            1.0,
            prior * 0.35,
            baseline * 0.35,
            evidence[0],
            evidence[1],
            evidence[2],
            evidence[3],
            evidence[4],
        ]);
        let group = self.channel * 8 + bit;
        let rows = std::array::from_fn(|i| (group * UNITS + i) * 16 + self.context[i]);
        self.layer.predict(&self.hidden, rows, &self.x, prior, 8.0);
        self.layer.fuse(
            &self.output,
            group * 2 + usize::from(start != 0),
            prior,
            [1.0, prior * 0.4, (baseline - prior) * 0.5, evidence[4]],
        )
    }

    #[inline]
    pub(super) fn observe(&mut self, value: u8) {
        self.continuous.observe(value);
    }

    #[inline]
    pub(super) fn update(&mut self, bit: u32) {
        self.layer.update(
            bit,
            &self.x,
            &mut self.hidden,
            &mut self.output,
            0.004,
            12.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{mix, Model, ModelKind, CONTEXTS};

    #[test]
    fn cached_intervals_equal_direct_integration_even_when_bits_are_skipped() {
        let model = Model::<CONTEXTS>::new(ModelKind::Region);
        let mut net = Continuous::new();
        for base in [0, 1, 7, 64, 127, 128, 200, 254, 255] {
            for rank in 0..256 {
                for skip in [0, 0b01001010, 0b00011111] {
                    net.prepare(base, 0, [0, 1, 2, 3], [2; DIMS]);
                    net.mean = [0.0, 50.25, base as f32, 255.0];
                    net.width = [0.5, 12.0, 31.0, 84.0];
                    let mut cur = 1;
                    for bit in 0..8 {
                        let half = 128 >> bit;
                        let start = (cur as i32 * 2 * half) - 256;
                        if skip & (1 << bit) == 0 {
                            net.votes(base, cur, start, half, model.st);
                            for (j, n) in [start, start + half, start + 2 * half]
                                .into_iter()
                                .enumerate()
                            {
                                assert_eq!(net.interval.bounds[j], net.mass(base, n));
                            }
                        }
                        cur = cur * 2 + usize::from(rank & half != 0);
                    }
                }
            }
        }
    }

    // Freeze the online state transitions independently of the template
    // selector and PNG library. Capture probabilities before each update.
    #[test]
    fn stable_probability_sequence_with_extreme_values() {
        let model = Model::<CONTEXTS>::new(ModelKind::Region);
        let mut net = Network::new();
        let mut digest = crc32fast::Hasher::new();
        for i in 0..4096u32 {
            let x = mix(i + 1);
            let k = (i & 3) as usize;
            let base = [0, 255, 1, 128, 254, 42, 88, 200][(x & 7) as usize];
            let pairs = std::array::from_fn(|j| {
                let v = mix(x.wrapping_add(j as u32));
                (v as u8 as i32 - 128, (v >> 8) as u8 as i32)
            });
            net.prepare(
                k,
                (x >> 30) as usize,
                base,
                0,
                pairs,
                [510, -510, 0, 44],
                [1, 128, 255, 0],
                [10, 8, 7],
            );
            let mut cur = 1usize;
            for bit in 0..8 {
                let prior = [1, 65535, 32768, 4000][(bit + k) % 4];
                let p = net.predict(
                    32768,
                    prior,
                    bit,
                    cur,
                    model.st,
                    [0.1, -0.1, 0.3, 1.0, -1.0],
                );
                assert!((1..65536).contains(&p));
                digest.update(&p.to_le_bytes());
                let b = (x >> (7 - bit)) & 1;
                net.update(b);
                cur = cur * 2 + b as usize;
            }
            net.observe(x as u8);
        }
        assert_eq!(digest.finalize(), 2_462_396_610);
    }
}
