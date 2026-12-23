//! Causal dilated predictors and a residual stack for folded pixel ranks.
//! Only the chosen syntax and the coded bits are stored. All parameter banks
//! are reconstructed from the same earlier samples at both ends.
use super::{
    ilog2,
    probability::{Interval, Layer},
    restore, Img,
};

const LEVELS: usize = 3;
const TAPS: usize = 16;
const INPUTS: usize = 32;
const HISTORY: usize = 4096;
const UNITS: usize = 4;
const GROUPS: usize = 4 * 8;
const GATES: usize = 16;
type Patch = [f64; TAPS];

// Online ridge neurons. Fit a conditional offset in the current colour
// system. Refit in batches to amortize the solve, and decay the contribution
// of past batches gradually. The regularizer itself does not decay.
#[derive(Clone)]
struct Filter {
    gram: [Patch; TAPS],
    rhs: Patch,
    weights: Patch,
    deviation: f32,
    count: u8,
}

impl Filter {
    fn new() -> Self {
        Self {
            gram: [[0.; TAPS]; TAPS],
            rhs: [0.; TAPS],
            weights: [0.; TAPS],
            deviation: 3.,
            count: 0,
        }
    }

    fn mean(&self, anchor: i32, patch: &Patch) -> f32 {
        let mut mean = anchor as f64;
        for i in 0..TAPS {
            mean += self.weights[i] * patch[i];
        }
        mean.clamp(0., 255.) as f32
    }

    fn learn(&mut self, x: &Patch, y: f64, error: f32) {
        self.deviation += 0.025 * (error.abs().min(6. * self.deviation + 1.) - self.deviation);
        self.deviation = self.deviation.clamp(0.125, 128.);
        let weight = 16. / (16. + y.abs());
        for i in 0..TAPS {
            let a = x[i] * weight;
            self.rhs[i] += a * y;
            for j in 0..=i {
                self.gram[i][j] += a * x[j];
            }
        }
        self.count += 1;
        if self.count == 64 {
            self.refit();
            self.count = 0;
        }
    }

    // Eliminate the lower triangle of the symmetric, positive definite
    // system. Use fixed reduction order and f64 for collinear colour guides.
    fn refit(&mut self) {
        let mut a = self.gram;
        let mut b = self.rhs;
        for i in 0..TAPS {
            self.rhs[i] *= 0.875;
            for j in 0..=i {
                self.gram[i][j] *= 0.875;
            }
            let inv = 1. / (a[i][i] + 32.);
            b[i] *= inv;
            for j in i + 1..TAPS {
                let v = a[j][i];
                b[j] -= v * b[i];
                a[j][i] *= inv;
                for k in i + 1..=j {
                    a[j][k] -= v * a[k][i];
                }
            }
        }
        for i in (0..TAPS).rev() {
            let mut v = b[i];
            for j in i + 1..TAPS {
                v -= a[j][i] * self.weights[j];
            }
            self.weights[i] = v.clamp(-4., 4.);
        }
    }
}

#[derive(Clone)]
struct Weights {
    filters: Vec<Filter>,
    hidden: Vec<[f32; INPUTS]>,
    fusion: Vec<[f32; 8]>,
}

impl Weights {
    fn new() -> Self {
        Self {
            filters: vec![Filter::new(); 4 * LEVELS * GATES],
            hidden: vec![[0.; INPUTS]; GROUPS * UNITS * GATES],
            fusion: vec![[0.; 8]; GROUPS * 4],
        }
    }
}

// Previous prediction errors belong to the current image only. A position
// stamp distinguishes skipped template pixels and overwritten ring slots.
#[derive(Clone, Copy)]
struct Errors {
    pos: usize,
    values: [f32; LEVELS],
}
const EMPTY: Errors = Errors {
    pos: usize::MAX,
    values: [0.; LEVELS],
};

#[derive(Clone)]
pub(super) struct Network {
    pub(super) shared: bool,
    weights: Weights,
    recent: Vec<Errors>,
    pos: usize,
    interval: Interval<[f32; LEVELS]>,
    channel: usize,
    base: i32,
    anchor: i32,
    patch: [Patch; LEVELS],
    bank: [usize; LEVELS],
    mean: [f32; LEVELS],
    width: [f32; LEVELS],
    centres: [f32; 8],
    gates: [usize; UNITS],
    x: [f32; INPUTS],
    layer: Layer,
}

impl Network {
    pub(super) fn new(shared: bool) -> Self {
        Self {
            shared,
            weights: Weights::new(),
            recent: vec![EMPTY; 4 * HISTORY],
            pos: 0,
            interval: Interval::default(),
            channel: 0,
            base: 0,
            anchor: 0,
            patch: [[0.; TAPS]; LEVELS],
            bank: [0; LEVELS],
            mean: [0.; LEVELS],
            width: [1.; LEVELS],
            centres: [0.; 8],
            gates: [0; UNITS],
            x: [0.; INPUTS],
            layer: Layer::default(),
        }
    }

    pub(super) fn begin_image(&mut self) {
        self.recent.fill(EMPTY);
        if !self.shared {
            self.weights.filters.fill(Filter::new());
            self.weights.hidden.fill([0.; INPUTS]);
            self.weights.fusion.fill([0.; 8]);
        }
    }

    pub(super) fn prepare(
        &mut self,
        img: &Img,
        x: usize,
        y: usize,
        k: usize,
        base: i32,
        priors: [i32; 4],
    ) {
        self.channel = k;
        self.base = base;
        let p = y * img.w + x;
        self.pos = p;
        self.interval.reset();
        let read = |channel: usize, q: usize| {
            let e = self.recent[(q % HISTORY) * 4 + channel];
            if e.pos == q {
                e.values
            } else {
                [0.; LEVELS]
            }
        };
        let zero = [0.; LEVELS];
        let werr = if x > 0 { read(k, p - 1) } else { zero };
        let nerr = if y > 0 { read(k, p - img.w) } else { zero };
        let nwerr = if y > 0 && x > 0 {
            read(k, p - img.w - 1)
        } else {
            zero
        };
        let neerr = if y > 0 && x + 1 < img.w {
            read(k, p - img.w + 1)
        } else {
            zero
        };
        let prev = if k > 0 { read(k - 1, p) } else { zero };
        let squash_err = |x: f32| x / (x.abs() + 1.);
        self.x[24..].copy_from_slice(&[
            squash_err(werr[0]),
            squash_err(nerr[0]),
            squash_err(nwerr[0]),
            squash_err(neerr[0]),
            squash_err(prev[0]),
            squash_err(prev[1]),
            squash_err(prev[2]),
            squash_err(werr[1] + nerr[1] - nwerr[1]),
        ]);
        let green = if k >= 2 { img.v[1][p] as i32 } else { 0 };
        let red = if k == 3 { img.v[2][p] as i32 } else { 0 };
        let guide = |q: usize| {
            if k >= 2 {
                img.v[1][q] as i32 - green
            } else if k == 1 {
                img.v[0][q] as i32 - img.v[0][p] as i32
            } else {
                0
            }
        };
        // Fallback at borders uses only an earlier sample or the baseline.
        // Horizontal offsets to the right are allowed on previous rows only.
        let at = |dx: i32, dy: usize| {
            if dy > y || (dy == 0 && x == 0) || (dy == 0 && dx >= 0) {
                return (base, 0, 0);
            }
            let xx = (x as i64 + dx as i64).clamp(0, img.w as i64 - 1) as usize;
            let q = (y - dy) * img.w + xx;
            debug_assert!(q < p);
            let g = guide(q);
            let a = img.v[k][q] as i32 - if k >= 2 { g } else { 0 };
            let r = if k == 3 {
                img.v[2][q] as i32 - red - g
            } else {
                0
            };
            (a, g, r)
        };
        let (l, gl, rl) = at(-1, 0);
        let (n, gn, rn) = at(0, 1);
        let (nw, gnw, rnw) = at(-1, 1);
        let (ne, gne, rne) = at(1, 1);
        let ll = at(-2, 0).0;
        let nn = at(0, 2).0;
        let horiz = (l - ll).abs() + (n - nw).abs() + (ne - n).abs();
        let vert = (n - nn).abs() + (l - nw).abs() + (ne - at(1, 2).0).abs();
        let band = |a: i32| (ilog2(a as u32) as usize / 2).min(3);
        let activity = band(horiz + vert);
        let contrast = band(gl.abs() + gn.abs() + (gnw - gne).abs());
        let dir = if 2 * horiz < vert {
            0
        } else if 2 * vert < horiz {
            1
        } else if (ne - l).abs() < (n - l).abs() {
            2
        } else {
            3
        };
        let phase = (x & 1) + 2 * (y & 1);
        self.gates = [
            phase * 4 + activity,
            dir * 4 + activity,
            phase * 4 + contrast,
            4 * activity + contrast,
        ];
        let anchor = ((l + n + 1) >> 1).clamp(0, 255);
        self.anchor = anchor;
        let soft = |d: i32| d as f32 / (2 + d.abs()) as f32;
        self.x[12..20].copy_from_slice(&[
            soft(l - n),
            soft(l + n - 2 * nw),
            soft(l - ll + ne - n),
            soft(n - nn + l - nw),
            soft(gl + gn - gnw),
            soft(rl + rn - rnw),
            soft(2 * anchor - 2 * base),
            soft(rl + rn + rne),
        ]);
        for i in 0..LEVELS {
            let s = 1usize << i;
            let d = s as i32;
            let (w, t, tl, tr) = if i == 0 {
                (ll, nn, at(-2, 1).0, at(2, 1).0)
            } else {
                (at(-d, 0).0, at(0, s).0, at(-d, s).0, at(d, s).0)
            };
            let (u, v) = if i == 0 {
                (at(-1, 2).0, at(1, 2).0)
            } else {
                (at(-d, 1).0, at(d, 1).0)
            };
            let extra = match k {
                3 => [rl, rn, rnw, rne],
                2 => [gl, gn, gnw, gne],
                _ => [
                    at(-3, 0).0 - anchor,
                    at(0, 3).0 - anchor,
                    at(3, 1).0 - anchor,
                    at(2, 2).0 - anchor,
                ],
            };
            self.patch[i] = [
                l - anchor,
                n - anchor,
                nw - anchor,
                ne - anchor,
                w - anchor,
                t - anchor,
                tl - anchor,
                tr - anchor,
                u - anchor,
                v - anchor,
                extra[0],
                extra[1],
                extra[2],
                extra[3],
                if k == 3 {
                    gl + gn - gnw
                } else {
                    priors[0] - anchor
                },
                if k == 3 { gl + gn } else { priors[1] - anchor },
            ]
            .map(f64::from);
            self.bank[i] = (k * LEVELS + i) * GATES + self.gates[i];
            let filter = &self.weights.filters[self.bank[i]];
            self.mean[i] = filter.mean(anchor, &self.patch[i]);
            let local =
                (2. * werr[i].abs() + 2. * nerr[i].abs() + nwerr[i].abs() + neerr[i].abs()) / 6.;
            self.width[i] = (0.3 * filter.deviation + 0.7 * local).clamp(0.125, 128.);
            self.x[8 + i] = soft(w + t - tl - base);
        }
        self.x[11] = soft(ne + nw - 2 * n);
        self.centres = [
            self.mean[0],
            self.mean[1],
            self.mean[2],
            ((l + n) as f32 * 0.5) + (l + n - nw - ne) as f32 * 0.25,
            (2 * l - ll) as f32,
            (2 * n - nn) as f32,
            (l + n - nw) as f32,
            priors[3] as f32,
        ];
    }

    #[inline]
    fn mass(&self, n: i32) -> [f32; LEVELS] {
        if n == 0 {
            return [0.; LEVELS];
        }
        let lo = (self.base - n / 2).clamp(0, 256 - n);
        std::array::from_fn(|i| {
            let cdf = |a: i32| {
                let v = a as f32 - 0.5 - self.mean[i];
                let t = v / (v.abs() + self.width[i] * 1.5);
                t * (2. - t.abs())
            };
            cdf(lo + n) - cdf(lo)
        })
    }

    #[inline]
    pub(super) fn predict(
        &mut self,
        gated: u32,
        detail: u32,
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> u32 {
        let start = ((cur << (8 - bit)) - 256) as i32;
        let half = 128 >> bit;
        let prior = st[(gated >> 4) as usize];
        let lower = st[(detail >> 4) as usize];
        self.interval = self.interval.split(cur, start, half, |n| self.mass(n));
        let [a, b, c] = self.interval.bounds;
        let mut votes = [0.; LEVELS];
        for i in 0..LEVELS {
            let q = ((c[i] - b[i] + 0.000001) / (c[i] - a[i] + 0.000002)).clamp(0., 1.);
            votes[i] = st[(q * 4095.) as usize] * 0.35;
        }
        if bit == 7 {
            let left = restore(start as u32, self.base) as f32;
            let right = restore(start as u32 + 1, self.base) as f32;
            for (x, &v) in self.x.iter_mut().zip(&self.centres) {
                let d = (left - v).abs();
                let e = (right - v).abs();
                *x = (d - e) / (0.25 + d.max(e));
            }
        } else {
            let radius = (start + half) as f32 * 0.5;
            for (x, &v) in self.x.iter_mut().zip(&self.centres) {
                let d = (v - self.base as f32).abs() - radius;
                *x = d / (d.abs() + 0.25 * half as f32 + 0.25);
            }
        }
        self.x[20..24].copy_from_slice(&[votes[0], votes[1], votes[2], prior * 0.35]);
        let group = self.channel * 8 + bit;
        let rows = std::array::from_fn(|i| (group * UNITS + i) * GATES + self.gates[i]);
        self.layer
            .predict(&self.weights.hidden, rows, &self.x, prior, 6.0);
        let row = group * 4 + usize::from(start != 0) + 2 * usize::from(self.gates[0] % 4 >= 2);
        self.layer.fuse(
            &self.weights.fusion,
            row,
            prior,
            [
                1.,
                prior * 0.35,
                (prior - lower) * 0.5,
                (votes[0] + votes[1] + votes[2]) / 3.,
            ],
        )
    }

    #[inline]
    pub(super) fn update(&mut self, bit: u32) {
        self.layer.update(
            bit,
            &self.x,
            &mut self.weights.hidden,
            &mut self.weights.fusion,
            0.005,
            8.0,
        );
    }

    pub(super) fn observe(&mut self, value: u8) {
        self.recent[(self.pos % HISTORY) * 4 + self.channel] = Errors {
            pos: self.pos,
            values: self.mean.map(|v| value as f32 - v),
        };
        for i in 0..LEVELS {
            self.weights.filters[self.bank[i]].learn(
                &self.patch[i],
                (value as i32 - self.anchor) as f64,
                value as f32 - self.mean[i],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{mix, residual, Model, ModelKind, CONTEXTS};

    #[test]
    fn ridge_solution_satisfies_the_regularized_system() {
        let mut filter = Filter::new();
        for i in 0..250 {
            let x: Patch = std::array::from_fn(|j| {
                if j < 2 {
                    512.
                } else {
                    (mix(i * 16 + j as u32) as u8) as f64 - 128.
                }
            });
            let y = x[0] * 0.25 - x[5] * 0.5;
            filter.learn(&x, y, 10.);
        }
        let old = filter.clone();
        filter.refit();
        for i in 0..TAPS {
            let mut total = 32. * filter.weights[i];
            for j in 0..TAPS {
                total += old.gram[i.max(j)][i.min(j)] * filter.weights[j];
            }
            assert!((total - old.rhs[i]).abs() < 1e-6);
            assert!(filter.weights[i].is_finite());
        }
    }

    #[test]
    fn dilated_predictions_never_read_missing_channels_or_future_pixels() {
        let mut a = Network::new(true);
        let mut b = Network::new(true);
        let st = Model::<CONTEXTS>::new(ModelKind::Region).st;
        let mut crc = crc32fast::Hasher::new();
        for (w, h) in [(1, 1), (1, 19), (29, 1), (73, 67), (85, 65), (9, 3)] {
            a.begin_image();
            b.begin_image();
            let mut full = Img::new(w, h);
            for k in 0..4 {
                for p in 0..w * h {
                    full.v[k][p] = mix((p * 4 + k + 42) as u32) as u8;
                }
            }
            let mut decoded = Img::new(w, h);
            for p in 0..w * h {
                for k in 0..4 {
                    let x = p % w;
                    let y = p / w;
                    let base = [0, 1, 72, 128, 254, 255][(p + k) % 6];
                    let value = full.v[k][p];
                    if p % 23 != 14 {
                        for (net, img) in [(&mut a, &full), (&mut b, &decoded)] {
                            net.prepare(img, x, y, k, base, [128, 255, 1, 0]);
                        }
                        assert_eq!(a.patch, b.patch);
                        assert_eq!(a.x, b.x);
                        assert_eq!(a.gates, b.gates);
                        let rank = residual(value, base);
                        let mut cur = 1;
                        for i in 0..8 {
                            let bit = (rank >> (7 - i)) & 1;
                            if (p + i) % 7 != 0 {
                                let prior = [1, 65535, 26000, 32768][(p + i) % 4];
                                let pred = a.predict(prior, 33000, i, cur, st);
                                assert_eq!(pred, b.predict(prior, 33000, i, cur, st));
                                assert!((1..65536).contains(&pred));
                                let half = 128 >> i;
                                let start = (cur * 2 * half - 256) as i32;
                                assert_eq!(
                                    a.interval.bounds,
                                    [start, start + half as i32, start + 2 * half as i32]
                                        .map(|v| a.mass(v))
                                );
                                crc.update(&pred.to_le_bytes());
                                a.update(bit);
                                b.update(bit);
                            }
                            cur = cur * 2 + bit as usize;
                        }
                        a.observe(value);
                        b.observe(value);
                    }
                    decoded.v[k][p] = value;
                }
            }
        }
        // Freeze the probability trace across row edges, missing samples,
        // skipped bits, refits, and transitions between different image sizes.
        assert_eq!(crc.finalize(), 2_944_967_774);
    }

    #[test]
    fn only_parameters_cross_the_frame_boundary_and_rejected_trials_are_isolated() {
        let image = Img::new(3, 3);
        let st = Model::<CONTEXTS>::new(ModelKind::Region).st;
        let first = |net: &mut Network| {
            net.prepare(&image, 1, 1, 1, 45, [1, 2, 3, 4]);
            net.predict(32000, 33000, 0, 1, st)
        };
        for shared in [false, true] {
            let mut net = Network::new(shared);
            let initial = first(&mut net);
            let mut trial = net.clone();
            for _ in 0..96 {
                first(&mut trial);
                trial.update(1);
                trial.observe(128);
            }
            assert_eq!(first(&mut net), initial);
            trial.begin_image();
            assert!(trial.recent.iter().all(|e| e.pos == usize::MAX));
            assert_eq!(first(&mut trial) != initial, shared);
            assert_eq!(trial.weights.filters.iter().any(|f| f.count > 0), shared);
        }
    }
}
