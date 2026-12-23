//! Causal, undecimated lifting. Each coefficient is a reversible change of
//! origin for the same sample. Integrate its learned distribution over the
//! rank interval being coded, so tile maps and transform flags cost no bits.
use super::{
    chroma::Row,
    exp_det, ilog2,
    probability::{adapt, Interval},
    Img,
};

const FILTERS: usize = 8;
const BINS: usize = 10;
const WIDTH: usize = 24;
const PREFIX: usize = 1 + 3 * 16;
const SETS: usize = PREFIX + 16;
type Weights = [f32; WIDTH];

#[derive(Clone)]
pub(super) struct Banks {
    hist: Vec<Row>,
    weights: Vec<Weights>,
    path: [Interval<u32>; FILTERS],
    offset: [u8; FILTERS],
    hist_index: [usize; FILTERS],
    base: usize,
    group: usize,
    context: [usize; 4],
    selected: [usize; 5],
    features: Weights,
    prediction: f32,
}

impl Banks {
    pub(super) fn new() -> Self {
        Self {
            hist: vec![Row::new(); 4 * FILTERS * BINS],
            weights: vec![[0.; WIDTH]; 32 * SETS],
            path: [Interval::default(); FILTERS],
            offset: [0; FILTERS],
            hist_index: [0; FILTERS],
            base: 0,
            group: 0,
            context: [0; 4],
            selected: [0; 5],
            features: [0.; WIDTH],
            prediction: 0.,
        }
    }

    pub(super) fn prepare(&mut self, img: &Img, x: usize, y: usize, k: usize, base: i32) {
        self.group = k * 8;
        self.base = base as usize;
        let p = y * img.w + x;
        // Chroma is transformed in the current green coordinate system.
        // Missing neighbors extend the last available row/column. The
        // origin and the first column must never read the current sample.
        let green = if k >= 2 { i32::from(img.v[1][p]) } else { 0 };
        let at = |dx: usize, dy: usize| {
            let q = y.saturating_sub(dy) * img.w + x.saturating_sub(dx);
            if q == p {
                return base;
            }
            let t = i32::from(img.v[k][q]);
            if k >= 2 {
                t - i32::from(img.v[1][q]) + green
            } else {
                t
            }
        };
        let (w, n, nw) = (at(1, 0), at(0, 1), at(1, 1));
        let (ww, nn, wwn, wnn) = (at(2, 0), at(0, 2), at(2, 1), at(1, 2));
        let (wwnn, www, nnn) = (at(2, 2), at(3, 0), at(0, 3));
        let (hx, vy) = (
            (n - nw).abs() + (w - ww).abs() + (nw - wwn).abs(),
            (w - nw).abs() + (n - nn).abs() + (nw - wnn).abs(),
        );
        let dw = w - ww - nw + wwn;
        let dn = n - nn - nw + wnn;
        let dnw = nw - wwn - wnn + wwnn;
        let diag = dw.abs() + dn.abs() + dnw.abs();
        let curvature_h = (w - 2 * ww + www).abs() + (n - 2 * nw + wwn).abs();
        let curvature_v = (n - 2 * nn + nnn).abs() + (w - 2 * nw + wnn).abs();
        let damp = |a: i32| (a + 2) >> 2;
        // H, V, mixed detail, dilated mixed detail, second differences,
        // predicted mixed detail and a causal low-pass innovation.
        self.offset = [
            w,
            n,
            w + n - nw,
            ww + nn - wwnn,
            2 * w - ww,
            2 * n - nn,
            w + n - nw + damp(dw + dn),
            damp(2 * w + n + nw),
        ]
        .map(|v| v as u8);
        let energy = [
            hx,
            vy,
            diag,
            hx + vy,
            curvature_h,
            curvature_v,
            diag,
            hx + vy,
        ];
        self.hist_index = std::array::from_fn(|i| {
            (k * FILTERS + i) * BINS + (ilog2(energy[i] as u32) as usize).min(BINS - 1)
        });
        for path in &mut self.path {
            path.reset();
        }
        let direction = if 2 * hx < vy {
            0
        } else if 2 * vy < hx {
            1
        } else if diag < (hx + vy) / 3 {
            2
        } else {
            3
        };
        let bin = |v: i32| (ilog2(v as u32) as usize / 2).min(3);
        let phase = (x & 1) + 2 * (y & 1);
        let activity = bin(hx + vy);
        self.context = [
            0,
            1 + direction * 4 + activity,
            17 + 4 * phase + bin(diag),
            33 + 4 * bin(curvature_h) + bin(curvature_v),
        ];
        let soft = |v: i32| v as f32 / (v.abs() + 2) as f32;

        // R uses magnitudes of the decoded G detail. B uses those of R-G.
        // No lookahead into the current or a later plane, even for live encoding.
        let coeff = |channel: usize| {
            if k <= channel || x == 0 || y == 0 {
                return [0; 3];
            }
            let a = |q| i32::from(img.v[channel][q]);
            let h = a(p) - a(p - 1);
            let v = a(p) - a(p - img.w);
            [h, v, h - a(p - img.w) + a(p - img.w - 1)]
        };
        let [gh, gv, gd] = coeff(1);
        let [rh, rv, rd] = coeff(2);

        let coeffs = [
            soft(dw),
            soft(dn),
            soft(dnw),
            soft(rh - gh),
            soft(rv - gv),
            soft(rd - gd),
            soft(w + n - nw - base),
            soft(hx - vy),
        ];
        self.features[16..].copy_from_slice(&coeffs);
        if k >= 2 {
            for f in &mut self.features[16..23] {
                *f = f.abs()
            }
        }
    }

    #[inline]
    pub(super) fn predict(
        &mut self,
        [base, texture, gated, deep]: [u32; 4],
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> u32 {
        let log = |p: u32| st[(p >> 4) as usize];
        let prior = log(deep);
        let start = cur == (1 << bit);
        for i in 0..FILTERS {
            let row = &self.hist[self.hist_index[i]];
            self.features[i] =
                row.vote(&mut self.path[i], self.base, self.offset[i], bit, cur, st) * 0.25;
        }
        self.features[8..16].copy_from_slice(&[
            1.,
            prior * 0.25,
            (log(base) - prior) * 1.960,
            (log(texture) - prior) * 2.800,
            (log(gated) - prior) * 4.200,
            if start { 1. } else { 0. },
            if start { prior * 0.25 } else { 0. },
            (deep as f32 - 32768.) / 32768.,
        ]);
        // Combine one common row with direction, phase, curvature and
        // partial residual. Fixed sum order is part of the stream format.
        let row = (self.group + bit) * SETS;
        let [a, b, c, d] = self.context;
        self.selected = [
            row + a,
            row + b,
            row + c,
            row + d,
            row + PREFIX + (cur & 15),
        ];
        let [a, b, c, d, f] = self.selected.map(|i| &self.weights[i]);
        let mut correction = 0.;
        for i in 0..WIDTH {
            correction += self.features[i] * (a[i] + b[i] + c[i] + d[i] + f[i]);
        }
        let odds = deep as f32 * exp_det(correction.clamp(-6., 6.));
        self.prediction = odds / (odds + (65536 - deep) as f32);
        ((self.prediction * 65536.) as u32).clamp(1, 65535)
    }

    #[inline]
    pub(super) fn update(&mut self, bit: u32) {
        // Slow down on the two colour-difference planes.
        let step = (bit as f32 - self.prediction) * if self.group >= 16 { 0.00025 } else { 0.0005 };
        for i in self.selected {
            adapt(&mut self.weights[i], &self.features, step, 3.);
        }
    }

    pub(super) fn observe(&mut self, value: u8) {
        for i in 0..FILTERS {
            let row = &mut self.hist[self.hist_index[i]];
            if row.full() {
                row.halve();
            }
            row.change(value.wrapping_sub(self.offset[i]), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{mix, residual, Model, ModelKind, CONTEXTS};

    #[test]
    fn bands_only_use_preceding_samples_including_at_borders_and_after_skips() {
        let logits = Model::<CONTEXTS>::new(ModelKind::Region).st;
        let mut a = Banks::new();
        let mut b = a.clone();
        for (width, height) in [(1, 1), (1, 13), (21, 1), (37, 43), (4, 4)] {
            let mut full = Img::new(width, height);
            let mut partial = Img::new(width, height);
            for k in 0..4 {
                for i in 0..width * height {
                    full.v[k][i] = mix((i * 4 + k + height) as u32) as u8;
                }
            }
            for i in 0..width * height {
                for k in 0..4 {
                    let y = i / width;
                    let x = i % width;
                    let v = full.v[k][i];
                    if i % 7 != 3 {
                        let base = [0, 1, 126, 128, 254, 255][(i + k) % 6];
                        a.prepare(&full, x, y, k, base);
                        b.prepare(&partial, x, y, k, base);
                        assert_eq!(a.offset, b.offset);
                        assert_eq!(a.hist_index, b.hist_index);
                        assert_eq!(a.context, b.context);
                        let symbol = 256 + residual(v, base);
                        for bit in 0..8 {
                            if (i + bit) % 3 == 0 {
                                continue;
                            }
                            let prefix = (symbol >> (8 - bit)) as usize;
                            let p = [1, 32768, 19107, [1, 16300, 65535][i % 3]];
                            let q = a.predict(p, bit, prefix, logits);
                            assert_eq!(q, b.predict(p, bit, prefix, logits));
                            assert!((1..65536).contains(&q));
                            let actual = (symbol >> (7 - bit)) & 1;
                            a.update(actual);
                            b.update(actual);
                        }
                        a.observe(v);
                        b.observe(v);
                    }
                    partial.v[k][i] = v;
                }
            }
        }
    }

    #[test]
    fn coefficients_wrap_exactly_and_frequent_histograms_age() {
        let mut b = Banks::new();
        let mut img = Img::new(3, 3);
        img.v[1][8] = 254;
        img.v[2][4] = 251;
        img.v[2][5] = 170;
        img.v[2][7] = 239;
        b.prepare(&img, 2, 2, 2, 0);
        assert_eq!(b.offset[0], 239u8.wrapping_add(254));
        assert_eq!(b.offset[2], (170 + 239 - 251 + 254) as u8);
        for value in 0..=255u8 {
            for offset in b.offset {
                assert_eq!(value.wrapping_sub(offset).wrapping_add(offset), value);
            }
        }
        for _ in 0..33_000 {
            b.observe(251);
        }
        for i in 0..FILTERS {
            let row = &b.hist[b.hist_index[i]];
            let count = row.mass(251, b.offset[i], 1);
            assert_eq!(count, row.mass(0, 0, 256));
            assert!((8192..=16384).contains(&count));
        }
    }
}
