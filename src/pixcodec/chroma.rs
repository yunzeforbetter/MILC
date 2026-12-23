//! MLC 8. Integer colour lifts and causal, bounded colour histograms.
use super::{clamp8, med, probability::Interval, Img};

pub(super) const LIFT: u8 = 8;
pub(super) const MULTI: u8 = 16;
pub(super) const EXTRA: usize = 4;
const SHORT: usize = 32;
const LONG: usize = 2048;
const CHROMA: usize = 512;
const FINE: usize = 512;

// Two levels of exclusive prefixes. An update touches at most 31 counters.
// No row ever contains more than LONG samples, even on very large images.
#[derive(Clone)]
pub(super) struct Row {
    coarse: [u16; 17],
    fine: [[u16; 16]; 16],
}

impl Row {
    pub(super) fn new() -> Self {
        Self { coarse: [0; 17], fine: [[0; 16]; 16] }
    }

    #[inline]
    pub(super) fn change(&mut self, v: u8, delta: i16) {
        let hi = (v >> 4) as usize;
        for n in &mut self.coarse[hi + 1..] {
            *n = n.checked_add_signed(delta).unwrap();
        }
        for n in &mut self.fine[hi][(v & 15) as usize + 1..] {
            *n = n.checked_add_signed(delta).unwrap();
        }
    }

    #[inline]
    fn prefix(&self, end: usize) -> u32 {
        if end == 256 {
            return self.coarse[16].into();
        }
        (self.coarse[end >> 4] + self.fine[end >> 4][end & 15]).into()
    }

    // The first n folded residuals span a contiguous interval in the source
    // plane. In a lifted histogram this interval may cross the modulo seam.
    #[inline]
    pub(super) fn mass(&self, base: usize, offset: u8, n: usize) -> u32 {
        if n == 0 { return 0; }
        if n == 256 { return self.coarse[16].into(); }
        let lo = base.saturating_sub(n / 2).min(256 - n) as u8;
        let start = lo.wrapping_sub(offset) as usize;
        let end = start + n;
        if end <= 256 {
            self.prefix(end) - self.prefix(start)
        } else {
            self.prefix(256) - self.prefix(start) + self.prefix(end - 256)
        }
    }

    pub(super) fn full(&self) -> bool {
        self.coarse[16] >= 16384
    }

    pub(super) fn halve(&mut self) {
        let mut next = Self::new();
        for i in 0..256 {
            let count = (self.prefix(i + 1) - self.prefix(i)) / 2;
            if count != 0 {
                next.change(i as u8, count as i16);
            }
        }
        *self = next;
    }

    #[inline]
    pub(super) fn vote(&self, path: &mut Interval<u32>, base: usize, offset: u8, bit: usize, cur: usize, logits: &[f32; 4096]) -> f32 {
        let (left, right) = path.counts(bit, cur, |n| self.mass(base, offset, n));
        if left + right == 0 {
            return 0.0;
        }
        let score = (right * 2 + 1) * 2048 / (left + right + 1);
        logits[score.min(4095) as usize]
    }
}

// A and G stay unchanged. R can use G or identity. B can additionally
// use the already restored R, or the integer mean of G and R.
fn guides(g: u8, r: u8) -> [u8; 4] {
    [g, 0, r, ((g as u16 + r as u16) >> 1) as u8]
}

fn conditional([a, g, r, _]: [u8; 4]) -> [usize; 4] {
    [0, 1 + (a >> 6) as usize, 5 + (g >> 4) as usize, 21 + (g >> 5) as usize * 8 + (r >> 5) as usize]
}

// The fine scale uses the same conditioning as the cross-image palette,
// with a much shorter history. Allocate only rows actually encountered.
pub(super) struct History {
    fine: Vec<Option<Box<Row>>>,
    local: Vec<Row>,
    conditional: Vec<Row>,
    lifted: Vec<Row>,
}

impl History {
    pub(super) fn new(features: u8) -> Option<Self> {
        if features & (LIFT | MULTI) == 0 {
            return None;
        }
        let rows = |mask, n| if features & mask != 0 { vec![Row::new(); n] } else { Vec::new() };
        let fine = if features & MULTI != 0 { vec![None; super::prediction::ROWS] } else { Vec::new() };
        Some(Self { fine, local: rows(MULTI, 4), conditional: rows(MULTI, 85), lifted: rows(LIFT, 6) })
    }

    // Advance before any copy/skip path. Never read an unprocessed pixel.
    pub(super) fn advance(&mut self, img: &Img, p: usize) {
        if p == 0 {
            return;
        }
        let pixel = img.pixel(p - 1);
        if !self.local.is_empty() {
            let mut update = |v: [u8; 4], delta| {
                for (row, value) in self.local.iter_mut().zip(v) {
                    row.change(value, delta);
                }
            };
            if p > SHORT {
                update(img.pixel(p - 1 - SHORT), -1);
            }
            update(pixel, 1);
            let mut update = |v: [u8; 4], delta| {
                for (i, value) in conditional(v).into_iter().zip(v) {
                    self.conditional[i].change(value, delta);
                }
            };
            if p > LONG {
                update(img.pixel(p - 1 - LONG), -1);
            }
            update(pixel, 1);
            let mut update = |q: usize, delta| {
                for k in 1..4 {
                    let index = super::prediction::Palette::row(img, q, k);
                    self.fine[index].get_or_insert_with(|| Box::new(Row::new())).change(img.v[k][q], delta);
                }
            };
            if p > FINE {
                update(p - 1 - FINE, -1);
            }
            update(p - 1, 1);
        }
        if !self.lifted.is_empty() {
            let mut update = |[_, g, r, b]: [u8; 4], delta| {
                self.lifted[0].change(r.wrapping_sub(g), delta);
                self.lifted[1].change(r, delta);
                for (i, offset) in guides(g, r).into_iter().enumerate() {
                    self.lifted[2 + i].change(b.wrapping_sub(offset), delta);
                }
            };
            if p > CHROMA {
                update(img.pixel(p - 1 - CHROMA), -1);
            }
            update(pixel, 1);
        }
    }

    pub(super) fn select(&self, img: &Img, p: usize, k: usize) -> Evidence<'_> {
        let mut ev = Evidence::default();
        let previous = std::array::from_fn(|i| if i < k { img.v[i][p] } else { 0 });
        if !self.local.is_empty() {
            ev.rows[0] = Some(&self.local[k]);
            ev.rows[1] = Some(&self.conditional[conditional(previous)[k]]);
            if k != 0 {
                ev.rows[3] = self.fine[super::prediction::Palette::row(img, p, k)].as_deref();
            }
        }
        if self.lifted.is_empty() || k < 2 {
            return ev;
        }
        let mut best = 0;
        if p >= img.w && p % img.w != 0 {
            let neighbours = [p - 1, p - img.w, p - img.w - 1];
            let offsets = neighbours.map(|q| guides(img.v[1][q], img.v[2][q]));
            let mut score = i32::MAX;
            for i in 0..if k == 2 { 2 } else { 4 } {
                let [l, t, tl] = std::array::from_fn(|j| i32::from(img.v[k][neighbours[j]]) - i32::from(offsets[j][i]));
                let spread = l.max(t).max(tl) - l.min(t).min(tl);
                // Prefer the legacy green lift unless another basis is clearly smoother.
                let cost = if i == 0 { spread } else { 2 * spread + 4 };
                if cost < score {
                    best = i;
                    score = cost;
                    ev.prediction = Some(med(l, t, tl));
                }
            }
        }
        ev.offset = guides(previous[1], previous[2])[best];
        ev.rows[2] = Some(&self.lifted[if k == 2 { best } else { 2 + best }]);
        ev
    }
}

#[derive(Default)]
pub(super) struct Evidence<'a> {
    pub(super) palette: Option<&'a Row>,
    rows: [Option<&'a Row>; EXTRA],
    prediction: Option<i32>,
    offset: u8,
}

impl Evidence<'_> {
    // Signed lifted values lie in [-offset, 255-offset]. Translating both
    // endpoints back before folding lets the original RGB priors stay valid.
    pub(super) fn base(&self, default: i32) -> i32 {
        self.prediction.map_or(default, |v| clamp8(v + i32::from(self.offset)))
    }

    #[inline]
    pub(super) fn input(&self, paths: &mut [Interval<u32>; EXTRA], base: usize, bit: usize, cur: usize, logits: &[f32; 4096], out: &mut [f32]) {
        for (i, row) in self.rows.iter().enumerate() {
            out[i] = row.map_or(0.0, |r| r.vote(&mut paths[i], base, if i == 2 { self.offset } else { 0 }, bit, cur, logits));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{mix, residual, restore};

    #[test]
    fn lifted_mass_follows_the_exact_symbol_order() {
        let mut row = Row::new();
        for v in 0..=255u8 {
            row.change(v, 1 + i16::from(v % 7));
        }
        for offset in [0, 1, 15, 127, 128, 201, 254, 255] {
            for base in 0..256 {
                let mut sum = 0;
                for n in 0..256 {
                    assert_eq!(row.mass(base, offset, n), sum);
                    let v = restore(n as u32, base as i32);
                    sum += 1 + u32::from(v.wrapping_sub(offset) % 7);
                }
                assert_eq!(row.mass(base, offset, 256), sum);
            }
        }
    }

    #[test]
    fn exact_history_eviction_including_skipped_pixels() {
        let mut img = Img::new(53, 81);
        let mut h = History::new(LIFT | MULTI).unwrap();
        let mut expected = vec![[0i32; 256]; 95];
        for p in 0..img.w * img.h {
            h.advance(&img, p);
            let hash = mix(p as u32).to_le_bytes();
            for (channel, value) in img.v.iter_mut().zip(hash) {
                channel[p] = value;
            }
            if ![0, 1, SHORT, SHORT + 1, CHROMA, CHROMA + 1, LONG, LONG + 1, 4200].contains(&p) {
                continue;
            }
            expected.fill([0; 256]);
            let mut fine = std::collections::BTreeMap::new();
            for q in p.saturating_sub(FINE)..p {
                for k in 1..4 {
                    let i = crate::pixcodec::prediction::Palette::row(&img, q, k);
                    fine.entry(i).or_insert([0u32; 256])[img.v[k][q] as usize] += 1;
                }
            }
            for (i, row) in h.fine.iter().enumerate() {
                if let Some(row) = row {
                    let counts = fine.remove(&i).unwrap_or([0; 256]);
                    for (v, &count) in counts.iter().enumerate() {
                        assert_eq!(row.prefix(v + 1) - row.prefix(v), count);
                    }
                }
            }
            assert!(fine.is_empty());
            for q in p.saturating_sub(LONG)..p {
                let v = img.pixel(q);
                for k in 0..4 {
                    if p - q <= SHORT {
                        expected[k][v[k] as usize] += 1;
                    }
                    expected[4 + conditional(v)[k]][v[k] as usize] += 1;
                }
                if p - q <= CHROMA {
                    let [_, g, r, b] = v.map(i32::from);
                    for (i, d) in [r - g, r, b - g, b, b - r, b - (g + r) / 2].into_iter().enumerate() {
                        expected[89 + i][(d & 255) as usize] += 1;
                    }
                }
            }
            for (row, counts) in h.local.iter().chain(&h.conditional).chain(&h.lifted).zip(&expected) {
                for (v, &count) in counts.iter().enumerate() {
                    assert_eq!(row.prefix(v + 1) - row.prefix(v), count as u32);
                }
            }
        }
    }

    #[test]
    fn all_bases_are_reversible_and_ignore_future_channels() {
        let h = History::new(LIFT | MULTI).unwrap();
        for (k, i) in [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (3, 3)] {
            let mut img = Img::new(2, 2);
            img.v[1].copy_from_slice(&[0, 100, 200, 250]);
            img.v[2].copy_from_slice(&[240, 10, 60, 130]);
            for q in 0..3 {
                img.v[k][q] = guides(img.v[1][q], img.v[2][q])[i];
            }
            let offset = guides(250, 130)[i];
            for v in 0..=255 {
                img.v[k][3] = v;
                let ev = h.select(&img, 3, k);
                assert_eq!(ev.offset, offset);
                let base = ev.base(99);
                assert_eq!(base, i32::from(offset));
                assert_eq!(restore(residual(v, base), base), v);
            }
        }
    }
}
