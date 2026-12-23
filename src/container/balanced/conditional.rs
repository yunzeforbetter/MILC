//! Causal colour and copy probabilities for B15D. Never consulted by B14D.
use super::Tables;

const TAGS: usize = 1537;
const SHARED: usize = 8;
const LEFT: usize = SHARED + 2 * TAGS;
const UP: usize = LEFT + 8 * 256;
const JOINT: usize = UP + 8 * 256;
const LOCAL: usize = JOINT + 8 * 1024;
const LOCAL_LEFT: usize = LOCAL + TAGS;
const LOCAL_UP: usize = LOCAL_LEFT + 8 * 256;
const ROWS: usize = LOCAL_UP + 8 * 256;
pub(super) const VOTES: usize = 8;

#[derive(Clone)]
pub(super) struct Cdf([u16; 257]);
impl Cdf {
    pub(super) fn empty() -> Self {
        Self([0; 257])
    }
    pub(super) fn learn(&mut self, v: u8) {
        if self.0[256] >= 4096 {
            for f in &mut self.0 {
                *f >>= 1;
            }
        }
        for f in &mut self.0[v as usize + 1..] {
            *f += 1;
        }
    }
    // The first n folded residuals form a contiguous interval in absolute colour space.
    #[inline]
    fn mass(&self, base: usize, n: usize) -> usize {
        let lo = base.saturating_sub(n / 2).min(256 - n);
        (self.0[lo + n] - self.0[lo]) as usize
    }
    #[inline]
    pub(super) fn vote(&self, base: usize, start: usize, half: usize, lut: &Tables) -> i32 {
        let low = self.mass(base, start);
        let mid = self.mass(base, start + half);
        let high = self.mass(base, start + 2 * half);
        odds(low, mid, high, lut)
    }
}

#[inline]
fn odds(low: usize, mid: usize, high: usize, lut: &Tables) -> i32 {
    let a = (mid - low).min(255);
    let b = (high - mid).min(255);
    lut.odds[a + 256 * b] as i32
}

// Histograms stay constant while a symbol is coded. Each child inherits
// two endpoints, and all eight histograms share the same folded midpoint.
pub(super) struct Votes<'a> {
    lines: [&'a Cdf; VOTES],
    bounds: [[u16; VOTES]; 3],
}

impl Votes<'_> {
    #[inline]
    pub(super) fn split(
        &mut self,
        prefix: usize,
        shift: usize,
        base: usize,
        lut: &Tables,
    ) -> [i32; VOTES] {
        let child = prefix & 1;
        let low = self.bounds[child];
        let high = self.bounds[child + 1];
        let n = (prefix * 2 + 1) * (1 << shift) - 256;
        let lo = base.saturating_sub(n / 2).min(256 - n);
        let mid = self.lines.map(|row| row.0[lo + n] - row.0[lo]);
        self.bounds = [low, mid, high];
        std::array::from_fn(|i| odds(low[i] as usize, mid[i] as usize, high[i] as usize, lut))
    }
}

// Only use already decoded channels in A,G,R,B order. For indexed images the
// grayscale values are reversible palette ranks, so left/up model rank transitions.
pub(super) fn bins(channel: usize, val: [u8; 4], l: i32, u: i32, gray: bool) -> [usize; VOTES] {
    let [r, g, _, a] = val.map(usize::from);
    let k = channel + 4 * gray as usize;
    let (l, u) = (l as usize, u as usize);
    let tag = match channel {
        0 => 0,
        1 => 1 + a,
        2 => 257 + g,
        _ => 513 + (g >> 3) * 32 + (r >> 3),
    };
    let cond = match channel {
        0 => (l >> 3) * 32 + (u >> 3),
        1 => (a >> 2) * 16 + ((l + u) >> 5),
        2 => (a >> 6) * 256 + g,
        _ => ((g * 257 + r) * 1889) % 1024,
    };
    [
        k,
        SHARED + tag + TAGS * gray as usize,
        LEFT + k * 256 + l,
        UP + k * 256 + u,
        JOINT + k * 1024 + cond,
        LOCAL + tag,
        LOCAL_LEFT + k * 256 + l,
        LOCAL_UP + k * 256 + u,
    ]
}

// For opaque rank maps the usual alpha-conditioned rows repeat the
// unconditioned histogram. Use a shared neighbour pair and a frame-local
// next-symbol distribution instead. These local rows are reset each frame.
pub(super) fn rank_bins(rows: &mut [usize; VOTES], l: i32, u: i32, ur: i32, reference: Option<u8>) {
    rows[4] = JOINT + 5 * 1024 + ((l as usize * 67 + u as usize) % 1024);
    rows[5] = LOCAL + 257 + reference.map_or(ur as usize, |v| 256 + v as usize);
}

pub(super) struct Conditional {
    cdf: Vec<Cdf>,
    dirty: Vec<usize>,
    copy_weights: Vec<[i32; 15]>,
    copy_counts: Vec<u16>,
}
impl Conditional {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            cdf: vec![Cdf::empty(); if enabled { ROWS } else { 0 }],
            dirty: Vec::new(),
            copy_weights: vec![[512; 15]; if enabled { 48 } else { 0 }],
            copy_counts: vec![0; if enabled { 12 * 65536 } else { 0 }],
        }
    }
    pub(super) fn begin(&mut self) {
        for i in self.dirty.drain(..) {
            self.cdf[i].0.fill(0);
        }
    }
    #[inline]
    pub(super) fn learn(&mut self, rows: [usize; VOTES], v: u8) {
        for i in rows {
            let row = &mut self.cdf[i];
            if !(SHARED..LOCAL).contains(&i) && row.0[256] == 0 {
                self.dirty.push(i);
            }
            row.learn(v);
        }
    }
    #[inline]
    pub(super) fn votes(&self, rows: [usize; VOTES]) -> Votes<'_> {
        let lines = rows.map(|i| &self.cdf[i]);
        // The first prefix is 1, so it takes entries 1 and 2.
        Votes {
            lines,
            bounds: [[0; VOTES], [0; VOTES], lines.map(|row| row.0[256])],
        }
    }
    // Mix copy decisions using neighbour equality, run length, opacity and colours.
    #[inline]
    pub(super) fn copy<C: super::neural::Codes>(
        &mut self,
        lut: &Tables,
        c: &mut C,
        k: usize,
        ctx: usize,
        b: bool,
        near: [[u8; 4]; 6],
        run: usize,
        layer: Option<usize>,
        net: Option<&mut super::neural::Predictor>,
    ) -> bool {
        let [a, t, d, ne, ww, nn] = near;
        let eq = usize::from(a == ww)
            + 2 * usize::from(t == nn)
            + 4 * usize::from(d == ww)
            + 8 * usize::from(d == nn)
            + 16 * usize::from(a == ne)
            + 32 * usize::from(ne == d);
        let alpha = usize::from(a[3]) + 256 * usize::from(t[3]);
        let g = usize::from(a[1]) + 256 * usize::from(t[1]);
        let hash = |p: [u8; 4]| (u32::from_le_bytes(p).wrapping_mul(0x9e3779b9) >> 17) as usize;
        let set = k / 64;
        let mut inputs = [
            k,
            k + 192 * ctx,
            k + 192 * (ctx / 36),
            k + 192 * eq,
            k + 192 * run.min(15),
            k + 192 * (ctx % 36),
            set * 65536 + g,
            set * 65536 + alpha,
            hash(a) + set * 32768,
            hash(t) + set * 32768,
            (k % 16) + 16 * eq + 1024 * (ctx / 36) + 9216 * set,
            (k % 16) + 16 * run.min(15) + 256 * eq + 16384 * set,
            0,
            0,
            0,
        ];
        let count = if let Some(mode) = layer {
            if self.copy_counts.len() == 12 * 65536 {
                self.copy_counts.reserve_exact(3 * 65536);
                self.copy_counts.resize(15 * 65536, 0);
            }
            inputs[12] = k + 192 * mode;
            inputs[13] = (mode % 8) + 8 * eq + 512 * k;
            inputs[14] = mode + 128 * (ctx / 36) + 1152 * (k % 16) + 18432 * set;
            15
        } else {
            12
        };
        let group =
            k / 32 * 8 + usize::from(a == t) * 4 + usize::from(t == d) * 2 + usize::from(a == d);
        let w = &mut self.copy_weights[group];
        let mut x = [0; 15];
        let mut slots = [0; 15];
        let mut sum = 0;
        for i in 0..count {
            let slot = i * 65536 + ((inputs[i] as u32).wrapping_mul(0x9e3779b9) >> 16) as usize;
            slots[i] = slot;
            x[i] = lut.odds[self.copy_counts[slot] as usize] as i32;
            sum += x[i] * w[i];
        }
        let logit = ((sum + 2048) >> 12).clamp(-512, 511);
        let p = lut.prob[(512 + logit) as usize] as u32;
        let bit = if let Some(net) = net {
            net.copy(lut, c, b as u32, logit, k, ctx, eq, run, &x)
        } else {
            c.code(b as u32, p)
        };
        let error = ((bit as i32) << 16) - p as i32;
        for i in 0..count {
            let s = &mut self.copy_counts[slots[i]];
            *s = lut.step[*s as usize][bit as usize];
            w[i] = (w[i] + ((x[i] * error + 524288) >> 20)).clamp(-4096, 12288);
        }
        bit != 0
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn folded_mass_matches_all_prefixes() {
        let mut line = Cdf([0; 257]);
        for x in 0..=255 {
            for _ in 0..x % 7 {
                line.learn(x);
            }
        }
        for base in 0..=255 {
            let mut sum = 0;
            for n in 0..=256 {
                assert_eq!(line.mass(base, n), sum);
                if n < 256 {
                    sum += (super::super::restore(n as u8, base as i32) % 7) as usize;
                }
            }
        }
    }
    #[test]
    fn cached_votes_match_all_direct_splits() {
        let mut model = Conditional::new(true);
        let lut = super::super::tables();
        let rows = std::array::from_fn(|i| i);
        for i in rows {
            for n in 0..i * 685 {
                model.cdf[i].learn((n * (i + 1)) as u8);
            }
        }
        for base in [0, 1, 2, 63, 127, 128, 240, 254, 255] {
            for rank in 0..256 {
                let mut votes = model.votes(rows);
                let mut prefix = 1;
                for shift in (0..8).rev() {
                    let start = (prefix << (shift + 1)) - 256;
                    assert_eq!(
                        votes.split(prefix, shift, base, lut),
                        rows.map(|i| model.cdf[i].vote(base, start, 1 << shift, lut))
                    );
                    prefix = (prefix << 1) | ((rank >> shift) & 1);
                }
            }
        }
    }
    #[test]
    fn only_shared_rows_survive_a_boundary() {
        let mut model = Conditional::new(true);
        let rows = bins(3, [10, 21, 255, 77], 120, 35, false);
        model.learn(rows, 123);
        model.begin();
        assert_eq!(rows.map(|i| model.cdf[i].0[256]), [0, 1, 1, 1, 1, 0, 0, 0]);
    }
}
