//! Causal integer packet analysis and a per-shard dictionary of detail
//! coefficients. No wavelet side stream: condition the existing bijective
//! rank code on the selected leaves and on previously committed images.
use super::{
    chroma::Row,
    exp_det, ilog2, mix,
    probability::{adapt, Interval},
    residual, Img, Job, PacketMode,
};
use std::sync::Arc;

// Both branches of a two-level Haar packet can split independently.
// The sum of signed code lengths is a proxy, not the final stream cost.
#[inline]
fn lift(a: i32, b: i32) -> [i32; 2] {
    let d = b - a;
    [a + (d >> 1), d]
}

#[inline]
fn branch(a: i32, b: i32) -> ([i32; 2], usize) {
    let [l, h] = lift(a, b);
    let cost = |v: i32| ilog2(v.unsigned_abs()) + i32::from(v != 0);
    if cost(l) + cost(h) < cost(a) + cost(b) {
        ([l, h], 1)
    } else {
        ([a, b], 0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Basis {
    low: [i32; 2],
    high: [i32; 2],
    mask: usize,
}

impl Basis {
    #[inline]
    fn analyze([a, b, c, d]: [i32; 4]) -> Self {
        let [l0, h0] = lift(a, b);
        let [l1, h1] = lift(c, d);
        let (low, l) = branch(l0, l1);
        let (high, h) = branch(h0, h1);
        Self {
            low,
            high,
            mask: l + 2 * h,
        }
    }

    // Given a,b,c, the selected high leaf is X-c or X-c-(b-a).
    // For a split low branch, center the innovation at the first pair's
    // mean. Otherwise use the last sample as the low-frequency prediction.
    fn offsets(self, [a, b, c]: [i32; 3]) -> [i32; 2] {
        [
            if self.mask & 2 != 0 { c + b - a } else { c },
            if self.mask & 1 != 0 {
                2 * lift(a, b)[0] - c
            } else {
                c
            },
        ]
    }

    fn activity(self) -> usize {
        let [h, g] = self.high;
        let l = if self.mask & 1 != 0 {
            self.low[1]
        } else {
            self.low[1] - self.low[0]
        };
        bin(h.abs() + g.abs() + l.abs())
    }
}

#[inline]
fn bin(v: i32) -> usize {
    (ilog2(v.unsigned_abs()) as usize).min(7)
}

// Plane A or G, then the two signed chroma planes R-G and B-G.
#[inline]
fn sample(img: &Img, k: usize, p: usize) -> i32 {
    i32::from(img.v[k][p]) - if k >= 2 { i32::from(img.v[1][p]) } else { 0 }
}
#[inline]
fn guide(img: &Img, k: usize, p: usize) -> i32 {
    if k >= 2 {
        i32::from(img.v[1][p])
    } else {
        0
    }
}
#[inline]
fn hh(img: &Img, k: usize, p: usize) -> i32 {
    sample(img, k, p) - sample(img, k, p - 1) - sample(img, k, p - img.w)
        + sample(img, k, p - img.w - 1)
}

// Exact signed HH values for the last matching neighbourhood. A collision
// evicts a match; compare the full packed key before using its coefficient.
const SLOTS: usize = 1 << 16;
const PER_PLANE: usize = 8 * 8 + 8 * 8 + 8 * 8;
#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    detail: i16,
}
#[derive(Clone)]
struct Dictionary {
    entries: Vec<Entry>,
    hist: Vec<Row>,
    ready: bool,
}

#[derive(Clone, Copy, Default)]
struct Context {
    key: u64,
    index: [usize; 3],
    offsets: [u8; 3],
    texture: usize,
}

impl Context {
    #[inline]
    fn new(img: &Img, k: usize, p: usize) -> Self {
        let a = sample(img, k, p - img.w - 1);
        let b = sample(img, k, p - img.w);
        let c = sample(img, k, p - 1);
        let g = guide(img, k, p);
        let delta = if k >= 2 { hh(img, 1, p) } else { 0 };
        let prev = if k == 3 { hh(img, 2, p) } else { 0 };
        let x = b - a;
        let y = c - a;
        let texture = bin(x.abs() + y.abs());
        let base = k * PER_PLANE;
        // Relative gradients allow a match at a new position and luminance.
        // All four signed fields are in [-1020,1020].
        let mut key = (k + 1) as u64;
        for v in [x, y, delta, prev] {
            key = (key << 11) | (v + 1024) as u64;
        }
        let dir = usize::from(x.abs() > y.abs());
        Self {
            key,
            texture,
            index: [
                base + bin(x) * 8 + bin(y),
                base + 64 + texture * 8 + bin(delta),
                base + 128
                    + texture * 8
                    + if k == 3 {
                        bin(prev)
                    } else {
                        dir * 4 + ((a + 256) as usize >> 6 & 3)
                    },
            ],
            offsets: [
                (c + b - a + g) as u8,
                (if dir == 0 { c } else { b } + g) as u8,
                (c + b - a + g + prev / 2) as u8,
            ],
        }
    }
    #[inline]
    fn slot(self) -> usize {
        mix((self.key ^ (self.key >> 32)) as u32) as usize & (SLOTS - 1)
    }
}

#[inline]
fn learn(row: &mut Row, value: u8) {
    if row.full() {
        row.halve();
    }
    row.change(value, 1);
}

impl Dictionary {
    fn new() -> Self {
        Self {
            entries: vec![Entry::default(); SLOTS],
            hist: vec![Row::new(); 4 * PER_PLANE],
            ready: false,
        }
    }
    fn remember(&mut self, img: &Img, job: &Job) -> Result<(), String> {
        if img.w < 2 || img.h < 2 {
            return Ok(());
        }
        for y in 1..img.h {
            for x in 1..img.w {
                let p = y * img.w + x;
                if x == 1 || x % 4096 == 0 {
                    job.check()?;
                }
                for k in 0..4 {
                    let ctx = Context::new(img, k, p);
                    self.entries[ctx.slot()] = Entry {
                        key: ctx.key,
                        detail: hh(img, k, p) as i16,
                    };
                    for (i, offset) in ctx.index.into_iter().zip(ctx.offsets) {
                        learn(&mut self.hist[i], img.v[k][p].wrapping_sub(offset));
                    }
                }
            }
        }
        self.ready = true;
        Ok(())
    }
}

// One online correction for each technique. The shared correction is
// inactive until at least one complete image is available.
const WIDTH: usize = 16;
const ROWS: usize = 1 + 16 + 16 + 16;
type Vector = [f32; WIDTH];
#[derive(Clone)]
struct Correction {
    weights: Vec<Vector>,
    context: [usize; 2],
    selected: [usize; 4],
    inputs: Vector,
    score: f32,
}
impl Correction {
    fn new() -> Self {
        Self {
            weights: vec![[0.; WIDTH]; 32 * ROWS],
            context: [0; 2],
            selected: [0; 4],
            inputs: [0.; WIDTH],
            score: 0.,
        }
    }
    #[inline]
    fn predict(&mut self, k: usize, bit: usize, cur: usize, prior: u32, logits: [f32; 5]) -> u32 {
        let [p, t, g, d, l] = logits;
        let root = cur == 1 << bit;
        self.inputs[8..].copy_from_slice(&[
            1.,
            l * 0.25,
            (p - d) * 1.4,
            (t - d) * 2.,
            (g - d) * 3.,
            (d - l) * 4.,
            if root { l * 0.25 } else { 0. },
            (prior as f32 - 32768.) / 32768.,
        ]);
        let r = (k * 8 + bit) * ROWS;
        self.selected = [
            r,
            r + 1 + self.context[0],
            r + 17 + self.context[1],
            r + 33 + (cur & 15),
        ];
        let [a, b, c, d] = self.selected.map(|i| &self.weights[i]);
        let mut v = 0.;
        for i in 0..WIDTH {
            v += self.inputs[i] * (a[i] + b[i] + c[i] + d[i]);
        }
        let odds = prior as f32 * exp_det(v.clamp(-5., 5.));
        self.score = odds / (odds + (65536 - prior) as f32);
        ((self.score * 65536.) as u32).clamp(1, 65535)
    }
    #[inline]
    fn update(&mut self, k: usize, bit: u32, rate: f32) {
        let step = (bit as f32 - self.score) * if k >= 2 { rate * 0.5 } else { rate };
        for i in self.selected {
            adapt(&mut self.weights[i], &self.inputs, step, 3.);
        }
    }
}

#[derive(Clone)]
struct Tree {
    hist: Vec<Row>,
    offsets: [u8; 4],
    index: [usize; 4],
    paths: [Interval<u32>; 4],
    adjust: Correction,
}

impl Tree {
    fn new() -> Self {
        Self {
            hist: vec![Row::new(); 4 * 4 * 4 * 8],
            offsets: [0; 4],
            index: [0; 4],
            paths: [Interval::default(); 4],
            adjust: Correction::new(),
        }
    }

    fn prepare(&mut self, img: &Img, x: usize, y: usize, k: usize, p: usize, base: i32) {
        let g = guide(img, k, p);
        let at = |dx, dy| {
            let q = y.saturating_sub(dy) * img.w + x.saturating_sub(dx);
            if p == q {
                base - g
            } else {
                sample(img, k, q)
            }
        };
        // The preceding row chooses the horizontal tree, the preceding
        // column the vertical tree. Extend borders without peeking at X.
        let h = Basis::analyze([at(3, 1), at(2, 1), at(1, 1), at(0, 1)]);
        let v = Basis::analyze([at(1, 3), at(1, 2), at(1, 1), at(1, 0)]);
        let [dh, lh] = h.offsets([at(3, 0), at(2, 0), at(1, 0)]);
        let [dv, lv] = v.offsets([at(0, 3), at(0, 2), at(0, 1)]);
        self.offsets = [dh, dv, lh, lv].map(|o| (o + g) as u8);
        let ah = h.activity();
        let av = v.activity();
        let row = |i: usize, b: Basis, e: usize| ((k * 4 + i) * 4 + b.mask) * 8 + e;
        self.index = [row(0, h, ah), row(1, v, av), row(2, h, ah), row(3, v, av)];
        for path in &mut self.paths {
            path.reset();
        }
        let edge = if k >= 2 && x * y != 0 {
            bin(hh(img, 1, p))
        } else {
            ah.max(av)
        };
        self.adjust.context = [
            4 * h.mask + v.mask,
            4 * (edge / 2) + usize::from(x % 8 == 0) + 2 * usize::from(y % 8 == 0),
        ];
        let soft = |v: i32| v as f32 / (v.abs() + 2) as f32;
        self.adjust.inputs[4..8].copy_from_slice(&[
            soft(h.high[1]),
            soft(v.high[1]),
            soft(dh - dv),
            soft(ah as i32 - av as i32),
        ]);
    }
}

#[derive(Clone)]
struct Shared {
    table: Arc<Dictionary>,
    ctx: Context,
    paths: [Interval<u32>; 3],
    predicted: Option<usize>,
    active: bool,
    adjust: Correction,
}
impl Shared {
    fn new() -> Self {
        Self {
            table: Arc::new(Dictionary::new()),
            ctx: Context::default(),
            paths: [Interval::default(); 3],
            predicted: None,
            active: false,
            adjust: Correction::new(),
        }
    }
    fn prepare(&mut self, img: &Img, k: usize, p: usize, base: i32, inside: bool) {
        self.active = inside && self.table.ready;
        if !self.active {
            return;
        }
        let c = Context::new(img, k, p);
        let e = self.table.entries[c.slot()];
        let hit = e.key == c.key;
        self.predicted =
            hit.then(|| residual(c.offsets[0].wrapping_add(e.detail as u8), base) as usize);
        self.ctx = c;
        for path in &mut self.paths {
            path.reset();
        }
        self.adjust.context = [
            c.texture + 8 * usize::from(hit),
            (c.index[0] % 64) / 16 * 4 + c.index[0] % 8 / 2,
        ];
        let f = |o: u8| {
            let x = o.wrapping_sub(base as u8) as i8 as f32;
            x / (x.abs() + 2.)
        };
        self.adjust.inputs[4..8].copy_from_slice(&[
            f(c.offsets[0]),
            f(c.offsets[1]),
            f(c.offsets[2]),
            if hit { 1. } else { 0. },
        ]);
    }
}

#[derive(Clone)]
pub(super) struct Packets {
    // Extra weights only for the encoder's automatic comparison. Features
    // and dictionary lookups are evaluated once for both shared paths.
    pub(super) texture: Option<Box<super::texture::Models>>,
    standalone: Option<Correction>,
    tree: Option<Tree>,
    shared: Option<Shared>,
    k: usize,
    base: usize,
}
impl Packets {
    pub(super) fn new(mode: PacketMode) -> Self {
        Self {
            texture: None,
            standalone: (mode == PacketMode::Auto).then(Correction::new),
            tree: matches!(
                mode,
                PacketMode::Tree | PacketMode::Joint | PacketMode::Auto
            )
            .then(Tree::new),
            shared: matches!(
                mode,
                PacketMode::Shared | PacketMode::Joint | PacketMode::Auto
            )
            .then(Shared::new),
            k: 0,
            base: 0,
        }
    }
    pub(super) fn prepare(&mut self, img: &Img, x: usize, y: usize, k: usize, base: i32) {
        self.k = k;
        self.base = base as usize;
        if let Some(t) = &mut self.texture {
            t.prepare(img, x, y, k, base);
        }
        let p = y * img.w + x;
        if let Some(t) = &mut self.tree {
            t.prepare(img, x, y, k, p, base);
        }
        if let Some(s) = &mut self.shared {
            s.prepare(img, k, p, base, x > 0 && y > 0);
        }
    }
    #[inline]
    pub(super) fn predict(
        &mut self,
        prob: [u32; 5],
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> [u32; 3] {
        let logits = prob.map(|p| st[(p >> 4) as usize]);
        let mut prior = prob[4];
        if let Some(t) = &mut self.tree {
            for i in 0..4 {
                t.adjust.inputs[i] =
                    t.hist[t.index[i]].vote(&mut t.paths[i], self.base, t.offsets[i], bit, cur, st)
                        * 0.25;
            }
            prior = t.adjust.predict(self.k, bit, cur, prior, logits);
        }
        let tree = prior;
        let mut shared = prob[4];
        if let Some(s) = &mut self.shared {
            if s.active {
                for i in 0..3 {
                    s.adjust.inputs[i] = s.table.hist[s.ctx.index[i]].vote(
                        &mut s.paths[i],
                        self.base,
                        s.ctx.offsets[i],
                        bit,
                        cur,
                        st,
                    ) * 0.25;
                }
                s.adjust.inputs[3] = match s.predicted {
                    Some(rank) if ((256 + rank) >> (8 - bit)) == cur => {
                        if rank & (128 >> bit) != 0 {
                            2.
                        } else {
                            -2.
                        }
                    }
                    _ => 0.,
                };
                prior = s.adjust.predict(self.k, bit, cur, prior, logits);
                shared = if let Some(extra) = &mut self.standalone {
                    extra.context = s.adjust.context;
                    extra.inputs[..8].copy_from_slice(&s.adjust.inputs[..8]);
                    extra.predict(self.k, bit, cur, prob[4], logits)
                } else {
                    prior
                };
            }
        }
        // Non-auto decoding always takes the last probability. With only
        // one branch active it is exactly that branch's distribution.
        [tree, shared, prior]
    }
    #[inline]
    pub(super) fn update(&mut self, bit: u32) {
        if let Some(t) = &mut self.tree {
            t.adjust.update(self.k, bit, 0.0004);
        }
        if let Some(s) = &mut self.shared {
            if s.active {
                s.adjust.update(self.k, bit, 0.0003);
                if let Some(extra) = &mut self.standalone {
                    extra.update(self.k, bit, 0.0003);
                }
            }
        }
    }
    pub(super) fn observe(&mut self, value: u8) {
        if let Some(m) = &mut self.texture {
            m.observe(value);
        }
        if let Some(t) = &mut self.tree {
            for i in 0..4 {
                learn(&mut t.hist[t.index[i]], value.wrapping_sub(t.offsets[i]));
            }
        }
    }
    // Never train on a losing template trial. Include copied and skipped
    // samples too, exactly once after the image is fully reconstructed.
    pub(super) fn remember(&mut self, img: &Img, job: &Job) -> Result<(), String> {
        if let Some(m) = &mut self.texture {
            m.remember();
        }
        if let Some(s) = &mut self.shared {
            Arc::make_mut(&mut s.table).remember(img, job)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{Model, ModelKind, CONTEXTS};

    fn inverse([s, d]: [i32; 2]) -> [i32; 2] {
        let a = s - (d >> 1);
        [a, a + d]
    }

    #[test]
    fn every_packet_basis_and_signed_pair_is_reversible() {
        for a in -255..=255 {
            for b in -255..=255 {
                assert_eq!(inverse(lift(a, b)), [a, b]);
            }
        }
        let mut seen = 0u8;
        for i in 0..50000 {
            let mut v = std::array::from_fn(|k| (mix(4 * i + k as u32) % 511) as i32 - 255);
            if i % 4 == 0 {
                v[2] = v[0];
                v[3] = v[1];
            }
            let t = Basis::analyze(v);
            let [a, b, c, d] = v;
            let [l0, l1] = if t.mask & 1 != 0 {
                inverse(t.low)
            } else {
                t.low
            };
            let [h0, h1] = if t.mask & 2 != 0 {
                inverse(t.high)
            } else {
                t.high
            };
            assert_eq!(inverse([l0, h0]), [a, b]);
            assert_eq!(inverse([l1, h1]), [c, d]);
            let offset = t.offsets([a, b, c])[0];
            assert_eq!(d - offset, t.high[1]);
            seen |= 1 << t.mask;
        }
        assert_eq!(seen, 15);
    }

    #[test]
    fn dictionary_uses_commits_only_and_can_reuse_a_shifted_detail() {
        let job = Job::new();
        let mut first = Img::new(2, 2);
        first.v[1] = vec![30, 50, 5, 77];
        let mut shifted = Img::new(3, 2);
        shifted.v[1] = vec![0, 40, 60, 0, 15, 87];
        let mut m = Packets::new(PacketMode::Shared);
        let prob = [31267; 5];
        let st = Model::<CONTEXTS>::new(ModelKind::Region).st;
        m.prepare(&first, 1, 1, 1, 90);
        assert_eq!(m.predict(prob, 0, 1, st), [prob[4]; 3]);
        m.observe(77);
        let mut trial = m.clone();
        trial.remember(&first, &job).unwrap();
        trial.prepare(&shifted, 2, 1, 1, 60);
        let s = trial.shared.as_ref().unwrap();
        assert_eq!(s.predicted, Some(residual(87, 60) as usize));
        assert_eq!(
            s.table.hist[s.ctx.index[0]].mass(87, s.ctx.offsets[0], 1),
            1
        );
        assert!(!m.shared.as_ref().unwrap().table.ready);
        job.cancel();
        assert!(m.remember(&first, &job).is_err());
    }

    #[test]
    fn live_and_causal_packet_probabilities_match_with_skips_and_edges() {
        let st = Model::<CONTEXTS>::new(ModelKind::Region).st;
        let mut a = Packets::new(PacketMode::Auto);
        let mut b = a.clone();
        let mut single =
            [PacketMode::Tree, PacketMode::Shared, PacketMode::Joint].map(Packets::new);
        let job = Job::new();
        for (w, h) in [(8, 8), (1, 11), (7, 1), (23, 13), (1, 1)] {
            let mut full = Img::new(w, h);
            let mut partial = Img::new(w, h);
            for i in 0..w * h {
                for k in 0..4 {
                    full.v[k][i] = mix((4 * i + k + w) as u32) as u8;
                }
            }
            for i in 0..w * h {
                for k in 0..4 {
                    let value = full.v[k][i];
                    if i % 9 != 5 {
                        let base = [0, 1, 127, 254, 255][(i + k) % 5];
                        a.prepare(&full, i % w, i / w, k, base);
                        b.prepare(&partial, i % w, i / w, k, base);
                        for m in &mut single {
                            m.prepare(&partial, i % w, i / w, k, base);
                        }
                        let symbol = residual(value, base) + 256;
                        for bit in 0..8 {
                            if (i + bit) % 3 == 0 {
                                continue;
                            }
                            let prefix = (symbol >> (8 - bit)) as usize;
                            let prob = [32768, 10, 65000, 20000, [1, 37121, 65535][k % 3]];
                            let p = a.predict(prob, bit, prefix, st);
                            assert_eq!(p, b.predict(prob, bit, prefix, st));
                            assert!(p.into_iter().all(|v| (1..65536).contains(&v)));
                            let v = (symbol >> (7 - bit)) & 1;
                            a.update(v);
                            b.update(v);
                            for (oracle, model) in p.into_iter().zip(&mut single) {
                                assert_eq!(oracle, model.predict(prob, bit, prefix, st)[2]);
                                model.update(v);
                            }
                        }
                        a.observe(value);
                        b.observe(value);
                        for m in &mut single {
                            m.observe(value);
                        }
                    }
                    partial.v[k][i] = value;
                }
            }
            a.remember(&full, &job).unwrap();
            b.remember(&partial, &job).unwrap();
            for m in &mut single {
                m.remember(&partial, &job).unwrap();
            }
        }
    }
}
