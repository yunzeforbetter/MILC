//! Causal texture predictors. Only the resolved symbols of an accepted trial
//! survive the model fork. No sample from an unvisited channel is required.
use super::{
    chroma::Row,
    exp_det, ilog2, med, mix,
    probability::{adapt, Interval, Layer},
    residual, restore, Img,
};

mod distribution;
mod gamut;
mod learned;

pub(super) const TAGS: [&[u8; 4]; 8] = [
    b"MLC\x15", b"MLC\x16", b"MLC\x17", b"MLC\x18", b"MLC\x19", b"MLC\x1a", b"MLC\x1b", b"MLC\x1c",
];
pub(super) const NAMES: [&str; 8] = [
    "稀疏字典",
    "非局部",
    "深度条件",
    "区域择优",
    "离线预训练",
    "像素分布",
    "图集整数流",
    "已解出通道条件表",
];

#[derive(Clone, Copy, Default)]
struct Patch {
    // Offsets relative to a local median edge estimate, in A/G/R-G/B-G.
    shape: [i16; 8],
    anchor: i16,
    guide: i16,
    activity: usize,
    plane: usize,
}

impl Patch {
    fn read(img: &Img, x: usize, y: usize, k: usize, base: i32) -> Self {
        let p = y * img.w + x;
        let green = |q: usize| if k >= 2 { img.v[1][q] as i32 } else { 0 };
        let at = |dx: usize, dy: usize| {
            let q = y.saturating_sub(dy) * img.w + x.saturating_sub(dx);
            if q == p {
                base - green(p)
            } else {
                img.v[k][q] as i32 - green(q)
            }
        };
        let (w, n, nw) = (at(1, 0), at(0, 1), at(1, 1));
        let ne = if y > 0 && x + 1 < img.w {
            img.v[k][p - img.w + 1] as i32 - green(p - img.w + 1)
        } else {
            n
        };
        let a = med(w, n, nw);
        let shape = [w, n, nw, ne, at(2, 0), at(0, 2), at(2, 1), at(1, 2)].map(|v| (v - a) as i16);
        Self {
            shape,
            anchor: (a + green(p)) as i16,
            guide: green(p) as i16,
            activity: bin((w - nw).abs() + (n - nw).abs()),
            plane: k,
        }
    }
    #[inline]
    fn hash(&self, count: usize, coarse: bool) -> usize {
        let mut key = (self.plane + 1) as u32;
        for &v in &self.shape[..count] {
            let code = if coarse {
                i32::from(v.signum()) * ilog2(v.unsigned_abs() as u32)
            } else {
                v as i32
            };
            key = key.wrapping_mul(1031).wrapping_add((code + 512) as u32);
        }
        mix(key) as usize
    }
}
#[inline]
fn bin(n: i32) -> usize {
    (ilog2(n.unsigned_abs()) as usize).min(7)
}
#[inline]
fn distance(a: &[i16; 8], b: &[i16; 8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&u, &v)| i32::from(u.abs_diff(v)))
        .sum()
}
#[inline]
fn rank(value: i32, base: i32) -> usize {
    residual(value.clamp(0, 255) as u8, base) as usize
}
#[inline]
fn vote(r: usize, bit: usize, cur: usize) -> f32 {
    if (256 + r) >> (8 - bit) != cur {
        0.
    } else if r & (128 >> bit) != 0 {
        1.
    } else {
        -1.
    }
}
#[inline]
fn adjust(prior: u32, delta: f32) -> u32 {
    let odds = prior as f32 * exp_det(delta.clamp(-5., 5.));
    ((65536. * odds / (odds + (65536 - prior) as f32)) as u32).clamp(1, 65535)
}

// Two centroids per coarse gradient bucket. A one-sparse code activates
// the nearest atom, or replaces the weaker one when neither is close.
#[derive(Clone, Copy, Default)]
struct Atom {
    shape: [i16; 8],
    offset: i16,
    last: i16,
    hits: u8,
    dispersion: u16,
}
impl Atom {
    fn learn(&mut self, patch: Patch, value: u8, fresh: bool) {
        let v = i16::from(value) - patch.anchor;
        if fresh {
            *self = Self {
                shape: patch.shape,
                offset: v,
                last: v,
                hits: 1,
                dispersion: 0,
            };
            return;
        }
        self.hits = self.hits.saturating_add(1);
        let n = self.hits.min(16) as i16;
        for (u, t) in self.shape.iter_mut().zip(patch.shape) {
            *u += (t - *u) / n;
        }
        let d = v - self.offset;
        self.dispersion =
            ((self.dispersion as i16) + (d.abs() - self.dispersion as i16) / n) as u16;
        self.offset += (d + d.signum() * (n / 2)) / n;
        self.last = v;
    }
}

#[derive(Clone)]
struct Dictionary {
    pairs: Vec<[Atom; 2]>,
    index: usize,
    slot: usize,
    fresh: bool,
    ranks: [usize; 3],
    confidence: f32,
    group: usize,
    row: usize,
    hist: Vec<Row>,
    path: Interval<u32>,
    shift: u8,
    head: Head,
}
const SIZE: usize = 4096;
impl Dictionary {
    fn new() -> Self {
        Self {
            pairs: vec![[Atom::default(); 2]; 4 * SIZE],
            index: 0,
            slot: 0,
            fresh: false,
            ranks: [0; 3],
            confidence: 0.,
            group: 0,
            row: 0,
            hist: vec![Row::new(); 4 * 128],
            path: Interval::default(),
            shift: 0,
            head: Head::new(),
        }
    }
    fn prepare(&mut self, p: Patch, base: i32) {
        self.index = p.plane * SIZE + (p.hash(4, true) & (SIZE - 1));
        let pair = &self.pairs[self.index];
        let d = pair.map(|a| {
            if a.hits == 0 {
                i32::MAX
            } else {
                distance(&a.shape, &p.shape)
            }
        });
        self.slot = usize::from(d[1] < d[0]);
        let best = d[self.slot];
        let a = pair[self.slot];
        self.fresh = best > (6 + (1 << p.activity));
        if self.fresh {
            self.slot = usize::from(pair[1].hits < pair[0].hits);
        }
        let anchor = p.anchor as i32;
        self.confidence = if self.fresh {
            0.
        } else {
            8. / (8 + best + 2 * a.dispersion as i32) as f32
        };
        self.ranks =
            [anchor, anchor + a.offset as i32, anchor + a.last as i32].map(|v| rank(v, base));
        self.group = p.activity + 8 * usize::from(!self.fresh);
        self.shift = if self.fresh {
            anchor
        } else {
            anchor + a.offset as i32
        } as u8;
        let orient = usize::from(p.shape[0].abs() > p.shape[1].abs());
        self.row = p.plane * 128
            + self.group * 8
            + orient * 4
            + if self.fresh {
                bin(p.shape[3] as i32) / 2
            } else {
                bin(a.dispersion as i32) / 2
            };
        self.path.reset();
    }
    fn predict(
        &mut self,
        p: Patch,
        base: i32,
        prior: u32,
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> u32 {
        let [a, b, c] = self.ranks.map(|r| vote(r, bit, cur));
        let scale = self.confidence;
        let empirical =
            self.hist[self.row].vote(&mut self.path, base as usize, self.shift, bit, cur, st);
        let l = st[(prior >> 4) as usize];
        self.head.predict(
            p.plane * 8 + bit,
            self.group,
            prior,
            [
                empirical * 0.32,
                b * scale,
                c * scale,
                a,
                scale,
                scale * l * 0.4,
                1.,
                l * 0.35,
            ],
        )
    }
    fn observe(&mut self, p: Patch, value: u8) {
        self.pairs[self.index][self.slot].learn(p, value, self.fresh);
        learn(&mut self.hist[self.row], value.wrapping_sub(self.shift));
    }
}
#[inline]
fn learn(row: &mut Row, v: u8) {
    if row.full() {
        row.halve()
    }
    row.change(v, 1);
}

#[derive(Clone)]
struct Head {
    weights: Vec<[f32; 8]>,
    group: usize,
    row: usize,
    x: [f32; 8],
    q: u32,
}
impl Head {
    fn new() -> Self {
        Self {
            weights: vec![[0.; 8]; 32 * 17],
            group: 0,
            row: 0,
            x: [0.; 8],
            q: 0,
        }
    }
    #[inline]
    fn predict(&mut self, group: usize, context: usize, prior: u32, x: [f32; 8]) -> u32 {
        self.x = x;
        self.group = group * 17;
        self.row = self.group + 1 + context;
        let mut d = 0.;
        for (i, v) in x.into_iter().enumerate() {
            d += v * (self.weights[self.group][i] + self.weights[self.row][i]);
        }
        self.q = adjust(prior, d);
        self.q
    }
    #[inline]
    fn update(&mut self, bit: u32) {
        let e = bit as f32 - self.q as f32 / 65536.;
        adapt(&mut self.weights[self.group], &self.x, e * 0.0004, 4.);
        adapt(&mut self.weights[self.row], &self.x, e * 0.0012, 4.);
    }
}

// Exemplar matching. The short hash proposes approximate matches, the
// long hash tracks exact continuations. A third bank is frozen per image
// so frequent textures in the current frame cannot evict the whole atlas.
const SLOTS: usize = 8192;
#[derive(Clone, Copy, Default)]
struct Exemplar {
    shape: [i16; 8],
    anchor: i16,
    value: u8,
    valid: bool,
}
#[derive(Clone)]
struct Nonlocal {
    banks: Vec<Exemplar>,
    keys: [usize; 3],
    ranks: [usize; 3],
    quality: f32,
    group: usize,
    exact: bool,
    head: Head,
}
impl Nonlocal {
    fn new() -> Self {
        Self {
            banks: vec![Exemplar::default(); 3 * 4 * SLOTS],
            keys: [0; 3],
            ranks: [0; 3],
            quality: 0.,
            group: 0,
            exact: false,
            head: Head::new(),
        }
    }
    fn remember(&mut self) {
        // Keep the latest sample of each long key across image boundaries.
        self.banks.copy_within(4 * SLOTS..8 * SLOTS, 8 * SLOTS);
    }
    fn prepare(&mut self, p: Patch, base: i32) {
        let lo = p.plane * SLOTS;
        let exact = lo + (p.hash(7, false) & (SLOTS - 1));
        self.keys = [
            lo + (p.hash(5, true) & (SLOTS - 1)),
            exact + 4 * SLOTS,
            exact + 8 * SLOTS,
        ];
        let mut score = i32::MAX;
        let mut best = Exemplar::default();
        let mut bank = 0;
        for (id, i) in self.keys.into_iter().enumerate() {
            let a = self.banks[i];
            if !a.valid {
                continue;
            }
            let d =
                distance(&a.shape, &p.shape) * 4 + i32::from(p.anchor.abs_diff(a.anchor)).min(32);
            if d < score {
                best = a;
                score = d;
                bank = id;
            }
        }
        self.quality = if best.valid {
            32. / (32 + score) as f32
        } else {
            0.
        };
        self.exact = score == 0;
        self.group = bin(score) + 8 * usize::from(bank == 2);
        let v = best.value as i32;
        self.ranks = [
            v,
            v + i32::from(p.anchor - best.anchor),
            v + i32::from(p.anchor - best.anchor) / 2,
        ]
        .map(|v| rank(v, base));
    }
    fn predict(&mut self, p: Patch, prior: u32, bit: usize, cur: usize, st: &[f32; 4096]) -> u32 {
        let [a, b, c] = self.ranks.map(|r| vote(r, bit, cur) * self.quality);
        let l = st[(prior >> 4) as usize] * 0.35;
        let hit = if self.exact { 1. } else { 0. };
        self.head.predict(
            p.plane * 8 + bit,
            self.group,
            prior,
            [
                a,
                b,
                c,
                a * hit,
                hit * l,
                hit,
                self.quality,
                l * self.quality,
            ],
        )
    }
    fn observe(&mut self, p: Patch, value: u8) {
        let item = Exemplar {
            shape: p.shape,
            anchor: p.anchor,
            value,
            valid: true,
        };
        self.banks[self.keys[0]] = item;
        self.banks[self.keys[1]] = item;
    }
}

// Four dilated causal neighbourhoods. Each predicts a centre in the
// lifted colour plane and an empirical distribution around that centre.
// A gated hidden layer and a fusion layer are fitted to each observed bit.
#[derive(Clone)]
struct Conditional {
    hist: Vec<Row>,
    paths: [Interval<u32>; 4],
    indices: [usize; 4],
    centres: [u8; 4],
    gates: [usize; 4],
    hidden: Vec<[f32; 24]>,
    output: Vec<[f32; 8]>,
    net: Layer,
    input: [f32; 24],
    phase: usize,
}
impl Conditional {
    fn new() -> Self {
        Self {
            hist: vec![Row::new(); 4 * 4 * 64],
            paths: [Interval::default(); 4],
            indices: [0; 4],
            centres: [0; 4],
            gates: [0; 4],
            hidden: vec![[0.; 24]; 32 * 4 * 32],
            output: vec![[0.; 8]; 32 * 8],
            net: Layer::default(),
            input: [0.; 24],
            phase: 0,
        }
    }
    fn prepare(&mut self, img: &Img, x: usize, y: usize, p: Patch, base: i32) {
        let k = p.plane;
        let pos = y * img.w + x;
        let g = p.guide as i32;
        let at = |u: usize, v: usize| {
            let q = v * img.w + u;
            if q == pos {
                base - g
            } else {
                img.v[k][q] as i32 - if k >= 2 { img.v[1][q] as i32 } else { 0 }
            }
        };
        let soft = |v: i32| v as f32 / (v.abs() + 3) as f32;
        let mut scales = [0; 4];
        for (j, d) in [1, 2, 4, 8].into_iter().enumerate() {
            let (l, t) = (x.saturating_sub(d), y.saturating_sub(d));
            let (w, n, nw) = (at(l, y), at(x, t), at(l, t));
            let ne = if y > 0 {
                at((x + d).min(img.w - 1), t)
            } else {
                n
            };
            let (h, v) = ((n - nw).abs() + (ne - n).abs(), (w - nw).abs() * 2);
            let level = bin(h + v);
            scales[j] = level;
            let phase = usize::from(x % d == 0) + 2 * usize::from(y % d == 0);
            let centre = match j {
                0 => w + n - nw,
                1 => (w + n + 1) / 2,
                2 => {
                    if h > v {
                        n
                    } else {
                        w
                    }
                }
                _ => med(w, n, nw),
            } + g;
            self.centres[j] = centre as u8;
            self.indices[j] = (k * 4 + j) * 64
                + level * 8
                + match j {
                    0 => bin((w - n).abs()),
                    1 => p.activity,
                    2 => 2 * phase + usize::from(h > v),
                    _ => {
                        if k >= 2 {
                            (g / 32) as usize
                        } else {
                            p.activity
                        }
                    }
                };
            self.paths[j].reset();
            self.input[j + 8] = soft(centre - base);
            self.input[j + 12] = soft(h - v);
        }
        self.phase = (x & 1) + 2 * (y & 1);
        let phase8 = usize::from(x % 8 == 0) + 2 * usize::from(y % 8 == 0);
        self.gates = [
            scales[0] * 4 + self.phase,
            scales[1] * 4 + scales[0] / 2,
            scales[2] * 4 + phase8,
            scales[3] * 4 + scales[0] / 2,
        ];
        self.input[16] = soft((p.anchor as i32) - base);
        self.input[17] = soft(g - base);
        self.input[18] = soft(base.min(255 - base));
        self.input[19] = soft(scales[0] as i32 - scales[3] as i32);
    }
    #[inline]
    fn predict(
        &mut self,
        p: Patch,
        base: i32,
        priors: [u32; 3],
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> u32 {
        let [joint, dict, source] = priors.map(|u| st[(u >> 4) as usize]);
        let start = (cur << (8 - bit)) - 256;
        let half = 128 >> bit;
        for j in 0..4 {
            self.input[j] = self.hist[self.indices[j]].vote(
                &mut self.paths[j],
                base as usize,
                self.centres[j],
                bit,
                cur,
                st,
            ) * 0.28;
            let c = self.centres[j] as i32;
            self.input[j + 4] = if bit == 7 {
                let a = (restore(start as u32, base) as i32 - c).abs();
                let b = (restore(start as u32 + 1, base) as i32 - c).abs();
                (a - b) as f32 / (a + b + 1) as f32
            } else {
                let v = 2 * (base - c).abs() - (start + half) as i32;
                v as f32 / (v.abs() + half as i32 + 1) as f32
            };
        }
        self.input[20..].copy_from_slice(&[
            source * 0.35,
            1.,
            (dict - joint) * 3.,
            (source - dict) * 3.,
        ]);
        let group = p.plane * 8 + bit;
        let rows = std::array::from_fn(|j| (group * 4 + j) * 32 + self.gates[j]);
        self.net
            .predict(&self.hidden, rows, &self.input, source, 5.);
        self.net.fuse(
            &self.output,
            group * 8 + self.phase * 2 + usize::from(start != 0),
            source,
            [1., source * 0.3, self.input[0], self.input[1]],
        )
    }
    fn update(&mut self, bit: u32) {
        self.net.update(
            bit,
            &self.input,
            &mut self.hidden,
            &mut self.output,
            0.003,
            4.,
        );
    }
    fn observe(&mut self, v: u8) {
        for j in 0..4 {
            learn(
                &mut self.hist[self.indices[j]],
                v.wrapping_sub(self.centres[j]),
            );
        }
    }
}

// A fixed-share posterior over five arithmetic models for each combination
// of colour plane and local class. Keep a small prior on dormant models:
// an image can change style midway through a shard.
#[derive(Clone)]
struct Regions {
    weights: [[f32; 5]; 16],
    row: usize,
    last: [u32; 5],
}
impl Regions {
    fn new() -> Self {
        Self {
            weights: [[0.08, 0.12, 0.12, 0.18, 0.50]; 16],
            row: 0,
            last: [0; 5],
        }
    }
    fn prepare(&mut self, p: Patch) {
        let [w, n, nw, ne, ww, nn, _, _] = p.shape.map(i32::from);
        let u = (n - nw).abs() + (n - ne).abs() + (w - ww).abs();
        let v = (w - nw).abs() + (n - nn).abs() + (w - ne).abs();
        let rough = (w - ww).abs() + (n - nn).abs() + (n - ne).abs();
        let class = if u + v <= 4 {
            0
        } else if u.max(v) > u.min(v) * 3 + 4 {
            1
        } else if rough > 80 {
            3
        } else {
            2
        };
        self.row = p.plane * 4 + class;
    }
    fn predict(&mut self, probs: [u32; 5]) -> u32 {
        self.last = probs;
        let mut sum = 0.;
        for (w, q) in self.weights[self.row].iter().zip(probs) {
            sum += w * q as f32;
        }
        ((sum + 0.5) as u32).clamp(1, 65535)
    }
    fn update(&mut self, bit: u32) {
        let weights = &mut self.weights[self.row];
        let mut sum = 0.;
        for (w, q) in weights.iter_mut().zip(self.last) {
            *w *= if bit == 1 { q } else { 65536 - q } as f32;
            sum += *w;
        }
        for w in weights {
            *w = (*w / sum) * (1. - 1. / 8192.) + 1. / 40960.;
        }
    }
}

#[derive(Clone)]
pub(super) struct Models {
    patch: Patch,
    base: i32,
    dictionary: Dictionary,
    remote: Option<Nonlocal>,
    conditional: Option<Conditional>,
    regions: Option<Regions>,
    learned: Option<Box<learned::Learned>>,
    direct: Option<Box<distribution::Direct>>,
}
impl Models {
    // Decoder instantiates the selected prefix only. Encoder measures all
    // enabled prefixes on the same sequence of logical residuals.
    pub(super) fn new(count: usize) -> Self {
        Self {
            patch: Patch::default(),
            base: 0,
            dictionary: Dictionary::new(),
            remote: (count >= 2).then(Nonlocal::new),
            conditional: (count >= 3).then(Conditional::new),
            regions: (count >= 4).then(Regions::new),
            learned: (count >= 5).then(|| Box::new(learned::Learned::new())),
            direct: (count >= 6).then(|| Box::new(distribution::Direct::new(count >= 7, count >= 8))),
        }
    }
    pub(super) fn precompute(&mut self, img: &Img, job: &crate::job::Job) -> Result<(), String> {
        if let Some(m) = &mut self.learned {
            m.precompute(img, job)?;
        }
        Ok(())
    }
    pub(super) fn prepare(&mut self, img: &Img, x: usize, y: usize, k: usize, base: i32) {
        let p = Patch::read(img, x, y, k, base);
        self.patch = p;
        self.base = base;
        self.dictionary.prepare(p, base);
        if let Some(m) = &mut self.remote {
            m.prepare(p, base);
        }
        if let Some(m) = &mut self.conditional {
            m.prepare(img, x, y, p, base);
        }
        if let Some(m) = &mut self.regions {
            m.prepare(p);
        }
        if let Some(m) = &mut self.learned {
            m.prepare(img, x, y, p);
            if let Some(d) = &mut self.direct {
                d.prepare(img, x, y, p, m.estimate());
            }
        }
    }
    pub(super) fn predict(
        &mut self,
        tree: u32,
        joint: u32,
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> [u32; 8] {
        let p = self.patch;
        let d = self.dictionary.predict(p, self.base, joint, bit, cur, st);
        let n = self
            .remote
            .as_mut()
            .map_or(d, |m| m.predict(p, d, bit, cur, st));
        let h = self
            .conditional
            .as_mut()
            .map_or(n, |m| m.predict(p, self.base, [joint, d, n], bit, cur, st));
        let r = self
            .regions
            .as_mut()
            .map_or(h, |m| m.predict([tree, joint, d, n, h]));
        let f = self
            .learned
            .as_mut()
            .map_or(r, |m| m.predict(p.plane, self.base, h, bit, cur, st));
        let [px, atlas, conditional] = self
            .direct
            .as_mut()
            .map_or([f; 3], |m| m.predict(self.base as usize, f, bit, cur, st));
        [d, n, h, r, f, px, atlas, conditional]
    }
    pub(super) fn update(&mut self, bit: u32) {
        self.dictionary.head.update(bit);
        if let Some(m) = &mut self.remote {
            m.head.update(bit);
        }
        if let Some(m) = &mut self.conditional {
            m.update(bit);
        }
        if let Some(m) = &mut self.learned {
            m.update(bit);
        }
        if let Some(m) = &mut self.direct {
            m.update(bit);
        }
        if let Some(m) = &mut self.regions {
            m.update(bit);
        }
    }
    pub(super) fn observe(&mut self, value: u8) {
        self.dictionary.observe(self.patch, value);
        if let Some(m) = &mut self.remote {
            m.observe(self.patch, value);
        }
        if let Some(m) = &mut self.conditional {
            m.observe(value);
        }
        if let Some(m) = &mut self.learned {
            m.observe(value);
        }
        if let Some(m) = &mut self.direct {
            m.observe(value);
        }
    }
    pub(super) fn remember(&mut self) {
        if let Some(m) = &mut self.remote {
            m.remember();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{Model, ModelKind, CONTEXTS};
    #[test]
    fn changing_future_pixels_and_channels_never_changes_a_prediction() {
        let mut full = Img::new(19, 13);
        let mut partial = Img::new(19, 13);
        let st = Model::<CONTEXTS>::new(ModelKind::Adaptive).st;
        let mut live = Models::new(TAGS.len());
        let mut causal = live.clone();
        for frame in 0..2 {
            for k in 0..4 {
                for (pos, v) in full.v[k].iter_mut().enumerate() {
                    *v = mix((pos * 4 + k + frame) as u32) as u8;
                }
                partial.v[k].fill(0x55);
            }
            for pos in 0..full.w * full.h {
                for k in 0..4 {
                    let base = ((pos * 19 + k) & 255) as i32;
                    let value = full.v[k][pos];
                    live.prepare(&full, pos % 19, pos / 19, k, base);
                    causal.prepare(&partial, pos % 19, pos / 19, k, base);
                    let r = residual(value, base);
                    let mut cur = 1;
                    for b in 0..8 {
                        let v = (r >> (7 - b)) & 1;
                        let a = live.predict(16384, 28511, b, cur, st);
                        assert_eq!(a, causal.predict(16384, 28511, b, cur, st));
                        assert!(a.into_iter().all(|n| (1..65536).contains(&n)));
                        live.update(v);
                        causal.update(v);
                        cur = cur * 2 + v as usize;
                    }
                    live.observe(value);
                    causal.observe(value);
                    partial.v[k][pos] = value;
                }
            }
            live.remember();
            causal.remember();
        }
    }

    #[test]
    fn frozen_exemplar_survives_current_frame_bucket_eviction() {
        let mut bank = Nonlocal::new();
        let p = Patch {
            plane: 2,
            anchor: 100,
            ..Default::default()
        };
        bank.prepare(p, 100);
        bank.observe(p, 121);
        bank.remember();
        let q = Patch { anchor: 170, ..p };
        bank.prepare(q, 100);
        bank.observe(q, 255);
        bank.prepare(p, 100);
        assert!(bank.exact);
        assert_eq!(bank.group, 8);
        assert_eq!(bank.ranks[0], rank(121, 100));
    }
}
