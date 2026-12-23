//! Cross-image attention. Only the encoder sees future pixels during
//! retrieval. The decoder receives bounded backward references and a
//! quarter-turn, never descriptors, weights, or a device-dependent score.
use super::{
    neural::{Codes, Patch},
    Job, RgbaImage, Tables,
};
type Pixel = [u8; 4];
type Descriptor = [u8; 432];
pub(super) const SEARCH: u8 = 1;
pub(super) const BASE: u8 = 2;
pub(super) const ALL: u8 = SEARCH | BASE;
const BATCH: usize = 512;
const OVERLAP: usize = 128;
const BAD: &str = "跨图注意力参考无效";

#[derive(Default, Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Link {
    back: usize,
    turn: usize,
}
pub(super) type Plan = [Link; 2];

fn turn(x: usize, y: usize, w: usize, h: usize, r: usize) -> (usize, usize) {
    match r {
        0 => (x, y),
        1 => (h - 1 - y, x),
        2 => (w - 1 - x, h - 1 - y),
        _ => (y, w - 1 - x),
    }
}
#[inline]
fn pixel(img: &RgbaImage, i: usize) -> Pixel {
    img.px[4 * i..4 * i + 4].try_into().unwrap()
}
// Pixel-centre nearest sampling has a single integer definition on both sides.
#[inline]
fn projected(img: &RgbaImage, x: usize, y: usize, w: usize, h: usize, r: usize) -> Pixel {
    let (mut u, mut v) = turn(x, y, w, h, r);
    let (a, b) = if r & 1 == 0 { (w, h) } else { (h, w) };
    if a != img.w as usize {
        u = (((2 * u + 1) as u64 * img.w as u64) / (2 * a) as u64) as usize;
    }
    if b != img.h as usize {
        v = (((2 * v + 1) as u64 * img.h as u64) / (2 * b) as u64) as usize;
    }
    pixel(img, v * img.w as usize + u)
}

// Pool contour density and coverage. Indexed PNGs may be carried as
// opaque grayscale ranks, so no numeric palette ordering is assumed.
fn descriptor(img: &RgbaImage, job: &Job) -> Result<Descriptor, String> {
    let (w, h) = (img.w as usize, img.h as usize);
    let mut bins = [[0u32; 3]; 224];
    let bg = pixel(img, 0);
    for y in 0..h {
        if y % 128 == 0 {
            job.check()?;
        }
        for x in 0..w {
            let i = y * w + x;
            let p = pixel(img, i);
            let edge = u32::from(x > 0 && p != pixel(img, i - 1))
                + u32::from(y > 0 && p != pixel(img, i - w));
            let mask = u32::from(p != bg) + u32::from(p[3] != 0);
            for (off, n) in [(0, 12), (144, 8), (208, 4)] {
                let bin = &mut bins[off + (y * n / h) * n + x * n / w];
                bin[0] += edge;
                bin[1] += mask;
                bin[2] += 1;
            }
        }
    }
    let mut f = [0; 432];
    for (i, [e, m, n]) in bins.into_iter().enumerate() {
        f[i] = (e * 127 / n.max(1)) as u8;
        if i < 208 {
            f[224 + i] = (m * 90 / n.max(1)) as u8;
        }
    }
    Ok(f)
}
// The descriptor pyramid is deterministic. Train a tiny ranking head on
// fine edge overlaps already measured in this shard. The head only affects
// reference choice, never decoding. Both layers use fixed-point arithmetic.
#[derive(Clone)]
struct Ranker {
    hidden: [[i32; 8]; 8],
    out: [i32; 8],
}
impl Default for Ranker {
    fn default() -> Self {
        Self {
            hidden: std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 4096 } else { 0 })),
            out: [512; 8],
        }
    }
}
impl Ranker {
    fn predict(&self, x: [i32; 8]) -> (i32, [i32; 8]) {
        let dot = |a: [i32; 8], v: [i32; 8]| a.iter().zip(v).map(|(i, j)| i * j).sum::<i32>() >> 12;
        let h = self.hidden.map(|row| dot(row, x).clamp(0, 256));
        (dot(self.out, h).clamp(0, 256), h)
    }
    fn learn(&mut self, x: [i32; 8], h: [i32; 8], err: i32) {
        for ((row, w), a) in self.hidden.iter_mut().zip(&mut self.out).zip(h) {
            if a > 0 && a < 256 {
                let delta = err * *w;
                for (weight, f) in row.iter_mut().zip(x) {
                    *weight = (*weight + ((delta * f + (1 << 21)) >> 22)).clamp(-8192, 8192);
                }
            }
            *w = (*w + ((err * a + (1 << 10)) >> 11)).clamp(-8192, 8192);
        }
    }
}
fn compare_levels(a: &Descriptor, b: &Descriptor, r: usize) -> (i32, [i32; 8]) {
    let mut diff = [0i32; 5];
    let mut energy = [0i32; 3];
    for (level, (off, n)) in [(0, 12), (144, 8), (208, 4)].into_iter().enumerate() {
        for y in 0..n {
            for x in 0..n {
                let (u, v) = turn(x, y, n, n, r);
                let (i, j) = (off + y * n + x, off + v * n + u);
                diff[level] += a[i].abs_diff(b[j]) as i32;
                energy[level] += a[i] as i32 + b[j] as i32;
                if i < 208 {
                    diff[level + 3] += a[224 + i].abs_diff(b[224 + j]) as i32;
                }
            }
        }
    }
    let mut x = [0; 8];
    for (j, n) in [144, 64, 16, 144, 64].into_iter().enumerate() {
        x[j] = 256 - (diff[j] * 4 / n).min(256);
    }
    for i in 0..3 {
        x[5 + i] = 256 - 256 * diff[i] / energy[i].max(1);
    }
    (diff.iter().sum::<i32>(), x)
}
fn distance(a: &Descriptor, b: &Descriptor) -> u32 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as u32).sum()
}
// The shortlist combines coarse descriptor matches with recent frames.
// Re-rank using rotated descriptors and a finer grid of colour boundaries.
fn refine(a: &RgbaImage, b: &RgbaImage, r: usize) -> (usize, usize) {
    let (w, h) = (a.w as usize, a.h as usize);
    let mut agree = 0;
    let mut union = 0;
    for by in 0..h.min(24) {
        let y = (2 * by + 1) * h / (2 * h.min(24));
        for bx in 0..w.min(24) {
            let x = (2 * bx + 1) * w / (2 * w.min(24));
            let u = pixel(a, y * w + x);
            let v = projected(b, x, y, w, h, r);
            let test = |xx, yy| {
                let l = u != pixel(a, yy * w + xx);
                let t = v != projected(b, xx, yy, w, h, r);
                (usize::from(l && t), usize::from(l || t))
            };
            if x > 0 {
                let (p, q) = test(x - 1, y);
                agree += p;
                union += q;
            }
            if y > 0 {
                let (p, q) = test(x, y - 1);
                agree += p;
                union += q;
            }
        }
    }
    (agree, union)
}
pub(super) fn searchable(img: &RgbaImage) -> bool {
    img.px.len() >= 4 * 512
}
pub(super) fn plan(frames: &[RgbaImage], job: &Job) -> Result<Vec<Plan>, String> {
    let start = std::time::Instant::now();
    let features = frames
        .iter()
        .map(|img| descriptor(img, job))
        .collect::<Result<Vec<_>, _>>()?;
    let mut result = vec![Plan::default(); frames.len()];
    let mut batches = 0;
    let mut ranker = Ranker::default();
    let mut first = 0;
    let mut backend = job.matcher.as_deref();
    while first < frames.len() {
        job.check()?;
        let lo = first.saturating_sub(OVERLAP);
        let end = (lo + BATCH).min(frames.len());
        let part = &features[lo..end];
        let count = part.len();
        let matrix = if let Some(device) = backend.filter(|_| count >= 64) {
            match device.distances(part) {
                Ok(data) if data.len() == count * count => {
                    batches += 1;
                    Some(data)
                }
                other => {
                    let e = other.err().unwrap_or_else(|| "矩阵长度错误".into());
                    job.log(format!("图块差分 注意力设备匹配失败，回退 CPU，{e}"));
                    backend = None;
                    None
                }
            }
        } else {
            None
        };
        for i in first..end {
            job.check()?;
            let f = &features[i];
            // Reference indices can dominate very small sprites.
            if !searchable(&frames[i]) {
                continue;
            }
            let mut shortlist: Vec<_> = (lo..i)
                .map(|j| {
                    let d = matrix.as_ref().map_or_else(
                        || distance(f, &features[j]),
                        |m| m[(i - lo) * count + j - lo],
                    );
                    (d, i - j)
                })
                .collect();
            if shortlist.len() > 6 {
                shortlist.select_nth_unstable(6);
                shortlist.truncate(6);
            }
            for back in 1..=3.min(i - lo) {
                if !shortlist.iter().any(|x| x.1 == back) {
                    shortlist.push((distance(f, &features[i - back]), back));
                }
            }
            let mut ranked = Vec::new();
            shortlist.sort_unstable();
            for (_, back) in shortlist {
                let g = &features[i - back];
                let (_, r, pred, x, h) = (0..4)
                    .map(|r| {
                        let (d, x) = compare_levels(f, g, r);
                        let (pred, h) = ranker.predict(x);
                        (d - 32 * pred, r, pred, x, h)
                    })
                    .min()
                    .unwrap();
                let (hits, n) = refine(&frames[i], &frames[i - back], r);
                let label = (hits * 256 / (n + 3)) as i32;
                if n >= 8 {
                    ranker.learn(x, h, label - pred);
                }
                if hits >= 6 && 5 * hits >= n {
                    let score = 16 * label + pred;
                    ranked.push((std::cmp::Reverse(score), back, r));
                }
            }
            ranked.sort_unstable();
            for (dst, (_, back, turn)) in result[i].iter_mut().zip(ranked) {
                *dst = Link { back, turn };
            }
        }
        first = end;
    }
    let links = result.iter().flatten().filter(|l| l.back != 0).count();
    let rotations = result.iter().flatten().filter(|l| l.turn != 0).count();
    job.log(format!(
        "图块差分 注意力检索 {} 帧，引用 {links}，旋转 {rotations}，设备 {batches} 批，耗时 {} ms",
        frames.len(),
        start.elapsed().as_millis()
    ));
    Ok(result)
}

// Two transmitted keys and the existing motion/near-frame key are
// attended to at every spatial copy decision. Use the causal left and
// upper neighbours as the query, with online local reliability weights.
#[derive(Clone, Copy, Default)]
struct Vote {
    shape: u8,  // centre equals the left/up pixel in this reference
    actual: u8, // centre equals the target's known left/up pixel
    strength: i32,
}
const SIZE: usize = 1 << 16;
pub(super) struct Focus {
    pub(super) mode: u8,
    pub(super) latent: Option<Box<super::latent::Model>>,
    plans: std::vec::IntoIter<Plan>,
    refs: Plan,
    meta: [u16; 32],
    dims: (usize, usize),
    pos: usize,
    votes: [Vote; 3],
    above: Vec<[i8; 3]>,
    left: [i8; 3],
    // Spatially indexed base layer of learned copy distributions.
    base: Vec<(u64, u16)>,
    counts: Vec<u16>,
    weights: Vec<[i16; 8]>,
    trust: [u32; 64],
    pub(super) decisions: usize,
}
impl Focus {
    pub(super) fn new(mode: u8, plans: Vec<Plan>) -> Self {
        Self {
            mode,
            latent: None,
            plans: plans.into_iter(),
            refs: Plan::default(),
            meta: [0; 32],
            dims: (0, 0),
            pos: 0,
            votes: [Vote::default(); 3],
            above: vec![],
            left: [0; 3],
            base: vec![(0, 0); if mode & BASE != 0 { SIZE * 2 } else { 0 }],
            counts: vec![0; SIZE * 6],
            weights: vec![[0; 8]; 1024],
            trust: [32768; 64],
            decisions: 0,
        }
    }
    fn bit<C: Codes>(&mut self, c: &mut C, ctx: usize, b: bool) -> bool {
        let s = &mut self.meta[ctx];
        let p =
            (4 * (*s >> 8) as u32 + 1) * 65536 / (4 * ((*s & 255) as u32 + (*s >> 8) as u32) + 2);
        let y = c.side(b as u32, p);
        *s = super::next(*s, y);
        y != 0
    }
    pub(super) fn begin<C: Codes, const WRITE: bool>(
        &mut self,
        c: &mut C,
        w: usize,
        h: usize,
        n: usize,
    ) -> Result<(), String> {
        self.dims = (w, h);
        if let Some(m) = self.latent.as_mut().and_then(|l| l.lift.as_mut()) {
            m.begin(w, h);
        }
        self.above.clear();
        self.above.resize(w.min(SIZE), [0; 3]);
        self.left = [0; 3];
        self.refs = Plan::default();
        if self.mode & SEARCH == 0 {
            return Ok(());
        }
        let plan = if WRITE {
            self.plans.next().ok_or(BAD)?
        } else {
            Plan::default()
        };
        if n == 0 {
            return Ok(());
        }
        for (j, wanted) in plan.into_iter().enumerate() {
            if !self.bit(c, j, wanted.back > 0) {
                break;
            }
            let mut len = 0;
            while len < 9 && self.bit(c, 2 + len, wanted.back >= (2 << len)) {
                len += 1;
            }
            let mut back = 1;
            for k in (0..len).rev() {
                back = back * 2 + self.bit(c, 12 + k, (wanted.back >> k) & 1 != 0) as usize;
            }
            if back > n || back > BATCH || (j > 0 && back == self.refs[0].back) {
                return Err(BAD.into());
            }
            let mut turn = 0;
            if self.bit(c, 24, wanted.turn != 0) {
                turn = 1 + self.bit(c, 25, wanted.turn >= 2) as usize;
                if turn == 2 {
                    turn += self.bit(c, 26, wanted.turn == 3) as usize;
                }
            }
            self.refs[j] = Link { back, turn };
        }
        Ok(())
    }
    pub(super) fn prepare(
        &mut self,
        bank: &[RgbaImage],
        x: usize,
        y: usize,
        a: Pixel,
        b: Pixel,
        local: Option<Patch>,
        past: &[u8],
    ) {
        let (w, h) = self.dims;
        if x == 0 {
            self.left = [0; 3];
        }
        self.pos = y * w + x;
        self.votes = [Vote::default(); 3];
        let mut seen = [None; 3];
        for j in 0..3 {
            let (center, l, u) = if j == 2 {
                let Some(p) = local else { continue };
                (p.center, p.left, p.up)
            } else {
                let r = self.refs[j];
                if r.back == 0 {
                    continue;
                }
                let img = &bank[bank.len() - r.back];
                let get = |i, k| projected(img, i, k, w, h, r.turn);
                (
                    get(x, y),
                    if x > 0 { get(x - 1, y) } else { [0; 4] },
                    if y > 0 { get(x, y - 1) } else { [0; 4] },
                )
            };
            let sample = Some((center, l, u));
            if seen[..j].contains(&sample) {
                continue;
            }
            seen[j] = sample;
            let matches = |p, q| u8::from(center == p) + 2 * u8::from(center == q);
            let agreement = i32::from(a == l) + i32::from(b == u) + i32::from((a == b) == (l == u));
            let history = self.left[j] as i32 + self.above[x % SIZE][j] as i32;
            let exponent = (agreement + ((history + 4) >> 1)).clamp(0, 7);
            self.votes[j] = Vote {
                shape: matches(l, u),
                actual: matches(a, b),
                strength: 1 << exponent,
            };
        }
        if let Some(model) = &mut self.latent {
            model.prepare(
                past,
                w,
                x,
                y,
                a,
                b,
                self.votes.map(|v| (v.shape, v.actual, v.strength)),
                seen,
            );
        }
    }
    #[inline]
    pub(super) fn code<C: Codes>(
        &mut self,
        lut: &Tables,
        c: &mut C,
        bit: u32,
        plain: u32,
        learned: u32,
        k: usize,
    ) -> u32 {
        if k >= 128 {
            if let Some(model) = &mut self.latent {
                return model.copy(lut, c, bit, [plain, learned, learned], k);
            }
            return c.predicted(bit, plain, learned);
        }
        let (w, h) = self.dims;
        let col = self.pos % w;
        let side = if (k & 2 != 0) ^ (k >= 64) { 2 } else { 1 };
        let mut sum = 0;
        let mut signed = 0;
        let mut color = 0;
        let mut pattern = 0usize;
        for v in self.votes {
            sum += v.strength;
            signed += if v.shape & side != 0 {
                v.strength
            } else {
                -v.strength
            };
            color += if v.actual & side != 0 {
                v.strength
            } else {
                -v.strength
            };
            pattern = 5 * pattern + if v.strength == 0 { 4 } else { v.shape as usize };
        }
        if sum == 0 && self.base.is_empty() {
            if let Some(model) = &mut self.latent {
                return model.copy(lut, c, bit, [plain, learned, learned], k);
            }
            return c.predicted(bit, plain, learned);
        }
        let avg = |s: i32| if sum == 0 { 0 } else { s * 64 / sum };
        let (shape, chroma) = (avg(signed), avg(color));
        let bin = ((shape + 64) / 16) as usize;
        let rgb = ((chroma + 64) / 16) as usize;
        let support = if sum == 0 {
            0
        } else {
            32 - sum.leading_zeros() as usize
        };
        let group = (k / 32) * 16 + k % 16;
        let base_key =
            ((w as u64) << 42) ^ ((h as u64) << 24) ^ self.pos as u64 ^ ((k / 64) as u64) << 62;
        let bucket = (base_key.wrapping_mul(0x9e3779b97f4a7c15) >> 47) as usize;
        let mut base = 0;
        if let Some((tag, s)) = self.base.get(bucket) {
            if *tag == base_key {
                base = lut.odds[*s as usize] as i32;
            }
        }
        let contexts = [
            pattern + 125 * k,
            group + 64 * (bin + 9 * support),
            group + 64 * (rgb + 9 * bin),
            pattern + 125 * (k % 16 + 16 * support),
            group + 64 * (bin + 9 * ((base + 512) as usize >> 6)),
            k + 128 * (rgb + 9 * support),
        ];
        let slots: [usize; 6] = std::array::from_fn(|j| {
            j * SIZE + ((contexts[j] as u32).wrapping_mul(0x9e3779b9) >> 16) as usize
        });
        let v = slots.map(|s| lut.odds[self.counts[s] as usize] as i32);
        let x = [shape, chroma, base, v[0], v[1], v[2], v[3], v[4] + v[5]];
        let weights = &mut self.weights[group * 16 + support];
        let original = lut.inverse[learned as usize] as i32;
        let p = super::adaptive::prob(lut, original + super::adaptive::dot(weights, &x));
        let mix = super::adaptive::Mixture::new(self.trust[group], p, learned);
        let attention = mix.prediction();
        let y = if let Some(model) = &mut self.latent {
            model.copy(lut, c, bit, [plain, learned, attention], k)
        } else {
            c.guided(bit, plain, learned, attention)
        };
        self.trust[group] = mix.posterior(y);
        let err = ((y as i32) << 16) - p as i32;
        super::adaptive::train(weights, &x, err);
        for i in slots {
            self.counts[i] = lut.step[self.counts[i] as usize][y as usize];
        }
        if let Some((tag, s)) = self.base.get_mut(bucket) {
            if *tag != base_key {
                *tag = base_key;
                *s = 0;
            }
            *s = lut.step[*s as usize][y as usize];
        }
        if k < 64 {
            for (j, v) in self.votes.iter().enumerate() {
                let change = if v.strength == 0 {
                    0
                } else if (v.shape & side != 0) == (y == 1) {
                    1
                } else {
                    -2
                };
                let score = ((self.left[j] + self.above[col % SIZE][j]) / 2 + change).clamp(-3, 3);
                self.left[j] = score;
                self.above[col % SIZE][j] = score;
            }
        }
        self.decisions += 1;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::super::{atlas, neural, regions, Reader, Writer, ATTENTION};
    use super::*;
    use crate::ac::{Dec, Enc};
    use crate::job::BatchMatcher;
    fn example(w: u32, h: u32, z: u32) -> RgbaImage {
        let mut px = vec![];
        for y in 0..h {
            for x in 0..w {
                let p = ((x * x + 3 * y * y + 11 * x * y + z) % 23) as u8;
                px.extend_from_slice(&[
                    p,
                    p.wrapping_mul(59),
                    p ^ 101,
                    if p % 3 == 0 { 0 } else { 255 },
                ]);
            }
        }
        RgbaImage { w, h, px }
    }

    #[test]
    fn projection_and_rank_learning() {
        let a = example(7, 5, 3);
        for r in 0..4 {
            let (w, h) = if r % 2 == 1 { (5, 7) } else { (7, 5) };
            let mut seen = std::collections::BTreeSet::new();
            for y in 0..h {
                for x in 0..w {
                    let (u, v) = turn(x, y, w, h, r);
                    assert!(u < 7 && v < 5 && seen.insert((u, v)));
                    assert_eq!(projected(&a, x, y, w, h, r), pixel(&a, v * 7 + u));
                    assert_eq!(
                        projected(&a, 2 * x + 1, 2 * y, w * 2, h * 2, r),
                        pixel(&a, v * 7 + u)
                    );
                }
            }
        }
        let mut model = Ranker::default();
        let x = [100; 8];
        let (old, _) = model.predict(x);
        for _ in 0..4 {
            let (score, h) = model.predict(x);
            model.learn(x, h, 200 - score);
        }
        assert!(model.out[0] > 512);
        assert!(model.predict(x).0 > old);
    }

    struct Broken(bool);
    impl BatchMatcher for Broken {
        fn distances(&self, _: &[Descriptor]) -> Result<Vec<u32>, String> {
            if self.0 {
                Ok(vec![1])
            } else {
                Err("no device".into())
            }
        }
    }
    #[test]
    fn device_errors_and_cancellation() {
        let frames: Vec<_> = (0..67).map(|i| example(32, 25, i % 4)).collect();
        let mut job = Job::new();
        let cpu = plan(&frames, &job).unwrap();
        assert!(cpu.iter().flatten().any(|l| l.back != 0));
        for short in [true, false] {
            job.matcher = Some(Box::new(Broken(short)));
            assert_eq!(cpu, plan(&frames, &job).unwrap());
            assert!(job.take_logs().iter().any(|l| l.contains("回退 CPU")));
        }
        job.cancel();
        assert!(plan(&frames, &job).is_err());
    }
    #[test]
    fn reference_codes_and_malformed_links() {
        for n in [1, 2, 3, 4, 31, 127, 128, 255, 256, 511, 512] {
            for r in 0..4 {
                let links = [Link { back: n, turn: r }, Link::default()];
                let mut enc = neural::Streams::default();
                enc.attention = Some(Enc::new());
                Focus::new(SEARCH, vec![links])
                    .begin::<_, true>(&mut enc, 4, 4, n)
                    .unwrap();
                let data = enc.attention.take().unwrap().finish();
                let mut reader = Focus::new(SEARCH, vec![]);
                let mut dec = Dec::new(&data);
                reader.begin::<_, false>(&mut dec, 4, 4, n).unwrap();
                assert_eq!(reader.refs, links);
                assert!(dec.complete());
                if n > 1 {
                    assert!(reader
                        .begin::<_, false>(&mut Dec::new(&data), 4, 4, n - 1)
                        .is_err());
                }
            }
        }
        let mut enc = neural::Streams::default();
        enc.attention = Some(Enc::new());
        let duplicate = [Link { back: 1, turn: 0 }; 2];
        assert!(Focus::new(SEARCH, vec![duplicate])
            .begin::<_, true>(&mut enc, 4, 4, 1)
            .is_err());
        for invalid in [0, 4, 7, 255] {
            let mut data = *b"BATT\x08\x03\0\0\0\0";
            data[5] = invalid;
            assert!(Reader::new(&data).is_err());
        }
    }
    #[test]
    fn independent_attention_streams() {
        let job = Job::new();
        let frames = [
            example(33, 19, 3),
            example(19, 33, 4),
            example(42, 47, 5),
            example(42, 47, 6),
        ];
        let plans = vec![
            Plan::default(),
            [Link { back: 1, turn: 1 }, Link::default()],
            [Link { back: 2, turn: 3 }, Link { back: 1, turn: 2 }],
            [Link { back: 1, turn: 0 }, Link { back: 3, turn: 1 }],
        ];
        let run = |mode, small| {
            let mut w = Writer::local(small);
            w.mem.atlas = Some(atlas::Atlas::new(atlas::ALL));
            w.mem.regions = Some(regions::Predictor::without_motion(frames.len()));
            w.enable_network(neural::ALL);
            if mode != 0 {
                w.mem.model.net.as_mut().unwrap().focus =
                    Some(Box::new(Focus::new(mode, plans.clone())));
                w.enc.attention = Some(Enc::new());
            }
            for f in &frames {
                w.add(f, &job).unwrap();
            }
            let mut data = Vec::new();
            if let Some(stream) = w.enc.attention.take() {
                data.extend_from_slice(ATTENTION);
                data.extend([if small { 4 } else { 8 }, mode]);
                data.extend(stream.finish());
            }
            (w.finish(), data)
        };
        let check = |data: &[u8]| -> Result<(), String> {
            let mut rd = Reader::new(data)?;
            let mut out = vec![];
            for img in &frames {
                out.push(rd.next(img.w, img.h, &job)?);
            }
            rd.finish()?;
            for (a, b) in out.iter().zip(&frames) {
                assert_eq!(a.px, b.px);
            }
            Ok(())
        };
        for small in [false, true] {
            let plain = run(0, small).0;
            check(&plain).unwrap();
            for mode in 1..=ALL {
                let (legacy, mut bytes) = run(mode, small);
                assert_eq!(legacy, plain);
                check(&bytes).unwrap();
                assert!(check(&bytes[..bytes.len() - 2]).is_err());
                bytes.push(0);
                assert!(check(&bytes).is_err());
            }
        }
    }

    // Force the candidate even when it loses on a tiny test. Each test
    // also checks the existing attention substream stays byte-identical.
    #[test]
    fn implicit_tokens_all_routes() {
        use super::super::{latent, lifting, LATENT, LIFT};
        let job = Job::new();
        let frames = [
            example(1, 5, 1),
            example(5, 1, 1),
            example(17, 28, 3),
            example(28, 17, 5),
            example(28, 17, 7),
        ];
        let plans = plan(&frames, &job).unwrap();
        let mut plans = plans;
        plans[3][0] = Link { back: 1, turn: 1 };
        plans[4] = [Link { back: 1, turn: 0 }, Link { back: 2, turn: 3 }];
        let check = |data: &[u8]| -> Result<(), String> {
            let mut reader = Reader::new(data)?;
            for frame in &frames {
                let restored = reader.next(frame.w, frame.h, &job)?;
                if restored.px != frame.px {
                    return Err("mismatch".into());
                }
            }
            reader.finish()
        };
        for (mode, small) in [(ALL, false), (SEARCH, true), (BASE, false)] {
            let mut baseline = None;
            let mut latent_bytes = None;
            let mut direct_bytes = None;
            for (flags, lift) in [
                (0, 0),
                (latent::ENTROPY, 0),
                (latent::CODES, 0),
                (latent::NO_VQ, 0),
                (latent::ALL, 0),
                (latent::ALL, lifting::HEAD),
                (latent::ALL, lifting::NETWORK),
                (latent::ALL, lifting::GLOBAL),
                (latent::ALL, lifting::ALL),
            ] {
                let mut w = Writer::local(small);
                w.mem.atlas = Some(atlas::Atlas::new(atlas::ALL));
                w.mem.regions = Some(regions::Predictor::without_motion(frames.len()));
                w.enable_network(neural::ALL);
                let mut focus = Focus::new(mode, plans.clone());
                w.enc.attention = Some(Enc::new());
                if flags != 0 {
                    let mut model = latent::Model::new(flags);
                    if lift != 0 {
                        let mut m = lifting::Model::new(lift);
                        if lift == lifting::ALL {
                            m.compare_identity();
                            w.enc.identity = Some(Enc::new());
                            let mut f = super::super::factor::Model::new(mode);
                            if mode == ALL {
                                f.compare_scale();
                                w.enc.scale = Some(Enc::new());
                            }
                            m.factor = Some(Box::new(f));
                            w.enc.factor = Some(Enc::new());
                        }
                        model.lift = Some(Box::new(m));
                        w.enc.lifting = Some(Enc::new());
                    }
                    focus.latent = Some(Box::new(model));
                    w.enc.latent = Some(Enc::new());
                }
                w.mem.model.net.as_mut().unwrap().focus = Some(Box::new(focus));
                for f in &frames {
                    w.add(f, &job).unwrap()
                }
                let previous = w.enc.attention.take().unwrap().finish();
                assert_eq!(baseline.get_or_insert_with(|| previous.clone()), &previous);
                if let Some(stream) = w.enc.latent.take() {
                    if let Some(enc) = w.enc.lifting.take() {
                        let mut data = LIFT.to_vec();
                        data.extend([if small { 4 } else { 8 }, mode | (lift << 2)]);
                        let bytes = enc.finish();
                        if lift == lifting::GLOBAL {
                            direct_bytes = Some(bytes.clone());
                        }
                        if lift == lifting::ALL {
                            assert_eq!(Some(w.enc.identity.take().unwrap().finish()), direct_bytes);
                            let mut coded = super::super::FACTOR.to_vec();
                            coded.extend([if small { 4 } else { 8 }, mode | (mode << 2)]);
                            coded.extend(w.enc.factor.take().unwrap().finish());
                            check(&coded).unwrap();
                            assert!(check(&coded[..coded.len() - 1]).is_err());
                            coded.push(0);
                            assert!(check(&coded).is_err());
                            if let Some(s) = w.enc.scale.take() {
                                let mut data = super::super::FACTOR.to_vec();
                                data.extend([
                                    if small { 4 } else { 8 },
                                    mode | (super::super::factor::SCALE << 2),
                                ]);
                                data.extend(s.finish());
                                check(&data).unwrap();
                            }
                        }
                        data.extend(bytes);
                        check(&data).unwrap();
                        assert!(check(&data[..data.len() - 1]).is_err());
                        data.push(0);
                        assert!(check(&data).is_err());
                    }
                    let mut data = LATENT.to_vec();
                    data.extend([if small { 4 } else { 8 }, mode | (flags << 2)]);
                    data.extend(stream.finish());
                    if flags == latent::ALL {
                        assert_eq!(latent_bytes.get_or_insert_with(|| data.clone()), &data);
                    }
                    check(&data).unwrap();
                    assert!(check(&data[..data.len() - 1]).is_err());
                    data.push(0);
                    assert!(check(&data).is_err());
                }
            }
        }
    }

    #[test]
    fn latent_header_rejects_reserved_or_missing_flags() {
        for mask in 0..=255u8 {
            let mut data = *b"BLAT\x08\x00\0\0\0\0";
            data[5] = mask;
            let allowed = mask & 3 != 0 && matches!(mask >> 2, 2 | 3 | 5 | 7);
            assert_eq!(Reader::new(&data).is_ok(), allowed, "mask {mask}");
        }
        assert!(Reader::new(b"BLAT\x08\x1f\0\0\0").is_err());
        assert!(Reader::new(b"BLAT\x07\x1f\0\0\0\0").is_err());
    }
}
