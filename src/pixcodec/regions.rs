//! MLC 6: per-stream dictionary and variable-size patch predictions.
//! Source ids refer only to previously reconstructed images. The hash table is encoder-only.
use super::{bits, mix, Coder, Img, Job, VecDeque, REF_WINDOW};
use std::cmp::Reverse;
pub(super) mod affine;

pub(super) const MODE: usize = 28;
const MAX_FRAMES: usize = 8192;
const MAX_PIXELS: usize = 12 * 1024 * 1024;
const SLOTS: usize = 1 << 19;
const ROOT: usize = 64;
const MIN: usize = 4;

#[derive(Clone, Copy, Default)]
struct Entry {
    id: u32,
    x: u16,
    y: u16,
}

struct Frame {
    w: usize,
    h: usize,
    pixels: Vec<[u8; 4]>,
}

#[derive(Default)]
pub(super) struct History {
    frames: VecDeque<Frame>,
    total: usize,
    serial: u32,
    table: Vec<Entry>,
    pub(super) extra: affine::Index,
}

// The decoder need only retain the pixels. References are distances in this bounded FIFO.
impl History {
    pub(super) fn remember(&mut self, img: &Img, index: bool, job: &Job) -> Result<(), String> {
        if !supported(img) {
            return Ok(());
        }
        let n = img.w * img.h;
        while self.total + n > MAX_PIXELS || self.frames.len() == MAX_FRAMES {
            self.total -= self.frames.pop_front().unwrap().pixels.len();
        }
        self.serial = self.serial.wrapping_add(1);
        let mut pixels = Vec::with_capacity(n);
        if index && self.table.is_empty() {
            self.table.resize(SLOTS, Entry::default());
        }
        for y in 0..img.h {
            job.check()?;
            pixels.extend((y * img.w..(y + 1) * img.w).map(|p| img.pixel(p)));
            if index && y % MIN == 0 && y + MIN <= img.h {
                for x in (0..=img.w - MIN).step_by(MIN) {
                    if let Some(slot) = fingerprint(img, x, y) {
                        self.table[slot] = Entry { id: self.serial, x: x as u16, y: y as u16 };
                    }
                }
            }
        }
        self.extra.learn(&pixels, img.w, img.h, self.serial, index, job)?;
        self.total += n;
        self.frames.push_back(Frame { w: img.w, h: img.h, pixels });
        Ok(())
    }

    fn get(&self, d: usize) -> Option<&Frame> {
        self.frames.get(self.frames.len().checked_sub(d)?)
    }

    fn find(&self, img: &Img, x: usize, y: usize, limit: usize) -> Option<Source> {
        let slot = fingerprint(img, x, y)?;
        let e = self.table[slot];
        let d = self.serial.wrapping_sub(e.id) as usize + 1;
        if d > limit {
            return None;
        }
        let src = Source { d, x: e.x as usize, y: e.y as usize };
        let f = self.get(d)?;
        // A hash collision or evicted entry can only remove a candidate, never supply pixels.
        if src.x + MIN > f.w || src.y + MIN > f.h {
            return None;
        }
        for j in 0..MIN {
            for i in 0..MIN {
                if img.pixel((y + j) * img.w + x + i) != f.pixels[(src.y + j) * f.w + src.x + i] {
                    return None;
                }
            }
        }
        Some(src)
    }
}

fn supported(img: &Img) -> bool {
    img.w.min(img.h) >= MIN && img.w.max(img.h) <= 16384 && img.w * img.h <= 1_048_576
}

fn fingerprint(img: &Img, x: usize, y: usize) -> Option<usize> {
    let first = u32::from_le_bytes(img.pixel(y * img.w + x));
    let mut diff = 0;
    let mut key = 0u32;
    for j in 0..MIN {
        for i in 0..MIN {
            let v = u32::from_le_bytes(img.pixel((y + j) * img.w + x + i));
            diff |= first ^ v;
            key = (key ^ v).wrapping_mul(16777619);
        }
    }
    (diff != 0).then(|| mix(key) as usize & (SLOTS - 1))
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Source {
    d: usize,
    x: usize,
    y: usize,
}

#[derive(Clone, Copy)]
struct Area {
    x: usize,
    y: usize,
    size: usize,
}
impl Area {
    fn dims(self, img: &Img) -> (usize, usize) {
        (self.size.min(img.w - self.x), self.size.min(img.h - self.y))
    }
    fn children(self, img: &Img) -> impl Iterator<Item = Area> + '_ {
        let s = self.size / 2;
        (0..4).map(move |i| Area { x: self.x + (i % 2) * s, y: self.y + (i / 2) * s, size: s }).filter(move |a| a.x < img.w && a.y < img.h)
    }
}
fn roots(img: &Img, tree: bool) -> impl Iterator<Item = Area> {
    let size = if tree { ROOT } else { 16 };
    let (w, h) = (img.w, img.h);
    (0..h).step_by(size).flat_map(move |y| (0..w).step_by(size).map(move |x| Area { x, y, size }))
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Node {
    #[default]
    Spatial,
    Split,
    Patch(Source, bool),
}
struct Choice {
    gain: i64,
    nodes: Vec<Node>,
}

pub(super) struct Plan {
    pub(super) extra: Option<affine::Layout>,
    tree: bool,
    nodes: Vec<Node>,
}
impl Plan {
    pub(super) fn stats(&self) -> (usize, usize, usize) {
        let mut stats = (0, 0, 0);
        for &n in &self.nodes {
            match n {
                Node::Split => stats.0 += 1,
                Node::Patch(s, _) => {
                    stats.1 += 1;
                    stats.2 += usize::from(s.d > REF_WINDOW);
                }
                _ => {}
            }
        }
        stats
    }
}

fn width(n: usize) -> u32 {
    usize::BITS - n.saturating_sub(1).leading_zeros()
}

struct Planner<'a> {
    img: &'a Img,
    hist: &'a History,
    stride: usize,
    hits: Vec<Option<Source>>,
    value: Vec<u8>,
    anchors: Vec<usize>,
    tree: bool,
}

// Integer proxy for the cost of the spatial residual. Constant backgrounds get no credit.
fn value(img: &Img, x: usize, y: usize) -> u8 {
    let p = y * img.w + x;
    let mut sum = 0;
    for plane in &img.v {
        let w = if x == 0 { 0 } else { plane[p - 1] as i32 };
        let n = if y == 0 { 0 } else { plane[p - img.w] as i32 };
        let nw = if x == 0 || y == 0 { 0 } else { plane[p - img.w - 1] as i32 };
        let err = (i32::from(plane[p]) - super::med(w, n, nw)).unsigned_abs();
        sum += 32 - err.leading_zeros();
    }
    sum.min(24) as u8
}

impl Planner<'_> {
    fn evaluate(&self, a: Area, s: Source) -> (i64, bool) {
        let f = self.hist.get(s.d).unwrap();
        let (w, h) = a.dims(self.img);
        if s.x + w > f.w || s.y + h > f.h {
            return (0, false);
        }
        let mut gain = 0i64;
        let mut changes = 0;
        let mut mismatches = 0;
        for y in 0..h {
            let mut prev = true;
            for x in 0..w {
                let p = (a.y + y) * self.img.w + a.x + x;
                let same = self.img.pixel(p) == f.pixels[(s.y + y) * f.w + s.x + x];
                if same {
                    gain += i64::from(self.value[p]);
                } else {
                    mismatches += 1;
                }
                changes += i64::from(same != prev);
                prev = same;
            }
        }
        let pos = if a.x == s.x && a.y == s.y { 0 } else { width(f.w) + width(f.h) };
        let distance = if s.d <= REF_WINDOW { 4 } else { width(self.hist.frames.len()) };
        gain -= i64::from(5 + pos + distance);
        if mismatches > 0 {
            gain -= 10 + changes * 3 + (w * h) as i64 / 32;
        }
        (gain, mismatches > 0)
    }
    fn choose(&self, a: Area) -> Choice {
        let mut candidates = [Source::default(); 6];
        let mut len = 0;
        for &d in &self.anchors {
            candidates[len] = Source { d, x: a.x, y: a.y };
            len += 1;
        }
        let (w, h) = a.dims(self.img);
        'rows: for y in (a.y..a.y + h).step_by(MIN) {
            for x in (a.x..a.x + w).step_by(MIN) {
                if let Some(s) = self.hits[y / MIN * self.stride + x / MIN] {
                    if s.x < x - a.x || s.y < y - a.y {
                        continue;
                    }
                    let origin = Source { d: s.d, x: s.x - (x - a.x), y: s.y - (y - a.y) };
                    if !candidates[..len].contains(&origin) {
                        candidates[len] = origin;
                        len += 1;
                        if len == candidates.len() {
                            break 'rows;
                        }
                    }
                }
            }
        }
        let mut gain = 0;
        let mut node = Node::Spatial;
        for &s in &candidates[..len] {
            let (g, mask) = self.evaluate(a, s);
            if g > gain {
                gain = g;
                node = Node::Patch(s, mask);
            }
            if !mask && g > 0 && a.x == s.x && a.y == s.y && s.d <= REF_WINDOW {
                break;
            }
        }
        if self.tree && a.size > MIN && !matches!(node, Node::Patch(_, false)) {
            let mut split = Choice { gain: -4, nodes: vec![Node::Split] };
            for child in a.children(self.img) {
                let sub = self.choose(child);
                split.gain += sub.gain - 1;
                split.nodes.extend(sub.nodes);
            }
            if split.gain > gain {
                return split;
            }
        }
        Choice { gain, nodes: vec![node] }
    }
}

pub(super) fn plan(img: &Img, hist: &History, job: &Job, tree: bool, global: bool) -> Result<Option<Plan>, String> {
    if !supported(img) || hist.frames.is_empty() || hist.table.is_empty() {
        return Ok(None);
    }
    let limit = if global { hist.frames.len() } else { REF_WINDOW.min(hist.frames.len()) };
    let stride = img.w.div_ceil(MIN);
    let mut hits = vec![None; stride * img.h.div_ceil(MIN)];
    let mut votes = vec![0u32; limit + 1];
    let mut count = 0;
    for y in (0..=img.h - MIN).step_by(MIN) {
        job.check()?;
        for x in (0..=img.w - MIN).step_by(MIN) {
            if let Some(s) = hist.find(img, x, y, limit) {
                count += 1;
                hits[y / MIN * stride + x / MIN] = Some(s);
                if s.x == x && s.y == y {
                    votes[s.d] += 1;
                }
            }
        }
    }
    if count == 0 || count * 2048 < img.w * img.h {
        return Ok(None);
    }
    let mut anchors: Vec<usize> = (1..votes.len()).filter(|&d| votes[d] > 0).collect();
    anchors.sort_unstable_by_key(|&d| (Reverse(votes[d]), d));
    anchors.truncate(3);
    let mut costs = Vec::with_capacity(img.w * img.h);
    for y in 0..img.h {
        job.check()?;
        costs.extend((0..img.w).map(|x| value(img, x, y)));
    }
    let planner = Planner { img, hist, stride, hits, value: costs, anchors, tree };
    let mut nodes = Vec::new();
    let mut gain = 0;
    for a in roots(img, tree) {
        job.check()?;
        let result = planner.choose(a);
        gain += result.gain - 1;
        nodes.extend(result.nodes);
    }
    Ok((gain > 32).then_some(Plan { tree, nodes, extra: None }))
}

struct Reader<'a> {
    hist: &'a History,
    tree: bool,
    nodes: std::slice::Iter<'a, Node>,
    masks: [[u32; 2]; 4],
    copied: Vec<bool>,
}
impl Reader<'_> {
    fn node<C: Coder>(&mut self, c: &mut C, img: &mut Img, a: Area) -> Result<(), String> {
        let n = self.nodes.next().copied().unwrap_or_default();
        if c.code((n != Node::Spatial) as u32, 22528) == 0 {
            return Ok(());
        }
        if self.tree && a.size > MIN && c.code((n == Node::Split) as u32, 30000) != 0 {
            let children: Vec<_> = a.children(img).collect();
            for sub in children {
                self.node(c, img, sub)?;
            }
            return Ok(());
        }
        let (src, mask) = match n {
            Node::Patch(s, m) => (s, m),
            _ => (Source::default(), false),
        };
        let far = c.code((src.d > REF_WINDOW) as u32, 24000) != 0;
        let d = 1 + bits(c, src.d.saturating_sub(1) as u32, if far { width(self.hist.frames.len()) } else { 4 }) as usize;
        let f = self.hist.get(d).ok_or("区域模板编号越界")?;
        let (x, y) = if c.code((src.x != a.x || src.y != a.y) as u32, 8192) == 0 {
            (a.x, a.y)
        } else {
            (bits(c, src.x as u32, width(f.w)) as usize, bits(c, src.y as u32, width(f.h)) as usize)
        };
        let (w, h) = a.dims(img);
        if x + w > f.w || y + h > f.h {
            return Err("区域模板范围无效".into());
        }
        let mask = c.code(mask as u32, 24000) != 0;
        for j in 0..h {
            for i in 0..w {
                let p = (a.y + j) * img.w + a.x + i;
                let px = f.pixels[(y + j) * f.w + x + i];
                if mask {
                    let left = i == 0 || self.copied[p - 1];
                    let top = j == 0 || self.copied[p - img.w];
                    let v = &mut self.masks[usize::from(left) + 2 * usize::from(top)];
                    let matched = c.code((img.pixel(p) == px) as u32, v[1] * 65536 / (v[0] + v[1])) as usize;
                    v[matched] += 1;
                    if v[0] + v[1] >= 16384 {
                        *v = v.map(|m| m.div_ceil(2));
                    }
                    if matched == 0 {
                        continue;
                    }
                }
                self.copied[p] = true;
                for (plane, value) in img.v.iter_mut().zip(px) {
                    plane[p] = value;
                }
            }
        }
        Ok(())
    }
}

pub(super) fn signal<C: Coder>(c: &mut C, img: &mut Img, hist: &History, plan: Option<&Plan>, job: &Job) -> Result<Vec<bool>, String> {
    if !supported(img) || hist.frames.is_empty() {
        return Err("区域模板尺寸或历史无效".into());
    }
    let tree = c.code(plan.is_some_and(|p| p.tree) as u32, 32768) != 0;
    let mut reader = Reader {
        hist,
        tree,
        nodes: plan.map_or(&[][..], |p| p.nodes.as_slice()).iter(),
        masks: [[1, 1]; 4],
        copied: vec![false; img.w * img.h],
    };
    for a in roots(img, tree) {
        job.check()?;
        reader.node(c, img, a)?;
    }
    Ok(reader.copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ac::{Dec, Enc};
    use crate::pixcodec::{Decoder, Encoder, REGION_TAG};
    use crate::RgbaImage;

    fn noise(seed: u32, w: u32, h: u32) -> RgbaImage {
        let px = (0..w * h)
            .flat_map(|i| {
                let mut px = mix(seed + i).to_le_bytes();
                if i % 5 == 0 {
                    px[3] = 0;
                }
                px
            })
            .collect();
        RgbaImage { w, h, px }
    }

    #[test]
    fn remote_patches_on_odd_edges_and_a_following_frame() {
        let job = Job::new();
        let mut frames = vec![noise(100, 37, 35), noise(5000, 37, 35)];
        frames.extend((0..17).map(|i| noise(8000 + i * 300, 15, 13)));
        let mut mosaic = frames[0].clone();
        for y in 0..35 {
            let row = y * 37 * 4;
            let span = row + 16 * 4..row + 37 * 4;
            mosaic.px[span.clone()].copy_from_slice(&frames[1].px[span]);
        }
        mosaic.px[4 * 37 + 3] = 69;
        frames.push(mosaic);
        frames.push(noise(20000, 16, 13));
        let mut enc = Encoder::legacy_test(false);
        enc.model.experts = super::super::prediction::Experts::new(0);
        enc.tree = true;
        enc.global = true;
        for img in &frames {
            enc.add(img, &job).unwrap();
        }
        let data = enc.finish();
        assert_eq!(&data[..4], REGION_TAG);
        let mut dec = Decoder::new(&data).unwrap();
        for img in &frames {
            assert_eq!(dec.next(img.w, img.h, &job).unwrap().px, img.px);
        }
        dec.finish().unwrap();
        let mut bad = Decoder::new(&data[..data.len() - 2]).unwrap();
        let decoded = frames.iter().try_for_each(|img| bad.next(img.w, img.h, &job).map(|_| ()));
        assert!(decoded.is_err() || bad.finish().is_err());
    }

    #[test]
    fn split_and_reuse_tiles_from_different_images() {
        let job = Job::new();
        let mut hist = History::default();
        let mut a = Img::from_rgba(&noise(100, 32, 32));
        let b = Img::from_rgba(&noise(3000, 32, 32));
        for img in [&a, &b] {
            hist.remember(img, true, &job).unwrap();
        }
        for k in 0..4 {
            a.v[k][512..].copy_from_slice(&b.v[k][512..]);
        }
        let p = plan(&a, &hist, &job, true, true).unwrap().unwrap();
        assert!(p.stats().0 > 0 && p.stats().1 >= 4);
        let mut enc = Enc::new();
        let covered = signal(&mut enc, &mut a, &hist, Some(&p), &job).unwrap();
        assert!(covered.iter().all(|&v| v));
        let data = enc.finish();
        let mut dec = Dec::new(&data);
        let mut dst = Img::new(32, 32);
        signal(&mut dec, &mut dst, &hist, None, &job).unwrap();
        assert!(dec.complete() && dst.v == a.v);
    }

    #[test]
    fn invalid_distance_offsets_collision_eviction_and_cancel() {
        let job = Job::new();
        let mut hist = History::default();
        let mut a = Img::from_rgba(&noise(100, 8, 8));
        hist.remember(&a, true, &job).unwrap();
        for src in [Source { d: 2, x: 0, y: 0 }, Source { d: 1, x: 4, y: 0 }] {
            let p = Plan { tree: false, nodes: vec![Node::Patch(src, false)], extra: None };
            assert!(signal(&mut Enc::new(), &mut a, &hist, Some(&p), &job).is_err());
        }
        let key = fingerprint(&a, 0, 0).unwrap();
        hist.table[key].x = 4;
        assert!(hist.find(&a, 0, 0, 1).is_none());
        let flat = Img::new(4, 4);
        for _ in 0..MAX_FRAMES {
            hist.remember(&flat, true, &job).unwrap();
        }
        assert_eq!(hist.frames.len(), MAX_FRAMES);
        assert_eq!(hist.total, MAX_FRAMES * 16);
        assert!(hist.find(&a, 0, 0, MAX_FRAMES).is_none());
        job.cancel();
        assert!(plan(&a, &hist, &job, true, true).is_err());
    }
}
