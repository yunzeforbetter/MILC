//! Variable-size inter-frame prediction. Only the encoder searches. The wire
//! format contains a pruned tree and integer displacements, never the index.
use super::{next, number, Coder, Job, RgbaImage};
use std::cmp::Reverse;

const ROOT: usize = 128;
const CELL: usize = 4;
const SLOTS: usize = 1 << 17;
const BAD: &str = "多尺度区域引用无效";
const FRAMES: usize = 4096;
const LIMIT: usize = 48 << 20;
const RANGE: i32 = 4095;

type Pixel = [u8; 4];

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Motion {
    back: u16, // zero is reserved for an empty grid cell
    dx: i16,
    dy: i16,
}

#[derive(Clone, Copy, Default)]
struct Anchor {
    pos: u32,
    id: u16, // one-based
    check: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Op {
    #[default]
    Skip,
    Split,
    Use(Motion),
}

#[derive(Clone, Copy)]
struct Region {
    x: usize,
    y: usize,
    size: usize,
}
impl Region {
    fn children(self, w: usize, h: usize) -> impl Iterator<Item = Self> {
        let size = self.size / 2;
        (0..4).filter_map(move |i| {
            let x = self.x + (i % 2) * size;
            let y = self.y + (i / 2) * size;
            (x + CELL <= w && y + CELL <= h).then_some(Self { x, y, size })
        })
    }
    fn level(self) -> usize {
        (self.size / CELL).trailing_zeros() as usize
    }
}
fn roots(w: usize, h: usize) -> impl Iterator<Item = Region> {
    (0..h.saturating_sub(CELL - 1))
        .step_by(ROOT)
        .flat_map(move |y| {
            (0..w.saturating_sub(CELL - 1))
                .step_by(ROOT)
                .map(move |x| Region { x, y, size: ROOT })
        })
}

fn pixel(img: &RgbaImage, pos: usize) -> Pixel {
    img.px[pos * 4..pos * 4 + 4].try_into().unwrap()
}

// Exact colour and edge/alpha fingerprints. A matching hash only suggests
// a prediction. Unmatched RGBA values still use the normal lossless coder.
fn keys(img: &RgbaImage, pos: usize) -> Option<[u32; 2]> {
    let w = img.w as usize;
    let mut prev = pixel(img, pos);
    let mut color = 0x811c9dc5u32;
    let mut contour = 0x9e3779b9u32;
    let mut changes = 0;
    for i in 0..16 {
        let v = pixel(img, pos + (i / 4) * w + i % 4);
        let edge = u32::from(v != prev);
        changes += edge;
        prev = v;
        color = (color ^ u32::from_le_bytes(v))
            .wrapping_mul(16777619)
            .rotate_left(7);
        contour = (contour ^ (edge + ((v[3] as u32 >> 4) << 1))).wrapping_mul(16777619);
    }
    if changes < 3 {
        return None;
    }
    // A uniformly busy contour is not discriminating.
    if changes == 15 {
        contour = color;
    }
    Some([color, contour])
}

#[derive(Clone, Copy, PartialEq)]
enum Search {
    Fixed,
    Aligned,
    Full,
}

struct Index {
    slots: Vec<[Anchor; 8]>,
    mode: Search,
}

const KEEP: usize = 6;
#[derive(Default)]
struct Scores {
    list: [(Motion, u32); KEEP],
    gain: u32,
}
impl Scores {
    fn add(&mut self, motion: Motion, score: u32) {
        if let Some(v) = self.list.iter_mut().find(|v| v.0 == motion) {
            v.1 += score;
        } else if let Some(v) = self.list.iter_mut().min_by_key(|v| v.1) {
            if score > v.1 {
                *v = (motion, score);
            }
        }
    }
}

impl Index {
    fn remember(&mut self, id: usize, img: &RgbaImage, job: &Job) -> Result<(), String> {
        let (w, h) = (img.w as usize, img.h as usize);
        if w < CELL || h < CELL {
            return Ok(());
        }
        let stride = if self.mode == Search::Full { 1 } else { CELL };
        for y in (0..=h - CELL).step_by(stride) {
            if y % 64 == 0 {
                job.check()?;
            }
            for x in (0..=w - CELL).step_by(stride) {
                let pos = y * w + x;
                if pos & 0xffff == 0 {
                    job.check()?;
                }
                let Some(hashes) = keys(img, pos) else {
                    continue;
                };
                for (j, key) in hashes.into_iter().enumerate() {
                    if j == 1 && hashes[0] == key {
                        continue;
                    }
                    // Keep cell-aligned anchors in their own lanes so that
                    // adding sliding origins cannot evict on-grid candidates.
                    let begin = if (x | y) % CELL == 0 { 0 } else { 4 };
                    let slots = &mut self.slots[key as usize % SLOTS][begin..begin + 4];
                    let a = Anchor {
                        pos: pos as u32,
                        id: id as u16 + 1,
                        check: (key >> 16) as u16,
                    };
                    // Keep a more distant example despite repetitive patterns.
                    if slots[0].id != a.id || slots[0].check != a.check {
                        slots.rotate_right(1);
                    }
                    slots[0] = a;
                }
            }
        }
        Ok(())
    }

    fn leaf(&self, past: &[RgbaImage], img: &RgbaImage, r: Region) -> Scores {
        let mut votes = Scores::default();
        let pos = r.y * img.w as usize + r.x;
        let Some(hashes) = keys(img, pos) else {
            return votes;
        };
        for (j, key) in hashes.into_iter().enumerate() {
            if j == 1 && hashes[0] == key {
                continue;
            }
            for a in self.slots[key as usize % SLOTS] {
                if a.id == 0 || a.check != (key >> 16) as u16 {
                    continue;
                }
                let base = &past[a.id as usize - 1];
                let w = base.w as usize;
                let dx = (a.pos as usize % w) as i32 - r.x as i32;
                let dy = (a.pos as usize / w) as i32 - r.y as i32;
                if dx.abs() > RANGE
                    || dy.abs() > RANGE
                    || (self.mode != Search::Full && (dx | dy) & 7 != 0)
                {
                    continue;
                }
                let m = Motion {
                    back: (past.len() + 1 - a.id as usize) as u16,
                    dx: dx as i16,
                    dy: dy as i16,
                };
                if votes.list.iter().any(|v| v.0 == m) {
                    continue;
                }
                let mut score = 0;
                let mut hits = 0;
                for i in 0..16 {
                    let p = pos + (i / 4) * img.w as usize + i % 4;
                    let value = pixel(img, p);
                    let source = pixel(base, a.pos as usize + (i / 4) * w + i % 4);
                    let same = value == source;
                    hits += usize::from(same);
                    let edge = (p % img.w as usize == 0 || value != pixel(img, p - 1))
                        && (p < img.w as usize || value != pixel(img, p - img.w as usize));
                    if edge {
                        score += if same {
                            7
                        } else if j == 1 {
                            2
                        } else {
                            0
                        };
                    }
                }
                if hits >= 9 || j == 1 && (dx | dy) == 0 {
                    votes.add(m, score);
                }
            }
        }
        votes
    }

    // Bottom-up pruning. Each leaf votes for several displacements. Compare
    // one shared motion against the sum of independently coded children.
    fn plan(&self, past: &[RgbaImage], img: &RgbaImage, r: Region, ops: &mut Vec<Op>) -> Scores {
        let start = ops.len();
        ops.push(Op::Split);
        let mut votes = if r.size == CELL {
            self.leaf(past, img, r)
        } else {
            Scores::default()
        };
        if r.size > CELL {
            let mut all = [(Motion::default(), 0u32); 4 * KEEP];
            let mut n = 0;
            for child in r.children(img.w as usize, img.h as usize) {
                let sub = self.plan(past, img, child, ops);
                votes.gain += sub.gain;
                for (m, bits) in sub.list {
                    if bits == 0 {
                        continue;
                    }
                    if let Some(item) = all[..n].iter_mut().find(|v| v.0 == m) {
                        item.1 += bits;
                    } else {
                        all[n] = (m, bits);
                        n += 1;
                    }
                }
            }
            all[..n].sort_unstable_by_key(|&(m, bits)| (Reverse(bits), m));
            votes.list.copy_from_slice(&all[..KEEP]);
            votes.gain = votes.gain.saturating_sub(4);
        }
        let mut op = Op::Split;
        if votes.gain == 0 || self.mode == Search::Fixed && r.size == 8 {
            votes.gain = 0;
            op = Op::Skip;
        }
        if self.mode != Search::Fixed || r.size == 8 {
            for &(motion, bits) in &votes.list {
                if bits == 0 {
                    continue;
                }
                let price = 18
                    + 2 * motion.back.ilog2()
                    + if motion.dx == 0 && motion.dy == 0 {
                        0
                    } else {
                        14
                    };
                let gain = bits.saturating_sub(price);
                if gain > votes.gain {
                    votes.gain = gain;
                    op = Op::Use(motion);
                }
            }
        }
        if op != Op::Split {
            ops.truncate(start);
            ops.push(op);
        }
        votes
    }
}

// The same causal recolouring is learned at both ends. Prediction failure
// falls through to the regular model, including hidden RGB and alpha.
#[derive(Default)]
pub(super) struct Predictor {
    pub(super) bank: Vec<RgbaImage>,
    bytes: usize,
    grid: Vec<Motion>,
    exact: Vec<bool>,
    exact_pixels: usize,
    cols: usize,
    stream: std::vec::IntoIter<Op>,
    states: [u16; 32],
    colors: Vec<(u32, Pixel)>,
    sizes: [usize; 6],
    shifted: usize,
    hits: usize,
}

impl Predictor {
    #[cfg(test)]
    pub(super) fn without_motion(roots: usize) -> Self {
        Self {
            stream: vec![Op::Skip; roots].into_iter(),
            ..Default::default()
        }
    }
    fn probability(state: u16) -> u32 {
        (4 * (state >> 8) as u32 + 1) * 65536
            / (4 * ((state & 255) as u32 + (state >> 8) as u32) + 2)
    }
    fn bit<C: Coder>(&mut self, c: &mut C, ctx: usize, want: bool) -> bool {
        let s = &mut self.states[ctx];
        let b = c.code(want as u32, Self::probability(*s));
        *s = next(*s, b);
        b != 0
    }

    fn unsigned<C: Coder>(&mut self, c: &mut C, v: usize, k: usize, bits: usize) -> usize {
        let mut n = 0;
        while n < bits && self.bit(c, k + n.min(2), v >= (1 << n)) {
            n += 1;
        }
        if n == 0 {
            return 0;
        }
        (1 << (n - 1)) | number(c, v, n - 1)
    }

    fn offset<C: Coder>(&mut self, c: &mut C, v: i16) -> i16 {
        let x = self.unsigned(c, v.unsigned_abs() as usize, 16, 12) as i16;
        if x != 0 && number(c, usize::from(v < 0), 1) == 1 {
            -x
        } else {
            x
        }
    }

    fn read_tree<C: Coder, const WRITE: bool>(
        &mut self,
        c: &mut C,
        r: Region,
        w: usize,
        h: usize,
    ) -> Result<(), String> {
        let op = if WRITE {
            self.stream.next().ok_or(BAD)?
        } else {
            Op::Skip
        };
        if !self.bit(c, r.level(), op != Op::Skip) {
            return Ok(());
        }
        if r.size > CELL && self.bit(c, 6 + r.level(), op == Op::Split) {
            for child in r.children(w, h) {
                self.read_tree::<_, WRITE>(c, child, w, h)?;
            }
            return Ok(());
        }
        let wanted = match op {
            Op::Use(m) => m,
            _ => Motion::default(),
        };
        let back = 1 + self.unsigned(c, wanted.back.saturating_sub(1) as usize, 13, 12);
        let (dx, dy) = if self.bit(c, 19, wanted.dx != 0 || wanted.dy != 0) {
            (self.offset(c, wanted.dx), self.offset(c, wanted.dy))
        } else {
            (0, 0)
        };
        let base = self
            .bank
            .get(self.bank.len().checked_sub(back).ok_or(BAD)?)
            .ok_or(BAD)?;
        let x1 = (r.x + r.size).min(w);
        let y1 = (r.y + r.size).min(h);
        // A shifted large node may overhang a frame. Require at least one
        // complete anchor of overlap. Uncovered pixels receive no prediction.
        let overlap = |lo: usize, hi: usize, d: i16, n: u32| {
            (hi as i64 + d as i64).min(n as i64) - (lo as i64 + d as i64).max(0)
        };
        if overlap(r.x, x1, dx, base.w) < CELL as i64 || overlap(r.y, y1, dy, base.h) < CELL as i64
        {
            return Err(BAD.into());
        }
        let motion = Motion {
            back: back as u16,
            dx,
            dy,
        };
        self.sizes[r.level()] += 1;
        self.shifted += usize::from((dx | dy) & 7 != 0);
        for y in r.y / CELL..y1.div_ceil(CELL) {
            self.grid[y * self.cols + r.x / CELL..y * self.cols + x1.div_ceil(CELL)].fill(motion);
        }
        Ok(())
    }

    pub(super) fn begin<C: Coder, const WRITE: bool>(
        &mut self,
        c: &mut C,
        img: &RgbaImage,
        job: &Job,
    ) -> Result<(), String> {
        if self.bank.len() >= FRAMES || img.px.len() > LIMIT - self.bytes {
            return Err(BAD.into());
        }
        self.bytes += img.px.len();
        let (w, h) = (img.w as usize, img.h as usize);
        self.cols = w.div_ceil(CELL);
        self.grid.clear();
        self.grid
            .resize(self.cols * h.div_ceil(CELL), Motion::default());
        self.colors.clear();
        self.colors.resize(4096, (0, [0; 4]));
        for root in roots(w, h) {
            job.check()?;
            self.read_tree::<_, WRITE>(c, root, w, h)?;
        }
        // A single adaptive bit can replace all spatial copy decisions of a
        // textured 4x4 cell. Compare normalized bytes, never just the hash.
        self.exact.clear();
        self.exact.resize(self.grid.len(), false);
        for y in 0..h / CELL {
            job.check()?;
            let mut last = false;
            for x in 0..w / CELL {
                let cell = y * self.cols + x;
                if self.grid[cell].back == 0 {
                    continue;
                }
                let (x, y) = (x * CELL, y * CELL);
                let Some(first) = self.reference(x, y) else {
                    continue;
                };
                if self.reference(x + CELL - 1, y + CELL - 1).is_none() {
                    continue;
                }
                let mut varied = false;
                let mut equal = WRITE;
                for i in 0..CELL * CELL {
                    let (sx, sy) = (x + i % CELL, y + i / CELL);
                    let src = self.reference(sx, sy).ok_or(BAD)?;
                    varied |= src != first;
                    if WRITE && pixel(img, sy * w + sx) != src {
                        equal = false;
                    }
                }
                if varied {
                    // State 6 and 12 are unused by the tree syntax.
                    last = self.bit(c, if last { 12 } else { 6 }, equal);
                    self.exact[cell] = last;
                    self.exact_pixels += usize::from(last) * CELL * CELL;
                }
            }
        }
        Ok(())
    }
    pub(super) fn remember(&mut self, img: &RgbaImage) {
        self.bank.push(img.clone());
    }

    #[inline]
    pub(super) fn exact(&self, x: usize, y: usize) -> bool {
        self.exact[(y / CELL) * self.cols + x / CELL]
    }

    #[inline]
    fn location(&self, x: usize, y: usize) -> Option<(&RgbaImage, usize)> {
        let m = self.grid[(y / CELL) * self.cols + x / CELL];
        if m.back == 0 {
            return None;
        }
        let img = &self.bank[self.bank.len() - m.back as usize];
        let sx = (x as i32 + m.dx as i32) as u32;
        let sy = (y as i32 + m.dy as i32) as u32;
        if sx >= img.w || sy >= img.h {
            return None;
        }
        Some((img, sy as usize * img.w as usize + sx as usize))
    }
    pub(super) fn reference(&self, x: usize, y: usize) -> Option<Pixel> {
        let (img, i) = self.location(x, y)?;
        Some(pixel(img, i))
    }
    pub(super) fn patch(&self, x: usize, y: usize) -> Option<super::neural::Patch> {
        let (img, i) = self.location(x, y)?;
        Some(super::neural::Patch::at(&img.px, img.w as usize, i, true))
    }
    fn bucket(&mut self, key: u32) -> &mut (u32, Pixel) {
        &mut self.colors[(key.wrapping_mul(0x9e3779b9) >> 20) as usize]
    }

    pub(super) fn predict<C: super::neural::Codes>(
        &mut self,
        c: &mut C,
        source: Pixel,
        val: Pixel,
        left: Pixel,
        up: Pixel,
        mut net: Option<&mut super::neural::Predictor>,
    ) -> Option<Pixel> {
        let key = u32::from_le_bytes(source);
        let (seen, mapped) = *self.bucket(key);
        let changed = seen == key && key != 0 && mapped != source;
        let ctx = usize::from(left == up) + 2 * usize::from(source[3] == 0);
        let mut test = |idx: usize, want: bool| {
            let s = &mut self.states[idx];
            let p = Self::probability(*s);
            let b = if let Some(n) = net.as_mut() {
                n.region(c, want as u32, p, idx)
            } else {
                c.code(want as u32, p)
            };
            *s = next(*s, b);
            b != 0
        };
        if changed && mapped != left && mapped != up && test(20 + ctx, mapped == val) {
            self.hits += 1;
            return Some(mapped);
        }
        if source != left
            && source != up
            && test(24 + ctx + 4 * usize::from(changed), source == val)
        {
            self.hits += 1;
            return Some(source);
        }
        None
    }
    pub(super) fn learn(&mut self, source: Pixel, actual: Pixel) {
        let key = u32::from_le_bytes(source);
        *self.bucket(key) = (key, actual);
    }
}

pub(in crate::container) fn choose(
    frames: &[RgbaImage],
    best: Vec<u8>,
    small: bool,
    job: &Job,
) -> Result<Vec<u8>, String> {
    if frames.len() < 2 {
        return Ok(best);
    }
    // Benchmark controls only change encoder search. The decoder always
    // follows the transmitted tree and never consults the environment.
    let mode = match std::env::var("MILC_REGION_SEARCH").as_deref() {
        Ok("local") => {
            let mut writer = super::Writer::local(small);
            for img in frames {
                writer.add(img, job)?;
                if writer.committed() >= best.len() {
                    return Ok(best);
                }
            }
            let data = writer.finish();
            job.log(format!(
                "图块差分 仅局部上下文 {} B，已有 {} B",
                data.len(),
                best.len()
            ));
            return Ok(if data.len() < best.len() { data } else { best });
        }
        Ok("fixed") => Search::Fixed,
        Ok("aligned") => Search::Aligned,
        _ => Search::Full,
    };
    let mut ops = Vec::new();
    let mut index = Index {
        slots: vec![[Anchor::default(); 8]; SLOTS],
        mode,
    };
    let mut gain = 0u64;
    for (i, img) in frames.iter().enumerate() {
        job.check()?;
        for root in roots(img.w as usize, img.h as usize) {
            job.check()?;
            gain += index.plan(&frames[..i], img, root, &mut ops).gain as u64;
        }
        if i + 1 < frames.len() {
            index.remember(i, img, job)?;
        }
    }
    drop(index);
    // Keep historical region ablations reproducible. All search choices
    // are encoder-only, including the optional one-pass atlas comparison.
    let flags = match std::env::var("MILC_ATLAS").as_deref() {
        Ok("off") => 0,
        Ok("joint") => super::atlas::JOINT,
        Ok("layers") => super::atlas::JOINT | super::atlas::LAYERS,
        Ok("full") => super::atlas::ALL,
        _ if std::env::var_os("MILC_REGION_SEARCH").is_some() => 0,
        _ => super::atlas::ALL,
    };
    if flags == 0 {
        return if gain == 0 {
            Ok(best)
        } else {
            encode_plan(frames, best, small, job, ops, 0, 0, 0)
        };
    }
    // The two candidates reuse the same motion search. Consensus and
    // cross-channel contexts can be useful even with no profitable motion.
    let best = if gain == 0 {
        best
    } else {
        encode_plan(frames, best, small, job, ops.clone(), 0, 0, 0)?
    };
    let mode = match std::env::var("MILC_NEURAL").as_deref() {
        _ if flags != super::atlas::ALL => 0,
        Ok("off") => 0,
        Ok("copy") => super::neural::COPY,
        Ok("residual") => super::neural::RESIDUAL,
        Ok("full") => super::neural::ALL,
        _ if std::env::var_os("MILC_ATLAS").is_some() => 0,
        _ => super::neural::ALL,
    };
    let attention = match std::env::var("MILC_ATTENTION").as_deref() {
        _ if mode != super::neural::ALL => 0,
        Ok("off") => 0,
        Ok("search") => super::attention::SEARCH,
        Ok("base") => super::attention::BASE,
        Ok("full") => super::attention::ALL,
        _ if std::env::var_os("MILC_NEURAL").is_some() => 0,
        _ => super::attention::ALL,
    };
    // A reference pair cannot repay its overhead on the smallest sprites.
    // Avoid even the device setup when the entire shard is below the cutoff.
    let attention = if attention == super::attention::ALL
        && frames.iter().all(|f| !super::attention::searchable(f))
    {
        super::attention::BASE
    } else {
        attention
    };
    encode_plan(frames, best, small, job, ops, flags, mode, attention)
}
fn encode_plan(
    frames: &[RgbaImage],
    best: Vec<u8>,
    small: bool,
    job: &Job,
    ops: Vec<Op>,
    flags: u8,
    mode: u8,
    attention: u8,
) -> Result<Vec<u8>, String> {
    let mut writer = super::Writer::local(small);
    if flags != 0 {
        writer.mem.atlas = Some(super::atlas::Atlas::new(flags));
        if mode != 0 {
            writer.enable_network(mode);
            if attention != 0 {
                let plans = if attention & super::attention::SEARCH != 0 {
                    super::attention::plan(frames, job)?
                } else {
                    Vec::new()
                };
                let mut focus = super::attention::Focus::new(attention, plans);
                let mask = match std::env::var("MILC_LATENT").as_deref() {
                    Ok("off") => 0,
                    Ok("codes") => super::latent::CODES,
                    Ok("entropy") => super::latent::ENTROPY,
                    Ok("no-vq") => super::latent::NO_VQ,
                    Ok("full") => super::latent::ALL,
                    _ if std::env::var_os("MILC_ATTENTION").is_some() => 0,
                    _ => super::latent::ALL,
                };
                if mask != 0 {
                    let mut model = super::latent::Model::new(mask);
                    if mask == super::latent::ALL {
                        let choice = std::env::var("MILC_LIFT");
                        let kind = match choice.as_deref() {
                            Ok("off") => 0,
                            Ok("head") => super::lifting::HEAD,
                            Ok("network") => super::lifting::NETWORK,
                            Ok("global") => super::lifting::GLOBAL,
                            Ok("full") => super::lifting::ALL,
                            _ if std::env::var_os("MILC_LATENT").is_some() => 0,
                            _ => super::lifting::ALL,
                        };
                        if kind != 0 {
                            let mut lift = super::lifting::Model::new(kind);
                            if kind == super::lifting::ALL && choice.as_deref() != Ok("full") {
                                lift.compare_identity();
                                writer.enc.identity = Some(crate::ac::Enc::new());
                                let mask = super::factor::options().0;
                                if mask != 0 {
                                    let mut f = super::factor::Model::new(mask);
                                    if mask == super::factor::BOTH
                                        && std::env::var("MILC_FACTOR").as_deref() != Ok("pixels")
                                    {
                                        f.compare_scale();
                                        if std::env::var("MILC_CHROMA").as_deref() != Ok("off")
                                            && frames.iter().any(|img| {
                                                img.px
                                                    .chunks_exact(4)
                                                    .any(|p| p[0] != p[1] || p[1] != p[2])
                                            })
                                        {
                                            f.enable_chroma();
                                            writer.enc.chroma = Some(crate::ac::Enc::new());
                                        }
                                        writer.enc.scale = Some(crate::ac::Enc::new());
                                    }
                                    lift.factor = Some(Box::new(f));
                                    writer.enc.factor = Some(crate::ac::Enc::new());
                                }
                            }
                            model.lift = Some(Box::new(lift));
                            writer.enc.lifting = Some(crate::ac::Enc::new());
                        }
                    }
                    focus.latent = Some(Box::new(model));
                    writer.enc.latent = Some(crate::ac::Enc::new());
                }
                writer.mem.model.net.as_mut().unwrap().focus = Some(Box::new(focus));
                writer.enc.attention = Some(crate::ac::Enc::new());
            }
        }
    }
    writer.mem.regions = Some(Predictor {
        stream: ops.into_iter(),
        ..Default::default()
    });
    for img in frames {
        writer.add(img, job)?;
        if writer.committed() >= best.len() {
            job.log(format!(
                "图块差分 模式 {flags} 达到 {} B，停止多尺度试压",
                best.len()
            ));
            return Ok(best);
        }
    }
    let p = writer.mem.regions.as_ref().ok_or(BAD)?;
    if p.stream.len() != 0 {
        return Err(BAD.into());
    }
    let (sizes, shifted, hits, exact) = (p.sizes, p.shifted, p.hits, p.exact_pixels);
    if let (Some(net), Some(enc)) = (&writer.mem.model.net, &writer.enc.learned) {
        job.log(format!(
            "图块差分 深度预测 {}，复制 {} 位，残差 {} 位，候选 {} B，原图集 {} B",
            net.mode,
            net.decisions[0],
            net.decisions[1],
            enc.cost().0 + 10,
            writer.enc.plain.cost().0 + 10
        ));
    }
    if let (Some(focus), Some(enc)) = (
        writer.mem.model.net.as_ref().and_then(|n| n.focus.as_ref()),
        &writer.enc.attention,
    ) {
        job.log(format!(
            "图块差分 注意力 {}，预测 {} 位，候选 {} B",
            focus.mode,
            focus.decisions,
            enc.cost().0 + 10
        ));
        if let (Some(model), Some(stream)) = (&focus.latent, &writer.enc.latent) {
            job.log(format!(
                "图块差分 共享隐码 {}，复制 {} 位，残差 {} 位，候选 {} B",
                model.mode,
                model.bits[0],
                model.bits[1],
                stream.cost().0 + 10
            ));
            if let (Some(m), Some(alt)) = (&model.lift, &writer.enc.lifting) {
                job.log(format!(
                    "图块差分 可逆耦合 {}，翻转 {} 位，共享状态命中 {} 位，候选 {} B",
                    m.mode,
                    m.flips,
                    m.hits,
                    alt.cost().0 + 10
                ));
                if let (Some(f), Some(enc)) = (&m.factor, &writer.enc.factor) {
                    job.log(format!(
                        "图块差分 低秩多尺度 {}，两级翻转 {:?}，候选 {} B",
                        f.mode,
                        f.changes(),
                        enc.cost().0 + 10
                    ));
                }
            }
        }
    }
    if let Some(enc) = &writer.enc.chroma {
        job.log(format!("图块差分 局部颜色回归候选 {} B", enc.cost().0 + 10));
    }
    if let Some(enc) = &writer.enc.scale {
        job.log(format!("图块差分 多尺度独立候选 {} B", enc.cost().0 + 10));
    }
    if let Some(enc) = &writer.enc.identity {
        job.log(format!(
            "图块差分 共享隐变量直编候选 {} B",
            enc.cost().0 + 10
        ));
    }
    let stats = writer.mem.atlas.as_ref().map(|t| t.stats);
    let data = writer.finish();
    if let Some(s) = stats {
        job.log(format!(
            "图块差分 分层 {flags}，底图复制 {}，参考同色 {}，纹理 {} 块，联合色差 {} 对，索引或灰度 {}，候选 {} B，已有 {} B",
            s.base, s.overlay, s.texture, s.paired, s.ranks, data.len(), best.len()
        ));
    } else {
        job.log(format!(
            "图块差分 4 到 128 像素区域 {sizes:?}，错位 {shifted}，精确覆盖 {exact} 像素，预测命中 {hits} 像素，候选 {} B，已有 {} B",
            data.len(), best.len()
        ));
    }
    Ok(if data.len() < best.len() { data } else { best })
}

#[cfg(test)]
mod tests {
    use super::super::{Reader, Writer, REGIONS};
    use super::*;
    use crate::ac::{Dec, Enc};

    fn noise(w: u32, h: u32, mut seed: u32) -> RgbaImage {
        let mut px = vec![0; (w * h * 4) as usize];
        for (i, p) in px.chunks_exact_mut(4).enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            p.copy_from_slice(&seed.to_le_bytes());
            if i % 3 == 0 {
                p[3] = 0;
            }
        }
        RgbaImage { w, h, px }
    }

    #[test]
    fn independent_motions_odd_edges_and_hidden_rgb() {
        let job = Job::new();
        let a = noise(71, 49, 11);
        let b = noise(52, 57, 37);
        let mut result = noise(39, 27, 5);
        for y in 0..24 {
            for x in 0..32 {
                let (img, sx, sy) = if y >= 16 && x < 8 {
                    (&b, x + 17, y + 3)
                } else if x < 16 {
                    (&a, x + 3, y + 5)
                } else {
                    (&b, x - 11, y + 7)
                };
                let i = 4 * (y * 39 + x);
                result.px[i..i + 4].copy_from_slice(&pixel(img, sy * img.w as usize + sx));
            }
        }
        result.px[0] ^= 0x80;
        result.px[65] ^= 4;
        let frames = [a, b, result];
        let mut index = Index {
            slots: vec![[Anchor::default(); 8]; SLOTS],
            mode: Search::Full,
        };
        let mut ops = vec![];
        for (i, img) in frames.iter().enumerate() {
            for root in roots(img.w as usize, img.h as usize) {
                index.plan(&frames[..i], img, root, &mut ops);
            }
            index.remember(i, img, &job).unwrap();
        }
        assert!(ops.contains(&Op::Use(Motion {
            back: 2,
            dx: 3,
            dy: 5
        })));
        assert!(ops.contains(&Op::Use(Motion {
            back: 1,
            dx: -11,
            dy: 7
        })));
        for (small, mode) in [
            (true, 0),
            (false, 0),
            (true, 7),
            (false, 7),
            (true, 1),
            (true, 5),
            (false, 4),
        ] {
            let mut writer = Writer::local(small);
            if mode != 0 {
                writer.mem.atlas = Some(super::super::atlas::Atlas::new(mode));
            }
            writer.mem.regions = Some(Predictor {
                stream: ops.clone().into_iter(),
                ..Default::default()
            });
            for img in &frames {
                writer.add(img, &job).unwrap();
            }
            let p = writer.mem.regions.as_ref().unwrap();
            assert!(p.sizes.iter().filter(|&&n| n > 0).count() >= 2);
            assert!(p.shifted >= 2 && p.exact_pixels > 500);
            let data = writer.finish();
            assert!(data.starts_with(if mode == 0 {
                REGIONS
            } else {
                super::super::ATLAS
            }));
            if mode != 0 {
                assert_eq!(data[5], mode);
                for invalid in [0, 8, 255] {
                    let mut bad = data[..10].to_vec();
                    bad[5] = invalid;
                    assert!(Reader::new(&bad).is_err());
                }
                assert!(Reader::new(&data[..9]).is_err());
            }
            let check = |data: &[u8]| -> Result<(), String> {
                let mut reader = Reader::new(data)?;
                for img in &frames {
                    if reader.next(img.w, img.h, &job)?.px != img.px {
                        return Err(BAD.into());
                    }
                }
                reader.finish()
            };
            check(&data).unwrap();
            assert!(check(&data[..data.len() - 2]).is_err());
            let mut excess = data;
            excess.push(0);
            assert!(check(&excess).is_err());
        }
        assert_eq!(choose(&frames, vec![42], false, &job).unwrap(), vec![42]);
        job.cancel();
        assert!(choose(&frames, vec![], false, &job).is_err());
    }

    #[test]
    fn neural_candidates_are_independently_decodable() {
        use super::super::{atlas, neural, ATLAS, NEURAL};
        let job = Job::new();
        let a = noise(31, 21, 915);
        let mut b = a.clone();
        let mut d = a.clone();
        for (i, p) in b.px.chunks_exact_mut(4).enumerate() {
            if i % 5 == 0 {
                p[1] ^= 47;
            }
            if p[3] == 0 {
                p[..3].fill(255);
            }
        }
        for (i, p) in d.px.chunks_exact_mut(4).enumerate() {
            if i % 3 == 0 {
                p[0] ^= 255;
            }
            if i % 7 == 0 {
                p[3] = 114;
            }
        }
        let frames = [a, b, d];
        let decode = |data: &[u8]| -> Result<(), String> {
            let mut reader = Reader::new(data)?;
            let mut decoded = Vec::new();
            for f in &frames {
                decoded.push(reader.next(f.w, f.h, &job)?);
            }
            // An arithmetic decoder may read padding on a truncated
            // stream. Its termination check must reject that stream.
            reader.finish()?;
            for (got, want) in decoded.iter().zip(&frames) {
                assert_eq!(got.px, want.px);
            }
            Ok(())
        };
        let run = |mode, small| {
            let mut writer = Writer::local(small);
            writer.mem.atlas = Some(atlas::Atlas::new(atlas::ALL));
            writer.mem.regions = Some(Predictor {
                stream: vec![
                    Op::Skip,
                    Op::Use(Motion {
                        back: 1,
                        dx: 0,
                        dy: 0,
                    }),
                    Op::Skip,
                ]
                .into_iter(),
                ..Default::default()
            });
            if mode != 0 {
                writer.enable_network(mode);
            }
            for f in &frames {
                writer.add(f, &job).unwrap();
            }
            let mut learned = vec![];
            if let Some(encoder) = writer.enc.learned.take() {
                let decisions = writer.mem.model.net.as_ref().unwrap().decisions;
                assert_eq!(decisions[0] != 0, mode & neural::COPY != 0);
                assert_eq!(decisions[1] != 0, mode & neural::RESIDUAL != 0);
                learned.extend_from_slice(NEURAL);
                learned.extend_from_slice(&[if small { 4 } else { 8 }, mode]);
                learned.extend(encoder.finish());
            }
            (writer.finish(), learned)
        };
        for small in [false, true] {
            let original = run(0, small).0;
            assert!(original.starts_with(ATLAS));
            decode(&original).unwrap();
            for mode in 1..=neural::ALL {
                let (plain, learned) = run(mode, small);
                assert_eq!(plain, original);
                decode(&learned).unwrap();
                if mode == neural::ALL {
                    assert_eq!(run(mode, small).1, learned);
                    assert!(decode(&learned[..learned.len() - 2]).is_err());
                    let mut long = learned;
                    long.push(0);
                    assert!(decode(&long).is_err());
                }
            }
        }
    }

    #[test]
    fn neural_header_and_cancellation() {
        for invalid in [0, 4, 7, 255] {
            let mut bad = *b"BNET\x04\x01\0\0\0\0";
            bad[5] = invalid;
            assert!(Reader::new(&bad).is_err());
        }
        assert!(Reader::new(b"BNET\x08\x01\0\0\0").is_err());
        assert!(Reader::new(b"BNET\x07\x01\0\0\0\0").is_err());
        let job = Job::new();
        let mut writer = Writer::local(false);
        writer.enable_network(super::super::neural::ALL);
        job.cancel();
        assert!(writer.add(&noise(17, 33, 77), &job).is_err());
    }

    #[test]
    fn atlas_no_motion_rank_and_transparent_rgb_boundaries() {
        let job = Job::new();
        let mut frames = Vec::new();
        let mut ops = Vec::new();
        for (i, (w, h)) in [
            (1, 1),
            (3, 5),
            (31, 16),
            (32, 16),
            (33, 17),
            (33, 17),
            (33, 17),
            (33, 17),
            (33, 17),
            (33, 17),
            (1, 33),
            (31, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let mut img = noise(w, h, 87);
            for (j, p) in img.px.chunks_exact_mut(4).enumerate() {
                if (2..=8).contains(&i) {
                    let g = if i == j % 101 { j as u8 } else { p[0] % 17 };
                    p.copy_from_slice(&[g, g, g, 255]);
                } else if i == 9 && p[3] == 0 {
                    p[..3].fill(255);
                }
            }
            ops.extend(roots(w as usize, h as usize).map(|_| Op::Skip));
            frames.push(img);
        }
        for mode in 1..=super::super::atlas::ALL {
            let data = encode_plan(
                &frames,
                vec![0; 65536],
                false,
                &job,
                ops.clone(),
                mode,
                0,
                0,
            )
            .unwrap();
            assert!(data.starts_with(super::super::ATLAS));
            let mut reader = Reader::new(&data).unwrap();
            for frame in &frames {
                assert_eq!(reader.next(frame.w, frame.h, &job).unwrap().px, frame.px);
            }
            reader.finish().unwrap();
        }
    }

    #[test]
    fn bounded_distances_and_signed_offsets() {
        let mut enc = Enc::new();
        let mut w = Predictor::default();
        for i in 0..=4095 {
            assert_eq!(w.unsigned(&mut enc, i, 13, 12), i);
            assert_eq!(w.offset(&mut enc, -(i as i16)), -(i as i16));
            assert_eq!(w.offset(&mut enc, i as i16), i as i16);
        }
        let bytes = enc.finish();
        let mut dec = Dec::new(&bytes);
        let mut r = Predictor::default();
        for i in 0..=4095 {
            assert_eq!(r.unsigned(&mut dec, 0, 13, 12), i);
            assert_eq!(r.offset(&mut dec, 0), -(i as i16));
            assert_eq!(r.offset(&mut dec, 0), i as i16);
        }
        assert!(dec.complete());
    }

    #[test]
    fn rejects_unavailable_frame_and_disjoint_rectangles() {
        let img = noise(8, 8, 21);
        let job = Job::new();
        for (back, dx, dy) in [(2, 0, 0), (1, 5, 0), (1, 0, -5), (1, 4095, -4095)] {
            let mut w = Predictor {
                stream: vec![Op::Use(Motion { back, dx, dy })].into_iter(),
                ..Default::default()
            };
            w.remember(&img);
            let mut c = Enc::new();
            assert!(w.begin::<_, true>(&mut c, &img, &job).is_err());
            let data = c.finish();
            let mut r = Predictor::default();
            r.remember(&img);
            assert!(r
                .begin::<_, false>(&mut Dec::new(&data), &img, &job)
                .is_err());
        }
        let mut r = Predictor {
            bytes: LIMIT,
            ..Default::default()
        };
        assert!(r
            .begin::<_, false>(&mut Dec::new(&[0; 5]), &img, &job)
            .is_err());
    }
}
