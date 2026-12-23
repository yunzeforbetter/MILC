// SPDX-License-Identifier: Apache-2.0
//! Causal patch dictionary. Hashes are only proposals. A reference always
//! points into an earlier image and all changed RGBA values are coded exactly.
use super::{
    masks::{flag, Counts},
    Job, RgbaImage, BAD,
};
use crate::ac::{Coder, Dec, Enc};

#[path = "rgb/shape.rs"]
mod shape;
#[path = "rgb/region.rs"]
mod region;

const SIDE: usize = 8;
const SLOTS: usize = 1 << 16;
// The stream planner further caps encoder pixels according to available
// memory. Bound the decoder separately, including hostile dimensions.
pub(super) const LIMIT: usize = 24 << 20;

#[derive(Clone, Copy, Default, Debug)]
struct Hit {
    back: u16,
    x: u16,
    y: u16,
    edits: u16,
}

// The same representation is used for past frames on both sides. A palette
// never quantizes pixels. High-cardinality and very small frames stay dense.
pub(super) struct Frame {
    pub(super) width: usize,
    pub(super) height: usize,
    data: Vec<u32>,
    indices: Vec<u8>,
}

impl Frame {
    pub(super) fn new(img: &RgbaImage) -> Self {
        Self::pack(
            img.w as usize,
            img.h as usize,
            img.px
                .chunks_exact(4)
                .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
                .collect(),
        )
    }
    fn pack(width: usize, height: usize, data: Vec<u32>) -> Self {
        let mut palette = Vec::new();
        let mut indices = Vec::new();
        let mut lookup = [0u16; 512];
        if data.len() >= 64 {
            indices.reserve_exact(data.len());
            let limit = 256.min(data.len() / 2);
            for &v in &data {
                let mut pos = slot(v) & 511;
                loop {
                    let i = lookup[pos] as usize;
                    if i == 0 {
                        if palette.len() == limit {
                            return Self {
                                width,
                                height,
                                data,
                                indices: vec![],
                            };
                        }
                        indices.push(palette.len() as u8);
                        palette.push(v);
                        lookup[pos] = palette.len() as u16;
                        break;
                    }
                    if palette[i - 1] == v {
                        indices.push((i - 1) as u8);
                        break;
                    }
                    pos = (pos + 1) & 511;
                }
            }
            Self {
                width,
                height,
                data: palette,
                indices,
            }
        } else {
            Self {
                width,
                height,
                data,
                indices,
            }
        }
    }
    #[inline]
    fn at(&self, i: usize) -> u32 {
        if self.indices.is_empty() {
            self.data[i]
        } else {
            self.data[self.indices[i] as usize]
        }
    }
    #[inline]
    fn get(&self, x: usize, y: usize) -> u32 {
        self.at(y * self.width + x)
    }
    fn expand(&self, scratch: &mut Vec<u32>) {
        scratch.clear();
        if self.indices.is_empty() {
            scratch.extend_from_slice(&self.data)
        } else {
            scratch.extend(self.indices.iter().map(|&i| self.data[i as usize]));
        }
    }
    pub(super) fn rgba(&self) -> RgbaImage {
        let mut px = Vec::with_capacity(self.width * self.height * 4);
        for i in 0..self.width * self.height {
            px.extend_from_slice(&self.at(i).to_le_bytes())
        }
        RgbaImage {
            w: self.width as u32,
            h: self.height as u32,
            px,
        }
    }
}

struct Work {
    width: usize,
    height: usize,
    data: Vec<u32>,
}
impl Work {
    fn get(&self, x: usize, y: usize) -> u32 {
        self.data[y * self.width + x]
    }
    fn hash(&self, x: usize, y: usize) -> Option<usize> {
        let [a, b, c, d] = [
            self.get(x, y),
            self.get(x + 1, y),
            self.get(x, y + 1),
            self.get(x + 1, y + 1),
        ];
        if a == b && a == c && a == d {
            return None;
        }
        Some(slot(
            a ^ b.rotate_left(7) ^ c.rotate_left(13) ^ d.rotate_left(21),
        ))
    }
}

fn slot(x: u32) -> usize {
    ((x ^ (x >> 16)).wrapping_mul(0x9e3779b1) >> 16) as usize
}

#[derive(Default, Clone, Copy)]
struct Anchor {
    id: u16,
    x: u16,
    y: u16,
}

// The base plan is preserved. Extra 4x4 plans exist only for blocks
// where splitting is useful, in raster order.
#[derive(Default)]
struct Plan {
    shape: shape::Mapping,
    tiles: Vec<Hit>,
    splits: Vec<(usize, [Hit; 4])>,
}

struct Search<'a> {
    table: &'a [[Anchor; 3]],
    past: &'a [&'a Frame],
    f: &'a Work,
}
impl Search<'_> {
    fn find<const N: usize>(&self, x: usize, y: usize) -> (Hit, usize) {
        let f = self.f;
        let mut edges = 0;
        for j in 0..N {
            for i in 0..N {
                let v = f.get(x + i, y + j);
                edges += usize::from(
                    (i > 0 && v != f.get(x + i - 1, y + j))
                        || (j > 0 && v != f.get(x + i, y + j - 1)),
                );
            }
        }
        let mut best = Hit::default();
        let minimum = if N == 8 { 6 } else { 5 };
        if edges < minimum {
            return (best, edges);
        }
        let id = self.past.len();
        let mut cost = edges.min(48) * 3;
        let mut test = |k: usize, rx: usize, ry: usize| {
            let src = self.past[k];
            if rx + N > src.width || ry + N > src.height {
                return;
            }
            let price = 6
                + (id - k).ilog2() as usize * 2
                + (1 + rx.abs_diff(x) + ry.abs_diff(y)).ilog2() as usize * 3;
            if price >= cost {
                return;
            }
            let mut edits = 0;
            for j in 0..N {
                for i in 0..N {
                    edits += usize::from(f.get(x + i, y + j) != src.get(rx + i, ry + j));
                }
                if edits > 3 * N * N / 16 || price + edits * 6 >= cost {
                    return;
                }
            }
            cost = price + edits * 6;
            best = Hit {
                back: (id - k) as u16,
                x: rx as u16,
                y: ry as u16,
                edits: edits as u16,
            };
        };
        for k in (id.saturating_sub(6)..id).rev() {
            test(k, x, y)
        }
        let seeds: &[(usize, usize)] = if N == 8 {
            &[(0, 0), (6, 0), (0, 6), (6, 6), (3, 3), (1, 4), (5, 2)]
        } else {
            &[(0, 0), (2, 0), (0, 2), (2, 2), (1, 1)]
        };
        for &(dx, dy) in seeds {
            let Some(s) = f.hash(x + dx, y + dy) else {
                continue;
            };
            for a in self.table[s] {
                if a.id > 0 && a.x as usize >= dx && a.y as usize >= dy {
                    test(a.id as usize - 1, a.x as usize - dx, a.y as usize - dy);
                }
            }
        }
        (best, edges)
    }
}
fn plan(frames: &[&Frame], job: &Job) -> Result<Vec<Plan>, String> {
    let mut table = vec![[Anchor::default(); 3]; SLOTS];
    let mut plans = Vec::with_capacity(frames.len());
    let mut f = Work {
        width: 0,
        height: 0,
        data: vec![],
    };
    for (id, img) in frames.iter().enumerate() {
        job.check()?;
        let mut hits = Plan::default();
        f.width = img.width;
        f.height = img.height;
        if f.width < SIDE || f.height < SIDE {
            plans.push(hits);
            continue;
        }
        img.expand(&mut f.data);
        let search = Search {
            table: &table,
            past: &frames[..id],
            f: &f,
        };
        hits.tiles
            .reserve_exact(f.width.div_ceil(SIDE) * f.height.div_ceil(SIDE));
        for y in (0..f.height).step_by(SIDE) {
            for x in (0..f.width).step_by(SIDE) {
                let mut best = Hit::default();
                if x + SIDE <= f.width && y + SIDE <= f.height && id > 0 {
                    let (coarse, edges) = search.find::<8>(x, y);
                    best = coarse;
                    // Keep every profitable 8x8 match. Only try four
                    // children when the parent has no suitable reference.
                    if best.back == 0 && edges >= 5 {
                        let sub = std::array::from_fn(|i| {
                            search.find::<4>(x + (i % 2) * 4, y + (i / 2) * 4).0
                        });
                        if sub.iter().any(|h| h.back != 0) {
                            hits.splits.push((hits.tiles.len(), sub))
                        }
                    }
                }
                hits.tiles.push(best);
            }
        }
        plans.push(hits);
        // Insert only after planning so even unaligned matches are causal.
        for y in 0..f.height - 1 {
            for x in 0..f.width - 1 {
                if let Some(s) = f.hash(x, y) {
                    let row = &mut table[s];
                    row.rotate_right(1);
                    row[0] = Anchor {
                        id: (id + 1) as u16,
                        x: x as u16,
                        y: y as u16,
                    };
                }
            }
        }
    }
    Ok(plans)
}
#[derive(Default)]
struct Integer {
    prefix: [Counts; 16],
    tail: [Counts; 16],
}

impl Integer {
    fn code<C: Coder>(&mut self, c: &mut C, value: usize) -> Result<usize, String> {
        let n = value + 1;
        let mut len = 0;
        while flag(c, &mut self.prefix[len], n >> (len + 1) != 0) {
            len += 1;
            if len == 16 {
                return Err(BAD.into());
            }
        }
        let mut v = 1;
        for i in (0..len).rev() {
            v = v * 2 + flag(c, &mut self.tail[i], n >> i & 1 != 0) as usize;
        }
        Ok(v - 1)
    }
    fn position<C: Coder>(&mut self, c: &mut C, origin: usize, v: usize) -> Result<usize, String> {
        let d = self.code(c, origin.abs_diff(v) * 2 - usize::from(v < origin))?;
        if d & 1 != 0 {
            origin.checked_sub((d + 1) / 2).ok_or_else(|| BAD.into())
        } else {
            Ok(origin + d / 2)
        }
    }
}

// Small rolling colour dictionary for a single frame. Share the
// probabilities of hit distances across frames, but not the ranks.
#[derive(Default)]
struct Local {
    active: bool,
    recent: Vec<u32>,
    hit: [Counts; 16],
    tree: Vec<[Counts; 256]>,
}
impl Local {
    fn reset(&mut self, active: bool) {
        self.active = active;
        self.recent.clear();
        if active && self.tree.is_empty() {
            self.tree = vec![[Counts::default(); 256]; 8];
        }
    }
    fn lookup<C: Coder>(&mut self, c: &mut C, v: u32, ctx: usize) -> Option<u32> {
        let n = self.recent.len();
        if n == 0 {
            return None;
        }
        let pos = self.recent.iter().position(|&x| x == v);
        let bits = n.next_power_of_two().ilog2() as usize;
        if !flag(c, &mut self.hit[bits.min(7) * 2 + ctx], pos.is_some()) {
            return None;
        }
        let mut idx = 0;
        let mut node = 1;
        for shift in (0..bits).rev() {
            let bit = idx + (1 << shift) < n
                && flag(
                    c,
                    &mut self.tree[bits - 1][node],
                    pos.unwrap_or(0) >> shift & 1 != 0,
                );
            node = node * 2 + bit as usize;
            idx += (bit as usize) << shift;
        }
        Some(self.recent[idx])
    }
    fn push(&mut self, v: u32) {
        let n = if let Some(i) = self.recent.iter().position(|&x| x == v) {
            i
        } else if self.recent.len() < 256 {
            self.recent.push(v);
            self.recent.len() - 1
        } else {
            255
        };
        self.recent[..=n].rotate_right(1);
        self.recent[0] = v;
    }
}

struct Model {
    region: region::Dictionary,
    shapes: shape::State,
    local: Local,
    split: [Counts; 4],
    copy: [Counts; 8],
    sparse: [Counts; 4],
    changes: [Counts; 32],
    refs: [Integer; 3],
    neighbours: Vec<[Counts; 5]>,
    recent: Vec<[u32; 4]>,
    cache: Vec<[Counts; 8]>,
    channels: Vec<[Counts; 256]>,
    same_rgb: Vec<[Counts; 4]>,
    opacity: Vec<[Counts; 256]>,
}

impl Model {
    fn new() -> Self {
        Self {
            region: region::Dictionary::default(),
            shapes: shape::State::default(),
            split: Default::default(),
            local: Local::default(),
            copy: Default::default(),
            sparse: Default::default(),
            changes: Default::default(),
            refs: Default::default(),
            neighbours: vec![Default::default(); 256],
            recent: vec![[0; 4]; SLOTS],
            cache: vec![Default::default(); 64],
            same_rgb: vec![Default::default(); 64],
            opacity: vec![[Counts::default(); 256]; 16],
            channels: vec![[Counts::default(); 256]; 4 * 8 * 4],
        }
    }

    fn context([l, u, a, b]: [u32; 4], edit: bool) -> usize {
        usize::from(l == u)
            + 2 * usize::from(l == a)
            + 4 * usize::from(u == a)
            + 8 * usize::from(u == b)
            + 16 * usize::from(l == b)
            + 32 * usize::from(l == 0)
            + 64 * usize::from(u == 0)
            + 128 * usize::from(edit)
    }

    fn literal<C: Coder>(&mut self, c: &mut C, v: u32, [l, u, a, b]: [u32; 4], edit: bool) -> u32 {
        let ctx = Self::context([l, u, a, b], edit);
        let candidates = [l, u, a, b, 0];
        for (i, &p) in candidates.iter().enumerate() {
            if !candidates[..i].contains(&p) && flag(c, &mut self.neighbours[ctx][i], v == p) {
                return p;
            }
        }
        self.escape(c, v, candidates, ctx)
    }

    // A small shared successor list per colour handles repeated outlines and
    // shading transitions. A hash collision changes coding cost, never colour.
    fn escape<C: Coder>(&mut self, c: &mut C, v: u32, candidates: [u32; 5], ctx: usize) -> u32 {
        let [l, u, a, _, _] = candidates;
        let keys = [slot(l), slot(u)];
        let mut found = None;
        'outer: for (k, &key) in keys.iter().enumerate() {
            if k == 1 && keys[0] == key {
                break;
            }
            for (i, &p) in self.recent[key].iter().enumerate() {
                if !candidates.contains(&p) && flag(c, &mut self.cache[ctx & 63][k * 4 + i], v == p)
                {
                    found = Some(p);
                    break 'outer;
                }
            }
        }
        // Anti-aliased artwork often varies only in coverage. Never
        // canonicalize invisible RGB, even for a zero-opacity sample.
        if found.is_none() {
            for (i, &p) in candidates[..4].iter().enumerate() {
                if candidates[..i].iter().any(|q| (q ^ p) & 0xffffff == 0) {
                    continue;
                }
                if flag(c, &mut self.same_rgb[ctx & 63][i], (p ^ v) & 0xffffff == 0) {
                    let tree = &mut self.opacity[((l >> 30) * 4 + (u >> 30)) as usize];
                    let mut node = 1;
                    for shift in (24..32).rev() {
                        node = node * 2 + flag(c, &mut tree[node], v >> shift & 1 != 0) as usize;
                    }
                    found = Some((p & 0xffffff) | ((node as u32) << 24));
                    break;
                }
            }
        }
        if self.local.active && found.is_none() {
            found = self.local.lookup(c, v, usize::from(l == u));
        }
        let colour = found.unwrap_or_else(|| self.channels(c, v, l, u, a));
        if self.local.active {
            self.local.push(colour)
        }
        for key in keys {
            let row = &mut self.recent[key];
            let n = row.iter().position(|&p| p == colour).unwrap_or(3);
            row[..=n].rotate_right(1);
            row[0] = colour;
        }
        colour
    }

    fn channels<C: Coder>(&mut self, c: &mut C, v: u32, l: u32, u: u32, a: u32) -> u32 {
        let (v, l, u, a) = (
            v.to_le_bytes(),
            l.to_le_bytes(),
            u.to_le_bytes(),
            a.to_le_bytes(),
        );
        let mut out = [0u8; 4];
        let mut green = 0u8;
        for i in [3, 1, 0, 2] {
            let (left, up, corner) = (l[i], u[i], a[i]);
            let median = (left as i32 + up as i32 - corner as i32)
                .clamp(left.min(up) as i32, left.max(up) as i32) as u8;
            let spread = left.abs_diff(up).max(up.abs_diff(corner));
            let ctx = (spread as usize + 1).ilog2().min(7) as usize;
            let pred = if i == 0 || i == 2 {
                median.wrapping_add(green)
            } else {
                median
            };
            let delta = v[i].wrapping_sub(pred);
            let bits = (delta << 1) ^ ((delta as i8 >> 7) as u8);
            let tree = &mut self.channels[(i * 8 + ctx) * 4 + (pred >> 6) as usize];
            let mut node = 1;
            for shift in (0..8).rev() {
                node = node * 2 + flag(c, &mut tree[node], bits >> shift & 1 != 0) as usize;
            }
            let code = node as u8;
            let d = (code >> 1) ^ 0u8.wrapping_sub(code & 1);
            out[i] = pred.wrapping_add(d);
            if i == 1 {
                green = d
            }
        }
        u32::from_le_bytes(out)
    }

    fn frame<C: Coder, F: std::borrow::Borrow<Frame>>(
        &mut self,
        c: &mut C,
        f: &mut Work,
        past: &[F],
        plan: &Plan,
        mode: u8,
    ) -> Result<(), String> {
        self.local.reset(mode >= 3);
        if mode >= 4 && self.shape(c, f, past, &plan.shape)? {
            return Ok(());
        }
        let mut last = 0;
        let mut n = 0;
        let mut splits = plan.splits.iter().peekable();
        for y in (0..f.height).step_by(SIDE) {
            for x in (0..f.width).step_by(SIDE) {
                let w = SIDE.min(f.width - x);
                let h = SIDE.min(f.height - y);
                let base = plan.tiles.get(n).copied().unwrap_or_default();
                let sub = if splits.peek().is_some_and(|a| a.0 == n) {
                    splits.next().map(|s| s.1)
                } else {
                    None
                };
                n += 1;
                let divided = mode >= 3
                    && !past.is_empty()
                    && w == SIDE
                    && h == SIDE
                    && flag(c, &mut self.split[last], sub.is_some());

                for part in 0..if divided { 4 } else { 1 } {
                    let (x, y, w, h, hit) = if divided {
                        (
                            x + (part % 2) * 4,
                            y + (part / 2) * 4,
                            4,
                            4,
                            sub.unwrap_or_default()[part],
                        )
                    } else {
                        (x, y, w, h, base)
                    };
                    let mut reference = None;
                    if mode != 0 && !past.is_empty() && (divided || w == SIDE && h == SIDE) {
                        let propose = hit.back > 0 && (mode >= 2 || hit.edits == 0);
                        if flag(c, &mut self.copy[last + 4 * usize::from(divided)], propose) {
                            let back =
                                1 + self.refs[0].code(c, hit.back.saturating_sub(1) as usize)?;
                            let rx = self.refs[1].position(c, x, hit.x as usize)?;
                            let ry = self.refs[2].position(c, y, hit.y as usize)?;
                            let src: &Frame =
                                past[past.len().checked_sub(back).ok_or(BAD)?].borrow();
                            if rx + w > src.width || ry + h > src.height {
                                return Err(BAD.into());
                            }
                            let sparse =
                                mode >= 2 && flag(c, &mut self.sparse[last], hit.edits > 0);
                            last = if sparse { 2 } else { 1 };
                            if !sparse {
                                for j in 0..h {
                                    let dst = (y + j) * f.width + x;
                                    let start = (ry + j) * src.width + rx;
                                    for i in 0..w {
                                        f.data[dst + i] = src.at(start + i);
                                    }
                                }
                                continue;
                            }
                            reference = Some((src, rx, ry));
                        } else {
                            last = 0
                        }
                    }
                    let mut changed = [false; 64];
                    let mut edits = 0;
                    for j in 0..h {
                        for i in 0..w {
                            let idx = (y + j) * f.width + x + i;
                            let v = f.data[idx];
                            let l = if x + i > 0 { f.data[idx - 1] } else { 0 };
                            let u = if y + j > 0 { f.data[idx - f.width] } else { 0 };
                            let a = if x + i > 0 && y + j > 0 {
                                f.data[idx - f.width - 1]
                            } else {
                                0
                            };
                            // On the lower-right sub-block even the first row
                            // cannot see the adjacent, not-yet-decoded tile.
                            let b = if y + j > 0
                                && x + i + 1 < f.width
                                && (i + 1 < w || j == 0 && part != 3)
                            {
                                f.data[idx - f.width + 1]
                            } else {
                                u
                            };
                            if let Some((src, rx, ry)) = reference {
                                let p = src.get(rx + i, ry + j);
                                let t = j * SIDE + i;
                                let ctx = usize::from(p == l)
                                    + 2 * usize::from(p == u)
                                    + 4 * usize::from(i > 0 && changed[t - 1])
                                    + 8 * usize::from(j > 0 && changed[t - SIDE])
                                    + 16 * usize::from(p == 0);
                                if !flag(c, &mut self.changes[ctx], v != p) {
                                    f.data[idx] = p;
                                    continue;
                                }
                                edits += 1;
                                changed[t] = true;
                            }
                            f.data[idx] = if mode == 5 {
                                self.region_pixel(c, f, idx, x + i, [l, u, a, b], reference.is_some())
                            } else {
                                self.literal(c, v, [l, u, a, b], reference.is_some())
                            };
                        }
                    }
                    if reference.is_some() && !(1..=if divided { 3 } else { 12 }).contains(&edits) {
                        return Err(BAD.into());
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) struct Trial {
    pub data: Vec<u8>,
    // Baseline deltas, retained for the original frame subset heuristic.
    pub costs: Vec<usize>,
}

// The range writer cannot retract bytes. Stop once even a zero-cost
// suffix could not win. Only large, palette-heavy groups use a probe.
struct Budget<'a> {
    bytes: usize,
    probe: Option<&'a [usize]>,
}
fn encode(
    frames: &[&Frame],
    plans: &[Plan],
    mode: u8,
    job: &Job,
    limit: Budget,
) -> Result<Option<Trial>, String> {
    let mut model = Model::new();
    let mut enc = Enc::new();
    let mut buf = vec![mode];
    let mut costs = Vec::with_capacity(frames.len());
    let mut f = Work {
        width: 0,
        height: 0,
        data: Vec::new(),
    };
    for (i, src) in frames.iter().enumerate() {
        job.check()?;
        f.width = src.width;
        f.height = src.height;
        src.expand(&mut f.data);
        let start = enc.cost().0;
        model.frame(&mut enc, &mut f, &frames[..i], &plans[i], mode)?;
        costs.push(enc.cost().0 - start);
        if f.data.iter().enumerate().any(|(i, &p)| p != src.at(i)) {
            return Err(BAD.into());
        }
        if enc.cost().0 + 5 >= limit.bytes {
            return Ok(None);
        }
        if let Some(prefix) = limit.probe.filter(|p| p.len() == i + 1) {
            let previous = prefix.iter().sum::<usize>() + 5;
            let current = enc.cost().0 + 5;
            // Require a clear lead in both halves to reduce order sensitivity.
            let mid = prefix.len() / 2;
            if previous + 128 < current
                && previous * 10 < current * 9
                && prefix[..mid].iter().sum::<usize>() < costs[..mid].iter().sum::<usize>()
                && prefix[mid..].iter().sum::<usize>() < costs[mid..].iter().sum::<usize>()
            {
                return Ok(None);
            }
        }
    }
    buf.extend_from_slice(&enc.finish());
    Ok(Some(Trial { data: buf, costs }))
}

pub(super) fn choose<'a>(
    images: impl IntoIterator<Item = &'a Frame>,
    job: &Job,
    budget: usize,
) -> Result<Option<Trial>, String> {
    let frames = images.into_iter().collect::<Vec<_>>();
    let mut plans = plan(&frames, job)?;
    let mut exact = 0;
    let mut sparse = 0;
    let mut edits = 0;
    for p in plans.iter().flat_map(|q| &q.tiles).filter(|p| p.back > 0) {
        exact += usize::from(p.edits == 0);
        sparse += usize::from(p.edits > 0);
        edits += p.edits as usize;
    }
    let nsplit = plans.iter().map(|p| p.splits.len()).sum::<usize>();
    let mut fine = 0;
    let mut shifted = 0;
    for (frame, plan) in frames.iter().zip(&plans) {
        let stride = frame.width.div_ceil(SIDE);
        for &(tile, children) in &plan.splits {
            for (i, h) in children.iter().enumerate() {
                if h.back == 0 {
                    continue;
                }
                let x = tile % stride * SIDE + i % 2 * 4;
                let y = tile / stride * SIDE + i / 2 * 4;
                fine += 1;
                shifted += usize::from(
                    (h.x as usize).abs_diff(x) % 4 != 0 || (h.y as usize).abs_diff(y) % 4 != 0,
                );
            }
        }
    }
    let indexed = frames.iter().filter(|f| !f.indices.is_empty()).count();
    let multiscale = indexed > 0 || nsplit > 0;
    let mut rates = [0; 4];
    let mut best: Option<Trial> = None;
    // Try the strongest candidate first. For larger low-colour sets use a
    // bounded probe of each older mode before spending a full pass.
    let probe = (frames.len() / 8).clamp(24, 96).min(frames.len());
    let mut skip = 0;
    let large = frames.len() >= 128 && indexed * 10 >= frames.len() * 9;
    for mode in [3, 2, 1, 0] {
        if (mode == 1 && exact == 0) || (mode == 2 && sparse == 0) || (mode == 3 && !multiscale) {
            continue;
        }
        let limit = Budget {
            bytes: best.as_ref().map_or(budget, |b| b.data.len() + 1),
            probe: best
                .as_ref()
                .filter(|b| large && b.data[0] == 3)
                .map(|b| &b.costs[..probe]),
        };
        let Some(next) = encode(&frames, &plans, mode, job, limit)? else {
            skip += 1;
            continue;
        };
        rates[mode as usize] = next.data.len();
        if best
            .as_ref()
            .is_none_or(|b| next.data.len() <= b.data.len())
        {
            best = Some(next)
        }
    }
    // Preserve the previous subset proposal even when shapes win, so a full
    // and a pruned trial each keep the previous result as an upper bound.
    if indexed >= 2 {
        let n = shape::propose(
            &frames,
            &mut plans,
            best.as_ref().map(|b| b.costs.as_slice()),
            job,
        )?;
        if n != 0 {
            let cap = best.as_ref().map_or(budget, |b| b.data.len());
            if let Some(mut next) = encode(
                &frames,
                &plans,
                4,
                job,
                Budget {
                    bytes: cap,
                    probe: None,
                },
            )? {
                if next.data.len() < cap {
                    job.log(format!(
                        "RGBD 形状引用 {n} 张，颜色表与差异计入后 {cap} → {} B",
                        next.data.len()
                    ));
                    if let Some(base) = best {
                        next.costs = base.costs;
                    }
                    best = Some(next);
                }
            }
        }
    }
    // Reuse the same matches and the original subset plan. No dictionary
    // header: all local state is reconstructed from preceding samples.
    if frames.len() >= 2 {
        let cap = best.as_ref().map_or(budget, |b| b.data.len());
        if let Some(mut next) = encode(
            &frames, &plans, 5, job, Budget { bytes: cap, probe: None },
        )? {
            if next.data.len() < cap {
                job.log(format!("RGBD 局部形状 {cap} → {} B", next.data.len()));
                if let Some(base) = best {
                    next.costs = base.costs;
                }
                best = Some(next);
            }
        }
    }
    let Some(best) = best else {
        job.log(format!("RGBD 已有纹理段更小，提前停止 {skip} 项试压"));
        return Ok(None);
    };
    job.log(format!("RGBD {} 张，索引 {indexed}，匹配 {exact} 块，稀疏 {sparse} 块，修正 {edits} 像素，细分 {nsplit} 块，小块命中 {fine}，非对齐 {shifted}，提前停止 {skip} 项，预测/精确/稀疏/自适应 {}/{}/{}/{} B，选择 {}",frames.len(),rates[0],rates[1],rates[2],rates[3],best.data[0]));
    Ok(Some(best))
}

pub(super) fn valid(w: u32, h: u32) -> bool {
    w > 0 && h > 0 && w <= 16383 && h <= 16383 && w * h <= 262144
}

pub(super) fn decode(data: &[u8], dims: &[(u32, u32)], job: &Job) -> Result<Vec<Frame>, String> {
    if data.len() < 5 || data[0] > 5 || !(2..=super::MAX).contains(&dims.len()) {
        return Err(BAD.into());
    }
    let mut total = 0;
    for &(w, h) in dims {
        if !valid(w, h) {
            return Err(BAD.into());
        }
        total += (w * h) as usize;
        if total > LIMIT {
            return Err(BAD.into());
        }
    }
    let mut dec = Dec::new(&data[1..]);
    let mut model = Model::new();
    let mut frames = Vec::with_capacity(dims.len());
    for &(w, h) in dims {
        job.check()?;
        let mut f = Work {
            width: w as usize,
            height: h as usize,
            data: vec![0; (w * h) as usize],
        };
        model.frame(&mut dec, &mut f, &frames, &Plan::default(), data[0])?;
        if dec.overread() {
            return Err(BAD.into());
        }
        frames.push(Frame::pack(f.width, f.height, f.data));
    }
    if !dec.complete() {
        return Err(BAD.into());
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn decode(data: &[u8], dims: &[(u32, u32)]) -> Result<Vec<RgbaImage>, String> {
        super::decode(data, dims, &Job::new()).map(|v| v.iter().map(Frame::rgba).collect())
    }

    fn image(w: u32, h: u32) -> RgbaImage {
        let mut seed = 12345u32;
        let mut img = RgbaImage { w, h, px: vec![] };
        for i in 0..w * h {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let mut p = seed.to_le_bytes();
            if i % 3 == 0 {
                p[3] = 0
            }
            img.px.extend_from_slice(&p);
        }
        img
    }

    #[test]
    fn unaligned_exact_sparse_and_invisible_samples_round_trip() {
        let a = image(41, 35);
        let mut b = image(27, 17);
        for j in 0..16 {
            let i = j * 27 * 4;
            let start = ((j + 5) * 41 + 3) * 4;
            b.px[i..i + 24 * 4].copy_from_slice(&a.px[start..start + 24 * 4]);
        }
        b.px[0] ^= 1;
        b.px[4 * 8 + 3] ^= 1;
        let mut c = b.clone();
        c.px[0..4].copy_from_slice(&[10, 20, 30, 0]);
        c.px[4..8].copy_from_slice(&[10, 20, 30, 114]);
        let mut d = c.clone();
        d.px[0] ^= 1;
        let images = [a, b, c, d, image(1, 1), image(1, 9), image(19, 1)];
        let dims = images.iter().map(|i| (i.w, i.h)).collect::<Vec<_>>();
        let frames = images.iter().map(Frame::new).collect::<Vec<_>>();
        let job = Job::new();
        let frames = frames.iter().collect::<Vec<_>>();
        let plans = plan(&frames, &job).unwrap();
        let p = plans[1].tiles[0];
        assert_eq!((p.back, p.x, p.y, p.edits), (1, 3, 5, 1));
        assert!(plans[1].tiles.iter().any(|h| h.back == 1 && h.edits == 0));
        for mode in 0..=5 {
            let code = encode(
                &frames,
                &plans,
                mode,
                &job,
                Budget {
                    bytes: usize::MAX,
                    probe: None,
                },
            )
            .unwrap()
            .unwrap();
            assert_eq!(code.costs.iter().sum::<usize>() + 5, code.data.len());
            let decoded = decode(&code.data, &dims).unwrap();
            for (want, got) in images.iter().zip(decoded) {
                assert_eq!(want.px, got.px)
            }
            let mut data = code.data;
            assert!(decode(&data[..data.len() - 1], &dims).is_err());
            data.push(0);
            assert!(decode(&data, &dims).is_err());
        }
    }

    #[test]
    fn invalid_geometry_modes_and_backward_addresses_fail_closed() {
        let tiny = [(1, 1); 2];
        for len in 0..5 {
            assert!(decode(&[0; 5][..len], &tiny).is_err())
        }
        assert!(decode(&[6, 0, 0, 0, 0], &tiny).is_err());
        for dim in [(0, 1), (1, 0), (513, 512), (16384, 1), (u32::MAX, u32::MAX)] {
            assert!(decode(&[0; 5], &[dim; 2]).is_err())
        }
        assert!(decode(&[0; 5], &[(512, 512); LIMIT / (512 * 512) + 1]).is_err());
        assert!(decode(&[0; 5], &[(1, 1); super::super::MAX + 1]).is_err());
        let frames = [Frame::new(&image(8, 8)), Frame::new(&image(8, 8))];
        let frames = frames.iter().collect::<Vec<_>>();
        for (back, x, y) in [(2, 0, 0), (1, 1, 0), (1, 0, 1)] {
            let plans = [
                Plan::default(),
                Plan {
                    shape: Default::default(),
                    splits: vec![],
                    tiles: vec![Hit {
                        back,
                        x,
                        y,
                        edits: 0,
                    }],
                },
            ];
            assert!(encode(
                &frames,
                &plans,
                1,
                &Job::new(),
                Budget {
                    bytes: usize::MAX,
                    probe: None
                }
            )
            .is_err());
        }
        let mut dec = Dec::new(&[0; 8]);
        assert!(Integer::default().code(&mut dec, 0).is_err());
    }

    #[test]
    fn shifted_children_round_trip_across_parent_seams() {
        let a = image(33, 27);
        let mut b = image(19, 17);
        // Four unrelated offsets, including the lower-right child's
        // top row followed by the next as-yet undecoded parent.
        for (k, (rx, ry)) in [(1, 3), (13, 9), (7, 17), (23, 7)].into_iter().enumerate() {
            for j in 0..4 {
                let src = ((ry + j) * 33 + rx) * 4;
                let dst = ((k / 2 * 4 + j) * 19 + k % 2 * 4) * 4;
                b.px[dst..dst + 16].copy_from_slice(&a.px[src..src + 16]);
            }
        }
        b.px[0] ^= 12;
        b.px[4 * (4 * 19 + 7) + 3] ^= 10;
        let frames = [Frame::new(&a), Frame::new(&b)];
        let ids = frames.iter().collect::<Vec<_>>();
        let job = Job::new();
        let mut plans = plan(&ids, &job).unwrap();
        assert_eq!(plans[1].tiles[0].back, 0);
        let (index, children) = plans[1].splits[0];
        assert_eq!(index, 0);
        assert!(children.iter().all(|h| h.back == 1));
        assert_eq!((children[0].x, children[0].y, children[0].edits), (1, 3, 1));
        assert_eq!(
            (children[3].x, children[3].y, children[3].edits),
            (23, 7, 1)
        );
        let run = |p: &[Plan]| {
            encode(
                &ids,
                p,
                3,
                &job,
                Budget {
                    bytes: usize::MAX,
                    probe: None,
                },
            )
        };
        let data = run(&plans).unwrap().unwrap().data;
        let got = decode(&data, &[(33, 27), (19, 17)]).unwrap();
        assert_eq!(got[0].px, a.px);
        assert_eq!(got[1].px, b.px);
        plans[1].splits[0].1[3].x = 32;
        assert!(run(&plans).is_err());
    }

    #[test]
    fn indexed_and_dense_history_and_rank_boundaries() {
        let mut frames = vec![];
        for n in [
            1u32, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 33, 64, 127, 128, 129, 255, 256, 257, 399,
        ] {
            let data = (0..1024).map(|i| i % n).collect::<Vec<_>>();
            let mut sorted = data.clone();
            sorted[512..].reverse();
            let f = Frame::pack(32, 32, sorted.clone());
            assert_eq!(f.indices.is_empty(), n > 256);
            let mut scratch = vec![];
            f.expand(&mut scratch);
            assert_eq!(scratch, sorted);
            frames.push(f);
        }
        let job = Job::new();
        let ids = frames.iter().collect::<Vec<_>>();
        let plans = plan(&ids, &job).unwrap();
        let trial = encode(
            &ids,
            &plans,
            3,
            &job,
            Budget {
                bytes: usize::MAX,
                probe: None,
            },
        )
        .unwrap()
        .unwrap();
        let got = decode(&trial.data, &vec![(32, 32); ids.len()]).unwrap();
        for (src, dst) in ids.iter().zip(got) {
            assert_eq!(src.rgba().px, dst.px);
        }
        assert!(encode(
            &ids,
            &plans,
            3,
            &job,
            Budget {
                bytes: trial.data.len(),
                probe: None
            }
        )
        .unwrap()
        .is_none());
        assert!(choose(&frames, &job, 5).unwrap().is_none());
    }

    #[test]
    fn screened_palette_trial_matches_full_search_on_repeated_sprites() {
        let mut seed = 9u32;
        let frames = (0..140)
            .map(|i| {
                let mut data = vec![];
                for j in 0..1024 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    data.push(((seed >> 28) + i * 19) * 65537 + j % 2);
                }
                Frame::pack(32, 32, data)
            })
            .collect::<Vec<_>>();
        let job = Job::new();
        let winner = choose(&frames, &job, usize::MAX).unwrap().unwrap();
        let ids = frames.iter().collect::<Vec<_>>();
        let plans = plan(&ids, &job).unwrap();
        for mode in 0..=5 {
            let code = encode(
                &ids,
                &plans,
                mode,
                &job,
                Budget {
                    bytes: usize::MAX,
                    probe: None,
                },
            )
            .unwrap()
            .unwrap();
            assert!(winner.data.len() <= code.data.len());
        }
        assert!(matches!(winner.data[0], 3 | 5));
        assert!(job
            .take_logs()
            .iter()
            .any(|s| s.contains("提前停止") && !s.contains("提前停止 0")));
    }

    #[test]
    fn shifted_recoloured_regions_have_a_strictly_smaller_complete_stream() {
        // Region boundaries move independently. The three-pixel halo must
        // work at odd image edges and across split tiles. Include hidden RGB.
        let frames: Vec<_> = (0..22usize).map(|step| {
            let (w, h) = (67 + step % 3, 63 + step % 4);
            let data = (0..w*h).map(|n| {
                let (x, y) = (n % w, n / w);
                let offset = if y < h / 2 { step * 2 } else { step * 5 };
                let z = ((x + offset) * 5 + y * 3) % 23;
                let col = if z < 3 { 1 } else if z < 7 { 2 } else { 3 };
                let alpha = if y % 11 == 0 { 0 } else { 0xff00_0000 };
                alpha | (step as u32 * 731 + col * 30001)
            }).collect();
            Frame::pack(w, h, data)
        }).collect();
        let ids: Vec<_> = frames.iter().collect();
        let dims: Vec<_> = ids.iter().map(|a| (a.width as u32, a.height as u32)).collect();
        let job = Job::new();
        let mut plans = plan(&ids, &job).unwrap();
        shape::propose(&ids, &mut plans, None, &job).unwrap();
        let trial = |mode| encode(&ids, &plans, mode, &job, Budget { bytes: usize::MAX, probe: None }).unwrap().unwrap();
        let local = trial(5);
        assert!(local.data.len() < trial(4).data.len());
        assert_eq!(local.data, trial(5).data);
        let best = choose(&frames, &job, usize::MAX).unwrap().unwrap();
        assert_eq!(best.data[0], 5);
        let output = decode(&best.data, &dims).unwrap();
        for (a, b) in frames.iter().zip(output) {
            assert_eq!(a.rgba().px, b.px);
        }
        for n in [0, 1, 4, local.data.len()/2, local.data.len()-1] {
            assert!(decode(&local.data[..n], &dims).is_err());
        }
    }

    #[test]
    fn deterministic_mixed_shapes_and_cancel() {
        let mut imgs = vec![image(16, 16); 14];
        for (i, img) in imgs.iter_mut().enumerate() {
            img.px[i * 4] ^= 1;
        }
        let job = Job::new();
        let imgs = imgs.iter().map(Frame::new).collect::<Vec<_>>();
        let trial = choose(&imgs, &job, usize::MAX).unwrap().unwrap();
        assert!(matches!(trial.data[0], 2 | 3 | 5));
        assert_eq!(
            trial.data,
            choose(&imgs, &job, usize::MAX).unwrap().unwrap().data
        );
        job.cancel();
        assert!(choose(&imgs, &job, usize::MAX).is_err());
        assert!(super::decode(&trial.data, &[(16, 16); 14], &job).is_err());
    }
}
