//! MLC 11. References are decoded pixels, never hash matches.
//! Transform coefficients are in half-pixel units, rounded down.
use super::{bits, mix, supported, width, Coder, Entry, Frame, History, Img, Job, Plan, REF_WINDOW};
pub(in crate::pixcodec) const MODE: usize = 31;
type Pixel = [u8; 4];
const SLOTS: usize = 1 << 18;
const COLORS: usize = 4096;
const MATRICES: [[i32; 4]; 14] = [
    [2, 0, 0, 2],
    [-2, 0, 0, 2],
    [2, 0, 0, -2],
    [-2, 0, 0, -2],
    [0, 2, 2, 0],
    [0, -2, 2, 0],
    [0, 2, -2, 0],
    [0, -2, -2, 0],
    [1, 0, 0, 1],
    [4, 0, 0, 4],
    [2, 1, 0, 2],
    [2, -1, 0, 2],
    [2, 0, 1, 2],
    [2, 0, -1, 2],
];

#[derive(Default)]
pub(in crate::pixcodec) struct Index {
    pub(in crate::pixcodec) geometry: bool,
    pub(in crate::pixcodec) enhanced: bool,
    pub(in crate::pixcodec) sparse: bool,
    anchors: Vec<Entry>,
    older: Vec<Entry>,
    counts: Vec<u32>,
    hot: Vec<Pixel>,
    colors: Vec<Option<Pixel>>,
}

fn slot(c: Pixel) -> usize {
    mix(u32::from_le_bytes(c)) as usize % COLORS
}

// Commutative 3x3 fingerprint for the eight orthogonal orientations.
fn key(p: impl Fn(isize, isize) -> Pixel) -> Option<usize> {
    let center = u32::from_le_bytes(p(0, 0));
    let mut sum = 0u32;
    let mut different = false;
    for y in -1..=1 {
        for x in -1..=1 {
            let c = u32::from_le_bytes(p(x, y));
            different |= c != center;
            sum = sum.wrapping_add(mix(c));
        }
    }
    different.then(|| mix(sum ^ center.rotate_left(13)) as usize % SLOTS)
}

impl Index {
    pub(super) fn learn(&mut self, data: &[Pixel], w: usize, h: usize, id: u32, index: bool, job: &Job) -> Result<(), String> {
        if self.sparse {
            self.colors.resize(COLORS, None);
            if self.enhanced {
                self.counts.resize(COLORS, 0);
            }
            for &c in data {
                let k = slot(c);
                if self.enhanced {
                    if self.colors[k] != Some(c) {
                        self.counts[k] = 0;
                    }
                    self.counts[k] = self.counts[k].saturating_add(1);
                }
                self.colors[k] = Some(c);
            }
            if self.enhanced {
                let mut common: Vec<_> = self
                    .counts
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| **n != 0)
                    .map(|(i, &n)| (std::cmp::Reverse(n), i))
                    .collect();
                if common.len() > 32 {
                    common.select_nth_unstable(32);
                    common.truncate(32);
                }
                common.sort_unstable();
                self.hot = common.iter().map(|&(_, i)| self.colors[i].unwrap()).collect();
            }
        }
        if !index || !self.geometry {
            return Ok(());
        }
        self.anchors.resize(SLOTS, Entry::default());
        if self.enhanced {
            self.older.resize(SLOTS, Entry::default());
        }
        for y in 1..h - 1 {
            if y % 64 == 1 {
                job.check()?;
            }
            for x in 1..w - 1 {
                let pos = (y * w + x) as isize;
                if let Some(k) = key(|i, j| data[(pos + j * w as isize + i) as usize]) {
                    if self.enhanced && self.anchors[k].id != id {
                        self.older[k] = self.anchors[k];
                    }
                    self.anchors[k] = Entry {
                        id,
                        x: x as u16,
                        y: y as u16,
                    };
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Map {
    d: usize,
    kind: usize,
    x: usize,
    y: usize,
}

fn offset(kind: usize, u: usize, v: usize) -> (i32, i32) {
    let [a, b, c, d] = MATRICES[kind];
    ((a * u as i32 + b * v as i32) >> 1, (c * u as i32 + d * v as i32) >> 1)
}

impl Map {
    fn position(self, u: usize, v: usize) -> (usize, usize) {
        let (a, b) = offset(self.kind, u, v);
        ((self.x as i32 + a) as usize, (self.y as i32 + b) as usize)
    }
    fn valid(self, f: &Frame, w: usize, h: usize) -> bool {
        self.kind < MATRICES.len()
            && [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)].iter().all(|&(u, v)| {
                let (x, y) = self.position(u, v);
                x < f.w && y < f.h
            })
    }
    fn pixel(self, f: &Frame, u: usize, v: usize) -> Pixel {
        let (x, y) = self.position(u, v);
        f.pixels[y * f.w + x]
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Tile {
    map: Map,
    changes: usize,
    sparse: bool,
}

#[derive(Clone)]
pub(in crate::pixcodec) struct Layout {
    side: usize,
    tiles: Vec<Tile>,
}
impl Layout {
    // Use the same references and send every exception through the ordinary
    // predictor. Compare both full arithmetic trials, including all flags.
    pub(in crate::pixcodec) fn without_dictionary(&self) -> Option<Plan> {
        if !self.tiles.iter().any(|t| t.sparse) { return None; }
        let mut alternate = self.clone();
        for t in &mut alternate.tiles { t.sparse = false; }
        Some(Plan { tree: false, nodes: Vec::new(), extra: Some(alternate) })
    }
    pub(in crate::pixcodec) fn stats(&self) -> (usize, usize, usize) {
        (
            self.tiles.iter().filter(|t| t.map.kind != 0).count(),
            self.tiles.iter().filter(|t| t.sparse).count(),
            self.tiles.iter().filter(|t| t.sparse).map(|t| t.changes).sum(),
        )
    }
}

#[derive(Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}
fn rects(w: usize, h: usize, side: usize) -> impl Iterator<Item = Rect> {
    (0..h).step_by(side).flat_map(move |y| {
        (0..w).step_by(side).map(move |x| Rect {
            x,
            y,
            w: side.min(w - x),
            h: side.min(h - y),
        })
    })
}

impl Rect {
    fn pos(self, img: &Img, u: usize, v: usize) -> usize {
        (self.y + v) * img.w + self.x + u
    }
    fn choose(self, img: &Img, hist: &History, limit: usize) -> (Tile, i64) {
        // A patch needs at least three non-flat transitions to enter the shortlist.
        let mut previous = img.pixel(self.pos(img, 0, 0));
        let mut changes = 0;
        'rows: for v in 0..self.h {
            for u in 0..self.w {
                let c = img.pixel(self.pos(img, u, v));
                if c != previous {
                    changes += 1;
                    if changes == 3 {
                        break 'rows;
                    }
                    previous = c;
                }
            }
        }
        if changes < 3 {
            return (Tile::default(), 0);
        }
        let mut proposals = Vec::with_capacity(96);
        let mut push = |m: Map| {
            if m.d <= limit && hist.get(m.d).is_some_and(|f| m.valid(f, self.w, self.h)) && !proposals.contains(&m) {
                proposals.push(m);
            }
        };
        let geo = hist.extra.geometry;
        let deep = hist.extra.enhanced && geo;
        for d in 1..=limit.min(if deep && self.w * self.h >= 256 { 8 } else { 4 }) {
            let f = hist.get(d).unwrap();
            push(Map {
                d,
                kind: 0,
                x: self.x,
                y: self.y,
            });
            if !geo {
                continue;
            }
            if deep && d <= 2 {
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2)] {
                    if let (Some(x), Some(y)) = (self.x.checked_add_signed(dx), self.y.checked_add_signed(dy)) {
                        push(Map { d, kind: 0, x, y });
                    }
                }
            }
            for kind in 1..MATRICES.len() {
                let (a, b) = offset(kind, self.w - 1, self.h - 1);
                let x = self.x + (-a).max(0) as usize;
                let y = self.y + (-b).max(0) as usize;
                push(Map { d, kind, x, y });
                if kind == 8 {
                    push(Map {
                        d,
                        kind,
                        x: self.x / 2,
                        y: self.y / 2,
                    });
                }
                if kind == 9 {
                    push(Map {
                        d,
                        kind,
                        x: self.x * 2,
                        y: self.y * 2,
                    });
                }
                if kind < 8 && (self.x != 0 || self.y != 0) {
                    let (a, b) = offset(kind, self.x, self.y);
                    let (cx, cy) = offset(kind, img.w - 1, img.h - 1);
                    let x = if cx < 0 { f.w as i32 - 1 } else { 0 } + a;
                    let y = if cy < 0 { f.h as i32 - 1 } else { 0 } + b;
                    if x >= 0 && y >= 0 {
                        push(Map {
                            d,
                            kind,
                            x: x as usize,
                            y: y as usize,
                        });
                    }
                }
            }
        }
        if geo && self.w >= 3 && self.h >= 3 && !hist.extra.anchors.is_empty() {
            let mut hits = 0;
            'scan: for v in (1..self.h - 1).step_by(3) {
                for u in (1..self.w - 1).step_by(3) {
                    let p = self.pos(img, u, v) as isize;
                    let Some(k) = key(|i, j| img.pixel((p + j * img.w as isize + i) as usize)) else {
                        continue;
                    };
                    for &e in std::iter::once(&hist.extra.anchors[k]).chain(hist.extra.older.get(k)) {
                        let d = hist.serial.wrapping_sub(e.id) as usize + 1;
                        if d > limit {
                            continue;
                        }
                        let f = hist.get(d).unwrap();
                        if f.pixels.get(e.y as usize * f.w + e.x as usize) != Some(&img.pixel(p as usize)) {
                            continue;
                        }
                        for kind in 0..8 {
                            let (a, b) = offset(kind, u, v);
                            let x = e.x as i32 - a;
                            let y = e.y as i32 - b;
                            if x >= 0 && y >= 0 {
                                push(Map {
                                    d,
                                    kind,
                                    x: x as usize,
                                    y: y as usize,
                                });
                            }
                        }
                        hits += 1;
                        if hits == if deep { 10 } else { 4 } {
                            break 'scan;
                        }
                    }
                }
            }
        }
        let n = self.w * self.h;
        let mut best = (Tile::default(), 0);
        'maps: for m in proposals {
            let f = hist.get(m.d).unwrap();
            let mut bad = 0;
            for k in 0..16 {
                let i = k * (n - 1) / 15;
                if img.pixel(self.pos(img, i % self.w, i / self.w)) != m.pixel(f, i % self.w, i / self.w) {
                    bad += 1;
                }
                if bad > 5 {
                    break;
                }
            }
            if bad > 5 {
                continue;
            }
            let (mut diff, mut useful) = (0, 0);
            let mut last = img.pixel(self.pos(img, 0, 0));
            for v in 0..self.h {
                if diff * 3 > n {
                    continue 'maps;
                }
                for u in 0..self.w {
                    let c = img.pixel(self.pos(img, u, v));
                    if c != m.pixel(f, u, v) {
                        diff += 1;
                    } else if c != last {
                        useful += 1;
                    }
                    last = c;
                }
            }
            if diff * 3 > n || useful < 3 {
                continue;
            }
            let sparse = hist.extra.sparse && diff > 0 && diff * 8 <= n;
            if !geo && !sparse && diff > 0 {
                continue;
            }
            let gain = useful * 10i64 - diff as i64 * 3 - 12 - if (self.x, self.y) == (m.x, m.y) { 0 } else { 12 };
            if gain > best.1 {
                best = (
                    Tile {
                        map: m,
                        changes: diff,
                        sparse,
                    },
                    gain,
                );
            }
            if diff == 0 {
                break;
            }
        }
        best
    }
}

pub(in crate::pixcodec) fn plan(img: &Img, hist: &History, global: bool, job: &Job) -> Result<Option<Plan>, String> {
    if !supported(img) || hist.frames.is_empty() || !(hist.extra.geometry || hist.extra.sparse) {
        return Ok(None);
    }
    let limit = if global {
        hist.frames.len()
    } else {
        REF_WINDOW.min(hist.frames.len())
    };
    let whole = img.w.max(img.h);
    let mut best = None;
    let mut score = 24;
    let sizes = [whole, 16, 8];
    for (i, side) in sizes.into_iter().enumerate() {
        if i > 0 && (side >= whole || (side == 8 && whole > 128)) {
            continue;
        }
        let mut tiles = Vec::new();
        let mut gain = 0;
        let mut useful = false;
        for r in rects(img.w, img.h, side) {
            job.check()?;
            let (tile, g) = r.choose(img, hist, limit);
            useful |= tile.sparse || tile.map.kind != 0 || (tile.map.d > 0 && (tile.map.x != r.x || tile.map.y != r.y));
            tiles.push(tile);
            gain += g - 1;
        }
        if useful && gain > score {
            best = Some(Plan {
                tree: false,
                nodes: vec![],
                extra: Some(Layout { side, tiles }),
            });
            score = gain;
        }
        if whole <= 8 {
            break;
        }
    }
    Ok(best)
}

fn flag<C: Coder>(c: &mut C, freq: &mut [u32; 2], bit: bool) -> bool {
    let b = c.code(u32::from(bit), freq[1] * 65536 / (freq[0] + freq[1])) as usize;
    freq[b] += 1;
    if freq[0] + freq[1] >= 16384 {
        *freq = freq.map(|v| v.div_ceil(2));
    }
    b == 1
}

struct Residual {
    masks: [[u32; 2]; 4],
    hit: [u32; 2],
    hot: [u32; 2],
    ranks: [[u32; 2]; 32],
    enhanced: bool,
    repeat: [u32; 2],
    last: Option<Pixel>,
    changed: [[u32; 2]; 4],
    short: [[u32; 2]; 4],
}

impl Default for Residual {
    fn default() -> Self {
        Self {
            masks: [[1, 1], [1, 2], [1, 2], [1, 12]],
            hit: [1, 1],
            repeat: [3, 1],
            last: None,
            changed: [[1, 1]; 4],
            short: [[1, 1]; 4],
            hot: [1, 3],
            ranks: [[1, 1]; 32],
            enhanced: false,
        }
    }
}

impl Residual {
    fn code<C: Coder>(&mut self, c: &mut C, dict: &Index, base: Pixel, target: Pixel) -> Result<Pixel, String> {
        if let Some(last) = self.last {
            if flag(c, &mut self.repeat, last == target) {
                return Ok(last);
            }
        }
        let key = slot(target);
        let mut value = base;
        let hit = dict.colors.get(key) == Some(&Some(target));
        let cost = base
            .iter()
            .zip(target)
            .map(|(&x, y)| match y.wrapping_sub(x) {
                0 => 0,
                1..=7 | 249..=255 => 5,
                _ => 9,
            })
            .sum::<usize>();
        let rank = if self.enhanced {
            dict.hot.iter().position(|&v| v == target)
        } else {
            None
        };
        if flag(c, &mut self.hit, hit && (cost >= 12 || rank.is_some())) {
            if self.enhanced && flag(c, &mut self.hot, rank.is_some()) {
                let mut node = 1;
                for bit in (0..5).rev() {
                    let b = flag(c, &mut self.ranks[node], (rank.unwrap_or(0) >> bit) & 1 != 0);
                    node = node * 2 + usize::from(b);
                }
                value = *dict.hot.get(node - 32).ok_or("共享像素短编号越界")?;
            } else {
                let id = bits(c, key as u32, 12) as usize;
                value = dict.colors.get(id).copied().flatten().ok_or("无效的共享像素引用")?;
            }
        } else {
            for k in 0..4 {
                let delta = target[k].wrapping_sub(base[k]);
                if flag(c, &mut self.changed[k], delta != 0) {
                    let delta = if flag(c, &mut self.short[k], !(8..249).contains(&delta)) {
                        (bits(c, delta.wrapping_add(7) as u32, 4) as u8).wrapping_sub(7)
                    } else {
                        bits(c, delta as u32, 8) as u8
                    };
                    value[k] = base[k].wrapping_add(delta);
                }
            }
        }
        self.last = Some(value);
        Ok(value)
    }
}

pub(in crate::pixcodec) fn signal<C: Coder>(
    c: &mut C,
    img: &mut Img,
    hist: &History,
    layout: Option<&Layout>,
    enhanced: bool,
    job: &Job,
) -> Result<Vec<bool>, String> {
    if !supported(img) || hist.frames.is_empty() {
        return Err("仿射参考尺寸或历史无效".into());
    }
    let whole = img.w.max(img.h);
    let side = layout.map_or(whole, |p| p.side);
    let side = if c.code(u32::from(side != whole), 32768) == 0 {
        whole
    } else if c.code(u32::from(side == 8), 32768) == 1 {
        8
    } else {
        16
    };
    let mut copied = vec![false; img.w * img.h];
    let mut state = Residual {
        enhanced,
        ..Default::default()
    };
    let mut present = [3, 1];
    let mut moved = [3, 1];
    let mut oriented = [3, 1];
    let mut different = [1, 1];
    let mut direct = [1, 1];
    let mut prev = 1;
    for (i, r) in rects(img.w, img.h, side).enumerate() {
        job.check()?;
        let tile = layout.map(|l| l.tiles[i]).unwrap_or_default();
        let m = tile.map;
        if side != whole
            && !(if enhanced {
                flag(c, &mut present, m.d != 0)
            } else {
                c.code(u32::from(m.d != 0), 24576) != 0
            })
        {
            continue;
        }
        let d = if c.code(u32::from(m.d != prev), 24576) != 0 {
            if enhanced && flag(c, &mut direct, m.d <= 8) {
                1 + bits(c, m.d.saturating_sub(1) as u32, 3) as usize
            } else {
                1 + bits(c, m.d.saturating_sub(1) as u32, width(hist.frames.len())) as usize
            }
        } else {
            prev
        };
        prev = d;
        let f = hist.get(d).ok_or("仿射模板编号越界")?;
        let rotated = if enhanced {
            flag(c, &mut oriented, m.kind != 0)
        } else {
            c.code(u32::from(m.kind != 0), 24576) != 0
        };
        let kind = if rotated { bits(c, m.kind as u32, 4) as usize } else { 0 };
        if kind >= MATRICES.len() {
            return Err("无效的仿射矩阵".into());
        }
        let (a, b) = offset(kind, r.w - 1, r.h - 1);
        let standard = (r.x + (-a).max(0) as usize, r.y + (-b).max(0) as usize);
        let displaced = (m.x, m.y) != standard;
        let relocated = if enhanced {
            flag(c, &mut moved, displaced)
        } else {
            c.code(u32::from(displaced), 16384) != 0
        };
        let (x, y) = if !relocated {
            standard
        } else {
            (bits(c, m.x as u32, width(f.w)) as usize, bits(c, m.y as u32, width(f.h)) as usize)
        };
        let m = Map { d, kind, x, y };
        if !m.valid(f, r.w, r.h) {
            return Err("仿射模板区域越界".into());
        }
        let mask = if enhanced {
            flag(c, &mut different, tile.changes != 0)
        } else {
            c.code(u32::from(tile.changes != 0), 32768) != 0
        };
        let sparse = mask && c.code(u32::from(tile.sparse), 32768) != 0;
        let mut last_row = vec![true; r.w];
        for v in 0..r.h {
            if v % 64 == 0 {
                job.check()?;
            }
            let mut left = true;
            for (u, north) in last_row.iter_mut().enumerate() {
                let p = r.pos(img, u, v);
                let mut px = m.pixel(f, u, v);
                if mask {
                    let context = usize::from(left) + 2 * usize::from(*north);
                    left = flag(c, &mut state.masks[context], px == img.pixel(p));
                    *north = left;
                    if !left {
                        if !sparse {
                            continue;
                        }
                        px = state.code(c, &hist.extra, px, img.pixel(p))?;
                    }
                }
                copied[p] = true;
                for (plane, v) in img.v.iter_mut().zip(px) {
                    plane[p] = v;
                }
            }
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ac::{Dec, Enc};
    fn sample(w: usize, h: usize) -> Img {
        let mut out = Img::new(w, h);
        for i in 0..w * h {
            let p = mix(i as u32 + 712).to_le_bytes();
            for k in 0..4 {
                out.v[k][i] = if k == 0 && i % 3 == 0 { 0 } else { p[k] };
            }
        }
        out
    }

    #[test]
    fn all_matrices_sparse_hidden_pixels_and_cache() {
        let mut hist = History::default();
        hist.extra.sparse = true;
        let job = Job::new();
        hist.remember(&sample(64, 64), true, &job).unwrap();
        let f = hist.get(1).unwrap();
        for kind in 0..MATRICES.len() {
            let m = Map { kind, x: 24, y: 24, d: 1 };
            let mut image = Img::new(17, 13);
            assert!(m.valid(f, 17, 13));
            for i in 0..17 * 13 {
                let color = m.pixel(f, i % 17, i / 17);
                for k in 0..4 {
                    image.v[k][i] = color[k];
                }
            }
            for k in 0..4 {
                for i in [1, 2] {
                    image.v[k][i] = f.pixels.last().unwrap()[k];
                }
            }
            image.v[0][47] = 0;
            image.v[2][47] ^= 127;
            image.v[3][46] = image.v[3][46].wrapping_sub(7);
            let expected = image.v.clone();
            let layout = Layout {
                side: 17,
                tiles: vec![Tile {
                    map: m,
                    changes: 4,
                    sparse: true,
                }],
            };
            let mut enc = Enc::new();
            signal(&mut enc, &mut image, &hist, Some(&layout), false, &job).unwrap();
            assert_eq!(image.v, expected);
            let data = enc.finish();
            let mut dec = Dec::new(&data);
            let mut out = Img::new(17, 13);
            let done = signal(&mut dec, &mut out, &hist, None, false, &job).unwrap();
            assert!(done.iter().all(|&v| v) && dec.complete());
            assert_eq!(out.v, expected);
        }
    }

    #[test]
    fn enhanced_hot_colors_roundtrip_and_reject_empty_rank() {
        let mut index = Index { enhanced: true, sparse: true, ..Default::default() };
        let job = Job::new();
        let a = [0, 12, 71, 12];
        let b = [3, 49, 59, 0];
        index.learn(&[a, a, a, b], 2, 2, 1, false, &job).unwrap();
        assert_eq!(index.hot, [a, b]);
        let mut enc = Enc::new();
        let mut state = Residual { enhanced: true, ..Default::default() };
        let values = [a,b,b,a,[255,3,2,0]];
        for px in values { assert_eq!(state.code(&mut enc, &index, [0;4], px).unwrap(), px); }
        let data = enc.finish();
        let mut dec = Dec::new(&data);
        let mut reader = Residual { enhanced: true, ..Default::default() };
        for px in values { assert_eq!(reader.code(&mut dec, &index, [0;4], [0;4]).unwrap(), px); }
        assert!(dec.complete());
        let mut reader = Residual { enhanced: true, ..Default::default() };
        assert!(reader.code(&mut Dec::new(&data), &Index::default(), [0;4], [0;4]).is_err());
    }

    #[test]
    fn invalid_references_and_dictionary_slots() {
        let job = Job::new();
        let mut hist = History::default();
        let mut img = sample(32, 32);
        hist.remember(&img, true, &job).unwrap();
        for m in [
            Map { d: 1, kind: 1, x: 2, y: 0 },
            Map {
                d: 1,
                kind: 14,
                x: 1,
                y: 1,
            },
            Map { d: 1, kind: 9, x: 0, y: 0 },
        ] {
            let plan = Layout {
                side: 32,
                tiles: vec![Tile { map: m, ..Tile::default() }],
            };
            assert!(signal(&mut Enc::new(), &mut img, &hist, Some(&plan), false, &job).is_err());
        }
        let mut enc = Enc::new();
        enc.code(1, 32768);
        bits(&mut enc, 54, 12);
        assert!(Residual::default()
            .code(&mut Dec::new(&enc.finish()), &hist.extra, [0; 4], [0; 4])
            .is_err());
    }

    #[test]
    fn affine_stream_and_following_image() {
        use crate::pixcodec::{Decoder, Encoder, AFFINE_TAG};
        let job = Job::new();
        let mut encoder = Encoder::new(false);
        encoder.model.experts = crate::pixcodec::prediction::Experts::new(127);
        encoder.model.sharing = crate::pixcodec::shared::Sharing::new(127);
        encoder.model.extended = false;
        encoder.try_patterns = false;
        encoder.history.extra.enhanced = false;
        encoder.history.extra.sparse = true;
        encoder.history.extra.geometry = true;
        encoder.global = true;
        let base = sample(37, 35);
        let mut target = Img::new(37, 35);
        for y in 0..35 {
            for x in 0..37 {
                for k in 0..4 {
                    target.v[k][y * 37 + x] = base.v[k][y * 37 + 36 - x];
                }
            }
        }
        target.v[0][12] = 0;
        target.v[3][12] ^= 19;
        let images = [base.to_rgba(), target.to_rgba(), sample(23, 17).to_rgba()];
        for im in &images {
            encoder.add(im, &job).unwrap();
        }
        let data = encoder.finish();
        assert!(data.starts_with(AFFINE_TAG));
        let mut decoder = Decoder::new(&data).unwrap();
        for im in images {
            assert_eq!(decoder.next(im.w, im.h, &job).unwrap().px, im.px);
        }
        decoder.finish().unwrap();
        let mut bad = data;
        bad[4] = 126;
        assert!(Decoder::new(&bad).is_err());
    }

    #[test]
    fn detects_local_rotation_mirror_and_non_grid_translation() {
        let job = Job::new();
        let mut hist = History::default();
        hist.extra.geometry = true;
        hist.extra.sparse = true;
        hist.remember(&sample(48, 48), true, &job).unwrap();
        let f = hist.get(1).unwrap();
        let maps = [
            Map { d: 1, x: 3, y: 5, kind: 0 },
            Map {
                d: 1,
                x: 32,
                y: 12,
                kind: 5,
            },
            Map {
                d: 1,
                x: 33,
                y: 3,
                kind: 1,
            },
            Map {
                d: 1,
                x: 4,
                y: 32,
                kind: 6,
            },
        ];
        let mut img = Img::new(32, 32);
        for (r, m) in rects(32, 32, 16).zip(maps) {
            for v in 0..16 {
                for u in 0..16 {
                    let i = r.pos(&img, u, v);
                    let color = m.pixel(f, u, v);
                    for k in 0..4 {
                        img.v[k][i] = color[k];
                    }
                }
            }
        }
        img.v[0][77] ^= 11;
        let layout = plan(&img, &hist, true, &job).unwrap().unwrap().extra.unwrap();
        assert_eq!(layout.side, 16);
        assert_eq!(layout.stats(), (3, 1, 1));
        let mut enc = Enc::new();
        let expected = img.v.clone();
        signal(&mut enc, &mut img, &hist, Some(&layout), false, &job).unwrap();
        let data = enc.finish();
        let mut out = Img::new(32, 32);
        signal(&mut Dec::new(&data), &mut out, &hist, None, false, &job).unwrap();
        assert_eq!(out.v, expected);
    }
}
