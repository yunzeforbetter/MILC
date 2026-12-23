//! Sliding-window cross-frame references. Only the encoder builds the index.
//! Hash matches are hints. A reference is emitted only after checking all 64 pixels.
use super::{number, Coder, Job, Model, RgbaImage};
use std::collections::VecDeque;
mod residual;

const BAD: &str = "无效的共享纹理引用";
const SLOTS: usize = 1 << 17;
const MEMORY: usize = 8 << 20;
const FRAMES: usize = 256;
const N: usize = 8;
type Pixel = [u8; 4];
type Tile = [Pixel; 64];

#[derive(Default, Copy, Clone)]
struct Ref {
    frame: u32,
    pos: u32,
}
#[derive(Default, Clone, Copy, PartialEq, Debug)]
struct Map {
    mode: u8,
    colors: [Pixel; 4],
}
fn px(data: &[u8], p: usize) -> Pixel {
    data[4 * p..4 * p + 4].try_into().unwrap()
}
fn sub(a: Pixel, b: Pixel) -> Pixel {
    std::array::from_fn(|k| a[k].wrapping_sub(b[k]))
}
fn add(a: Pixel, b: Pixel) -> Pixel {
    std::array::from_fn(|k| a[k].wrapping_add(b[k]))
}
fn block(data: &[u8], pos: usize, w: usize) -> Tile {
    std::array::from_fn(|i| px(data, pos + (i / 8) * w + i % 8))
}
fn busy(tile: &Tile) -> bool {
    tile.windows(2).filter(|p| p[0] != p[1]).take(9).count() >= 9
}
// Fingerprints use channel differences and colour equality respectively.
// The equality pattern is invariant under a local palette permutation.
fn keys(data: &[u8], p: usize, w: usize) -> (usize, usize) {
    let mut d = 0x9747b28cu32;
    let mut pattern = 0u32;
    let mut last = px(data, p);
    let first = last;
    for i in [
        3, 6, 9, 12, 15, 18, 22, 24, 27, 30, 33, 37, 40, 43, 47, 50, 53, 56, 59, 63,
    ] {
        let c = px(data, p + i / 8 * w + i % 8);
        d = (d ^ u32::from_le_bytes(sub(c, last)))
            .rotate_left(11)
            .wrapping_mul(0x9e3779b1);
        pattern = pattern.rotate_left(3) ^ ((c == first) as u32 + 2 * (c == last) as u32);
        last = c;
    }
    (
        (d >> 15) as usize,
        (pattern.wrapping_mul(0x9e3779b1) >> 15) as usize,
    )
}
fn mapping(a: &Tile, b: &Tile) -> Option<Map> {
    let offset = sub(b[0], a[0]);
    let mut m = Map::default();
    if a.iter().zip(b).all(|(&x, &y)| add(x, offset) == y) {
        m.mode = u8::from(offset != [0; 4]);
        m.colors[0] = offset;
        return Some(m);
    }
    let mut palette = [[0; 4]; 4];
    let mut n = 0;
    for (&x, &y) in a.iter().zip(b) {
        if let Some(k) = palette[..n].iter().position(|&v| v == x) {
            if m.colors[k] != y {
                return None;
            }
        } else {
            if n == 4 {
                return None;
            }
            palette[n] = x;
            m.colors[n] = y;
            n += 1;
        }
    }
    m.mode = 2;
    Some(m)
}

fn transmit<C: Coder>(
    c: &mut C,
    model: &mut Model,
    src: Tile,
    map: Map,
) -> Result<(Tile, Map), String> {
    let mut dst = src;
    let mut m = Map::default();
    if model.flag(c, 5250, map.mode != 0) {
        if model.flag(c, 5251, map.mode == 2) {
            m.mode = 2;
            let mut palette = [[0; 4]; 4];
            let mut n = 0;
            for (p, &color) in dst.iter_mut().zip(&src) {
                let idx = if let Some(k) = palette[..n].iter().position(|&v| v == color) {
                    k
                } else {
                    if n == 4 {
                        return Err(BAD.into());
                    }
                    palette[n] = color;
                    m.colors[n] = color;
                    if model.flag(c, 5252, map.colors[n] != color) {
                        for k in 0..4 {
                            if model.flag(c, 5260 + k, map.colors[n][k] != color[k]) {
                                m.colors[n][k] = number(c, map.colors[n][k] as usize, 8) as u8;
                            }
                        }
                    }
                    n += 1;
                    n - 1
                };
                *p = m.colors[idx];
            }
        } else {
            m.mode = 1;
            for k in 0..4 {
                if model.flag(c, 5264 + k, map.colors[0][k] != 0) {
                    m.colors[0][k] = number(c, map.colors[0][k] as usize, 8) as u8;
                }
            }
            for v in &mut dst {
                *v = add(*v, m.colors[0]);
            }
        }
    }
    Ok((dst, m))
}

#[derive(Clone, Copy)]
struct Previous {
    id: usize,
    dx: i64,
    dy: i64,
    from: Tile,
    to: Tile,
    mode: u8,
}
impl Previous {
    fn project(self, frames: &VecDeque<RgbaImage>, p: usize, w: usize) -> Option<(usize, usize)> {
        let f = frames.get(self.id)?;
        let x = (p % w) as i64 + self.dx;
        let y = (p / w) as i64 + self.dy;
        if x < 0 || y < 0 || x + 8 > i64::from(f.w) || y + 8 > i64::from(f.h) {
            return None;
        }
        Some((self.id, y as usize * f.w as usize + x as usize))
    }
    fn recolor(self, src: Tile) -> Option<Tile> {
        match self.mode {
            0 => Some(src),
            1 => {
                let d = sub(self.to[0], self.from[0]);
                Some(src.map(|x| add(x, d)))
            }
            _ => {
                let mut out = src;
                for x in &mut out {
                    *x = self.to[self.from.iter().position(|v| v == x)?];
                }
                Some(out)
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Dictionary {
    previous: Option<Previous>,
    pub reused: usize,
    pub approximate: bool,
    pub partial: usize,
    pub corrections: usize,
    weak: Vec<Ref>,
    frames: VecDeque<RgbaImage>,
    count: u32,
    bytes: usize,
    table: Vec<Ref>,
    pub hits: usize,
    pub shifted: usize,
    pub mapped: usize,
}
impl Dictionary {
    pub fn with_residuals() -> Self {
        Self {
            approximate: true,
            ..Self::default()
        }
    }
    pub fn remember(&mut self, img: &RgbaImage, write: bool, job: &Job) -> Result<(), String> {
        self.previous = None;
        if img.px.len() > MEMORY || img.w < 8 || img.h < 8 {
            return Ok(());
        }
        self.count = self.count.checked_add(1).ok_or(BAD)?;
        if write {
            if self.table.is_empty() {
                self.table.resize(SLOTS * 2, Ref::default());
                if self.approximate {
                    self.weak.resize(residual::INDEX, Ref::default());
                }
            }
            let (w, h) = (img.w as usize, img.h as usize);
            for y in 0..=h - N {
                if y % 32 == 0 {
                    job.check()?;
                }
                for x in 0..=w - N {
                    let p = y * w + x;
                    let seed = px(&img.px, p);
                    if seed == px(&img.px, p + 7)
                        && seed == px(&img.px, p + 7 * w)
                        && seed == px(&img.px, p + 3 * w + 3)
                        && seed == px(&img.px, p + 7 * w + 7)
                    {
                        continue;
                    }
                    let (a, b) = keys(&img.px, p, w);
                    let r = Ref {
                        frame: self.count,
                        pos: p as u32,
                    };
                    if self.approximate {
                        for k in residual::anchors(&img.px, p, w) {
                            self.weak[k] = r;
                        }
                    }
                    self.table[a] = r;
                    if b != 0 {
                        self.table[SLOTS + b] = r;
                    }
                }
            }
        }
        self.bytes += img.px.len();
        self.frames.push_front(img.clone());
        while self.bytes > MEMORY || self.frames.len() > FRAMES {
            self.bytes -= self.frames.pop_back().unwrap().px.len();
        }
        Ok(())
    }
    fn find(&self, data: &[u8], p: usize, w: usize) -> Option<(usize, usize, Map)> {
        if self.table.is_empty() {
            return None;
        }
        let wanted = block(data, p, w);
        if !busy(&wanted) {
            return None;
        }
        let (a, b) = keys(data, p, w);
        for r in [self.table[a], self.table[SLOTS + b]] {
            let age = (self.count - r.frame) as usize;
            let Some(f) = self.frames.get(age) else {
                continue;
            };
            let tile = block(&f.px, r.pos as usize, f.w as usize);
            if let Some(m) = mapping(&tile, &wanted) {
                // A per-tile palette is too expensive on plain edges.
                if m.mode == 2 && wanted.windows(2).filter(|p| p[0] != p[1]).take(26).count() < 26 {
                    continue;
                }
                return Some((age, r.pos as usize, m));
            }
        }
        None
    }
    pub fn code<C: Coder, const WRITE: bool>(
        &mut self,
        c: &mut C,
        model: &mut Model,
        data: &mut [u8],
        p: usize,
        w: usize,
        previous: bool,
    ) -> Result<bool, String> {
        if w < 8 || p % w + 8 > w || p / w + 8 > data.len() / 4 / w {
            return Err(BAD.into());
        }
        if self.frames.is_empty() {
            return Ok(false);
        }
        let hit = if WRITE {
            self.find(data, p, w).or_else(|| self.near(data, p, w))
        } else {
            None
        };
        if !model.flag(c, 5240 + usize::from(previous), hit.is_some()) {
            return Ok(false);
        }
        let (id, pos, m) = hit.unwrap_or_default();
        let projected = self
            .previous
            .and_then(|prev| prev.project(&self.frames, p, w));
        let (id, pos) = match projected {
            Some(pair) if model.flag(c, 5270, WRITE && pair == (id, pos)) => pair,
            _ => {
                let id = if self.approximate && model.flag(c, 5480, id == 0) {
                    0
                } else {
                    number(c, id, bits(self.frames.len()))
                };
                let f = self.frames.get(id).ok_or(BAD)?;
                if self.approximate && f.w as usize == w && model.flag(c, 5481, pos == p) {
                    (id, p)
                } else {
                    (id, number(c, pos, bits(f.px.len() / 4)))
                }
            }
        };
        let f = self.frames.get(id).ok_or(BAD)?;
        let sw = f.w as usize;
        if pos % sw + 8 > sw || pos / sw + 8 > f.h as usize {
            return Err(BAD.into());
        }
        let src = block(&f.px, pos, sw);
        let previous = self
            .previous
            .and_then(|v| v.recolor(src).map(|out| (out, v.mode)));
        let mut wanted = [[0; 4]; 64];
        if WRITE {
            wanted = block(data, p, w);
        }
        let (mut dst, mode) = match previous {
            Some((out, mode))
                if model.flag(
                    c,
                    5271 + mode as usize,
                    WRITE
                        && (out == wanted
                            || (self.approximate
                                && m.mode < 2
                                && mode == m.mode
                                && sub(out[0], src[0]) == m.colors[0])),
                ) =>
            {
                self.reused += 1;
                (out, mode)
            }
            _ => {
                let (out, map) = transmit(c, model, src, m)?;
                (out, map.mode)
            }
        };
        self.previous = Some(Previous {
            id,
            dx: (pos % sw) as i64 - (p % w) as i64,
            dy: (pos / sw) as i64 - (p / w) as i64,
            from: src,
            to: dst,
            mode,
        });
        if self.approximate {
            let corrections = residual::correct::<_, WRITE>(c, model, &mut dst, &wanted)?;
            self.partial += usize::from(corrections > 0);
            self.corrections += corrections;
        }
        if WRITE {
            if dst != wanted {
                return Err(BAD.into());
            }
        } else {
            for (i, px) in dst.iter().enumerate() {
                let offset = 4 * (p + i / 8 * w + i % 8);
                data[offset..offset + 4].copy_from_slice(px);
            }
        }
        self.hits += 1;
        self.shifted += usize::from(pos % sw % 8 != 0 || pos / sw % 8 != 0);
        self.mapped += usize::from(mode != 0);
        Ok(true)
    }
}
// Screen exact and approximate streams independently in a single pass.
// Entries in this probe never participate in decoding.
pub(super) fn worthwhile(
    frames: &[RgbaImage],
    bytes: usize,
    job: &Job,
) -> Result<(bool, bool), String> {
    let mut dict = Dictionary::with_residuals();
    let mut near = 0;
    let mut points = 0;
    let threshold = (bytes / (128 << 10)).clamp(3, 72);
    for img in frames {
        job.check()?;
        let (w, h) = (img.w as usize, img.h as usize);
        if w < 8 || h < 8 || img.px.len() > MEMORY {
            continue;
        }
        for y in (0..=h - 8).step_by(8) {
            if y % 128 == 0 {
                job.check()?;
            }
            for x in (0..=w - 8).step_by(8) {
                if let Some((id, pos, map)) = dict.find(&img.px, y * w + x, w) {
                    let sw = dict.frames[id].w as usize;
                    if map.mode == 0 && pos % sw % 8 == 0 && pos / sw % 8 == 0 {
                        continue;
                    }
                    let t = block(&img.px, y * w + x, w);
                    if t.windows(2)
                        .filter(|pair| pair[0] != pair[1])
                        .take(20)
                        .count()
                        >= 20
                    {
                        points += 1;
                    }
                } else if near < threshold && dict.near(&img.px, y * w + x, w).is_some() {
                    near += 1;
                }
                if points >= threshold && near >= threshold {
                    return Ok((true, true));
                }
            }
        }
        dict.remember(img, true, job)?;
    }
    Ok((points >= threshold, near >= threshold))
}

fn bits(n: usize) -> usize {
    (usize::BITS - (n - 1).leading_zeros()) as usize
}

#[cfg(test)]
mod tests {
    use super::super::{Reader, Writer, TEXTURE};
    use super::*;
    use crate::ac::{Dec, Enc};

    #[test]
    fn partial_tint_reuse_survives_first_pixel_edits() {
        use super::super::APPROX;
        let job = Job::new();
        let mut seed = 123u32;
        let mut f = RgbaImage {
            w: 25,
            h: 21,
            px: Vec::new(),
        };
        for _ in 0..25 * 21 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let mut color = seed.to_le_bytes();
            color[3] = 0;
            f.px.extend_from_slice(&color);
        }
        let mut out = RgbaImage {
            w: 16,
            h: 8,
            px: Vec::new(),
        };
        for y in 0..8 {
            for x in 0..16 {
                let mut color = add(px(&f.px, (y + 13) * 25 + x + 9), [7, 222, 134, 0]);
                if x % 8 == 0 && y == 0 {
                    color[2] ^= 128;
                }
                if x == 15 && y == 7 {
                    color[3] = 255;
                }
                out.px.extend_from_slice(&color);
            }
        }
        for local in [false, true] {
            let mut writer = if local {
                Writer::local(false)
            } else {
                Writer::new(false)
            };
            writer.mem.texture = Some(Dictionary::with_residuals());
            writer.add(&f, &job).unwrap();
            writer.add(&out, &job).unwrap();
            let d = writer.mem.texture.as_ref().unwrap();
            assert_eq!(
                (d.shifted, d.mapped, d.partial, d.corrections, d.reused),
                (2, 2, 2, 3, 1)
            );
            let data = writer.finish();
            assert!(data.starts_with(APPROX));
            let verify = |bytes: &[u8]| -> Result<(), String> {
                let mut reader = Reader::new(bytes)?;
                for frame in [&f, &out] {
                    if reader.next(frame.w, frame.h, &job)?.px != frame.px {
                        return Err(BAD.into());
                    }
                }
                reader.finish()
            };
            verify(&data).unwrap();
            assert!(verify(&data[..data.len() - 1]).is_err());
            assert!(Reader::new(b"B20D\x04xxxx").is_err());
        }
    }

    #[test]
    fn sparse_dense_and_all_wrapped_channel_values() {
        let src = [[255, 0, 128, 0]; 64];
        let mut expected = vec![src];
        for n in [1, 18, 19, 64] {
            let mut t = src;
            for v in &mut t[..n] {
                *v = add(*v, [127, 127, 127, 0]);
            }
            expected.push(t);
        }
        for k in 0..4 {
            expected.push(std::array::from_fn(|i| {
                let v = (64 * k + i) as u8;
                add(src[i], [v, !v, v.wrapping_mul(17), v.wrapping_add(128)])
            }));
        }
        let mut model = Model::new(true);
        let mut enc = Enc::new();
        for t in &expected {
            let mut tile = src;
            let n = residual::correct::<_, true>(&mut enc, &mut model, &mut tile, t).unwrap();
            assert_eq!(n, t.iter().filter(|&&v| v != src[0]).count());
            assert_eq!(&tile, t);
        }
        let data = enc.finish();
        let mut dec = Dec::new(&data);
        let mut model = Model::new(true);
        for t in &expected {
            let mut tile = src;
            residual::correct::<_, false>(&mut dec, &mut model, &mut tile, &src).unwrap();
            assert_eq!(&tile, t);
        }
        assert!(dec.complete());
    }

    #[test]
    fn reject_empty_correction_and_invalid_density() {
        for malformed in [0, 1, 2] {
            let mut model = Model::new(true);
            let mut enc = Enc::new();
            model.flag(&mut enc, 5400, true);
            let dense = malformed == 2;
            model.flag(&mut enc, 5401, dense);
            model.flag(&mut enc, 5402 + usize::from(dense), false);
            let base = 5410 + usize::from(dense) * 32;
            for y in 0..8 {
                model.flag(
                    &mut enc,
                    base + usize::from(y == 1 && dense),
                    y == 0 && malformed != 0,
                );
                if y == 0 && malformed != 0 {
                    for x in 0..8 {
                        let on = dense && x == 7;
                        model.flag(&mut enc, base + 2, on);
                        if on {
                            for k in 0..4 {
                                let mut node = 1;
                                for bit in (0..8).rev() {
                                    let one = k == 0 && bit == 1;
                                    model.flag(&mut enc, 5600 + (k + 4) * 256 + node, one);
                                    node = 2 * node + usize::from(one);
                                }
                            }
                        }
                    }
                }
            }
            let data = enc.finish();
            let mut out = [[0; 4]; 64];
            assert!(residual::correct::<_, false>(
                &mut Dec::new(&data),
                &mut Model::new(true),
                &mut out,
                &[[0; 4]; 64]
            )
            .is_err());
        }
    }

    #[test]
    fn unaligned_corner_tint_and_hidden_rgb() {
        let job = Job::new();
        let mut f = RgbaImage {
            w: 23,
            h: 21,
            px: vec![],
        };
        for i in 0..23 * 21 {
            let g = (i * i + i / 5) as u8;
            f.px.extend_from_slice(&[
                g,
                (i * 41) as u8,
                (i * 13 + 17) as u8,
                if i % 9 == 0 { 0 } else { 238 },
            ]);
        }
        let mut out = RgbaImage {
            w: 16,
            h: 16,
            px: vec![0; 16 * 16 * 4],
        };
        for y in 0..8 {
            for x in 0..16 {
                let k = 4 * ((8 + y) * 16 + x);
                out.px[k..k + 4]
                    .copy_from_slice(&add(px(&f.px, (y + 9) * 23 + x + 3), [12, 113, 233, 0]));
            }
        }
        for local in [true, false] {
            let mut writer = if local {
                Writer::local(false)
            } else {
                Writer::new(false)
            };
            writer.mem.texture = Some(Dictionary::default());
            writer.add(&f, &job).unwrap();
            writer.add(&out, &job).unwrap();
            let d = writer.mem.texture.as_ref().unwrap();
            assert_eq!((d.hits, d.shifted, d.mapped, d.reused), (2, 2, 2, 1));
            let buf = writer.finish();
            assert!(buf.starts_with(TEXTURE));
            let verify = |data: &[u8]| -> Result<(), String> {
                let mut r = Reader::new(data)?;
                for img in [&f, &out] {
                    if r.next(img.w, img.h, &job)?.px != img.px {
                        return Err(BAD.into());
                    }
                }
                r.finish()
            };
            assert!(verify(&buf).is_ok());
            assert!(verify(&buf[..buf.len() - 1]).is_err());
            assert!(Reader::new(b"B19D\x04xxxx").is_err());
        }
    }

    #[test]
    fn palette_remap_roundtrip_and_reject_inconsistent_values() {
        let a: Tile = std::array::from_fn(|k| [(k % 4) as u8, 0, 0, 255]);
        let mut b = a.map(|p| [p[0] * p[0], 32, 8, p[0]]);
        let m = mapping(&a, &b).unwrap();
        assert_eq!(m.mode, 2);
        let mut e = Enc::new();
        let (actual, _) = transmit(&mut e, &mut Model::new(true), a, m).unwrap();
        assert_eq!(actual, b);
        let bytes = e.finish();
        let mut d = Dec::new(&bytes);
        let (actual, _) = transmit(&mut d, &mut Model::new(true), a, Map::default()).unwrap();
        assert_eq!(actual, b);
        assert!(d.complete());
        b[61][1] ^= 4;
        assert!(mapping(&a, &b).is_none());
    }

    #[test]
    fn bounded_dictionary_rejects_bad_coordinates() {
        let job = Job::new();
        let img = RgbaImage {
            w: 8,
            h: 8,
            px: vec![17; 256],
        };
        let mut dict = Dictionary::default();
        let mut enc = Enc::new();
        let mut model = Model::new(true);
        for _ in 0..300 {
            dict.remember(&img, false, &job).unwrap();
        }
        assert_eq!(dict.frames.len(), FRAMES);
        assert!(dict
            .code::<_, true>(&mut enc, &mut model, &mut img.px.clone(), 1, 8, false)
            .is_err());
        model.flag(&mut enc, 5240, true);
        number(&mut enc, 0, 8);
        number(&mut enc, 1, 6);
        let bytes = enc.finish();
        assert!(dict
            .code::<_, false>(
                &mut Dec::new(&bytes),
                &mut Model::new(true),
                &mut img.px.clone(),
                0,
                8,
                false
            )
            .is_err());
        let big = RgbaImage {
            w: 1024,
            h: 1024,
            px: vec![84; 4 << 20],
        };
        for _ in 0..3 {
            dict.remember(&big, false, &job).unwrap();
        }
        assert_eq!(dict.bytes, MEMORY);
        assert_eq!(dict.frames.len(), 2);
    }
}
