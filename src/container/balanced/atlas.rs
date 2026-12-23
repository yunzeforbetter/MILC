//! Shared, causal layers. Tables are reconstructed from decoded pixels.
//! A tag or a vote can nominate a value, never authorize a lossy copy.
use super::{next, Coder, Job, RgbaImage};

type Pixel = [u8; 4];
const CELLS: usize = 1 << 17;
const SLOTS: usize = 1 << 17;
pub(super) const LAYERS: u8 = 1;
pub(super) const TEXTURES: u8 = 2;
pub(super) const JOINT: u8 = 4;
pub(super) const ALL: u8 = LAYERS | TEXTURES | JOINT;

fn px(data: &[u8], i: usize) -> Pixel {
    data[4 * i..4 * i + 4].try_into().unwrap()
}

#[derive(Clone, Copy, Default)]
struct Consensus {
    key: u64,
    color: Pixel,
    votes: u8,
}
impl Consensus {
    fn learn(&mut self, key: u64, color: Pixel) {
        if self.key != key || self.votes == 0 {
            *self = Self {
                key,
                color,
                votes: 1,
            };
        } else if self.color == color {
            self.votes = (self.votes + 1).min(12);
        } else {
            self.votes -= 1;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Texture {
    key: u64,
    pixels: [Pixel; 4],
    support: u8,
}

// The entire upper row and the pixel immediately to the left are available
// before the first pixel of the phrase. Position is not part of the key.
fn context(data: &[u8], p: usize, w: usize) -> Option<u64> {
    let l = px(data, p - 1);
    let u = px(data, p - w);
    let ur = px(data, p - w + 1);
    let ul = px(data, p - w - 1);
    if l == u && u == ur && ur == ul {
        return None;
    }
    let a = u64::from(u32::from_le_bytes(l)) << 32 | u64::from(u32::from_le_bytes(u));
    let b = u64::from(u32::from_le_bytes(ul)) << 32 | u64::from(u32::from_le_bytes(ur));
    let h = a.wrapping_mul(0x9e3779b185ebca87).rotate_left(23) ^ b;
    Some(h.wrapping_mul(0xc2b2ae3d27d4eb4f).rotate_left(27))
}

fn phrase(data: &[u8], p: usize, w: usize) -> [Pixel; 4] {
    [
        px(data, p),
        px(data, p + 1),
        px(data, p + w),
        px(data, p + w + 1),
    ]
}

#[derive(Default, Clone, Copy)]
pub(super) struct Stats {
    pub(super) base: usize,
    pub(super) overlay: usize,
    pub(super) texture: usize,
    pub(super) paired: usize,
    pub(super) ranks: usize,
}

pub(super) struct Atlas {
    pub(super) mode: u8,
    base: Vec<Consensus>,
    textures: Vec<Texture>,
    mask: Vec<bool>,
    shape: u64,
    flags: Vec<u16>,
    prior: Vec<u8>,
    last: u8,
    pub(super) stats: Stats,
}

impl Atlas {
    pub(super) fn new(mode: u8) -> Self {
        Self {
            mode,
            base: vec![Consensus::default(); if mode & LAYERS != 0 { CELLS } else { 0 }],
            textures: vec![Texture::default(); if mode & TEXTURES != 0 { SLOTS } else { 0 }],
            mask: Vec::new(),
            shape: 0,
            flags: vec![0; 144],
            prior: Vec::new(),
            last: 0,
            stats: Stats::default(),
        }
    }
    fn bit<C: Coder>(&mut self, c: &mut C, k: usize, yes: bool) -> bool {
        let s = &mut self.flags[k];
        let z = (*s >> 8) as u32;
        let a = (*s & 255) as u32;
        let b = c.code(yes as u32, (4 * z + 1) * 65536 / (4 * (z + a) + 2));
        *s = next(*s, b);
        b != 0
    }
    pub(super) fn begin(&mut self, w: usize, h: usize) {
        self.shape = ((w as u64) << 32 | h as u64)
            .wrapping_mul(0x9e3779b185ebca87)
            .rotate_left(23);
        self.mask.clear();
        self.mask.resize(w.div_ceil(2), false);
        self.prior.clear();
        self.prior.resize(w, 0);
    }

    // A persistent layer at the same coordinate in same-sized frames.
    // Robust, saturating majority votes let foreground changes pass through.
    fn key(&self, i: usize) -> u64 {
        self.shape.wrapping_add(i as u64)
    }
    pub(super) fn remember(&mut self, img: &RgbaImage, job: &Job) -> Result<(), String> {
        let (w, h) = (img.w as usize, img.h as usize);
        for y in 0..h {
            if y % 32 == 0 {
                job.check()?;
            }
            for x in 0..w {
                let i = y * w + x;
                if i & 0xffff == 0 {
                    job.check()?;
                }
                if !self.base.is_empty() {
                    let k = self.key(i);
                    self.base[k as usize % CELLS].learn(k, px(&img.px, i));
                }
                if !self.textures.is_empty() && x > 0 && y > 0 && x + 1 < w && y + 1 < h {
                    let Some(key) = context(&img.px, i, w) else {
                        continue;
                    };
                    let value = phrase(&img.px, i, w);
                    let t = &mut self.textures[key as usize % SLOTS];
                    if t.key == key && t.pixels == value {
                        t.support = (t.support + 1).min(8);
                    } else if t.key == key && t.support > 1 {
                        t.support -= 1;
                    } else {
                        *t = Texture {
                            key,
                            pixels: value,
                            support: 1,
                        };
                    }
                }
            }
        }
        Ok(())
    }

    // The grid is two pixels high. Fully covered patches never share a
    // boundary with these aligned 2x2 phrases. Skip incomplete edges.
    pub(super) fn texture<C: Coder, const WRITE: bool>(
        &mut self,
        c: &mut C,
        data: &mut [u8],
        w: usize,
        x: usize,
        y: usize,
        covered: bool,
    ) -> bool {
        if self.textures.is_empty() {
            return false;
        }
        let col = x / 2;
        if (x | y) & 1 != 0 {
            return self.mask[col];
        }
        self.mask[col] = false;
        let p = y * w + x;
        if covered || x == 0 || y == 0 || x + 1 >= w || p + w + 1 >= data.len() / 4 {
            return false;
        }
        let Some(key) = context(data, p, w) else {
            return false;
        };
        let t = self.textures[key as usize % SLOTS];
        if t.support < 2 || t.key != key || t.pixels.iter().all(|&p| p == t.pixels[0]) {
            return false;
        }
        let prior = col > 0 && self.mask[col - 1];
        let k = 128 + usize::from(t.support.min(4)) + 8 * usize::from(prior);
        if !self.bit(c, k, WRITE && t.pixels == phrase(data, p, w)) {
            return false;
        }
        if !WRITE {
            for (i, value) in t.pixels.iter().enumerate() {
                let at = 4 * (p + (i / 2) * w + i % 2);
                data[at..at + 4].copy_from_slice(value);
            }
        }
        self.mask[col] = true;
        self.stats.texture += 1;
        true
    }

    // Condition the first two spatial decisions on both layers, before
    // consuming a single prediction bit at the current coordinate.
    pub(super) fn layer(
        &self,
        i: usize,
        x: usize,
        src: Option<Pixel>,
        a: Pixel,
        b: Pixel,
    ) -> Option<usize> {
        if self.base.is_empty() {
            return None;
        }
        let key = self.key(i);
        let v = self.base[key as usize % CELLS];
        let stable = v.key == key && v.votes >= 4;
        let p = src.or_else(|| stable.then_some(v.color))?;
        let left = if x == 0 { 0 } else { self.last as usize };
        Some(
            usize::from(p == a)
                + 2 * usize::from(p == b)
                + 4 * usize::from(src.is_none())
                + 8 * (left + 3 * self.prior[x] as usize),
        )
    }

    // The moving foreground and static background compete for probability
    // mass. Use causal left/above successes to select the context.
    pub(super) fn predict<C: Coder>(
        &mut self,
        c: &mut C,
        i: usize,
        x: usize,
        src: Option<Pixel>,
        target: Pixel,
        a: Pixel,
        b: Pixel,
    ) -> Option<Pixel> {
        if self.base.is_empty() {
            return None;
        }
        if x == 0 {
            self.last = 0;
        }
        let key = self.key(i);
        let v = self.base[key as usize % CELLS];
        let ctx = usize::from(self.last) + 3 * usize::from(self.prior[x]) + 9 * usize::from(a == b);

        if v.key == key
            && v.votes >= 4
            && (self.last == 2 || self.prior[x] == 2)
            && v.color != a
            && v.color != b
            && Some(v.color) != src
            && self.bit(
                c,
                40 + ctx + 18 * usize::from(v.votes >= 5),
                v.color == target,
            )
        {
            self.stats.base += 1;
            return Some(v.color);
        }
        None
    }
    pub(super) fn learn(&mut self, i: usize, x: usize, source: Option<Pixel>, val: Pixel) {
        if self.base.is_empty() {
            return;
        }
        let key = self.key(i);
        let v = self.base[key as usize % CELLS];
        self.last = if source == Some(val) {
            self.stats.overlay += 1;
            1
        } else if v.key == key && v.votes >= 2 && v.color == val {
            2
        } else {
            0
        };
        self.prior[x] = self.last;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ac::{Dec, Enc};

    #[test]
    fn layer_vote_survives_occlusion_and_respects_shape() {
        let mut t = Atlas::new(LAYERS);
        let job = Job::new();
        let val = [7, 23, 2, 0];
        let img = RgbaImage {
            w: 2,
            h: 1,
            px: [[4; 4], val].concat(),
        };
        t.begin(2, 1);
        for _ in 0..5 {
            t.remember(&img, &job).unwrap();
        }
        let mut other = img.clone();
        other.px[4] ^= 1;
        t.remember(&other, &job).unwrap();
        t.begin(2, 1);
        t.learn(0, 0, None, [4; 4]);
        let mut enc = Enc::new();
        assert_eq!(
            t.predict(&mut enc, 1, 1, None, val, [4; 4], [0; 4]),
            Some(val)
        );
        assert_eq!(
            t.predict(&mut enc, 1, 1, None, [0; 4], [4; 4], [0; 4]),
            None
        );
        assert_eq!(t.stats.base, 1);
        t.begin(1, 2);
        assert_eq!(t.layer(1, 0, None, val, [0; 4]), None);
    }

    #[test]
    fn texture_from_odd_location_and_one_byte_exception() {
        let mut t = Atlas::new(TEXTURES);
        let job = Job::new();
        let (w, h) = (9usize, 7usize);
        let img = RgbaImage {
            w: w as u32,
            h: h as u32,
            px: (0..w * h * 4).map(|i| i as u8).collect(),
        };
        t.begin(w, h);
        for _ in 0..2 {
            t.remember(&img, &job).unwrap();
        }
        let mut shifted = img.px.clone();
        shifted.rotate_left(4 * (w + 1));
        let p = 2 * w + 2;
        let mut enc = Enc::new();
        let mut changed = shifted.clone();
        changed[4 * (p + w + 1) + 3] ^= 1;
        assert!(!t.texture::<_, true>(&mut enc, &mut changed, w, 2, 2, false));
        assert!(t.texture::<_, true>(&mut enc, &mut shifted, w, 2, 2, false));
        assert!(t.texture::<_, true>(&mut enc, &mut shifted, w, 3, 3, false));
        let bits = enc.finish();
        let mut dec = Dec::new(&bits);
        let mut restored = shifted.clone();
        restored[4 * p..].fill(0);
        let mut reader = Atlas::new(TEXTURES);
        reader.begin(w, h);
        for _ in 0..2 {
            reader.remember(&img, &job).unwrap();
        }
        assert!(!reader.texture::<_, false>(&mut dec, &mut restored, w, 2, 2, false));
        assert!(reader.texture::<_, false>(&mut dec, &mut restored, w, 2, 2, false));
        assert_eq!(phrase(&restored, p, w), phrase(&shifted, p, w));
        assert!(dec.complete());
        assert!(!reader.texture::<_, false>(&mut dec, &mut restored, w, 8, 6, false));
    }
}
