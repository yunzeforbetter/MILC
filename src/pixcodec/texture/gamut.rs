//! Integer colour generators. Generate possible byte triples once, then
//! integrate a two-population distribution exactly using the support mask.
//! No source profile is assumed. An exception always remains encodable.
use super::{med, Img, Interval};
use std::sync::OnceLock;

#[derive(Clone, Copy, Default)]
struct Mask([u64; 4]);
impl Mask {
    fn insert(&mut self, v: usize) {
        self.0[v >> 6] |= 1u64 << (v & 63);
    }
    fn prefix(&self, n: usize) -> u32 {
        let mut count = 0;
        for i in 0..n / 64 {
            count += self.0[i].count_ones();
        }
        if n % 64 != 0 {
            count += (self.0[n / 64] & ((1u64 << (n & 63)) - 1)).count_ones();
        }
        count
    }
    fn mass(&self, base: usize, n: usize) -> u32 {
        let lo = base.saturating_sub(n / 2).min(256 - n);
        self.prefix(lo + n) - self.prefix(lo)
    }
}

struct Profile {
    blue: Vec<Mask>,
    red: Vec<Mask>,
}
impl Profile {
    fn build(photo: bool) -> Self {
        let mut p = Self {
            blue: vec![Mask::default(); 65536],
            red: vec![Mask::default(); 65536],
        };
        for u in 0i32..256 {
            for v in 0..256 {
                // Photo YCC fixed-point conversion (PCD 042). A one-third
                // green rounding bias is a modelling choice. The second
                // generator is full-range JPEG YCbCr with nearest rounding.
                let (step, r, g, b) = if photo {
                    let cb = (u - 156) * 22179;
                    let cr = (v - 137) * 18215;
                    (
                        13584,
                        cr,
                        3333 + (-194 * cb - 509 * cr).div_euclid(1000),
                        cb,
                    )
                } else {
                    let cb = u - 128;
                    let cr = v - 128;
                    (
                        10000,
                        5000 + 14020 * cr,
                        5000 - 3441 * cb - 7141 * cr,
                        5000 + 17720 * cb,
                    )
                };
                let mut l = 0_i32;
                for _ in 0..256 {
                    let [r, g, b] = [r, g, b].map(|c| (l + c).div_euclid(10000) as usize);
                    if r < 256 && g < 256 && b < 256 {
                        p.blue[g * 256 + r].insert(b);
                        p.red[g * 256 + b].insert(r);
                    }
                    l += step;
                }
            }
        }
        // Red is decoded before blue. Marginalise over a small neighbourhood
        // of the causal blue estimate. Never read the actual blue here.
        for line in p.red.chunks_exact_mut(256) {
            let src = line.to_vec();
            for i in 0usize..256 {
                for m in &src[i.saturating_sub(1)..=(i + 1).min(255)] {
                    for (dst, add) in line[i].0.iter_mut().zip(m.0) {
                        *dst |= add;
                    }
                }
            }
        }
        p
    }
}
#[derive(Clone, Default)]
pub(super) struct Gamut {
    masks: [Mask; 2],
    paths: [Interval<u32>; 2],
    active: bool,
}
impl Gamut {
    pub(super) fn prepare(&mut self, img: &Img, x: usize, y: usize, k: usize) {
        self.active = k >= 2;
        if !self.active {
            return;
        }
        static TABLE: OnceLock<[Profile; 2]> = OnceLock::new();
        let table = TABLE.get_or_init(|| [Profile::build(true), Profile::build(false)]);
        let pos = y * img.w + x;
        let g = img.v[1][pos] as usize;
        let blue = |q: usize| i32::from(img.v[3][q]) - i32::from(img.v[1][q]);
        let chroma = match (x, y) {
            (0, 0) => 0,
            (0, _) => blue(pos - img.w),
            (_, 0) => blue(pos - 1),
            _ => med(blue(pos - 1), blue(pos - img.w), blue(pos - img.w - 1)),
        };
        let b = (chroma + g as i32).clamp(0, 255) as usize;
        for (dst, profile) in self.masks.iter_mut().zip(table) {
            *dst = if k == 3 {
                profile.blue[g * 256 + img.v[2][pos] as usize]
            } else {
                profile.red[g * 256 + b]
            };
        }
        self.paths = [Interval::default(); 2];
    }
    pub(super) fn features(&mut self, base: usize, bit: usize, cur: usize) -> [f32; 2] {
        if !self.active {
            return [0.; 2];
        }
        std::array::from_fn(|i| {
            let (a, b) = self.paths[i].counts(bit, cur, |n| self.masks[i].mass(base, n));
            (b as f32 - a as f32) / (a + b).max(1) as f32
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn folded_gamut_mass_includes_each_admissible_byte_once() {
        let mut mask = Mask::default();
        for i in 0..256 {
            if (i * 41) % 17 < 6 {
                mask.insert(i);
            }
        }
        for base in 0..256 {
            let mut m = 0;
            for rank in 0..256 {
                let v = super::super::restore(rank, base) as usize;
                m += u32::from((v * 41) % 17 < 6);
                assert_eq!(mask.mass(base as usize, rank as usize + 1), m);
            }
        }
    }
}
