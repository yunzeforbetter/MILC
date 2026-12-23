//! MLC 7. Per-image causal predictor errors and a per-stream colour prior.
use super::{clamp8, gv, hc, ilog2, med, mix, Img, Job, Reference};

pub(super) const WEIGHTED: u8 = 1;
pub(super) const DICT: u8 = 2;
pub(super) const RECENT: u8 = 4;
const N: usize = 8;

#[derive(Clone, Copy)]
struct Error {
    abs: [u16; N],
    bias: i16,
}
impl Default for Error {
    fn default() -> Self {
        Self { abs: [4; N], bias: 0 }
    }
}

pub(super) struct Spatial {
    row: Vec<[Error; 4]>,
    west: [Error; 4],
    previous: [i32; N],
    last: i32,
}

impl Spatial {
    pub(super) fn new(width: usize) -> Self {
        Self { row: vec![[Error::default(); 4]; width], west: [Error::default(); 4], previous: [0; N], last: 0 }
    }

    pub(super) fn predict(&mut self, img: &Img, reference: Option<Reference>, x: usize, y: usize, k: usize, base: i32) -> [u32; 4] {
        let pos = y * img.w + x;
        let v = |plane: usize, dx: i64, dy: i64| gv(&img.v[plane], img.w, img.h, x as i64 + dx, y as i64 + dy);
        let l = v(k, -1, 0);
        let t = v(k, 0, -1);
        let tl = v(k, -1, -1);
        let tr = v(k, 1, -1);
        let guide = if k == 3 { 2 } else { 1 };
        let cross = if k >= 2 {
            i32::from(img.v[guide][pos]) + med(l - v(guide, -1, 0), t - v(guide, 0, -1), tl - v(guide, -1, -1))
        } else {
            (l + 2 * t + tr + 2) / 4
        };
        let template = if let Some(r) = reference {
            let s = |dx, dy| gv(&r.img.v[k], r.img.w, r.img.h, x as i64 + r.dx + dx, y as i64 + r.dy + dy);
            s(0, 0) + med(l - s(-1, 0), t - s(0, -1), tl - s(-1, -1))
        } else {
            med(l, t, tl)
        };
        let a = if x == 0 { Error::default() } else { self.west[k] };
        let b = self.row[x][k];
        let bias = (i32::from(a.bias) + i32::from(b.bias)) / 4;
        self.previous = [base, l, t, l + t - tl, (3 * l + 3 * t + 2 * tr - 2 * tl + 3) / 6, cross, template, base + bias].map(clamp8);
        let mut sum = 0;
        let mut total = 0;
        for i in 0..N {
            let error = u32::from(a.abs[i]) + u32::from(b.abs[i]);
            let weight = 65536 / (error + 6);
            total += weight;
            sum += weight * self.previous[i] as u32;
        }
        self.last = ((sum + total / 2) / total) as i32;
        let channel = k as u32;
        let d = self.last - base;
        let q = |n: i32| n.signum() * ilog2(n.unsigned_abs());
        let edge = ilog2((l - t).unsigned_abs() + (tl - t).unsigned_abs() + (tr - t).unsigned_abs());
        let e = q(i32::from(a.bias));
        let f = q(i32::from(b.bias));
        [
            hc(36, channel, d, edge, 0),
            hc(37, channel, q(d), e, f),
            hc(38, channel, q(self.last - l), q(self.last - t), q(tr - t)),
            hc(39, channel, e, f, edge),
        ]
    }

    pub(super) fn learn(&mut self, x: usize, k: usize, actual: i32) {
        let a = if x == 0 { Error::default() } else { self.west[k] };
        let b = self.row[x][k];
        let abs =
            std::array::from_fn(|i| ((u32::from(a.abs[i]) + u32::from(b.abs[i]) + 4 * actual.abs_diff(self.previous[i]) + 2) / 4) as u16);
        let next = Error { abs, bias: (actual - self.last) as i16 };
        self.row[x][k] = next;
        self.west[k] = next;
    }
}

pub(super) const ROWS: usize = 1 + 256 + 256 + 1024;
#[derive(Clone)]
pub(super) struct Palette {
    freq: Vec<[u16; 256]>,
    cdf: Vec<[u32; 257]>,
}
impl Palette {
    pub(super) fn new() -> Self {
        Self { freq: vec![[0; 256]; ROWS], cdf: vec![[0; 257]; ROWS] }
    }
    // Alpha; G | A; R | G; B | high five bits of G,R.
    pub(super) fn row(img: &Img, p: usize, k: usize) -> usize {
        match k {
            0 => 0,
            1 => 1 + usize::from(img.v[0][p]),
            2 => 257 + usize::from(img.v[1][p]),
            _ => 513 + usize::from(img.v[1][p] >> 3) * 32 + usize::from(img.v[2][p] >> 3),
        }
    }
    pub(super) fn learn(&mut self, img: &Img, job: &Job) -> Result<(), String> {
        let mut dirty = [false; ROWS];
        for p in 0..img.w * img.h {
            if p % 16384 == 0 {
                job.check()?;
            }
            for k in 0..4 {
                let row = Self::row(img, p, k);
                let hist = &mut self.freq[row];
                let v = usize::from(img.v[k][p]);
                if hist[v] >= 32767 {
                    for n in hist.iter_mut() {
                        *n /= 2;
                    }
                }
                hist[v] += 1;
                dirty[row] = true;
            }
        }
        for (i, changed) in dirty.into_iter().enumerate() {
            if changed {
                let line = &mut self.cdf[i];
                for j in 0..256 {
                    line[j + 1] = line[j] + u32::from(self.freq[i][j]);
                }
            }
        }
        Ok(())
    }

    // First n residuals always correspond to a contiguous interval of absolute channel values.
    fn mass(line: &[u32; 257], base: usize, n: usize) -> u32 {
        let start = base.saturating_sub(n / 2).min(256 - n);
        line[start + n] - line[start]
    }

    #[inline]
    fn vote(path: &mut super::probability::Interval<u32>, line: &[u32; 257], base: usize, bit: usize, cur: usize, logits: &[f32; 4096]) -> f32 {
        let (left, right) = path.counts(bit, cur, |n| Self::mass(line, base, n));
        let score = ((u64::from(right) + 1) * 4096 / (u64::from(left + right) + 2)) as usize;
        logits[score.min(4095)]
    }
}

#[derive(Clone)]
pub(super) struct Experts {
    pub(super) recent: Option<Box<Recent>>,
    paths: [super::probability::Interval<u32>; 2],
    pub(super) channel: usize,
    cells: Vec<u32>,
    pub(super) keys: [u32; 4],
    indices: [usize; 4],
    pub(super) row: usize,
    pub(super) base: usize,
    pub(super) palette: Option<std::sync::Arc<Palette>>,
    pub(super) features: u8,
}
impl Experts {
    pub(super) fn new(features: u8) -> Self {
        Self {
            paths: Default::default(),
            recent: (features & RECENT != 0).then(|| Box::new(Recent::new())),
            channel: 0,
            cells: if features & WEIGHTED != 0 { vec![0; 1 << 18] } else { Vec::new() },
            keys: [0; 4],
            indices: [0; 4],
            row: 0,
            base: 0,
            palette: (features & DICT != 0).then(|| std::sync::Arc::new(Palette::new())),
            features,
        }
    }
    pub(super) fn input(&mut self, cur: usize, bit: usize, logits: &[f32; 4096], out: &mut [f32]) {
        if self.features & WEIGHTED != 0 {
            for (i, &key) in self.keys.iter().enumerate() {
                let h = mix(key ^ (cur as u32).wrapping_mul(0x9e3779b1));
                let slot = (h >> 14) as usize;
                self.indices[i] = slot;
                let tag = (h & 255) | 1;
                if self.cells[slot] >> 24 != tag {
                    self.cells[slot] = (tag << 24) | 32768;
                }
                out[i] = logits[((self.cells[slot] & 65535) >> 4) as usize];
            }
        }
        if let Some(palette) = &self.palette {
            out[4] = Palette::vote(&mut self.paths[0], &palette.cdf[self.row], self.base, bit, cur, logits);
        }
        if let Some(recent) = &self.recent {
            out[5] = Palette::vote(&mut self.paths[1], &recent.cdf[self.channel], self.base, bit, cur, logits);
        }
    }
    pub(super) fn update(&mut self, target: i32, recip: &[i32; 256]) {
        if self.features & WEIGHTED != 0 {
            for &i in &self.indices {
                let v = self.cells[i];
                let n = (v >> 16) & 255;
                let old = (v & 65535) as i32;
                let next = old + (((target - old) * recip[n as usize]) >> 16);
                self.cells[i] = (v & 0xff000000) | ((n + 1).min(64) << 16) | next.clamp(1, 65535) as u32;
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Recent {
    freq: [[u32; 256]; 4],
    cdf: [[u32; 257]; 4],
}
impl Recent {
    pub(super) fn new() -> Self {
        Self { freq: [[0; 256]; 4], cdf: [[0; 257]; 4] }
    }
    pub(super) fn refresh(&mut self, img: &Img, p: usize) {
        if p == 0 {
            *self = Self::new();
            return;
        }
        for k in 0..4 {
            for &v in &img.v[k][p - 256..p] {
                self.freq[k][v as usize] += 1;
            }
            for i in 0..256 {
                let count = &mut self.freq[k][i];
                if p % 2048 == 0 {
                    *count /= 2;
                }
                self.cdf[k][i + 1] = self.cdf[k][i] + *count;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{restore, shared, Decoder, Encoder, PREDICTION_TAG, COLOUR_TAG, SHARED_TAG};
    use crate::RgbaImage;

    #[test]
    fn all_cumulative_intervals_match_residual_permutation() {
        let mut line = [0; 257];
        for i in 0..256 {
            line[i + 1] = line[i] + i as u32 + 1;
        }
        for base in 0..256 {
            let mut total = 0;
            for n in 0..=256 {
                assert_eq!(Palette::mass(&line, base, n), total);
                if n < 256 {
                    total += u32::from(restore(n as u32, base as i32)) + 1;
                }
            }
        }
    }

    #[test]
    fn predictor_flags_odd_widths_transparency_and_rescaling() {
        let job = Job::new();
        for features in [1, 2, 3, 7, 15, 23, 31, 63, 95, 127] {
            for visual in [false, true] {
                let mut enc = Encoder::legacy_test(visual);
                enc.model.experts = Experts::new(features);
                enc.model.sharing = shared::Sharing::new(features);
                let mut imgs = Vec::new();
                for (n, w, h) in [(0, 1, 17), (1, 29, 17), (2, 29, 17), (3, 37, 37), (4, 13, 23)] {
                    let px = (0..w * h)
                        .flat_map(|i| {
                            let g = ((i + n * 11) % 29) as u8;
                            [g.wrapping_mul(5), g, 200 - g, if i % 4 == 0 { 0 } else { 255 }]
                        })
                        .collect();
                    let mut img = RgbaImage { w, h, px };
                    enc.add(&img, &job).unwrap();
                    if visual {
                        for p in img.px.chunks_exact_mut(4) {
                            if p[3] == 0 {
                                p.fill(0);
                            }
                        }
                    }
                    imgs.push(img);
                }
                let data = enc.finish();
                assert_eq!(
                    &data[..4],
                    if features > 31 {
                        SHARED_TAG
                    } else if features > 7 {
                        COLOUR_TAG
                    } else {
                        PREDICTION_TAG
                    }
                );
                assert_eq!(data[4], features * 2 + u8::from(visual));
                let mut dec = Decoder::new(&data).unwrap();
                for img in imgs {
                    assert_eq!(dec.next(img.w, img.h, &job).unwrap().px, img.px);
                }
                dec.finish().unwrap();
            }
        }
        let mut p = Palette::new();
        p.learn(&Img::new(257, 257), &job).unwrap();
        assert!(p.cdf[0][256] > 0 && p.cdf[0][256] <= 32767);
    }

    #[test]
    fn invalid_colour_flags_are_rejected() {
        let mut data = [0; 9];
        data[..4].copy_from_slice(COLOUR_TAG);
        for flags in 0..=255 {
            if !matches!(flags, 30 | 31 | 46 | 47 | 62 | 63) {
                data[4] = flags;
                assert!(Decoder::new(&data).is_err());
            }
        }
    }

    #[test]
    fn invalid_prediction_flags_are_rejected() {
        let mut data = [0; 9];
        data[..4].copy_from_slice(PREDICTION_TAG);
        for flags in [0, 1, 8, 9, 10, 11, 12, 13, 16, 255] {
            data[4] = flags;
            assert!(Decoder::new(&data).is_err());
        }
    }
}
