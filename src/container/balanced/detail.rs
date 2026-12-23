// SPDX-License-Identifier: Apache-2.0
//! Additional balanced stream for detailed originals. The state spans one shard.
//! Spatial errors reset at image boundaries. Match proposals use only causal
//! pixels and never replace a sample without an explicit equality decision.
use super::{encode, med, q, Coder, Job, Model, FEATURES};
mod select;
pub(in crate::container) use select::Selection;
pub(super) const SWITCH: &[u8; 4] = b"BDMX";

pub(super) const TAG: &[u8; 4] = b"BDTL";
const OVERHEAD: usize = 5 + 4 + 4; // tag + tile width, range finalizer, CRC
const LIMIT: u64 = 4 << 20;
const MAX_WIDTH: u32 = 32_768;
const MAX_FRAMES: usize = 4096;

// Replay the cheap rANS stream *after* releasing the main adaptive model.
// Only geometry is retained, including the order after scale references.
#[derive(Default)]
pub(in crate::container) struct Trial {
    dims: Vec<(u32, u32)>,
    pixels: u64,
    large: u64,
    disabled: bool,
}
impl Trial {
    pub(in crate::container) fn push(&mut self, w: u32, h: u32) {
        let area = u64::from(w) * u64::from(h);
        if self.disabled || area > LIMIT || w > MAX_WIDTH || self.dims.len() == MAX_FRAMES {
            self.disabled = true;
            return;
        }
        self.dims.push((w, h));
        self.pixels += area;
        if area >= 16384 {
            self.large += area;
        }
    }
    pub(in crate::container) fn choose(
        self,
        fast_stream: &[u8],
        base: usize,
        job: &Job,
    ) -> Result<Option<Vec<u8>>, String> {
        if !self.eligible(base) {
            return Ok(None);
        }
        self.replay(fast_stream, None, true, base, job)
    }
}

pub(super) fn checked(data: &[u8]) -> Result<&[u8], String> {
    if data.len() < OVERHEAD || data[4] != 8 {
        return Err("细节预测头部错误".into());
    }
    let (payload, crc) = data.split_at(data.len() - 4);
    if crc32fast::hash(payload).to_le_bytes() != crc {
        return Err("细节预测码流校验失败".into());
    }
    Ok(payload)
}

type Pixel = [u8; 4];
const N: usize = 10;
type Errors = [[u8; N]; 4];
#[derive(Clone, Copy, Default)]
struct Cell {
    key: u32,
    target: u32,
}
const BITS: u32 = 18;

#[derive(Default)]
pub(super) struct State {
    history: Vec<Cell>,
    pending: [Option<(usize, u32)>; 3],
    streak: u8,
    hits: usize,
    line: Vec<Errors>,
    nw: Errors,
    next: Errors,
}
pub(super) fn check_size(w: u32, h: u32) -> Result<(), String> {
    if w == 0 || h == 0 || w > MAX_WIDTH || u64::from(w) * u64::from(h) > LIMIT {
        return Err("细节预测图像尺寸超限".into());
    }
    Ok(())
}
impl State {
    pub(super) fn begin(&mut self, w: u32, h: u32) -> Result<(), String> {
        check_size(w, h)?;
        self.line.clear();
        self.line.resize(w as usize + 2, Errors::default());
        Ok(())
    }
    pub(super) fn propose<C: Coder>(
        &mut self,
        m: &mut Model,
        c: &mut C,
        val: Pixel,
        near: [Pixel; 6],
    ) -> Option<Pixel> {
        if self.history.is_empty() {
            self.history.resize(3 << BITS, Cell::default());
        }
        let [l, u, d, _, w, n] = near.map(u32::from_le_bytes);
        let keys = [
            (l.wrapping_mul(0x9e3779b9) ^ u).wrapping_mul(0x85ebca6b) ^ d,
            l.wrapping_mul(0x9e3779b9) ^ w,
            u.wrapping_mul(0x9e3779b9) ^ n,
        ];
        let mut used = [l, u, 0, 0, 0];
        let mut count = 2;
        let mut hit = None;
        for (i, key) in keys.into_iter().enumerate() {
            if key == 0 || [l == u && u == d, l == w, u == n][i] {
                continue;
            }
            let idx = (i << BITS)
                + ((key ^ (key >> 16)).wrapping_mul(0x7feb352d) >> (32 - BITS)) as usize;
            self.pending[i] = Some((idx, key));
            let entry = self.history[idx];
            if hit.is_some() || entry.key != key || used[..count].contains(&entry.target) {
                continue;
            }
            used[count] = entry.target;
            count += 1;
            let v = entry.target.to_le_bytes();
            let opacity = usize::from(v[3] == 0) + 2 * usize::from(v[3] == 255);
            let shape = usize::from(d == l) + 2 * usize::from(u == d) + 4 * usize::from(l == u);
            let index = 6000 + i * 256 + 32 * usize::from(self.streak) + shape * 4 + opacity;
            if m.flag(c, index, val == v) {
                hit = Some(v);
            }
        }
        if hit.is_some() {
            self.hits += 1;
            self.streak = (self.streak + 1).min(7);
        } else {
            self.streak = 0;
        }
        hit
    }
    pub(super) fn finish_pixel(&mut self, x: usize, val: Pixel) {
        for (idx, key) in std::mem::take(&mut self.pending).into_iter().flatten() {
            self.history[idx] = Cell {
                key,
                target: u32::from_le_bytes(val),
            };
        }
        self.nw = std::mem::replace(&mut self.line[x + 1], std::mem::take(&mut self.next));
    }
    pub(super) fn predict(
        &self,
        x: usize,
        j: usize,
        near: [Pixel; 6],
        v: Pixel,
        original: i32,
    ) -> Prediction {
        let [l, u, d, r, w, n] = near.map(|a| a[j] as i32);
        let base = med(l, u, d);
        let hdiff = (l - w).abs() + (u - d).abs() + (r - u).abs();
        let vdiff = (u - n).abs() + (l - d).abs();
        let dir = if vdiff > hdiff * 3 + 3 {
            l
        } else if hdiff > vdiff * 4 + 3 {
            u
        } else {
            ((l + u) * 4 + (r - d) + 4) / 8
        };
        let spatial = ((base + dir * 2 + 1) / 3).clamp(l.min(u), l.max(u));
        let mut scatter = 0;
        let (mut preds, priors) = if j == 2 || j == 0 {
            // Green is already reconstructed. Blue can additionally use red.
            let g = i32::from(v[1]);
            let [a, b, c, e, _, _] = near.map(|p| i32::from(p[j]) + g - i32::from(p[1]));
            let (reg, spread) = fit(near, j, g, original);
            scatter = spread;
            let trend = (a * 2 + b * 2 - c + e + 2) >> 2;
            let red = if j == 2 {
                med(
                    l - near[0][0] as i32,
                    u - near[1][0] as i32,
                    d - near[2][0] as i32,
                ) + v[0] as i32
            } else {
                trend
            };
            (
                [
                    original,
                    reg,
                    base,
                    a,
                    b,
                    (a + b + 1) >> 1,
                    a + b - c,
                    red,
                    spatial,
                    trend,
                ],
                [16, 24, 4, 4, 4, 6, 2, 4, 2, 3],
            )
        } else {
            (
                [
                    original,
                    base,
                    spatial,
                    l,
                    u,
                    (2 * l + 2 * u - d + r + 2) >> 2,
                    l + u - d,
                    (6 * (l + u) - 2 * d - w - n + 4) >> 3,
                    (l + u + 1) >> 1,
                    med(l, r, u),
                ],
                [12, 3, 6, 1, 1, 6, 2, 4, 3, 1],
            )
        };
        preds = preds.map(|p| p.clamp(0, 255));
        let mut total = 0;
        let mut sum = 0;
        let mut noise = i32::MAX;
        let nw = if x == 0 { [0; N] } else { self.nw[j] };
        let ne = self.line[x + 2][j];
        for i in 0..N {
            let error = (self.line[x][j][i] as i32 + self.line[x + 1][j][i] as i32) * 2
                + nw[i] as i32
                + ne[i] as i32;
            noise = noise.min(error);
            let weight = priors[i] * (65536 / ((2 + error) * (2 + error)));
            sum += weight * preds[i];
            total += weight;
        }
        // Retain the median alpha predictor. Its errors still inform the
        // probability model, without normalizing or dropping hidden RGB.
        let value = if j == 3 || total == 0 {
            original
        } else {
            (sum + total / 2) / total
        };
        Prediction {
            value,
            original,
            noise: q(noise / 6),
            scatter,
            preds,
            diagonal: nw[0] as i32 + ne[0] as i32,
        }
    }
    pub(super) fn learn(&mut self, j: usize, v: u8, p: &Prediction) {
        self.next[j] = p.preds.map(|a| (i32::from(v) - a).unsigned_abs() as u8);
    }
}

pub(super) struct Prediction {
    pub(super) value: i32,
    original: i32,
    pub(super) noise: u32,
    scatter: u32,
    preds: [i32; N],
    diagonal: i32,
}
impl Prediction {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn refine(
        &self,
        keys: &mut [u32; FEATURES],
        channel: usize,
        k: u32,
        band: u32,
        act: u32,
        equal: u32,
        eg: i32,
        red: i16,
        le: i32,
        ue: i32,
    ) {
        let noise = self.noise;
        if channel >= 2 {
            let cr = if channel == 3 { q(i32::from(red)) } else { 0 };
            keys[13] = k + 8 * (noise + 9 * act + 81 * q(eg) + 1377 * cr);
            keys[8] = k + 8 * (u32::from(encode(self.original as u8, self.value)) + 256 * band);
            keys[14] = k + 8 * (noise + 9 * self.scatter + 117 * q(eg));
            keys[10] = k + 8 * (noise + 9 * q(eg) + 153 * cr);
        }
        let act2 = q((le.abs() + ue.abs() + self.diagonal).min(255));
        keys[0] = k + 8 * (noise + 9 * band);
        keys[3] = k + 8 * (noise + 9 * act2 + 81 * q(eg) + 1377 * band);
        keys[11] = k + 8 * (act + 9 * band + 36 * noise + 324 * equal);
    }
}

// Weighted least squares on six causal samples, regularized towards unit
// slope. Total weight 14 bounds each covariance by 49 * 255^2. The order
// of the integer divisions below is part of the stream format.
fn fit(n: [Pixel; 6], j: usize, g: i32, old: i32) -> (i32, u32) {
    let mut x = 0;
    let mut y = 0;
    let mut xx = 0;
    let mut xy = 0;
    let mut yy = 0;
    for (p, m) in n.into_iter().zip([4, 4, 2, 2, 1, 1]) {
        let (u, v) = (p[1] as i32, p[j] as i32);
        x += m * u;
        y += m * v;
        xx += m * u * u;
        xy += m * u * v;
        yy += m * v * v;
    }
    let var = 14 * xx - x * x;
    let cov = 14 * xy - x * y;
    let slope = (((cov + 256) * 128) / (var + 256)).clamp(-384, 384);
    let reg = ((128 * y + slope * (14 * g - x) + 896) / 1792).clamp(0, 255);
    let noise = (14 * yy - y * y - ((cov / 4) * slope) / 32).max(0);
    let score = q(noise / 196).min(12);
    let guess = if var < 196 { old } else { reg };
    (guess, score)
}

#[cfg(test)]
mod tests {
    use super::super::{Reader, RgbaImage, Writer};
    use super::*;

    fn sample(w: u32, h: u32, mode: u8) -> RgbaImage {
        let mut px = Vec::new();
        for i in 0..w * h {
            let x = (i % w % 13) as u8;
            let y = (i / w % 17) as u8;
            let t = x.wrapping_mul(43).wrapping_add(y.wrapping_mul(159));
            let pixel = match mode {
                0 => [t, t, t, 255],
                1 => [t, 255 - t, t ^ x, 255],
                2 if i % 3 == 0 => [255, 255, 255, 0],
                _ => [
                    t,
                    x ^ y,
                    t ^ y,
                    [0, 1, 128, 239, 240, 254, 255][(x + y) as usize % 7],
                ],
            };
            px.extend(pixel);
        }
        RgbaImage { w, h, px }
    }

    fn pack(frames: &[RgbaImage]) -> Vec<u8> {
        let mut writer = Writer::new(false);
        writer.mem.detail = Some(Box::default());
        for im in frames {
            writer.add(im, &Job::new()).unwrap();
        }
        writer.finish()
    }

    #[test]
    fn exact_hidden_colours_and_repeated_frames() {
        let frames = [
            sample(1, 1, 0),
            sample(1, 77, 1),
            sample(149, 1, 3),
            sample(91, 55, 2),
            sample(91, 55, 3),
            sample(91, 55, 3),
            sample(13, 28, 0),
            sample(128, 129, 1),
        ];
        let bytes = pack(&frames);
        assert!(bytes.starts_with(TAG));
        assert_eq!(bytes, pack(&frames));
        let mut r = Reader::new(&bytes).unwrap();
        for f in frames {
            assert_eq!(r.next(f.w, f.h, &Job::new()).unwrap().px, f.px);
        }
        r.finish().unwrap();
    }

    #[test]
    fn reject_damaged_stream_and_oversize_geometry() {
        let mut bytes = pack(&[sample(11, 9, 3)]);
        for end in [0, 4, 5, 9, bytes.len() - 1] {
            assert!(Reader::new(&bytes[..end]).is_err());
        }
        let mut rd = Reader::new(&bytes).unwrap();
        for (w, h) in [(0, 1), (MAX_WIDTH + 1, 1), (2048, 2049)] {
            assert!(rd.next(w, h, &Job::new()).is_err());
        }
        bytes[6] ^= 1;
        assert!(Reader::new(&bytes).is_err());
        bytes[4] = 4;
        let split = bytes.len() - 4;
        let crc = crc32fast::hash(&bytes[..split]);
        bytes[split..].copy_from_slice(&crc.to_le_bytes());
        assert!(Reader::new(&bytes).is_err());
    }

    #[test]
    fn switching_reuses_history_without_changing_hidden_rgb() {
        let job = Job::new();
        let mut frames = vec![
            sample(31, 19, 3),
            sample(128, 128, 2),
            sample(21, 23, 0),
            sample(128, 128, 2),
            sample(31, 19, 3),
        ];
        frames[3].px[8] ^= 1;
        let mut w = Writer::new(false);
        w.mem.detail = Some(Box::default());
        for (i, im) in frames.iter().enumerate() {
            w.add_switched(im, i % 2 == 1, &job).unwrap();
        }
        let mut data = w.finish();
        assert!(data.starts_with(SWITCH));
        let mut r = Reader::new(&data).unwrap();
        for im in frames {
            assert_eq!(r.next(im.w, im.h, &job).unwrap().px, im.px);
        }
        r.finish().unwrap();
        data[5] ^= 0x80;
        assert!(Reader::new(&data).is_err());
    }

    #[test]
    fn bounded_replay_and_cancellation() {
        let job = Job::new();
        for (w, h, bytes) in [
            (16, 16, 400),
            (256, 256, 2048),
            (4096, 4096, 8000000),
            (MAX_WIDTH + 1, 4, 200000),
        ] {
            let mut t = Trial::default();
            t.push(w, h);
            assert!(t.choose(&[], bytes, &job).unwrap().is_none());
        }
        let mut t = Trial::default();
        t.push(128, 128);
        job.cancel();
        assert_eq!(
            t.choose(&[], 20000, &job).unwrap_err(),
            job.check().unwrap_err()
        );
    }
}
