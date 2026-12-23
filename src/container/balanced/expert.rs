//! Optional, bounded alternatives to the complete high-effort pixel stream.
//! State resets per shard, never per image. Only the winning stream is stored.
use super::{
    adaptive::{dot, hidden, prob, train},
    tables, Tables,
};
use crate::{
    ac::{Coder, Dec, Enc},
    job::Job,
    RgbaImage,
};

const CONTEXT: &[u8; 4] = b"LCMX";
const WAVE: &[u8; 4] = b"WLNN";
const LIMIT: u64 = 4 * 1024 * 1024;

// Pair differences are signed modulo 256. The arithmetic shift rounds down
// equally in both directions. Odd trailing samples stay in the low half.
fn lift(data: &mut [u8], start: usize, stride: usize, tmp: &mut [u8], inverse: bool) {
    let n = tmp.len();
    let mid = n.div_ceil(2);
    for (i, t) in tmp.iter_mut().enumerate() {
        *t = data[start + i * stride]
    }
    for i in 0..n / 2 {
        if inverse {
            let d = tmp[mid + i];
            let a = tmp[i].wrapping_sub(((d as i8) >> 1) as u8);
            data[start + 2 * i * stride] = a;
            data[start + (2 * i + 1) * stride] = a.wrapping_add(d);
        } else {
            let a = tmp[2 * i];
            let d = tmp[2 * i + 1].wrapping_sub(a);
            data[start + i * stride] = a.wrapping_add(((d as i8) >> 1) as u8);
            data[start + (mid + i) * stride] = d;
        }
    }
    if n % 2 == 1 {
        let (to, from) = if inverse {
            (n - 1, mid - 1)
        } else {
            (mid - 1, n - 1)
        };
        data[start + to * stride] = tmp[from];
    }
}

fn transform(data: &mut [u8], w: usize, h: usize, inverse: bool, job: &Job) -> Result<(), String> {
    let mut tmp = vec![0; w.max(h)];
    for i in 0..3 {
        let s = 1 << (if inverse { 2 - i } else { i });
        let (a, b) = (w.div_ceil(s), h.div_ceil(s));
        for vertical in [inverse, !inverse] {
            let (count, len, step, stride) = if vertical { (a, b, 1, w) } else { (b, a, w, 1) };
            if len < 2 {
                continue;
            }
            for j in 0..count {
                if j % 128 == 0 {
                    job.check()?
                }
                lift(data, j * step, stride, &mut tmp[..len], inverse);
            }
        }
    }
    Ok(())
}

struct Model {
    wave: bool,
    lut: &'static Tables,
    // Four disjoint count tables, each keyed by channel, band and prefix.
    counts: Vec<u16>,
    weights: Vec<[i16; 8]>,
    crc: crc32fast::Hasher,
    remaining: u64,
}
impl Model {
    fn new(wave: bool) -> Self {
        Self {
            wave,
            lut: tables(),
            counts: vec![0; 1 << 18],
            weights: vec![[768, 1536, 1024, 768, 0, 0, 0, 0]; 4 * 4 * 8],
            crc: crc32fast::Hasher::new(),
            remaining: LIMIT,
        }
    }
    fn byte(
        &mut self,
        coder: &mut impl Coder,
        value: u8,
        group: usize,
        act: usize,
        side: usize,
        coarse: usize,
    ) -> u8 {
        let keys = [
            group,
            group * 16 + act,
            group * 16 + side,
            group * 16 + coarse,
        ];
        let mut prefix = 1usize;
        for bit in (0..8).rev() {
            let mut x = [0i32; 8];
            let mut indices = [0; 4];
            for k in 0..4 {
                let idx = (k << 16) + (keys[k] << 8) + prefix;
                indices[k] = idx;
                x[k] = self.lut.odds[self.counts[idx] as usize] as i32;
            }
            x[4] = 64;
            if self.wave {
                // Shared two-unit clipped hidden layer with a learned readout.
                x[5] = hidden(&[2048, 2048, 2048, 2048, 0, 0, 0, 0], &x);
                x[6] = hidden(&[0, 4096, -4096, 0, 0, 0, 0, 0], &x);
                x[7] = (act as i32 - 6) * 8;
            }
            let weights = &mut self.weights[group * 8 + bit];
            let p = prob(self.lut, dot(weights, &x));
            let result = coder.code(((value >> bit) & 1) as u32, p) as usize;
            train(weights, &x, (result as i32) * 65535 - p as i32);
            for idx in indices {
                self.counts[idx] = self.lut.step[self.counts[idx] as usize][result];
            }
            prefix = (prefix << 1) | result;
        }
        prefix as u8
    }
    fn frame<const WRITE: bool>(
        &mut self,
        coder: &mut impl Coder,
        w: u32,
        h: u32,
        px: &mut [u8],
        job: &Job,
    ) -> Result<(), String> {
        let (w, h) = (w as usize, h as usize);
        let opaque = coder.code(
            u32::from(WRITE && px.chunks_exact(4).all(|p| p[3] == 255)),
            32768,
        ) == 1;
        if !WRITE && opaque {
            for p in px.chunks_exact_mut(4) {
                p[3] = 255
            }
        }
        let mut plane = vec![0; w * h];
        let mut green = vec![0; w * h];
        for ch in 0..if opaque { 3 } else { 4 } {
            if WRITE {
                for (t, p) in plane.iter_mut().zip(px.chunks_exact(4)) {
                    *t = match ch {
                        0 => p[1],
                        1 => p[0].wrapping_sub(p[1]),
                        2 => p[2].wrapping_sub(p[1]),
                        _ => p[3],
                    };
                }
                if self.wave {
                    transform(&mut plane, w, h, false, job)?
                }
            }
            let mut above = vec![0u8; w];
            for y in 0..h {
                job.check()?;
                let mut prev = 0u8;
                for x in 0..w {
                    let i = y * w + x;
                    let band = if self.wave {
                        let s = if x >= w.div_ceil(2) || y >= h.div_ceil(2) {
                            2
                        } else if x >= w.div_ceil(4) || y >= h.div_ceil(4) {
                            4
                        } else {
                            8
                        };
                        usize::from(x >= w.div_ceil(s)) + 2 * usize::from(y >= h.div_ceil(s))
                    } else {
                        0
                    };
                    let a = if x > 0 {
                        plane[i - 1]
                    } else if y > 0 {
                        plane[i - w]
                    } else {
                        0
                    };
                    let b = if y > 0 { plane[i - w] } else { a };
                    let d = if x > 0 && y > 0 { plane[i - w - 1] } else { a };
                    let pred = if band == 0 {
                        ((a as i32 + b as i32 - d as i32).clamp(a.min(b) as i32, a.max(b) as i32))
                            as u8
                    } else {
                        0
                    };
                    let delta = plane[i].wrapping_sub(pred) as i8;
                    let z = ((delta as u8) << 1) ^ ((delta >> 7) as u8);
                    let mag = |n: u8| (8 - n.leading_zeros()) as usize;
                    let act = mag(prev.max(above[x]));
                    let side = mag((a.wrapping_sub(b) as i8).unsigned_abs());
                    let cross = if ch == 0 {
                        mag((a.wrapping_sub(d) as i8).unsigned_abs())
                    } else {
                        mag(green[i])
                    };
                    let sym = self.byte(coder, z, ch * 4 + band, act, side, cross);
                    if ch == 0 {
                        green[i] = sym
                    }
                    above[x] = sym;
                    prev = sym;
                    plane[i] = pred.wrapping_add((sym >> 1) ^ 0u8.wrapping_sub(sym & 1));
                }
            }
            if !WRITE {
                if self.wave {
                    transform(&mut plane, w, h, true, job)?
                }
                for (v, p) in plane.iter().zip(px.chunks_exact_mut(4)) {
                    match ch {
                        0 => p[1] = *v,
                        1 => p[0] = v.wrapping_add(p[1]),
                        2 => p[2] = v.wrapping_add(p[1]),
                        _ => p[3] = *v,
                    }
                }
            }
        }
        self.crc.update(&(w as u32).to_le_bytes());
        self.crc.update(&(h as u32).to_le_bytes());
        self.crc.update(px);
        Ok(())
    }
}

pub(in crate::container) struct Writer {
    model: Model,
    enc: Enc,
}
impl Writer {
    pub(in crate::container) fn new(wave: bool) -> Self {
        Self {
            model: Model::new(wave),
            enc: Enc::new(),
        }
    }
    pub(in crate::container) fn add(&mut self, img: &RgbaImage, job: &Job) -> Result<bool, String> {
        let n = img.w as u64 * img.h as u64;
        if n == 0 || n > self.model.remaining {
            return Ok(false);
        }
        self.model.remaining -= n;
        self.model
            .frame::<true>(&mut self.enc, img.w, img.h, &mut img.px.clone(), job)?;
        Ok(true)
    }
    fn finish(self) -> Vec<u8> {
        let mut out = if self.model.wave { WAVE } else { CONTEXT }.to_vec();
        out.extend_from_slice(&self.model.crc.finalize().to_le_bytes());
        out.extend(self.enc.finish());
        out
    }
    pub(in crate::container) fn choose(self, old: Vec<u8>, job: &Job) -> Vec<u8> {
        let label = if self.model.wave {
            "小波神经"
        } else {
            "上下文混合"
        };
        let new = self.finish();
        job.log(format!(
            "{label}模型候选 {} B，现有 {} B",
            new.len(),
            old.len()
        ));
        if new.len() < old.len() {
            new
        } else {
            old
        }
    }
}

pub(in crate::container) struct Reader<'a> {
    model: Model,
    dec: Dec<'a>,
    crc: u32,
}
impl<'a> Reader<'a> {
    pub(in crate::container) fn open(data: &'a [u8]) -> Result<Option<Self>, String> {
        let wave = data.starts_with(WAVE);
        if !wave && !data.starts_with(CONTEXT) {
            return Ok(None);
        }
        if data.len() < 12 {
            return Err("模型码流头截断".into());
        }
        Ok(Some(Self {
            model: Model::new(wave),
            dec: Dec::new(&data[8..]),
            crc: u32::from_le_bytes(data[4..8].try_into().unwrap()),
        }))
    }
    pub(in crate::container) fn next(
        &mut self,
        w: u32,
        h: u32,
        job: &Job,
    ) -> Result<RgbaImage, String> {
        let n = w as u64 * h as u64;
        if n == 0 || n > self.model.remaining {
            return Err("模型码流尺寸超限".into());
        }
        self.model.remaining -= n;
        let mut px = vec![0; n as usize * 4];
        self.model
            .frame::<false>(&mut self.dec, w, h, &mut px, job)?;
        Ok(RgbaImage { w, h, px })
    }
    pub(in crate::container) fn finish(self) -> Result<(), String> {
        if !self.dec.complete() || self.model.crc.finalize() != self.crc {
            return Err("模型码流校验失败".into());
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_byte_pairs_are_reversible() {
        for n in 0..=65535u16 {
            let mut data = n.to_le_bytes();
            let mut tmp = [0; 2];
            lift(&mut data, 0, 1, &mut tmp, false);
            lift(&mut data, 0, 1, &mut tmp, true);
            assert_eq!(data, n.to_le_bytes());
        }
    }
    #[test]
    fn transparent_odd_skinny_shared_and_corrupt() {
        let job = Job::new();
        for wave in [false, true] {
            let mut enc = Writer::new(wave);
            let mut images = vec![];
            for (w, h) in [(1, 1), (1, 31), (33, 1), (13, 15), (54, 38), (15, 17)] {
                let mut px: Vec<u8> = (0..w * h * 4)
                    .map(|i| ((i * 47 + i * i / 53) ^ i) as u8)
                    .collect();
                if h == 38 {
                    for p in px.chunks_exact_mut(4) {
                        p[3] = 255
                    }
                }
                let img = RgbaImage { w, h, px };
                assert!(enc.add(&img, &job).unwrap());
                images.push(img)
            }
            let mut bytes = enc.finish();
            let run = |buf: &[u8]| {
                let mut rd = Reader::open(buf)?.unwrap();
                for img in &images {
                    let decoded = rd.next(img.w, img.h, &job)?;
                    if img.px != decoded.px {
                        return Err("unexpected pixels".into());
                    }
                }
                rd.finish()
            };
            run(&bytes).unwrap();
            assert!(run(&bytes[..bytes.len() - 1]).is_err());
            assert!(Reader::open(&bytes)
                .unwrap()
                .unwrap()
                .next(u32::MAX, u32::MAX, &job)
                .is_err());
            bytes[4] ^= 1;
            assert!(run(&bytes).is_err());
        }
    }
}
