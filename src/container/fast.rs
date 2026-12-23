//! Four interleaved byte-rANS states with a shared 12-bit histogram per stripe.
use super::*;

const LOWER: u32 = 1 << 23;
const SCALE: u32 = 4096;
const STRIPE: usize = 256 * 1024;
pub(super) const TAG: &[u8; 4] = b"F13R";

fn rans(src: &[u8]) -> Vec<u8> {
    let mut freq = [0u32; 256];
    for &b in src {
        freq[b as usize] += 1;
    }
    let count = freq.iter().filter(|&&f| f > 0).count() as u32;
    let mut used = 0;
    let mut peak = 0;
    for i in 0..256 {
        if freq[i] != 0 {
            freq[i] = 1 + freq[i] * (SCALE - count) / src.len() as u32;
            used += freq[i];
            if freq[i] > freq[peak] {
                peak = i;
            }
        }
    }
    freq[peak] += SCALE - used;
    let mut start = [0; 256];
    let mut sum = 0;
    let mut out = Vec::with_capacity(src.len() / 2);
    out.push((count - 1) as u8);
    for (sym, &f) in freq.iter().enumerate() {
        if f > 0 {
            start[sym] = sum;
            sum += f;
            out.push(sym as u8);
            out.extend_from_slice(&(f as u16).to_le_bytes());
        }
    }
    let mut state = [LOWER; 4];
    let pos = out.len();
    for (i, &s) in src.iter().enumerate().rev() {
        let x = &mut state[i & 3];
        let f = freq[s as usize];
        while *x >= (LOWER / SCALE * 256) * f {
            out.push(*x as u8);
            *x >>= 8;
        }
        *x = (*x / f) * SCALE + (*x % f) + start[s as usize];
    }
    for x in state.into_iter().rev() {
        out.extend_from_slice(&x.to_be_bytes());
    }
    out[pos..].reverse();
    out
}

fn unrans(src: &[u8], len: usize) -> Result<Vec<u8>, String> {
    let mut c = Cursor { d: src, p: 0 };
    let mut slots = [0u8; SCALE as usize];
    let mut model = [(0, 0); 256];
    let mut sum = 0;
    for _ in 0..=c.u8()? {
        let s = c.u8()?;
        let f = c.u16()? as u32;
        if f == 0 || sum + f > SCALE || model[s as usize].0 != 0 {
            return Err("rANS 频率无效".into());
        }
        slots[sum as usize..(sum + f) as usize].fill(s);
        model[s as usize] = (f, sum);
        sum += f;
    }
    if sum != SCALE {
        return Err("rANS 频率总量错误".into());
    }
    let mut state = [0; 4];
    for x in &mut state {
        *x = c.u32()?;
        if !(LOWER..LOWER * 256).contains(x) {
            return Err("rANS 状态错误".into());
        }
    }
    let mut dst = Vec::with_capacity(len);
    for i in 0..len {
        let x = &mut state[i & 3];
        let slot = *x & (SCALE - 1);
        let sym = slots[slot as usize];
        let (f, offset) = model[sym as usize];
        *x = (*x / SCALE) * f + (slot - offset);
        while *x < LOWER {
            *x = (*x << 8) | c.u8()? as u32;
        }
        dst.push(sym);
    }
    if c.p != src.len() || state != [LOWER; 4] {
        return Err("rANS 结尾错误".into());
    }
    Ok(dst)
}

fn pack(src: &[u8], out: &mut Vec<u8>, balanced: bool) {
    let lz = lz4_flex::block::compress(src);
    let mut best = (0u8, src);
    if lz.len() < src.len() {
        best = (1, &lz);
    }
    let direct;
    let nested;
    if balanced && best.1.len() > 64 {
        direct = rans(src);
        if direct.len() < best.1.len() {
            best = (2, &direct);
        }
        if lz.len() < src.len() {
            nested = rans(&lz);
            if nested.len() + 4 < best.1.len() {
                best = (3, &nested);
            }
        }
    }
    out.push(best.0);
    out.extend_from_slice(&(src.len() as u32).to_le_bytes());
    out.extend_from_slice(&(best.1.len() as u32).to_le_bytes());
    if best.0 == 3 {
        out.extend_from_slice(&(lz.len() as u32).to_le_bytes());
    }
    out.extend_from_slice(best.1);
}

fn unpack(c: &mut Cursor<'_>) -> Result<Vec<u8>, String> {
    let mode = c.u8()?;
    let len = c.u32()? as usize;
    let stored = c.u32()? as usize;
    if len == 0 || stored == 0 || stored > len || len > STRIPE {
        return Err("残差长度无效".into());
    }
    let mid = if mode == 3 { c.u32()? as usize } else { 0 };
    let bytes = c.take(stored)?;
    let decode = |b: &[u8]| lz4_flex::block::decompress(b, len).map_err(|e| e.to_string());
    let raw = match mode {
        0 => bytes.to_vec(),
        1 => decode(bytes)?,
        2 => unrans(bytes, len)?,
        3 if mid > 0 && mid < len => decode(&unrans(bytes, mid)?)?,
        _ => return Err("未知残差格式".into()),
    };
    if raw.len() != len {
        return Err("残差长度不匹配".into());
    }
    Ok(raw)
}

// Group residuals with comparable magnitude. Separate alpha, green and color differences.
fn context(x: usize, prev: &[u8], cur: &[u8]) -> usize {
    let a = if x < 4 {
        0
    } else {
        (cur[x - 4] as i8).unsigned_abs() as u16
    };
    let b = (prev[x] as i8).unsigned_abs() as u16;
    let k = match a + b {
        0 => 0,
        1..=3 => 1,
        4..=12 => 2,
        13..=48 => 3,
        _ => 4,
    };
    1 + k
        + match x % 4 {
            1 => 0,
            3 => 5,
            _ => 10,
        }
}

#[derive(Default)]
struct Lane {
    stripe: Vec<u8>,
    data: Vec<u8>,
}
impl Lane {
    fn flush(&mut self, balanced: bool) {
        if !self.stripe.is_empty() {
            pack(&self.stripe, &mut self.data, balanced);
            self.stripe.clear();
        }
    }
}
pub(super) struct Writer {
    lanes: Vec<Lane>,
    prev: Option<RgbaImage>,
    balanced: bool,
}
impl Writer {
    pub(super) fn new(balanced: bool) -> Self {
        let lanes = (0..if balanced { 16 } else { 1 })
            .map(|_| Lane::default())
            .collect();
        Self {
            lanes,
            prev: None,
            balanced,
        }
    }
    pub(super) fn committed(&self) -> usize {
        self.lanes.iter().map(|l| l.data.len()).sum()
    }

    pub(super) fn add(&mut self, img: RgbaImage, job: &Job) -> Result<(), String> {
        let stride = img.w as usize * 4;
        let zero = vec![0u8; stride];
        let reference = self.prev.as_ref().filter(|p| p.w == img.w && p.h == img.h);
        let mut diff = vec![0; stride + 1];
        let mut last = vec![0; stride];
        for (y, row) in img.px.chunks_exact(stride).enumerate() {
            if y % 128 == 0 {
                job.check()?;
            }
            let up = if y == 0 {
                &zero[..]
            } else {
                &img.px[(y - 1) * stride..y * stride]
            };
            let prior = reference.map(|p| &p.px[y * stride..(y + 1) * stride]);
            let mut score = [0u64; 5];
            // Sample full RGBA pixels, and compute the winning residual only once.
            for x in (0..stride).step_by(if stride > 128 { 16 } else { 4 }) {
                for j in x..x + 4 {
                    let a = if j >= 4 { row[j - 4] } else { 0 };
                    let b = up[j];
                    let d = if j >= 4 { up[j - 4] } else { 0 };
                    let preds = [
                        0,
                        a,
                        b,
                        a.wrapping_add(b).wrapping_sub(d),
                        prior.map_or(0, |p| p[j]),
                    ];
                    for (cost, p) in score.iter_mut().zip(preds) {
                        let v = (row[j].wrapping_sub(p) as i8).unsigned_abs();
                        *cost += if v == 0 {
                            0
                        } else {
                            4 + (8 - v.leading_zeros()) as u64
                        };
                    }
                }
            }
            let mode = (0..if prior.is_some() { 5 } else { 4 })
                .min_by_key(|&i| score[i])
                .unwrap();
            diff[0] = mode as u8;
            let dst = &mut diff[1..];
            match mode {
                0 => dst.copy_from_slice(row),
                1 => {
                    dst[..4].copy_from_slice(&row[..4]);
                    subtract(&mut dst[4..], &row[4..], &row[..stride - 4]);
                }
                2 => subtract(dst, row, up),
                3 => {
                    subtract(dst, row, up);
                    for i in (4..stride).rev() {
                        dst[i] = dst[i].wrapping_sub(dst[i - 4]);
                    }
                }
                _ => subtract(dst, row, prior.unwrap()),
            }
            if self.balanced {
                for p in dst.chunks_exact_mut(4) {
                    p[0] = p[0].wrapping_sub(p[1]);
                    p[2] = p[2].wrapping_sub(p[1]);
                }
            }
            for (i, &v) in diff.iter().enumerate() {
                let lane = if i == 0 || !self.balanced {
                    0
                } else {
                    context(i - 1, &last, &diff[1..])
                };
                let l = &mut self.lanes[lane];
                l.stripe.push(v);
                if l.stripe.len() == STRIPE {
                    l.flush(self.balanced);
                }
            }
            if self.balanced {
                last.copy_from_slice(&diff[1..]);
            }
        }
        self.prev = Some(img);
        Ok(())
    }
    pub(super) fn finish(mut self) -> Vec<u8> {
        let mut out = TAG.to_vec();
        out.push(self.lanes.len() as u8);
        for l in &mut self.lanes {
            l.flush(self.balanced);
            out.extend_from_slice(&(l.data.len() as u32).to_le_bytes());
            out.extend_from_slice(&l.data);
        }
        out
    }
}

fn subtract(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d = x.wrapping_sub(y);
    }
}

struct Stream<'a> {
    input: Cursor<'a>,
    stripe: Vec<u8>,
    pos: usize,
}
impl Stream<'_> {
    fn byte(&mut self) -> Result<u8, String> {
        if self.pos == self.stripe.len() {
            self.stripe = unpack(&mut self.input)?;
            self.pos = 0;
        }
        let b = self.stripe[self.pos];
        self.pos += 1;
        Ok(b)
    }
}
pub(super) struct Reader<'a> {
    lanes: Vec<Stream<'a>>,
    prev: Option<RgbaImage>,
}
impl<'a> Reader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Result<Self, String> {
        let mut c = Cursor { d: data, p: 4 };
        let n = c.u8()?;
        if !matches!(n, 1 | 16) {
            return Err("未知残差上下文数量".into());
        }
        let mut lanes = Vec::new();
        for _ in 0..n {
            let len = c.u32()? as usize;
            lanes.push(Stream {
                input: Cursor {
                    d: c.take(len)?,
                    p: 0,
                },
                stripe: vec![],
                pos: 0,
            });
        }
        if c.p != data.len() {
            return Err("上下文码流长度错误".into());
        }
        Ok(Self { lanes, prev: None })
    }
    pub(super) fn next(&mut self, w: u32, h: u32, job: &Job) -> Result<RgbaImage, String> {
        let len = w as u64 * h as u64;
        if !(1..=64 * 1024 * 1024).contains(&len) || w > 4 * 1024 * 1024 {
            return Err("像素块尺寸不合法".into());
        }
        let stride = w as usize * 4;
        let mut px = vec![0; len as usize * 4];
        let mut last = vec![0; stride];
        for y in 0..h as usize {
            if y % 128 == 0 {
                job.check()?;
            }
            let mode = [self.lanes[0].byte()?];
            let (head, tail) = px.split_at_mut(y * stride);
            let row = &mut tail[..stride];
            if self.lanes.len() == 1 {
                for v in &mut *row {
                    *v = self.lanes[0].byte()?;
                }
            } else {
                for i in 0..stride {
                    row[i] = self.lanes[context(i, &last, row)].byte()?;
                }
                last.copy_from_slice(row);
                for p in row.chunks_exact_mut(4) {
                    p[0] = p[0].wrapping_add(p[1]);
                    p[2] = p[2].wrapping_add(p[1]);
                }
            }
            if mode[0] == 4 {
                let p = self
                    .prev
                    .as_ref()
                    .filter(|p| p.w == w && p.h == h)
                    .ok_or("跨图预测引用无效")?;
                for (d, &r) in row.iter_mut().zip(&p.px[y * stride..]) {
                    *d = d.wrapping_add(r);
                }
            } else if mode[0] <= 3 {
                if mode[0] & 1 != 0 {
                    for i in 4..stride {
                        row[i] = row[i].wrapping_add(row[i - 4]);
                    }
                }
                if mode[0] & 2 != 0 && y > 0 {
                    for (d, &v) in row.iter_mut().zip(&head[(y - 1) * stride..]) {
                        *d = d.wrapping_add(v);
                    }
                }
            } else {
                return Err("像素预测器错误".into());
            }
        }
        let img = RgbaImage { w, h, px };
        self.prev = Some(img.clone());
        Ok(img)
    }
    pub(super) fn finish(self) -> Result<(), String> {
        if self
            .lanes
            .iter()
            .any(|l| l.input.p != l.input.d.len() || l.pos != l.stripe.len())
        {
            return Err("残差流未用尽".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rans_all_symbols_and_short_tails() {
        for n in [1, 2, 3, 4, 5, 257, 8191, STRIPE] {
            for bits in [0, 3, 8] {
                let data: Vec<u8> = (0..n)
                    .map(|i| ((i * 109 + i / 17) % (1 << bits)) as u8)
                    .collect();
                let encoded = rans(&data);
                assert_eq!(unrans(&encoded, n).unwrap(), data);
                assert!(unrans(&encoded[..encoded.len() - 1], n).is_err());
                let mut out = vec![];
                pack(&data, &mut out, true);
                assert_eq!(unpack(&mut Cursor { d: &out, p: 0 }).unwrap(), data);
            }
        }
    }
    #[test]
    fn stripe_boundaries_and_references() {
        let job = Job::new();
        let img = RgbaImage {
            w: 321,
            h: 339,
            px: (0..321 * 339 * 4)
                .map(|i| (i * 71 + i / 13) as u8)
                .collect(),
        };
        let mut enc = Writer::new(true);
        for _ in 0..2 {
            enc.add(img.clone(), &job).unwrap();
        }
        let data = enc.finish();
        let mut dec = Reader::new(&data).unwrap();
        for _ in 0..2 {
            assert_eq!(dec.next(img.w, img.h, &job).unwrap().px, img.px);
        }
        dec.finish().unwrap();
    }
}
