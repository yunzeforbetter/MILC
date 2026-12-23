//! Optional byte model for PNG side streams. A shard is either ordinary XZ
//! or SCMX + uncompressed length + CRC32 + an independently terminated stream.
use super::{tables, Coder, Dec, Enc, Job};
use std::io::Read;

const MAGIC: &[u8; 4] = b"SCMX";
use crate::pngbytes::STRUCTURE_LIMIT as LIMIT;
const N: usize = 22;
use super::CELLS;

fn code<const WRITE: bool>(
    coder: &mut impl Coder,
    data: &mut [u8],
    job: Option<&Job>,
) -> Result<(), String> {
    let lut = tables();
    let mut states = vec![0u16; CELLS * N];
    let mut weights = [[186i32; N]; 8 * 16];
    let mut strength = [1600i32; 16];
    let mut corr = vec![0u16; 33 * 256];
    for (i, p) in corr.iter_mut().enumerate() {
        *p = lut.prob[(i % 33) * 32];
    }
    let mut positions = vec![0usize; 65536];
    let mut match_len = 0usize;
    let mut next = 0;
    let mut history = 0u64;
    for pos in 0..data.len() {
        if pos % 2048 == 0 {
            if let Some(j) = job {
                j.check()?;
            }
            if WRITE && coder.exceeded_budget() {
                break;
            }
        }
        let h = history as u32;
        let back = (history >> 32) as u32;
        // Contiguous history, RGB stride, previous tuples and repeated fields.
        let key = (h.wrapping_mul(0x85ebca6b) >> 16) as usize;
        if match_len == 0 && pos >= 4 {
            next = positions[key];
            if next >= 4 && data[next - 4..next] == data[pos - 4..pos] {
                match_len = 4;
            }
        }
        positions[key] = pos;
        let guess = if match_len > 0 { data[next] } else { 0 };
        let keys = [
            0,
            h & 255,
            h & 65535,
            h & 0xffffff,
            h,
            h ^ back.wrapping_mul(17),
            (h >> 16) & 255,
            h & 0xff00ff,
            h >> 8,
            h & 0xff0000ff,
            (h & 255) | ((back & 255) << 8),
            (h & 0xf8f8f8) ^ ((h >> 3) & 0x1f),
            h.rotate_right(8) & 255,
            (h & 0xffff) | (back & 0xff0000),
            h ^ (back & 65535).wrapping_mul(17),
            ((h >> 16) & 255) | (back & 0xff00),
            h & 0xf0f0,
            h & 0x0000f8ff,
            h & 0x00ffff00,
            h & 0xf0f0f0f0,
            h & 0x00fcfcfc,
            h & 0x00fff0f0,
        ];
        let group = (usize::from(h as u8 == (h >> 8) as u8)
            + 2 * usize::from(match_len > 0)
            + 4 * usize::from(h as u8 == 0)
            + 8 * usize::from(h as u8 == 255))
            * 8;
        // Two tagged binary trees per byte, split at the high nibble.
        let mut prefix = 1u32;
        let mut index = [0usize; N];
        for shift in (0..8).rev() {
            let w = &mut weights[group + shift];
            if shift == 7 || shift == 3 {
                index = super::tagged_trees(&mut states, &keys, prefix);
            }
            let depth = 3 - (shift & 3);
            let node = (1 << depth) | (prefix as usize & ((1 << depth) - 1));
            let mut inputs = [0i32; N];
            let mut sum = 0;
            for i in 0..N {
                inputs[i] = lut.odds[states[index[i] + node] as usize] as i32;
                sum += inputs[i] * w[i];
            }
            let vote = if match_len > 0 && ((guess as u32 + 256) >> (shift + 1)) == prefix {
                (2 * ((guess >> shift) & 1) as i32 - 1) * 96
            } else {
                0
            };
            let ctx = match_len.min(15);
            sum += vote * strength[ctx];
            let index_p = (512 + ((sum + 2048) >> 12)).clamp(0, 1023) as usize;
            let prob = lut.prob[index_p];
            let cp = &mut corr[prefix as usize * 33 + index_p / 32..][..2];
            let a = index_p as u32 % 32;
            let adj = (cp[0] as u32 * (32 - a) + cp[1] as u32 * a) >> 5;
            let bit = coder.code(((data[pos] >> shift) & 1) as u32, (prob as u32 + adj) >> 1);
            let error = ((bit as i32) << 16) - prob as i32;
            strength[ctx] = (strength[ctx] + ((vote * error + 32768) >> 16)).clamp(0, 16384);
            for p in cp {
                *p = (*p as i32 + ((((bit as i32) << 16) - *p as i32 + 32) >> 6)).clamp(1, 65535)
                    as u16;
            }
            for i in 0..N {
                let slot = &mut states[index[i] + node];
                *slot = lut.step[*slot as usize][bit as usize];
                w[i] = (w[i] + ((inputs[i] * error + 32768) >> 16)).clamp(-4096, 12288);
            }
            prefix = prefix * 2 + bit;
        }
        if !WRITE {
            data[pos] = prefix as u8;
        }
        if match_len > 0 && guess == data[pos] {
            match_len += 1;
            next += 1;
        } else {
            match_len = 0;
        }
        history = (history << 8) | data[pos] as u64;
    }
    Ok(())
}

pub(in crate::container) fn choose(
    xz: Vec<u8>,
    raw: &mut [u8],
    job: &Job,
) -> Result<Vec<u8>, String> {
    if !(1024..=LIMIT).contains(&xz.len()) || raw.len() > LIMIT || raw.len() > xz.len() * 32 {
        return Ok(xz);
    }
    let mut enc = Enc::new();
    enc.limit(xz.len() - 16);
    code::<true>(&mut enc, raw, Some(job))?;
    if enc.exceeded_budget() {
        return Ok(xz);
    }
    let payload = enc.finish();
    if payload.len() + 12 >= xz.len() || raw.len() > (payload.len() + 12) * 256 {
        return Ok(xz);
    }
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&crc32fast::hash(raw).to_le_bytes());
    out.extend_from_slice(&payload);
    job.log(format!(
        "PNG 结构上下文编码 {} B，原结构 {} B",
        out.len(),
        xz.len()
    ));
    Ok(out)
}

// A small independent log-odds mixer for decisions made by a PNG's
// original DEFLATE encoder. The state is shared only within a shard.
#[derive(Clone)]
pub(crate) struct TokenMixer {
    counts: Vec<u16>,
    weights: Vec<[i16; 8]>,
}

impl TokenMixer {
    pub(crate) fn new() -> Self {
        Self {
            counts: vec![0; 8 * 16384],
            weights: vec![[512; 8]; 256],
        }
    }

    #[inline]
    pub(crate) fn event(
        &mut self,
        coder: &mut impl Coder,
        group: usize,
        keys: [u32; 8],
        bit: u32,
    ) -> u32 {
        use super::adaptive::{dot, prob, update};
        let t = tables();
        let slots: [usize; 8] = std::array::from_fn(|i| {
            let h = keys[i].wrapping_mul(0x9e3779b9);
            i * 16384 + (h >> 18) as usize
        });
        let x = slots.map(|i| t.odds[self.counts[i] as usize] as i32);
        let w = &mut self.weights[group];
        let p = prob(t, dot(w, &x));
        let y = coder.code(bit, p);
        update::<2, 8192, 8>(w, &x, ((y as i32) << 16) - p as i32);
        for i in slots {
            self.counts[i] = t.step[self.counts[i] as usize][y as usize];
        }
        y
    }
}

const TOKEN: &[u8; 4] = b"STOK";
pub(in crate::container) fn mark_tokens(data: &mut Vec<u8>) {
    data.splice(0..0, TOKEN.iter().copied());
}

const JOINT: &[u8; 4] = b"SJNT";
pub(in crate::container) fn joint(raw: &mut [u8], job: &Job) -> Result<Option<Vec<u8>>, String> {
    if raw.len() > LIMIT {
        return Ok(None);
    }
    let xz = super::super::xz_compress(raw)?;
    let payload = choose(xz, raw, job)?;
    let mut out = JOINT.to_vec();
    out.extend_from_slice(&payload);
    Ok(Some(out))
}

pub(in crate::container) fn unpack(data: &[u8]) -> Result<Vec<u8>, String> {
    if let Some(payload) = data.strip_prefix(TOKEN) {
        if payload.len() < 4 || payload.starts_with(TOKEN) {
            return Err("PNG 匹配记录嵌套或截断".into());
        }
        let mut raw = unpack_structure(payload)?;
        raw.splice(0..0, crate::pngbytes::TOKEN_PREFIX.to_le_bytes());
        return Ok(raw);
    }
    unpack_structure(data)
}

fn unpack_structure(data: &[u8]) -> Result<Vec<u8>, String> {
    if let Some(payload) = data.strip_prefix(JOINT) {
        let raw = if payload.starts_with(MAGIC) {
            unpack_base(payload)?
        } else {
            let mut raw = Vec::new();
            let mut decoder = xz2::read::XzDecoder::new(payload);
            decoder
                .by_ref()
                .take(LIMIT as u64 + 1)
                .read_to_end(&mut raw)
                .map_err(|e| e.to_string())?;
            if decoder.total_in() != payload.len() as u64 {
                return Err("PNG 联合结构尾部多余数据".into());
            }
            raw
        };
        if !(5..=LIMIT).contains(&raw.len())
            || !raw.starts_with(&(u32::MAX - 1).to_le_bytes())
            || !(1..=3).contains(&raw[4])
        {
            return Err("PNG 联合决策标记无效".into());
        }
        return Ok(raw);
    }
    unpack_base(data)
}

fn unpack_base(data: &[u8]) -> Result<Vec<u8>, String> {
    if !data.starts_with(MAGIC) {
        return super::super::xz_decompress(data);
    }
    if !(16..=LIMIT).contains(&data.len()) {
        return Err("PNG 结构码流长度无效".into());
    }
    let size = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let crc = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if size == 0 || size > LIMIT || size > data.len() * 256 {
        return Err("PNG 结构展开大小无效".into());
    }
    let mut raw = vec![0; size];
    let mut dec = Dec::new(&data[12..]);
    code::<false>(&mut dec, &mut raw, None)?;
    if !dec.complete() || crc32fast::hash(&raw) != crc {
        return Err("PNG 结构校验失败".into());
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_wrapper_dispatches_only_once_and_rejects_bad_payloads() {
        let original = b"an ordinary structure";
        let mut data = super::super::super::xz_compress(original).unwrap();
        mark_tokens(&mut data);
        let raw = unpack(&data).unwrap();
        assert_eq!(&raw[4..], original);
        assert_eq!(&raw[..4], &crate::pngbytes::TOKEN_PREFIX.to_le_bytes());
        assert!(unpack(&data[..7]).is_err());
        mark_tokens(&mut data);
        assert!(unpack(&data).is_err());
        let mut raw = (u32::MAX - 1).to_le_bytes().to_vec();
        raw.extend([1, 4, 9]);
        let mut packed = joint(&mut raw, &Job::new()).unwrap().unwrap();
        mark_tokens(&mut packed);
        assert_eq!(&unpack(&packed).unwrap()[4..], raw);
        packed.truncate(packed.len() - 5);
        assert!(unpack(&packed).is_err());
    }

    #[test]
    fn joint_has_bounded_storage_and_explicit_modes() {
        let job = Job::new();
        for flag in [0, 1, 2, 3, 4, 255] {
            let mut raw = (u32::MAX - 1).to_le_bytes().to_vec();
            raw.extend([flag, 0, 0]);
            let bytes = joint(&mut raw, &job).unwrap().unwrap();
            assert_eq!(unpack(&bytes).is_ok(), (1..=3).contains(&flag));
            assert!(unpack(&bytes[..bytes.len() - 5]).is_err());
            let mut extra = bytes;
            extra.extend_from_slice(b"unexpected");
            assert!(unpack(&extra).is_err());
        }
        assert!(joint(&mut vec![0; LIMIT + 1], &job).unwrap().is_none());
        assert!(unpack(b"SJNTSJNT").is_err());
    }

    #[test]
    fn reversible_selection_and_corruption() {
        // Biased, non-repeating palette indices make short matches ineffective.
        let mut seed = 42u32;
        let mut raw: Vec<u8> = (0..32_768)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 30) as u8
            })
            .collect();
        let xz = super::super::super::xz_compress(&raw).unwrap();
        assert_eq!(unpack(&xz).unwrap(), raw);
        let job = Job::new();
        let bytes = choose(xz.clone(), &mut raw, &job).unwrap();
        assert!(bytes.starts_with(MAGIC) && bytes.len() < xz.len());
        assert_eq!(unpack(&bytes).unwrap(), raw);
        let mut damaged = bytes.clone();
        damaged[8] ^= 1;
        assert!(unpack(&damaged).is_err());
        damaged[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(unpack(&damaged).is_err());
        assert!(unpack(&bytes[..bytes.len() - 1]).is_err());
        let mut excess = bytes;
        excess.push(0);
        assert!(unpack(&excess).is_err());
        job.cancel();
        assert!(choose(xz, &mut raw, &job).is_err());
    }

    #[test]
    fn short_side_stream_stays_compatible() {
        let xz = super::super::super::xz_compress(b"palette").unwrap();
        let mut raw = *b"palette";
        let chosen = choose(xz.clone(), &mut raw, &Job::new()).unwrap();
        assert_eq!(chosen, xz);
        assert_eq!(unpack(&chosen).unwrap(), b"palette");
        assert!(unpack(MAGIC).is_err());
    }
}
