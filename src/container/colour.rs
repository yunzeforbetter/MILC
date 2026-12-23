// SPDX-License-Identifier: Apache-2.0
//! Common PNG gamma/chromaticity pairs, independent of the pixel dictionary.
//! Stored colour pairs contain no arbitrary chunk names or compressed profiles.
use super::{encode_png, Cursor, Entry, RgbaImage};
use std::collections::BTreeMap;

pub(super) type Profile = [u8; 36];
const BAD: &str = "PNG 色彩描述无效";
const MAX: usize = 4096;

// Limit both the compressed chunk and the inflation. Only inspect the PNG
// prefix, before the first IDAT. None means the original file must be kept.
fn rgb_profile(png: &[u8]) -> Option<Vec<u8>> {
    use std::io::Read;
    const CAP: usize = 1 << 20;
    let Some(mut bytes) = png.strip_prefix(b"\x89PNG\r\n\x1a\n") else {
        return Some(vec![]);
    };
    if !matches!(bytes.get(17), Some(2 | 3 | 6)) {
        return Some(vec![]);
    }
    let mut profile = Vec::new();
    loop {
        let len = number(bytes.get(..4)?) as usize;
        let tag = bytes.get(4..8)?;
        if tag == b"IDAT" {
            return Some(profile);
        }
        let end = len.checked_add(8)?;
        let data = bytes.get(8..end)?;
        let tail = bytes.get(end..)?;
        if tag == b"iCCP" {
            if !profile.is_empty()
                || len > CAP
                || crc32fast::hash(&bytes[4..end]) != number(tail.get(..4)?)
            {
                return None;
            }
            let n = data.iter().position(|&v| v == 0)?;
            if !(1..=79).contains(&n) || *data.get(n + 1)? != 0 {
                return None;
            }
            let input = data.get(n + 2..)?;
            let mut stream = flate2::read::ZlibDecoder::new(input);
            stream
                .by_ref()
                .take(CAP as u64 + 1)
                .read_to_end(&mut profile)
                .ok()?;
            if !(128..=CAP).contains(&profile.len())
                || stream.total_in() != input.len() as u64
                || number(&profile) as usize != profile.len()
            {
                return None;
            }
        }
        bytes = tail.get(4..)?;
    }
}

/// The caller discards the image on failure. Retain exact-mode semantics by
/// falling back to the original file if the profile would change samples.
pub(super) fn photo_reference(bytes: &[u8], img: &mut RgbaImage, exact: bool) -> Option<bool> {
    let area = u64::from(img.w) * u64::from(img.h);
    if img.w.min(img.h) < 64 || !(16384..=2097152).contains(&area) {
        return Some(false);
    }
    let icc = rgb_profile(bytes)?;
    if icc.is_empty() || img.px.chunks_exact(4).any(|p| p[3] != 255) {
        return Some(false);
    }
    if img.px.len() != area as usize * 4 {
        return None;
    }
    #[cfg(feature = "native-codecs")]
    {
        unsafe extern "C" {
            fn milc_rgb_to_srgb(icc: *const u8, len: usize, rgba: *mut u8, pixels: usize) -> i32;
        }
        // SAFETY: profile and validated RGBA8 samples live for the call.
        // The transform supports identical input/output buffers of this type.
        match unsafe {
            milc_rgb_to_srgb(icc.as_ptr(), icc.len(), img.px.as_mut_ptr(), area as usize)
        } {
            1 => Some(false),
            2 if !exact => Some(true),
            _ => None,
        }
    }
    #[cfg(not(feature = "native-codecs"))]
    {
        let _ = exact;
        None
    }
}

fn number(p: &[u8]) -> u32 {
    u32::from_be_bytes(p[..4].try_into().unwrap())
}

fn valid(p: &Profile) -> bool {
    number(p) > 0
        && p[4..].chunks_exact(8).all(|xy| {
            let (x, y) = (number(xy), number(&xy[4..]));
            x <= 100000 && y > 0 && y <= 100000 - x
        })
}

pub(super) fn extract(png: &[u8]) -> Option<Profile> {
    let mut bytes = png.strip_prefix(b"\x89PNG\r\n\x1a\n")?;
    let (mut gamma, mut chroma) = (None, None);
    loop {
        let len = number(bytes.get(..4)?) as usize;
        let tag = bytes.get(4..8)?;
        if tag == b"IDAT" {
            break;
        }
        let end = len.checked_add(8)?;
        let data = bytes.get(8..end)?;
        let tail = bytes.get(end..)?;
        let crc = number(tail.get(..4)?);
        match tag {
            b"iCCP" | b"sRGB" | b"cICP" => return None,
            b"gAMA" | b"cHRM" => {
                if crc32fast::hash(&bytes[4..end]) != crc {
                    return None;
                }
                if tag == b"gAMA" {
                    if len != 4 || gamma.replace(data).is_some() {
                        return None;
                    }
                } else if len != 32 || chroma.replace(data).is_some() {
                    return None;
                }
            }
            _ => (),
        }
        bytes = tail.get(4..)?;
    }
    let mut p = [0; 36];
    p[..4].copy_from_slice(gamma?);
    p[4..].copy_from_slice(chroma?);
    valid(&p).then_some(p)
}

fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let at = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32fast::hash(&out[at..]).to_be_bytes());
}

pub(super) fn png(img: &RgbaImage, profile: Option<Profile>) -> Result<Vec<u8>, String> {
    let mut bytes = encode_png(img)?;
    if let Some(p) = profile {
        let mut extra = Vec::with_capacity(60);
        chunk(&mut extra, b"gAMA", &p[..4]);
        chunk(&mut extra, b"cHRM", &p[4..]);
        bytes.splice(33..33, extra);
    }
    Ok(bytes)
}

pub(super) fn pack(n: usize, profiles: impl Iterator<Item = (usize, Profile)>) -> Vec<u8> {
    let mut groups = BTreeMap::new();
    if n > MAX {
        return vec![];
    }
    for (i, p) in profiles {
        let bits = groups.entry(p).or_insert_with(|| vec![0u8; n.div_ceil(8)]);
        bits[i / 8] |= 1 << (i % 8);
    }
    if groups.is_empty() {
        return vec![];
    }
    let mut body = vec![0u8; 4];
    for (p, bits) in groups {
        body.extend_from_slice(&p);
        body.extend_from_slice(&bits);
    }
    let crc = crc32fast::hash(&body[4..]);
    body[..4].copy_from_slice(&crc.to_le_bytes());
    body
}

pub(super) fn read(body: &[u8], entries: &[Entry]) -> Result<Vec<Option<Profile>>, String> {
    let n = entries.len();
    let mut c = Cursor { d: body, p: 0 };
    if n == 0 || n > MAX || c.u32()? != crc32fast::hash(&body[4..]) || c.p == body.len() {
        return Err(BAD.into());
    }
    let mut table = vec![None; n];
    while c.p < body.len() {
        let profile: Profile = c.take(36)?.try_into().unwrap();
        if !valid(&profile) {
            return Err(BAD.into());
        }
        let mut any = false;
        for (i, &byte) in c.take(n.div_ceil(8))?.iter().enumerate() {
            for b in 0..8 {
                if byte & (1 << b) != 0 {
                    let j = i * 8 + b;
                    if j >= n || !entries[j].coded || table[j].replace(profile).is_some() {
                        return Err(BAD.into());
                    }
                    any = true;
                }
            }
        }
        if !any {
            return Err(BAD.into());
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_icc_requires_header_crc_and_a_single_complete_stream() {
        use std::io::Write;
        let mut head = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = [0; 13];
        ihdr[9] = 2;
        chunk(&mut head, b"IHDR", &ihdr);
        let test = |len: usize, copies: usize, tail: bool| {
            let mut data = vec![0; len];
            data[..4].copy_from_slice(&(len as u32).to_be_bytes());
            let mut enc =
                flate2::write::ZlibEncoder::new(b"p\0\0".to_vec(), flate2::Compression::fast());
            enc.write_all(&data).unwrap();
            let mut payload = enc.finish().unwrap();
            if tail {
                payload.push(7);
            }
            let mut png = head.clone();
            for _ in 0..copies {
                chunk(&mut png, b"iCCP", &payload);
            }
            chunk(&mut png, b"IDAT", &[]);
            png
        };
        let mut png = test(128, 1, false);
        assert_eq!(rgb_profile(&png).unwrap().len(), 128);
        png[42] ^= 1;
        assert!(rgb_profile(&png).is_none());
        assert!(rgb_profile(&test(127, 1, false)).is_none());
        assert!(rgb_profile(&test(128, 2, false)).is_none());
        assert!(rgb_profile(&test(128, 1, true)).is_none());
        assert!(rgb_profile(&test((1 << 20) + 1, 1, false)).is_none());
        assert!(rgb_profile(&test(128, 0, false)).unwrap().is_empty());
    }
    #[test]
    fn pairs_are_typed_and_shared() {
        let mut p = [0u8; 36];
        for (d, v) in p.chunks_exact_mut(4).zip([
            45455u32, 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000,
        ]) {
            d.copy_from_slice(&v.to_be_bytes());
        }
        let image = RgbaImage {
            w: 1,
            h: 1,
            px: vec![123, 45, 67, 128],
        };
        let mut data = png(&image, Some(p)).unwrap();
        assert_eq!(extract(&data), Some(p));
        let mut extra = vec![];
        chunk(&mut extra, b"sRGB", &[0]);
        data.splice(93..93, extra);
        assert!(extract(&data).is_none());
        let entries: Vec<_> = (0..9)
            .map(|_| Entry {
                name: "a.png".into(),
                w: 1,
                h: 1,
                size: 9999,
                shard: 0,
                coded: true,
            })
            .collect();
        let mut payload = pack(9, [(0, p), (8, p)].into_iter());
        assert_eq!(payload.len(), 42);
        let table = read(&payload, &entries).unwrap();
        assert_eq!(table[0], Some(p));
        assert_eq!(table[1], None);
        assert_eq!(table[8], Some(p));
        payload[41] |= 2;
        assert!(read(&payload, &entries).is_err());
        let crc = crc32fast::hash(&payload[4..]);
        payload[..4].copy_from_slice(&crc.to_le_bytes());
        assert!(read(&payload, &entries).is_err());
        assert!(read(&[], &entries).is_err());
    }
}
