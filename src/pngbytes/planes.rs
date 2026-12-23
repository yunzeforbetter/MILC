//! P16Z: direct byte-lane representation of 16-bit RGBA PNG scanlines.
//! No conversion to 8-bit colours. Only use this when the original IDAT
//! stream can be reproduced exactly with the bundled classic zlib.
use super::zlib_run;
use flate2::read::ZlibDecoder;
use sha2::{Digest, Sha256};
use std::io::Read;

const PREFIX: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR";
const END: &[u8] = b"\0\0\0\0IEND\xaeB\x60\x82";
const PARAMS: [u8; 4] = [1, 9, 2, 15];
const LIMIT: usize = 128 << 20;
const MAX_PARTS: usize = 65536;

fn shape(header: &[u8]) -> Option<(usize, usize)> {
    if header.len() != 33
        || !header.starts_with(PREFIX)
        || header[24..29] != [16, 6, 0, 0, 0]
        || crc32fast::hash(&header[12..29]).to_be_bytes() != header[29..]
    {
        return None;
    }
    let w = u32::from_be_bytes(header[16..20].try_into().ok()?) as usize;
    let h = u32::from_be_bytes(header[20..24].try_into().ok()?) as usize;
    let row = w.checked_mul(8)?.checked_add(1)?;
    (w > 0 && h > 0 && row.checked_mul(h)? <= LIMIT).then_some((row, h))
}

fn exact_inflate(z: &[u8], n: usize) -> Option<Vec<u8>> {
    let mut d = ZlibDecoder::new(z);
    let mut dst = vec![0; n];
    d.read_exact(&mut dst).ok()?;
    if d.read(&mut [0u8; 1]).ok()? != 0 || d.total_in() != z.len() as u64 {
        return None;
    }
    Some(dst)
}

fn take<'a>(p: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (a, b) = p.split_at_checked(n)?;
    *p = b;
    Some(a)
}
fn word(p: &mut &[u8]) -> Option<usize> {
    Some(u32::from_be_bytes(take(p, 4)?.try_into().ok()?) as usize)
}

pub(crate) fn pack(f: &[u8]) -> Option<Vec<u8>> {
    let header = f.get(..33)?;
    let (row, h) = shape(header)?;
    let low_len = (row / 2) * h;
    if f.len() > LIMIT || f.len() <= low_len {
        return None;
    }
    let mut input = f[33..].strip_suffix(END)?;
    let mut lengths = Vec::new();
    let mut z = Vec::with_capacity(f.len());
    while !input.is_empty() {
        if lengths.len() >= MAX_PARTS * 4 {
            return None;
        }
        let n = word(&mut input)?;
        let chunk = take(&mut input, n.checked_add(4)?)?;
        if &chunk[..4] != b"IDAT" || crc32fast::hash(chunk).to_be_bytes() != take(&mut input, 4)? {
            return None;
        }
        lengths.extend_from_slice(&(n as u32).to_be_bytes());
        z.extend_from_slice(&chunk[4..]);
    }
    if !z.starts_with(&[0x78, 0x01]) {
        return None;
    }
    let scan = exact_inflate(&z, row * h)?;
    // Byte comparison also covers all DEFLATE choices, padding and Adler-32.
    zlib_run(&scan, PARAMS, &[], Some(&z))?;
    drop(z);
    let mut high = Vec::with_capacity(low_len + h);
    let mut low = Vec::with_capacity(low_len);
    for s in scan.chunks_exact(row) {
        if s[0] > 4 {
            return None;
        }
        high.push(s[0]);
        for pair in s[1..].chunks_exact(2) {
            high.push(pair[0]);
            low.push(pair[1]);
        }
    }
    drop(scan);
    let packed = zlib_run(&high, [6, 9, 0, 15], &[], None)?;
    let size = 33 + 32 + 4 + lengths.len() + packed.len() + low.len();
    if size + 64 >= f.len() {
        return None;
    }
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(header);
    out.extend_from_slice(&Sha256::digest(f));
    out.extend_from_slice(&((lengths.len() / 4) as u32).to_be_bytes());
    out.extend_from_slice(&lengths);
    out.extend_from_slice(&packed);
    out.extend_from_slice(&low);
    Some(out)
}

pub(crate) fn unpack(mut input: &[u8], expected: u64) -> Option<Vec<u8>> {
    let header = take(&mut input, 33)?;
    let (row, h) = shape(header)?;
    let digest = take(&mut input, 32)?;
    let count = word(&mut input)?;
    if !(1..=MAX_PARTS).contains(&count) || expected > LIMIT as u64 {
        return None;
    }
    let mut lengths = take(&mut input, 4 * count)?;
    let low_len = row / 2 * h;
    let hi_len = input.len().checked_sub(low_len)?;
    let hi = take(&mut input, hi_len)?;
    let high = exact_inflate(hi, low_len + h)?;
    let mut scan = Vec::with_capacity(row * h);
    for (a, b) in high
        .chunks_exact(row / 2 + 1)
        .zip(input.chunks_exact(row / 2))
    {
        if a[0] > 4 {
            return None;
        }
        scan.push(a[0]);
        for (&x, &y) in a[1..].iter().zip(b) {
            scan.extend_from_slice(&[x, y]);
        }
    }
    drop(high);
    let z = zlib_run(&scan, PARAMS, &[], None)?;
    drop(scan);
    if 33 + 12 * count + z.len() + END.len() != expected as usize {
        return None;
    }
    let mut stream = z.as_slice();
    let mut out = Vec::with_capacity(expected as usize);
    out.extend_from_slice(header);
    while !lengths.is_empty() {
        let n = word(&mut lengths)?;
        out.extend_from_slice(&(n as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(b"IDAT");
        out.extend_from_slice(take(&mut stream, n)?);
        out.extend_from_slice(&crc32fast::hash(&out[start..]).to_be_bytes());
    }
    out.extend_from_slice(END);
    if !stream.is_empty() || &Sha256::digest(&out)[..] != digest {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod shared_probe;

#[cfg(test)]
mod tests {
    use super::*;
    fn chunk(f: &mut Vec<u8>, kind: &[u8; 4], b: &[u8]) {
        f.extend_from_slice(&(b.len() as u32).to_be_bytes());
        let at = f.len();
        f.extend_from_slice(kind);
        f.extend_from_slice(b);
        f.extend_from_slice(&crc32fast::hash(&f[at..]).to_be_bytes());
    }
    fn fixture() -> Vec<u8> {
        let mut f = PREFIX[..8].to_vec();
        let mut hdr = vec![];
        hdr.extend_from_slice(&97u32.to_be_bytes());
        hdr.extend_from_slice(&51u32.to_be_bytes());
        hdr.extend_from_slice(&[16, 6, 0, 0, 0]);
        chunk(&mut f, b"IHDR", &hdr);
        let mut src = Vec::new();
        let mut seed = 31u32;
        for y in 0..51 {
            src.push(y % 5);
            for _ in 0..97 * 4 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                src.extend_from_slice(&[y / 31, (seed >> 24) as u8]);
            }
        }
        let z = zlib_run(&src, PARAMS, &[], None).unwrap();
        chunk(&mut f, b"IDAT", &z[..2]);
        chunk(&mut f, b"IDAT", &[]);
        for b in z[2..].chunks(1247) {
            chunk(&mut f, b"IDAT", b);
        }
        f.extend_from_slice(END);
        f
    }
    #[test]
    fn exact_chunk_boundaries_and_checksum() {
        let f = fixture();
        let packed = pack(&f).unwrap();
        assert!(packed.len() < f.len());
        assert_eq!(unpack(&packed, f.len() as u64).unwrap(), f);
        for idx in [0, 16, 33, 65, 69, 200, packed.len() - 1] {
            let mut broken = packed.clone();
            broken[idx] ^= 0x80;
            assert!(unpack(&broken, f.len() as u64).is_none());
        }
        for end in [0, 10, 32, 64, 69, 150, packed.len() - 1] {
            assert!(unpack(&packed[..end], f.len() as u64).is_none());
        }
        assert!(unpack(&packed, f.len() as u64 + 1).is_none());
    }
    #[test]
    fn rejects_extra_data_invalid_crc_and_unbounded_shapes() {
        let f = fixture();
        let mut extra = f.clone();
        extra.push(0);
        assert!(pack(&extra).is_none());
        let mut aux = f[..33].to_vec();
        chunk(&mut aux, b"tEXt", b"Note\0hello");
        aux.extend_from_slice(&f[33..]);
        assert!(pack(&aux).is_none());
        let mut bad = f.clone();
        bad[45] ^= 1;
        assert!(pack(&bad).is_none());
        for (dim, depth) in [(0, 16), (0xffffffff, 16), (100, 8)] {
            let mut bad = f.clone();
            bad[16..20].copy_from_slice(&u32::to_be_bytes(dim));
            bad[24] = depth;
            let sum = crc32fast::hash(&bad[12..29]);
            bad[29..33].copy_from_slice(&sum.to_be_bytes());
            assert!(pack(&bad).is_none());
        }
    }
}
