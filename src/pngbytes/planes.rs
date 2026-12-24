//! P16Z: direct byte-lane representation of 16-bit RGBA PNG scanlines.
//! No conversion to 8-bit colours. Only use this when the original IDAT
//! stream can be reproduced exactly with the bundled classic zlib.
mod gradient;
use super::zlib_run;
use flate2::read::ZlibDecoder;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::sync::OnceLock;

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

/// A scheduling hint only. Bound the live file, IDATs, scanlines, split planes
/// and verification buffers before allocating parallel workers.
pub(crate) fn working_set(head: &[u8], len: u64) -> Option<u64> {
    let (row, h) = shape(head.get(..33)?)?;
    if len > LIMIT as u64
        || len <= (row / 2 * h) as u64 + 64
        || head.get(37..43)? != b"IDAT\x78\x01"
        || u32::from_be_bytes(head[33..37].try_into().ok()?) < 2
    {
        return None;
    }
    Some(4 * len + 2 * (row * h) as u64 + (32 << 20))
}

/// Keep at most one small compressed high plane per job. Sharing affects
/// encoder CPU cost only. Each frame still carries a complete independent copy.
#[derive(Default)]
pub(crate) struct HighCache(OnceLock<([u8; 32], Vec<u8>)>);

enum Replay<'a> {
    CompareIdat,
    VerifyFrame(&'a HighCache, [u8; 32]),
}

pub(crate) fn pack(f: &[u8]) -> Option<Vec<u8>> {
    encode(f, Replay::CompareIdat, false)
}

/// Only for the streaming writer, which replays the serialized frame and
/// compares it to the source before accepting it, even with --no-verify.
pub(crate) fn trial(f: &[u8], digest: [u8; 32], cache: &HighCache, gradient: bool) -> Option<Vec<u8>> {
    encode(f, Replay::VerifyFrame(cache, digest), gradient)
}

fn compress_high(high: &[u8], cache: Option<&HighCache>) -> Option<Vec<u8>> {
    let compress = || zlib_run(high, [6, 9, 0, 15], &[], None);
    let Some(cache) = cache else {
        return compress();
    };
    let key: [u8; 32] = Sha256::digest(high).into();
    if let Some((known, data)) = cache.0.get() {
        return if key == *known {
            Some(data.clone())
        } else {
            compress()
        };
    }
    let data = compress()?;
    if data.len() <= 256 * 1024 {
        let _ = cache.0.set((key, data.clone()));
    }
    Some(data)
}

fn split_rows(scan: &[u8], row: usize, high: &mut [u8], low: &mut [u8]) -> Option<()> {
    for ((s, a), b) in scan
        .chunks_exact(row)
        .zip(high.chunks_exact_mut(row / 2 + 1))
        .zip(low.chunks_exact_mut(row / 2))
    {
        if s[0] > 4 {
            return None;
        }
        a[0] = s[0];
        for ((x, y), pair) in a[1..].iter_mut().zip(b).zip(s[1..].chunks_exact(2)) {
            *x = pair[0];
            *y = pair[1];
        }
    }
    Some(())
}

fn encode(f: &[u8], replay: Replay<'_>, gradient: bool) -> Option<Vec<u8>> {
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
    let mut high = vec![0; low_len + h];
    let mut low = vec![0; low_len];
    let (cache, digest) = match replay {
        Replay::CompareIdat => {
            let scan = exact_inflate(&z, row * h)?;
            zlib_run(&scan, PARAMS, &[], Some(&z))?;
            split_rows(&scan, row, &mut high, &mut low)?;
            (None, Sha256::digest(f).into())
        }
        Replay::VerifyFrame(cache, digest) => {
            // The streaming writer will verify the complete serialized frame.
            // Inflate just a few rows at a time instead of holding a third plane.
            let rows = (128 * 1024 / row).clamp(1, h);
            let mut buf = vec![0; rows * row];
            let mut decoder = ZlibDecoder::new(z.as_slice());
            for (a, b) in high
                .chunks_mut(rows * (row / 2 + 1))
                .zip(low.chunks_mut(rows * (row / 2)))
            {
                let scan = &mut buf[..a.len() + b.len()];
                decoder.read_exact(scan).ok()?;
                split_rows(scan, row, a, b)?;
            }
            if decoder.read(&mut [0]).ok()? != 0 || decoder.total_in() != z.len() as u64 {
                return None;
            }
            (Some(cache), digest)
        }
    };
    drop(z);
    let packed = compress_high(&high, cache)?;
    let compact = if gradient {
        gradient::compact(row / 2, &high, &mut low, &lengths, lengths.len() + packed.len())
    } else {
        None
    };
    drop(high);
    let size = 33 + 32 + compact.as_ref().map_or(4 + lengths.len() + packed.len(), Vec::len) + low.len();
    if size + 64 >= f.len() {
        return None;
    }
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(header);
    out.extend_from_slice(&digest);
    if let Some(side) = compact {
        out.extend_from_slice(&side);
    } else {
        out.extend_from_slice(&((lengths.len() / 4) as u32).to_be_bytes());
        out.extend_from_slice(&lengths);
        out.extend_from_slice(&packed);
    }
    out.extend_from_slice(&low);
    Some(out)
}

// Charge the frame separately in the stream reader. During reconstruction
// the live buffers are scan + high, scan + IDAT, or IDAT + complete PNG.
pub(crate) fn replay_memory(input: &[u8], expected: u64) -> Option<u64> {
    let (row, h) = shape(input.get(..33)?)?;
    if expected > LIMIT as u64 {
        return None;
    }
    let scan = (row * h) as u64;
    let high = ((row / 2 + 1) * h) as u64;
    Some((scan + high.max(expected)).max(2 * expected) + (4 << 20))
}

pub(crate) fn is_gradient(input: &[u8]) -> bool {
    matches!(input.get(65..69), Some(b"GRAD" | b"GROW"))
}

/// Speculative only. The streaming writer must replay the serialized candidate
/// and retry the explicit table if even one IDAT boundary differs.
pub(crate) fn try_row_layout(packed: &mut Vec<u8>, original: &[u8]) -> bool {
    if packed.get(65..69) != Some(b"GRAD") || original.get(33..37) != Some(&2u32.to_be_bytes()) {
        return false;
    }
    let mut table = &packed[69..];
    let (Some((row, h)), Some(count), Some(n)) = (shape(&packed[..33]), word(&mut table), word(&mut table)) else {
        return false;
    };
    // Huffman-only at memLevel 9 emits a block after 32767 literals.
    // A separate two-byte zlib header and final flush are typical, not proof.
    if row >= 32767 || count != 2 + row * h / 32767 || n > table.len() {
        return false;
    }
    packed[65..69].copy_from_slice(&gradient::ROW_MARK.to_be_bytes());
    packed.drain(69..77 + n);
    true
}

pub(crate) fn unpack(mut input: &[u8], expected: u64) -> Option<Vec<u8>> {
    let header = take(&mut input, 33)?;
    let (row, h) = shape(header)?;
    let digest = take(&mut input, 32)?;
    let tag = word(&mut input)?;
    if expected > LIMIT as u64 {
        return None;
    }
    if tag == gradient::ROW_MARK as usize {
        let scan = gradient::restore_scan(input, row, h)?;
        return gradient::row_png(header, digest, &scan, row, expected as usize);
    }
    if tag == gradient::MARK as usize {
        let (lengths, scan) = gradient::expand(input, row, h)?;
        return finish_png(header, digest, &lengths, scan, expected);
    }
    if !(1..=MAX_PARTS).contains(&tag) {
        return None;
    }
    let lengths = take(&mut input, 4 * tag)?;
    finish_png(header, digest, lengths, standard_scan(input, row, h)?, expected)
}

fn standard_scan(mut input: &[u8], row: usize, h: usize) -> Option<Vec<u8>> {
    let low_len = row / 2 * h;
    let hi_len = input.len().checked_sub(low_len)?;
    let hi = take(&mut input, hi_len)?;
    let high = exact_inflate(hi, low_len + h)?;
    let mut scan = vec![0; row * h];
    for ((s, a), b) in scan
        .chunks_exact_mut(row)
        .zip(high.chunks_exact(row / 2 + 1))
        .zip(input.chunks_exact(row / 2))
    {
        if a[0] > 4 {
            return None;
        }
        s[0] = a[0];
        for ((pair, &x), &y) in s[1..].chunks_exact_mut(2).zip(&a[1..]).zip(b) {
            pair[0] = x;
            pair[1] = y;
        }
    }
    Some(scan)
}

fn finish_png(
    header: &[u8], digest: &[u8], mut lengths: &[u8], scan: Vec<u8>, expected: u64,
) -> Option<Vec<u8>> {
    let count = lengths.len() / 4;
    let z_len = (expected as usize).checked_sub(33 + 12 * count + END.len())?;
    let mut z = Vec::with_capacity(z_len);
    super::zlib_chunks(&scan, PARAMS, &[], |bytes| {
        if bytes.len() > z_len - z.len() {
            return false;
        }
        z.extend_from_slice(bytes);
        true
    })?;
    drop(scan);
    if z.len() != z_len {
        return None;
    }
    let mut stream = z.as_slice();
    let mut out = Vec::with_capacity(expected as usize);
    out.extend_from_slice(header);
    while !lengths.is_empty() {
        let n = word(&mut lengths)?;
        append_idat(&mut out, take(&mut stream, n)?);
    }
    out.extend_from_slice(END);
    if !stream.is_empty() || &Sha256::digest(&out)[..] != digest {
        return None;
    }
    Some(out)
}

fn append_idat(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(bytes);
    out.extend_from_slice(&crc32fast::hash(&out[start..]).to_be_bytes());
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
        make_png(31, PARAMS)
    }
    fn make_png(mut seed: u32, params: [u8; 4]) -> Vec<u8> {
        let mut f = PREFIX[..8].to_vec();
        let mut hdr = vec![];
        hdr.extend_from_slice(&97u32.to_be_bytes());
        hdr.extend_from_slice(&51u32.to_be_bytes());
        hdr.extend_from_slice(&[16, 6, 0, 0, 0]);
        chunk(&mut f, b"IHDR", &hdr);
        let mut src = Vec::new();
        for y in 0..51 {
            src.push(y % 5);
            for _ in 0..97 * 4 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                src.extend_from_slice(&[y / 31, (seed >> 24) as u8]);
            }
        }
        let z = zlib_run(&src, params, &[], None).unwrap();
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
    fn streamed_planes_match_single_file_and_reject_wrong_replay() {
        let cache = HighCache::default();
        for seed in [31, 42, 99] {
            let f = make_png(seed, PARAMS);
            assert!(working_set(&f[..43], f.len() as u64).is_some());
            assert_eq!(
                trial(&f, Sha256::digest(&f).into(), &cache, false).unwrap(),
                pack(&f).unwrap()
            );
        }
        let other = make_png(17, [1, 8, 2, 15]);
        assert!(working_set(&other[..43], other.len() as u64).is_some());
        assert!(pack(&other).is_none());
        let body = trial(&other, Sha256::digest(&other).into(), &cache, false).unwrap();
        assert!(unpack(&body, other.len() as u64).is_none());
        assert!(working_set(&other[..41], other.len() as u64).is_none());
        assert!(working_set(&other, LIMIT as u64 + 1).is_none());
    }

    #[test]
    fn batch_planes_mixed_fallback_duplicates_and_resume() {
        use crate::container::{compress, decompress, Level};
        use crate::job::{Job, Speed};
        use std::fs;
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("source");
        let archive = root.path().join("batch.imgp");
        let partial = root.path().join("batch.imgp.partial");
        let restored = root.path().join("restored");
        fs::create_dir(&source).unwrap();
        let images = [
            ("a.txt", b"ordinary data".to_vec()),
            ("b.png", fixture()),
            ("c.png", make_png(42, PARAMS)),
            ("d.png", fixture()),
            ("e.png", make_png(17, [1, 8, 2, 15])),
            ("f.png", make_png(99, PARAMS)),
            ("g.png", include_bytes!("../../assets/icon.png").to_vec()),
        ];
        for (name, bytes) in &images {
            fs::write(source.join(name), bytes).unwrap();
        }
        let mut job = Job::new();
        job.speed = Speed::Balanced;
        job.memory_mib = 2048;
        for verify in [false, true] {
            let info = compress(&source, &archive, Level::Bytes, verify, 4, &job).unwrap();
            assert_eq!(info.files, images.len());
            let data = fs::read(&archive).unwrap();
            assert_eq!(data.windows(4).filter(|s| *s == b"P16Z").count(), 3);
            assert!(job
                .take_logs()
                .iter()
                .any(|line| line.contains("跨块复用 1 个文件")));
            fs::write(&partial, &data[..data.len() / 2]).unwrap();
            compress(&source, &archive, Level::Bytes, verify, 4, &job).unwrap();
            assert_eq!(fs::read(&archive).unwrap(), data);
            assert_eq!(
                decompress(&archive, &restored, &job).unwrap().files,
                images.len()
            );
            for (name, bytes) in &images {
                assert_eq!(&fs::read(restored.join(name)).unwrap(), bytes);
            }
        }
    }
    #[test]
    fn exact_fallback_modes_resume_and_guard_quality_targets() {
        use crate::container::{compress, compress_with_target, decompress, peek_level, Level};
        use crate::job::{Job, Speed};
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in");
        let out = dir.path().join("out");
        let arc = dir.path().join("result.imgp");
        let partial = dir.path().join("result.imgp.partial");
        fs::create_dir(&src).unwrap();
        let mut job = Job::new();
        job.speed = Speed::Balanced;
        job.memory_mib = 512;
        let originals = [fixture(), make_png(110, PARAMS), make_png(45, PARAMS)];
        for (i, raw) in originals.iter().enumerate() {
            fs::write(src.join(format!("{i}.png")), raw).unwrap();
        }
        let mut baseline = None;
        for level in [
            Level::Bytes,
            Level::Pixel,
            Level::Visual,
            Level::Lossy(1),
            Level::Lossy(99),
        ] {
            let info = compress(&src, &arc, level, true, 3, &job).unwrap();
            assert_eq!(info.coded, originals.len());
            assert_eq!(info.png.zlib, originals.len());
            assert_eq!(
                info.output_bytes,
                *baseline.get_or_insert(info.output_bytes)
            );
            assert_eq!(peek_level(&arc).unwrap(), level);
            let data = fs::read(&arc).unwrap();
            fs::write(&partial, &data[..data.len() / 2]).unwrap();
            compress(&src, &arc, level, true, 3, &job).unwrap();
            assert_eq!(fs::read(&arc).unwrap(), data);
            let result = decompress(&arc, &out, &job).unwrap();
            assert_eq!(result.level, level);
            assert_eq!(result.files, originals.len());
            for (i, raw) in originals.iter().enumerate() {
                assert_eq!(fs::read(out.join(format!("{i}.png"))).unwrap(), *raw);
            }
            let mut bad = data;
            let mid = bad.len() / 2;
            bad[mid] ^= 1;
            fs::write(&arc, bad).unwrap();
            assert!(decompress(&arc, &out, &job).is_err());
        }
        let mode = Level::Lossy(80);
        let info = compress_with_target(&src, &arc, mode, true, 2, Some(100), &job).unwrap();
        let before = fs::read(&arc).unwrap();
        assert_eq!(info.level, Level::Lossy(100));
        assert_eq!(info.output_bytes, before.len() as u64);
        assert_eq!(Some(info.output_bytes), baseline);
        job.target_bytes = Some(info.output_bytes - 1);
        let err = compress_with_target(&src, &arc, mode, true, 2, None, &job).unwrap_err();
        assert!(err.contains("16 位 PNG"));
        assert_eq!(fs::read(&arc).unwrap(), before);
        assert!(!partial.exists());
        job.target_bytes = Some(info.output_bytes);
        compress_with_target(&src, &arc, mode, true, 2, None, &job).unwrap();
        assert_eq!(fs::read(&arc).unwrap(), before);
    }

    #[test]
    fn deferred_conversion_reserves_future_png_and_preserves_raw_fallback() {
        use crate::container::{compress, decompress, Level};
        use crate::job::{Job, Speed};
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in");
        let out = dir.path().join("out");
        let arc = dir.path().join("batch.imgp");
        fs::create_dir(&src).unwrap();
        let mut job = Job::new();
        job.speed = Speed::Balanced;
        let original = fixture();
        let other = make_png(17, [1, 8, 2, 15]);
        fs::write(src.join("a.png"), &original).unwrap();
        image::RgbImage::from_pixel(16, 8, image::Rgb([12, 34, 56]))
            .save(src.join("b.bmp"))
            .unwrap();
        fs::write(src.join("b.png"), &original).unwrap();
        fs::write(src.join("b_1.png"), &other).unwrap();
        fs::write(src.join("c.txt"), b"testing").unwrap();
        for mode in [Level::Pixel, Level::Visual, Level::Lossy(80)] {
            let summary = compress(&src, &arc, mode, true, 2, &job).unwrap();
            assert_eq!(summary.png.zlib, 2);
            let result = decompress(&arc, &out, &job).unwrap();
            assert_eq!(result.files, 5);
            assert_eq!(fs::read(out.join("a.png")).unwrap(), original);
            assert_eq!(fs::read(out.join("b.png")).unwrap(), original);
            assert_eq!(fs::read(out.join("b_1.png")).unwrap(), other);
            assert_eq!(fs::read(out.join("c.txt")).unwrap(), b"testing");
            let converted = image::open(out.join("b_2.png")).unwrap().to_rgb8();
            assert_eq!(converted.dimensions(), (16, 8));
            if mode.quality().is_none() {
                assert!(converted.pixels().all(|p| p.0 == [12, 34, 56]));
            }
        }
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
