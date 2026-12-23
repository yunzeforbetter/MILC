//! Lossless cross-resolution prediction for B15D/F13R shards. The PNG joiner
//! still receives the full unmodified RGBA frame (including invisible colours).
use super::{decode_8bit, fs, Job, Path, RgbaImage};
use crate::pixcodec::scale::{indices, Filter, Kernel};
use sha2::{Digest, Sha256};

mod affine;
mod residual;
const TAG: &[u8; 4] = b"S16R";
const EXT: &[u8; 4] = b"S17R";
const MULTI_REGION_TAG: &[u8; 4] = b"S18R";
const MULTI: u8 = 9;
const AFFINE: u8 = 7;
const EXTENDED: u8 = 8;
pub(super) fn supports(d: &[u8]) -> bool {
    d.starts_with(TAG) || d.starts_with(EXT) || d.starts_with(MULTI_REGION_TAG)
}
const LIMIT: usize = 2 * 1024 * 1024;
const BAD: &str = "无效的跨分辨率引用或残差";
const BASE: u8 = 0;
const ANCHOR: u8 = 1;
const NEAREST: u8 = 2;
const INCREMENTAL: u8 = 3;
const LINEAR: u8 = 4;
const CUBIC: u8 = 5;
const LANCZOS: u8 = 6;

fn dims(img: &RgbaImage) -> (usize, usize) {
    (img.w as usize, img.h as usize)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn sample_image() -> RgbaImage {
        let mut img = RgbaImage {
            w: 53,
            h: 47,
            px: Vec::new(),
        };
        for i in 0..53 * 47 {
            img.px.extend_from_slice(&[
                i as u8,
                (i * 91) as u8,
                (i / 6) as u8,
                if i % 3 == 0 { 0 } else { (i * 17) as u8 },
            ]);
        }
        img
    }
    #[test]
    fn shared_residuals_are_exact_and_require_history() {
        let mut history = residual::History::default();
        let reference = RgbaImage {
            w: 32,
            h: 32,
            px: vec![250; 32 * 32 * 4],
        };
        let mut first = reference.clone();
        for (i, v) in first.px.iter_mut().enumerate() {
            *v = v.wrapping_add((i / 4) as u8);
        }
        let mut next = render(&first, 64, 64, NEAREST, &Job::new()).unwrap();
        let blank = RgbaImage {
            w: 64,
            h: 64,
            px: vec![250; 64 * 64 * 4],
        };
        let start = RgbaImage {
            w: 32,
            h: 32,
            px: vec![250; 32 * 32 * 4],
        };
        assert!(history.decode(blank.clone(), 2, &[]).is_err());
        history.remember(&start, &first);
        next.px[64] ^= 3;
        let (code, data) = history.choose(&blank, &next, 1024).unwrap();
        assert_eq!(code, 2);
        assert_eq!(
            history.decode(blank.clone(), code, &data).unwrap().px,
            next.px
        );
        history.clear();
        assert!(history.decode(blank.clone(), code, &data).is_err());
        assert!(history.decode(blank.clone(), 1, &[0xff]).is_err());
        assert!(history.decode(blank.clone(), 4, &[]).is_err());
        let dense = RgbaImage {
            w: 64,
            h: 64,
            px: vec![5; 64 * 64 * 4],
        };
        let (code, data) = history.choose(&blank, &dense, 1024).unwrap();
        assert_eq!(code, 1);
        assert_eq!(history.decode(blank, code, &data).unwrap().px, dense.px);
    }
    #[test]
    fn affine_archive_preserves_hidden_colors_and_rejects_invalid_maps() {
        use super::super::{compress, decompress, Level, Speed};
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("input");
        fs::create_dir(&root).unwrap();
        let mut job = Job::new();
        job.speed = Speed::Balanced;
        let mut src = sample_image();
        for p in src.px.chunks_exact_mut(4) {
            p[3] = 255;
        }
        let mut dst = src.clone();
        for y in 7..33 {
            for x in 8..40 {
                let i = (53 * y + x) * 4;
                dst.px[i..i + 4].copy_from_slice(&src.px[i + 4..i + 8]);
            }
        }
        dst.px[(53 * 12 + 12) * 4..(53 * 12 + 13) * 4].copy_from_slice(&[42, 18, 7, 0]);
        let a = crate::imageio::encode_png(&src).unwrap();
        let b = crate::imageio::encode_png(&dst).unwrap();
        fs::write(root.join("a.png"), &a).unwrap();
        fs::write(root.join("b.png"), &b).unwrap();
        let arc = tmp.path().join("test.imgp");
        compress(&root, &arc, Level::Bytes, true, 2, &job).unwrap();
        assert!(fs::read(&arc).unwrap().windows(4).any(|s| s == EXT));
        let out = tmp.path().join("restored");
        decompress(&arc, &out, &job).unwrap();
        assert_eq!(fs::read(out.join("a.png")).unwrap(), a);
        assert_eq!(fs::read(out.join("b.png")).unwrap(), b);
        assert!(affine::Map::read(&mut &[0u8; 32][..]).is_err());
        assert!(affine::Map::read(&mut &[3u8; 33][..]).is_err());
        assert!(affine::Map::default().draw(&src, &job).is_err());
        job.cancel();
        assert!(affine::fit(&src, &dst, &job).is_err());
    }
    #[test]
    fn exact_and_edited_odd_dimensions() {
        let job = Job::new();
        let src = sample_image();
        for mode in NEAREST..=LANCZOS {
            let mut dst = render(&src, 33, 29, mode, &job).unwrap();
            for edited in [false, true] {
                if edited {
                    dst.px[..4].copy_from_slice(&[21, 99, 37, 0]);
                    *dst.px.last_mut().unwrap() ^= 1;
                }
                let mut writer = Writer::default();
                let file = [123u8; 2048];
                assert!(!writer
                    .add(
                        Link {
                            parent: Some(0),
                            mode: ANCHOR,
                            ..Link::default()
                        },
                        &src,
                        &file,
                        &job
                    )
                    .unwrap());
                assert!(writer
                    .add(
                        Link {
                            parent: Some(0),
                            mode,
                            ..Link::default()
                        },
                        &dst,
                        &file,
                        &job
                    )
                    .unwrap());
                let data = writer.finish(super::super::balanced::TAG.to_vec(), &job);
                let (mut reader, _) = Reader::split(&data).unwrap();
                reader.next(src.w, src.h, &job, || Ok(src.clone())).unwrap();
                let actual = reader.next(dst.w, dst.h, &job, || panic!()).unwrap();
                assert_eq!(actual.px, dst.px);
                reader.check_file(&file).unwrap();
                reader.finish().unwrap();
            }
        }
    }
    #[test]
    fn reject_malformed_refs_and_hashes() {
        let job = Job::new();
        for s in [
            &b"S16R"[..],
            b"S16R\x00\x00\x00\x00B15D",
            b"S16R\xff\xff\xff\xff",
        ] {
            assert!(Reader::split(s).is_err());
        }
        let (mut r, _) = Reader::split(b"S16R\x01\x00\x00\x00\x02B15D").unwrap();
        assert!(r.next(32, 32, &job, || panic!()).is_err());
        let expected = Sha256::digest(b"PNG metadata");
        let mut r = Reader {
            commands: None,
            anchor: None,
            expected: Some(&expected),
            history: Default::default(),
            extended: true,
            multi_region: true,
        };
        assert!(r.check_file(b"PNG").is_err());
        assert!(restore(&mut [0; 4], &[4, 0]).is_err());
        assert!(restore(&mut [0; 4], &[0, 2, 0]).is_err());
        assert!(restore(&mut [0; 4], &[128; 6]).is_err());
    }
    #[test]
    fn cancellation_limits_and_sparse_fallback() {
        let src = sample_image();
        let job = Job::new();
        assert!(render(&src, u32::MAX as usize, 0, CUBIC, &job).is_err());
        assert!(render(&src, 33, 29, 0, &job).is_err());
        assert!(patch(&[0; 64], &[1; 64], 16).is_none());
        job.cancel();
        assert!(render(&src, 33, 29, NEAREST, &job).is_err());
    }
    #[test]
    fn anchor_last_roundtrip_with_metadata() {
        use super::super::{compress, decompress, Level, Speed};
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("src");
        fs::create_dir(&root).unwrap();
        let mut job = Job::new();
        job.speed = Speed::Balanced;
        let src = sample_image();
        let mut small = render(&src, 33, 29, CUBIC, &job).unwrap();
        small.px[0] ^= 1;
        let bytes = crate::imageio::encode_png(&small).unwrap();
        let mut tagged = bytes[..33].to_vec();
        let chunk = b"tEXtLabel\0preserve";
        tagged.extend_from_slice(&((chunk.len() - 4) as u32).to_be_bytes());
        tagged.extend_from_slice(chunk);
        tagged.extend_from_slice(&crc32fast::hash(chunk).to_be_bytes());
        tagged.extend_from_slice(&bytes[33..]);
        fs::write(root.join("a.png"), &tagged).unwrap();
        fs::write(
            root.join("z.png"),
            crate::imageio::encode_png(&src).unwrap(),
        )
        .unwrap();
        let arc = dir.path().join("file.imgp");
        compress(&root, &arc, Level::Bytes, true, 4, &job).unwrap();
        assert!(fs::read(&arc).unwrap().windows(4).any(|w| w == TAG));
        let out = dir.path().join("out");
        decompress(&arc, &out, &job).unwrap();
        for name in ["a.png", "z.png"] {
            assert_eq!(
                fs::read(root.join(name)).unwrap(),
                fs::read(out.join(name)).unwrap()
            );
        }
    }
}
fn allowed((w, h): (usize, usize)) -> bool {
    (16..=8192).contains(&w) && (16..=8192).contains(&h) && w * h <= LIMIT
}
fn eligible(a: (usize, usize), b: (usize, usize)) -> bool {
    if a == b || !allowed(a) || !allowed(b) {
        return false;
    }
    let (x, y) = (a.0 * b.1, a.1 * b.0);
    x.abs_diff(y) <= x.max(y) / 16
        && a.0.max(b.0) <= 8 * a.0.min(b.0)
        && a.1.max(b.1) <= 8 * a.1.min(b.1)
}
fn pixel(img: &RgbaImage, x: usize, y: usize) -> [u8; 4] {
    let i = (y * img.w as usize + x) * 4;
    img.px[i..i + 4].try_into().unwrap()
}
fn premul(mut p: [u8; 4]) -> [u8; 4] {
    let a = u32::from(p[3]);
    for c in &mut p[..3] {
        *c = ((u32::from(*c) * a + 127) / 255) as u8;
    }
    p
}
fn straight(mut p: [u8; 4]) -> [u8; 4] {
    let a = u32::from(p[3]);
    if a > 0 && a < 255 {
        for c in &mut p[..3] {
            *c = (u32::from(*c) * 255 / a).min(255) as u8;
        }
    }
    p
}

fn sample(n: usize) -> Vec<usize> {
    let step = n.div_ceil(15);
    (step / 2..n).step_by(step).collect()
}

// Sparse trials use exactly the same taps and rounding as full reconstruction.
fn score(src: &RgbaImage, dst: &RgbaImage, job: &Job) -> Result<(usize, u8), String> {
    let (w, h) = dims(dst);
    let (sw, sh) = dims(src);
    let (xs, ys) = (sample(w), sample(h));
    let mut best = (usize::MAX, 0);
    for mode in [NEAREST, INCREMENTAL, LINEAR, CUBIC, LANCZOS] {
        job.check()?;
        let mut error = 0;
        let mut measure = |x, y, p: [u8; 4]| {
            for (a, b) in pixel(dst, x, y).into_iter().zip(p) {
                error += usize::from(a.abs_diff(b).min(16));
            }
        };
        if mode <= INCREMENTAL {
            let f = if mode == NEAREST {
                Filter::Nearest
            } else {
                Filter::Incremental
            };
            let xx = indices(sw, w, f);
            let yy = indices(sh, h, f);
            for &y in &ys {
                for &x in &xs {
                    measure(x, y, pixel(src, xx[x], yy[y]));
                }
            }
        } else {
            let taps: Vec<_> = xs
                .iter()
                .map(|&x| Kernel::window(x, sw, w, mode - 3))
                .collect();
            for &y in &ys {
                let ky = Kernel::window(y, sh, h, mode - 3);
                for (&x, kx) in xs.iter().zip(&taps) {
                    measure(
                        x,
                        y,
                        straight(ky.apply(|r| kx.apply(|c| premul(pixel(src, c, r))))),
                    );
                }
            }
        }
        best = best.min((error * 256 / (xs.len() * ys.len()), mode));
        if best.0 == 0 && mode != NEAREST {
            break;
        }
    }
    Ok(best)
}

fn render(src: &RgbaImage, w: usize, h: usize, mode: u8, job: &Job) -> Result<RgbaImage, String> {
    let (sw, sh) = dims(src);
    if !eligible((sw, sh), (w, h)) || !(NEAREST..=LANCZOS).contains(&mode) {
        return Err(BAD.into());
    }
    let mut px = Vec::with_capacity(w * h * 4);
    if mode <= INCREMENTAL {
        let f = if mode == NEAREST {
            Filter::Nearest
        } else {
            Filter::Incremental
        };
        let xx = indices(sw, w, f);
        for y in indices(sh, h, f) {
            job.check()?;
            for &x in &xx {
                px.extend_from_slice(&pixel(src, x, y));
            }
        }
    } else {
        let horizontal: Vec<_> = (0..w).map(|x| Kernel::window(x, sw, w, mode - 3)).collect();
        let mut rows = Vec::with_capacity(sh * w);
        for y in 0..sh {
            job.check()?;
            for k in &horizontal {
                rows.push(k.apply(|x| premul(pixel(src, x, y))));
            }
        }
        for y in 0..h {
            job.check()?;
            let k = Kernel::window(y, sh, h, mode - 3);
            for x in 0..w {
                px.extend_from_slice(&straight(k.apply(|r| rows[r * w + x])));
            }
        }
    }
    Ok(RgbaImage {
        w: w as u32,
        h: h as u32,
        px,
    })
}

// Small premultiplied thumbnails are an encoder-only shortlist, never evidence
// of equality. Each candidate is tested in both directions.
fn thumb(img: &RgbaImage) -> [u8; 256] {
    let (w, h) = dims(img);
    let mut sum = [[0u32; 4]; 64];
    let mut count = [0u32; 64];
    for y in (0..h).step_by((h / 64).max(1)) {
        for x in (0..w).step_by((w / 64).max(1)) {
            let id = y * 8 / h * 8 + x * 8 / w;
            let p = premul(pixel(img, x, y));
            for i in 0..4 {
                sum[id][i] += p[i] as u32;
            }
            count[id] += 1;
        }
    }
    std::array::from_fn(|i| (sum[i / 4][i % 4] / count[i / 4].max(1)) as u8)
}

#[derive(Default, Clone, Copy)]
pub(super) struct Link {
    pub(super) parent: Option<usize>,
    mode: u8,
    map: affine::Maps,
}
struct Probe {
    index: usize,
    img: RgbaImage,
    thumbnail: [u8; 256],
    file_len: usize,
}
fn link_batch(batch: &[Probe], links: &mut [Link], job: &Job) -> Result<(), String> {
    let mut edges = vec![vec![]; batch.len()];
    for (i, target) in batch.iter().enumerate() {
        job.check()?;
        let mut close = Vec::new();
        let mut same = Vec::new();
        for (j, source) in batch.iter().enumerate() {
            let size = dims(&source.img);
            if size == dims(&target.img) && i != j && size.0.min(size.1) >= 32 {
                let mut diff = 0usize;
                let mut mean = [0i32; 4];
                for (k, (&a, &b)) in target.thumbnail.iter().zip(&source.thumbnail).enumerate() {
                    diff += usize::from(a.abs_diff(b));
                    mean[k % 4] += i32::from(a) - i32::from(b);
                }
                // Permit coverage changes, but reject unrelated colours even
                // when two images have similarly transparent backgrounds.
                let alpha = mean[3].abs();
                if diff < 256 * 48
                    && alpha <= 64 * 20
                    && mean[..3]
                        .iter()
                        .all(|x| x.abs() <= 64 * 5 + alpha && (x - mean[3]).abs() <= 64 * 5 + alpha)
                {
                    same.push((diff, j));
                }
            }
            if !eligible(size, dims(&target.img)) {
                continue;
            }
            let d: usize = target
                .thumbnail
                .iter()
                .zip(&source.thumbnail)
                .map(|(a, b)| a.abs_diff(*b) as usize)
                .sum();
            if d <= 256 * 10 {
                close.push((d, j));
            }
        }
        same.sort_unstable();
        for &(_, j) in same.iter().take(3) {
            let src = &batch[j].img;
            let mut best = None;
            let single =
                affine::fit(src, &target.img, job)?.map(|(err, m)| (err, affine::Maps::one(m)));
            for count in 1..=2 {
                let found = if count == 1 {
                    single
                } else {
                    affine::regions(src, &target.img, job)?
                };
                let Some((error, map)) = found else { continue };
                let extra = map.n.saturating_sub(1) * 33 + usize::from(map.n > 1);
                let Some(limit) =
                    patch_limit(target.file_len, &target.img, AFFINE).checked_sub(extra)
                else {
                    continue;
                };
                let frame = map.draw(src, job)?;
                if let Some((_, patch)) =
                    residual::History::default().choose(&frame, &target.img, limit)
                {
                    let cost = extra + patch.len();
                    if best.is_none_or(|(n, _, _)| cost < n) {
                        best = Some((cost, error, map));
                    }
                    if cost <= 34 {
                        break;
                    }
                }
            }
            if let Some((cost, error, map)) = best {
                edges[j].push((i, error + cost * 256 / target.file_len.max(1), AFFINE, map));
            }
        }
        close.sort_unstable();
        for &(_, j) in close.iter().take(12) {
            let (error, mode) = score(&batch[j].img, &target.img, job)?;
            if error <= 1152 {
                edges[j].push((i, error, mode, affine::Maps::default()));
            }
        }
    }
    // Choose stars, never chains. A decoder only needs one active anchor per shard.
    loop {
        let mut best = None;
        for (j, targets) in edges.iter().enumerate() {
            if links[batch[j].index].parent.is_some() {
                continue;
            }
            let mut gain = 0u64;
            for &(i, error, _, _) in targets {
                if links[batch[i].index].parent.is_none() {
                    gain += batch[i].img.px.len() as u64 * 256 / (error + 16) as u64;
                }
            }
            if gain > 0 && best.is_none_or(|(g, _)| gain > g) {
                best = Some((gain, j));
            }
        }
        let Some((_, j)) = best else {
            break;
        };
        let parent = Some(batch[j].index);
        links[batch[j].index] = Link {
            parent,
            mode: ANCHOR,
            ..Link::default()
        };
        for &(i, _, mode, map) in &edges[j] {
            let dst = &mut links[batch[i].index];
            if dst.parent.is_none() {
                *dst = Link { parent, mode, map };
            }
        }
    }
    Ok(())
}

// Bound both the number of comparisons and the memory retained by the prepass.
pub(super) fn plan(
    root: &Path,
    names: &[String],
    dims: &[Option<(u32, u32)>],
    job: &Job,
) -> Result<Vec<Link>, String> {
    let mut links = vec![Link::default(); names.len()];
    let sizes: Vec<_> = dims
        .iter()
        .map(|d| d.map_or((0, 0), |(w, h)| (w as usize, h as usize)))
        .collect();
    let mut unique: Vec<_> = sizes.iter().copied().filter(|&d| allowed(d)).collect();
    unique.sort_unstable();
    unique.dedup();
    if names.len() < 2 || unique.is_empty() {
        return Ok(links);
    }
    let mut probes = Vec::new();
    let mut bytes = 0;
    for (i, &size) in sizes.iter().enumerate() {
        if !allowed(size) || (size.0.min(size.1) < 32 && !unique.iter().any(|&s| eligible(size, s)))
        {
            continue;
        }
        job.check()?;
        if probes.len() >= 128 || bytes + size.0 * size.1 * 4 > 32 << 20 {
            link_batch(&probes, &mut links, job)?;
            probes.clear();
            bytes = 0;
        }
        let path = root.join(&names[i]);
        // Indexed PNG is represented by palette indices inside the byte codec.
        // Only direct-colour files have the same samples here and in the splitter.
        let mut head = [0; 26];
        use std::io::Read;
        if fs::File::open(&path)
            .and_then(|mut f| f.read_exact(&mut head))
            .is_err()
            || head[..8] != *b"\x89PNG\r\n\x1a\n"
            || head[24] != 8
            || !matches!(head[25], 2 | 6)
        {
            continue;
        }
        let raw = fs::read(&path).map_err(|e| e.to_string())?;
        if let Some(img) = decode_8bit(&raw, image::ImageFormat::Png) {
            if self::dims(&img) != size {
                continue;
            }
            bytes += img.px.len();
            probes.push(Probe {
                index: i,
                thumbnail: thumb(&img),
                file_len: raw.len(),
                img,
            });
        }
    }
    link_batch(&probes, &mut links, job)?;
    Ok(links)
}

pub(super) fn ordering(links: &[Link]) -> Vec<usize> {
    let mut order: Vec<_> = (0..links.len()).collect();
    order.sort_by_key(|&i| {
        let root = links[i].parent.unwrap_or(i);
        (root, i != root)
    });
    order
}

fn varint(mut v: usize, out: &mut Vec<u8>) {
    while v >= 128 {
        out.push(v as u8 | 128);
        v >>= 7;
    }
    out.push(v as u8);
}
fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    let (a, b) = bytes.split_at_checked(n).ok_or(BAD)?;
    *bytes = b;
    Ok(a)
}
fn number(bytes: &mut &[u8]) -> Result<usize, String> {
    let mut v = 0;
    for shift in [0, 7, 14, 21] {
        let b = take(bytes, 1)?[0];
        v |= usize::from(b & 127) << shift;
        if b < 128 {
            return Ok(v);
        }
    }
    Err(BAD.into())
}

// Sorted byte positions with exact replacements. A zero-length patch means
// the prediction was byte-identical. Never discard nonzero differences.
fn patch(prediction: &[u8], target: &[u8], limit: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, (&a, &b)) in prediction.iter().zip(target).enumerate() {
        if a != b {
            varint(i - start, &mut out);
            out.push(b);
            start = i + 1;
            if out.len() > limit {
                return None;
            }
        }
    }
    Some(out)
}
fn restore(bytes: &mut [u8], mut patch: &[u8]) -> Result<(), String> {
    let mut pos = 0usize;
    while !patch.is_empty() {
        pos = pos.checked_add(number(&mut patch)?).ok_or(BAD)?;
        *bytes.get_mut(pos).ok_or(BAD)? = take(&mut patch, 1)?[0];
        pos += 1;
    }
    Ok(())
}

fn patch_limit(len: usize, img: &RgbaImage, mode: u8) -> usize {
    (len / 3)
        .min(img.px.len() / 12)
        .saturating_sub(if mode == AFFINE { 72 } else { 40 })
}

#[derive(Default)]
pub(super) struct Writer {
    anchor: Option<(usize, RgbaImage)>,
    commands: Vec<u8>,
    hits: usize,
    exact: usize,
    affine: usize,
    packed: usize,
    shared: usize,
    multi: usize,
    older: usize,
    history: residual::History,
}
impl Writer {
    pub(super) fn add(
        &mut self,
        link: Link,
        img: &RgbaImage,
        file: &[u8],
        job: &Job,
    ) -> Result<bool, String> {
        if let Some(parent) = link.parent {
            if link.mode == ANCHOR {
                self.history.clear();
                self.anchor = Some((parent, img.clone()));
                self.commands.push(ANCHOR);
                return Ok(false);
            }
            if let Some((_, src)) = self.anchor.as_ref().filter(|(id, _)| *id == parent) {
                let (w, h) = dims(img);
                if eligible(dims(src), (w, h)) || (link.mode == AFFINE && dims(src) == (w, h)) {
                    let limit = patch_limit(file.len(), img, link.mode).saturating_sub(
                        link.map.n.saturating_sub(1) * 33 + usize::from(link.map.n > 1),
                    );
                    let mut best = None;
                    let other = if link.mode <= INCREMENTAL {
                        Some(5 - link.mode)
                    } else {
                        None
                    };
                    for mode in std::iter::once(link.mode).chain(other) {
                        let pred = if mode == AFFINE {
                            link.map.draw(src, job)?
                        } else {
                            render(src, w, h, mode, job)?
                        };
                        if let Some((code, delta)) = self.history.choose(&pred, img, limit) {
                            if best.as_ref().is_none_or(
                                |(_, _, p, _): &(u8, u8, Vec<u8>, RgbaImage)| p.len() > delta.len(),
                            ) {
                                let done = delta.is_empty();
                                best = Some((mode, code, delta, pred));
                                if done {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((mode, code, delta, pred)) = best {
                        self.history.remember(&pred, img);
                        if mode == AFFINE || code != 0 {
                            let filter = if link.map.n > 1 {
                                self.multi += 1;
                                MULTI
                            } else {
                                mode
                            };
                            self.commands.extend_from_slice(&[EXTENDED, filter, code]);
                            if mode == AFFINE {
                                link.map.put(&mut self.commands);
                                self.affine += 1;
                            }
                            self.packed += usize::from(code & 1 != 0);
                            self.shared += usize::from(code >= 2);
                            self.older += usize::from(code >= 4);
                        } else {
                            self.commands.push(mode);
                        }
                        varint(delta.len(), &mut self.commands);
                        self.commands.extend_from_slice(&delta);
                        self.commands.extend_from_slice(&Sha256::digest(file));
                        self.hits += 1;
                        self.exact += usize::from(delta.is_empty() && code == 0);
                        return Ok(true);
                    }
                }
            }
        }
        self.commands.push(BASE);
        Ok(false)
    }
    pub(super) fn finish(self, base: Vec<u8>, job: &Job) -> Vec<u8> {
        if self.hits == 0 {
            return base;
        }
        job.log(format!(
            "模板匹配 {} 张，完全命中 {} 张，指令和修正 {} B",
            self.hits,
            self.exact,
            self.commands.len()
        ));
        let extended = self.affine + self.packed + self.shared > 0;
        if extended {
            job.log(format!(
                "仿射 {} 张，压缩差分 {} 张，复用差分 {} 张",
                self.affine, self.packed, self.shared
            ));
        }
        let mut out = if self.multi + self.older > 0 {
            job.log(format!(
                "多区域 {} 张，历史差分 {} 张",
                self.multi, self.older
            ));
            MULTI_REGION_TAG
        } else if extended {
            EXT
        } else {
            TAG
        }
        .to_vec();
        out.extend_from_slice(&(self.commands.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.commands);
        out.extend_from_slice(&base);
        out
    }
}

pub(super) struct Reader<'a> {
    commands: Option<&'a [u8]>,
    expected: Option<&'a [u8]>,
    anchor: Option<RgbaImage>,
    extended: bool,
    multi_region: bool,
    history: residual::History,
}
impl<'a> Reader<'a> {
    pub(super) fn split(mut bytes: &'a [u8]) -> Result<(Self, &'a [u8]), String> {
        let multi_region = bytes.starts_with(MULTI_REGION_TAG);
        let extended = bytes.starts_with(EXT) || multi_region;
        let commands = if supports(bytes) {
            bytes = &bytes[4..];
            let n = u32::from_le_bytes(take(&mut bytes, 4)?.try_into().unwrap()) as usize;
            let cmd = take(&mut bytes, n)?;
            if cmd.is_empty()
                || !(bytes.starts_with(super::fast::TAG) || super::balanced::supports(bytes)
                    || super::bases::supports(bytes))
            {
                return Err(BAD.into());
            }
            Some(cmd)
        } else {
            None
        };
        Ok((
            Self {
                extended,
                multi_region,
                history: Default::default(),
                expected: None,
                commands,
                anchor: None,
            },
            bytes,
        ))
    }
    pub(super) fn next(
        &mut self,
        w: u32,
        h: u32,
        job: &Job,
        base: impl FnOnce() -> Result<RgbaImage, String>,
    ) -> Result<RgbaImage, String> {
        if self.expected.is_some() {
            return Err(BAD.into());
        }
        let Some(cmd) = self.commands.as_mut() else {
            return base();
        };
        let mode = take(cmd, 1)?[0];
        match mode {
            BASE => base(),
            ANCHOR => {
                if !allowed((w as usize, h as usize)) {
                    return Err(BAD.into());
                }
                let img = base()?;
                self.history.clear();
                self.anchor = Some(img.clone());
                Ok(img)
            }
            NEAREST..=LANCZOS | EXTENDED => {
                let src = self.anchor.as_ref().ok_or(BAD)?;
                let (filter, code) = if mode == EXTENDED {
                    if !self.extended {
                        return Err(BAD.into());
                    }
                    let pair = take(cmd, 2)?;
                    (pair[0], pair[1])
                } else {
                    (mode, 0)
                };
                if (!self.multi_region && (code > 3 || filter == MULTI))
                    || code as usize / 2 > residual::DEPTH
                {
                    return Err(BAD.into());
                }
                let map = if filter == AFFINE || filter == MULTI {
                    if (src.w, src.h) != (w, h) {
                        return Err(BAD.into());
                    }
                    Some(affine::Maps::read(cmd, filter == MULTI)?)
                } else {
                    None
                };
                let n = number(cmd)?;
                let delta = take(cmd, n)?;
                self.expected = Some(take(cmd, 32)?);
                let mut pred = if let Some(map) = map {
                    map.draw(src, job)?
                } else {
                    render(src, w as usize, h as usize, filter, job)?
                };
                if self.extended {
                    return self.history.decode(pred, code, delta);
                }
                if n > pred.px.len() / 12 {
                    return Err(BAD.into());
                }
                restore(&mut pred.px, delta)?;
                Ok(pred)
            }
            _ => Err(BAD.into()),
        }
    }
    pub(super) fn check_file(&mut self, file: &[u8]) -> Result<(), String> {
        if let Some(expected) = self.expected.take() {
            if &Sha256::digest(file)[..] != expected {
                return Err("重采样文件 SHA-256 校验失败".into());
            }
        }
        Ok(())
    }
    pub(super) fn finish(self) -> Result<(), String> {
        if self.expected.is_some() || self.commands.is_some_and(|s| !s.is_empty()) {
            return Err(BAD.into());
        }
        Ok(())
    }
}
