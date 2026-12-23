// SPDX-License-Identifier: Apache-2.0
//! Block-local references to decoded opacity textures and coded colour frames.
//! Feature ordering is encoder-only. No approximate match replaces a pixel.
use super::{lossy, pack_shards, Cursor, Entry, Job, RgbaImage};
use std::collections::HashMap;
use std::io::{Read, Write};
pub(super) mod compact;
mod contours;
mod masks;
mod refine;
mod rgb;
pub(super) use refine::{refine, source};

const BAD: &str = "共享纹理字典或引用无效";
const MAX: usize = 4096;
const SAMPLES: usize = 32 << 20;
const NONE: u32 = u32::MAX;
type Feature = [i16; 64];

fn features(img: &RgbaImage) -> Feature {
    // Four statistics per cell. The visible contrast is relative to mid-grey.
    let w = img.w as usize;
    let mut sum = [[0i64; 5]; 16];
    let values = |i: usize| {
        let p = &img.px[i * 4..];
        let a = i64::from(p[3]);
        let y = (77 * i64::from(p[0]) + 150 * i64::from(p[1]) + 29 * i64::from(p[2])) / 256;
        (a, (y - 128) * a / 255)
    };
    for i in 0..img.px.len() / 4 {
        let (x, y) = (i % w, i / w);
        let (a, l) = values(i);
        let s = &mut sum[(4 * y / img.h as usize) * 4 + 4 * x / w];
        s[0] += a;
        s[1] += l;
        for j in [
            i.saturating_sub(usize::from(x > 0)),
            i.saturating_sub(w * usize::from(y > 0)),
        ] {
            let (b, m) = values(j);
            s[2] += (a - b).abs();
            s[3] += (l - m).abs();
        }
        s[4] += 1;
    }
    std::array::from_fn(|i| {
        let s = sum[i / 4];
        (s[i % 4] * [3, 1, 5, 1][i % 4] / s[4].max(1)) as i16
    })
}

struct Plane {
    size: (u32, u32),
    samples: Vec<u8>,
    feature: Feature,
}

// Bound the nearest-neighbour search even for a block of thousands of sprites.
// Equal distances resolve by first occurrence, independently of hash seeds.
fn order(planes: &[Plane]) -> Vec<usize> {
    let mut ids = (0..planes.len()).collect::<Vec<_>>();
    ids.sort_by_key(|&i| planes[i].size);
    for group in ids.chunk_by_mut(|&a, &b| planes[a].size == planes[b].size) {
        for window in group.chunks_mut(512) {
            for i in 1..window.len() {
                let prev = &planes[window[i - 1]].feature;
                let best = (i..window.len())
                    .min_by_key(|&j| {
                        let p = &planes[window[j]].feature;
                        (
                            p.iter()
                                .zip(prev)
                                .map(|(&a, &b)| u32::from(a.abs_diff(b)))
                                .sum::<u32>(),
                            window[j],
                        )
                    })
                    .unwrap();
                window.swap(i, best);
            }
        }
    }
    ids
}

fn compress(planes: &[Plane], ids: &[usize]) -> Result<Vec<u8>, String> {
    if ids.is_empty() {
        return Ok(vec![]);
    }
    let mut e = xz2::write::XzEncoder::new(Vec::new(), 1);
    for &id in ids {
        e.write_all(&planes[id].samples)
            .map_err(|e| e.to_string())?;
    }
    e.finish().map_err(|e| e.to_string())
}

fn put(buf: &mut Vec<u8>, x: u32) {
    buf.extend_from_slice(&x.to_le_bytes());
}

pub(super) fn select(
    parts: &[&[u8]],
    entries: &[Entry],
    job: &Job,
    overhead: usize,
) -> Result<(&'static [u8; 4], Vec<u8>), String> {
    let ordinary = || (b"PIXL", pack_shards(parts.iter().copied()));
    if !job.shared_textures || entries.len() > MAX || parts.len() > 64 {
        return Ok(ordinary());
    }
    let mut streams = parts.to_vec();
    let mut refs = vec![Vec::new(); parts.len()];
    let mut colours = HashMap::<Vec<u8>, u32>::new();
    let mut planes = Vec::<Plane>::new();
    let mut lookup = HashMap::<(u32, u32, u32), Vec<usize>>::new();
    let mut count = 0;
    let mut used = 0;
    let mut samples = 0;
    for e in entries.iter().filter(|e| e.coded) {
        job.check()?;
        let sid = e.shard as usize;
        let encoded = lossy::take_frame(&mut streams[sid])?;
        let mut mask = NONE;
        let separated = if u64::from(e.w) * u64::from(e.h) <= 1_048_576 {
            lossy::split_texture(encoded, e.w, e.h)
        } else {
            None
        };
        let colour = if let Some((bytes, img)) = separated {
            used += 1;
            let alpha: Vec<_> = img.px[3..].iter().step_by(4).copied().collect();
            let bucket = lookup
                .entry((e.w, e.h, crc32fast::hash(&alpha)))
                .or_default();
            // A fingerprint is a lookup hint, never sufficient for equality.
            mask = if let Some(&id) = bucket.iter().find(|&&i| planes[i].samples == alpha) {
                id as u32
            } else {
                samples += alpha.len();
                if samples > SAMPLES {
                    return Ok(ordinary());
                }
                let id = planes.len();
                bucket.push(id);
                planes.push(Plane {
                    size: (e.w, e.h),
                    samples: alpha,
                    feature: features(&img),
                });
                id as u32
            };
            bytes
        } else {
            encoded.to_vec()
        };
        let next = colours.len() as u32;
        let c = *colours.entry(colour).or_insert(next);
        refs[sid].push((c, mask));
        count += 1;
    }
    if streams.iter().any(|s| !s.is_empty()) {
        return Err(BAD.into());
    }
    if used < 2 && colours.len() == count {
        return Ok(ordinary());
    }
    let plain = (0..planes.len()).collect::<Vec<_>>();
    let sorted = order(&planes);
    let mut alpha = compress(&planes, &sorted)?;
    let xz = alpha.len();
    let mut ids = &sorted;
    let mut rates = [0; 2];
    if !planes.is_empty() {
        for (i, sequence) in [&plain, &sorted].into_iter().enumerate() {
            if i == 1 && plain == sorted {
                rates[1] = rates[0];
                break;
            }
            job.check()?;
            let encoded = masks::encode(&planes, sequence);
            rates[i] = encoded.len() + 4;
            if rates[i] < alpha.len() {
                ids = sequence;
                alpha.clear();
                alpha.extend_from_slice(b"MASK");
                alpha.extend_from_slice(&encoded);
            }
        }
    }
    let mut inverse = vec![0; ids.len()];
    let mut out = vec![0; 8];
    put(&mut out, colours.len() as u32);
    let mut frames = colours.into_iter().collect::<Vec<_>>();
    frames.sort_unstable_by_key(|(_, k)| *k);
    for (bytes, _) in frames {
        put(&mut out, bytes.len() as u32);
        out.extend_from_slice(&bytes);
    }
    put(&mut out, ids.len() as u32);
    for (n, &id) in ids.iter().enumerate() {
        inverse[id] = n as u32;
        let (w, h) = planes[id].size;
        out.extend_from_slice(&(w as u16).to_le_bytes());
        out.extend_from_slice(&(h as u16).to_le_bytes());
    }
    out.extend_from_slice(&alpha);
    let dict_len = u32::try_from(out.len() - 8).map_err(|_| BAD)?;
    out[4..8].copy_from_slice(&dict_len.to_le_bytes());
    out.extend_from_slice(&(refs.len() as u16).to_le_bytes());
    for shard in refs {
        out.extend_from_slice(&(shard.len() as u64 * 8).to_le_bytes());
        for (c, a) in shard {
            put(&mut out, c);
            put(&mut out, if a == NONE { a } else { inverse[a as usize] });
        }
    }
    let crc = crc32fast::hash(&out[4..]);
    out[..4].copy_from_slice(&crc.to_le_bytes());
    let before = 2 + parts.iter().map(|s| 8 + s.len()).sum::<usize>();
    job.log(format!(
        "共享纹理 {used} 张 / {} 个遮罩，XZ {xz} B，概率原序 {} B / 感知序 {} B，采用 {} B，整段 {before} → {} B",
        planes.len(), rates[0],rates[1],
        alpha.len(),
        out.len()
    ));
    if out.len() + overhead < before {
        Ok((b"TXTR", out))
    } else {
        Ok(ordinary())
    }
}

pub(super) fn split(body: &[u8]) -> Result<(&[u8], Vec<&[u8]>), String> {
    let mut c = Cursor { d: body, p: 0 };
    if c.u32()? != crc32fast::hash(&body[4..]) {
        return Err("共享纹理段校验失败".into());
    }
    let size = c.u32()? as usize;
    let dict = c.take(size)?;
    let n = c.u16()? as usize;
    if !(1..=64).contains(&n) {
        return Err(BAD.into());
    }
    let mut total = 0;
    let mut parts = Vec::with_capacity(n);
    for _ in 0..n {
        let size = usize::try_from(c.u64()?).map_err(|_| BAD)?;
        if size % 8 != 0 || size > 8 * MAX - total {
            return Err(BAD.into());
        }
        total += size;
        parts.push(c.take(size)?);
    }
    if c.p != body.len() || total == 0 {
        return Err(BAD.into());
    }
    Ok((dict, parts))
}

type Dimensions = Vec<(u32, u32, usize)>;
fn read_masks(body: &[u8], job: &Job) -> Result<(Dimensions, Vec<u8>), String> {
    let mut c = Cursor { d: body, p: 0 };
    let m = c.u32()? as usize;
    if m > MAX {
        return Err(BAD.into());
    }
    let mut masks = Vec::with_capacity(m);
    let mut total = 0;
    for _ in 0..m {
        let (w, h) = (u32::from(c.u16()?), u32::from(c.u16()?));
        if w == 0 || h == 0 || w > 16383 || h > 16383 || w * h > 1_048_576 {
            return Err(BAD.into());
        }
        masks.push((w, h, total));
        total += (w * h) as usize;
        if total > SAMPLES {
            return Err(BAD.into());
        }
    }
    let compressed = &body[c.p..];
    let mut alpha = Vec::new();
    if m == 0 {
        if !compressed.is_empty() {
            return Err(BAD.into());
        }
    } else if let Some(data) = compressed.strip_prefix(b"MASK") {
        alpha = masks::decode(data, &masks, total)?;
    } else if let Some(data) = compressed.strip_prefix(b"EDGE") {
        alpha = contours::decode(data, &masks, total, job)?;
    } else {
        alpha.reserve_exact(total);
        let stream = xz2::stream::Stream::new_stream_decoder(16 << 20, 0).map_err(|_| BAD)?;
        let mut d = xz2::read::XzDecoder::new_stream(compressed, stream);
        (&mut d)
            .take(total as u64 + 1)
            .read_to_end(&mut alpha)
            .map_err(|_| BAD)?;
        if alpha.len() != total || d.total_in() != compressed.len() as u64 {
            return Err(BAD.into());
        }
    }
    Ok((masks, alpha))
}

/// Pixel archives can only use the all-RGBA subset of RGBD. Reject mixed
/// colour frames, external opacity and trailing bytes before entropy decode.
pub(super) fn validate_source(table: &[u8]) -> Result<(), String> {
    const INVALID: &str = "像素无损字典包含非原图帧";
    let mut c = Cursor { d: table, p: 0 };
    if c.u32()? != refine::TAG {
        return Err(INVALID.into());
    }
    let count = c.u32()? as usize;
    if !(2..=MAX).contains(&count) {
        return Err(INVALID.into());
    }
    for _ in 0..count {
        if c.u32()? & 0x8000_0000 == 0 {
            return Err(INVALID.into());
        }
    }
    let n = c.u32()? as usize;
    c.take(n)?;
    if n < 5 || c.u32()? != 0 || c.p != table.len() {
        return Err(INVALID.into());
    }
    Ok(())
}

enum Colour<'a> {
    Frame(&'a [u8]),
    Pixels(usize),
}
pub(super) struct Dictionary<'a> {
    colours: Vec<Colour<'a>>,
    images: Vec<rgb::Frame>,
    masks: Vec<(u32, u32, usize)>,
    alpha: Vec<u8>,
}

impl<'a> Dictionary<'a> {
    #[cfg(test)]
    pub(super) fn read(body: &'a [u8]) -> Result<Self, String> {
        Self::read_with_job(body, &Job::new())
    }
    pub(super) fn read_with_job(body: &'a [u8], job: &Job) -> Result<Self, String> {
        let mut c = Cursor { d: body, p: 0 };
        let header = c.u32()?;
        let extended = header == refine::TAG;
        let n = if extended { c.u32()? } else { header } as usize;
        if !(1..=MAX).contains(&n) {
            return Err(BAD.into());
        }
        let mut colours = Vec::with_capacity(n);
        let mut dims = Vec::new();
        for _ in 0..n {
            let size = c.u32()? as usize;
            if extended && size & 0x8000_0000 != 0 {
                colours.push(Colour::Pixels(dims.len()));
                dims.push(((size & 0xffff) as u32, ((size >> 16) & 0x7fff) as u32));
            } else if size == 0 {
                return Err(BAD.into());
            } else {
                colours.push(Colour::Frame(c.take(size)?));
            }
        }
        let images = if extended {
            let len = c.u32()? as usize;
            rgb::decode(c.take(len)?, &dims, job)?
        } else {
            vec![]
        };
        let (masks, alpha) = read_masks(&body[c.p..], job)?;
        Ok(Self {
            colours,
            images,
            masks,
            alpha,
        })
    }
    pub(super) fn next(&self, data: &mut &[u8], w: u32, h: u32) -> Result<RgbaImage, String> {
        let mut c = Cursor { d: data, p: 0 };
        let colour = self.colours.get(c.u32()? as usize).ok_or(BAD)?;
        let mask = c.u32()?;
        let colour = match colour {
            Colour::Frame(bytes) => *bytes,
            Colour::Pixels(i) => {
                let img = self.images.get(*i).ok_or(BAD)?;
                if mask != NONE || (img.width, img.height) != (w as usize, h as usize) {
                    return Err(BAD.into());
                }
                *data = &data[c.p..];
                return Ok(img.rgba());
            }
        };
        let img = if mask == NONE {
            lossy::restore(colour, w, h)?
        } else {
            let &(mw, mh, start) = self.masks.get(mask as usize).ok_or(BAD)?;
            if (mw, mh) != (w, h) || colour.get(12..16) != Some(b"VP8 ") {
                return Err(BAD.into());
            }
            let mut img = lossy::restore(colour, w, h)?;
            for (dst, &a) in img
                .px
                .chunks_exact_mut(4)
                .zip(&self.alpha[start..start + (w * h) as usize])
            {
                dst[3] = a;
            }
            img
        };
        *data = &data[c.p..];
        Ok(img)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{archive_header, parse_archive, push_section, Level};
    use super::*;
    fn sample(k: u8, opaque: bool) -> RgbaImage {
        let mut px = Vec::new();
        for y in 0..83u32 {
            for x in 0..97u32 {
                let a = if opaque {
                    255
                } else {
                    ((x * 23 + y * 37 + x * y * 3) % 256) as u8
                };
                px.extend_from_slice(&[(x * 2) as u8, (y * 3) as u8, k, a]);
            }
        }
        RgbaImage { w: 97, h: 83, px }
    }
    fn trial(images: &[RgbaImage], err: u8) -> (Vec<Entry>, Vec<Vec<u8>>, Vec<u8>, [u8; 4]) {
        let mut parts = vec![vec![], vec![]];
        let mut job = Job::new();
        job.shared_textures = true;
        job.alpha_error = err;
        // Construct VP8+ALPH fixtures even for the synthetic high-frequency
        // mask. The normal visual guard can legitimately select VP8L.
        job.set_lossy_budget(true);
        let mut entries = vec![];
        for (i, img) in images.iter().enumerate() {
            let sid = i % 2;
            assert!(lossy::append_options(
                &mut parts[sid],
                img,
                80,
                99999,
                &job,
                None,
                &mut lossy::alpha::Cache::default()
            )
            .unwrap());
            entries.push(Entry {
                name: format!("{i}.png"),
                coded: true,
                w: img.w,
                h: img.h,
                size: 99999,
                shard: sid as u16,
            });
        }
        job.set_lossy_budget(false);
        let (tag, body) = select(
            &parts.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &entries,
            &job,
            0,
        )
        .unwrap();
        (entries, parts, body, *tag)
    }
    #[test]
    fn masks_and_colours_across_shards_match_all_decoded_bytes() {
        for err in [0, 4] {
            let imgs = [
                sample(7, false),
                sample(21, false),
                sample(7, false),
                sample(1, true),
            ];
            let (entries, parts, body, tag) = trial(&imgs, err);
            assert_eq!(&tag, b"TXTR");
            assert!(body.len() < pack_shards(parts.iter().map(Vec::as_slice)).len());
            let mut archive = archive_header(Level::Lossy(80), 2, &entries).unwrap();
            push_section(&mut archive, &tag, &body);
            let s = parse_archive(&archive).unwrap();
            let d = Dictionary::read(s.textures.as_deref().unwrap()).unwrap();
            assert_eq!(d.masks.len(), 1);
            assert_eq!(d.colours.len(), 3);
            let mut shards = s.shards.iter().map(|s| s.as_ref()).collect::<Vec<_>>();
            let mut raw = parts.iter().map(Vec::as_slice).collect::<Vec<_>>();
            for e in entries {
                let sid = e.shard as usize;
                let a = lossy::next(&mut raw[sid], e.w, e.h).unwrap();
                let b = d.next(&mut shards[sid], e.w, e.h).unwrap();
                assert_eq!(a.px, b.px);
            }
            assert!(shards.iter().all(|s| s.is_empty()));
            push_section(&mut archive, b"PIXL", &[]);
            assert!(parse_archive(&archive).is_err());
        }
    }
    #[test]
    fn independent_opaque_colours_fall_back_and_duplicates_share() {
        let a = sample(1, true);
        let (_, parts, body, tag) = trial(&[a.clone(), sample(90, true)], 0);
        assert_eq!(&tag, b"PIXL");
        assert_eq!(body, pack_shards(parts.iter().map(Vec::as_slice)));
        let (_, _, body, tag) = trial(&[a.clone(), a], 0);
        assert_eq!(&tag, b"TXTR");
        let (d, _) = split(&body).unwrap();
        let table = Dictionary::read(d).unwrap();
        assert_eq!(table.colours.len(), 1);
        assert!(table.masks.is_empty());
    }
    #[test]
    fn pixel_dictionary_declines_external_frames_masks_and_extra_data() {
        let mut table = Vec::new();
        for word in [refine::TAG, 2, 0x8001_0001, 0x8001_0001, 5] {
            put(&mut table, word);
        }
        table.extend([0; 9]);
        validate_source(&table).unwrap();
        for n in 0..table.len() {
            assert!(validate_source(&table[..n]).is_err());
        }
        for i in [0, 4, 11, 15, 16, 25] {
            let mut bad = table.clone();
            bad[i] ^= 128;
            assert!(validate_source(&bad).is_err());
        }
        table.push(1);
        assert!(validate_source(&table).is_err());
    }
    #[test]
    fn corruption_truncation_and_invalid_references_fail_closed() {
        let a = sample(80, false);
        let (entries, _, mut body, tag) = trial(&[a.clone(), a], 0);
        assert_eq!(&tag, b"TXTR");
        for n in [0, 1, 3, 4, 8, body.len() - 1] {
            assert!(split(&body[..n]).is_err());
        }
        let (data, parts) = split(&body).unwrap();
        let d = Dictionary::read(data).unwrap();
        let mut more = data.to_vec();
        more.push(0);
        assert!(Dictionary::read(&more).is_err());
        assert!(Dictionary::read(&data[..data.len() - 1]).is_err());
        assert!(Dictionary::read(&[255; 4]).is_err());
        let mut bad = parts[0].to_vec();
        bad[4..].copy_from_slice(&1u32.to_le_bytes());
        assert!(d.next(&mut bad.as_slice(), 97, 83).is_err());
        assert!(d.next(&mut &parts[0][..7], 97, 83).is_err());
        assert!(d.next(&mut &parts[0][..], 97, 82).is_err());
        assert!(d.next(&mut &[255; 8][..], 97, 83).is_err());
        let mut archive = archive_header(Level::Pixel, 2, &entries).unwrap();
        push_section(&mut archive, &tag, &body);
        assert!(parse_archive(&archive).is_err());
        body[10] ^= 1;
        assert!(split(&body).is_err());
    }
    #[test]
    fn perceptually_near_alpha_never_substitutes_a_texture() {
        let a = sample(10, false);
        let mut b = a.clone();
        b.px[3 + 101 * 4] ^= 1;
        let (_, _, body, tag) = trial(&[a.clone(), b.clone(), a, b], 0);
        assert_eq!(&tag, b"TXTR");
        let (d, _) = split(&body).unwrap();
        assert_eq!(Dictionary::read(d).unwrap().masks.len(), 2);
    }
}
