// SPDX-License-Identifier: Apache-2.0
//! Refine only the winner. No second visual decision, no change to the
//! original passthrough bytes, shard mapping or selected colour profiles.
use super::super::{balanced, fast, parse_archive, push_section, Candidate, Sections};
use super::{lossy, put, rgb, split, Cursor, Job, BAD, MAX, NONE};

#[path = "source.rs"]
pub(in crate::container) mod source;

pub(super) const TAG: u32 = u32::from_le_bytes(*b"RGBD");

fn eligible(frame: &[u8]) -> Option<(u32, u32)> {
    // Only the simple VP8L bitstream emitted by our fixed-quality path.
    if !frame.starts_with(b"RIFF")
        || frame.get(8..16) != Some(b"WEBPVP8L")
        || frame.get(20) != Some(&0x2f)
    {
        return None;
    }
    let bits = u32::from_le_bytes(frame.get(21..25)?.try_into().ok()?);
    let (w, h) = ((bits & 16383) + 1, ((bits >> 14) & 16383) + 1);
    rgb::valid(w, h).then_some((w, h))
}

#[derive(Default)]
struct Table<'a> {
    encoded: Vec<&'a [u8]>,
    images: Vec<rgb::Frame>,
    originals: Vec<&'a [u8]>,
    tail: &'a [u8],
    refs: Vec<u8>,
    samples: usize,
}

impl<'a> Table<'a> {
    fn push(&mut self, frame: &'a [u8]) -> Result<(), String> {
        if let Some((w, h)) = eligible(frame) {
            let n = (w * h) as usize;
            if self.samples + n <= rgb::LIMIT {
                self.samples += n;
                self.images
                    .push(rgb::Frame::new(&lossy::restore(frame, w, h)?));
                self.originals.push(frame);
                self.encoded.push(&[]);
                return Ok(());
            }
        }
        self.encoded.push(frame);
        Ok(())
    }

    fn dictionary(&mut self, body: &'a [u8], job: &Job) -> Result<(), String> {
        let (table, _) = split(body)?;
        let mut c = Cursor { d: table, p: 0 };
        let n = c.u32()? as usize;
        if n > MAX {
            return Err(BAD.into());
        }
        for _ in 0..n {
            job.check()?;
            let size = c.u32()? as usize;
            self.push(c.take(size)?)?;
        }
        self.tail = &table[c.p..];
        self.refs.extend_from_slice(&body[8 + table.len()..]);
        Ok(())
    }

    fn independent(&mut self, s: &Sections<'a>, job: &Job) -> Result<(), String> {
        // Only ordinary PIXL sections enter this path. Their shards borrow
        // directly from the source archive, never from an expanded dictionary.
        let mut parts = s
            .shards
            .iter()
            .map(|shard| match shard {
                std::borrow::Cow::Borrowed(data) => Ok(*data),
                std::borrow::Cow::Owned(_) => Err(BAD),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut refs = vec![vec![]; parts.len()];
        for e in s.table.iter().filter(|e| e.coded) {
            job.check()?;
            let sid = e.shard as usize;
            put(&mut refs[sid], self.encoded.len() as u32);
            put(&mut refs[sid], NONE);
            self.push(lossy::take_frame(&mut parts[sid])?)?;
        }
        self.refs = super::pack_shards(refs.iter().map(Vec::as_slice));
        Ok(())
    }

    fn exact(&mut self, s: &Sections, job: &Job) -> Result<(), String> {
        // PXLS is emitted with one balanced or fast shard. Avoid a second
        // pass through the source files and preserve hidden RGB exactly.
        if s.shards.len() != 1 {
            return Ok(());
        }
        let shard = s.shards[0].as_ref();
        let mut a = shard
            .starts_with(fast::TAG)
            .then(|| fast::Reader::new(shard))
            .transpose()?;
        let mut b = balanced::supports(shard)
            .then(|| balanced::Reader::new(shard))
            .transpose()?;
        let mut refs = Vec::new();
        for e in s.table.iter().filter(|e| e.coded) {
            job.check()?;
            if !rgb::valid(e.w, e.h) || self.samples + (e.w * e.h) as usize > rgb::LIMIT {
                self.images.clear();
                return Ok(());
            }
            self.samples += (e.w * e.h) as usize;
            let img = if let Some(reader) = &mut a {
                reader.next(e.w, e.h, job)?
            } else if let Some(reader) = &mut b {
                reader.next(e.w, e.h, job)?
            } else {
                return Ok(());
            };
            put(&mut refs, self.encoded.len() as u32);
            put(&mut refs, NONE);
            self.encoded.push(&[]);
            self.images.push(rgb::Frame::new(&img));
        }
        if let Some(reader) = a {
            reader.finish()?
        }
        if let Some(reader) = b {
            reader.finish()?
        }
        self.refs = super::pack_shards([refs.as_slice()].into_iter());
        Ok(())
    }

    fn build(&mut self, job: &Job, previous: usize) -> Result<Option<Vec<u8>>, String> {
        // PXLS has no individual originals to fall back to. Charge the
        // complete dictionary, dimensions and references before trialling.
        let limit = if self.originals.is_empty() {
            previous.saturating_sub(24 + 4 * self.encoded.len() + self.refs.len())
        } else {
            usize::MAX
        };
        let Some(mut full) = rgb::choose(&self.images, job, limit)? else {
            return Ok(None);
        };
        // Per-frame byte deltas are estimates. Removing frames changes
        // available references and probabilities. Re-encode the subset
        // from scratch and charge every retained original before accepting.
        if !self.originals.is_empty() {
            let drop = full
                .costs
                .iter()
                .zip(&self.originals)
                .map(|(&n, src)| n > src.len())
                .collect::<Vec<_>>();
            let saved = drop
                .iter()
                .enumerate()
                .filter(|(_, d)| **d)
                .map(|(i, _)| full.costs[i] - self.originals[i].len())
                .sum::<usize>();
            let count = drop.iter().filter(|&&d| !d).count();
            // Avoid a near-duplicate round when only a few entries lose
            // and the potential saving is below one percent of this stream.
            if count >= 2
                && saved > 32.max(full.costs.iter().sum::<usize>().saturating_add(5) / 100)
            {
                let subset = self
                    .images
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !drop[*i])
                    .map(|(_, img)| img);
                let trial = rgb::choose(subset, job, usize::MAX)?.ok_or(BAD)?;
                let kept = self
                    .originals
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| drop[*i])
                    .map(|(_, b)| b.len())
                    .sum::<usize>();
                let cost = trial.data.len() + kept;
                job.log(format!(
                    "RGBD 全选 {} B / 筛选含保留帧 {cost} B",
                    full.data.len()
                ));
                if cost < full.data.len() {
                    for (i, frame) in self.encoded.iter_mut().filter(|f| f.is_empty()).enumerate() {
                        if drop[i] {
                            *frame = self.originals[i]
                        }
                    }
                    let mut keep = drop.into_iter();
                    self.images.retain(|_| !keep.next().unwrap());
                    full = trial;
                }
            }
        }
        let data = full.data;
        let mut buf = vec![0; 8];
        put(&mut buf, TAG);
        put(&mut buf, self.encoded.len() as u32);
        let mut images = self.images.iter();
        for frame in &self.encoded {
            if frame.is_empty() {
                let img = images.next().ok_or(BAD)?;
                put(
                    &mut buf,
                    0x8000_0000 | (img.height as u32) << 16 | img.width as u32,
                );
            } else {
                put(&mut buf, frame.len() as u32);
                buf.extend_from_slice(frame);
            }
        }
        put(&mut buf, data.len() as u32);
        buf.extend_from_slice(&data);
        if self.tail.is_empty() {
            put(&mut buf, 0)
        } else {
            buf.extend_from_slice(self.tail)
        }
        let len = u32::try_from(buf.len() - 8).map_err(|_| BAD)?;
        buf[4..8].copy_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&self.refs);
        let crc = crc32fast::hash(&buf[4..]);
        buf[..4].copy_from_slice(&crc.to_le_bytes());
        Ok(Some(buf))
    }
}

pub(in crate::container) fn refine(best: &mut Candidate, job: &Job) -> Result<(), String> {
    if best.1.files > MAX || best.1.shards > 64 || best.0.len() >= 1 << 31 {
        return Ok(());
    }
    let archive = &best.0;
    let mut c = Cursor { d: archive, p: 8 };
    while c.p < archive.len() {
        job.check()?;
        let start = c.p;
        let tag = c.take(4)?;
        let len = usize::try_from(c.u64()?).map_err(|_| BAD)?;
        let body = c.take(len)?;
        let mut table = Table::default();
        match tag {
            b"TXTR" => table.dictionary(body, job)?,
            // Stop before any potentially large RAWF passthrough section.
            b"PIXL" => table.independent(&parse_archive(&archive[..c.p])?, job)?,
            b"PXLS" => table.exact(&parse_archive(&archive[..c.p])?, job)?,
            _ => continue,
        }
        if table.images.len() < 2 {
            return Ok(());
        }
        let Some(trial) = table.build(job, body.len())? else {
            return Ok(());
        };
        job.log(format!(
            "RGBD 完整纹理段 {} → {} B，净节省 {} B",
            body.len(),
            trial.len(),
            body.len().saturating_sub(trial.len())
        ));
        if trial.len() < body.len() {
            let mut result = archive[..start].to_vec();
            push_section(&mut result, b"TXTR", &trial);
            result.extend_from_slice(&archive[c.p..]);
            best.1.output_bytes = result.len() as u64;
            best.0 = result;
        }
        break;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Dictionary, RgbaImage};
    use super::*;

    #[test]
    fn extended_colours_masks_sizes_and_crc() {
        let mut table = Table::default();
        let mut refs = vec![];
        for i in 0..6 {
            let mut img = RgbaImage {
                w: 19,
                h: 13,
                px: (0..19 * 13 * 4).map(|x| (x * 137 + x / 4) as u8).collect(),
            };
            img.px[i * 4..i * 4 + 4].copy_from_slice(&[33, 44, 55, 0]);
            table.encoded.push(&[]);
            table.images.push(rgb::Frame::new(&img));
            put(&mut refs, i as u32);
            put(&mut refs, NONE);
        }
        table.refs = super::super::pack_shards([refs.as_slice()].into_iter());
        let mut buf = table.build(&Job::new(), usize::MAX).unwrap().unwrap();
        let (data, mut shards) = split(&buf).unwrap();
        let dict = Dictionary::read(data).unwrap();
        for src in &table.images {
            let got = dict.next(&mut shards[0], 19, 13).unwrap();
            assert_eq!(got.px, src.rgba().px);
        }
        assert!(shards[0].is_empty());
        assert!(dict.next(&mut refs.as_slice(), 13, 19).is_err());
        assert!(dict.next(&mut &[0; 8][..], 19, 13).is_err());
        assert!(Dictionary::read(&data[..data.len() - 1]).is_err());
        let mut wrong = data.to_vec();
        wrong[8..12].copy_from_slice(&0x80010000u32.to_le_bytes());
        assert!(Dictionary::read(&wrong).is_err());
        buf[17] ^= 1;
        assert!(split(&buf).is_err());
    }

    #[test]
    fn selected_webp_shards_and_passthrough_keep_identical_outputs() {
        use super::super::super::{
            build_ordered, decode_sections, encode_png, Item, Level, Order, Speed,
        };
        let dir = tempfile::tempdir().unwrap();
        let mut names = vec![];
        for i in 0..12 {
            let name = format!("{i}.png");
            let mut img = RgbaImage {
                w: 49,
                h: 51,
                px: vec![],
            };
            // Irregular palette pattern with one change per image. A
            // periodic 7x7 motif already packs well inside a single WebP.
            let mut seed = 37u32;
            for _ in 0..img.w * img.h {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = (seed >> 28) as u8;
                img.px
                    .extend_from_slice(&[v * 17, v.wrapping_mul(71), v.wrapping_mul(139), 255]);
            }
            img.px[i * 4] = i as u8;
            std::fs::write(dir.path().join(&name), encode_png(&img).unwrap()).unwrap();
            names.push(name);
        }
        names.push("notes.txt".into());
        std::fs::write(dir.path().join("notes.txt"), b"payload").unwrap();
        let mut job = Job::new();
        job.shared_textures = true;
        job.rgb_textures = true;
        job.lossy_codec = crate::job::LossyCodec::Auto;
        job.webp_method = crate::job::WebpMethod::Fast;
        let mut best = build_ordered(
            dir.path(),
            &names,
            Level::Lossy(80),
            2,
            &job,
            Order::Raw,
            Speed::Balanced,
        )
        .unwrap();
        let read = |data: &[u8]| {
            let out = std::sync::Mutex::new(vec![vec![]; names.len()]);
            decode_sections(parse_archive(data).unwrap(), &job, "test", |i, _, v| {
                out.lock().unwrap()[i] = match v {
                    Item::Image(img, _) => img.px,
                    Item::File(bytes) => bytes,
                };
                Ok(())
            })
            .unwrap();
            out.into_inner().unwrap()
        };
        let before = read(&best.0);
        let size = best.0.len();
        assert_eq!(before.last().unwrap(), b"payload");
        assert_eq!(best.1.coded, 12);
        assert_eq!(best.1.shards, 2);
        assert_eq!(best.0.windows(4).filter(|w| *w == b"VP8L").count(), 12);
        refine(&mut best, &job).unwrap();
        assert!(best.0.len() < size, "{:?}", job.take_logs());
        assert_eq!(best.0.len() as u64, best.1.output_bytes);
        assert!(parse_archive(&best.0)
            .unwrap()
            .textures
            .unwrap()
            .starts_with(b"RGBD"));
        assert_eq!(read(&best.0), before);
    }
}
