// SPDX-License-Identifier: Apache-2.0
//! Group the structured parts of a TXTR record. The first bytes of each
//! independent image contain repeated container and codec headers. Rebuild
//! the complete original record (including its CRC) before interpreting it.
use super::{put, split, Cursor, Job, BAD, MAX};
use std::io::{Read, Write};

const PREFIX: usize = 64;
// The metadata stream contains up to MAX colours, masks and references,
// 64 shard sizes, plus fixed fields. Never expand the opaque part via XZ.
const META_LIMIT: usize = 384 << 10;
const BODY_LIMIT: usize = 16 << 20;

struct Stripes<'a> {
    src: Cursor<'a>,
    raw: Option<Cursor<'a>>,
    header: Vec<u8>,
    tail: Vec<u8>,
}

impl Stripes<'_> {
    fn meta(&mut self, n: usize) -> Result<(), String> {
        self.header.extend_from_slice(self.src.take(n)?);
        Ok(())
    }
    fn word(&mut self) -> Result<u32, String> {
        let v = self.src.u32()?;
        put(&mut self.header, v);
        Ok(v)
    }
    fn entropy(&mut self, n: usize) -> Result<(), String> {
        if let Some(raw) = &mut self.raw {
            self.header.extend_from_slice(raw.take(n)?);
        } else {
            self.tail.extend_from_slice(self.src.take(n)?);
        }
        Ok(())
    }
    // One layout for both directions. While splitting, position is the
    // sum of the two outputs. While joining, only header receives bytes.
    fn walk(&mut self) -> Result<(usize, usize, usize), String> {
        self.meta(4)?;
        let end = 8usize.checked_add(self.word()? as usize).ok_or(BAD)?;
        let tag = self.word()?;
        let rgb = tag == super::refine::TAG;
        let n = if rgb { self.word()? } else { tag } as usize;
        if !(1..=MAX).contains(&n) {
            return Err(BAD.into());
        }
        for _ in 0..n {
            let len = self.word()? as usize;
            if rgb && len & 0x8000_0000 != 0 {
                continue;
            }
            let head = len.min(PREFIX);
            self.meta(head)?;
            self.entropy(len - head)?;
        }
        if rgb {
            let size = self.word()? as usize;
            self.entropy(size)?;
        }
        let mask_start = self.header.len() + self.tail.len();
        let masks = self.word()? as usize;
        if masks > MAX {
            return Err(BAD.into());
        }
        self.meta(masks * 4)?;
        let alpha = end
            .checked_sub(self.header.len() + self.tail.len())
            .ok_or(BAD)?;
        self.entropy(alpha)?;
        self.meta(self.src.d.len() - self.src.p)?;
        if self.raw.as_ref().is_some_and(|r| r.p != r.d.len()) {
            return Err(BAD.into());
        }
        Ok((mask_start, end - alpha, end))
    }
}

fn encode(body: &[u8], job: &Job) -> Result<Option<(&'static [u8; 4], Vec<u8>)>, String> {
    if body.len() > BODY_LIMIT {
        return Ok(None);
    }
    let mut stripes = Stripes {
        src: Cursor { d: body, p: 0 },
        raw: None,
        header: vec![],
        tail: vec![],
    };
    let (mask_start, alpha_start, end) = stripes.walk()?;
    // Refine only the winning section, after joint quality and exact graphics
    // choices are final. No upstream image can switch to another reconstruction.
    let mut fallback = None;
    if end - alpha_start >= 96 {
        let (dims, alpha) = super::read_masks(&body[mask_start..end], job)?;
        let coded = super::contours::encode(&alpha, &dims, job)?;
        let was = end - alpha_start;
        let now = coded.len() + 4;
        job.log(format!(
            "透明轮廓 {} 个遮罩，{was} → {now} B，净节省 {} B",
            dims.len(),
            was.saturating_sub(now)
        ));
        if now < was {
            let mut next = Vec::with_capacity(body.len() - was + now);
            next.extend_from_slice(&body[..alpha_start]);
            next.extend_from_slice(b"EDGE");
            next.extend_from_slice(&coded);
            let n = (next.len() - 8) as u32;
            next[4..8].copy_from_slice(&n.to_le_bytes());
            next.extend_from_slice(&body[end..]);
            let crc = crc32fast::hash(&next[4..]);
            next[..4].copy_from_slice(&crc.to_le_bytes());
            stripes.header[..8].copy_from_slice(&next[..8]);
            stripes.tail.truncate(stripes.tail.len() - was);
            stripes.tail.extend_from_slice(b"EDGE");
            stripes.tail.extend_from_slice(&coded);
            fallback = Some((b"TXTR", next));
        }
    }
    let size = stripes.header.len();
    if !(128..=META_LIMIT).contains(&size) {
        return Ok(fallback);
    }
    job.check()?;
    let mut encoder = xz2::write::XzEncoder::new(Vec::new(), 1);
    encoder
        .write_all(&stripes.header)
        .map_err(|e| e.to_string())?;
    let meta = encoder.finish().map_err(|e| e.to_string())?;
    let price = meta.len() + 8;
    if price >= size {
        return Ok(fallback);
    }
    let mut packed = Vec::with_capacity(price + stripes.tail.len());
    put(&mut packed, 0);
    put(&mut packed, meta.len() as u32);
    packed.extend_from_slice(&meta);
    packed.extend_from_slice(&stripes.tail);
    let crc = crc32fast::hash(&packed[4..]);
    packed[..4].copy_from_slice(&crc.to_le_bytes());
    job.log(format!(
        "紧凑纹理 帧头、尺寸与引用 {size} → {price} B，净节省 {} B",
        size - price
    ));
    Ok(Some((b"TXTC", packed)))
}

pub(in crate::container) fn decode(packed: &[u8]) -> Result<(Vec<u8>, Vec<Vec<u8>>), String> {
    let mut input = Cursor { d: packed, p: 0 };
    if packed.len() > BODY_LIMIT || input.u32()? != crc32fast::hash(&packed[4..]) {
        return Err("紧凑纹理段校验失败".into());
    }
    let size = input.u32()? as usize;
    if size > META_LIMIT {
        return Err(BAD.into());
    }
    let coded = input.take(size)?;
    let stream = xz2::stream::Stream::new_stream_decoder(8 << 20, 0).map_err(|_| BAD)?;
    let mut reader = xz2::read::XzDecoder::new_stream(coded, stream);
    let mut meta = vec![];
    (&mut reader)
        .take((META_LIMIT + 1) as u64)
        .read_to_end(&mut meta)
        .map_err(|_| BAD)?;
    let restored = packed.len() - input.p + meta.len();
    if meta.len() > META_LIMIT || restored > BODY_LIMIT || reader.total_in() != coded.len() as u64 {
        return Err(BAD.into());
    }
    let mut stripes = Stripes {
        src: Cursor { d: &meta, p: 0 },
        raw: Some(input),
        header: Vec::with_capacity(restored),
        tail: vec![],
    };
    stripes.walk()?;
    let mut body = stripes.header;
    let (table, shards) = split(&body)?;
    let refs = shards.iter().map(|s| s.to_vec()).collect();
    let len = table.len();
    body.copy_within(8..8 + len, 0);
    body.truncate(len);
    Ok((body, refs))
}

pub(in crate::container) fn refine(
    best: &mut super::super::Candidate,
    job: &Job,
) -> Result<(), String> {
    let mut c = Cursor { d: &best.0, p: 8 };
    while c.p < c.d.len() {
        job.check()?;
        let start = c.p;
        let tag = c.take(4)?;
        let size = usize::try_from(c.u64()?).map_err(|_| BAD)?;
        let body = c.take(size)?;
        if tag == b"TXTR" {
            if let Some((new_tag, trial)) = encode(body, job)? {
                debug_assert!(trial.len() < body.len());
                let mut archive = best.0[..start].to_vec();
                super::super::push_section(&mut archive, new_tag, &trial);
                archive.extend_from_slice(&best.0[c.p..]);
                best.1.output_bytes = archive.len() as u64;
                best.0 = archive;
            }
            break;
        }
        if matches!(tag, b"PIXL" | b"PXLS") {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seal(data: &mut [u8]) {
        let crc = crc32fast::hash(&data[4..]);
        data[..4].copy_from_slice(&crc.to_le_bytes());
    }
    #[test]
    fn short_frames_headers_bounds_and_integrity() {
        for rgb in [true, false] {
            let mut body = vec![0; 8];
            if rgb {
                put(&mut body, super::super::refine::TAG);
            }
            put(&mut body, 130);
            for i in 0..130u32 {
                if rgb && i % 2 == 0 {
                    put(&mut body, 0x8001_0001);
                    continue;
                }
                put(&mut body, i + 1);
                body.extend((0..=i).map(|v| v as u8));
            }
            if rgb {
                put(&mut body, 11);
                body.extend_from_slice(&[77; 11]);
            }
            put(&mut body, 1);
            put(&mut body, 0x0001_0001);
            body.extend_from_slice(&[44; 93]);
            let n = body.len() - 8;
            body[4..8].copy_from_slice(&(n as u32).to_le_bytes());
            body.extend_from_slice(&super::super::pack_shards(
                [&[0u8; 8][..], &[1u8; 16][..]].into_iter(),
            ));
            seal(&mut body);
            let (tag, packed) = encode(&body, &Job::new()).unwrap().unwrap();
            assert_eq!(tag, b"TXTC");
            let (table, refs) = decode(&packed).unwrap();
            assert_eq!(table, body[8..8 + n]);
            assert_eq!(refs, [vec![0; 8], vec![1; 16]]);
            for i in [0, 1, 3, 4, 7, 8, 11, packed.len() - 1] {
                assert!(decode(&packed[..i]).is_err());
            }
            for i in [5, 9, packed.len() - 1] {
                let mut bad = packed.clone();
                bad[i] ^= 1;
                assert!(decode(&bad).is_err());
                seal(&mut bad);
                assert!(decode(&bad).is_err());
            }
            let mut extra = packed.clone();
            extra.push(0);
            seal(&mut extra);
            assert!(decode(&extra).is_err());
            let mut oversize = packed;
            oversize[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
            seal(&mut oversize);
            assert!(decode(&oversize).is_err());
        }
    }
}
