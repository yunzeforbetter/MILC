//! JXLR: one LE u32 per uncoded entry. Zero stores the original, otherwise
//! a reconstructed-file SHA-256 followed by that many bytes of JPEG XL.
use super::*;
use sha2::{Digest, Sha256};

const MAX_RAW: u64 = 256 * 1024 * 1024;

pub(super) fn eligible(entries: &[Entry], level: Level, job: &Job) -> bool {
    // In a fixed-quality photo job, already-compressed JPEGs may be
    // reconstructed byte for byte. Do not buffer unrelated raw-only blocks.
    let photo = level.quality().is_some()
        && job.photo_rd
        && entries.iter().any(|e| {
            !e.coded
                && e.size >= 256
                && e.name.rsplit_once('.').is_some_and(|(_, ext)| {
                    ext.eq_ignore_ascii_case("jpg")
                        || ext.eq_ignore_ascii_case("jpeg")
                        || ext.eq_ignore_ascii_case("jfif")
                })
        });
    (level == Level::Bytes && job.jpeg_xl || photo)
        && entries.iter().any(|e| !e.coded && e.size >= 256)
        && entries
            .iter()
            .filter(|e| !e.coded)
            .try_fold(0u64, |n, e| n.checked_add(e.size))
            .is_some_and(|n| n <= MAX_RAW)
}
pub(super) fn pack(
    data: &[u8],
    entries: &[Entry],
    limit: usize,
    job: &Job,
) -> Result<Option<Vec<u8>>, String> {
    let mut raw = Cursor { d: data, p: 0 };
    let mut out = Vec::new();
    let mut converted = 0;
    for e in entries.iter().filter(|e| !e.coded) {
        job.check()?;
        let b = raw.take(usize::try_from(e.size).map_err(|_| "文件长度过大")?)?;
        if let Some(compact) = crate::native::jpeg(b) {
            out.extend_from_slice(&(compact.len() as u32).to_le_bytes());
            out.extend_from_slice(&Sha256::digest(b));
            out.extend_from_slice(&compact);
            converted += 1;
        } else {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(b);
        }
        if out.len() >= limit {
            return Ok(None);
        }
    }
    if raw.p != data.len() {
        return Err("JPEG 候选与文件表不匹配".into());
    }
    if converted == 0 {
        return Ok(None);
    }
    job.log(format!(
        "JPEG XL 可逆转码 {converted} 张，逐字节核验后比原候选小 {} B",
        limit - out.len()
    ));
    Ok(Some(out))
}
pub(super) fn unpack(body: &[u8], entries: &[Entry]) -> Result<Vec<u8>, String> {
    let mut c = Cursor { d: body, p: 0 };
    let mut out = vec![];
    let mut converted = false;
    for e in entries.iter().filter(|e| !e.coded) {
        let n = c.u32()? as usize;
        if e.size > MAX_RAW - out.len() as u64 {
            return Err("JPEG 原件总大小超限".into());
        }
        let size = e.size as usize;
        if n == 0 {
            out.extend_from_slice(c.take(size)?);
            continue;
        }
        let digest = c.take(32)?;
        let bytes = crate::native::restore(c.take(n)?, size)?;
        if &Sha256::digest(&bytes)[..] != digest {
            return Err("JPEG 原件摘要校验失败".into());
        }
        out.extend_from_slice(&bytes);
        converted = true;
    }
    if c.p != body.len() || !converted {
        return Err("JPEG 重建段尾部异常".into());
    }
    Ok(out)
}
