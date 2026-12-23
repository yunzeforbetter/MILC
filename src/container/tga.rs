//! Reversible separation of TGA packet headers and BGR(A) samples.
//! Keep literal samples only. An RLE run still occupies just one colour.
use super::{pixel_format, xz_compress, Entry, Job};
use std::io::Read;
const LIMIT: usize = 32 << 20;
const BAD: &str = "TGA 分离码流错误";

fn move_channels(input: &[u8], out: &mut [u8], stride: usize, inverse: bool) {
    let n = input.len() / stride;
    let mut prev = [0u8; 4];
    for i in 0..n {
        let p = i * stride;
        if inverse {
            for c in 0..stride {
                prev[c] = prev[c].wrapping_add(input[c * n + i]);
                out[p + c] = prev[c];
            }
            out[p] = prev[0].wrapping_add(prev[1]);
            out[p + 2] = prev[2].wrapping_add(prev[1]);
        } else {
            for c in 0..stride {
                let v = if matches!(c, 0 | 2) {
                    input[p + c].wrapping_sub(input[p + 1])
                } else {
                    input[p + c]
                };
                out[c * n + i] = v.wrapping_sub(prev[c]);
                prev[c] = v;
            }
        }
    }
}

fn split(data: &[u8], inverse: bool) -> Option<Vec<u8>> {
    let h = data.get(..18)?;
    if h[1] != 0 || !matches!(h[2], 2 | 10) || !matches!(h[16], 24 | 32) {
        return None;
    }
    let start = 18 + h[0] as usize;
    let mut remain = (u16::from_le_bytes([h[12], h[13]]) as usize)
        .checked_mul(u16::from_le_bytes([h[14], h[15]]) as usize)?;
    if remain == 0 || remain > data.len().checked_mul(128)? {
        return None;
    }
    let stride = h[16] as usize / 8;
    let mut pos = start;
    let mut samples = Vec::new();
    let mut out = data.get(..start)?.to_vec();
    let mut bytes = 0;
    if h[2] == 10 {
        while remain > 0 {
            let tag = *data.get(pos)?;
            pos += 1;
            let n = (tag & 127) as usize + 1;
            remain = remain.checked_sub(n)?;
            let len = if tag >= 128 { stride } else { n * stride };
            bytes += len;
            if !inverse {
                out.push(tag);
                samples.extend_from_slice(data.get(pos..pos + len)?);
                pos += len;
            }
        }
    } else {
        bytes = remain.checked_mul(stride)?;
    }
    let end = start
        + (if inverse {
            pos - start
        } else {
            out.len() - start
        })
        + bytes;
    if end > data.len() {
        return None;
    }
    if inverse {
        samples.resize(bytes, 0);
        move_channels(&data[pos..end], &mut samples, stride, true);
        let mut offset = 0;
        for &tag in &data[start..pos] {
            out.push(tag);
            let len = if tag >= 128 {
                stride
            } else {
                (tag as usize + 1) * stride
            };
            out.extend_from_slice(&samples[offset..offset + len]);
            offset += len;
        }
        out.extend_from_slice(&samples[offset..]);
    } else {
        let src = if h[2] == 10 {
            &samples[..]
        } else {
            &data[start..end]
        };
        let offset = out.len();
        out.resize(end, 0);
        move_channels(src, &mut out[offset..], stride, false);
    }
    out.extend_from_slice(&data[end..]);
    Some(out)
}

pub(super) fn eligible(entries: &[Entry]) -> bool {
    let mut sum = 0u64;
    let mut found = false;
    for e in entries.iter().filter(|e| !e.coded) {
        sum = sum.saturating_add(e.size);
        found |= pixel_format(&e.name) == Some(image::ImageFormat::Tga);
    }
    found && sum <= LIMIT as u64
}

pub(super) fn pack(data: &[u8], entries: &[Entry], job: &Job) -> Result<Option<Vec<u8>>, String> {
    if !eligible(entries) {
        return Ok(None);
    }
    let mut plain = Vec::new();
    let mut pos = 0;
    let mut hits = 0;
    for e in entries.iter().filter(|e| !e.coded) {
        job.check()?;
        let end = pos + e.size as usize;
        let bytes = data.get(pos..end).ok_or(BAD)?;
        if let Some(planes) = (pixel_format(&e.name) == Some(image::ImageFormat::Tga))
            .then(|| split(bytes, false))
            .flatten()
        {
            plain.push(1);
            plain.extend_from_slice(&planes);
            hits += 1;
        } else {
            plain.push(0);
            plain.extend_from_slice(bytes);
        }
        pos = end;
    }
    if hits == 0 {
        return Ok(None);
    }
    job.check()?;
    let body = xz_compress(&plain)?;
    job.log(format!("TGA 分离 {hits} 张，候选 {} B", body.len()));
    Ok(Some(body))
}

pub(super) fn unpack(body: &[u8], entries: &[Entry]) -> Result<Vec<u8>, String> {
    if !eligible(entries) {
        return Err(BAD.into());
    }
    let mut files = entries.iter().filter(|e| !e.coded);
    let total = files.clone().map(|e| e.size as usize + 1).sum::<usize>();
    let stream = xz2::stream::Stream::new_stream_decoder(64 << 20, 0).map_err(|_| BAD)?;
    let mut decoder = xz2::read::XzDecoder::new_stream(body, stream);
    let mut raw = Vec::new();
    (&mut decoder)
        .take(total as u64 + 1)
        .read_to_end(&mut raw)
        .map_err(|_| BAD)?;
    if raw.len() != total || decoder.total_in() != body.len() as u64 {
        return Err(BAD.into());
    }
    let mut out = Vec::new();
    let mut pos = 0;
    for e in &mut files {
        let end = pos + 1 + e.size as usize;
        let bytes = &raw[pos + 1..end];
        match raw[pos] {
            0 => out.extend_from_slice(bytes),
            1 if pixel_format(&e.name) == Some(image::ImageFormat::Tga) => {
                out.extend_from_slice(&split(bytes, true).ok_or(BAD)?)
            }
            _ => return Err(BAD.into()),
        }
        pos = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packet_layout_id_padding_and_invalid_runs() {
        for kind in [2, 10] {
            for depth in [24u8, 32] {
                let mut data = vec![0u8; 18];
                data[0] = 3;
                data[2] = kind;
                data[12] = 2;
                data[14] = 2;
                data[16] = depth;
                data[17] = 0x28;
                data.extend(b"abc");
                let width = depth / 8;
                if kind == 10 {
                    data.push(129);
                    data.extend(0..width);
                    data.push(1);
                    data.extend(10..10 + 2 * width);
                } else {
                    data.extend(0..4 * width);
                }
                assert!(split(&data[..data.len() - 1], false).is_none());
                data.extend(b"footer and extra bytes");
                let planes = split(&data, false).unwrap();
                assert_eq!(split(&planes, true).unwrap(), data);
                if kind == 10 {
                    data[21] = 132;
                    assert!(split(&data, false).is_none());
                }
            }
        }
    }
}
