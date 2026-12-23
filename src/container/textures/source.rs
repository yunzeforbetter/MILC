// SPDX-License-Identifier: Apache-2.0
//! Build a separate, exact candidate before WebP changes the shared shapes.
//! Never feed reconstructed lossy samples into this table.
use super::{put, rgb, Table, MAX, NONE};
use crate::container::{
    archive_header, colour, decode_8bit, peek_dims, pixel_format, push_section, Candidate, Entry,
    Job, Level, Summary,
};
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

pub(in crate::container) fn trial(
    root: &Path,
    names: &[String],
    level: Level,
    job: &Job,
) -> Result<Option<Candidate>, String> {
    if !(2..=MAX).contains(&names.len())
        || names
            .iter()
            .any(|n| pixel_format(n) != Some(image::ImageFormat::Png))
    {
        return Ok(None);
    }
    // Reject high-cost, dense groups before constructing a patch plan.
    // A few larger sprites may accompany many small ones.
    let limit = rgb::LIMIT.min(names.len() * 16_384);
    let mut table = Table::default();
    let mut seen = HashMap::<(u32, u32, u32), Vec<usize>>::new();
    let mut refs = Vec::with_capacity(8 * names.len());
    let mut entries = Vec::with_capacity(names.len());
    let mut profiles = vec![];
    let mut total = 0u64;
    let mut area = 0usize;
    job.begin("原图形状试压", names.len() as u64);
    for (i, name) in names.iter().enumerate() {
        job.check()?;
        let path = root.join(name);
        let meta = std::fs::metadata(&path).map_err(|e| e.to_string())?;
        if meta.len() > 1 << 20 {
            return Ok(None);
        }
        let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
        let fmt = image::ImageFormat::Png;
        let Some((w, h)) = peek_dims(&bytes, fmt) else {
            return Ok(None);
        };
        if !rgb::valid(w, h) || bytes.get(24).is_none_or(|&bits| bits > 8) {
            return Ok(None);
        }
        area += (w * h) as usize;
        if area > limit {
            return Ok(None);
        }
        let Some(mut img) = decode_8bit(&bytes, fmt) else {
            return Ok(None);
        };
        if (img.w, img.h) != (w, h) {
            return Ok(None);
        }
        // A colour conversion would violate the source-sample contract.
        if job.photo_rd && colour::photo_reference(&bytes, &mut img, true) != Some(false) {
            return Ok(None);
        }
        if let Some(profile) = colour::extract(&bytes) {
            profiles.push((i, profile));
        }
        let size = bytes.len() as u64;
        total += size;
        entries.push(Entry {
            name: name.clone(),
            coded: true,
            w,
            h,
            size,
            shard: 0,
        });
        let bucket = seen.entry((w, h, crc32fast::hash(&img.px))).or_default();
        // A collision or a difference in fully transparent RGB must never
        // merge images. The compact frame representation is exact.
        let id = if let Some(&j) = bucket
            .iter()
            .find(|&&j| table.images[j].rgba().px == img.px)
        {
            j
        } else {
            let j = table.images.len();
            table.images.push(rgb::Frame::new(&img));
            table.encoded.push(&[]);
            bucket.push(j);
            j
        };
        put(&mut refs, id as u32);
        put(&mut refs, NONE);
        job.advance(1);
    }
    if table.images.len() < 2 {
        return Ok(None);
    }
    table.refs = super::super::pack_shards([refs.as_slice()].into_iter());
    let unique = table.images.len();
    let Some(body) = table.build(job, usize::MAX)? else {
        return Ok(None);
    };
    // Single-stream balanced pixel coding can win on anti-aliased icons.
    // Reuse the original samples and image order, including repeated frames.
    // PXLS carries no profile side table. Keep the RGBD candidate when
    // gamma/chromaticity information needs to survive.
    let mut balanced = if profiles.is_empty() {
        Some(super::balanced::Writer::new(false))
    } else {
        None
    };
    if let Some(writer) = &mut balanced {
        for r in refs.chunks_exact(8) {
            job.check()?;
            let index = u32::from_le_bytes(r[..4].try_into().unwrap()) as usize;
            let img = table.images[index].rgba();
            if super::balanced::noisy(&img) {
                balanced = None;
                break;
            }
            writer.add(&img, job)?;
        }
    }
    drop(table);
    let mut out = archive_header(level, 1, &entries)?;
    push_section(&mut out, b"TXTR", &body);
    let profile = colour::pack(entries.len(), profiles.into_iter());
    if !profile.is_empty() {
        push_section(&mut out, b"PCOL", &profile);
    }
    let summary = Summary {
        level,
        files: names.len(),
        coded: names.len(),
        raw: 0,
        shards: 1,
        input_bytes: total,
        output_bytes: out.len() as u64,
        elapsed: Duration::ZERO,
        png: Default::default(),
        verify: None,
    };
    let mut best = (out, summary);
    super::super::compact::refine(&mut best, job)?;
    job.log(format!(
        "原图形状 {} 张，去重后 {unique} 张，完整候选 {} B",
        names.len(),
        best.0.len()
    ));
    if let Some(writer) = balanced {
        let pixels = writer.finish();
        let mut alt = archive_header(level, 1, &entries)?;
        let tag = if level == Level::Pixel {
            b"PIXL"
        } else {
            b"PXLS"
        };
        push_section(
            &mut alt,
            tag,
            &super::super::pack_shards([pixels.as_slice()].into_iter()),
        );
        job.log(format!("原图单流候选 {} B", alt.len()));
        if alt.len() < best.0.len() {
            best.1.output_bytes = alt.len() as u64;
            best.0 = alt;
        }
    }
    Ok(Some(best))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::{encode_png, verify_archive, RgbaImage};
    #[test]
    fn source_is_exact_even_for_identical_visible_samples_and_different_hidden_rgb() {
        let dir = tempfile::tempdir().unwrap();
        let job = Job::new();
        let mut names = vec![];
        let mut img = RgbaImage {
            w: 41,
            h: 39,
            px: [41, 72, 13, 255].repeat(41 * 39),
        };
        for i in 0..32 {
            let name = format!("{i}.png");
            img.px[..4].copy_from_slice(&[0, 77, (i % 9) as u8, 0]);
            std::fs::write(dir.path().join(&name), encode_png(&img).unwrap()).unwrap();
            names.push(name);
        }
        let (arc, summary) = trial(dir.path(), &names, Level::Pixel, &job)
            .unwrap()
            .unwrap();
        assert_eq!(summary.output_bytes, arc.len() as u64);
        verify_archive(&arc, dir.path(), &job).unwrap();
        names.push("mixed.txt".to_string());
        assert!(trial(dir.path(), &names, Level::Pixel, &job)
            .unwrap()
            .is_none());
        names.pop();
        job.cancel();
        assert!(trial(dir.path(), &names, Level::Pixel, &job).is_err());
    }
}
