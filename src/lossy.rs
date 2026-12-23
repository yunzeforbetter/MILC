// SPDX-License-Identifier: Apache-2.0
//! Each frame has a length and CRC. Legacy WebP stays unchanged. Photo codecs
//! carry an explicit discriminator inside the checksummed payload.
use crate::{
    job::{Job, LossyCodec, WebpMethod},
    native, RgbaImage,
};
pub(crate) mod alpha;
mod codec;
pub(crate) mod joint;
mod local;
mod photo;

const HEADER_BYTES: usize = 8;
const AVIF: &[u8; 4] = b"AV1C";
const JXL: &[u8; 4] = b"JXLC";

fn method(img: &RgbaImage, policy: WebpMethod) -> i32 {
    match policy {
        WebpMethod::Fast => 4,
        WebpMethod::Auto
            if img.w as u64 * img.h as u64 <= 65536
                || img.px.chunks_exact(4).any(|p| p[3] != 255) =>
        {
            4
        }
        _ => 6,
    }
}

fn webp(img: &RgbaImage, quality: u8, effort: i32, lossless: bool) -> Result<Vec<u8>, String> {
    codec::encode(img, quality, effort, lossless, codec::Trial::Standard)
}

pub(crate) fn restore(encoded: &[u8], w: u32, h: u32) -> Result<RgbaImage, String> {
    if let Some(b) = encoded.strip_prefix(AVIF) {
        return native::decode(b, w, h, true);
    }
    if let Some(b) = encoded.strip_prefix(JXL) {
        return native::decode(b, w, h, false);
    }
    codec::decode(encoded, w, h)
}

fn error(a: &RgbaImage, b: &RgbaImage) -> u64 {
    a.px.iter()
        .zip(&b.px)
        .map(|(&x, &y)| (x as i32 - y as i32).pow(2) as u64)
        .sum()
}

#[derive(Clone, Copy, Debug)]
struct VisualProfile {
    area: u64,
    edge_ratio: f32,
    gradient: f32,
    alpha_edges: f32,
}

const GUARD_AREA: u64 = 512 * 512;

fn composite(px: &[u8], channel: usize, bg: f32) -> f32 {
    let alpha = px[3] as f32 / 255.0;
    px[channel] as f32 * alpha + bg * (1.0 - alpha)
}

fn composite_luma(px: &[u8], bg: f32) -> f32 {
    0.299 * composite(px, 0, bg) + 0.587 * composite(px, 1, bg) + 0.114 * composite(px, 2, bg)
}

/// Cheap content analysis used only to protect small/high-frequency graphics.
/// Inspect adjacent pixels, including thin one-pixel strokes, only up to GUARD_AREA.
fn profile(img: &RgbaImage) -> VisualProfile {
    let area = img.w as u64 * img.h as u64;
    let w = img.w as usize;
    let h = img.h as usize;
    let mut samples = 0u64;
    let mut edges = 0u64;
    let mut alpha_edges = 0u64;
    let mut gradient = 0.0f32;
    let mut y = 0usize;
    while y < h {
        let mut x = 0usize;
        while x < w {
            let i = (y * w + x) * 4;
            let p = &img.px[i..i + 4];
            let a = composite_luma(p, 127.5);
            if x + 1 < w {
                let q = &img.px[(y * w + x + 1) * 4..][..4];
                let d = (a - composite_luma(q, 127.5)).abs();
                gradient += d;
                edges += u64::from(d > 18.0);
                alpha_edges += u64::from((p[3] as i16 - q[3] as i16).unsigned_abs() > 12);
            }
            if y + 1 < h {
                let q = &img.px[((y + 1) * w + x) * 4..][..4];
                let d = (a - composite_luma(q, 127.5)).abs();
                gradient += d;
                edges += u64::from(d > 18.0);
                alpha_edges += u64::from((p[3] as i16 - q[3] as i16).unsigned_abs() > 12);
            }
            samples += u64::from(x + 1 < w) + u64::from(y + 1 < h);
            x += 1;
        }
        y += 1;
    }
    let denom = samples.max(1) as f32;
    VisualProfile {
        area,
        edge_ratio: edges as f32 / denom,
        gradient: gradient / denom,
        alpha_edges: alpha_edges as f32 / denom,
    }
}

/// Return a bounded visual score in the same 0..100 range as the UI quality
/// controls. This deliberately uses colour and edge error, which catches the
/// ringing and contour damage that a channel-only MAE can miss on icons.
fn visual_score(a: &RgbaImage, b: &RgbaImage) -> u8 {
    if a.w != b.w || a.h != b.h || a.px.len() != b.px.len() {
        return 0;
    }
    if a.px == b.px {
        return 100;
    }
    let w = a.w as usize;
    let h = a.h as usize;
    let mut samples = 0u64;
    let mut colour = 0.0f32;
    let mut edge = 0.0f32;
    let mut alpha = 0.0f32;
    let mut y = 0usize;
    while y < h {
        let mut x = 0usize;
        while x < w {
            let i = (y * w + x) * 4;
            let a0 = &a.px[i..i + 4];
            let b0 = &b.px[i..i + 4];
            for bg in [0.0f32, 255.0] {
                colour += (0..3)
                    .map(|c| (composite(a0, c, bg) - composite(b0, c, bg)).abs())
                    .sum::<f32>()
                    / 6.0;
            }
            alpha += a0[3].abs_diff(b0[3]) as f32;
            if x + 1 < w {
                let an = &a.px[(y * w + x + 1) * 4..][..4];
                let bn = &b.px[(y * w + x + 1) * 4..][..4];
                for bg in [0.0f32, 255.0] {
                    edge += ((composite_luma(a0, bg) - composite_luma(an, bg))
                        - (composite_luma(b0, bg) - composite_luma(bn, bg)))
                    .abs()
                        / 2.0;
                }
            }
            if y + 1 < h {
                let an = &a.px[((y + 1) * w + x) * 4..][..4];
                let bn = &b.px[((y + 1) * w + x) * 4..][..4];
                for bg in [0.0f32, 255.0] {
                    edge += ((composite_luma(a0, bg) - composite_luma(an, bg))
                        - (composite_luma(b0, bg) - composite_luma(bn, bg)))
                    .abs()
                        / 2.0;
                }
            }
            samples += 1;
            x += 1;
        }
        y += 1;
    }
    let n = samples.max(1) as f32;
    let colour = (100.0 * (1.0 - colour / n / 40.0)).clamp(0.0, 100.0);
    let edge = (100.0 * (1.0 - edge / n / 50.0)).clamp(0.0, 100.0);
    let alpha = (100.0 * (1.0 - alpha / n / 32.0)).clamp(0.0, 100.0);
    let rgb_score = 0.7 * colour + 0.3 * edge;
    rgb_score.min(alpha).round().clamp(0.0, 100.0) as u8
}

fn visual_target(q: u8, p: VisualProfile) -> u8 {
    // The visible-error score is calibrated against SSIMULACRA2 on the local
    // UI corpus. High-quality Q80 frames land near 92 on this scale, while
    // Q100 frames land near 95. This keeps the guard in the high-quality lossy
    // region and avoids turning every difficult icon into a lossless frame.
    let mut target = 80u16 + q as u16 * 15 / 100;
    if p.area <= GUARD_AREA {
        target += 1;
    }
    if p.edge_ratio >= 0.24 || p.gradient >= 20.0 {
        target += 2;
    } else if p.edge_ratio >= 0.14 || p.gradient >= 12.0 {
        target += 1;
    }
    if p.alpha_edges >= 0.05 {
        target += 1;
    }
    target.min(98) as u8
}

fn guarded(p: VisualProfile) -> bool {
    // Small size alone is not enough to spend the extra encode passes. Guard
    // images with dense contours, strong gradients, or frequent alpha edges.
    p.edge_ratio >= 0.12 || p.gradient >= 7.5 || p.alpha_edges >= 0.02
}

// The visual floor and the user's S2 floor are independent. Apply both to
// every replacement, including automatic codec/effort changes.
#[derive(Clone, Copy, Default)]
struct QualityFloor {
    visible: Option<u8>,
    s2: Option<u8>,
}

impl QualityFloor {
    fn accepts(self, img: &RgbaImage, candidate: &RgbaImage, score: Option<u8>) -> bool {
        self.visible
            .is_none_or(|goal| score.unwrap_or_else(|| visual_score(img, candidate)) >= goal)
            && self.s2.is_none_or(|min| native::meets(img, candidate, min))
    }
}

struct Frame {
    bytes: Vec<u8>,
    label: &'static str,
    // Only a lossy WebP has a usable search point for the local pass.
    webp_q: Option<u8>,
}

fn smaller_limit(best: &Option<Frame>, limit: usize) -> usize {
    best.as_ref().map_or(limit, |f| f.bytes.len())
}

// Only the lossy policy may canonicalize invisible RGB. All partially visible
// pixels and all alpha bytes must survive exactly, even with --alpha-error.
fn try_exact(
    best: &mut Option<Frame>,
    img: &RgbaImage,
    limit: usize,
    job: &Job,
) -> Result<(), String> {
    let mut normalized = None;
    if job.min_s2 != Some(100)
        && img
            .px
            .chunks_exact(4)
            .any(|p| p[3] == 0 && p[..3] != [0; 3])
    {
        let mut visible = img.clone();
        for p in visible.px.chunks_exact_mut(4) {
            if p[3] == 0 {
                p[..3].fill(0);
            }
        }
        normalized = Some(visible);
    }
    for (reference, label) in std::iter::once((img, "WebP 无损候选"))
        .chain(normalized.as_ref().map(|v| (v, "WebP 可见像素精确保留")))
    {
        job.check()?;
        let Ok(bytes) = webp(reference, 75, 4, true) else {
            continue;
        };
        if bytes.len() >= smaller_limit(best, limit) {
            continue;
        }
        if restore(&bytes, img.w, img.h).is_ok_and(|decoded| {
            decoded.px == reference.px
                && job
                    .min_s2
                    .is_none_or(|min| native::meets(img, &decoded, min))
        }) {
            *best = Some(Frame {
                bytes,
                label,
                webp_q: None,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
fn append(
    out: &mut Vec<u8>,
    img: &RgbaImage,
    q: u8,
    original_len: usize,
    job: &Job,
) -> Result<bool, String> {
    append_options(
        out,
        img,
        q,
        original_len,
        job,
        None,
        &mut alpha::Cache::default(),
    )
}

pub(crate) fn append_options(
    out: &mut Vec<u8>,
    img: &RgbaImage,
    q: u8,
    original_len: usize,
    job: &Job,
    options: Option<&mut Vec<joint::Choices>>,
    cache: &mut alpha::Cache,
) -> Result<bool, String> {
    if img.w > 16383 || img.h > 16383 || original_len <= HEADER_BYTES {
        return Ok(false);
    }
    let limit = original_len - HEADER_BYTES;
    let policy = job.lossy_codec;
    let area = img.w as u64 * img.h as u64;
    let effort = method(img, job.webp_method);
    // Keep the original around for exact alternatives and quality scoring.
    let quantized =
        if job.alpha_error > 0 && img.px.chunks_exact(4).any(|p| !matches!(p[3], 0 | 255)) {
            let mut frame = img.clone();
            let err = job.alpha_error as u16;
            let step = 2 * err + 1;
            for p in frame.px.chunks_exact_mut(4) {
                if !matches!(p[3], 0 | 255) {
                    p[3] = (((p[3] as u16 + err) / step) * step).clamp(1, 254) as u8;
                }
            }
            Some(frame)
        } else {
            None
        };
    let input = quantized.as_ref().unwrap_or(img);
    let mut probes = cache.probes(input, job.rgb_textures);
    let first = probes.encode(q, effort)?;
    let initial_len = first.len();
    let protect = !job.lossy_budget() && area <= GUARD_AREA;
    let mut floor = QualityFloor {
        visible: None,
        s2: job.min_s2,
    };
    let auto = policy == LossyCodec::Auto;
    let tiny = area <= 65_536;
    let mut best = None;
    let mut needs_quality = false;
    let mut large_error = false;
    if protect || floor.s2.is_some() {
        let decoded = restore(&first, img.w, img.h)?;
        let first_score = protect.then(|| visual_score(img, &decoded));
        if let Some(score) = first_score {
            let content = profile(img);
            if guarded(content) || score < 60 {
                let target = visual_target(q, content);
                floor.visible = Some(target);
                large_error = score.saturating_add(12) < target;
            }
        }
        needs_quality = !floor.accepts(img, &decoded, first_score);
    }
    if !needs_quality && first.len() < limit {
        best = Some(Frame {
            bytes: first,
            label: "WebP",
            webp_q: Some(q),
        });
    } else {
        drop(first);
    }

    // Cheap lossless frames often win on tiny sprites. If the first lossy
    // frame already costs more, there is little point in increasing Q.
    let exact_first =
        (auto && tiny) || (protect && (large_error || best.is_none() && area <= 4096));
    if exact_first {
        try_exact(&mut best, img, limit, job)?;
    }
    if auto && tiny && job.webp_method == WebpMethod::Auto {
        job.check()?;
        if let Ok(fine) = probes.encode(q, 6) {
            if fine.len() < smaller_limit(&best, limit)
                && restore(&fine, img.w, img.h).is_ok_and(|x| floor.accepts(img, &x, None))
            {
                best = Some(Frame {
                    bytes: fine,
                    label: "WebP 精细",
                    webp_q: Some(q),
                });
                needs_quality = false;
            }
        }
    }

    // Use fast probes on icons and refine only the winning quality. A larger
    // frame lowers the search ceiling. A quality miss raises the lower bound.
    let can_improve = floor
        .s2
        .is_none_or(|min| min < 100 && img.w.min(img.h) >= 64 && area <= 2_097_152);
    if needs_quality
        && can_improve
        && q < 100
        && best.as_ref().is_none_or(|f| f.bytes.len() > initial_len)
    {
        let probe_effort = if tiny { 4 } else { effort };
        let mut winner = None;
        let (mut low, mut high) = (q + 1, 100u8);
        for pass in 0..6 {
            if low > high {
                break;
            }
            job.check()?;
            let trial = if pass == 0 && (floor.s2.is_some() || large_error) {
                high
            } else {
                low + (high - low) / 2
            };
            let bytes = probes.encode(trial, probe_effort)?;
            if bytes.len() >= smaller_limit(&best, limit) {
                high = trial - 1;
                continue;
            }
            let decoded = restore(&bytes, img.w, img.h)?;
            if floor.accepts(img, &decoded, None) {
                winner = Some(trial);
                best = Some(Frame {
                    bytes,
                    label: "WebP 自适应提质",
                    webp_q: Some(trial),
                });
                high = trial - 1;
            } else {
                low = trial + 1;
            }
        }
        if probe_effort != effort {
            // A method-4 miss at Q100 need not imply a method-6 miss.
            job.check()?;
            let bytes = probes.encode(winner.unwrap_or(100), effort)?;
            if bytes.len() < smaller_limit(&best, limit)
                && floor.accepts(img, &restore(&bytes, img.w, img.h)?, None)
            {
                best = Some(Frame {
                    bytes,
                    label: "WebP 精细提质",
                    webp_q: Some(winner.unwrap_or(100)),
                });
            }
        }
    }
    if best.is_none() && !exact_first && area <= GUARD_AREA && (protect || floor.s2.is_some()) {
        try_exact(&mut best, img, limit, job)?;
    }
    if !(auto && tiny)
        && policy != LossyCodec::Webp
        && native::allowed(img.w, img.h)
        && img.px.chunks_exact(4).all(|p| p[3] == 255)
    {
        // Restrict automatic selection to within ~1.5 dB of accepted WebP.
        let ceiling = match best.as_ref() {
            Some(frame) if auto => error(img, &restore(&frame.bytes, img.w, img.h)?) * 141 / 100,
            _ => u64::MAX,
        };
        for (mode, tag, label) in [
            (LossyCodec::Avif, AVIF, "AVIF"),
            (LossyCodec::Jxl, JXL, "JPEG XL"),
        ] {
            if !auto && mode != policy {
                continue;
            }
            job.check()?;
            let cap = if auto {
                smaller_limit(&best, limit)
            } else {
                limit
            };
            let Some(encoded) =
                native::photo(img, q, mode == LossyCodec::Avif, cap.saturating_sub(4))
            else {
                continue;
            };
            if encoded.len() + 4 >= cap {
                continue;
            }
            let Ok(decoded) = native::decode(&encoded, img.w, img.h, mode == LossyCodec::Avif)
            else {
                continue;
            };
            if error(img, &decoded) > ceiling || !floor.accepts(img, &decoded, None) {
                continue;
            }
            let mut bytes = Vec::with_capacity(encoded.len() + 4);
            bytes.extend_from_slice(tag);
            bytes.extend_from_slice(&encoded);
            best = Some(Frame {
                bytes,
                label,
                webp_q: None,
            });
        }
    }
    if (job.local_quality || options.is_some() || job.photo_rd)
        && !job.lossy_budget()
        && can_improve
        && q < 100
    {
        if let Some(frame) = best.as_mut() {
            let mut choices = joint::Choices::new(out.len());
            if job.local_quality || options.is_some() {
                local::refine(
                    frame,
                    img,
                    input,
                    floor,
                    effort,
                    job,
                    options.is_some().then_some(&mut choices),
                )?;
            }
            // Joint offers are relative to the previous WebP. Discard them
            // if a native frame replaces that anchor.
            let replaced = job.photo_rd && photo::refine(frame, img, floor, job)?;
            if !replaced {
                if let Some(rows) = options {
                    choices.finish(frame.bytes.len(), limit, rows);
                }
            }
        }
    }
    let Some(Frame {
        bytes: best,
        label: choice,
        ..
    }) = best
    else {
        return Ok(false);
    };
    if choice != "WebP" {
        job.log(format!("有损候选采用 {choice}，{} B", best.len()))
    }
    write_frame(out, &best)?;
    Ok(true)
}

fn write_frame(out: &mut Vec<u8>, best: &[u8]) -> Result<(), String> {
    let size = u32::try_from(best.len()).map_err(|_| "有损帧过大")?;
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&crc32fast::hash(best).to_le_bytes());
    out.extend_from_slice(best);
    Ok(())
}
pub(crate) fn take_frame<'a>(data: &mut &'a [u8]) -> Result<&'a [u8], String> {
    let header = data.get(..HEADER_BYTES).ok_or("有损帧头部截断")?;
    let size = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
    let crc = u32::from_le_bytes(header[4..].try_into().unwrap());
    let (encoded, rest) = data[HEADER_BYTES..]
        .split_at_checked(size)
        .ok_or("有损帧数据截断")?;
    if crc32fast::hash(encoded) != crc {
        return Err("有损帧校验失败".into());
    }
    *data = rest;
    Ok(encoded)
}
pub fn next(data: &mut &[u8], w: u32, h: u32) -> Result<RgbaImage, String> {
    restore(take_frame(data)?, w, h)
}

/// Detach only the exact RIFF layout produced by our encoder. Check the
/// colour decoder, including invisible RGB, before sharing any opacity.
pub(crate) fn split_texture(bytes: &[u8], w: u32, h: u32) -> Option<(Vec<u8>, RgbaImage)> {
    let pos = local::colour_offset(bytes)?;
    let mut colour = bytes[..12].to_vec();
    colour.extend_from_slice(&bytes[pos..]);
    let len = u32::try_from(colour.len() - 8).ok()?;
    colour[4..8].copy_from_slice(&len.to_le_bytes());
    let image = codec::decode(bytes, w, h).ok()?;
    let opaque = codec::decode(&colour, w, h).ok()?;
    image
        .px
        .chunks_exact(4)
        .zip(opaque.px.chunks_exact(4))
        .all(|(x, y)| x[..3] == y[..3])
        .then_some((colour, image))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32) -> RgbaImage {
        let mut px = Vec::with_capacity(w as usize * h as usize * 4);
        for y in 0..h {
            for x in 0..w {
                let v = if (x / 2 + y / 2) % 2 == 0 { 0 } else { 255 };
                px.extend_from_slice(&[v, 255 - v, v / 2, 255]);
            }
        }
        RgbaImage { w, h, px }
    }

    #[test]
    fn exact_visual_score_is_maximum() {
        let img = image(32, 32);
        assert_eq!(visual_score(&img, &img), 100);
    }

    #[test]
    fn high_frequency_profile_activates_guard() {
        let img = image(172, 172);
        let p = profile(&img);
        assert!(p.edge_ratio > 0.14 || p.gradient > 11.0);
        assert!(guarded(p));
    }

    #[test]
    fn lossless_guard_roundtrips_pixels_exactly() {
        let img = image(48, 40);
        let encoded = webp(&img, 75, 4, true).unwrap();
        let decoded = restore(&encoded, img.w, img.h).unwrap();
        assert_eq!(decoded.px, img.px);
    }

    #[test]
    fn alpha_error_reduces_visual_score() {
        let img = image(24, 24);
        let mut changed = img.clone();
        for p in changed.px.chunks_exact_mut(4) {
            p[3] = 128;
        }
        assert!(visual_score(&img, &changed) < 100);
    }

    #[test]
    fn hidden_rgb_does_not_lower_visible_score() {
        let mut img = image(24, 24);
        let mut changed = img.clone();
        for p in img.px.chunks_exact_mut(4) {
            p[3] = 0;
        }
        for p in changed.px.chunks_exact_mut(4) {
            p[..3].copy_from_slice(&[255, 17, 231]);
            p[3] = 0;
        }
        assert_eq!(visual_score(&img, &changed), 100);
        assert!(!guarded(profile(&img)));
        assert!(!guarded(profile(&changed)));
    }

    #[test]
    fn automatic_replacement_preserves_visible_floor_and_alpha() {
        let mut img = image(83, 79);
        for (i, p) in img.px.chunks_exact_mut(4).enumerate() {
            p[3] = [0, 1, 80, 192, 255][i % 5];
        }
        let mut job = Job::new();
        job.lossy_codec = LossyCodec::Auto;
        job.webp_method = WebpMethod::Auto;
        let p = profile(&img);
        assert!(guarded(p));
        for q in [0, 80, 100] {
            let mut out = Vec::new();
            assert!(append(&mut out, &img, q, 100_000, &job).unwrap());
            let decoded = next(&mut out.as_slice(), img.w, img.h).unwrap();
            assert!(visual_score(&img, &decoded) >= visual_target(q, p));
            assert!(img
                .px
                .chunks_exact(4)
                .zip(decoded.px.chunks_exact(4))
                .all(|(a, b)| a[3] == b[3]));
        }
    }

    #[test]
    fn strict_floor_survives_budget_and_does_not_discard_hidden_rgb() {
        let mut img = image(35, 41);
        for p in img.px.chunks_exact_mut(8) {
            p[3] = 0;
        }
        let mut job = Job::new();
        job.min_s2 = Some(100);
        job.set_lossy_budget(true);
        let mut out = Vec::new();
        assert!(append(&mut out, &img, 1, 50_000, &job).unwrap());
        assert_eq!(next(&mut out.as_slice(), img.w, img.h).unwrap().px, img.px);
        let saved = out.clone();
        assert!(!append(&mut out, &img, 1, HEADER_BYTES + 1, &job).unwrap());
        assert_eq!(saved, out);
    }

    #[test]
    fn exact_alternative_checks_every_partly_visible_pixel() {
        let mut img = image(48, 31);
        for (i, p) in img.px.chunks_exact_mut(4).enumerate() {
            p[0] = (i * 97) as u8;
            p[3] = [0, 0, 1, 254, 255][i % 5];
        }
        let mut best = None;
        try_exact(&mut best, &img, 20_000, &Job::new()).unwrap();
        let decoded = restore(&best.unwrap().bytes, img.w, img.h).unwrap();
        for (a, b) in img.px.chunks_exact(4).zip(decoded.px.chunks_exact(4)) {
            assert_eq!(a[3], b[3]);
            assert!(a[3] == 0 || a == b);
        }
    }

    #[cfg(feature = "native-codecs")]
    #[test]
    fn native_threshold_is_checked_even_after_adaptive_search() {
        let mut img = image(82, 77);
        for (i, p) in img.px.chunks_exact_mut(4).enumerate() {
            p[3] = (i * 47) as u8;
        }
        let mut job = Job::new();
        job.min_s2 = Some(95);
        job.webp_method = WebpMethod::Fast;
        let mut out = Vec::new();
        assert!(append(&mut out, &img, 30, 60_000, &job).unwrap());
        let decoded = next(&mut out.as_slice(), img.w, img.h).unwrap();
        assert!(native::meets(&img, &decoded, 95));
    }
}
