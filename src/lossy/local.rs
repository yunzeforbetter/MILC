// SPDX-License-Identifier: Apache-2.0
//! Perceptual input shaping and in-encoder rate control for lossy WebP.
use super::codec::{self, Trial};
use super::{restore, visual_score, Frame, Job, QualityFloor, RgbaImage};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    Stroke,
    Contour,
    Texture,
    Smooth,
}
use Region::*;

fn rgba(img: &RgbaImage, i: usize) -> &[u8] {
    &img.px[i * 4..][..4]
}

pub(super) fn luma(p: &[u8]) -> i32 {
    (77 * p[0] as i32 + 150 * p[1] as i32 + 29 * p[2] as i32 + 128) >> 8
}

// Detect narrow bright/dark ridges in visible colour
// channels and opacity. A single step edge is not a stroke.
fn classify(img: &RgbaImage) -> Vec<Region> {
    let (w, h) = (img.w as usize, img.h as usize);
    let samples: Vec<_> = img
        .px
        .chunks_exact(4)
        .map(|p| {
            let visible = |v: u8| ((v as i32 - 128) * p[3] as i32 / 255) as i16;
            [visible(p[0]), visible(p[1]), visible(p[2]), p[3] as i16]
        })
        .collect();
    let mut map = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut peak = 0;
            let mut stroke = false;
            let mut alpha = 0;
            for (step, lo, hi) in [(1, x, w - 1 - x), (w, y, h - 1 - y)] {
                for (c, &v) in samples[i].iter().enumerate() {
                    let left = v - samples[i - step * lo.min(1)][c];
                    let right = v - samples[i + step * hi.min(1)][c];
                    let change = left.abs().max(right.abs());
                    peak = peak.max(change);
                    if c == 3 {
                        alpha = alpha.max(change);
                    }
                    if lo > 0 && hi > 0 && change >= 40 {
                        let a = v - samples[i - step * lo.min(2)][c];
                        let b = v - samples[i + step * hi.min(2)][c];
                        stroke |= (left.max(a) >= 52 && right.max(b) >= 52)
                            || (left.min(a) <= -52 && right.min(b) <= -52);
                    }
                }
            }
            map.push(if stroke {
                Stroke
            } else if peak >= 40 || alpha >= 12 {
                Contour
            } else if peak >= 8 {
                Texture
            } else {
                Smooth
            });
        }
    }
    map
}

// Shrink the high-pass residual towards a four-neighbour predictor. Only
// neighbours with comparable coverage participate. Cap the *visible* change
// per channel and attenuate corrections near sharp transitions.
fn prepare(input: &RgbaImage, base: &RgbaImage, map: &[Region], q: u8, strength: i32) -> RgbaImage {
    let (w, h) = (input.w as usize, input.h as usize);
    let mut out = input.clone();
    let scale = (112 - q as i32).clamp(12, 48) * strength / 4;
    for (i, (&kind, dst)) in map.iter().zip(out.px.chunks_exact_mut(4)).enumerate() {
        let p = rgba(input, i);
        if p[3] == 0 {
            if strength > 0 {
                dst[..3].fill(128);
            }
            continue;
        }
        if kind == Stroke {
            continue;
        }
        let reconstructed = rgba(base, i);
        if strength == 0 {
            // Project a fraction of the first encode's chroma error onto
            // the source. Leave the luma component out of the correction.
            let dy = luma(reconstructed) - luma(p);
            let cap = [0, 1, 4, 2][kind as usize];
            for c in 0..3 {
                let dc = (reconstructed[c] as i32 - p[c] as i32 - dy) / 3;
                dst[c] = (p[c] as i32 + dc.clamp(-cap, cap)).clamp(0, 255) as u8;
            }
            continue;
        }
        let x = i % w;
        let y = i / w;
        let adjacent = [
            i - usize::from(x > 0),
            i + usize::from(x + 1 < w),
            i - w * usize::from(y > 0),
            i + w * usize::from(y + 1 < h),
        ];
        let (cap, weight) = match kind {
            Stroke => unreachable!(),
            Contour => (1, 2),
            Texture => (6, 5),
            Smooth => (2, 6),
        };
        let mut delta = [0i32; 3];
        let mut n = 0;
        for j in adjacent {
            let v = rgba(input, j);
            if p[3].abs_diff(v[3]) > 24 || v[3] == 0 || (luma(p) - luma(v)).abs() > 32 {
                continue;
            }
            for c in 0..3 {
                delta[c] += v[c] as i32 - p[c] as i32;
            }
            n += 1;
        }
        if n < 2 {
            continue;
        }
        let denom = 32 * i32::from(p[3]).max(32);
        let bound = ((cap * scale * 255 + denom / 2) / denom).min(14);
        for c in 0..3 {
            let d = delta[c];
            // When the first encode already smoothed a sample, avoid
            // adding another correction in the same direction.
            if strength == 1 && d * (reconstructed[c] as i32 - p[c] as i32) > 0 {
                continue;
            }
            let change = ((d.abs() * weight * scale + n * 128) / (n * 256)).min(bound);
            dst[c] = (i32::from(p[c]) + d.signum() * change).clamp(0, 255) as u8;
        }
    }
    out
}

#[derive(Default, Clone, Copy)]
struct Errors {
    n: u64,
    colour: u64,
    detail: u64,
}

impl Errors {
    fn add(&mut self, p: &[u8], v: &[u8], edge: u32) {
        self.n += 1;
        let sum: u64 = (0..3).map(|c| p[c].abs_diff(v[c]) as u64).sum();
        self.colour += sum * p[3] as u64;
        self.detail += edge as u64;
    }
}

// Alpha is equal between both candidates. With exact alpha the visible
// error is independent of the background. Compare gradient errors as well
// as colour, independently in each class and in each spatial tile.
fn safe(src: &RgbaImage, base: &RgbaImage, trial: &RgbaImage, map: &[Region]) -> bool {
    let (w, h) = (src.w as usize, src.h as usize);
    let mut totals = [[Errors::default(); 4]; 2];
    let err = |i: usize, b: &RgbaImage| {
        let p = rgba(src, i);
        let v = rgba(b, i);
        (luma(v) - 128) * v[3] as i32 - (luma(p) - 128) * p[3] as i32
    };
    for top in (0..h).step_by(16) {
        for left in (0..w).step_by(16) {
            let mut tiles = [[Errors::default(); 4]; 2];
            for y in top..(top + 16).min(h) {
                for x in left..(left + 16).min(w) {
                    let i = y * w + x;
                    let p = rgba(src, i);
                    if rgba(base, i)[3] != rgba(trial, i)[3] {
                        return false;
                    }
                    if p[3] == 0 {
                        continue;
                    }
                    let k = map[i] as usize;
                    if map[i] == Stroke && err(i, trial).abs() > err(i, base).abs() + 18 * 255 {
                        return false;
                    }
                    for (j, img) in [base, trial].into_iter().enumerate() {
                        let e = err(i, img);
                        let mut grad = 0;
                        if x > 0 {
                            grad += e.abs_diff(err(i - 1, img));
                        }
                        if y > 0 {
                            grad += e.abs_diff(err(i - w, img));
                        }
                        tiles[j][k].add(p, rgba(img, i), grad);
                        totals[j][k].add(p, rgba(img, i), grad);
                    }
                }
            }
            for k in 0..4 {
                let (a, b) = (tiles[0][k], tiles[1][k]);
                // A few isolated samples fluctuate more than a whole tile.
                let slack = ([2, 3, 4, 2][k] * a.n + 14 * a.n.isqrt()) * 255;
                if b.colour > a.colour + 3 * slack || b.detail > a.detail + 2 * slack {
                    return false;
                }
            }
        }
    }
    for k in 0..4 {
        let (a, b) = (totals[0][k], totals[1][k]);
        // Per-channel allowance in hundredths of an 8-bit sample.
        let slack = [20, 30, 65, 25][k] * a.n.max(8) * 255 / 100;
        if b.colour > a.colour + 3 * slack || b.detail > a.detail + 2 * slack {
            return false;
        }
    }
    true
}

// Only parse RIFFs produced here by libwebp. Keep the original lossless
// alpha stream and replace the final VP8 colour chunk. Decline unexpected
// layouts, including extra metadata, instead of rewriting them.
pub(super) fn colour_offset(bytes: &[u8]) -> Option<usize> {
    if bytes.get(..4)? != b"RIFF" || bytes.get(8..12)? != b"WEBP" {
        return None;
    }
    let size =
        |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize);
    if size(4)? != bytes.len() - 8 {
        return None;
    }
    let mut pos = 12usize;
    for tag in [b"VP8X", b"ALPH", b"VP8 "] {
        if bytes.get(pos..pos + 4)? != tag {
            return None;
        }
        let len = size(pos + 4)?;
        let end = pos.checked_add(8)?.checked_add(len)?.checked_add(len & 1)?;
        if tag == b"VP8 " {
            return (end == bytes.len()).then_some(pos);
        }
        if end > bytes.len() {
            return None;
        }
        pos = end;
    }
    None
}

fn reuse_alpha(base: &[u8], candidate: Vec<u8>) -> Option<Vec<u8>> {
    if base.get(12..16)? == b"VP8 " && candidate.get(12..16)? == b"VP8 " {
        return Some(candidate);
    }
    let prefix = &base[..colour_offset(base)?];
    join_alpha(prefix, &candidate)
}

pub(super) fn join_alpha(prefix: &[u8], candidate: &[u8]) -> Option<Vec<u8>> {
    let colour = &candidate[colour_offset(candidate)?..];
    let mut bytes = Vec::with_capacity(prefix.len() + colour.len());
    bytes.extend_from_slice(prefix);
    bytes.extend_from_slice(colour);
    let size = u32::try_from(bytes.len() - 8).ok()?;
    bytes[4..8].copy_from_slice(&size.to_le_bytes());
    Some(bytes)
}

// Raster order, including partial macroblocks. Coverage and error are
// computed from the original and the fixed baseline, never from a trial.
fn rate_zones(src: &RgbaImage, base: &RgbaImage, map: &[Region]) -> Vec<u8> {
    let (w, h) = (src.w as usize, src.h as usize);
    let mut zones = Vec::with_capacity(w.div_ceil(16) * h.div_ceil(16));
    for top in (0..h).step_by(16) {
        for left in (0..w).step_by(16) {
            let mut counts = [0; 4];
            let (mut coverage, mut err, mut n) = (0, 0, 0);
            for y in top..(top + 16).min(h) {
                for x in left..(left + 16).min(w) {
                    let i = y * w + x;
                    let p = rgba(src, i);
                    let a = i32::from(p[3]);
                    n += 1;
                    coverage += a;
                    err += a * (luma(p) - luma(rgba(base, i))).abs();
                    if a > 40 {
                        counts[map[i] as usize] += 1;
                    }
                }
            }
            zones.push(if coverage < 96 * n {
                3
            } else if counts[Stroke as usize] * 12 > n
                || counts[Contour as usize] * 3 > n
                || err > coverage * 7
            {
                0
            } else if counts[Texture as usize] * 3 > n {
                2
            } else {
                1
            });
        }
    }
    zones
}

pub(super) fn refine(
    frame: &mut Frame,
    img: &RgbaImage,
    input: &RgbaImage,
    floor: QualityFloor,
    effort: i32,
    job: &Job,
    options: Option<&mut super::joint::Choices>,
) -> Result<(), String> {
    let Some(q) = frame.webp_q else { return Ok(()) };
    if img.w.min(img.h) < 64 || img.w as u64 * img.h as u64 > 1_048_576 {
        return Ok(());
    }
    job.check()?;
    let Ok(base) = restore(&frame.bytes, img.w, img.h) else {
        return Ok(());
    };
    if base.px == img.px {
        return Ok(());
    }
    let score = visual_score(img, &base);
    let map = classify(img);
    let mut baseline_scores = None;
    let zones = rate_zones(img, &base, &map);
    let transparent = input.px.chunks_exact(4).any(|p| p[3] < 255);
    // Evaluate the previous strategy first, then use its winner as an
    // additional anchor. Neither pass can relax the original quality guard.
    let mut best_visible = score;
    let mut best_scores = None;
    let mut shaping_scores = None;
    let mut anchor = None;
    for internal in [false, true] {
        if !job.local_quality {
            break;
        }
        if !internal && job.local_fast {
            continue;
        }
        let mut candidates = Vec::with_capacity(4);
        let mut offer = |candidate: Result<Vec<u8>, String>, quality, label| {
            if let Some(bytes) = candidate.ok().and_then(|b| reuse_alpha(&frame.bytes, b)) {
                if bytes.len() < frame.bytes.len() {
                    candidates.push(Frame {
                        bytes,
                        webp_q: Some(quality),
                        label,
                    });
                }
            }
        };
        if !internal {
            let mono = input
                .px
                .chunks_exact(4)
                .all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]));
            let extra = if mono {
                Some((1, q, 30))
            } else if img.w as u64 * img.h as u64 <= super::GUARD_AREA && q < 100 {
                Some((2, q + 1, 50))
            } else {
                None
            };
            for (strength, quality, shaping) in [(2, q, 50), (1, q, 50), (0, q, 50)]
                .into_iter()
                .chain(extra)
            {
                job.check()?;
                let prepared = prepare(input, &base, &map, q, strength);
                if prepared.px != input.px {
                    offer(
                        codec::encode(
                            &prepared,
                            quality,
                            effort,
                            false,
                            Trial::ReuseAlpha(shaping),
                        ),
                        quality,
                        "WebP 局部感知质量",
                    );
                }
            }
        } else {
            if transparent {
                job.check()?;
                offer(
                    codec::encode(input, q, effort, false, Trial::Segments(&zones)),
                    q,
                    "WebP 局部感知质量·量化分段",
                );
            }
            if zones.iter().any(|&z| z != 0) {
                let strengths: &[u8] = if transparent { &[18] } else { &[10, 18] };
                for &strength in strengths {
                    job.check()?;
                    offer(
                        codec::encode(input, q, effort, false, Trial::Weighted(&zones, strength)),
                        q,
                        "WebP 局部感知质量·码率权重",
                    );
                }
            }
        }
        candidates.sort_by_key(|f| f.bytes.len());
        for candidate in candidates {
            job.check()?;
            let Ok(test) = restore(&candidate.bytes, img.w, img.h) else {
                continue;
            };
            let s = visual_score(img, &test);
            if s < best_visible
                || floor.visible.is_some_and(|goal| s < goal)
                || !safe(img, &base, &test, &map)
            {
                continue;
            }
            if crate::NATIVE_CODECS {
                use crate::native::s2_scores;
                let Some(before) =
                    *baseline_scores.get_or_insert_with(|| s2_scores(img, &base, None))
                else {
                    break;
                };
                let Some(after) = s2_scores(img, &test, floor.s2.map(f64::from)) else {
                    continue;
                };
                if !within_score_limit(before, after)
                    || best_scores.is_some_and(|old| !within_score_limit(old, after))
                {
                    continue;
                }
                best_scores = Some(after);
            } else if floor.s2.is_some() {
                continue;
            }
            best_visible = s;
            if !internal {
                shaping_scores = best_scores;
            }
            if options.is_some() && anchor.is_none() {
                anchor = Some(std::mem::take(&mut frame.bytes));
            }
            *frame = candidate;
            break;
        }
    }
    if let Some(row) = options {
        use crate::native::s2_scores;
        let before = *baseline_scores.get_or_insert_with(|| s2_scores(img, &base, None));
        let Some(before) = before else { return Ok(()) };
        let current = best_scores.unwrap_or(before);
        let allowed = |scores| {
            within_score_limit(before, scores)
                && shaping_scores.is_none_or(|s| within_score_limit(s, scores))
                && within_score_limit(current, scores)
        };
        if score >= best_visible && allowed(before) {
            if let Some(bytes) = anchor {
                row.offer(bytes, current, before);
            }
        }
        // Only the selected block solution pays for a quality upgrade.
        // Reuse all four guards and the very first region map on both probes.
        for (quality, trial) in [
            (q, Trial::Weighted(&zones, 36)),
            (q.saturating_sub(1), Trial::ReuseAlpha(50)),
        ] {
            job.check()?;
            let Ok(encoded) = codec::encode(input, quality, effort, false, trial) else {
                continue;
            };
            let Some(bytes) = reuse_alpha(&frame.bytes, encoded) else {
                continue;
            };
            if bytes == frame.bytes || bytes.len() > frame.bytes.len() + frame.bytes.len() / 10 {
                continue;
            }
            let Ok(test) = restore(&bytes, img.w, img.h) else {
                continue;
            };
            if visual_score(img, &test) < best_visible || !safe(img, &base, &test, &map) {
                continue;
            }
            if let Some(after) = s2_scores(img, &test, floor.s2.map(f64::from)) {
                if allowed(after) {
                    row.offer(bytes, current, after);
                }
            }
        }
    }
    Ok(())
}

fn within_score_limit(before: [f64; 4], after: [f64; 4]) -> bool {
    after
        .into_iter()
        .zip(before)
        .all(|(new, old)| new.is_finite() && old.is_finite() && new + 0.5 >= old)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lossy::{append, next, webp};

    fn gray(w: u32, h: u32, v: u8) -> RgbaImage {
        RgbaImage {
            w,
            h,
            px: [v, v, v, 255].repeat((w * h) as usize),
        }
    }

    #[test]
    fn rate_map_respects_coverage_detail_and_partial_blocks() {
        let mut image = gray(49, 17, 123);
        let mut base = image.clone();
        let mut regions = vec![Smooth; 49 * 17];
        for (i, kind) in regions.iter_mut().enumerate() {
            match (i / 49 / 16, i % 49 / 16) {
                (0, 0) => *kind = Stroke,
                (0, 1) => *kind = Texture,
                (0, 3) => image.px[4 * i + 3] = 64,
                (1, 0) => *kind = Contour,
                (1, 2) => base.px[4 * i..4 * i + 3].fill(131),
                (1, 3) => *kind = Texture,
                _ => {}
            }
        }
        assert_eq!(
            rate_zones(&image, &base, &regions),
            [0, 2, 1, 3, 0, 1, 0, 2]
        );
    }

    #[test]
    fn distinguish_ridge_from_step_texture_and_ramp() {
        let mut img = gray(16, 1, 128);
        for (i, v) in [
            128, 128, 240, 128, 128, 128, 200, 200, 200, 200, 200, 212, 200, 200, 201, 202,
        ]
        .into_iter()
        .enumerate()
        {
            img.px[4 * i..4 * i + 3].fill(v);
        }
        let kinds = classify(&img);
        assert_eq!(kinds[2], Stroke);
        assert_eq!(kinds[6], Contour);
        assert_eq!(kinds[11], Texture);
        assert_eq!(kinds[14], Smooth);
        let mut vertical = img.clone();
        vertical.w = 1;
        vertical.h = 16;
        assert_eq!(classify(&vertical), kinds);
        assert_eq!(classify(&gray(1, 1, 55)), [Smooth]);
        let mut thin = gray(5, 1, 128);
        thin.px[11] = 0;
        assert_eq!(classify(&thin)[2], Stroke);
        thin.px[8..11].fill(255);
        assert_eq!(classify(&thin)[2], Stroke);
    }

    #[test]
    fn precision_caps_and_alpha_are_region_specific() {
        let mut input = gray(5, 5, 112);
        input.px[48..51].fill(128);
        for (region, expected) in [(Stroke, 128), (Contour, 127), (Texture, 125), (Smooth, 127)] {
            let out = prepare(&input, &input, &[region; 25], 80, 2);
            assert_eq!(rgba(&out, 12), &[expected, expected, expected, 255]);
        }
        let mut base = input.clone();
        base.px[48..51].fill(120);
        let out = prepare(&input, &base, &[Texture; 25], 80, 1);
        assert_eq!(rgba(&out, 12), rgba(&input, 12));
        for (i, p) in input.px.chunks_exact_mut(4).enumerate() {
            p[3] = [0, 1, 80, 254, 255][i % 5];
        }
        for strength in 0..=2 {
            let out = prepare(&input, &base, &classify(&input), 80, strength);
            assert!(out
                .px
                .chunks_exact(4)
                .zip(input.px.chunks_exact(4))
                .all(|(a, b)| a[3] == b[3]));
        }
    }

    #[test]
    fn reject_locally_damaged_stroke_even_if_global_score_is_unchanged() {
        let mut src = gray(101, 99, 255);
        let i = 101 * 47 + 56;
        src.px[4 * i..4 * i + 3].fill(0);
        let mut damaged = src.clone();
        damaged.px[4 * i..4 * i + 3].fill(255);
        assert_eq!(visual_score(&src, &damaged), 100);
        assert!(!safe(&src, &src, &damaged, &classify(&src)));
        let mut alpha = src.clone();
        alpha.px[3] = 254;
        assert!(!safe(&src, &src, &alpha, &classify(&src)));
        assert!(safe(&src, &src, &src, &classify(&src)));
    }

    #[test]
    fn reject_banding_in_a_partial_tile() {
        let src = gray(129, 131, 126);
        let mut changed = src.clone();
        for y in 128..131 {
            for x in 112..128 {
                let i = 4 * (y * 129 + x);
                changed.px[i..i + 3].fill(136);
            }
        }
        assert_eq!(visual_score(&src, &changed), 100);
        assert!(!safe(&src, &src, &changed, &classify(&src)));
    }

    #[test]
    fn reuse_alpha_matches_full_encode_and_rejects_bad_chunks() {
        let mut image = gray(73, 67, 111);
        for (i, p) in image.px.chunks_exact_mut(4).enumerate() {
            p[3] = (i % 7 * 41) as u8;
        }
        let base = webp(&image, 80, 4, false).unwrap();
        for (i, p) in image.px.chunks_exact_mut(4).enumerate() {
            p[0] = (i * 103) as u8;
        }
        let raw = codec::encode(&image, 81, 4, false, Trial::ReuseAlpha(50)).unwrap();
        let joined = reuse_alpha(&base, raw.clone()).unwrap();
        assert_eq!(joined, webp(&image, 81, 4, false).unwrap());
        assert_eq!(
            restore(&joined, 73, 67).unwrap().px,
            restore(&raw, 73, 67).unwrap().px
        );
        for n in 0..base.len() {
            assert!(colour_offset(&base[..n]).is_none());
        }
        let mut broken = base.clone();
        broken[34..38].fill(255);
        assert!(reuse_alpha(&broken, raw.clone()).is_none());
        broken = base;
        broken[30] = b'X';
        assert!(reuse_alpha(&broken, raw).is_none());
    }

    #[test]
    fn all_background_scores_are_checked() {
        assert!(within_score_limit([85.; 4], [84.5, 85., 86., 87.]));
        assert!(!within_score_limit([85.; 4], [87., 84.49, 86., 87.]));
        assert!(!within_score_limit([85.; 4], [87., 85., f64::NAN, 87.]));
    }

    #[test]
    fn local_selection_is_bounded_and_respects_exact_policy() {
        let mut img = gray(79, 77, 112);
        for (i, p) in img.px.chunks_exact_mut(4).enumerate() {
            p[..3].fill((100 + i % 23) as u8);
            p[3] = [255, 255, 210, 0, 150][(i / 79) % 5];
        }
        let mut job = Job::new();
        job.webp_method = super::super::WebpMethod::Fast;
        for (q, min, err) in [
            (0, None, 0),
            (80, None, 3),
            (100, None, 0),
            (80, Some(100), 0),
        ] {
            job.min_s2 = min;
            job.alpha_error = err;
            let mut archive = |local| {
                job.local_quality = local;
                let mut out = Vec::new();
                assert!(append(&mut out, &img, q, 100000, &job).unwrap());
                out
            };
            let a = archive(false);
            let b = archive(true);
            assert!(b.len() <= a.len());
            if q == 100 || min == Some(100) {
                assert_eq!(a, b);
            }
            let before = next(&mut a.as_slice(), img.w, img.h).unwrap();
            let after = next(&mut b.as_slice(), img.w, img.h).unwrap();
            assert!(safe(&img, &before, &after, &classify(&img)));
            assert!(visual_score(&img, &after) >= visual_score(&img, &before));
            if min == Some(100) {
                assert_eq!(img.px, after.px);
            }
        }
    }
}
