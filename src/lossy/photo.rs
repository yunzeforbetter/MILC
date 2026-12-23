// SPDX-License-Identifier: Apache-2.0
//! Fixed-quality search against a decoded WebP anchor, never nominal Q parity.
use super::{
    error, local::luma, native, restore, visual_score, Frame, Job, QualityFloor, RgbaImage, AVIF,
};

// Compare independent codecs tile by tile. A different transform can move
// the worst error to a nearby sample, so constrain both tile means and peaks.
// Include the left/top gradient across a tile boundary and partial edge tiles.
fn tiles_ok(img: &RgbaImage, base: &RgbaImage, test: &RgbaImage) -> bool {
    let (w, h) = (img.w as usize, img.h as usize);
    let delta = |b: &RgbaImage, i: usize| luma(&b.px[i..]) - luma(&img.px[i..]);
    for y in (0..h).step_by(16) {
        for x in (0..w).step_by(16) {
            let mut colour = [0u32; 2];
            let mut edge = [0u32; 2];
            let mut peak = [0u32; 2];
            let mut n = 0;
            for row in y..(y + 16).min(h) {
                for col in x..(x + 16).min(w) {
                    let i = 4 * (row * w + col);
                    n += 1;
                    for (j, b) in [base, test].into_iter().enumerate() {
                        let d = delta(b, i);
                        for k in i..i + 3 {
                            colour[j] += u32::from(b.px[k].abs_diff(img.px[k]));
                        }
                        peak[j] = peak[j].max(d.unsigned_abs());
                        if col > 0 {
                            edge[j] += d.abs_diff(delta(b, i - 4));
                        }
                        if row > 0 {
                            edge[j] += d.abs_diff(delta(b, i - 4 * w));
                        }
                    }
                }
            }
            if colour[1] > colour[0] + 9 * n || edge[1] > edge[0] + 6 * n || peak[1] > peak[0] + 18
            {
                return false;
            }
        }
    }
    true
}

// libavif 1.4.2, codec_aom.c, default IQ tuning of a single BT.601
// image with the bundled libaom. These are equivalence classes, not Qs
// sent to the encoder. The native version guard disables them on other SDKs.
fn iq_step(q: u8) -> usize {
    let x = usize::from(q);
    match q {
        0..=6 => 63 - x / 3,
        7..=28 => 61 - (x - 6) / 2,
        29..=53 => 50 - (3 * (x - 29) + 2) / 5,
        54..=99 => 35 - (3 * (x - 54) + 2) / 4,
        _ => 0,
    }
}

// Size limits only shrink. A rejected payload can become too large between
// two equivalent probes, so retain its size and re-evaluate the branch.
#[derive(Clone, Copy)]
enum Outcome {
    Unseen,
    TooLarge,
    BelowFloor(usize),
}
impl Outcome {
    fn raise_quality(self, cap: usize) -> Option<bool> {
        match self {
            Self::Unseen => None,
            Self::TooLarge => Some(false),
            Self::BelowFloor(n) => Some(n <= cap),
        }
    }
}

pub(super) fn refine(
    frame: &mut Frame,
    img: &RgbaImage,
    floor: QualityFloor,
    job: &Job,
) -> Result<bool, String> {
    let Some(anchor_q) = frame.webp_q else {
        return Ok(false);
    };
    let area = u64::from(img.w) * u64::from(img.h);
    if img.w.min(img.h) < 64
        || !(16_384..=2_097_152).contains(&area)
        || img.px.chunks_exact(4).any(|p| p[3] != 255)
    {
        return Ok(false);
    }
    job.check()?;
    let base = restore(&frame.bytes, img.w, img.h)?;
    let base_error = error(img, &base);
    if base_error == 0 {
        return Ok(false);
    }
    let Some([s2, ..]) = native::s2_scores(img, &base, None) else {
        return Ok(false);
    };
    // Reject rounding ties between metric builds. Preserve explicit floors.
    let goal = (s2 + 0.05).max(floor.s2.map_or(f64::NEG_INFINITY, f64::from));
    let visible = visual_score(img, &base).max(floor.visible.unwrap_or(0));
    let start = frame.bytes.len();
    let mut chosen = None;
    let mut best_sub = true;
    let neutral = img.px.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]);
    let center = native::avif_quality(anchor_q).saturating_add(4).min(100);
    // Most large savings come from 4:2:0. Skip the second sweep when
    // it is redundant on grey or would have to beat a strong first result.
    let mut probes = 0;
    let mut skipped = 0;
    let iq = native::avif_iq_steps();
    for (subsample, label) in [(true, "AVIF 4:2:0"), (false, "AVIF 4:4:4")] {
        if !subsample
            && (neutral
                || frame.bytes.len() * 100 <= start * 95
                || (job.photo_fast && chosen.is_some()))
        {
            break;
        }
        let radius = if subsample { 7 } else { 13 };
        let (mut low, mut high) = (
            center.saturating_sub(radius),
            center.saturating_add(radius).min(100),
        );
        let mut memo = [Outcome::Unseen; 101];
        let budget = match (job.photo_fast, subsample) {
            (true, true) => 3,
            (true, false) => 2,
            (false, true) => 4,
            (false, false) => 5,
        };
        for pass in 0..budget {
            if low > high {
                break;
            }
            job.check()?;
            let q = if pass == 0 {
                center
            } else if job.photo_fast && pass == 1 {
                // The centre often narrowly misses a local error bound. Try
                // a small step up, or down if the centre already fit.
                let step = if subsample { 2 } else { 4 };
                if low > center {
                    center.saturating_add(step).min(high)
                } else {
                    center.saturating_sub(step).max(low)
                }
            } else {
                low + (high - low) / 2
            };
            let cap = frame.bytes.len().saturating_sub(5);
            let key = if iq { iq_step(q) } else { usize::from(q) };
            if let Some(raise) = memo[key].raise_quality(cap) {
                skipped += 1;
                if raise {
                    low = q + 1;
                } else if q == 0 {
                    break;
                } else {
                    high = q - 1;
                }
                continue;
            }
            probes += 1;
            // Both oversize and accepted probes cannot fit a second time.
            memo[key] = Outcome::TooLarge;
            // The native writer enforces the cap. Oversize and failed probes
            // cannot displace the current winner. No monotonicity is assumed
            // for acceptance, only for scheduling the next probe.
            let Some(payload) = native::encode_photo(img, q, Some(subsample), cap) else {
                if q == 0 {
                    break;
                }
                high = q - 1;
                continue;
            };
            let Ok(test) = native::decode(&payload, img.w, img.h, true) else {
                break;
            };
            memo[key] = Outcome::BelowFloor(payload.len());
            if error(img, &test) > base_error
                || visual_score(img, &test) < visible
                || !tiles_ok(img, &base, &test)
            {
                low = q + 1;
                continue;
            }
            let Some([after, ..]) = native::s2_scores(img, &test, Some(goal)) else {
                low = q + 1;
                continue;
            };
            memo[key] = Outcome::TooLarge;
            let mut bytes = Vec::with_capacity(payload.len() + 4);
            bytes.extend_from_slice(AVIF);
            bytes.extend_from_slice(&payload);
            *frame = Frame {
                bytes,
                label,
                webp_q: None,
            };
            chosen = Some((q, after));
            best_sub = subsample;
            if q == 0 {
                break;
            }
            high = q - 1;
        }
    }
    if let Some((q, after)) = chosen {
        job.log(format!(
            "照片 {}×{} {} Q{q}，{start} → {} B，S2 {s2:.3} → {after:.3}，试压 {probes} 次，同档跳过 {skipped} 次",
            img.w,
            img.h,
            frame.label,
            frame.bytes.len()
        ));
    } else {
        job.log(format!(
            "照片 {}×{} 保留 WebP，试压 {probes} 次，同档跳过 {skipped} 次",
            img.w, img.h
        ));
    }
    if job.photo_max {
        let mut extra = Extra {
            img,
            base: &base,
            ceiling: base_error,
            visible,
            goal,
        };
        let mut seed = center;
        if let Some((q, score)) = chosen {
            let selected = restore(&frame.bytes, img.w, img.h)?;
            extra.ceiling = error(img, &selected);
            extra.goal = goal.max(score + 0.05);
            extra.visible = visible.max(visual_score(img, &selected));
            seed = q;
        }
        // Give JPEG XL a budget on grayscale, high-rate material or if
        // ordinary AVIF could not beat WebP. Rate is in bits per pixel.
        let try_jxl = neutral || chosen.is_none() || 8 * frame.bytes.len() as u64 >= 2 * area;
        if extra.search(frame, anchor_q, seed, best_sub, try_jxl, job)? {
            return Ok(true);
        }
    }
    Ok(chosen.is_some())
}

// Extreme mode uses the completed search as a fixed second quality reference.
// A smaller file must still pass every WebP tile guard. Never relax the
// aggregate error or S2 limits to get a win over the regular search.
struct Extra<'a> {
    img: &'a RgbaImage,
    base: &'a RgbaImage,
    ceiling: u64,
    visible: u8,
    goal: f64,
}

impl Extra<'_> {
    fn search(
        &self,
        frame: &mut Frame,
        anchor_q: u8,
        center: u8,
        sub: bool,
        try_jxl: bool,
        job: &Job,
    ) -> Result<bool, String> {
        let start = frame.bytes.len();
        let mut winner = None;
        let mut trials = [0; 2];
        // The prior winner is a starting point, not a quality conversion
        // between codecs. Bound effort, and keep the actual smallest payload.
        for (idx, sampling) in [Some(sub), None].into_iter().enumerate() {
            let avif = sampling.is_some();
            if !avif && !try_jxl {
                break;
            }
            let (mut lo, mut hi, q0, passes) = if avif {
                (
                    center.saturating_sub(3),
                    center.saturating_add(4).min(100),
                    center,
                    3,
                )
            } else {
                (anchor_q.saturating_sub(25), 100, anchor_q.min(100), 5)
            };
            let iq = avif && native::avif_iq_steps();
            for pass in 0..passes {
                if lo > hi {
                    break;
                }
                job.check()?;
                let q = if pass == 0 { q0 } else { lo + (hi - lo) / 2 };
                // Remove the complete equivalence class from the interval.
                let (mut left, mut right) = (q, q);
                if iq {
                    while left > lo && iq_step(left - 1) == iq_step(q) {
                        left -= 1;
                    }
                    while right < hi && iq_step(right + 1) == iq_step(q) {
                        right += 1;
                    }
                }
                trials[idx] += 1;
                let cap = frame.bytes.len().saturating_sub(5);
                if let Some(bytes) = native::encode_with_effort(self.img, q, sampling, cap, true) {
                    let Ok(test) = native::decode(&bytes, self.img.w, self.img.h, avif) else {
                        break;
                    };
                    let score = if error(self.img, &test) <= self.ceiling
                        && visual_score(self.img, &test) >= self.visible
                        && tiles_ok(self.img, self.base, &test)
                    {
                        native::s2_scores(self.img, &test, Some(self.goal))
                    } else {
                        None
                    };
                    let Some([after, ..]) = score else {
                        lo = right + 1;
                        continue;
                    };
                    let mut out = Vec::with_capacity(bytes.len() + 4);
                    out.extend_from_slice(if avif { AVIF } else { super::JXL });
                    out.extend_from_slice(&bytes);
                    let label = match sampling {
                        Some(true) => "AVIF 慢速 4:2:0",
                        Some(false) => "AVIF 慢速 4:4:4",
                        None => "JPEG XL",
                    };
                    *frame = Frame {
                        bytes: out,
                        label,
                        webp_q: None,
                    };
                    winner = Some((q, after));
                }
                if left == 0 {
                    break;
                }
                hi = left - 1;
            }
        }
        let name = winner.map_or_else(
            || "保留完整搜索".into(),
            |(q, s)| format!("{} Q{q}，S2 {s:.3}", frame.label),
        );
        job.log(format!(
            "极限照片 {}×{} {name}，{start} → {} B，额外 AVIF {} 次 / JPEG XL {} 次",
            self.img.w,
            self.img.h,
            frame.bytes.len(),
            trials[0],
            trials[1]
        ));
        Ok(winner.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn grey(w: u32, h: u32) -> RgbaImage {
        RgbaImage {
            w,
            h,
            px: [127, 127, 127, 255].repeat((w * h) as usize),
        }
    }

    #[test]
    fn extra_cancellation_does_not_replace_the_frame() {
        let img = grey(113, 149);
        let extra = Extra {
            img: &img,
            base: &img,
            ceiling: 0,
            visible: 100,
            goal: 100.,
        };
        let mut frame = Frame {
            bytes: vec![7; 1024],
            label: "WebP",
            webp_q: Some(80),
        };
        let job = Job::new();
        job.cancel();
        assert!(extra.search(&mut frame, 80, 65, true, true, &job).is_err());
        assert_eq!(frame.bytes, vec![7; 1024]);
    }

    #[cfg(feature = "native-codecs")]
    #[test]
    fn extreme_never_trades_the_full_search_for_a_worse_score() {
        let mut img = grey(161, 155);
        for (i, p) in img.px.chunks_exact_mut(4).enumerate() {
            let x = i % 161;
            let y = i / 161;
            p[..3].copy_from_slice(&[(x + y) as u8, (x * 13 + y / 5) as u8, (x / 4 + y * 9) as u8]);
        }
        let q = 80;
        let input = super::super::webp(&img, q, 6, false).unwrap();
        let run = |max| {
            let mut job = Job::new();
            job.photo_rd = true;
            job.photo_max = max;
            let mut frame = Frame {
                bytes: input.clone(),
                label: "WebP",
                webp_q: Some(q),
            };
            refine(
                &mut frame,
                &img,
                QualityFloor {
                    visible: None,
                    s2: None,
                },
                &job,
            )
            .unwrap();
            let decoded = restore(&frame.bytes, img.w, img.h).unwrap();
            (
                frame.bytes.len(),
                error(&img, &decoded),
                native::s2_scores(&img, &decoded, None).unwrap()[0],
            )
        };
        let a = run(false);
        let b = run(true);
        assert!(b.0 <= a.0 && b.1 <= a.1 && b.2 >= a.2, "{a:?} {b:?}");
    }
    #[test]
    fn memo_tracks_rejections_and_new_limits() {
        assert_eq!(Outcome::Unseen.raise_quality(200), None);
        assert_eq!(Outcome::TooLarge.raise_quality(201), Some(false));
        let rejected = Outcome::BelowFloor(200);
        assert_eq!(rejected.raise_quality(200), Some(true));
        assert_eq!(rejected.raise_quality(199), Some(false));
        assert_eq!((iq_step(0), iq_step(100)), (63, 0));
        for q in 1..=100 {
            assert!(iq_step(q - 1) >= iq_step(q));
        }
    }

    #[cfg(feature = "native-codecs")]
    #[test]
    fn bundled_equivalent_quality_steps_produce_identical_avif() {
        if !native::avif_iq_steps() {
            return;
        }
        let mut img = grey(67, 65);
        for (i, px) in img.px.chunks_exact_mut(4).enumerate() {
            px[0] = (i * 173) as u8;
            px[1] = (i / 3) as u8;
            px[2] = (i * 91) as u8;
        }
        for sub in [true, false] {
            for q in 1..=100 {
                if iq_step(q) == iq_step(q - 1) {
                    for slow in [false, true] {
                        let encode = |v| {
                            native::encode_with_effort(&img, v, Some(sub), 65536, slow).unwrap()
                        };
                        assert_eq!(
                            encode(q),
                            encode(q - 1),
                            "Q={q}, subsample={sub}, slow={slow}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn damaged_detail_is_rejected_in_partial_and_full_tiles() {
        let base = grey(33, 17);
        assert!(tiles_ok(&base, &base, &base));
        for i in [0, 16, 33 * 17 - 1] {
            let mut test = base.clone();
            test.px[4 * i..4 * i + 3].fill(200);
            assert!(!tiles_ok(&base, &base, &test));
        }
    }

    #[test]
    fn ineligible_images_never_decode_the_anchor() {
        let floor = QualityFloor {
            visible: None,
            s2: None,
        };
        let mut frame = Frame {
            bytes: vec![1],
            label: "stub",
            webp_q: Some(80),
        };
        for mut img in [grey(64, 64), grey(63, 320), grey(129, 129)] {
            if img.w == 129 {
                img.px[3] = 254;
            }
            assert!(!refine(&mut frame, &img, floor, &Job::new()).unwrap());
        }
        frame.webp_q = None;
        assert!(!refine(&mut frame, &grey(128, 128), floor, &Job::new()).unwrap());
        assert_eq!(frame.bytes, [1]);
    }

    #[cfg(feature = "native-codecs")]
    #[test]
    fn odd_chroma_sizes_are_bounded_and_exact_baselines_are_retained() {
        let img = grey(129, 131);
        for sub in [true, false] {
            let bytes = native::encode_photo(&img, 61, Some(sub), 65536).unwrap();
            assert!(native::encode_photo(&img, 61, Some(sub), bytes.len() - 1).is_none());
            let dst = native::decode(&bytes, img.w, img.h, true).unwrap();
            assert_eq!(dst.px.len(), img.px.len());
            assert!(dst.px.chunks_exact(4).all(|p| p[3] == 255));
        }
        let bytes = super::super::webp(&img, 80, 4, true).unwrap();
        let mut frame = Frame {
            bytes: bytes.clone(),
            label: "exact",
            webp_q: Some(80),
        };
        let floor = QualityFloor {
            visible: None,
            s2: Some(100),
        };
        assert!(!refine(&mut frame, &img, floor, &Job::new()).unwrap());
        assert_eq!(frame.bytes, bytes);
    }
}
