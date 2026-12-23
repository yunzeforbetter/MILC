// SPDX-License-Identifier: Apache-2.0
//! Optional encoder policy. The decoder only sees the chosen stream and
//! (in mixed streams) a coded decision for each image, never the thresholds.
use super::super::{RgbaImage, Trial as TextureTrial, Writer};
use super::{check_size, Trial, OVERHEAD};
use crate::container::fast;
use crate::job::Job;

const MIN_FRAME: u64 = 16384;
const PROBE_SIDE: u32 = 160;
const MIN_COHORT: u64 = 128 * 1024;

#[derive(Default)]
pub(in crate::container) struct Selection {
    rich: u64,
    flags: Vec<bool>,
    samples: Vec<RgbaImage>,
}

impl Selection {
    // Detect textured images using at most 2048 stratified RGBA observations.
    // Occupancy is used only as an encoder hint. It is not a palette limit.
    fn detailed(im: &RgbaImage) -> bool {
        let n = im.px.len() / 4;
        if n < MIN_FRAME as usize {
            return false;
        }
        let mut bins = [0u64; 16];
        let mut distinct = 0;
        let mut changes = 0;
        let mut last = None;
        for i in 0..2048 {
            let index = ((i as u64 * n as u64) / 2048) as usize;
            let c = u32::from_le_bytes(im.px[4 * index..4 * index + 4].try_into().unwrap());
            let slot = ((c ^ (c >> 16)).wrapping_mul(0x9e3779b9) >> 22) as usize;
            let bit = 1u64 << (slot % 64);
            let v = &mut bins[slot / 64];
            distinct += usize::from(*v & bit == 0);
            *v |= bit;
            changes += usize::from(last != Some(c));
            last = Some(c);
        }
        distinct >= 96 && changes >= 256
    }

    pub(in crate::container) fn observe(&mut self, im: &RgbaImage) {
        let rich = Self::detailed(im);
        self.flags.push(rich);
        if !rich {
            return;
        }
        self.rich += im.px.len() as u64 / 4;
        if self.samples.len() == 2 {
            return;
        }
        let w = im.w.min(PROBE_SIDE);
        let h = im.h.min(PROBE_SIDE);
        let x = (im.w - w) / 2;
        let y = (im.h - h) / 2;
        let mut px = Vec::with_capacity((4 * w * h) as usize);
        for row in y..y + h {
            let at = 4 * (row * im.w + x) as usize;
            px.extend_from_slice(&im.px[at..at + 4 * w as usize]);
        }
        self.samples.push(RgbaImage { w, h, px });
    }

    fn probe(&self, job: &Job) -> Result<bool, String> {
        let cost = |detail: bool| -> Result<usize, String> {
            let mut w = Writer::new(false);
            if detail {
                w.mem.detail = Some(Box::default());
            }
            for im in &self.samples {
                w.add(im, job)?;
            }
            Ok(w.finish().len())
        };
        let a = cost(false)?;
        let b = cost(true)?;
        // Include the checksum overhead, and require a measurable margin.
        let direct = a >= 4096 && b * 1000 <= a * 993;
        job.log(format!(
            "快速试探 {} 张，普通 {} B，细节 {} B，{}",
            self.samples.len(),
            a,
            b,
            if direct {
                "优先细节"
            } else {
                "完整比较"
            }
        ));
        Ok(direct)
    }
}

impl Trial {
    pub(in crate::container) fn can_defer(
        frames: impl Iterator<Item = Option<(u32, u32)>>,
    ) -> bool {
        let mut large = 0;
        for f in frames {
            let Some((w, h)) = f else {
                return false;
            };
            if check_size(w, h).is_err() {
                return false;
            }
            let area = u64::from(w) * u64::from(h);
            if area >= MIN_FRAME {
                large += area;
            }
        }
        large >= MIN_COHORT
    }

    // Keep only one full balanced model live. Replaying the inexpensive rANS
    // data also avoids reading inputs twice and preserves post-resample order.
    pub(in crate::container) fn select(
        self,
        plan: Selection,
        fast: Vec<u8>,
        textures: Option<TextureTrial>,
        job: &Job,
    ) -> Result<Vec<u8>, String> {
        job.check()?;
        if self.disabled || self.dims.is_empty() {
            return Ok(fast);
        }
        if self.dims.len() != plan.flags.len() {
            return Err("细节分片计划长度错误".into());
        }
        let mixed = plan.rich >= MIN_COHORT
            && self.pixels - plan.rich >= MIN_COHORT
            && (self.pixels - plan.rich) * 16 >= self.pixels;
        // A texture replay may be stronger on small sprite groups. Preserve
        // its full search there, and when the pilot was inconclusive.
        let direct = plan.rich * 4 >= self.pixels * 3
            && self.pixels >= 512 * 1024
            && (textures.is_none() || self.pixels > 3 * 1024 * 1024 || self.dims.len() <= 6)
            && (fast.len() as u64) * 3 >= self.pixels
            && plan.probe(job)?;
        let mut detail = None;
        if direct {
            let candidate = self.replay(&fast, None, true, fast.len(), job)?;
            if let Some(data) = candidate {
                // Do not trust the pilot for a stream that is already very
                // compact or is too close to the cheap rANS competitor.
                if (data.len() as u64) * 4 >= self.pixels
                    && (data.len() as u64) * 100 < (fast.len() as u64) * 92
                {
                    job.log(format!(
                        "细节快速路径 {} B，快速流 {} B，跳过普通整片",
                        data.len(),
                        fast.len()
                    ));
                    return Ok(data);
                }
                detail = Some(data);
            }
        }
        let regular = self
            .replay(&fast, None, false, usize::MAX, job)?
            .ok_or("均衡回放意外中止")?;
        let regular = if let Some(t) = textures {
            t.choose(regular, false, job)?
        } else {
            regular
        };
        job.log(format!(
            "均衡像素流 {} B，轻量混合 {} B",
            fast.len(),
            regular.len()
        ));
        if regular.len() >= fast.len() {
            return Ok(fast);
        }
        let mut best = regular;
        // Never add a third full balanced pass. When whole-shard detail
        // is eligible it already handles the dense cohort. Switching is
        // for mixed shards that would otherwise skip detail altogether.
        if self.eligible(best.len()) {
            if !direct {
                detail = self.replay(&fast, None, true, best.len(), job)?;
            }
            if let Some(data) = detail.filter(|v| v.len() < best.len()) {
                best = data;
            }
        } else if mixed {
            let count = plan.flags.iter().filter(|&&v| v).count();
            let split = self.replay(&fast, Some(&plan.flags), true, best.len(), job)?;
            let saved = split.as_ref().map_or(0, |v| best.len() - v.len());
            job.log(format!(
                "分片切换 普通 {} 张，细节 {} 张，对照 {} B，节省 {} B",
                plan.flags.len() - count,
                count,
                best.len(),
                saved
            ));
            if let Some(data) = split {
                best = data;
            }
        }
        Ok(best)
    }

    pub(super) fn eligible(&self, base: usize) -> bool {
        !self.disabled
            && self.large > 0
            && self.large * 2 >= self.pixels
            && (base as u64) * 4 >= self.pixels
            && base > OVERHEAD
    }

    pub(super) fn replay(
        &self,
        stream: &[u8],
        flags: Option<&[bool]>,
        detail: bool,
        base: usize,
        job: &Job,
    ) -> Result<Option<Vec<u8>>, String> {
        job.check()?;
        if flags.is_some_and(|v| !detail || v.len() != self.dims.len()) {
            return Err("细节切换计划无效".into());
        }
        let mut reader = fast::Reader::new(stream)?;
        let mut writer = Writer::new(false);
        if detail {
            writer.mem.detail = Some(Box::default());
        }
        for (i, &(w, h)) in self.dims.iter().enumerate() {
            job.check()?;
            if detail && writer.committed() + OVERHEAD >= base {
                job.log("细节预测已达到原码流大小，提前结束");
                return Ok(None);
            }
            let frame = reader.next(w, h, job)?;
            if let Some(modes) = flags {
                writer.add_switched(&frame, modes[i], job)?;
            } else {
                writer.add(&frame, job)?;
            }
        }
        reader.finish()?;
        let hits = writer.mem.detail.as_ref().map_or(0, |s| s.hits);
        let data = writer.finish();
        if detail && flags.is_none() {
            job.log(format!(
                "细节预测 {} B，对照 {} B，邻域复用 {} 像素，候选节省 {} B",
                data.len(),
                base,
                hits,
                base.saturating_sub(data.len())
            ));
        }
        Ok((data.len() < base).then_some(data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn image(n: u32, flat: bool) -> RgbaImage {
        let mut px = Vec::new();
        for i in 0..n * n {
            let v = if flat { 0 } else { i.wrapping_mul(314159) };
            px.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8, 255]);
        }
        RgbaImage { w: n, h: n, px }
    }
    #[test]
    fn mismatch_and_no_savings_are_safe() {
        let job = Job::new();
        let mut trial = Trial::default();
        trial.push(32, 32);
        assert!(trial.replay(&[], Some(&[]), true, 100, &job).is_err());
        let mut fast = fast::Writer::new(true);
        fast.add(image(32, true), &job).unwrap();
        let stream = fast.finish();
        assert!(trial
            .replay(&stream, Some(&[true]), true, OVERHEAD, &job)
            .unwrap()
            .is_none());
        assert!(trial
            .replay(&stream[..4], None, false, usize::MAX, &job)
            .is_err());
    }

    #[test]
    fn pilot_and_bounds() {
        let mut plan = Selection::default();
        for (n, flat) in [
            (32, false),
            (400, true),
            (192, false),
            (201, false),
            (256, false),
        ] {
            plan.observe(&image(n, flat));
        }
        assert_eq!(plan.flags, [false, false, true, true, true]);
        assert_eq!(plan.samples.len(), 2);
        assert!(plan.samples.iter().all(|im| im.px.len() <= 4 * 160 * 160));
        assert!(!Trial::can_defer([Some((1024, 1024)), None].into_iter()));
        assert!(!Trial::can_defer([Some((5000, 5000))].into_iter()));
        assert!(Trial::can_defer([Some((512, 512))].into_iter()));
        let job = Job::new();
        job.cancel();
        assert_eq!(plan.probe(&job).unwrap_err(), job.check().unwrap_err());
    }
}
