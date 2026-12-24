// SPDX-License-Identifier: Apache-2.0
//! The GUI and CLI --auto resolve the same job. Decoder requirements are
//! determined by the winning frames, never by the preset used to encode them.
use super::{BatchMatcher, Job, LossyCodec, Ordering, Speed, TextureMode, WebpMethod};
use crate::container::{max_threads, Level};

impl Speed {
    /// More streams shorten the history available to each predictor.
    /// The layout planner further limits parallelism by the memory budget.
    pub fn preset_threads(self) -> usize {
        max_threads().min(match self {
            Self::Fast => 8,
            Self::Balanced | Self::High => 4,
            Self::Max => 2,
        })
    }
}

impl Job {
    /// Start fresh on every run so switching tabs cannot leak a quality
    /// search, a device failure, or lossy settings into another job.
    pub fn preset(level: Level, speed: Speed, has_target: bool) -> Self {
        Self::resolve(level, speed, has_target, crate::NATIVE_CODECS)
    }

    fn resolve(level: Level, speed: Speed, has_target: bool, native: bool) -> Self {
        let mut job = Self::new();
        job.speed = speed;
        let balanced = speed == Speed::Balanced;
        let deep = !speed.quick();
        let max = speed == Speed::Max;
        let fast = speed == Speed::Fast;
        job.log(format!("自动档位 · {} · {}", level.name(), speed.label()));
        match level {
            Level::Lossy(_) => {
                job.set_patterns(false);
                job.webp_method = match speed {
                    Speed::Fast => WebpMethod::Fast,
                    Speed::Balanced => WebpMethod::Auto,
                    _ => WebpMethod::Thorough,
                };
                if has_target {
                    // A new size trial is required for each quality. Never
                    // inherit fixed-Q candidates or waive caller constraints.
                    if max && native {
                        job.lossy_codec = LossyCodec::Auto;
                    }
                } else {
                    job.shared_textures = !fast;
                    job.source_textures = !fast;
                    job.rgb_textures = deep;
                    job.local_quality = deep;
                    job.local_fast = speed == Speed::High;
                    job.photo_rd = deep && native;
                    job.photo_fast = job.photo_rd && !max;
                    job.photo_max = job.photo_rd && max;
                    job.joint_rd = max && native;
                }
                if !native && (max || deep && !has_target) {
                    job.log("基础构建 · 照片编码回退 WebP，保留质量及体积限制");
                }
            }
            Level::Bytes | Level::Pixel | Level::Visual => {
                if level == Level::Bytes {
                    job.gradient_replay = !fast;
                    job.jpeg_xl = !fast && native;
                    job.small_png_trial = speed == Speed::High;
                    job.shared_bases = max;
                    job.deflate_replay = max;
                    if !native && !fast {
                        job.log("基础构建 · 跳过 JPEG XL 试压，JPEG 保留原始字节");
                    }
                }
                job.source_textures = level == Level::Pixel && !fast;
                if level != Level::Visual {
                    job.detail_pixels = balanced;
                    job.detail_fast = balanced;
                    if max {
                        job.texture_mode = TextureMode::Atlas;
                    }
                }
                // Avoid changing balanced file grouping. Device creation
                // is lazy, and a failed device never changes the level.
                if deep && cfg!(all(windows, target_arch = "x86_64")) {
                    job.auto_device = true;
                    job.matcher = Some(crate::cuda::Cuda::batched());
                }
            }
        }
        job
    }

    pub(crate) fn device(&self) -> Option<&dyn BatchMatcher> {
        if self.device_failed.load(Ordering::Relaxed) {
            return None;
        }
        self.matcher.as_deref()
    }

    pub(crate) fn device_error(&self, stage: &str, reason: &str) {
        if !self.auto_device || !self.device_failed.swap(true, Ordering::Relaxed) {
            self.log(format!("{stage}失败，回退 CPU，{reason}"));
        }
    }

    pub(crate) fn distance_matrix(&self, features: &[[u8; 432]]) -> Option<Vec<u32>> {
        if self.auto_device && features.len() < 64 {
            return None;
        }
        let device = self.device()?;
        match device.distances(features) {
            Ok(v) if v.len() == features.len() * features.len() => Some(v),
            Ok(_) => {
                self.device_error("设备匹配", "矩阵长度错误");
                None
            }
            Err(e) => {
                self.device_error("设备匹配", &e);
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{atomic::AtomicUsize, Arc};

    #[test]
    fn automatic_policies_do_not_cross_fidelity_boundaries() {
        for speed in Speed::ALL {
            for native in [false, true] {
                let file = Job::resolve(Level::Bytes, speed, false, native);
                assert_eq!(file.gradient_replay, speed != Speed::Fast);
                assert_eq!(file.jpeg_xl, native && speed != Speed::Fast);
                assert_eq!(file.small_png_trial, speed == Speed::High);
                assert_eq!(file.shared_bases, speed == Speed::Max);
                assert_eq!(file.deflate_replay, speed == Speed::Max);
                for level in Level::ALL {
                    let job = Job::resolve(level, speed, false, native);
                    let lossy = level.quality().is_some();
                    assert_eq!(
                        job.detail_fast,
                        speed == Speed::Balanced && matches!(level, Level::Bytes | Level::Pixel)
                    );
                    assert_eq!(job.detail_pixels, job.detail_fast);
                    assert_eq!(job.local_quality, lossy && !speed.quick());
                    assert_eq!(job.photo_rd, native && job.local_quality);
                    assert_eq!(job.photo_max, job.photo_rd && speed == Speed::Max);
                    assert_eq!(job.photo_fast, job.photo_rd && speed == Speed::High);
                    assert_eq!(job.joint_rd, job.photo_max);
                    assert_eq!(job.alpha_error, 0);
                    assert!(!job.no_resume);
                    if level != Level::Bytes {
                        assert!(!job.gradient_replay && !job.jpeg_xl && !job.shared_bases);
                    }
                }
                let cap = Job::resolve(Level::Lossy(80), speed, true, native);
                assert!(!cap.local_quality && !cap.shared_textures && !cap.source_textures);
                assert!(!cap.photo_rd && !cap.joint_rd && !cap.rgb_textures);
                assert_eq!(
                    cap.lossy_codec == LossyCodec::Auto,
                    native && speed == Speed::Max
                );
                assert!((1..=max_threads()).contains(&speed.preset_threads()));
            }
        }
    }

    struct FailedDevice(Arc<AtomicUsize>, bool);
    impl BatchMatcher for FailedDevice {
        fn distances(&self, _: &[[u8; 432]]) -> Result<Vec<u32>, String> {
            self.0.fetch_add(1, Ordering::Relaxed);
            if self.1 {
                Ok(vec![0])
            } else {
                Err("no driver".into())
            }
        }
    }

    #[test]
    fn failed_or_short_device_is_quarantined_for_one_job_only() {
        let calls = Arc::new(AtomicUsize::new(0));
        for (n, short) in [false, true].into_iter().enumerate() {
            let mut job = Job::preset(Level::Pixel, Speed::High, false);
            job.auto_device = true;
            job.matcher = Some(Box::new(FailedDevice(calls.clone(), short)));
            let features = [[0; 432]; 64];
            assert!(job.distance_matrix(&features[..63]).is_none());
            assert_eq!(calls.load(Ordering::Relaxed), n);
            assert!(job.distance_matrix(&features).is_none());
            assert!(job.distance_matrix(&features).is_none());
            assert!(job.device().is_none());
            assert_eq!(calls.load(Ordering::Relaxed), n + 1);
            assert_eq!(
                job.take_logs()
                    .iter()
                    .filter(|s| s.contains("回退 CPU"))
                    .count(),
                1
            );
        }
    }
}
