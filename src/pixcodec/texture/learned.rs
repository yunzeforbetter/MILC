//! A frozen location/scale estimate followed by online calibration. Only the
//! encoder can see the entire image; the CPU decoder reads a causal stencil.
use super::{exp_det, learn, restore, Head, Img, Interval, Patch, Row};
use crate::{job::Job, prior};
use std::sync::Arc;

fn scale(p: Patch) -> i32 {
    let energy: i32 = p.shape[..6].iter().map(|&v| i32::from(v).abs()).sum();
    (2 + energy / 6).min(128)
}

// Valid only for RGB samples with a complete stencil. All samples of the
// current row are strictly left, except G when predicting R-G or B-G.
fn features(img: &Img, pos: usize, p: Patch, s: i32) -> [i8; 16] {
    let norm = |v: i32| (v * 32).div_euclid(s).clamp(-127, 127) as i8;
    let mut f = [0; 16];
    for (dst, v) in f.iter_mut().zip(p.shape) {
        *dst = norm(i32::from(v));
    }
    let n = pos - img.w;
    let k = p.plane;
    let g = &img.v[1];
    for (j, q) in [n - img.w + 1, n + 2].into_iter().enumerate() {
        let lift = if k >= 2 { i32::from(g[q]) } else { 0 };
        f[8 + j] = norm(i32::from(img.v[k][q]) - lift + i32::from(p.guide - p.anchor));
    }
    if k >= 2 {
        for (j, q) in [pos - 1, n, n - 1, n + 1].into_iter().enumerate() {
            f[10 + j] = norm(i32::from(g[q]) - i32::from(g[pos]));
        }
    }
    f[14] = s.ilog2() as i8 * 12 - 36;
    f[15] = [0, 0, -32, 32][k];
    f
}

// One cache per image shared by trial branches. Large images use the same
// scalar path as decoding. A partial or failed batch is never published.
const MAX_PIXELS: usize = 1 << 20;
type Cache = Arc<Vec<[i8; 2]>>;
fn compute(img: &Img, job: &Job) -> Result<Option<Cache>, String> {
    let Some(device) = &job.matcher else {
        return Ok(None);
    };
    if img.w < 5 || img.h < 3 || img.w * img.h > MAX_PIXELS {
        return Ok(None);
    }
    let count = (img.w - 4) * (img.h - 2) * 3;
    if count < 4096 {
        return Ok(None);
    }
    let mut dst = Vec::with_capacity(count);
    let mut batch = Vec::with_capacity(prior::BATCH);
    let start = std::time::Instant::now();
    while dst.len() < count {
        job.check()?;
        batch.clear();
        for i in dst.len()..count.min(dst.len() + prior::BATCH) {
            let x = 2 + i / 3 % (img.w - 4);
            let y = 2 + i / 3 / (img.w - 4);
            let p = Patch::read(img, x, y, 1 + i % 3, 0);
            batch.push(features(img, y * img.w + x, p, scale(p)));
        }
        let result = device.infer(&batch).and_then(|values| {
            let n = batch.len();
            if values.len() != n
                || [0, n / 2, n - 1]
                    .into_iter()
                    .any(|i| values[i] != prior::infer(&batch[i]))
            {
                return Err("模型输出校验失败".to_string());
            }
            Ok(values)
        });
        match result {
            Ok(values) => dst.extend(values),
            Err(reason) => {
                job.log(format!("离线预测回退 CPU：{reason}"));
                return Ok(None);
            }
        }
    }
    job.log(format!(
        "CUDA 离线推理 {count} 个样本，含特征与传输 {} μs",
        start.elapsed().as_micros()
    ));
    Ok(Some(Arc::new(dst)))
}

#[derive(Clone)]
pub(super) struct Learned {
    cache: Option<Cache>,
    hist: Vec<Row>,
    path: [Interval<u32>; 2],
    rows: [usize; 2],
    head: Head,
    active: bool,
    centre: u8,
    mu: f32,
    width: f32,
    bucket: usize,
}
impl Learned {
    pub(super) fn new() -> Self {
        Self {
            cache: None,
            hist: vec![Row::new(); 3 * 16 * 5],
            path: [Interval::default(); 2],
            rows: [0; 2],
            head: Head::new(),
            active: false,
            centre: 0,
            mu: 0.,
            width: 0.,
            bucket: 0,
        }
    }
    pub(super) fn precompute(&mut self, img: &Img, job: &Job) -> Result<(), String> {
        self.cache = None;
        self.cache = compute(img, job)?;
        Ok(())
    }
    pub(super) fn prepare(&mut self, img: &Img, x: usize, y: usize, p: Patch) {
        self.active = p.plane > 0 && x >= 2 && y >= 2 && x + 2 < img.w;
        if !self.active {
            return;
        }
        let s = scale(p);
        let [offset, log_width] = match &self.cache {
            Some(c) => c[((y - 2) * (img.w - 4) + x - 2) * 3 + p.plane - 1],
            None => prior::infer(&features(img, y * img.w + x, p, s)),
        };
        self.mu = (p.anchor as f32 + f32::from(offset) * (s as f32 / 32.)).clamp(0., 255.);
        self.centre = (self.mu + 0.5) as u8;
        self.width = (s as f32 * exp_det(f32::from(log_width) / 32.)).clamp(0.35, 128.);
        // Half-octave buckets, then split on the fractional centre.
        let bits = self.width.to_bits();
        self.bucket = (((bits >> 22) as i32) - 250).clamp(0, 15) as usize;
        let row = (p.plane - 1) * 16 + self.bucket;
        let sub = ((self.mu - f32::from(self.centre) + 0.5) * 4.) as usize;
        self.rows = [row, 48 + row * 4 + sub.min(3)];
        self.path = [Interval::default(); 2];
    }
    pub(super) fn estimate(&self) -> Option<(u8, usize)> {
        self.active.then_some((self.centre, self.bucket))
    }
    pub(super) fn predict(
        &mut self,
        k: usize,
        base: i32,
        prior: u32,
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> u32 {
        if !self.active {
            return prior;
        }
        let mut inputs = [0.; 8];
        for (j, path) in self.path.iter_mut().enumerate() {
            inputs[j] =
                self.hist[self.rows[j]].vote(path, base as usize, self.centre, bit, cur, st) * 0.32;
        }
        let start = (cur << (8 - bit)) - 256;
        let half = 128 >> bit;
        let delta = self.mu - base as f32;
        // Last branch compares two actual samples; earlier branches compare
        // inner and outer folded residual ranges relative to the learned scale.
        let score = if bit == 7 {
            let distance = |r| (self.mu - f32::from(restore(r, base))).abs();
            (distance(start as u32) - distance(start as u32 + 1)) / self.width
        } else {
            let edge = base.min(255 - base) as usize;
            let split = start + half;
            let radius = split - edge.min(split / 2);
            (delta.abs() - radius as f32) / self.width
        };
        let l = st[(prior >> 4) as usize] * 0.35;
        let z = delta / (self.width + delta.abs());
        inputs[2..].copy_from_slice(&[score.clamp(-5., 5.) * 0.45, z, z.abs(), l, z.abs() * l, 1.]);
        self.head.predict(k * 8 + bit, self.bucket, prior, inputs)
    }
    pub(super) fn update(&mut self, bit: u32) {
        if self.active {
            self.head.update(bit)
        }
    }
    pub(super) fn observe(&mut self, value: u8) {
        if self.active {
            for row in self.rows {
                learn(&mut self.hist[row], value.wrapping_sub(self.centre));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::job::BatchMatcher;
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Device(usize, AtomicUsize);
    impl BatchMatcher for Device {
        fn distances(&self, _: &[[u8; 432]]) -> Result<Vec<u32>, String> {
            unreachable!()
        }
        fn infer(&self, x: &[[i8; 16]]) -> Result<Vec<[i8; 2]>, String> {
            let mut v: Vec<_> = x.iter().map(prior::infer).collect();
            if self.1.fetch_add(1, Ordering::Relaxed) > 0 {
                match self.0 {
                    1 => return Err("unavailable".into()),
                    2 => v.truncate(1),
                    3 => v.last_mut().unwrap()[1] ^= 1,
                    _ => {}
                }
            }
            Ok(v)
        }
    }
    fn device(fault: usize) -> Job {
        let mut job = Job::new();
        job.matcher = Some(Box::new(Device(fault, AtomicUsize::new(0))));
        job
    }
    #[test]
    fn batch_matches_streaming_and_discards_failed_or_stale_results() {
        let mut img = Img::new(93, 71);
        for k in 0..4 {
            for (i, v) in img.v[k].iter_mut().enumerate() {
                *v = ((i * i + 17 * i) ^ (i * k + 13)) as u8;
            }
        }
        let mut m = Learned::new();
        m.precompute(&img, &device(0)).unwrap();
        assert!(m.cache.is_some());
        let mut cpu = Learned::new();
        for y in 0..img.h {
            for x in 0..img.w {
                for k in 0..4 {
                    let p = Patch::read(&img, x, y, k, 7);
                    m.prepare(&img, x, y, p);
                    cpu.prepare(&img, x, y, p);
                    assert_eq!(
                        (m.active, m.mu, m.width, m.rows),
                        (cpu.active, cpu.mu, cpu.width, cpu.rows)
                    );
                }
            }
        }
        for fault in 1..=3 {
            let job = device(fault);
            m.precompute(&img, &job).unwrap();
            assert!(m.cache.is_none());
            assert!(job.take_logs().iter().any(|l| l.contains("回退")));
        }
        let job = device(0);
        assert!(compute(&Img::new(1, 704), &job).unwrap().is_none());
        assert!(compute(&Img::new(9, 8), &job).unwrap().is_none());
        assert!(compute(&Img::new(1025, 1024), &job).unwrap().is_none());
        job.cancel();
        assert!(m.precompute(&img, &job).is_err());
        assert!(m.cache.is_none());
    }
}
