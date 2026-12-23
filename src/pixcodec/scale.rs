//! 根据两张图片的实际宽高重采样。像素预测在两端使用相同的定点权重和舍入。
use super::{Img, Job};
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Filter {
    Nearest,
    Incremental,
    Triangle,
    Lanczos,
}

pub(super) fn eligible(src: &Img, dst: &Img) -> bool {
    let comparable = |a: usize, b: usize| a.min(b) >= 8 && a.max(b) <= a.min(b) * 4;
    if (src.w, src.h) == (dst.w, dst.h) || !comparable(src.w, dst.w) || !comparable(src.h, dst.h) {
        return false;
    }
    let (a, b) = (src.w as u64 * dst.h as u64, src.h as u64 * dst.w as u64);
    a.abs_diff(b) <= a.max(b) / 24
}

fn nearest(i: usize, src: usize, dst: usize) -> usize {
    ((2 * i + 1) * src) / (2 * dst)
}

// 有些导出工具反复累加浮点步长，恰好落在像素边界时会与有理数坐标选择不同的点。
pub(crate) fn indices(src: usize, dst: usize, filter: Filter) -> Vec<usize> {
    if filter == Filter::Nearest {
        return (0..dst).map(|i| nearest(i, src, dst)).collect();
    }
    let step = src as f64 / dst as f64;
    let mut pos = step * 0.5;
    (0..dst)
        .map(|_| {
            let index = (pos as usize).min(src - 1);
            pos += step;
            index
        })
        .collect()
}

// 在稀疏交叉点直接计算与解码相同的预测，包括滤波、预乘和舍入。只让最接近的几个候选试编。
pub(super) fn candidates(src: &Img, dst: &Img, job: &Job) -> Result<Vec<(u64, Filter)>, String> {
    let sample = |length: usize| {
        let step = length.div_ceil(22);
        (step / 2..length).step_by(step)
    };
    let xs: Vec<_> = sample(dst.w).collect();
    let ys: Vec<_> = sample(dst.h).collect();
    let mut detail = 0u64;
    for &y in &ys {
        for &x in &xs {
            let p = y * dst.w + x;
            for v in &dst.v {
                detail += u64::from(v[p].abs_diff(v[p - x.min(1)]).max(v[p].abs_diff(v[p - y.min(1) * dst.w])));
            }
        }
    }
    let mut result = Vec::new();
    for filter in [Filter::Nearest, Filter::Incremental, Filter::Triangle, Filter::Lanczos] {
        job.check()?;
        let mut error = 0u64;
        let mut measure = |p: usize, px: [u8; 4]| {
            for (a, b) in px.into_iter().zip(dst.pixel(p)) {
                error += u64::from(a.abs_diff(b));
            }
        };
        if matches!(filter, Filter::Nearest | Filter::Incremental) {
            let xx = indices(src.w, dst.w, filter);
            let yy = indices(src.h, dst.h, filter);
            if filter == Filter::Incremental
                && xx.iter().enumerate().all(|(i, &j)| j == nearest(i, src.w, dst.w))
                && yy.iter().enumerate().all(|(i, &j)| j == nearest(i, src.h, dst.h))
            {
                continue;
            }
            for &y in &ys {
                for &x in &xs {
                    measure(y * dst.w + x, src.pixel(yy[y] * src.w + xx[x]));
                }
            }
        } else {
            let horizontal: Vec<_> = xs.iter().map(|&x| Kernel::new(x, src.w, dst.w, filter)).collect();
            for &y in &ys {
                let v = Kernel::new(y, src.h, dst.h, filter);
                for (&x, h) in xs.iter().zip(&horizontal) {
                    let px = v.apply(|row| h.apply(|col| premultiply(src.pixel(row * src.w + col))));
                    measure(y * dst.w + x, straight(px));
                }
            }
        }
        if error <= detail + (xs.len() * ys.len()) as u64 * 4 {
            let samples = (xs.len() * ys.len()) as u64;
            result.push((error * 1024 / samples, filter));
        }
    }
    Ok(result)
}

fn premultiply(mut px: [u8; 4]) -> [u8; 4] {
    let alpha = u32::from(px[0]);
    for v in &mut px[1..] {
        *v = ((u32::from(*v) * alpha + 127) / 255) as u8;
    }
    px
}

fn straight(mut px: [u8; 4]) -> [u8; 4] {
    let alpha = u32::from(px[0]);
    if alpha != 0 && alpha != 255 {
        for v in &mut px[1..] {
            *v = (u32::from(*v) * 255 / alpha).min(255) as u8;
        }
    }
    px
}

// 参数范围为 [0, 3]。先折回半个周期，避免不同平台的 sin 实现影响码流。
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let n = x.round();
    let angle = (x - n) * PI;
    let mut term = angle;
    let mut sum = term;
    for i in 1..=10 {
        term *= -angle * angle / ((2 * i) * (2 * i + 1)) as f64;
        sum += term;
    }
    if n as i32 & 1 != 0 {
        -sum / (x * PI)
    } else {
        sum / (x * PI)
    }
}

const PRECISION: i32 = 22;
pub(crate) struct Kernel {
    first: usize,
    weights: Vec<i32>,
}

impl Kernel {
    fn new(i: usize, src: usize, dst: usize, filter: Filter) -> Self {
        Self::window(i, src, dst, if filter == Filter::Triangle { 1 } else { 3 })
    }

    // Triangle, Catmull-Rom cubic, and Lanczos-3 have support radii 1, 2, and 3.
    pub(crate) fn window(i: usize, src: usize, dst: usize, lobes: u8) -> Self {
        let ratio = src as f64 / dst as f64;
        let radius = ratio.max(1.0);
        let center = (i as f64 + 0.5) * ratio;
        let support = radius * f64::from(lobes);
        let first = (center - support + 0.5) as usize;
        let end = ((center + support + 0.5) as usize).min(src);
        let mut taps = Vec::with_capacity(end - first);
        for j in first..end {
            let distance = (j as f64 + 0.5 - center).abs() / radius;
            taps.push(if lobes == 1 {
                (1.0 - distance).max(0.0)
            } else if lobes == 2 {
                let x = distance;
                if x < 1.0 {
                    (1.5 * x - 2.5) * x * x + 1.0
                } else if x < 2.0 {
                    ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
                } else {
                    0.0
                }
            } else if distance < 3.0 {
                sinc(distance) * sinc(distance / 3.0)
            } else {
                0.0
            });
        }
        let sum: f64 = taps.iter().sum();
        let weights = taps.into_iter().map(|v| (v / sum * (1 << PRECISION) as f64).round() as i32).collect();
        Self { first, weights }
    }

    pub(crate) fn apply(&self, pixel: impl Fn(usize) -> [u8; 4]) -> [u8; 4] {
        let mut acc = [1i64 << (PRECISION - 1); 4];
        for (i, &weight) in self.weights.iter().enumerate() {
            let value = pixel(self.first + i);
            for k in 0..4 {
                acc[k] += i64::from(value[k]) * i64::from(weight);
            }
        }
        acc.map(|sum| (sum >> PRECISION).clamp(0, 255) as u8)
    }
}

pub(super) fn predict(src: &Img, dst: &Img, filter: Filter, job: &Job) -> Result<Vec<[u8; 4]>, String> {
    let mut output = Vec::with_capacity(dst.w * dst.h);
    if matches!(filter, Filter::Nearest | Filter::Incremental) {
        let xx = indices(src.w, dst.w, filter);
        for y in indices(src.h, dst.h, filter) {
            job.check()?;
            output.extend(xx.iter().map(|&x| src.pixel(y * src.w + x)));
        }
        return Ok(output);
    }
    let horizontal: Vec<_> = (0..dst.w).map(|x| Kernel::new(x, src.w, dst.w, filter)).collect();
    // 两次一维滤波间保留预乘颜色，减少半透明边缘的预测误差。
    let mut rows = Vec::with_capacity(dst.w * src.h);
    for y in 0..src.h {
        job.check()?;
        for kernel in &horizontal {
            rows.push(kernel.apply(|x| premultiply(src.pixel(y * src.w + x))));
        }
    }
    for y in 0..dst.h {
        job.check()?;
        let kernel = Kernel::new(y, src.h, dst.h, filter);
        for x in 0..dst.w {
            let px = straight(kernel.apply(|row| rows[row * dst.w + x]));
            output.push(px);
        }
    }
    Ok(output)
}
