//! 同一张参考图可在不同区域使用不同的调色规则。拟合只发生在编码端。
use super::{bits, templates, Coder, Img, Job};
use std::collections::HashMap;

// 仅统计纹理点，综合透明度和通道映射的可重复程度。独立图片的共同背景不参与排名。
pub(super) fn score(src: &Img, dst: &Img) -> Option<usize> {
    let mut seen = [[None; 256]; 4];
    let mut hits = 0;
    let mut alpha = 0;
    let mut changes = 0;
    let mut samples = 0;
    let step = dst.w.max(dst.h).div_ceil(88);
    for y in (1..dst.h).step_by(step) {
        for x in (1..dst.w).step_by(step) {
            let p = y * dst.w + x;
            if dst.v.iter().all(|v| v[p] == v[p - 1] && v[p] == v[p - dst.w]) {
                continue;
            }
            let a = src.pixel(p);
            let b = dst.pixel(p);
            if a[0] == 0 && a == b {
                continue;
            }
            samples += 1;
            alpha += usize::from(a[0] == b[0]);
            changes += usize::from(a != b);
            for k in 0..4 {
                let prev = seen[k][a[k] as usize].replace(b[k]);
                hits += usize::from(prev == Some(b[k]));
            }
        }
    }
    if changes < 12 || samples < 48 || (alpha * 100 < samples * 94 && hits < 2 * samples) {
        return None;
    }
    (hits * 10 >= samples * 15 || (alpha == samples && hits * 10 >= samples * 14)).then_some((hits + alpha) * 1024 / samples)
}

// 最常见的颜色偏移不要求按矩形分布。饱和区可匹配同一偏移，越界值截断。
pub(super) fn offsets(src: &Img, dst: &Img, job: &Job) -> Result<Vec<[i16; 4]>, String> {
    let mut counts = HashMap::new();
    let step = (dst.w * dst.h).div_ceil(32768);
    for p in (0..dst.w * dst.h).step_by(step) {
        if p % (step * 4096) == 0 {
            job.check()?;
        }
        let delta: [i16; 4] = std::array::from_fn(|k| i16::from(dst.v[k][p]) - i16::from(src.v[k][p]));
        if delta != [0; 4] {
            *counts.entry(delta).or_insert(0usize) += 1;
        }
    }
    let mut top: Vec<_> = counts.into_iter().filter(|(_, n)| *n >= 8).collect();
    top.sort_unstable_by_key(|&(delta, count)| (std::cmp::Reverse(count), delta));
    Ok(top.into_iter().take(16).map(|(delta, _)| delta).collect())
}

// 矩形边界取整规则与 x * grid / width 的分区一致，奇数宽高也逐点覆盖。
fn region(w: usize, h: usize, grid: usize, cell: usize) -> impl Iterator<Item = usize> + Clone {
    let (col, row) = (cell % grid, cell / grid);
    let xs = (col * w).div_ceil(grid)..((col + 1) * w).div_ceil(grid);
    let ys = (row * h).div_ceil(grid)..((row + 1) * h).div_ceil(grid);
    ys.flat_map(move |y| xs.clone().map(move |x| y * w + x))
}

pub(super) fn lookup<C: Coder>(coder: &mut C, src: &Img, dst: &Img, grid: usize, encode: bool, job: &Job) -> Result<Vec<[u8; 4]>, String> {
    let mut output = vec![[0; 4]; dst.w * dst.h];
    for cell in 0..grid * grid {
        job.check()?;
        let points = region(dst.w, dst.h, grid, cell);
        let mut table = if encode { templates::fit(dst, src, true, points.clone(), job)? } else { templates::identity() };
        templates::transfer(coder, src, &mut table, points.clone());
        for p in points {
            let px = src.pixel(p);
            output[p] = if px[0] == 0 { px } else { std::array::from_fn(|k| table[k][px[k] as usize]) };
        }
    }
    Ok(output)
}

// 每个输出颜色由 A、G、R、B 和常量 255 的线性组合预测，保存有符号 Q10 系数。
type Matrix = [[i16; 5]; 3];

fn fit_matrix(src: &Img, dst: &Img, points: impl Iterator<Item = usize>, job: &Job) -> Result<Matrix, String> {
    let mut normal = [[0f64; 8]; 5];
    for (i, p) in points.enumerate() {
        if i % 65536 == 0 {
            job.check()?;
        }
        let a = src.pixel(p);
        let b = dst.pixel(p);
        if a == b {
            continue;
        }
        let row = [a[0], a[1], a[2], a[3], 255, b[1], b[2], b[3]].map(f64::from);
        for j in 0..5 {
            for k in 0..8 {
                normal[j][k] += row[j] * row[k];
            }
        }
    }
    // 正则项使纯色区和恒定 Alpha 的正规方程仍然可解。
    for (j, row) in normal.iter_mut().enumerate() {
        row[j] += 1.0;
    }
    for j in 0..5 {
        let pivot = normal[j][j];
        let row = normal[j].map(|v| v / pivot);
        for (i, other) in normal.iter_mut().enumerate() {
            if i == j {
                continue;
            }
            let factor = other[j];
            for k in j..8 {
                other[k] -= factor * row[k];
            }
        }
        normal[j] = row;
    }
    Ok(std::array::from_fn(|k| std::array::from_fn(|j| (normal[j][k + 5] * 1024.0).round() as i16)))
}

pub(super) fn matrix<C: Coder>(coder: &mut C, src: &Img, dst: &Img, grid: usize, encode: bool, job: &Job) -> Result<Vec<[u8; 4]>, String> {
    let mut output = vec![[0; 4]; dst.w * dst.h];
    // 隐藏颜色可能由另外一套规则生成，和可见颜色分别拟合。
    let hidden = src.v[0].contains(&0);
    let cells = grid * grid;
    for cell in 0..cells + usize::from(hidden) {
        let points = region(dst.w, dst.h, if cell == cells { 1 } else { grid }, cell % cells).filter(|&p| (src.v[0][p] == 0) == (cell == cells));
        let mut transform = if encode { fit_matrix(src, dst, points.clone(), job)? } else { [[0; 5]; 3] };
        for value in transform.iter_mut().flatten() {
            *value = bits(coder, *value as u16 as u32, 16) as i16;
        }
        for p in points {
            let mut px = src.pixel(p);
            let input = [px[0], px[1], px[2], px[3], 255];
            for (k, row) in transform.iter().enumerate() {
                let sum: i32 = input.iter().zip(row).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum();
                px[k + 1] = ((sum + 512) >> 10).clamp(0, 255) as u8;
            }
            output[p] = px;
        }
    }
    Ok(output)
}
