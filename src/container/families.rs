//! Encoder-only grouping before MILC3 block boundaries. A fingerprint never
//! substitutes for a pixel or a file. The regular lossless encoders do that work.
use super::*;
use std::collections::HashMap;

const WINDOW: usize = 8192;
const KEEP: usize = 24;
const FANOUT: usize = 12;

struct Print {
    shape: Signature,
    dims: (u32, u32),
    keys: Vec<u64>,
}

fn fingerprint(img: &RgbaImage) -> Print {
    let (w, h) = (img.w as usize, img.h as usize);
    let mut keys = Vec::with_capacity(KEEP);
    // Bottom-k distinct non-flat patches at two scales. Absolute and
    // relative colours capture both exact repeats and uniformly tinted art.
    for side in [4, 8] {
        if w < side || h < side {
            continue;
        }
        let mut hashes = Vec::new();
        let stride = (w.max(h) / 64).max(side);
        for y in (0..=h - side).step_by(stride) {
            for x in (0..=w - side).step_by(stride) {
                let p = (y * w + x) * 4;
                let first = u32::from_le_bytes(img.px[p..p + 4].try_into().unwrap());
                let mut hash = side as u64;
                let mut different = false;
                for dy in (0..side).step_by(side / 4) {
                    for dx in (0..side).step_by(side / 4) {
                        let q = p + (dy * w + dx) * 4;
                        let value = u32::from_le_bytes(img.px[q..q + 4].try_into().unwrap());
                        different |= value != first;
                        let word = if side == 4 {
                            value
                        } else {
                            value.wrapping_sub(first)
                        };
                        hash = (hash ^ u64::from(word)).wrapping_mul(0x9e3779b185ebca87);
                    }
                }
                if different {
                    hashes.push((hash ^ (hash >> 29)) & !1 | u64::from(side == 8));
                }
            }
        }
        hashes.sort_unstable();
        hashes.dedup();
        keys.extend(hashes.into_iter().take(KEEP / 2));
    }
    Print {
        shape: signature(img),
        dims: (img.w, img.h),
        keys,
    }
}

fn chain(frames: &[Print], job: &Job) -> Result<(Vec<usize>, usize), String> {
    let n = frames.len();
    let mut postings = HashMap::<u64, Vec<usize>>::new();
    let mut edges = vec![Vec::new(); n];
    let mut counts = vec![0u8; n];
    let mut touched = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        job.check()?;
        for &key in &f.keys {
            let list = postings.entry(key).or_default();
            for &j in list.iter().rev().take(FANOUT) {
                if counts[j] == 0 {
                    touched.push(j);
                }
                counts[j] += 1;
            }
            list.push(i);
        }
        for j in touched.drain(..) {
            let hits = std::mem::take(&mut counts[j]);
            if hits >= 2 {
                edges[i].push((j, hits));
                edges[j].push((i, hits));
            }
        }
    }
    // Map a small neighbourhood in shape order for the fallback when
    // there are no common patches. No all-pairs distance matrix.
    let mut by_shape: Vec<_> = (0..n).collect();
    let center = std::array::from_fn(|i| {
        (frames.iter().map(|f| f.shape[i] as usize).sum::<usize>() / n) as u8
    });
    by_shape.sort_by_cached_key(|&i| {
        (
            frames[i].dims,
            signature_distance(&frames[i].shape, &center),
            i,
        )
    });
    let mut rank = vec![0; n];
    for (r, &i) in by_shape.iter().enumerate() {
        rank[i] = r;
    }
    let mut used = vec![false; n];
    let mut at = 0;
    let mut current = *by_shape.last().unwrap();
    let mut order = Vec::with_capacity(n);
    let mut matched = 0;
    while order.len() < n {
        job.check()?;
        used[current] = true;
        order.push(current);
        let f = &frames[current];
        let cost = |j: usize, hits: u8| {
            let shape = signature_distance(&f.shape, &frames[j].shape);
            (
                shape as i32 + 1800 * i32::from(f.dims != frames[j].dims) - i32::from(hits) * 2100,
                j,
            )
        };
        let r = rank[current];
        let radius = if n <= 512 { n } else { 48 };
        let nearby = &by_shape[r.saturating_sub(radius)..n.min(r + radius + 1)];
        let a = nearby
            .iter()
            .copied()
            .filter(|&j| !used[j])
            .map(|j| cost(j, 0))
            .min();
        let b = edges[current]
            .iter()
            .copied()
            .filter(|&(j, _)| !used[j])
            .map(|(j, h)| cost(j, h))
            .min();
        if let Some((_, j)) = b.filter(|s| a.is_none_or(|z| *s < z)) {
            current = j;
            matched += 1;
        } else if let Some((_, j)) = a {
            current = j;
        } else {
            while at < n && used[by_shape[at]] {
                at += 1;
            }
            if at < n {
                current = by_shape[at];
            }
        }
    }
    Ok((order, matched))
}

pub(super) fn enabled(level: Level, job: &Job) -> bool {
    // Shared prediction uses the device inside each shard. Preserve the CPU
    // family order so choosing a distance backend cannot change references.
    job.speed == Speed::Balanced && level == Level::Bytes && (job.matcher.is_none() || job.shared_bases)
}

pub(super) fn group(root: &Path, names: &mut [String], job: &Job) -> Result<(), String> {
    let is_png = |name: &String| pixel_format(name) == Some(image::ImageFormat::Png);
    let count = names.iter().filter(|s| is_png(s)).count();
    if count <= REF_WINDOW {
        return Ok(());
    }
    job.begin("跨块匹配 PNG 纹理", count as u64);
    let mut start = 0;
    let mut total = 0;
    let mut hits = 0;
    while start < names.len() {
        let mut frames = Vec::new();
        let mut slots = Vec::new();
        while start < names.len() && frames.len() < WINDOW {
            job.check()?;
            let i = start;
            start += 1;
            if !is_png(&names[i]) {
                continue;
            }
            job.advance(1);
            let path = root.join(&names[i]);
            let Some((w, h)) = peek_dim(&path, image::ImageFormat::Png) else {
                continue;
            };
            if w.min(h) < 4
                || u64::from(w) * u64::from(h) > 4 << 20
                || fs::metadata(&path).map_err(|e| e.to_string())?.len() > 16 << 20
            {
                continue;
            }
            let bytes = fs::read(path).map_err(|e| e.to_string())?;
            if let Some(img) = decode_8bit(&bytes, image::ImageFormat::Png) {
                frames.push(fingerprint(&img));
                slots.push(i);
            }
        }
        if frames.len() < 2 {
            continue;
        }
        // Preserve the sheet position for sets dominated by tiny sprites.
        // Their patches are too sparse for a reliable texture walk.
        let tiny = frames
            .iter()
            .filter(|f| f.dims.0.max(f.dims.1) <= 32)
            .count();
        let (order, matched) = if tiny > 512 && tiny * 2 > frames.len() {
            let mut groups = std::collections::BTreeMap::<_, Vec<usize>>::new();
            for (i, f) in frames.iter().enumerate() {
                groups.entry(f.dims).or_default().push(i);
            }
            let mut order: Vec<_> = (0..frames.len()).collect();
            for group in groups.values() {
                for batch in group.chunks(512).filter(|b| b.len() > REF_WINDOW) {
                    let shapes: Vec<_> = batch.iter().map(|&i| frames[i].shape).collect();
                    for (&dst, src) in batch.iter().zip(nearest_order(&shapes, job)?) {
                        order[dst] = batch[src];
                    }
                }
            }
            (order, 0)
        } else {
            chain(&frames, job)?
        };
        total += order.len();
        hits += matched;
        let mut old: Vec<_> = slots
            .iter()
            .map(|&i| std::mem::take(&mut names[i]))
            .collect();
        for (&dst, src) in slots.iter().zip(order) {
            names[dst] = std::mem::take(&mut old[src]);
        }
    }
    job.log(format!(
        "分块前纹理索引 {total} 张，按共享纹理相邻排列 {hits} 对"
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distant_texture_and_deterministic_order() {
        let mut frames: Vec<_> = (0..600)
            .map(|i| Print {
                shape: [(i % 256) as u8; GRID * GRID * 3],
                dims: (32, 32),
                keys: vec![],
            })
            .collect();
        frames[0].keys = vec![1, 2, 3, 4, 5, 6, 7, 8];
        frames[599].keys = frames[0].keys.clone();
        frames[599].shape = [18; GRID * GRID * 3];
        let job = Job::new();
        let (mut order, hits) = chain(&frames, &job).unwrap();
        assert_eq!(order, chain(&frames, &job).unwrap().0);
        assert!(hits >= 1 && order.windows(2).any(|p| p == [0, 599] || p == [599, 0]));
        order.sort_unstable();
        assert_eq!(order, (0..600).collect::<Vec<_>>());
        job.cancel();
        assert!(chain(&frames, &job).is_err());
    }
}
