//! 同尺寸图片间的可逆通道查表和区域拼接。采样只负责筛选，实际复制前比较完整像素。
use super::{bits, residual, restore, Coder, Img, Job, VecDeque};

const MAX_SOURCES: usize = 3;
pub(super) type Map = [[u8; 256]; 4];

#[derive(Default)]
pub(super) struct Plan {
    sources: Vec<usize>, // 最近的参考图编号为 0
    map: Option<Box<Map>>,
    keep_hidden: bool,
}

pub(super) fn identity() -> Box<Map> {
    Box::new([std::array::from_fn(|v| v as u8); 4])
}

fn matches(cur: &Img, other: &Img, pos: usize) -> bool {
    (0..4).all(|k| cur.v[k][pos] == other.v[k][pos])
}

// 统计每个输入值最常对应的输出值。局部编辑和剪切饱和区造成的例外由掩码处理。
pub(super) fn fit(
    cur: &Img,
    other: &Img,
    keep_hidden: bool,
    points: impl Iterator<Item = usize> + Clone,
    job: &Job,
) -> Result<Box<Map>, String> {
    let mut map = identity();
    let mut counts = vec![0u32; 256 * 256];
    for (k, row) in map.iter_mut().enumerate() {
        if points.clone().all(|p| cur.v[k][p] == other.v[k][p]) {
            continue;
        }
        counts.fill(0);
        for (j, i) in points.clone().enumerate() {
            let (x, y) = (other.v[k][i], cur.v[k][i]);
            if j % 65536 == 0 {
                job.check()?;
            }
            if keep_hidden && k > 0 && other.v[0][i] == 0 {
                continue;
            }
            let start = x as usize * 256;
            let count = start + y as usize;
            counts[count] += 1;
            let best = &mut row[x as usize];
            if counts[count] > counts[start + *best as usize] {
                *best = y;
            }
        }
    }
    Ok(map)
}

fn sample(cur: &Img) -> Vec<usize> {
    let mut points = Vec::new();
    let stride = (cur.w.max(cur.h) / 72).max(1);
    for y in (1..cur.h).step_by(stride) {
        for x in (1..cur.w).step_by(stride) {
            let i = y * cur.w + x;
            if (0..4).any(|k| {
                let plane = &cur.v[k];
                plane[i] != plane[i - 1] || plane[i] != plane[i - cur.w]
            }) {
                points.push(i);
            }
        }
    }
    points
}

// 在抽样点上测量同一输入值能否稳定映射到同一个输出值。首次观察不计入命中。
fn consistent(cur: &Img, other: &Img, points: &[usize]) -> usize {
    let mut lookup = [[None; 256]; 4];
    let mut hits = 0;
    for &p in points {
        // 隐藏颜色原样保留时，不让这些像素覆盖可见颜色的统计。
        if other.v[0][p] == 0 && matches(cur, other, p) {
            hits += 1;
            continue;
        }
        let mut matched = true;
        for (k, table) in lookup.iter_mut().enumerate() {
            let entry = &mut table[other.v[k][p] as usize];
            let expected = cur.v[k][p];
            matched &= *entry == Some(expected);
            *entry = Some(expected);
        }
        hits += usize::from(matched);
    }
    hits
}

pub(super) fn choose(cur: &Img, history: &VecDeque<Img>, has_motion: bool, job: &Job) -> Result<Plan, String> {
    let mut plan = Plan::default();
    if cur.w * cur.h < 1024 || history.is_empty() {
        return Ok(plan);
    }
    let points = sample(cur);
    if points.len() < 48 {
        return Ok(plan);
    }
    let mut candidates = Vec::new();
    let mut best_map = None;
    let mut map_hits = 0;
    for (index, other) in history.iter().enumerate() {
        if (other.w, other.h) != (cur.w, cur.h) {
            continue;
        }
        job.check()?;
        let hits: Vec<bool> = points.iter().map(|&i| matches(cur, other, i)).collect();
        let same = hits.iter().filter(|&&hit| hit).count();
        if same == points.len() && has_motion {
            return Ok(plan);
        }
        if same * 32 >= points.len() {
            candidates.push((index, hits));
        }
        if !has_motion && same * 2 < points.len() {
            let score = consistent(cur, other, &points);
            if score > map_hits && score * 2 >= points.len() {
                best_map = Some(index);
                map_hits = score;
            }
        }
    }
    if let Some(index) = best_map {
        let other = &history[index];
        // 编辑器常只对可见像素调色。透明区保留原色时，单独拟合可见区域。
        let mut hidden = 0;
        let mut preserved = 0;
        for &p in &points {
            if other.v[0][p] == 0 {
                hidden += 1;
                preserved += usize::from(matches(cur, other, p));
            }
        }
        let keep_hidden = hidden > 0 && preserved * 10 >= hidden * 9;
        let map = fit(cur, other, keep_hidden, 0..cur.w * cur.h, job)?;
        let hits = points
            .iter()
            .filter(|&&p| {
                if keep_hidden && other.v[0][p] == 0 {
                    matches(cur, other, p)
                } else {
                    (0..4).all(|k| map[k][other.v[k][p] as usize] == cur.v[k][p])
                }
            })
            .count();
        if hits * 5 >= points.len() * 4 {
            return Ok(Plan { sources: vec![index], map: Some(map), keep_hidden });
        }
    }

    // 按新覆盖的纹理点贪心添加参考图。小面积增益通常抵不过掩码和索引。
    let mut covered = vec![false; points.len()];
    for _ in 0..MAX_SOURCES {
        let mut best = None;
        let mut added = 0;
        for (index, hits) in &candidates {
            let gain = hits.iter().zip(&covered).filter(|(hit, used)| **hit && !**used).count();
            if gain > added {
                added = gain;
                best = Some((*index, hits));
            }
        }
        let Some((index, hits)) = best else { break };
        if added < 12 || added * 32 < points.len() {
            break;
        }
        plan.sources.push(index);
        for (used, hit) in covered.iter_mut().zip(hits) {
            *used |= *hit;
        }
    }
    let total = covered.iter().filter(|&&used| used).count();
    if total * 4 < points.len() || (has_motion && (plan.sources.len() < 2 || total * 10 < points.len() * 9)) {
        return Ok(Plan::default());
    }
    // 零散的命中会产生大量掩码边界。检查纹理点周围的十字邻域是否也由同一模板覆盖。
    let coherent = points
        .iter()
        .filter(|&&p| {
            plan.sources.iter().any(|&index| {
                let other = &history[index];
                matches(cur, other, p)
                    && matches(cur, other, p - 1)
                    && matches(cur, other, p - cur.w)
                    && (p % cur.w + 1 == cur.w || matches(cur, other, p + 1))
                    && (p + cur.w >= cur.w * cur.h || matches(cur, other, p + cur.w))
            })
        })
        .count();
    if coherent * 100 < total * 93 {
        return Ok(Plan::default());
    }
    Ok(plan)
}

// 映射表只写参考图实际使用的通道值。相邻色阶默认斜率为 1，以短码记录偏差。
pub(super) fn transfer<C: Coder>(coder: &mut C, other: &Img, map: &mut Map, points: impl Iterator<Item = usize> + Clone) {
    for (k, row) in map.iter_mut().enumerate() {
        let changed = row.iter().enumerate().any(|(i, &value)| i != value as usize);
        if coder.code(changed as u32, 32768) == 0 {
            continue;
        }
        let mut present = [false; 256];
        for p in points.clone() {
            present[other.v[k][p] as usize] = true;
        }
        let mut offset = 0;
        for (x, &used) in present.iter().enumerate() {
            if !used {
                continue;
            }
            let base = (x as i32 + offset).clamp(0, 255);
            let input = residual(row[x], base);
            let symbol = if coder.code((input != 0) as u32, 16384) == 0 {
                0
            } else if coder.code((input > 2) as u32, 8192) == 0 {
                1 + bits(coder, input.saturating_sub(1), 1)
            } else {
                bits(coder, input, 8)
            };
            row[x] = restore(symbol, base);
            offset = row[x] as i32 - x as i32;
        }
    }
}

pub(super) struct Overlay<'a> {
    refs: Vec<&'a Img>,
    map: Option<Box<Map>>,
    keep_hidden: bool,
    above: Vec<usize>,
    counts: [[[u32; 2]; 4]; MAX_SOURCES],
}

pub(super) fn signal<'a, C: Coder>(coder: &mut C, plan: Plan, cur: &Img, window: &'a VecDeque<Img>) -> Result<Option<Overlay<'a>>, String> {
    if window.is_empty() || coder.code((!plan.sources.is_empty()) as u32, 4096) == 0 {
        return Ok(None);
    }
    let count = bits(coder, plan.sources.len().saturating_sub(1) as u32, 2) as usize + 1;
    if count > MAX_SOURCES {
        return Err("组合模板数量越界".into());
    }
    let mut refs = Vec::with_capacity(count);
    for i in 0..count {
        let index = bits(coder, plan.sources.get(i).copied().unwrap_or(0) as u32, 4) as usize;
        let img = window.get(index).ok_or("组合模板索引无效")?;
        if (img.w, img.h) != (cur.w, cur.h) {
            return Err("组合模板尺寸不符".into());
        }
        refs.push(img);
    }
    let map = if count == 1 && coder.code(plan.map.is_some() as u32, 32768) != 0 {
        let mut values = plan.map.unwrap_or_else(identity);
        transfer(coder, refs[0], &mut values, 0..cur.w * cur.h);
        Some(values)
    } else {
        None
    };
    let keep_hidden = map.is_some() && coder.code(plan.keep_hidden as u32, 32768) != 0;
    Ok(Some(Overlay { refs, map, keep_hidden, above: vec![0; cur.w], counts: [[[1, 1]; 4]; MAX_SOURCES] }))
}

impl Overlay<'_> {
    pub(super) fn try_copy<C: Coder>(&mut self, coder: &mut C, cur: &mut Img, x: usize, y: usize, encode: bool) -> bool {
        let pos = y * cur.w + x;
        let above = self.above[x];
        let left = if x == 0 { above } else { self.above[x - 1] };
        // 多张模板在透明区可能完全相同。沿用左邻或上邻的模板可以减少切换。
        let preferred = if left < self.refs.len() { left } else { above.min(self.refs.len() - 1) };
        for step in 0..self.refs.len() {
            let index = if step == 0 {
                preferred
            } else if step <= preferred {
                step - 1
            } else {
                step
            };
            let source = self.refs[index];
            let predicted: [u8; 4] = std::array::from_fn(|k| {
                let value = source.v[k][pos];
                if self.keep_hidden && source.v[0][pos] == 0 {
                    value
                } else {
                    self.map.as_ref().map_or(value, |table| table[k][value as usize])
                }
            });
            let hit = encode && (0..4).all(|k| predicted[k] == cur.v[k][pos]);
            let context = 2 * usize::from(above == index) + usize::from(left == index);
            let counts = &mut self.counts[index][context];
            let prob = counts[1] * 65536 / (counts[0] + counts[1]);
            let copy = coder.code(hit as u32, prob) != 0;
            counts[usize::from(copy)] += 1;
            if counts[0] + counts[1] >= 16384 {
                *counts = counts.map(|n| n.div_ceil(2));
            }
            if copy {
                for k in 0..4 {
                    cur.v[k][pos] = predicted[k];
                }
                self.above[x] = index;
                return true;
            }
        }
        self.above[x] = self.refs.len();
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{mix, Decoder, Encoder};
    use crate::RgbaImage;

    fn texture(seed: u32) -> RgbaImage {
        let px = (0..96 * 96)
            .flat_map(|i| {
                let [r, g, b, _] = mix(seed + i).to_le_bytes();
                [r, g, b, if i % 5 == 0 { 0 } else { 255 }]
            })
            .collect();
        RgbaImage { w: 96, h: 96, px }
    }

    fn check(images: &[RgbaImage], sources: usize, mapped: bool) {
        let job = Job::new();
        let mut encoder = Encoder::new(false);
        let (target, templates) = images.split_last().unwrap();
        for img in templates {
            encoder.add(img, &job).unwrap();
        }
        let plan = choose(&Img::from_rgba(target), &encoder.window, false, &job).unwrap();
        assert_eq!(plan.sources.len(), sources);
        assert_eq!(plan.map.is_some(), mapped);
        if mapped {
            assert!(plan.keep_hidden);
        }
        encoder.add(target, &job).unwrap();
        let flags = encoder.model.experts.features << 1;
        let stream = encoder.finish();
        assert_eq!(stream[4], flags);
        assert_eq!(stream.starts_with(super::super::PREDICTION_TAG), flags > 0 && flags < 16);
        assert_eq!(stream.starts_with(super::super::COLOUR_TAG), (16..64).contains(&flags));
        assert_eq!(stream.starts_with(super::super::SHARED_TAG), flags >= 64);
        let mut decoder = Decoder::new(&stream).unwrap();
        for img in images {
            assert_eq!(decoder.next(img.w, img.h, &job).unwrap().px, img.px);
        }
        decoder.finish().unwrap();
    }

    #[test]
    fn three_sources_with_unmatched_pixels() {
        let mut images: Vec<_> = [0, 10000, 20000].into_iter().map(texture).collect();
        let mut combined = images[0].clone();
        for (i, px) in combined.px.chunks_exact_mut(4).enumerate() {
            let index = (i % 96) / 32;
            px.copy_from_slice(&images[index].px[4 * i..4 * i + 4]);
        }
        combined.px[5..15].fill(73);
        images.push(combined);
        check(&images, 3, false);
    }

    #[test]
    fn nonlinear_map_preserves_hidden_colours_and_edits() {
        let original = texture(1);
        let mut edited = original.clone();
        for p in edited.px.chunks_exact_mut(4) {
            if p[3] != 0 {
                p[0] = (p[0] as u32 * p[0] as u32 / 255) as u8;
                p[1] = p[1].saturating_add(42);
                p[2] = 255 - p[2];
            }
        }
        edited.px[1210..1230].fill(11);
        check(&[original, edited], 1, true);
    }
}
