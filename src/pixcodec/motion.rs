//! 从局部纹理投票得到整图的平移与颜色偏移。只在编码端搜索，解码端直接读取候选。
use super::{bits, Coder, Img, Job, VecDeque, REF_WINDOW};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Motion {
    pub distance: usize,
    dx: i32,
    dy: i32,
    delta: [u8; 4],
}

impl Motion {
    fn source(self, other: &Img, x: usize, y: usize) -> Option<usize> {
        let (rx, ry) = (x as i64 + self.dx as i64, y as i64 + self.dy as i64);
        if rx < 0 || ry < 0 || rx >= other.w as i64 || ry >= other.h as i64 {
            return None;
        }
        Some(ry as usize * other.w + rx as usize)
    }

    fn matches(self, cur: &Img, p: usize, other: &Img, q: usize) -> bool {
        (0..4).all(|k| cur.v[k][p] == other.v[k][q].wrapping_add(self.delta[k]))
    }

    pub fn copy(self, cur: &mut Img, p: usize, other: &Img, q: usize) {
        for k in 0..4 {
            cur.v[k][p] = other.v[k][q].wrapping_add(self.delta[k]);
        }
    }
}

// 相邻像素的差值在统一换色后仍相同。碰撞只影响搜索，逐像素匹配决定能否复用。
fn key(im: &Img, p: usize) -> Option<u32> {
    let g = &im.v[1];
    let a = &im.v[0];
    let bytes =
        [g[p + 1].wrapping_sub(g[p]), g[p + im.w].wrapping_sub(g[p]), g[p + im.w + 1].wrapping_sub(g[p]), a[p + im.w + 1].wrapping_sub(a[p])];
    let value = u32::from_le_bytes(bytes);
    (value != 0).then_some(value)
}

const MAX_SHIFT: i32 = 127;

/// 用单张图的定长哈希表查询最近 16 张的稀疏采样点，避免搜索所有平移向量。
pub(super) fn choose(cur: &Img, history: &VecDeque<Img>, job: &Job) -> Result<Option<Motion>, String> {
    if history.is_empty() || cur.w < 8 || cur.h < 8 {
        return Ok(None);
    }
    let mut table = vec![usize::MAX; 1 << 16];
    let slot = |key: u32| (super::mix(key) >> 16) as usize;
    for y in 0..cur.h - 1 {
        if y % 64 == 0 {
            job.check()?;
        }
        for x in 0..cur.w - 1 {
            let p = y * cur.w + x;
            if let Some(k) = key(cur, p) {
                table[slot(k)] = p;
            }
        }
    }
    let mut top = None;
    let mut best = 2usize;
    let mut votes = HashMap::new();
    for (index, other) in history.iter().enumerate() {
        job.check()?;
        if other.w < 2 || other.h < 2 {
            continue;
        }
        if (cur.w, cur.h) == (other.w, other.h) && cur.v == other.v {
            return Ok(Some(Motion { distance: index + 1, ..Motion::default() }));
        }
        votes.clear();
        let stride = (other.w.max(other.h) / 64).max(5);
        for y in (0..other.h - 1).step_by(stride) {
            for x in (0..other.w - 1).step_by(stride) {
                let q = y * other.w + x;
                let Some(k) = key(other, q) else { continue };
                let p = table[slot(k)];
                if p == usize::MAX || key(cur, p) != Some(k) {
                    continue;
                }
                let dx = x as i64 - (p % cur.w) as i64;
                let dy = y as i64 - (p / cur.w) as i64;
                if dx.abs() > MAX_SHIFT as i64 || dy.abs() > MAX_SHIFT as i64 {
                    continue;
                }
                let delta = std::array::from_fn(|c| cur.v[c][p].wrapping_sub(other.v[c][q]));
                let motion = Motion { distance: index + 1, dx: dx as i32, dy: dy as i32, delta };
                let count = votes.entry(motion).or_insert(0usize);
                *count += 1;
                if *count > best {
                    best = *count;
                    top = Some(motion);
                }
            }
        }
    }
    let Some(motion) = top else { return Ok(None) };
    let other = &history[motion.distance - 1];
    // 忽略平坦背景的票数，避免仅因透明边缘相同就切换到整图模式。
    let (mut matched, mut textured, mut samples, mut hits) = (0usize, 0usize, 0usize, 0usize);
    for y in (0..cur.h - 1).step_by(3) {
        for x in (0..cur.w - 1).step_by(3) {
            let p = y * cur.w + x;
            let equal = motion.source(other, x, y).is_some_and(|q| motion.matches(cur, p, other, q));
            samples += 1;
            hits += usize::from(equal);
            if key(cur, p).is_some() {
                textured += 1;
                matched += usize::from(equal);
            }
        }
    }
    Ok((hits * 3 >= samples * 2 && textured > 0 && matched * 3 >= textured * 2).then_some(motion))
}

pub(super) fn signal<C: Coder>(coder: &mut C, chosen: Option<Motion>, window: &VecDeque<Img>) -> Result<Option<Motion>, String> {
    if window.is_empty() || coder.code(chosen.is_some() as u32, 2048) == 0 {
        return Ok(None);
    }
    let m = chosen.unwrap_or_default();
    let distance = bits(coder, m.distance.saturating_sub(1) as u32, 4) as usize + 1;
    if distance > window.len() || distance > REF_WINDOW {
        return Err("整图模板索引无效".into());
    }
    let mut result = Motion { distance, ..Motion::default() };
    if coder.code((m.dx != 0 || m.dy != 0) as u32, 32768) != 0 {
        result.dx = bits(coder, (m.dx + MAX_SHIFT) as u32, 8) as i32 - MAX_SHIFT;
        result.dy = bits(coder, (m.dy + MAX_SHIFT) as u32, 8) as i32 - MAX_SHIFT;
        if result.dx > MAX_SHIFT || result.dy > MAX_SHIFT {
            return Err("整图模板位移无效".into());
        }
    }
    if coder.code((m.delta != [0; 4]) as u32, 16384) != 0 {
        for (value, input) in result.delta.iter_mut().zip(m.delta) {
            *value = bits(coder, input as u32, 8) as u8;
        }
    }
    Ok(Some(result))
}

/// 先发整图完全匹配标记，局部改动时按左、上匹配状态编码一行掩码。
pub(super) struct Overlay<'a> {
    motion: Motion,
    other: &'a Img,
    exact: bool,
    above: Vec<bool>,
    counts: [[u32; 2]; 4],
}

impl<'a> Overlay<'a> {
    pub fn new<C: Coder>(coder: &mut C, motion: Motion, cur: &Img, other: &'a Img, encode: bool, job: &Job) -> Result<Self, String> {
        let mut exact = encode;
        if encode {
            for y in 0..cur.h {
                job.check()?;
                if !(0..cur.w).all(|x| motion.source(other, x, y).is_some_and(|q| motion.matches(cur, y * cur.w + x, other, q))) {
                    exact = false;
                    break;
                }
            }
        }
        exact = coder.code(exact as u32, 32768) != 0;
        Ok(Self { motion, other, exact, above: vec![true; cur.w], counts: [[1, 1]; 4] })
    }

    pub fn try_copy<C: Coder>(&mut self, coder: &mut C, cur: &mut Img, x: usize, y: usize, encode: bool) -> Result<bool, String> {
        let p = y * cur.w + x;
        let Some(q) = self.motion.source(self.other, x, y) else {
            if self.exact {
                return Err("整图模板范围无效".into());
            }
            self.above[x] = false;
            return Ok(false);
        };
        if !self.exact {
            let context = usize::from(self.above[x]) * 2 + usize::from(x == 0 || self.above[x - 1]);
            let counts = &mut self.counts[context];
            let probability = counts[1] * 65536 / (counts[0] + counts[1]);
            let equal = encode && self.motion.matches(cur, p, self.other, q);
            let same = coder.code(equal as u32, probability) != 0;
            counts[usize::from(same)] += 1;
            if counts[0] + counts[1] >= 16384 {
                *counts = counts.map(|n| n.div_ceil(2));
            }
            self.above[x] = same;
            if !same {
                return Ok(false);
            }
        }
        self.motion.copy(cur, p, self.other, q);
        Ok(true)
    }
}
