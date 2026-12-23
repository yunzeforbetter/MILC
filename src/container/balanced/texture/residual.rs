//! B20D. All lossy operations are confined to the encoder's search.
//! References address original pixels. Corrections are exact in Z/256Z.
use super::*;

const BUCKETS: usize = 1 << 16;
pub(super) const INDEX: usize = 4 * BUCKETS;
pub(super) type Match = (usize, usize, Map);

// Independent sample sets keep local edits from destroying every key.
// Chroma survives additive luminance noise. A coarse key catches small RGB changes.
pub(super) fn anchors(data: &[u8], p: usize, w: usize) -> [usize; 4] {
    const SETS: [[usize; 4]; 4] = [
        [0, 2, 17, 27],
        [63, 61, 46, 36],
        [6, 25, 34, 55],
        [11, 31, 40, 58],
    ];
    std::array::from_fn(|j| {
        let at = |i: usize| px(data, p + i / 8 * w + i % 8);
        let base = at(SETS[j][0]);
        let mut h = 0u32;
        for &i in &SETS[j] {
            let x = at(i);
            let value = match j {
                2 => {
                    u32::from_le_bytes([x[0].wrapping_sub(x[1]), x[2].wrapping_sub(x[1]), x[3], 0])
                }
                3 => u32::from_le_bytes(x) & 0xf0f0f0f0,
                _ => u32::from_le_bytes(sub(x, base)),
            };
            h = (h.rotate_left(9) ^ value).wrapping_mul(0x9e3779b1);
        }
        j * BUCKETS + (h >> 16) as usize
    })
}

fn mag(x: u8) -> u32 {
    (x as i8).unsigned_abs() as u32
}
fn cost(d: Pixel) -> u32 {
    d.iter()
        .map(|&x| if x == 0 { 0 } else { 2 + mag(x).ilog2() })
        .sum()
}
fn green([r, g, b, a]: Pixel) -> Pixel {
    [r.wrapping_sub(g), g, b.wrapping_sub(g), a]
}
fn ungreen([r, g, b, a]: Pixel) -> Pixel {
    [r.wrapping_add(g), g, b.wrapping_add(g), a]
}

impl Dictionary {
    pub(super) fn near(&self, data: &[u8], p: usize, w: usize) -> Option<Match> {
        if self.weak.is_empty() {
            return None;
        }
        let wanted = block(data, p, w);
        // Count detail away from runs and flat edges, which the base predictor
        // already represents cheaply.
        let detail = (1..64)
            .filter(|&i| wanted[i] != wanted[i - 1] && (i < 8 || wanted[i] != wanted[i - 8]))
            .count();
        if detail < 30 {
            return None;
        }
        let projected = self.previous.and_then(|v| v.project(&self.frames, p, w));
        let mut best = None;
        let mut limit = (detail as u32) * 5;
        let mut visit = |id: usize, pos: usize| {
            let Some(f) = self.frames.get(id) else { return };
            let sw = f.w as usize;
            let at = |i: usize| px(&f.px, pos + i / 8 * sw + i % 8);
            // Majority colour offset estimated without allocating a histogram.
            let mut offset = [0; 4];
            let mut votes = 0;
            let mut small = 0;
            for i in [0, 12, 23, 29, 34, 40, 51, 63] {
                let d = sub(wanted[i], at(i));
                if d.iter().all(|&x| mag(x) <= 5) {
                    small += 1;
                }
                if votes == 0 {
                    offset = d;
                }
                votes += if d == offset { 1 } else { -1 };
            }
            if votes < 2 && small < 5 {
                return;
            }
            if votes < 2 {
                offset = [0; 4];
            }
            let src = block(&f.px, pos, sw);
            for delta in [offset, [0; 4]] {
                let mut score = if Some((id, pos)) == projected { 1 } else { 20 };
                if delta != [0; 4] {
                    score += 22;
                }
                let mut changed = 0;
                let mut large = 0;
                let mut last = [0; 4];
                for (&x, &y) in src.iter().zip(&wanted) {
                    let d = sub(sub(y, x), delta);
                    if d != [0; 4] {
                        changed += 1;
                        if d.iter().any(|&v| mag(v) > 6) {
                            large += 1;
                        }
                        if large > 18 {
                            score = limit;
                            break;
                        }
                        score += if d == last {
                            2
                        } else {
                            1 + cost(d).min(cost(green(d)))
                        };
                        last = d;
                        if score >= limit {
                            break;
                        }
                    }
                }
                if score < limit && (changed <= 16 || large <= 2) {
                    let mut m = Map::default();
                    m.mode = u8::from(delta != [0; 4]);
                    m.colors[0] = delta;
                    best = Some((id, pos, m));
                    limit = score;
                }
                if offset == [0; 4] {
                    break;
                }
            }
        };
        if let Some((id, pos)) = projected {
            visit(id, pos);
        }
        for k in anchors(data, p, w) {
            let r = self.weak[k];
            if r.frame != 0 {
                visit((self.count - r.frame) as usize, r.pos as usize);
            }
        }
        for (id, f) in self.frames.iter().take(3).enumerate() {
            if f.w as usize == w && p / w + 8 <= f.h as usize {
                visit(id, p);
            }
        }
        best
    }
}

// Prefix trees for folded signed bytes, split by channel and mask density.
// B20D reserves flags 5400..=7647. Nonzero values are represented exactly,
// including the asymmetric signed endpoint -128.
fn channel<C: Coder>(c: &mut C, m: &mut Model, ctx: usize, x: u8) -> u8 {
    let folded = (x << 1) ^ ((x as i8 >> 7) as u8);
    let mut node = 1usize;
    for bit in (0..8).rev() {
        node = node * 2 + usize::from(m.flag(c, 5600 + 256 * ctx + node, (folded >> bit) & 1 != 0));
    }
    let z = node as u8;
    (z >> 1) ^ 0u8.wrapping_sub(z & 1)
}

// Keep residuals separate from Previous::to, which is a reusable prediction.
pub(super) fn correct<C: Coder, const WRITE: bool>(
    c: &mut C,
    m: &mut Model,
    prediction: &mut Tile,
    target: &Tile,
) -> Result<usize, String> {
    let mut errors = [[0u8; 4]; 64];
    let mut count = 0;
    let mut costs = [0u32; 2];
    if WRITE {
        for (i, d) in errors.iter_mut().enumerate() {
            *d = sub(target[i], prediction[i]);
            if *d != [0; 4] {
                count += 1;
                costs[0] += cost(*d);
                costs[1] += cost(green(*d));
            }
        }
    }
    if !m.flag(c, 5400, count != 0) {
        return Ok(0);
    }
    let dense = m.flag(c, 5401, count > 18);
    let decorrelate = m.flag(c, 5402 + usize::from(dense), costs[1] < costs[0]);
    let base = 5410 + usize::from(dense) * 32;
    let mut prior = [0; 4];
    let mut seen = 0;
    let mut upper = 0u8;
    for y in 0..8 {
        let row = &errors[8 * y..8 * y + 8];
        let nonempty = WRITE && row.iter().any(|&v| v != [0; 4]);
        if !m.flag(c, base + usize::from(upper != 0), nonempty) {
            upper = 0;
            continue;
        }
        let mut mask = 0u8;
        for x in 0..8 {
            let i = y * 8 + x;
            let ctx = ((mask as usize & 1) << 1) + ((upper >> (7 - x)) & 1) as usize;
            mask <<= 1;
            if !m.flag(c, base + 2 + ctx, errors[i] != [0; 4]) {
                continue;
            }
            mask |= 1;
            let mut d = if decorrelate {
                green(errors[i])
            } else {
                errors[i]
            };
            if seen > 0 && m.flag(c, base + 6 + ctx, d == prior) {
                d = prior;
            } else {
                for (k, v) in d.iter_mut().enumerate() {
                    *v = channel(c, m, usize::from(dense) * 4 + k, *v);
                }
                if d == [0; 4] {
                    return Err(BAD.into());
                }
                prior = d;
            }
            seen += 1;
            let delta = if decorrelate { ungreen(d) } else { d };
            prediction[i] = add(prediction[i], delta);
        }
        if mask == 0 {
            return Err(BAD.into());
        }
        upper = mask;
    }
    if seen == 0 || dense != (seen > 18) {
        return Err(BAD.into());
    }
    Ok(seen)
}
