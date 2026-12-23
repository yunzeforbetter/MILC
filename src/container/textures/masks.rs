// SPDX-License-Identifier: Apache-2.0
//! Adaptive opacity coding. Statistics persist within this block only.
use super::{Plane, BAD};
use crate::ac::{Coder, Dec, Enc};

#[derive(Clone, Copy, Default)]
pub(super) struct Counts([u16; 2]);

#[inline]
pub(super) fn flag<C: Coder>(c: &mut C, state: &mut Counts, bit: bool) -> bool {
    let f = &mut state.0;
    let total = u32::from(f[0]) + u32::from(f[1]);
    let p = ((2 * u32::from(f[1]) + 1) << 15) / (total + 1);
    let v = c.code(u32::from(bit), p.clamp(1, 65535)) as usize;
    f[v] += 1;
    if total >= 8192 {
        f[0] >>= 1;
        f[1] >>= 1;
    }
    v != 0
}

// Keep exact endpoints in their own bins. Interior bins are evenly spaced.
#[inline]
fn bin(a: u8, k: usize) -> usize {
    match a {
        0 => 0,
        255 => k - 1,
        _ => 1 + ((a as usize * (k - 2)) >> 8),
    }
}

struct Model {
    reuse: [Counts; 32],
    endpoints: Vec<[Counts; 2]>,
    residual: Vec<[Counts; 256]>,
}

impl Model {
    fn new() -> Self {
        Self {
            reuse: [Counts::default(); 32],
            endpoints: vec![[Counts::default(); 2]; 4096],
            residual: vec![[Counts::default(); 256]; 32],
        }
    }

    fn plane<C: Coder>(&mut self, c: &mut C, s: &mut [u8], w: usize, prev: &[u8]) {
        for i in 0..s.len() {
            let x = i % w;
            let l = if x > 0 { s[i - 1] } else { 0 };
            let u = if i >= w { s[i - w] } else { 0 };
            let a = if i >= w && x > 0 { s[i - 1 - w] } else { 0 };
            let b = if i >= w && x + 1 < w { s[i + 1 - w] } else { 0 };
            let v = s[i];
            // A matching texture context gives a proposal. Signal a separate
            // yes/no bit so a single sample difference always survives.
            if !prev.is_empty()
                && i >= w
                && x > 0
                && x + 1 < w
                && prev[i - 1] == l
                && prev[i - w] == u
                && prev[i - w - 1] == a
                && prev[i - w + 1] == b
            {
                let r = prev[i];
                let edge = l != u || u != a || u != b;
                if edge || r != l {
                    let left = x >= 2 && prev[i - 2] == s[i - 2];
                    let id = usize::from(edge) * 16
                        + usize::from(left) * 8
                        + usize::from(r == l) * 4
                        + bin(r, 4);
                    if flag(c, &mut self.reuse[id], r == v) {
                        s[i] = r;
                        continue;
                    }
                }
            }
            let ctx = ((bin(a, 8) * 8 + bin(b, 8)) * 8 + bin(u, 8)) * 8 + bin(l, 8);
            let pred =
                (l as i32 + u as i32 - a as i32).clamp(l.min(u) as i32, l.max(u) as i32) as u8;
            let first = if pred < 128 { 0 } else { 255 };
            if flag(c, &mut self.endpoints[ctx][0], v == first) {
                s[i] = first;
                continue;
            }
            if flag(c, &mut self.endpoints[ctx][1], v == 255 - first) {
                s[i] = 255 - first;
                continue;
            }
            let spread = l.abs_diff(u).max(a.abs_diff(b));
            let tree = &mut self.residual[bin(spread, 8) * 4 + bin(pred, 4)];
            let delta = if pred < 128 {
                v.wrapping_sub(pred)
            } else {
                pred.wrapping_sub(v)
            };
            let mut node = 1;
            for shift in (0..8).rev() {
                let b = flag(c, &mut tree[node], (delta >> shift) & 1 != 0);
                node = node * 2 + usize::from(b);
            }
            s[i] = if pred < 128 {
                pred.wrapping_add(node as u8)
            } else {
                pred.wrapping_sub(node as u8)
            };
        }
    }
}

pub(super) fn encode(planes: &[Plane], ids: &[usize]) -> Vec<u8> {
    let mut enc = Enc::new();
    let mut model = Model::new();
    let mut current = vec![];
    let mut prev: Option<&Plane> = None;
    for &id in ids {
        let p = &planes[id];
        current.clear();
        current.extend_from_slice(&p.samples);
        let reference = prev
            .filter(|r| r.size == p.size)
            .map_or(&[][..], |r| &r.samples);
        model.plane(&mut enc, &mut current, p.size.0 as usize, reference);
        debug_assert_eq!(current, p.samples);
        prev = Some(p);
    }
    enc.finish()
}

pub(super) fn decode(
    data: &[u8],
    masks: &[(u32, u32, usize)],
    total: usize,
) -> Result<Vec<u8>, String> {
    if data.len() < 4 {
        return Err(BAD.into());
    }
    let mut dec = Dec::new(data);
    let mut model = Model::new();
    let mut alpha = vec![0; total];
    let mut prev = None;
    for &(w, h, start) in masks {
        let n = (w * h) as usize;
        let (past, tail) = alpha.split_at_mut(start);
        let reference = if prev == Some((w, h)) {
            &past[start - n..]
        } else {
            &[]
        };
        model.plane(&mut dec, &mut tail[..n], w as usize, reference);
        prev = Some((w, h));
    }
    if !dec.complete() {
        return Err(BAD.into());
    }
    Ok(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shape_changes_edges_endpoints_and_carry() {
        let mut samples = vec![];
        let mut masks = vec![];
        let mut planes = vec![];
        for (j, (w, h)) in [
            (1, 2),
            (2, 1),
            (113, 101),
            (113, 101),
            (113, 101),
            (300, 400),
        ]
        .into_iter()
        .enumerate()
        {
            masks.push((w, h, samples.len()));
            let data: Vec<_> = (0..w * h)
                .map(|i| {
                    if j == 5 {
                        255
                    } else {
                        (i * 37 + u32::from(j == 3 && i == 303)) as u8
                    }
                })
                .collect();
            samples.extend_from_slice(&data);
            planes.push(Plane {
                size: (w, h),
                samples: data,
                feature: [0; 64],
            });
        }
        let mut stream = encode(&planes, &[0, 1, 2, 3, 4, 5]);
        assert_eq!(decode(&stream, &masks, samples.len()).unwrap(), samples);
        assert!(decode(&stream[..stream.len() - 1], &masks, samples.len()).is_err());
        stream.push(0);
        assert!(decode(&stream, &masks, samples.len()).is_err());
    }
}
