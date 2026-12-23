// SPDX-License-Identifier: Apache-2.0
//! Opacity contour model. Only previously reconstructed samples enter a key.
use super::{Job, BAD};
use crate::ac::{Coder, Dec, Enc};

#[derive(Default, Clone, Copy)]
struct Pair([u16; 2]);

impl Pair {
    #[inline]
    fn p(&self, parent: u32, weight: u32) -> u32 {
        let [a, b] = self.0.map(u32::from);
        ((b << 16) + weight * parent) / (a + b + weight)
    }
    #[inline]
    fn learn(&mut self, b: usize) {
        self.0[b] += 1;
        if self.0[b] >= 4096 {
            self.0[0] >>= 1;
            self.0[1] >>= 1;
        }
    }
}

#[inline]
fn code<C: Coder>(c: &mut C, bit: bool, base: &mut Pair, mid: &mut Pair, fine: &mut Pair) -> bool {
    // Back off to progressively broader neighbourhoods when the
    // fine context has little history. Identical integer math on decode.
    let p = base.p(32768, 1);
    let p = mid.p(p, 8);
    let p = fine.p(p, 5);
    let b = c.code(u32::from(bit), p.clamp(1, 65535)) as usize;
    base.learn(b);
    mid.learn(b);
    fine.learn(b);
    b != 0
}

#[inline]
fn bucket(a: u8) -> usize {
    match a {
        0 => 0,
        255 => 7,
        _ => 1 + ((a as usize * 6) >> 8),
    }
}
#[inline]
fn mix(mut k: u32) -> usize {
    k ^= k >> 16;
    k = k.wrapping_mul(0x9e3779b1);
    (k >> 16) as usize
}

#[derive(Clone, Copy, Default)]
struct Match {
    key: u32,
    value: u8,
    run: u8,
}

struct Model {
    base: Vec<[Pair; 2]>,
    mid: Vec<[Pair; 2]>,
    fine: Vec<[Pair; 2]>,
    literal: Vec<[Pair; 256]>,
    slope: Vec<[Pair; 256]>,
    edge: Vec<Pair>,
    dict: Vec<Match>,
    seen: Vec<Pair>,
}
impl Model {
    fn new() -> Self {
        Self {
            base: vec![Default::default(); 64],
            mid: vec![Default::default(); 4096],
            fine: vec![Default::default(); 65536],
            literal: vec![[Pair::default(); 256]; 8],
            slope: vec![[Pair::default(); 256]; 64],
            edge: vec![Pair::default(); 1048576],
            dict: vec![Match::default(); 65536],
            seen: vec![Pair::default(); 2048],
        }
    }
    fn plane<C: Coder>(&mut self, c: &mut C, s: &mut [u8], w: usize) {
        let mut streak = 0usize;
        for i in 0..s.len() {
            let x = i % w;
            let l = if x > 0 { s[i - 1] } else { 0 };
            let u = if i >= w { s[i - w] } else { 0 };
            let a = if i >= w && x > 0 { s[i - w - 1] } else { 0 };
            let b = if i >= w && x + 1 < w { s[i - w + 1] } else { 0 };
            let ll = if x >= 2 { s[i - 2] } else { 0 };
            let uu = if i >= 2 * w { s[i - 2 * w] } else { 0 };
            let aa = if i >= w && x >= 2 { s[i - w - 2] } else { 0 };
            let bb = if i >= w && x + 2 < w { s[i - w + 2] } else { 0 };
            let ca = bucket(l) * 8 + bucket(u);
            let cb = ca * 64 + bucket(a) * 8 + bucket(b);
            let ext = ((bucket(ll) * 8 + bucket(uu)) * 8 + bucket(aa)) * 8 + bucket(bb);
            let cc = mix((cb * 4096 + ext) as u32);
            let v = s[i];
            let flat = l == u && a == l && b == l && matches!(l, 0 | 255);
            // Hash collisions can only alter the proposal. An explicit bit
            // confirms equality before a prior opacity sample is reused.
            let key = u32::from_le_bytes([l, u, a, b]).wrapping_mul(0x9e3779b1)
                ^ u32::from_le_bytes([ll, uu, aa, bb]);
            let entry = &mut self.dict[mix(key)];
            let hit = !flat && entry.run != 0 && entry.key == key;
            let mut copy = false;
            if hit {
                let id =
                    ((streak.min(7) * 8 + entry.run.min(7) as usize) * 8 + bucket(entry.value)) * 4
                        + usize::from(l == u) * 2
                        + usize::from(entry.value == l || entry.value == u);
                let p = &mut self.seen[id];
                let prob = p.p(32768, 1);
                copy = c.code(u32::from(v == entry.value), prob.clamp(1, 65535)) != 0;
                p.learn(copy as usize);
            }
            let pred =
                (l as i32 + u as i32 - a as i32).clamp(l.min(u) as i32, l.max(u) as i32) as u8;
            let first = if pred < 128 { 0 } else { 255 };
            // Preserve both endpoints explicitly. For intermediate alpha the
            // binary tree learns the sample conditioned on the contour.
            let value = if copy {
                entry.value
            } else if code(
                c,
                v == first,
                &mut self.base[ca][0],
                &mut self.mid[cb][0],
                &mut self.fine[cc][0],
            ) {
                first
            } else if code(
                c,
                v == 255 - first,
                &mut self.base[ca][1],
                &mut self.mid[cb][1],
                &mut self.fine[cc][1],
            ) {
                255 - first
            } else {
                let mut node = 1;
                let z = bucket(pred);
                let spread = bucket(l.abs_diff(u).max(a.abs_diff(b)));
                for shift in (0..8).rev() {
                    let k = cb * 256 + node;
                    let bit = code(
                        c,
                        (v >> shift) & 1 != 0,
                        &mut self.literal[z][node],
                        &mut self.slope[spread * 8 + z][node],
                        &mut self.edge[k],
                    );
                    node = node * 2 + bit as usize;
                }
                node as u8
            };
            if !flat {
                entry.run = if copy { entry.run.saturating_add(1) } else { 1 };
                entry.key = key;
                entry.value = value;
                streak = if copy { streak + 1 } else { 0 };
            }
            s[i] = value;
        }
    }
}
pub(super) fn encode(
    alpha: &[u8],
    dims: &[(u32, u32, usize)],
    job: &Job,
) -> Result<Vec<u8>, String> {
    let mut enc = Enc::new();
    let mut model = Model::new();
    let mut current = vec![];
    for &(w, h, start) in dims {
        job.check()?;
        let plane = &alpha[start..start + (w * h) as usize];
        current.clear();
        current.extend_from_slice(plane);
        model.plane(&mut enc, &mut current, w as usize);
        debug_assert_eq!(current, plane);
    }
    Ok(enc.finish())
}
pub(super) fn decode(
    data: &[u8],
    masks: &[(u32, u32, usize)],
    total: usize,
    job: &Job,
) -> Result<Vec<u8>, String> {
    if data.len() < 4 {
        return Err(BAD.into());
    }
    let mut dec = Dec::new(data);
    let mut model = Model::new();
    let mut alpha = vec![0; total];
    for &(w, h, i) in masks {
        job.check()?;
        model.plane(&mut dec, &mut alpha[i..i + (w * h) as usize], w as usize);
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
    fn exact_across_sizes_shifts_noise_and_repeated_edges() {
        let job = Job::new();
        let mut alpha = vec![];
        let mut dims = vec![];
        let mut seed = 199u32;
        for (w, h) in [
            (1, 1),
            (1, 79),
            (77, 1),
            (2, 2),
            (73, 77),
            (73, 77),
            (51, 63),
            (511, 257),
        ] {
            dims.push((w, h, alpha.len()));
            for i in 0..w * h {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = i % w;
                let y = i / w;
                alpha.push(if w == 511 {
                    (seed >> 20) as u8
                } else if x < y % 19 {
                    0
                } else if x > y % 19 + 8 {
                    255
                } else {
                    ((x + y) * 13) as u8
                });
            }
        }
        let encoded = encode(&alpha, &dims, &job).unwrap();
        assert_eq!(decode(&encoded, &dims, alpha.len(), &job).unwrap(), alpha);
        assert_eq!(encoded, encode(&alpha, &dims, &job).unwrap());
        for n in [0, 1, 2, 3, encoded.len() / 2, encoded.len() - 1] {
            assert!(decode(&encoded[..n], &dims, alpha.len(), &job).is_err());
        }
        let mut tail = encoded;
        tail.push(1);
        assert!(decode(&tail, &dims, alpha.len(), &job).is_err());
    }
    #[test]
    fn shifted_smooth_contours_beat_restarting_the_model() {
        let job = Job::new();
        let mut alpha = vec![];
        let mut dims = vec![];
        let mut reset = 0;
        for j in 0..25 {
            let start = alpha.len();
            dims.push((83, 71, start));
            for y in 0..71 {
                for x in 0..83 {
                    let dist = ((x - 30 - j / 2) * (x - 30 - j / 2)
                        + (y - 27 - j % 7) * (y - 27 - j % 7))
                        as i32;
                    alpha.push((3300 - dist * 8).clamp(0, 255) as u8);
                }
            }
            reset += encode(&alpha[start..], &[(83, 71, 0)], &job).unwrap().len() - 4;
        }
        let encoded = encode(&alpha, &dims, &job).unwrap();
        assert!(encoded.len() * 2 < reset);
        assert_eq!(decode(&encoded, &dims, alpha.len(), &job).unwrap(), alpha);
    }
}
