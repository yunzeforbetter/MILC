// SPDX-License-Identifier: Apache-2.0
//! Treat the index plane of a previous frame as a shape. Its palette is
//! ordered by first occurrence, so a bijective recolouring has the same key.
//! Keys are encoder-only hints. The decoder uses a checked backwards distance,
//! a colour table in reference order and, if needed, exact pixel corrections.
use super::{flag, slot, Coder, Counts, Frame, Integer, Job, Model, Plan, Work, BAD};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Mapping {
    pub back: usize,
    table: Vec<u32>,
    edits: usize,
}

fn signatures(f: &Frame) -> [u64; 4] {
    let mut sig = [(f.width as u64) << 32 | f.height as u64; 4];
    let mut mix = |k: usize, v: u8| {
        sig[k] = sig[k].wrapping_mul(0x100000001b3) ^ u64::from(v);
    };
    for (i, &index) in f.indices.iter().enumerate() {
        mix(0, index);
        mix(1, (f.data[index as usize] >> 24) as u8);
        // Coarse silhouette and interior boundaries tolerate edits elsewhere.
        if i % 37 == 0 {
            mix(2, (f.data[index as usize] >> 31) as u8);
            mix(3, u8::from(i > 0 && f.indices[i - 1] != index));
        }
    }
    sig
}

// Compute a modal target for each source index. The scratch histogram
// is reused across candidates and only touched cells are cleared.
fn compare(
    src: &Frame,
    dst: &Frame,
    back: usize,
    counts: &mut [u32],
    best: &mut Mapping,
    limit: &mut usize,
) {
    if src.width != dst.width || src.height != dst.height || src.indices.is_empty() {
        return;
    }
    let mut colours = [0u32; 256];
    let mut modes = [0u32; 256];
    let mut hits = 0;
    for (&key, &target) in src.indices.iter().zip(&dst.indices) {
        let j = key as usize;
        let value = dst.data[target as usize];
        let cell = &mut counts[j * 256 + target as usize];
        *cell += 1;
        if *cell > modes[j] || (*cell == modes[j] && value == src.data[j]) {
            hits += *cell - modes[j];
            modes[j] = *cell;
            colours[j] = value;
        }
    }
    for (&key, &target) in src.indices.iter().zip(&dst.indices) {
        counts[key as usize * 256 + target as usize] = 0;
    }
    let n = src.data.len();
    let changes = src
        .data
        .iter()
        .zip(&colours)
        .filter(|(a, b)| a != b)
        .count();
    let edits = src.indices.len() - hits as usize;
    let cost = n / 6 + changes * 2 + 3 + edits;
    if cost < *limit {
        *limit = cost;
        best.back = back;
        best.edits = edits;
        best.table.clear();
        best.table.extend_from_slice(&colours[..n]);
    }
}

pub(super) fn propose(
    frames: &[&Frame],
    plans: &mut [Plan],
    costs: Option<&[usize]>,
    job: &Job,
) -> Result<usize, String> {
    let mut counts = vec![0u32; 65536];
    let mut keys = HashMap::<(usize, u64), [usize; 2]>::new();
    let mut count = 0;
    for (i, &dst) in frames.iter().enumerate() {
        job.check()?;
        if dst.indices.is_empty() {
            continue;
        }
        let mut ids = [usize::MAX; 10];
        for (k, sig) in signatures(dst).into_iter().enumerate() {
            let pair = keys.entry((k, sig)).or_insert([usize::MAX; 2]);
            ids[k * 2..k * 2 + 2].copy_from_slice(pair);
            *pair = [i, pair[0]];
        }
        ids[8] = i.wrapping_sub(1);
        ids[9] = i.wrapping_sub(2);
        // The estimated mapping and corrections must fit the old per-frame cost.
        let mut limit = (dst.indices.len() / 6).min(costs.map_or(usize::MAX, |c| c[i]));
        for (pos, &j) in ids.iter().enumerate() {
            if j >= i || ids[..pos].contains(&j) {
                continue;
            }
            compare(
                frames[j],
                dst,
                i - j,
                &mut counts,
                &mut plans[i].shape,
                &mut limit,
            );
        }
        count += usize::from(plans[i].shape.back != 0);
    }
    Ok(count)
}

#[derive(Default)]
pub(super) struct State {
    active: Counts,
    back: Integer,
    recolour: Counts,
    changed: [Counts; 8],
    cached: [Counts; 4],
    exceptions: Counts,
    edits: [Counts; 32],
    recent: Vec<[u32; 4]>,
}

impl Model {
    pub(super) fn shape<C: Coder, F: std::borrow::Borrow<Frame>>(
        &mut self,
        c: &mut C,
        f: &mut Work,
        past: &[F],
        map: &Mapping,
    ) -> Result<bool, String> {
        if past.is_empty() || !flag(c, &mut self.shapes.active, map.back != 0) {
            return Ok(false);
        }
        let back = 1 + self.shapes.back.code(c, map.back.saturating_sub(1))?;
        let src: &Frame = past[past.len().checked_sub(back).ok_or(BAD)?].borrow();
        if src.width != f.width || src.height != f.height || src.indices.is_empty() {
            return Err(BAD.into());
        }
        let mut table = [0u32; 256];
        if flag(c, &mut self.shapes.recolour, map.table != src.data) {
            if self.shapes.recent.is_empty() {
                self.shapes.recent.resize(4096, [0; 4]);
            }
            let mut last = 0u32;
            let mut prev = false;
            for (j, &old) in src.data.iter().enumerate() {
                let value = map.table.get(j).copied().unwrap_or_default();
                let key = slot(old) & 4095;
                let ctx =
                    usize::from(prev) + 2 * usize::from(old >> 24 == 255) + 4 * usize::from(j == 0);
                prev = flag(c, &mut self.shapes.changed[ctx], value != old);
                if !prev {
                    table[j] = old;
                    continue;
                }
                let recent = self.shapes.recent[key];
                let p = recent
                    .iter()
                    .enumerate()
                    .find_map(|(i, &v)| {
                        (!recent[..i].contains(&v)
                            && flag(c, &mut self.shapes.cached[i], value == v))
                        .then_some(v)
                    })
                    .unwrap_or_else(|| {
                        self.literal(
                            c,
                            value,
                            [old, last, recent[0], (last & 0xffffff) | (old & 0xff000000)],
                            true,
                        )
                    });
                let rank = recent.iter().position(|&v| v == p).unwrap_or(3);
                self.shapes.recent[key][..=rank].rotate_right(1);
                self.shapes.recent[key][0] = p;
                last = p;
                table[j] = p;
            }
        } else {
            table[..src.data.len()].copy_from_slice(&src.data);
        }
        let sparse = flag(c, &mut self.shapes.exceptions, map.edits != 0);
        let mut edits = 0;
        for (i, &key) in src.indices.iter().enumerate() {
            let p = table[key as usize];
            if !sparse {
                f.data[i] = p;
                continue;
            }
            let x = i % f.width;
            let left = x > 0;
            let up = i >= f.width;
            let l = if left { f.data[i - 1] } else { 0 };
            let u = if up { f.data[i - f.width] } else { 0 };
            let ctx = usize::from(p == l)
                + 2 * usize::from(p == u)
                + 4 * usize::from(left && l != table[src.indices[i - 1] as usize])
                + 8 * usize::from(up && u != table[src.indices[i - f.width] as usize])
                + 16 * usize::from(p == 0);
            f.data[i] = if flag(c, &mut self.shapes.edits[ctx], f.data[i] != p) {
                edits += 1;
                let a = if left && up {
                    f.data[i - f.width - 1]
                } else {
                    0
                };
                self.literal(c, f.data[i], [l, u, a, p], true)
            } else {
                p
            };
        }
        if sparse && edits == 0 {
            return Err(BAD.into());
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{choose, decode, plan, Dec, Enc};
    use super::*;

    #[test]
    fn repeated_shape_colours_hidden_rgb_edits_and_nonadjacent_lookup() {
        let mut state = 913u32;
        let indices = (0..(39 * 33))
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state >> 28
            })
            .collect::<Vec<_>>();
        let mut frames = Vec::new();
        for k in 0..8 {
            let mut px: Vec<u32> = indices
                .iter()
                .map(|&i| ((i * 701 + k * 41) & 0xffffff) | (i * 17 << 24))
                .collect();
            if k >= 2 {
                px[0] = 0x00ff1112;
                px[39 * 33 - 1] = 0x11772345;
            }
            frames.push(Frame::pack(39, 33, px));
            if k == 0 {
                for size in 9..13 {
                    frames.push(Frame::pack(size, size, vec![0; size * size]));
                }
            }
        }
        let job = Job::new();
        let ids = frames.iter().collect::<Vec<_>>();
        let mut plans = plan(&ids, &job).unwrap();
        propose(&ids, &mut plans, None, &job).unwrap();
        assert_eq!(plans[5].shape.back, 5);
        assert_eq!(plans[5].shape.edits, 0);
        assert_eq!(plans[6].shape.edits, 2);
        let trial = choose(&frames, &job, usize::MAX).unwrap().unwrap();
        assert!(matches!(trial.data[0], 4 | 5));
        assert_eq!(
            choose(&frames, &job, usize::MAX).unwrap().unwrap().data,
            trial.data
        );
        let dims = ids
            .iter()
            .map(|f| (f.width as u32, f.height as u32))
            .collect::<Vec<_>>();
        let out = decode(&trial.data, &dims, &job).unwrap();
        for (src, dst) in ids.iter().zip(out) {
            assert_eq!(src.rgba().px, dst.rgba().px);
        }
        assert!(decode(&trial.data[..trial.data.len() - 1], &dims, &job).is_err());
        let mut junk = trial.data;
        junk.push(0);
        assert!(decode(&junk, &dims, &job).is_err());
    }

    #[test]
    fn invalid_shape_distances_and_unindexed_sources_are_rejected() {
        for (back, src) in [
            (2, Frame::pack(8, 8, vec![1; 64])),
            (1, Frame::pack(8, 9, vec![1; 72])),
            (1, Frame::pack(8, 8, (0..64).collect())),
        ] {
            let mut enc = Enc::new();
            let mut state = State::default();
            flag(&mut enc, &mut state.active, true);
            state.back.code(&mut enc, back - 1).unwrap();
            let data = enc.finish();
            let mut f = Work {
                width: 8,
                height: 8,
                data: vec![0; 64],
            };
            assert!(Model::new()
                .shape(&mut Dec::new(&data), &mut f, &[src], &Mapping::default())
                .is_err());
        }
    }
}
