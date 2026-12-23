//! Exact toroidal translation and per-plane addition modulo 256.
//! An anchor only proposes a transform. Check every channel before emitting it.
use super::{bits, code_ref, motion, templates, Coder, Enc, Img, Job, VecDeque};

pub(super) const MODE: usize = 29;
pub(super) const PERMUTE: usize = 30;
const PERM_LIMIT: usize = 65536;

#[derive(Default)]
struct Shift {
    dx: usize,
    dy: usize,
    delta: [u8; 4],
}

fn location(src: &Img, x: usize, y: usize, s: &Shift) -> usize {
    ((y + s.dy) % src.h) * src.w + (x + s.dx) % src.w
}

fn find(src: &Img, cur: &Img, job: &Job) -> Result<Option<Shift>, String> {
    let (w, h) = (cur.w, cur.h);
    // Select a non-flat horizontal edge whenever possible.
    let p = (0..w * h).step_by((w * h / 512).max(1)).find(|&p| p % w + 1 < w && cur.pixel(p) != cur.pixel(p + 1)).unwrap_or(0);
    let gradient = |im: &Img, a: usize, b: usize| -> [u8; 4] { std::array::from_fn(|k| im.v[k][b].wrapping_sub(im.v[k][a])) };
    let target = gradient(cur, p, p + 1);
    let mut attempts = 0;
    for y in 0..h {
        if y % 64 == 0 {
            job.check()?;
        }
        for x in 0..w {
            let q = y * w + x;
            if gradient(src, q, y * w + (x + 1) % w) != target {
                continue;
            }
            let s = Shift { dx: (x + w - p % w) % w, dy: (y + h - p / w) % h, delta: gradient_pair(cur, p, src, q) };
            let same = |i: usize| {
                let j = location(src, i % w, i / w, &s);
                (0..4).all(|k| src.v[k][j].wrapping_add(s.delta[k]) == cur.v[k][i])
            };
            attempts += 1;
            if (0..16).all(|i| same(i * (w * h - 1) / 15)) && (0..w * h).all(same) {
                return Ok(Some(s));
            }
            if attempts >= 16 {
                return Ok(None);
            }
        }
    }
    Ok(None)
}

fn gradient_pair(a: &Img, p: usize, b: &Img, q: usize) -> [u8; 4] {
    std::array::from_fn(|k| a.v[k][p].wrapping_sub(b.v[k][q]))
}

fn signal<C: Coder>(coder: &mut C, src: &Img, s: Shift) -> Result<Shift, String> {
    let dx = bits(coder, s.dx as u32, (src.w - 1).ilog2() + 1) as usize;
    let dy = bits(coder, s.dy as u32, (src.h - 1).ilog2() + 1) as usize;
    if dx >= src.w || dy >= src.h {
        return Err("Invalid cyclic offset".into());
    }
    let delta = s.delta.map(|d| if coder.code(u32::from(d != 0), 16384) == 1 { bits(coder, d as u32, 8) as u8 } else { 0 });
    Ok(Shift { dx, dy, delta })
}

pub(super) fn search(start: &Enc, cur: &Img, window: &VecDeque<Img>, job: &Job) -> Result<Option<Enc>, String> {
    if !super::adaptive::supported(cur) {
        return Ok(None);
    }
    for (index, src) in window.iter().enumerate().filter(|(_, s)| s.w == cur.w && s.h == cur.h).take(3) {
        if src.v == cur.v {
            return Ok(None);
        }
        let Some(s) = find(src, cur, job)? else { continue };
        let mut enc = start.fork();
        templates::signal(&mut enc, templates::Plan::default(), cur, window)?;
        motion::signal(&mut enc, None, window)?;
        code_ref(&mut enc, MODE);
        bits(&mut enc, index as u32, 4);
        signal(&mut enc, src, s)?;
        return Ok(Some(enc));
    }
    if cur.w * cur.h <= PERM_LIMIT {
        let fingerprint = |a: &Img| (0..a.w * a.h).map(|p| super::mix(u32::from_le_bytes(a.pixel(p))) as u64).sum::<u64>();
        let key = fingerprint(cur);
        for (index, src) in window.iter().enumerate().filter(|(_, s)| s.w == cur.w && s.h == cur.h).take(3) {
            if fingerprint(src) != key {
                continue;
            }
            let Some(ranks) = permutation(src, cur) else {
                continue;
            };
            let mut enc = start.fork();
            templates::signal(&mut enc, templates::Plan::default(), cur, window)?;
            motion::signal(&mut enc, None, window)?;
            code_ref(&mut enc, PERMUTE);
            bits(&mut enc, index as u32, 4);
            for (i, &rank) in ranks.iter().enumerate() {
                code_rank(&mut enc, rank, ranks.len() - i);
            }
            return Ok(Some(enc));
        }
    }
    Ok(None)
}

// swap_remove gives both sides the same shrinking list of source positions.
// Sorting the positions resolves equal colours deterministically.
fn permutation(src: &Img, cur: &Img) -> Option<Vec<usize>> {
    let n = src.w * src.h;
    let sorted = |image: &Img| {
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by_key(|&p| (image.pixel(p), p));
        order
    };
    let mut ranks = vec![0; n];
    for (i, j) in sorted(src).into_iter().zip(sorted(cur)) {
        if src.pixel(i) != cur.pixel(j) {
            return None;
        }
        ranks[j] = i;
    }
    let mut list: Vec<_> = (0..n).collect();
    let mut inv = list.clone();
    for p in &mut ranks {
        let rank = inv[*p];
        inv[*list.last().unwrap()] = rank;
        list.swap_remove(rank);
        *p = rank;
    }
    Some(ranks)
}

fn code_rank<C: Coder>(c: &mut C, rank: usize, n: usize) -> usize {
    let (mut lo, mut hi) = (0, n);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let prob = (((hi - mid) as u64 * 65536) / (hi - lo) as u64) as u32;
        if c.code(u32::from(rank >= mid), prob) == 1 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

pub(super) fn decode<C: Coder>(coder: &mut C, mode: usize, cur: &mut Img, window: &VecDeque<Img>, job: &Job) -> Result<(), String> {
    let src = window.get(bits(coder, 0, 4) as usize).ok_or("Unknown cyclic reference")?;
    if !super::adaptive::supported(cur) || (src.w, src.h) != (cur.w, cur.h) {
        return Err("Invalid cyclic dimensions".into());
    }
    if mode == PERMUTE {
        let n = cur.w * cur.h;
        if n > PERM_LIMIT {
            return Err("Permutation limit exceeded".into());
        }
        let mut list: Vec<_> = (0..n).collect();
        for i in 0..n {
            let j = list.swap_remove(code_rank(coder, 0, n - i));
            for k in 0..4 {
                cur.v[k][i] = src.v[k][j];
            }
        }
        return Ok(());
    }
    let s = signal(coder, src, Shift::default())?;
    for y in 0..cur.h {
        if y % 64 == 0 {
            job.check()?;
        }
        for x in 0..cur.w {
            let j = location(src, x, y, &s);
            for k in 0..4 {
                cur.v[k][y * cur.w + x] = src.v[k][j].wrapping_add(s.delta[k]);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ac::Dec;
    #[test]
    fn repeated_colors_wraparound_and_shrinking_ranks() {
        let mut base = Img::new(19, 17);
        let n = base.w * base.h;
        for p in 0..n {
            for k in 0..4 {
                base.v[k][p] = super::super::mix((4 * (p % 200) + k) as u32) as u8;
            }
        }
        let job = Job::new();
        let s = Shift { dx: 17, dy: 9, delta: [1, 225, 0, 19] };
        let mut shifted = Img::new(19, 17);
        let mut mixed = Img::new(19, 17);
        for p in 0..n {
            for k in 0..4 {
                shifted.v[k][p] = base.v[k][location(&base, p % 19, p / 19, &s)].wrapping_add(s.delta[k]);
                mixed.v[k][p] = base.v[k][p * 7 % n];
            }
        }
        let ranks = permutation(&base, &mixed).unwrap();
        let mut history = VecDeque::new();
        history.push_back(base);
        for (mode, expected) in [(MODE, shifted), (PERMUTE, mixed)] {
            let mut coder = Enc::new();
            bits(&mut coder, 0, 4);
            if mode == PERMUTE {
                for (i, &rank) in ranks.iter().enumerate() {
                    code_rank(&mut coder, rank, n - i);
                }
            } else {
                let found = find(&history[0], &expected, &job).unwrap().unwrap();
                signal(&mut coder, &history[0], found).unwrap();
            }
            let data = coder.finish();
            let mut dec = Dec::new(&data);
            let mut current = Img::new(19, 17);
            decode(&mut dec, mode, &mut current, &history, &job).unwrap();
            assert_eq!(current.v, expected.v);
            assert!(dec.complete());
            current.v[0][0] ^= 1;
            assert!(permutation(&history[0], &current).is_none());
        }
    }
}
