// SPDX-License-Identifier: Apache-2.0
//! Multiple-choice rate allocation across all shards of a bounded block.
use super::{write_frame, Job, HEADER_BYTES};

struct Offer {
    bytes: Vec<u8>,
    // Positive means lower quality. Round loss up and credit down.
    milli: i32,
}

pub(crate) struct Choices {
    start: usize,
    len: usize,
    offers: Vec<Offer>,
}

impl Choices {
    pub(super) fn new(start: usize) -> Self {
        Self {
            start,
            len: 0,
            offers: vec![],
        }
    }

    pub(super) fn offer(&mut self, bytes: Vec<u8>, before: [f64; 4], after: [f64; 4]) {
        let worst = before
            .into_iter()
            .zip(after)
            .map(|(a, b)| a - b)
            .fold(f64::NEG_INFINITY, f64::max);
        if worst.is_finite() && worst <= 0.5 {
            self.offers.push(Offer {
                bytes,
                milli: (worst.max(-0.5) * 1000.).ceil() as i32,
            });
        }
    }

    pub(super) fn finish(mut self, len: usize, limit: usize, rows: &mut Vec<Self>) {
        self.len = len;
        self.offers
            .retain(|o| o.bytes.len() < limit && (o.bytes.len() < len || o.milli < 0));
        if !self.offers.is_empty() {
            rows.push(self);
        }
    }
}

// One row per image, including an implicit unchanged choice. Quantise the
// worst-background S2 deltas conservatively. At 4096 images the traceback
// needs at most 33 MiB. Ties prefer lower distortion then the earlier choice.
fn solve(rows: &[&Choices], job: &Job) -> Result<Vec<u8>, String> {
    let n = rows.len();
    if n == 0 || n > 4096 {
        return Ok(vec![0; n]);
    }
    let half = (4096 / n).min(50) as i32;
    let units = |m: i32| (m * half + 499).div_euclid(500);
    let radius = n * half as usize;
    let count = 2 * radius + 1;
    let mut history = vec![0u8; n * count];
    let mut cost = vec![i64::MAX; count];
    let mut next = cost.clone();
    cost[radius] = 0;
    for (i, r) in rows.iter().enumerate() {
        job.check()?;
        let span = i * half as usize;
        let trace = &mut history[i * count..][..count];
        next.copy_from_slice(&cost);
        for (k, offer) in r.offers.iter().enumerate() {
            let delta = units(offer.milli);
            let change = offer.bytes.len() as i64 - r.len as i64;
            for j in radius - span..=radius + span {
                if cost[j] == i64::MAX {
                    continue;
                }
                let to = (j as i32 + delta) as usize;
                let c = cost[j] + change;
                if c < next[to] {
                    next[to] = c;
                    trace[to] = (k + 1) as u8;
                }
            }
        }
        std::mem::swap(&mut cost, &mut next);
    }
    let mut at = (0..=radius + radius * 80 / 500)
        .min_by_key(|&i| cost[i])
        .unwrap();
    let mut result = vec![0; n];
    if cost[at] < 0 {
        for (i, r) in rows.iter().enumerate().rev() {
            let k = history[i * count + at];
            result[i] = k;
            if k > 0 {
                at = (at as i32 - units(r.offers[k as usize - 1].milli)) as usize;
            }
        }
        debug_assert_eq!(at, radius);
    }
    Ok(result)
}

// Work in stable shard/frame order. Do not change the original buffers:
// the container compares both results including dictionary costs.
pub(crate) fn allocate<'a>(
    parts: impl Iterator<Item = (&'a [u8], &'a [Choices])> + Clone,
    job: &Job,
) -> Result<Option<Vec<Vec<u8>>>, String> {
    let rows: Vec<_> = parts.clone().flat_map(|(_, r)| r).collect();
    if rows.is_empty() {
        return Ok(None);
    }
    let selection = solve(&rows, job)?;
    let mut selected = selection.iter();
    let mut result = vec![];
    let mut saved = 0i64;
    let mut changed = 0;
    let mut upgrades = 0;
    let mut loss = 0;
    for (src, choices) in parts {
        let mut out = Vec::with_capacity(src.len());
        let mut pos = 0;
        for r in choices {
            let k = *selected.next().unwrap();
            if k == 0 {
                continue;
            }
            let offer = &r.offers[k as usize - 1];
            out.extend_from_slice(&src[pos..r.start]);
            write_frame(&mut out, &offer.bytes)?;
            pos = r.start + HEADER_BYTES + r.len;
            saved += r.len as i64 - offer.bytes.len() as i64;
            changed += 1;
            upgrades += usize::from(offer.bytes.len() > r.len);
            loss += offer.milli;
        }
        out.extend_from_slice(&src[pos..]);
        result.push(out);
    }
    job.log(format!("图集联合选码 {changed}/{} 帧，增配 {upgrades} 帧，最差背景损失上界合计 {loss} 毫分，帧节省 {saved} B", rows.len()));
    Ok((saved > 0).then_some(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(points: &[(usize, i32)]) -> Choices {
        Choices {
            start: 0,
            len: 100,
            offers: points
                .iter()
                .map(|&(len, milli)| Offer {
                    bytes: vec![0; len],
                    milli,
                })
                .collect(),
        }
    }
    #[test]
    fn quality_credit_can_pay_for_another_image() {
        let a = row(&[(60, 300), (87, 120)]);
        let b = row(&[(103, -150)]);
        assert_eq!(solve(&[&a, &b], &Job::new()).unwrap(), [1, 1]);
        assert_eq!(solve(&[&a], &Job::new()).unwrap(), [0]);
    }
    #[test]
    fn rounded_costs_never_overspend_and_ties_are_stable() {
        let a = row(&[(80, 81), (85, 79), (85, 77)]);
        assert_eq!(solve(&[&a], &Job::new()).unwrap(), [2]);
        let b = row(&[(80, 500), (95, 20), (101, -500)]);
        let many = vec![&b; 350];
        let path = solve(&many, &Job::new()).unwrap();
        assert_eq!(path, solve(&many, &Job::new()).unwrap());
        let sum = path
            .iter()
            .map(|&k| [0, 500, 20, -500][k as usize])
            .sum::<i32>();
        assert!(sum <= 80 * 350);
    }
    #[test]
    fn protects_every_background_and_enforces_original_cap() {
        let mut r = Choices::new(0);
        r.offer(vec![1; 90], [90.; 4], [91., 91., 91., 89.4]);
        r.offer(vec![2; 103], [90.; 4], [91.; 4]);
        let mut rows = vec![];
        r.finish(100, 103, &mut rows);
        assert!(rows.is_empty());
    }
}
