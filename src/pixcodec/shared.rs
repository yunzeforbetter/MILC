//! MLC 9. Committed-image conditional frequencies and per-image palette ranks.
use super::{chroma::Row, mix, Img, Job};

pub(super) const CROSS: u8 = 32;
pub(super) const INDEX: u8 = 64;
pub(super) const EXTRA: usize = 4;
const ROWS: usize = 5 * 1024;

// Use exact neighbour values for the transition model. The second model
// uses finer inter-channel conditions than the weighted colour prior.
fn keys(img: &Img, p: usize, k: usize) -> [usize; 2] {
    let l = if p % img.w == 0 { 0 } else { img.v[k][p - 1] as usize };
    let t = if p < img.w { 0 } else { img.v[k][p - img.w] as usize };
    let next = match k {
        0 => (l >> 3) * 32 + (t >> 3),
        1 => (img.v[0][p] as usize >> 2) * 16 + ((l + t) >> 5),
        2 => (img.v[0][p] as usize >> 6) * 256 + img.v[1][p] as usize,
        _ => (mix((u32::from(img.v[1][p]) << 8) | u32::from(img.v[2][p])) >> 22) as usize,
    };
    [k * 256 + l, 1024 + k * 1024 + next]
}

#[derive(Clone)]
pub(super) struct Bank {
    rows: Vec<Row>,
}

impl Bank {
    pub(super) fn new() -> Self {
        Self { rows: vec![Row::new(); ROWS] }
    }

    pub(super) fn learn(&mut self, img: &Img, job: &Job) -> Result<(), String> {
        for p in 0..img.w * img.h {
            if p % 16384 == 0 {
                job.check()?;
            }
            for k in 0..4 {
                for i in keys(img, p, k) {
                    let row = &mut self.rows[i];
                    if row.full() {
                        row.halve();
                    }
                    row.change(img.v[k][p], 1);
                }
            }
        }
        Ok(())
    }

}

// Exact prefix (A, AG, AGR) tags prevent unrelated palettes sharing a slot.
// The four channel ranges are disjoint, so the choices for R/B never rely
// on unprocessed components. A collision only evicts the older row.
const SLOTS: usize = 1 + 256 + 1024 + 1024;
fn slot(img: &Img, p: usize, k: usize) -> (usize, u32) {
    let mut prefix = 0u32;
    for plane in &img.v[..k] {
        prefix = (prefix << 8) | u32::from(plane[p]);
    }
    let index = match k {
        0 => 0,
        1 => 1 + prefix as usize,
        _ => 257 + (k - 2) * 1024 + (mix(prefix) >> 22) as usize,
    };
    (index, prefix)
}

pub(super) struct Local {
    table: Vec<Option<Box<(u32, Row)>>>,
}

impl Local {
    pub(super) fn new() -> Self {
        Self { table: vec![None; SLOTS] }
    }

    pub(super) fn advance(&mut self, img: &Img, p: usize) {
        if p == 0 {
            return;
        }
        for k in 0..4 {
            let (i, tag) = slot(img, p - 1, k);
            let entry = self.table[i].get_or_insert_with(|| Box::new((tag, Row::new())));
            if entry.0 != tag {
                **entry = (tag, Row::new());
            }
            if entry.1.full() {
                entry.1.halve();
            }
            entry.1.change(img.v[k][p - 1], 1);
        }
    }

    pub(super) fn lookup(&self, img: &Img, p: usize, k: usize) -> Option<&Row> {
        let (i, tag) = slot(img, p, k);
        self.table[i].as_deref().filter(|(t, _)| *t == tag).map(|(_, row)| row)
    }
}

#[derive(Clone)]
pub(super) struct Sharing {
    pub(super) bank: Option<std::sync::Arc<Bank>>,
    indices: [usize; 2],
    paths: [super::probability::Interval<u32>; 3],
    counts: Vec<[u16; 2]>,
    active: Option<usize>,
    pub(super) flip: u32,
}

impl Sharing {
    pub(super) fn new(features: u8) -> Self {
        Self {
            bank: (features & CROSS != 0).then(|| std::sync::Arc::new(Bank::new())),
            indices: [0; 2],
            paths: Default::default(),
            counts: if features & INDEX != 0 { vec![[1; 2]; 4 * 8 * 16 * 16] } else { Vec::new() },
            active: None,
            flip: 0,
        }
    }

    pub(super) fn prepare(&mut self, img: &Img, p: usize, k: usize) {
        if self.bank.is_some() {
            self.indices = keys(img, p, k);
        }
    }

    // A conditional palette is a complete binary tree over the 256 folded
    // values. Give the larger subtree rank bit zero, keeping ties stable.
    // Logical prefixes drive the old contexts. Only wire bits use rank order.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn input(
        &mut self,
        row: Option<&Row>,
        k: usize,
        base: usize,
        bit: usize,
        cur: usize,
        logits: &[f32; 4096],
        out: &mut [f32],
    ) {
        if let Some(bank) = &self.bank {
            for (j, i) in self.indices.into_iter().enumerate() {
                out[j] = bank.rows[i].vote(&mut self.paths[j], base, 0, bit, cur, logits);
            }
        }
        self.active = None;
        self.flip = 0;
        out[2] = 0.0;
        out[3] = 0.0;
        let Some(line) = row else { return };
        let (left, right) = self.paths[2].counts(bit, cur, |n| line.mass(base, 0, n));
        let total = left + right;
        if total == 0 {
            return;
        }
        self.flip = u32::from(right > left);
        let a = (31 - total.leading_zeros()) as usize;
        let b = (31 - (left.min(right) + 1).leading_zeros()) as usize;
        let i = ((k * 8 + bit) * 16 + a) * 16 + b;
        let [zero, one] = self.counts[i].map(u32::from);
        self.active = Some(i);
        out[2] = logits[(((2 * right + 1) * 2048 / (total + 1)).min(4095)) as usize];
        let rank = logits[(one * 4096 / (zero + one)).min(4095) as usize];
        out[3] = if self.flip != 0 { -rank } else { rank };
    }

    pub(super) fn learn_bit(&mut self, bit: u32) {
        if let Some(i) = self.active {
            let counts = &mut self.counts[i];
            let index = (bit ^ self.flip) as usize;
            counts[index] += 1;
            if counts[index] >= 4096 {
                *counts = counts.map(|v| v.div_ceil(2));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixcodec::{residual, restore, Decoder, SHARED_TAG};

    #[test]
    fn every_conditional_rank_is_a_permutation() {
        let mut row = Row::new();
        for v in 0..=255u8 {
            row.change(v, (mix(u32::from(v)) % 11) as i16);
        }
        row.change(234, 8192);
        let logits = [0.0; 4096];
        let mut model = Sharing::new(INDEX);
        for base in 0..256 {
            let mut seen = [false; 256];
            for v in 0..=255u8 {
                let logical = residual(v, base as i32);
                let mut rank = 0;
                let mut cur = 1;
                for bit in 0..8 {
                    model.input(Some(&row), 3, base, bit, cur, &logits, &mut [0.0; 4]);
                    let b = (logical >> (7 - bit)) & 1;
                    rank = rank * 2 + (b ^ model.flip);
                    cur = 2 * cur + b as usize;
                }
                if v == 234 {
                    assert_eq!(rank, 0);
                }
                assert!(!seen[rank as usize]);
                seen[rank as usize] = true;
                let mut prefix = 1;
                for bit in 0..8 {
                    model.input(Some(&row), 3, base, bit, prefix, &logits, &mut [0.0; 4]);
                    let b = ((rank >> (7 - bit)) & 1) ^ model.flip;
                    prefix = 2 * prefix + b as usize;
                }
                assert_eq!(restore((prefix & 255) as u32, base as i32), v);
            }
        }
    }

    #[test]
    fn long_runs_age_and_different_prefixes_do_not_leak() {
        let job = Job::new();
        let mut img = Img::new(211, 193);
        let mut local = Local::new();
        let mut bank = Bank::new();
        for p in 1..img.w * img.h {
            local.advance(&img, p);
        }
        bank.learn(&img, &job).unwrap();
        for k in 0..4 {
            for row in [local.lookup(&img, 0, k).unwrap(), &bank.rows[keys(&img, 0, k)[1]]] {
                let n = row.mass(0, 0, 256);
                assert!((8192..=16384).contains(&n));
                assert_eq!(row.mass(0, 0, 1), n);
            }
        }
        img.v[0][0] = 1;
        for k in 1..4 {
            assert!(local.lookup(&img, 0, k).is_none());
        }
    }

    #[test]
    fn reject_unassigned_flags() {
        let mut data = [0u8; 9];
        data[..4].copy_from_slice(SHARED_TAG);
        for flag in 0..=255 {
            if !matches!(flag, 126 | 127 | 190 | 191 | 254 | 255) {
                data[4] = flag;
                assert!(Decoder::new(&data).is_err());
            }
        }
    }
}
