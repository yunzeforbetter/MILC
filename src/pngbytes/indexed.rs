//! Byte-exact indexed PNG. Leave PLTE/tRNS untouched, including duplicates.
use super::{refilter, unfilter};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Order {
    Raw,
    Plain,
    Recent,
    Adjacent,
}

fn move_front(list: &mut [u8; 256], v: u8, encode: bool) -> u8 {
    let i = if encode { list.iter().position(|&x| x == v).unwrap() } else { v as usize };
    let value = list[i];
    list[..=i].rotate_right(1);
    if encode {
        i as u8
    } else {
        value
    }
}

// Causal neighbour ranking. Both ends learn from original indices, so no
// permutation, colour equality test or extra pass is needed.
struct Adjacency {
    above: Vec<u8>,
    west: u8,
    northwest: u8,
    count: Vec<[u32; 256]>,
    rank: Vec<[u8; 256]>,
    index: Vec<[u8; 256]>,
}

impl Adjacency {
    fn new(w: usize, depth: usize) -> Self {
        let n = 1 << depth;
        let index = vec![std::array::from_fn(|i| i as u8); n];
        Self { above: vec![0; w], west: 0, northwest: 0, count: vec![[0; 256]; n], rank: index.clone(), index }
    }
    fn learn(&mut self, a: u8, b: u8) {
        let a = a as usize;
        let counts = &mut self.count[a];
        let list = &mut self.index[a];
        let ranks = &mut self.rank[a];
        counts[b as usize] += 1;
        let mut i = ranks[b as usize] as usize;
        while i > 0 && counts[list[i - 1] as usize] < counts[b as usize] {
            ranks[list[i - 1] as usize] = i as u8;
            list.swap(i - 1, i);
            i -= 1;
        }
        ranks[b as usize] = i as u8;
    }
    fn step(&mut self, x: usize, y: usize, v: u8, encode: bool) -> u8 {
        let north = self.above[x];
        let key = if x == 0 || (y > 0 && self.west == self.northwest) { north } else { self.west } as usize;
        let (ix, rank) = if encode { (v, self.rank[key][v as usize]) } else { (self.index[key][v as usize], v) };
        assert!((ix as usize) < self.index.len());
        if x > 0 {
            self.learn(self.west, ix);
        }
        if y > 0 {
            self.learn(north, ix);
        }
        self.northwest = north;
        self.west = ix;
        self.above[x] = ix;
        if encode {
            rank
        } else {
            ix
        }
    }
}

// Preserve unused low bits at the end of rows. They affect filters and IDAT.
pub(super) fn unpack(raw: &[u8], w: usize, h: usize, depth: u8, order: Order) -> Option<(Vec<u8>, Vec<u8>)> {
    let d = usize::from(depth);
    let stride = (w * d).div_ceil(8);
    let (packed, filters) = unfilter(raw, stride, h, 1, 0).ok()?;
    let mut adjacent = (order == Order::Adjacent).then(|| Adjacency::new(w, d));
    let mut meta = vec![match order {
        Order::Recent => 1,
        Order::Adjacent => 2,
        _ => 0,
    }];
    meta.extend_from_slice(&filters);
    let mut rgba = Vec::with_capacity(w * h * 4);
    let mut list = std::array::from_fn(|i| i as u8);
    let mask = 255u8 >> (8 - d);
    for (y, row) in packed.chunks_exact(stride * 4).enumerate() {
        for x in 0..w {
            let ix = (row[(x * d / 8) * 4] >> (8 - d - (x * d % 8))) & mask;
            let rank = if let Some(a) = &mut adjacent {
                a.step(x, y, ix, true)
            } else if order == Order::Recent {
                move_front(&mut list, ix, true)
            } else {
                ix
            };
            rgba.extend_from_slice(&[rank, rank, rank, 255]);
        }
        if w * d % 8 != 0 {
            meta.push(row[(stride - 1) * 4] & (255u8 >> (w * d % 8)));
        }
    }
    Some((rgba, meta))
}

pub(super) fn pack(rgba: &[u8], meta: &[u8], w: usize, h: usize, depth: u8) -> Vec<u8> {
    assert!(matches!(depth, 1 | 2 | 4 | 8));
    let d = usize::from(depth);
    let stride = (w * d).div_ceil(8);
    let mut packed = vec![0; stride * h * 4];
    let mut list = std::array::from_fn(|i| i as u8);
    assert!(meta[0] <= 2 && meta.len() == 1 + h + if w * d % 8 != 0 { h } else { 0 });
    let mut adjacent = (meta[0] == 2).then(|| Adjacency::new(w, d));
    for (y, row) in packed.chunks_exact_mut(stride * 4).enumerate() {
        for x in 0..w {
            let rank = rgba[(y * w + x) * 4];
            let ix = if let Some(a) = &mut adjacent {
                a.step(x, y, rank, false)
            } else if meta[0] == 1 {
                move_front(&mut list, rank, false)
            } else {
                rank
            };
            assert!((ix as usize) < (1 << d));
            row[(x * d / 8) * 4] |= ix << (8 - d - (x * d % 8));
        }
        if w * d % 8 != 0 {
            row[(stride - 1) * 4] |= meta[1 + h + y];
        }
    }
    refilter(&packed, &meta[1..1 + h], stride, h, 1, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_rows_keep_padding_and_all_filters() {
        for d in [1, 2, 4, 8] {
            for w in [1usize, 7, 8, 13, 255] {
                let stride = (w * d).div_ceil(8);
                let raw: Vec<u8> =
                    (0..5).flat_map(|y| std::iter::once(y as u8).chain((0..stride).map(move |x| (x * 73 + y * 17 + 219) as u8))).collect();
                for mode in [Order::Plain, Order::Recent, Order::Adjacent] {
                    let (rgba, meta) = unpack(&raw, w, 5, d as u8, mode).unwrap();
                    assert_eq!(pack(&rgba, &meta, w, 5, d as u8), raw);
                }
            }
        }
    }
}
