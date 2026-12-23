// SPDX-License-Identifier: Apache-2.0
//! Local shape dictionary shared by the frames of one RGBD stream.
use super::{flag, slot, Coder, Counts, Model, Work};

#[derive(Default, Clone, Copy)]
struct Hist([u8; 2]);
impl Hist {
    fn predict(&self, prior: u32, weight: u32) -> u32 {
        let n = u32::from(self.0[0]) + u32::from(self.0[1]);
        ((u32::from(self.0[1]) << 16) + weight * prior) / (weight + n)
    }
    fn add(&mut self, b: usize) {
        self.0[b] += 1;
        if self.0[b] >= 180 {
            self.0[0] >>= 1;
            self.0[1] >>= 1;
        }
    }
}

#[derive(Default)]
pub(super) struct Dictionary {
    base: Vec<[Hist; 5]>,
    fine: Vec<[Hist; 5]>,
    deep: Vec<(u32, [Hist; 5])>,
    same: Vec<(u32, [Hist; 5], u32)>,
    reuse: [Counts; 16],
}
impl Model {
    pub(super) fn region_pixel<C: Coder>(
        &mut self,
        c: &mut C,
        f: &Work,
        k: usize,
        x: usize,
        [l, u, a, b]: [u32; 4],
        edit: bool,
    ) -> u32 {
        // Only negative offsets and the already validated top-right neighbour
        // are legal, including when a 4x4 child precedes its right sibling.
        let v = f.data[k];
        let w = f.width;
        let d = &f.data;
        let ll = if x > 1 { d[k - 2] } else { 0 };
        let uu = if k >= 2 * w { d[k - 2 * w] } else { 0 };
        let la = if x > 1 && k >= w { d[k - w - 2] } else { 0 };
        let ua = if x > 0 && k >= 2 * w {
            d[k - 2 * w - 1]
        } else {
            0
        };
        let ctx = Self::context([l, u, a, b], edit);
        // These equality tests survive local palette permutations.
        let pattern = usize::from(l == ll)
            + 2 * usize::from(u == uu)
            + 4 * usize::from(l == la)
            + 8 * usize::from(u == ua)
            + 16 * usize::from(a == la)
            + 32 * usize::from(a == ua)
            + 64 * usize::from(b == uu)
            + 128 * usize::from(ll == uu);
        let cells = &mut self.region;
        if cells.base.is_empty() {
            cells.base.resize(256, Default::default());
            cells.fine.resize(65536, Default::default());
            cells.deep.resize(1 << 15, Default::default());
            cells.same.resize(1 << 15, Default::default());
        }
        // Direct-mapped slots are tagged. Collisions can only cost bits.
        let colour = l ^ u.rotate_left(5) ^ a.rotate_left(12) ^ b.rotate_left(19);
        let key = slot(colour) >> 1;
        let t0 = if x > 2 { d[k - 3] } else { 0 };
        let t1 = if k >= 3 * w { d[k - 3 * w] } else { 0 };
        let t2 = if x > 1 && k >= 2 * w {
            d[k - 2 * w - 2]
        } else {
            0
        };
        let t3 = if x > 2 && k >= w { d[k - w - 3] } else { 0 };
        let t4 = if x > 0 && k >= 3 * w {
            d[k - 3 * w - 1]
        } else {
            0
        };
        let extra = usize::from(ll == t0)
            + 2 * usize::from(uu == t1)
            + 4 * usize::from(a == t2)
            + 8 * usize::from(la == t3)
            + 16 * usize::from(ua == t4)
            + 32 * usize::from(ll == la)
            + 64 * usize::from(uu == ua)
            + 128 * usize::from(a == b);
        let detail = (ctx * 65536 + pattern * 256 + extra) as u32;
        let sig = slot(detail) >> 1;
        if cells.deep[sig].0 != detail {
            cells.deep[sig] = (detail, Default::default());
        }
        if cells.same[key].0 != colour {
            cells.same[key] = (colour, Default::default(), 0);
        }
        let pred = cells.same[key].2;
        let candidates = [l, u, a, b, 0];
        for (i, &p) in candidates.iter().enumerate() {
            if candidates[..i].contains(&p) {
                continue;
            }
            let broad = &mut cells.base[ctx][i];
            let fine = &mut cells.fine[ctx * 256 + pattern][i];
            let deep = &mut cells.deep[sig].1[i];
            let same = &mut cells.same[key].1[i];
            // Back off to smaller shapes until this exact neighbourhood
            // has enough observations. The counts persist across frames.
            let pr = deep.predict(fine.predict(broad.predict(32768, 1), 6), 6);
            let pr = same.predict(pr, 4);
            let bit = c.code(u32::from(v == p), pr.clamp(1, 65535)) as usize;
            broad.add(bit);
            fine.add(bit);
            deep.add(bit);
            same.add(bit);
            if bit != 0 {
                cells.same[key].2 = p;
                return p;
            }
        }
        if !candidates.contains(&pred) && flag(c, &mut cells.reuse[ctx & 15], pred == v) {
            return pred;
        }
        // The current colour is never implied on a miss. The original
        // literal escape path also preserves hidden RGB.
        let result = self.escape(c, v, candidates, ctx);
        self.region.same[key].2 = result;
        result
    }
}
