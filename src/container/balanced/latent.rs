//! A shard-local product quantizer and an online conditional entropy model.
//! The token is implicit: both sides see the same decoded neighbourhood and
//! references. No floats, external weights, or current target pixels are used.
use super::{neural::Codes, Tables};

// BLAT feature flags: local/reference contexts, probability calibration,
// and an adaptive token conditioning the context indices, respectively.
const CONTEXT: u8 = 1;
const TOKEN: u8 = 4;
pub(super) const CODES: u8 = CONTEXT | TOKEN;
pub(super) const ENTROPY: u8 = 2;
pub(super) const NO_VQ: u8 = CONTEXT | ENTROPY;
pub(super) const ALL: u8 = CODES | ENTROPY;
pub(super) fn valid(mode: u8) -> bool {
    matches!(mode, ENTROPY | CODES | NO_VQ | ALL)
}
const SIZE: usize = 1 << 16;
type Pixel = [u8; 4];
type Sample = Option<(Pixel, Pixel, Pixel)>;

// Four dimensional prototypes in Q6. Seed the corners, then adapt the
// closest one. Ties go to the lowest id, independently of the CPU target.
struct Book([[i32; 4]; 16]);
impl Book {
    fn new() -> Self {
        Self(std::array::from_fn(|i| {
            std::array::from_fn(|j| if i & (1 << j) == 0 { 8 * 64 } else { 56 * 64 })
        }))
    }
    fn assign(&mut self, x: [i32; 4]) -> u32 {
        let mut winner = 0;
        let mut best = i32::MAX;
        let x = x.map(|a| a * 64);
        for (i, v) in self.0.iter().enumerate() {
            let mut d = 0;
            for j in 0..4 {
                let diff = x[j] - v[j];
                d += diff * diff;
            }
            if d < best {
                winner = i;
                best = d
            }
        }
        for (a, b) in self.0[winner].iter_mut().zip(x) {
            *a += (b - *a) / 32
        }
        winner as u32
    }
}

pub(super) struct Model {
    pub(super) mode: u8,
    pub(super) bits: [usize; 2],
    pub(super) lift: Option<Box<super::lifting::Model>>,
    books: [Book; 2],
    token: u32,
    masks: [u32; 2],
    edges: u32,
    refs: [Sample; 3],
    left: Pixel,
    up: Pixel,
    symbols: [u16; 6],
    // The copy and channel models see very different alphabets.
    // Two banks of 6 context rows, 2 calibration rows and 4 token
    // rows each. Indices are bounded independently of file dimensions.
    counts: Vec<u16>,
    mix: Vec<[i16; 16]>,
    trust: [u32; 128],
    history: [u32; 128],
}

impl Model {
    pub(super) fn new(mode: u8) -> Self {
        Self {
            mode,
            bits: [0; 2],
            lift: None,
            books: [Book::new(), Book::new()],
            token: 0,
            masks: [0; 2],
            edges: 0,
            refs: [None; 3],
            left: [0; 4],
            up: [0; 4],
            symbols: [0; 6],
            counts: vec![0; 24 * SIZE],
            mix: vec![[0; 16]; 128 * 8],
            trust: [32768; 128],
            history: [0; 128],
        }
    }

    // Only a prefix is passed, even if a complete image is in the encoder.
    pub(super) fn prepare(
        &mut self,
        past: &[u8],
        w: usize,
        x: usize,
        y: usize,
        a: Pixel,
        b: Pixel,
        votes: [(u8, u8, i32); 3],
        refs: [Sample; 3],
    ) {
        if self.mode & CONTEXT == 0 {
            return;
        }
        self.refs = refs;
        self.left = a;
        self.up = b;
        let at = |dx: isize, dy: usize| -> Pixel {
            let i = x.wrapping_add_signed(dx);
            if i >= w || dy > y {
                return [0; 4];
            }
            let off = ((y - dy) * w + i) * 4;
            past[off..off + 4].try_into().unwrap()
        };
        let points = [
            at(-2, 0),
            at(-3, 0),
            at(-4, 0),
            at(-2, 1),
            at(-1, 1),
            at(1, 1),
            at(2, 1),
            at(3, 1),
            at(-2, 2),
            at(-1, 2),
            at(0, 2),
            at(1, 2),
            at(2, 2),
            at(-1, 3),
            at(0, 3),
            at(1, 3),
        ];
        let mut ma = 0u32;
        let mut mb = 0u32;
        for (i, p) in points.into_iter().enumerate() {
            ma |= u32::from(p == a) << i;
            mb |= u32::from(p == b) << i;
        }
        self.masks = [ma, mb];
        self.edges = (ma & 0x67b) | ((mb & 0x67b) << 12) | (u32::from(a == b) << 24);
        if self.mode & TOKEN == 0 {
            return;
        }
        let fill = |m: u32| m.count_ones() as i32 * 4;
        let shape = self.books[0].assign([
            fill(ma),
            fill(mb),
            fill(ma & 0x033f) * 2,
            fill(mb & 0xfcc0) * 2,
        ]);
        let mut v = [0; 4];
        let mut mass = 0;
        for (pattern, color, weight) in votes {
            mass += weight;
            for j in 0..2 {
                v[j] += weight * ((pattern >> j) & 1) as i32;
                v[2 + j] += weight * ((color >> j) & 1) as i32;
            }
        }
        let style = if mass == 0 {
            0
        } else {
            self.books[1].assign(v.map(|n| 64 * n / mass))
        };
        self.token = shape + 16 * style;
        if let Some(m) = &mut self.lift {
            m.prepare(x, y, self.masks, self.token, a, b, &points);
            if let Some(f) = &mut m.factor {
                f.prepare(m.cell, a, b, at)
            }
        }
    }

    // Fold both the absolute colour and the neighbour-transferred colour
    // into exactly the same residual alphabet as the running channel.
    pub(super) fn channel(&mut self, j: usize, pred: i32) {
        if self.mode & CONTEXT == 0 {
            return;
        }
        self.symbols = [0; 6];
        for (i, r) in self.refs.iter().enumerate() {
            if let Some((c, l, u)) = r {
                self.symbols[i] = 256 + super::encode(c[j], pred) as u16;
                let dl = self.left[j].wrapping_sub(l[j]);
                let du = self.up[j].wrapping_sub(u[j]);
                if dl == du && dl != 0 {
                    self.symbols[i + 3] = 256 + super::encode(c[j].wrapping_add(dl), pred) as u16;
                }
            }
        }
    }

    pub(super) fn copy<C: Codes>(
        &mut self,
        lut: &Tables,
        c: &mut C,
        bit: u32,
        p: [u32; 3],
        k: usize,
    ) -> u32 {
        let group = (k / 32) * 16 + k % 16;
        let side = usize::from((k & 2 != 0) ^ (k >= 64));
        let [a, b] = [self.masks[side], self.masks[side ^ 1]];
        let id = k as u32;
        let z = self.token;
        let keys = [
            a + (id << 16),
            self.edges ^ ((id / 64) << 25),
            (a & 0x7ff) + (id << 19),
            256 * id,
            (b & 0x7ff) + ((a & 0x7ff) << 11) + ((id / 64) << 22),
            (a & 0x7f) + 128 * (256 * (id & 15)),
            z + 256 * id,
            (a & 0x7ff) + (z << 11) + (id << 19),
            (a & 0x7f) + 128 * (z + 256 * (id & 15)),
            z + 256 * (id + 192 * (self.history[group] & 7)),
        ];
        self.bits[0] += 1;
        self.mix_bit(lut, c, bit, p, group, keys, 0, id)
    }

    pub(super) fn residual<C: Codes>(
        &mut self,
        lut: &Tables,
        c: &mut C,
        bit: u32,
        plain: u32,
        learned: u32,
        group: usize,
        prefix: u32,
    ) -> u32 {
        let depth = prefix.ilog2();
        let shift = 7 - depth;
        let channel = group / 32;
        let event = 96 + channel * 8 + shift as usize;
        let mut flags = 0;
        let mut vote = 0;
        if self.mode & CONTEXT != 0 {
            for &s in &self.symbols {
                flags *= 3;
                if (s as u32) >> (shift + 1) == prefix {
                    let b = (s as u32 >> shift) & 1;
                    vote += 2 * b as i32 - 1;
                    flags += 1 + b;
                }
            }
        }
        let tag = prefix + 256 * channel as u32;
        let z = self.token;
        let keys = [
            flags + 729 * tag,
            256 * tag,
            16 * (tag + 1024 * group as u32),
            flags + 729 * (event as u32 + 128 * (group as u32 % 32)),
            256 * (flags + 729 * event as u32),
            (self.edges & 0x07ff) + 2048 * tag,
            z + 256 * tag,
            (z & 15) + 16 * (tag + 1024 * group as u32),
            z + 256 * (flags + 729 * event as u32),
            (z >> 4) + 16 * (tag + 1024 * flags),
        ];
        self.bits[1] += 1;
        self.mix_bit(
            lut,
            c,
            bit,
            [plain, learned, learned],
            event,
            keys,
            vote * 32,
            prefix,
        )
    }

    // A small logistic correction to the attention probability. The two
    // groups of inputs can be ablated separately. The same decoded bit
    // updates every context, even if a different candidate later wins.
    #[inline]
    fn mix_bit<C: Codes>(
        &mut self,
        lut: &Tables,
        c: &mut C,
        bit: u32,
        [plain, learned, att]: [u32; 3],
        group: usize,
        keys: [u32; 10],
        vote: i32,
        context: u32,
    ) -> u32 {
        let residual = group >= 96;
        let base = (lut.inverse[att as usize] as i32).clamp(-511, 511);
        let mut x = [0i32; 16];
        let mut slots = [0; 12];
        let mut n = 0;
        // Copy and residual banks occupy 0..6/6..12, 12..14/14..16
        // and 16..20/20..24. Inputs 8..12 are signed scalar features.
        let mut push = |j: usize, key: u32, feature: usize| {
            let offset = if j < 12 {
                6
            } else if j < 16 {
                2
            } else {
                4
            };
            let slot = (j + usize::from(residual) * offset) * SIZE
                + (key.wrapping_mul(0x9e3779b9) >> 16) as usize;
            slots[n] = slot;
            x[feature] = lut.odds[self.counts[slot] as usize] as i32;
            n += 1;
        };
        if self.mode & CONTEXT != 0 {
            for (i, &key) in keys[..6].iter().enumerate() {
                push(i, key, i);
            }
            if self.mode & TOKEN != 0 {
                for (i, &key) in keys[6..].iter().enumerate() {
                    push(16 + i, key, 12 + i);
                }
            }
        }
        let hist = self.history[group];
        let bucket = ((base + 512) >> 5) as u32;
        if self.mode & ENTROPY != 0 {
            push(12, group as u32 * 32 + bucket, 6);
            push(13, group as u32 * 1024 + (hist & 127) * 8 + bucket / 4, 7);
            x[8] = base;
            x[9] = lut.inverse[plain as usize] as i32 - base;
            x[10] = 64;
        }
        x[11] = vote;
        let w = &mut self.mix[group * 8 + (bucket / 4) as usize];
        let prob = super::adaptive::prob(lut, base + super::adaptive::dot(w, &x));
        let mix = super::adaptive::Mixture::new(self.trust[group], prob, att);
        let ps = [plain, learned, att, mix.prediction()];
        let y = if let Some(m) = &mut self.lift {
            m.code(lut, c, bit, ps, group, context, vote)
        } else {
            c.refined(bit, ps)
        };
        self.trust[group] = mix.posterior(y);
        for &i in &slots[..n] {
            self.counts[i] = lut.step[self.counts[i] as usize][y as usize];
        }
        self.history[group] = (hist << 1) | y;
        let err = ((y as i32) << 16) - prob as i32;
        super::adaptive::train(w, &x, err);
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centres_adapt_and_are_replayable() {
        let mut encoder = Book::new();
        let mut decoder = Book::new();
        assert_eq!(encoder.assign([32; 4]), 0);
        assert_eq!(decoder.assign([32; 4]), 0);
        assert!(encoder.0[0][0] > 8 * 64);
        for i in 0..5000 {
            let sample = [i % 65, (i * 7) % 65, (i * 51) % 65, (i * 13) % 65];
            assert_eq!(encoder.assign(sample), decoder.assign(sample));
        }
        assert_eq!(encoder.0, decoder.0);
        assert!(encoder.0.iter().flatten().all(|x| (0..=4096).contains(x)));
    }

    #[test]
    fn causal_stencil_has_no_dependency_on_unseen_pixels() {
        let mut m = Model::new(ALL);
        let mut past = vec![];
        for y in 0..5 {
            for x in 0..7 {
                m.prepare(&past, 7, x, y, [0; 4], [0; 4], [(0, 0, 0); 3], [None; 3]);
                assert_eq!(m.masks, [65535, 65535]);
                past.extend([0; 4]);
            }
        }
        m.channel(3, 255);
        assert_eq!(m.symbols, [0; 6]);
    }
}
