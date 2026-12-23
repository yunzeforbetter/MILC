//! A causal correction to the scale-only head. Every colour prediction is
//! expressed in the original folded alphabet, including palette ranks.
use super::{
    adaptive::{dot, prob, update, Mixture},
    encode, q, Tables,
};
type Pixel = [u8; 4];
const SIZE: usize = 1 << 16;

pub(super) struct Model {
    symbols: [u32; 8],
    feature: [u32; 4],
    copy: [u32; 4],
    states: Vec<u16>,
    weights: Vec<[i16; 16]>,
    trust: [u32; 128],
}

impl Model {
    pub(super) fn new() -> Self {
        Self {
            symbols: [0; 8],
            feature: [0; 4],
            copy: [0; 4],
            states: vec![0; 8 * SIZE],
            weights: vec![[0; 16]; 128 * 8],
            trust: [32768; 128],
        }
    }

    pub(super) fn prepare(&mut self, pts: &[Pixel; 4]) {
        let [l, u, d, r] = *pts;
        let dist = |a: Pixel, b: Pixel| {
            a.into_iter()
                .zip(b)
                .map(|(a, b)| a.abs_diff(b) as i32)
                .sum::<i32>()
        };
        let mut mask = 0;
        for i in [3, 1, 0, 2] {
            mask = (mask << 4)
                + u32::from(l[i] == u[i])
                + 2 * u32::from(l[i] == d[i])
                + 4 * u32::from(u[i] == d[i])
                + 8 * u32::from(u[i] == r[i]);
        }
        self.copy = [
            mask,
            q(dist(l, u)) + 16 * q(dist(l, d)) + 256 * q(dist(u, d)) + 4096 * q(dist(u, r)),
            (l[3] as u32) * 256 + u[3] as u32,
            q(l[1] as i32 - u[1] as i32) + 32 * q(l[3] as i32 - u[3] as i32),
        ];
    }

    pub(super) fn channel(
        &mut self,
        ch: usize,
        pred: i32,
        known: [u8; 3],
        samples: &[[Pixel; 4]; 4],
    ) {
        let j = [3, 1, 0, 2][ch];
        let [l, u, d, r] = samples[0].map(|p| p[j] as i32);
        let [ll, uu, _, _] = samples[1].map(|p| p[j] as i32);
        let [a, g, red] = known.map(i32::from);
        let guide = [3, 3, 1, 1][ch];
        let target = [0, a, g, g][ch];
        let [x, y, z, w] = samples[0].map(|p| p[guide] as i32);
        let trend = (2 * l + 2 * u + r - d + 2) >> 2;
        let grad = l + u - d;
        let spatial = (6 * (l + u) - 2 * d - ll - uu + 4) >> 3;
        let (fit, other, nearest, transfer) = if ch == 0 {
            (grad, spatial, (l + r + 1) >> 1, trend)
        } else {
            let fit = regression(samples, j, guide, target);
            let other = if ch == 3 {
                regression(samples, j, 0, red)
            } else {
                (l + u + 2 * target - x - y + 1) >> 1
            };
            let near = [(x, l), (y, u), (z, d), (w, r)]
                .into_iter()
                .min_by_key(|&(v, _)| (v - target).abs())
                .unwrap()
                .1;
            (fit, other, near, grad + target - x - y + z)
        };
        let enc = |v: i32| 256 + encode(v.clamp(0, 255) as u8, pred) as u32;
        self.symbols = [
            fit,
            other,
            nearest,
            transfer,
            trend,
            spatial,
            grad,
            (fit + other + 1) >> 1,
        ]
        .map(enc);
        let edge = q(l - u) + 32 * q(l - d) + 1024 * q(u - d);
        let color = q(target - x) + 32 * q(target - y) + 1024 * q(target - z);
        let detail = q((l - u).abs() + (u - r).abs() + (l - ll).abs() + (u - uu).abs());
        self.feature = [
            edge,
            color,
            q(pred - target) + 32 * q(grad - pred) + 1024 * detail,
            q(fit - pred) + 32 * q(other - pred) + 1024 * q(nearest - pred),
        ];
    }

    #[inline]
    pub(super) fn event(
        &mut self,
        t: &Tables,
        group: usize,
        ctx: u32,
        flip: u32,
        p: u32,
        emit: impl FnOnce(u32) -> u32,
    ) -> u32 {
        let prior = if flip == 0 { p } else { 65536 - p };
        let base = (t.inverse[prior as usize] as i32).clamp(-511, 511);
        let bin = ((base + 512) >> 5) as usize;
        let id = group as u32;
        let key = (ctx << 16) ^ (id << 24);
        let mut x = [0; 16];
        let (shape, [a, b, c, d]) = if group >= 96 {
            let mut shape = 0u32;
            for (i, s) in self.symbols.into_iter().enumerate() {
                let v = s >> (id & 7);
                let vote = if v >> 1 == ctx { 1 + (v & 1) } else { 0 };
                shape = 4 * shape + vote;
                if i < 6 {
                    x[8 + i] = [0, -64, 64][vote as usize];
                }
            }
            (shape, self.feature)
        } else {
            (self.copy[0], self.copy)
        };
        let keys = [
            shape ^ key,
            (shape >> 8) ^ (d << 8) ^ (id << 24),
            a ^ key,
            b ^ key,
            c ^ key,
            d ^ key,
            shape ^ (id << 16) ^ ((bin as u32) << 23),
            (shape & 255) ^ (a << 8) ^ (id << 24),
        ];
        let slots: [usize; 8] =
            std::array::from_fn(|i| i * SIZE + ((keys[i].wrapping_mul(0x9e3779b9) >> 16) as usize));
        for (dst, &i) in x.iter_mut().zip(&slots) {
            *dst = t.odds[self.states[i] as usize] as i32;
        }
        x[14] = 64;
        x[15] = base;
        let weights = &mut self.weights[group * 8 + bin / 4];
        let score = prob(t, base + dot(weights, &x));
        let mix = Mixture::new(self.trust[group], score, prior);
        let bit = emit(mix.prediction());
        self.trust[group] = mix.posterior(bit);
        update::<5, 4096, 16>(weights, &x, ((bit as i32) << 16) - score as i32);
        for i in slots {
            self.states[i] = t.step[self.states[i] as usize][bit as usize];
        }
        bit
    }
}

// Fit y = ax + b on the eight already decoded neighbours, with a ridge
// term to tame nearly uniform guide channels. No floating-point rounding.
fn regression(samples: &[[Pixel; 4]; 4], j: usize, guide: usize, target: i32) -> i32 {
    let (mut sx, mut sy, mut xx, mut xy) = (0, 0, 0, 0);
    for p in samples[..2].iter().flatten() {
        let (x, y) = (p[guide] as i32, p[j] as i32);
        sx += x;
        sy += y;
        xx += x * x;
        xy += x * y;
    }
    let v = 8 * xx - sx * sx + 64;
    let cov = (8 * xy - sx * sy).clamp(-4 * v, 4 * v);
    (sy + 4 + ((8 * target - sx) as i64 * cov as i64 / v as i64) as i32) >> 3
}

#[cfg(test)]
mod tests {
    use super::super::{factor, neural::Streams, tables, Reader};
    use super::*;
    use crate::ac::{Coder, Dec, Enc};

    #[test]
    fn regression_handles_flat_and_inverted_channels() {
        let mut samples = [[[255; 4]; 4]; 4];
        assert_eq!(regression(&samples, 0, 1, 0), 255);
        for (n, p) in samples.iter_mut().flatten().enumerate() {
            let g = (n * 17) as u8;
            *p = [255 - g, g, g, 0];
        }
        for g in [0, 1, 127, 128, 254, 255] {
            assert!((regression(&samples, 0, 1, g) - (255 - g)).abs() <= 1);
            assert!((regression(&samples, 2, 1, g) - g).abs() <= 1);
        }
    }

    #[test]
    fn direct_decoder_matches_shared_scale_prediction() {
        let mut w = factor::Model::new(factor::BOTH);
        w.compare_scale();
        w.enable_chroma();
        let mut streams = Streams::default();
        streams.scale = Some(Enc::new());
        streams.chroma = Some(Enc::new());
        let mut r = factor::Model::new(factor::SCALE);
        r.enable_chroma();
        let step = |m: &mut factor::Model, n: usize| {
            if n % 101 == 0 {
                m.begin();
            }
            let seed = (n as u32).wrapping_mul(0x9e3779b9);
            m.prepare(seed % 256, [1; 4], [2; 4], |x, y| {
                (seed ^ x as u32 ^ y as u32).to_le_bytes()
            });
            m.channel((n / 8) % 4, (n % 256) as i32, [seed as u8, 127, 255]);
            (
                [1, 65535, 32768, 1200][n % 4],
                n % 128,
                (seed % 255) + 1,
                seed >> 31,
            )
        };
        for i in 0..4096 {
            let (p, g, k, y) = step(&mut w, i);
            w.code(tables(), p, g, k, &mut streams, |_, _, _| y);
        }
        let buf = streams.chroma.unwrap().finish();
        let mut dec = Dec::new(&buf);
        for i in 0..4096 {
            let (p, g, k, y) = step(&mut r, i);
            assert_eq!(
                r.code(tables(), p, g, k, &mut dec, |c, f, q| c.code(0, q) ^ f),
                y
            );
        }
        assert!(dec.complete());
    }

    #[test]
    fn header_requires_a_known_attention_mask_and_tile_size() {
        let mut header = *b"BCLR\x08\x03\0\0\0\0";
        for mask in 0..=255u8 {
            header[5] = mask;
            assert_eq!(Reader::new(&header).is_ok(), (1..=3).contains(&mask));
        }
        header[5] = 3;
        header[4] = 7;
        assert!(Reader::new(&header).is_err());
        header[4] = 4;
        for n in 0..10 {
            assert!(Reader::new(&header[..n]).is_err());
        }
    }
}
