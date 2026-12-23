//! Online low-rank factorisation of image × (cell, event, confidence) and
//! two causal binary lifting stages. All adaptation uses restored decisions.
use super::{
    adaptive::{hidden, prob, train, Mixture},
    Tables,
};
pub(super) const RANK: u8 = 1;
pub(super) const SCALE: u8 = 2;
pub(super) const BOTH: u8 = RANK | SCALE;
pub(in crate::container) fn options() -> (u8, bool) {
    if [
        "MILC_LIFT",
        "MILC_LATENT",
        "MILC_ATTENTION",
        "MILC_PNG_COMPACT",
    ]
    .iter()
    .any(|k| std::env::var_os(k).is_some())
    {
        return (0, false);
    }
    match std::env::var("MILC_FACTOR").as_deref() {
        Ok("off") => (0, false),
        Ok("rank") => (RANK, false),
        Ok("scale") => (SCALE, false),
        Ok("pixels") => (BOTH, false),
        Ok("png") => (0, true),
        _ => (BOTH, true),
    }
}
type Pixel = [u8; 4];
const SLOTS: usize = 1 << 16;
const D: usize = 4;
#[derive(Clone, Copy)]
struct Column {
    mean: i32,
    basis: [i32; D],
    carry: [i32; D],
}
struct Factors {
    row: [i32; D],
    cols: Vec<Column>,
}
impl Factors {
    fn new() -> Self {
        let mut seed = 17u32;
        let cols = (0..64 * 128 * 4)
            .map(|_| Column {
                mean: 0,
                carry: [0; D],
                basis: std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 25) as i32 - 64
                }),
            })
            .collect();
        Self { row: [0; D], cols }
    }
    #[inline]
    fn project(&self, i: usize) -> [i32; 2] {
        let c = self.cols[i];
        let uv = c
            .basis
            .iter()
            .zip(self.row)
            .map(|(v, u)| v * u)
            .sum::<i32>();
        [c.mean, (uv >> 8).clamp(-256, 256)]
    }
    // Bounded SGD on a centred signed bit. Use the old row for the
    // column step, so the two updates evaluate the same observation.
    #[inline]
    fn fit(&mut self, i: usize, [mean, uv]: [i32; 2], bit: u32) {
        let c = &mut self.cols[i];
        let err = bit as i32 * 512 - 256 - mean;
        c.mean += (err / 32).clamp(-8, 8);
        let e = err - uv;
        for ((u, v), carry) in self.row.iter_mut().zip(&mut c.basis).zip(&mut c.carry) {
            let old = *u;
            *u = (*u + (e * *v - 8 * old) / 4096).clamp(-256, 256);
            // Retain fractional gradients across rows. Rounding each one
            // independently can leave the initial basis entirely frozen.
            *carry += e * old - 4 * *v;
            *v = (*v + *carry / 8192).clamp(-192, 192);
            *carry %= 8192;
        }
    }
}
#[derive(Clone)]
struct Stage {
    coarse: [i16; 8],
    fine: [i16; 8],
    output: [i16; 8],
}
impl Default for Stage {
    fn default() -> Self {
        Self {
            coarse: [3072, 512, 512, 256, 256, 256, 0, 0],
            fine: [3072, 512, 512, 256, 256, 0, 0, 0],
            output: [0; 8],
        }
    }
}
struct Head {
    changes: [usize; 2],
    states: Vec<u16>,
    nets: Vec<Stage>,
    trust: [u32; 128],
    history: [u32; 128],
}
pub(super) struct Model {
    pub(super) mode: u8,
    factors: Option<Factors>,
    main: Head,
    scale: Option<Box<Head>>,
    chroma: Option<Box<super::chroma::Model>>,
    cell: usize,
    edge: [u32; 4],
    samples: [[Pixel; 4]; 4],
    symbols: [[u32; 4]; 4],
    local: [u32; 8],
    states: Vec<u16>,
}
impl Model {
    pub(super) fn new(mode: u8) -> Self {
        Self {
            mode,
            main: Head::new(),
            scale: None,
            chroma: None,
            factors: (mode & RANK != 0).then(Factors::new),
            cell: 0,
            edge: [0; 4],
            samples: [[[0; 4]; 4]; 4],
            symbols: [[0; 4]; 4],
            local: [0; 8],
            states: vec![0; 6 * SLOTS],
        }
    }
    pub(super) fn compare_scale(&mut self) {
        debug_assert_eq!(self.mode, BOTH);
        self.scale = Some(Box::new(Head::new()));
    }
    pub(super) fn enable_chroma(&mut self) {
        debug_assert!(self.mode == SCALE || self.scale.is_some());
        self.chroma = Some(Box::new(super::chroma::Model::new()));
    }
    pub(super) fn changes(&self) -> [usize; 2] {
        self.main.changes
    }
    pub(super) fn begin(&mut self) {
        self.main.history.fill(0);
        if let Some(s) = &mut self.scale {
            s.history.fill(0);
        }
        if let Some(f) = &mut self.factors {
            f.row.fill(0)
        }
    }
    pub(super) fn prepare(
        &mut self,
        cell: u32,
        a: Pixel,
        b: Pixel,
        at: impl Fn(isize, usize) -> Pixel,
    ) {
        self.cell = ((cell >> 1) & 7) as usize + ((cell >> 5) * 8) as usize;
        if self.mode & SCALE == 0 {
            return;
        }
        for j in 0..4 {
            let s = 1usize << j;
            let d = s as isize;
            let pts = [at(-d, 0), at(0, s), at(-d, s), at(d, s)];
            self.samples[j] = pts;
            let mut mask = 0;
            for p in pts {
                mask = (mask << 2) + u32::from(p == a) + 2 * u32::from(p == b);
            }
            self.edge[j] = mask;
        }
        if let Some(m) = &mut self.chroma {
            m.prepare(&self.samples[0]);
        }
    }
    pub(super) fn channel(&mut self, ch: usize, pred: i32, known: [u8; 3]) {
        if self.mode & SCALE == 0 {
            return;
        }
        if let Some(m) = &mut self.chroma {
            m.channel(ch, pred, known, &self.samples);
        }
        let j = [3, 1, 0, 2][ch];
        let enc = |v: i32| 256 + super::encode(v.clamp(0, 255) as u8, pred) as u32;
        for (s, pts) in self.samples.iter().enumerate() {
            let [l, u, d, r] = pts.map(|p| p[j] as i32);
            self.symbols[s] = [enc(l), enc(u), enc(l + u - d), enc((l + r + 1) >> 1)];
        }
        let [l, u, d, r] = self.samples[0].map(|p| p[j] as i32);
        let transfer = |p: Pixel| p[j] as i32 + known[1] as i32 - p[1] as i32;
        let [west, north, _, _] = self.samples[0];
        self.local = [
            enc(2 * l - self.samples[1][0][j] as i32),
            enc(2 * u - self.samples[1][1][j] as i32),
            enc((l + u + 1) >> 1),
            enc((2 * u + l + r + 2) >> 2),
            enc(l + u - d),
            enc(u + r - self.samples[1][3][j] as i32),
            enc(if ch >= 2 { transfer(west) } else { l + (r - u) }),
            enc(if ch >= 2 {
                transfer(north)
            } else {
                (l * 3 + u + 2) >> 2
            }),
        ];
    }
    #[inline]
    pub(super) fn code<C: super::neural::Codes>(
        &mut self,
        t: &Tables,
        prior: u32,
        group: usize,
        ctx: u32,
        coder: &mut C,
        emit: impl FnOnce(&mut C, u32, u32) -> u32,
    ) -> u32 {
        let base = (t.inverse[prior as usize] as i32).clamp(-511, 511);
        let bin = ((base + 512) >> 5) as usize;
        let col = (self.cell * 128 + group) * 4 + bin / 8;
        let scale = self.mode & SCALE != 0;
        let id = group as u32;
        let residual = group >= 96;
        let (coarse, fine, detail) = if !scale {
            (col as u32, ctx, 0)
        } else if residual {
            let vote = |s: &u32| {
                if s >> ((id & 7) + 1) == ctx {
                    1 + ((s >> (id & 7)) & 1)
                } else {
                    0
                }
            };
            let flags = |row: &[u32]| row.iter().fold(0u32, |m, s| (m << 2) + vote(s));
            (
                flags(&self.symbols[3]) * 256 + flags(&self.symbols[2]),
                flags(&self.symbols[1]) * 256 + flags(&self.symbols[0]),
                flags(&self.local),
            )
        } else {
            let [a, b, c, d] = self.edge;
            (
                d * 256 + c,
                b * 256 + a,
                (a | (b << 8) | (c << 16) | (d << 24)).rotate_left(11),
            )
        };
        // These six banks see identical keys and restored bits in both
        // streams. Only the innovation history and projection are private.
        let bucket = bin as u32;
        let key = (id << 16) ^ (ctx << 24);
        let keys = [
            coarse ^ key,
            fine ^ key,
            detail ^ key,
            (fine & 255) ^ (coarse << 8) ^ key,
            (detail << 8) ^ (fine & 255) ^ (id << 24),
            (detail & 0xfff) ^ (id << 12) ^ (bucket << 19),
        ];
        let shared = indices(keys);
        let q = shared.map(|i| t.odds[self.states[i] as usize] as i32);
        let projection = self.factors.as_ref().map_or([0, 0], |f| f.project(col));
        let input = Input {
            prior,
            group,
            base,
            bin,
            scale,
            q,
        };
        // The encoder already has a scale-only prediction. A chroma
        // reader reproduces just this head, without the rank factors.
        let y = if let Some(s) = &mut self.scale {
            let y = self
                .main
                .event(t, input, projection, |flip, p| emit(coder, flip, p));
            s.event(t, input, [0, 0], |flip, p| {
                coder.scaled(y, flip, p);
                if let Some(m) = &mut self.chroma {
                    m.event(t, group, ctx, flip, p, |q| coder.chroma(y, q));
                }
                y
            })
        } else {
            self.main.event(t, input, projection, |flip, p| {
                if let Some(m) = &mut self.chroma {
                    m.event(t, group, ctx, flip, p, |q| emit(coder, 0, q))
                } else {
                    emit(coder, flip, p)
                }
            })
        };
        for i in shared {
            self.states[i] = t.step[self.states[i] as usize][y as usize];
        }
        if let Some(f) = &mut self.factors {
            f.fit(col, projection, y);
        }
        y
    }
}

#[inline]
fn indices<const N: usize>(keys: [u32; N]) -> [usize; N] {
    std::array::from_fn(|i| i * SLOTS + (keys[i].wrapping_mul(0x9e3779b9) >> 16) as usize)
}

#[derive(Clone, Copy)]
struct Input {
    prior: u32,
    group: usize,
    base: i32,
    bin: usize,
    scale: bool,
    q: [i32; 6],
}
impl Head {
    fn new() -> Self {
        Self {
            changes: [0; 2],
            states: vec![0; 2 * SLOTS],
            nets: vec![Stage::default(); 128 * 8],
            trust: [32768; 128],
            history: [0; 128],
        }
    }
    #[inline]
    fn event(
        &mut self,
        t: &Tables,
        input: Input,
        [mean, uv]: [i32; 2],
        emit: impl FnOnce(u32, u32) -> u32,
    ) -> u32 {
        let Input {
            prior,
            group,
            base,
            bin,
            scale,
            q,
        } = input;
        let id = group as u32;
        let bucket = bin as u32;
        let hist = self.history[group];
        let idx = indices([
            (hist & 255) ^ (bucket << 8) ^ (id << 13),
            ((mean + uv + 512) as u32 >> 5) ^ (id << 5) ^ (bucket << 12),
        ]);
        let [history, rank] = idx.map(|i| t.odds[self.states[i] as usize] as i32);
        let net = &mut self.nets[group * 8 + bin / 4];
        let x = [base, q[0], q[3], mean, uv, rank, history, 64];
        let h = hidden(&net.coarse, &x);
        let first = u32::from(h >= 0);
        let sign = 1 - 2 * first as i32;
        let coarse_p = prob(t, h);
        let activation = (coarse_p >> 9) as i32 - 64;
        // Learn the second map in the first innovation's coordinate system.
        let a = [base, q[1], q[2], q[4], q[5], activation, uv, 64].map(|v| v * sign);
        let k = hidden(&net.fine, &a);
        let second = u32::from(scale && k >= 0);
        let flip = first ^ second;
        self.changes[0] += first as usize;
        self.changes[1] += second as usize;
        let orientation = 1 - 2 * flip as i32;
        let out = [
            h - base,
            sign * k - base,
            q[1],
            q[2],
            q[5],
            history,
            uv,
            mean,
        ]
        .map(|v| v * orientation);
        let p = prob(t, orientation * base + hidden(&net.output, &out));
        let ref_p = if flip == 0 { prior } else { 65536 - prior };
        let mix = Mixture::new(self.trust[group], p, ref_p);
        let y = emit(flip, mix.prediction());
        let innovation = y ^ flip;
        self.trust[group] = mix.posterior(innovation);
        self.history[group] = (hist << 1) | innovation;
        for i in idx {
            self.states[i] = t.step[self.states[i] as usize][y as usize]
        }
        train(
            &mut net.output,
            &out,
            ((innovation as i32) << 16) - p as i32,
        );
        train(&mut net.coarse, &x, ((y as i32) << 16) - coarse_p as i32);
        train(
            &mut net.fine,
            &a,
            (((y ^ first) as i32) << 16) - prob(t, k) as i32,
        );
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_is_causal_and_shares_only_basis_and_bias() {
        let mut f = Factors::new();
        let mut before = f.cols[1].basis;
        for sample in 0..128 {
            f.row.fill(0);
            for _ in 0..6 {
                for i in 0..4 {
                    f.fit(i, f.project(i), ((i + sample) % 2) as u32);
                }
            }
        }
        assert_ne!(f.cols[1].basis, before);
        assert_ne!(f.project(1)[1], 0);
        before = f.cols[1].basis;
        f.row.fill(0);
        assert_eq!(f.project(1)[1], 0);
        assert_eq!(f.cols[1].basis, before);
        // Recover the sign of the withheld column from the other columns.
        for _ in 0..8 {
            for i in [0, 2, 3] {
                f.fit(i, f.project(i), (i % 2) as u32);
            }
        }
        assert!(f.project(1)[1] > 0 && f.project(0)[1] < 0);
    }
    #[test]
    fn shared_banks_match_two_independent_encoders() {
        use super::super::{neural::Streams, tables, Enc};
        let run = |mode, compare| {
            let mut m = Model::new(mode);
            let mut streams = Streams::default();
            streams.scale = Some(Enc::new());
            streams.factor = Some(Enc::new());
            if compare {
                m.compare_scale();
            }
            let mut seed = 98u32;
            for cell in [0, 255, 21, 7] {
                m.begin();
                for pos in 0..2048 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let y = seed >> 31;
                    let group = pos % 128;
                    let prior = [1, 65535, 32768, 120, 48271][pos % 5];
                    m.prepare(cell, [0; 4], [255; 4], |x, y| {
                        (seed ^ (x as u32) ^ (y as u32)).to_le_bytes()
                    });
                    m.channel(pos % 4, pos as i32 % 256, [15, 240, 0]);
                    m.code(
                        tables(),
                        prior,
                        group,
                        1 + (seed % 255),
                        &mut streams,
                        |c, flip, p| {
                            use super::super::Coder;
                            c.factor.as_mut().unwrap().code(y ^ flip, p);
                            y
                        },
                    );
                }
            }
            (
                streams.factor.unwrap().finish(),
                streams.scale.unwrap().finish(),
            )
        };
        let paired = run(BOTH, true);
        assert_eq!(paired.0, run(BOTH, false).0);
        assert_eq!(paired.1, run(SCALE, false).0);
    }

    #[test]
    fn factor_mask_is_strict() {
        for mask in 0..=255u8 {
            let mut data = *b"BFAC\x08\x00\0\0\0\0";
            data[5] = mask;
            assert_eq!(
                super::super::Reader::new(&data).is_ok(),
                mask & 3 != 0 && (1..=3).contains(&(mask >> 2))
            );
        }
    }
}
