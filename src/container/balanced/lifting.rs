//! Causal binary lifting and an implicit shard-wide hyperprior.
//! BLFT is triangular in raster / channel / MSB order. The transform
//! predicts a bit from the restored prefix, then codes its XOR innovation.
//! The embeddings are published only at image boundaries. Nothing here
//! depends on the number of reference frames retained by region matching.
use super::{
    adaptive::{dot, hidden, prob, train, Mixture},
    neural::Codes,
    Tables,
};
pub(super) const NETWORK: u8 = 1;
pub(super) const GLOBAL: u8 = 2;
pub(super) const ALL: u8 = NETWORK | GLOBAL;
// Standalone control for measuring the common entropy head.
pub(super) const HEAD: u8 = 4;
pub(super) fn valid(mode: u8) -> bool {
    matches!(mode, NETWORK | GLOBAL | ALL | HEAD)
}
const SIZE: usize = 1 << 15;
type Pixel = [u8; 4];

#[inline]
fn slot(key: u32) -> usize {
    (key.wrapping_mul(0x9e3779b9) >> 17) as usize
}

// A compressed, quantized representation of past images. Frozen while
// processing an image, even if the same context occurs repeatedly.
// Keep a separate pending accumulator to avoid a per-frame table copy.
struct Shared {
    codes: Vec<i16>,
    pending: Vec<[u16; 2]>,
    dirty: Vec<u32>,
}
impl Shared {
    fn new() -> Self {
        Self {
            codes: vec![0; 8 * SIZE],
            pending: vec![[0; 2]; 8 * SIZE],
            dirty: Vec::new(),
        }
    }
    fn publish(&mut self) {
        for i in self.dirty.drain(..) {
            let i = i as usize;
            let [n0, n1] = std::mem::take(&mut self.pending[i]).map(i32::from);
            let old = self.codes[i] as i32;
            // A saturating delta update in Q8. Each image contributes
            // bounded mass, so repeated flat backgrounds cannot dominate.
            let n = n0 + n1;
            let change = (256 * (n1 - n0) - n * old) / (n + 8);
            self.codes[i] = (old + change) as i16;
        }
    }
    #[inline]
    fn observe(&mut self, indices: [usize; 4], y: usize) {
        for i in indices {
            let r = &mut self.pending[i];
            if *r == [0; 2] {
                self.dirty.push(i as u32);
            }
            if r[y] == u16::MAX {
                r[0] >>= 1;
                r[1] >>= 1;
            }
            r[y] += 1;
        }
    }
}

// Two clipped integer hidden units, a skip connection and a binary
// threshold. The hidden units use local logistic losses. The output
// learns their combination on the original bit, not on the innovation.
#[derive(Clone)]
struct Coupling {
    hidden: [[i16; 8]; 2],
    out: [i16; 8],
}
impl Coupling {
    fn new() -> Self {
        Self {
            hidden: [
                [4096, 0, 512, 512, 0, 0, 0, 0],
                [3072, 512, 0, 0, 512, 512, 0, 0],
            ],
            out: [3072, 512, 512, 0, 0, 0, 0, 0],
        }
    }
    #[inline]
    fn forward(&self, t: &Tables, x: [i32; 8]) -> ([i32; 8], i32) {
        let h = hidden(&self.hidden[0], &x);
        let k = hidden(&self.hidden[1], &x);
        let squash = |s| (prob(t, s) >> 9) as i32 - 64;
        let v = [x[0], h, k, squash(h), squash(k), x[6], x[7], 64];
        (v, hidden(&self.out, &v))
    }
    #[inline]
    fn learn(&mut self, t: &Tables, x: [i32; 8], v: [i32; 8], s: i32, target: i32) {
        for (j, row) in self.hidden.iter_mut().enumerate() {
            train(row, &x, target - prob(t, v[j + 1]) as i32);
        }
        train(&mut self.out, &v, target - prob(t, s) as i32);
    }
}

// The identity and neural candidates share one global state and one
// feature extraction pass. Only their innovation models are independent.
#[derive(Clone, Copy)]
struct Context {
    group: usize,
    offset: usize,
    key: u32,
    fine: u32,
    coarse: u32,
    z: [i32; 4],
    guide: i32,
    other: i32,
    vote: i32,
    base: i32,
    prior: u32,
}
struct Head {
    errors: Vec<u16>,
    history: [u32; 128],
    mix: Vec<[i16; 16]>,
    trust: [u32; 128],
}
impl Head {
    fn new() -> Self {
        Self {
            errors: vec![0; 8 * SIZE],
            history: [0; 128],
            mix: vec![[0; 16]; 128 * 8],
            trust: [32768; 128],
        }
    }
    #[inline]
    fn code(
        &mut self,
        t: &Tables,
        ctx: Context,
        flip: u32,
        delta: i32,
        hidden_diff: i32,
        emit: impl FnOnce(u32) -> u32,
    ) -> u32 {
        let Context {
            group,
            offset,
            key,
            fine,
            coarse,
            z,
            guide,
            other,
            vote,
            base,
            prior,
        } = ctx;
        let id = group as u32;
        let hist = self.history[group];
        let sign = 1 - 2 * flip as i32;
        let prior = if flip != 0 { 65536 - prior } else { prior };
        // The entropy head learns the distribution of *innovations*,
        // not a sign change of the lower model's Bernoulli probability.
        let b = ((512 + sign * base) >> 5) as u32;
        let slots = [
            offset + slot(fine ^ flip.wrapping_mul(0x517cc1b7)),
            offset + SIZE + slot(coarse ^ (flip << 31)),
            offset + 2 * SIZE + slot(key * 32 + b),
            offset + 3 * SIZE + slot(id * 2048 + 32 * (hist & 63) + b),
        ];
        let q = slots.map(|i| t.odds[self.errors[i] as usize] as i32);
        let x = [
            q[0],
            q[1],
            q[2],
            q[3],
            sign * z[0],
            sign * z[1],
            sign * z[2],
            sign * z[3],
            sign * guide,
            sign * other,
            sign * delta,
            sign * base,
            64,
            sign * 64,
            sign * vote,
            sign * hidden_diff,
        ];
        let w = &mut self.mix[group * 8 + (b / 4) as usize];
        let p = prob(t, sign * base + dot(w, &x));
        let mix = Mixture::new(self.trust[group], p, prior);
        let y = emit(mix.prediction());
        let innovation = y ^ flip;
        self.trust[group] = mix.posterior(innovation);
        self.history[group] = (hist << 1) | innovation;
        for i in slots {
            self.errors[i] = t.step[self.errors[i] as usize][innovation as usize];
        }
        let err = ((innovation as i32) << 16) - p as i32;
        train(w, &x, err);
        y
    }
}

pub(super) struct Model {
    pub(super) mode: u8,
    pub(super) flips: usize,
    pub(super) hits: usize,
    dims: (usize, usize),
    pub(super) cell: u32,
    shape: u32,
    boundary: u32,
    token: u32,
    channel_key: u32,
    symbols: [u32; 12],
    shared: Option<Shared>,
    net: Vec<Coupling>,
    head: Head,
    identity: Option<Box<Head>>,
    pub(super) factor: Option<Box<super::factor::Model>>,
}
impl Model {
    pub(super) fn new(mode: u8) -> Self {
        Self {
            mode,
            flips: 0,
            hits: 0,
            dims: (1, 1),
            cell: 0,
            shape: 0,
            boundary: 0,
            token: 0,
            channel_key: 0,
            symbols: [0; 12],
            shared: (mode & GLOBAL != 0).then(Shared::new),
            net: vec![Coupling::new(); 128 * 4],
            head: Head::new(),
            identity: None,
            factor: None,
        }
    }
    pub(super) fn compare_identity(&mut self) {
        debug_assert_eq!(self.mode, ALL);
        self.identity = Some(Box::new(Head::new()));
    }
    pub(super) fn begin(&mut self, w: usize, h: usize) {
        if let Some(s) = &mut self.shared {
            s.publish();
        }
        self.dims = (w.max(1), h.max(1));
        self.head.history.fill(0);
        if let Some(f) = &mut self.factor {
            f.begin()
        }
        if let Some(i) = &mut self.identity {
            i.history.fill(0);
        }
    }
    pub(super) fn prepare(
        &mut self,
        x: usize,
        y: usize,
        [ma, mb]: [u32; 2],
        token: u32,
        a: Pixel,
        b: Pixel,
        p: &[Pixel; 16],
    ) {
        self.cell = ((x as u64 * 16 / self.dims.0 as u64)
            + 16 * (y as u64 * 16 / self.dims.1 as u64)) as u32;
        self.token = token;
        self.shape = ma | (mb << 16);
        // Transitions along and across prior rows survive a palette change.
        let mut edge = 0u32;
        for (l, r) in [
            (0, 1),
            (1, 2),
            (3, 4),
            (5, 6),
            (6, 7),
            (8, 9),
            (9, 10),
            (10, 11),
            (11, 12),
            (8, 3),
            (9, 4),
            (11, 5),
            (12, 6),
            (13, 9),
            (14, 10),
            (15, 11),
        ] {
            edge = 2 * edge + u32::from(p[l] == p[r]);
        }
        self.boundary = edge * 16
            + u32::from(a == p[0])
            + 2 * u32::from(b == p[10])
            + 4 * u32::from(a == b)
            + 8 * u32::from(a[3] == b[3]);
    }
    // Map candidate absolute colours to the exact same folded alphabet
    // as the entropy stream. "known" contains only A, G, R in that order.
    pub(super) fn channel(
        &mut self,
        ch: usize,
        pred: i32,
        near: [Pixel; 4],
        known: [u8; 3],
        gray: bool,
        eg: i32,
        le: i32,
        ue: i32,
    ) {
        if let Some(f) = &mut self.factor {
            f.channel(ch, pred, known)
        }
        let j = [3, 1, 0, 2][ch];
        let [l, u, d, r] = near.map(|p| p[j] as i32);
        let [a, g, red] = known.map(i32::from);
        let enc = |v: i32| 256 + super::encode(v.clamp(0, 255) as u8, pred) as u32;
        let same = |p: Pixel| {
            u32::from(
                (ch < 1 || p[3] == known[0])
                    && (ch < 2 || p[1] == known[1])
                    && (ch < 3 || p[0] == known[2]),
            )
        };
        self.channel_key = u32::from(gray)
            + 2 * same(near[0])
            + 4 * same(near[1])
            + 8 * u32::from(l == u)
            + 16 * u32::from(a == 255)
            + 32 * u32::from(a == 0)
            + 64 * u32::from(eg == 0);
        self.symbols = [
            enc(l),
            enc(u),
            enc(d),
            enc(r),
            enc(0),
            enc(255),
            if ch >= 2 {
                enc(g)
            } else {
                enc((l + u + 1) >> 1)
            },
            if ch == 3 { enc(red) } else { enc(l + u - d) },
            enc(pred + le),
            enc(pred + ue),
            enc(pred + eg),
            enc(pred),
        ];
    }

    #[inline]
    pub(super) fn code<C: Codes>(
        &mut self,
        t: &Tables,
        c: &mut C,
        bit: u32,
        ps: [u32; 4],
        group: usize,
        ctx: u32,
        vote: i32,
    ) -> u32 {
        let residual = group >= 96;
        let id = group as u32;
        let base = (t.inverse[ps[3] as usize] as i32).clamp(-511, 511);
        let bucket = ((base + 512) >> 5) as u32;
        let offset = 4 * SIZE * usize::from(residual);
        let key = id * 256 + ctx;
        let (fine, coarse, guide, other) = if residual {
            let shift = id & 7;
            let mut flags = 0u32;
            let mut v = [0; 3];
            for (i, s) in self.symbols.iter().enumerate() {
                let mut f = 0;
                if s >> (shift + 1) == ctx {
                    f = 1 + ((s >> shift) & 1);
                    v[i / 4] += 2 * f as i32 - 3;
                }
                flags |= f << (2 * i);
            }
            (
                flags ^ (id << 24),
                (flags & 65535) + (self.channel_key << 16) + (id << 23),
                v[0] * 40,
                (v[1] + v[2]) * 24,
            )
        } else {
            (
                self.shape.rotate_left(7) ^ ctx.wrapping_mul(0x85ebca6b),
                self.boundary + (ctx << 20),
                ((self.shape as u16).count_ones() as i32 - 8) * 12,
                ((self.shape >> 16).count_ones() as i32 - 8) * 12,
            )
        };
        // Four latents at different granularities. Order, absolute colours
        // and reference indices are not prerequisites for sharing a code.
        let indices = [
            offset + slot(fine),
            offset + SIZE + slot(coarse),
            offset + 2 * SIZE + slot(self.token + 256 * key),
            offset + 3 * SIZE + slot(self.cell + 256 * id + 32768 * (bucket / 8)),
        ];
        let z = if let Some(s) = &self.shared {
            indices.map(|i| s.codes[i] as i32)
        } else {
            [0; 4]
        };
        self.hits += usize::from(z != [0; 4]);
        let net = &mut self.net[group * 4 + (bucket / 8) as usize];
        let input = [
            base,
            t.inverse[ps[0] as usize] as i32 - base,
            guide,
            other,
            z[0],
            z[1],
            (z[2] + z[3]) / 2,
            vote,
        ];
        let neural = self.mode & NETWORK != 0;
        let (hidden, score) = if neural {
            net.forward(t, input)
        } else {
            ([0; 8], base)
        };
        let flip = u32::from(neural && score >= 0);
        self.flips += flip as usize;
        let ctx = Context {
            group,
            offset,
            key,
            fine,
            coarse,
            z,
            guide,
            other,
            vote,
            base,
            prior: ps[3],
        };
        let y = self
            .head
            .code(t, ctx, flip, score - base, hidden[1] - hidden[2], |p| {
                if let Some(f) = &mut self.factor {
                    let prior = if flip == 0 { p } else { 65536 - p };
                    f.code(t, prior, group, ctx.key & 255, c, |c, change, q| {
                        c.joint(bit, ps, flip, p, change, q)
                    })
                } else {
                    c.lifted(bit, ps, flip, p)
                }
            });
        if let Some(i) = &mut self.identity {
            i.code(t, ctx, 0, 0, 0, |p| c.identity(y, p));
        }
        if neural {
            net.learn(t, input, hidden, score, (y as i32) << 16);
        }
        if let Some(s) = &mut self.shared {
            s.observe(indices, y as usize);
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::super::{neural::Streams, tables, Dec, Enc, Reader};
    use super::*;
    #[test]
    fn embeddings_are_frozen_until_the_next_frame() {
        let mut s = Shared::new();
        let idx = [1, SIZE + 1, 2 * SIZE + 1, 3 * SIZE + 1];
        for _ in 0..70000 {
            s.observe(idx, 1);
        }
        assert_eq!(s.dirty.len(), 4);
        assert_eq!(s.codes[1], 0);
        s.publish();
        assert!(s.codes[1] > 240);
        let saved = s.codes[1];
        for _ in 0..256 {
            s.observe(idx, 0);
        }
        assert_eq!(s.codes[1], saved);
        s.publish();
        assert!(s.codes[1] < 0);
        assert!(s.dirty.is_empty());
        assert_eq!(s.pending[1], [0; 2]);
        assert_eq!(Shared::new().codes[1], 0);
    }
    #[test]
    fn rejects_invalid_modes_and_headers() {
        for flag in 0u8..=255 {
            if flag & 3 != 0 && (1..=4).contains(&(flag >> 2)) {
                continue;
            }
            let mut data = *b"BLFT\x08\x00\0\0\0\0";
            data[5] = flag;
            assert!(Reader::new(&data).is_err());
        }
        assert!(Reader::new(b"BLFT\x08\x0f\0\0\0").is_err());
        assert!(Reader::new(b"BLFT\x07\x0f\0\0\0\0").is_err());
    }
    #[test]
    fn lifted_stream_inverts_every_byte_with_no_side_model() {
        let mut enc = Streams {
            learned: Some(Enc::new()),
            attention: Some(Enc::new()),
            latent: Some(Enc::new()),
            lifting: Some(Enc::new()),
            ..Default::default()
        };
        let t = tables();
        fn run<C: Codes>(t: &Tables, c: &mut C, write: bool) -> Model {
            let mut m = Model::new(ALL);
            for frame in 0..4 {
                m.begin(16, 16);
                for n in 0..256u32 {
                    // A uniform sweep balances every prefix exactly. Bias the
                    // second frame to exercise the nonzero latent path too.
                    let symbol = if frame == 1 && n < 64 {
                        0
                    } else {
                        (n + frame * 37) & 255
                    };
                    let mut prefix = 1;
                    for k in (0..8).rev() {
                        let p = if (prefix & 1) == 0 { 8192 } else { 57344 };
                        let bit = if write { symbol >> k & 1 } else { 0 };
                        let out = m.code(t, c, bit, [p; 4], 96 + k, prefix, 0);
                        prefix = 2 * prefix + out;
                    }
                    assert_eq!(prefix, 256 + symbol);
                }
                if frame <= 1 {
                    assert_eq!(m.hits, 0);
                }
            }
            m
        }
        let m = run(t, &mut enc, true);
        assert!(m.hits > 0);
        assert!((1..8192).contains(&m.flips));
        let bytes = enc.lifting.take().unwrap().finish();
        let mut dec = Dec::new(&bytes);
        let replay = run(t, &mut dec, false);
        assert!(dec.complete());
        assert_eq!(m.flips, replay.flips);
        assert_eq!(m.hits, replay.hits);
        assert_eq!(m.head.mix, replay.head.mix);
        assert_eq!(m.shared.unwrap().codes, replay.shared.unwrap().codes);
    }
}
