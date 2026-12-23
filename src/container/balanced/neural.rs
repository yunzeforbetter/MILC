//! Causal cross-image probability prediction. All inputs are available
//! before the bit being predicted. Each layer learns from the decoded bit.
use super::adaptive::{hidden, update, Mixture};
use super::{Coder, Dec, Enc, Tables};
type Pixel = [u8; 4];
pub(super) const COPY: u8 = 1;
pub(super) const RESIDUAL: u8 = 2;
pub(super) const ALL: u8 = COPY | RESIDUAL;

// Pixel decisions are identical across the entropy streams. Only the
// attention stream and its latent refinement have extra reference metadata.
pub(super) trait Codes: Coder {
    fn predicted(&mut self, bit: u32, plain: u32, learned: u32) -> u32;
    fn guided(&mut self, bit: u32, _plain: u32, _learned: u32, attention: u32) -> u32 {
        self.code(bit, attention)
    }
    fn refined(&mut self, bit: u32, probabilities: [u32; 4]) -> u32 {
        self.code(bit, probabilities[3])
    }
    // Decode the innovation, then restore the decision before training
    // any of the lower layers. The decoder never uses a target bit.
    fn lifted(&mut self, _bit: u32, _p: [u32; 4], flip: u32, prob: u32) -> u32 {
        self.code(0, prob) ^ flip
    }
    fn joint(
        &mut self,
        _bit: u32,
        _p: [u32; 4],
        _flip: u32,
        _prob: u32,
        change: u32,
        q: u32,
    ) -> u32 {
        self.code(0, q) ^ change
    }
    fn scaled(&mut self, _bit: u32, _flip: u32, _p: u32) -> u32 {
        unreachable!("encoder-only candidate")
    }
    fn chroma(&mut self, _bit: u32, _p: u32) -> u32 {
        unreachable!("encoder-only candidate")
    }
    fn identity(&mut self, _bit: u32, _p: u32) -> u32 {
        unreachable!("encoder-only candidate")
    }
    fn side(&mut self, bit: u32, p: u32) -> u32 {
        self.code(bit, p)
    }
}
impl Codes for Dec<'_> {
    #[inline]
    fn predicted(&mut self, bit: u32, _: u32, learned: u32) -> u32 {
        self.code(bit, learned)
    }
}
#[derive(Default)]
pub(super) struct Streams {
    pub(super) plain: Enc,
    pub(super) learned: Option<Enc>,
    pub(super) attention: Option<Enc>,
    pub(super) latent: Option<Enc>,
    pub(super) lifting: Option<Enc>,
    pub(super) identity: Option<Enc>,
    pub(super) factor: Option<Enc>,
    pub(super) scale: Option<Enc>,
    pub(super) chroma: Option<Enc>,
}
impl Coder for Streams {
    #[inline]
    fn code(&mut self, bit: u32, p: u32) -> u32 {
        self.auxiliary(bit, p);
        if let Some(enc) = self.learned.as_mut() {
            enc.code(bit, p);
        }
        self.plain.code(bit, p)
    }
}
impl Codes for Streams {
    #[inline]
    fn predicted(&mut self, bit: u32, plain: u32, learned: u32) -> u32 {
        self.auxiliary(bit, learned);
        self.learned
            .as_mut()
            .expect("neural stream")
            .code(bit, learned);
        self.plain.code(bit, plain)
    }
    fn guided(&mut self, bit: u32, plain: u32, learned: u32, attention: u32) -> u32 {
        self.side(bit, attention);
        self.learned
            .as_mut()
            .expect("neural stream")
            .code(bit, learned);
        self.plain.code(bit, plain)
    }
    fn joint(&mut self, bit: u32, p: [u32; 4], flip: u32, prob: u32, change: u32, q: u32) -> u32 {
        self.factor
            .as_mut()
            .expect("factor stream")
            .code(bit ^ change, q);
        self.lifted(bit, p, flip, prob)
    }
    fn scaled(&mut self, bit: u32, flip: u32, p: u32) -> u32 {
        self.scale
            .as_mut()
            .expect("scale stream")
            .code(bit ^ flip, p);
        bit
    }
    fn chroma(&mut self, bit: u32, p: u32) -> u32 {
        self.chroma.as_mut().expect("chroma stream").code(bit, p)
    }
    fn identity(&mut self, bit: u32, p: u32) -> u32 {
        self.identity
            .as_mut()
            .expect("identity stream")
            .code(bit, p)
    }
    fn lifted(&mut self, bit: u32, p: [u32; 4], flip: u32, prob: u32) -> u32 {
        self.lifting
            .as_mut()
            .expect("lifting stream")
            .code(bit ^ flip, prob);
        self.four(bit, p)
    }
    fn refined(&mut self, bit: u32, p: [u32; 4]) -> u32 {
        self.refinements(bit, p[3]);
        self.four(bit, p)
    }
    fn side(&mut self, bit: u32, p: u32) -> u32 {
        self.refinements(bit, p);
        if let Some(enc) = self.latent.as_mut() {
            enc.code(bit, p);
        }
        self.attention
            .as_mut()
            .expect("attention stream")
            .code(bit, p)
    }
}
impl Streams {
    #[inline]
    fn refinements(&mut self, bit: u32, p: u32) {
        if let Some(enc) = &mut self.lifting {
            enc.code(bit, p);
        }
        if let Some(enc) = &mut self.identity {
            enc.code(bit, p);
        }
        if let Some(enc) = &mut self.factor {
            enc.code(bit, p);
        }
        if let Some(enc) = &mut self.chroma {
            enc.code(bit, p);
        }
        if let Some(enc) = &mut self.scale {
            enc.code(bit, p);
        }
    }
    #[inline]
    fn auxiliary(&mut self, bit: u32, p: u32) {
        self.refinements(bit, p);
        if let Some(enc) = self.latent.as_mut() {
            enc.code(bit, p);
        }
        if let Some(enc) = self.attention.as_mut() {
            enc.code(bit, p);
        }
    }
    fn four(&mut self, bit: u32, [plain, learned, attention, latent]: [u32; 4]) -> u32 {
        self.latent
            .as_mut()
            .expect("latent stream")
            .code(bit, latent);
        self.attention
            .as_mut()
            .expect("attention stream")
            .code(bit, attention);
        self.learned
            .as_mut()
            .expect("neural stream")
            .code(bit, learned);
        self.plain.code(bit, plain)
    }

    pub(super) fn committed(&self) -> usize {
        let n = self.plain.cost().0;
        let n = self.learned.as_ref().map_or(n, |e| n.min(e.cost().0));
        let n = self.attention.as_ref().map_or(n, |e| n.min(e.cost().0));
        let n = self.latent.as_ref().map_or(n, |e| n.min(e.cost().0));
        let n = self.lifting.as_ref().map_or(n, |e| n.min(e.cost().0));
        let n = self.chroma.as_ref().map_or(n, |e| n.min(e.cost().0));
        let n = self.scale.as_ref().map_or(n, |e| n.min(e.cost().0));
        let n = self.factor.as_ref().map_or(n, |e| n.min(e.cost().0));
        self.identity.as_ref().map_or(n, |e| n.min(e.cost().0))
    }
}

// A reference sample and its neighbours, all in the same coordinate
// system. For a translated patch these are taken at the same displacement.
#[derive(Clone, Copy)]
pub(super) struct Patch {
    pub(super) center: Pixel,
    pub(super) left: Pixel,
    pub(super) up: Pixel,
    pub(super) shifted: bool,
}
impl Patch {
    pub(super) fn at(data: &[u8], w: usize, i: usize, shifted: bool) -> Self {
        let px = |j: usize| data[4 * j..4 * j + 4].try_into().unwrap();
        Self {
            center: px(i),
            left: if i % w == 0 { [0; 4] } else { px(i - 1) },
            up: if i < w { [0; 4] } else { px(i - w) },
            shifted,
        }
    }
}
#[derive(Default, Clone, Copy)]
struct Guide {
    shape: usize,
    agree: usize,
    support: usize,
    moved: usize,
    reference: Pixel,
}
impl Guide {
    fn new(p: Patch, a: Pixel, b: Pixel) -> Self {
        let [s, l, u] = [p.center, p.left, p.up];
        let shape = usize::from(s == l) + 2 * usize::from(s == u) + 4 * usize::from(l == u);
        let agree = usize::from(a == l)
            + 2 * usize::from(b == u)
            + 4 * usize::from(s == a)
            + 8 * usize::from(s == b);
        let same_alpha = usize::from(a[3] == l[3]) + 2 * usize::from(b[3] == u[3]);
        let delta = usize::from(a[1].wrapping_sub(l[1]) == b[1].wrapping_sub(u[1]));
        Self {
            shape,
            agree,
            support: same_alpha + 4 * delta,
            moved: usize::from(p.shifted),
            reference: s,
        }
    }
}

// Signed Q5 log odds and Q12 weights. An independent logistic loss at
// each node allows online learning without storing earlier training data.
#[derive(Clone, Copy)]
struct Node([i16; 8]);
impl Node {
    #[inline]
    fn forward(&self, x: [i32; 8]) -> i32 {
        hidden(&self.0, &x)
    }
    #[inline]
    fn train<const SHIFT: i32>(&mut self, x: [i32; 8], err: i32) {
        update::<SHIFT, 8192, 8>(&mut self.0, &x, err);
    }
}
enum Route<'a> {
    Copy(&'a mut super::attention::Focus, usize),
    Residual(&'a mut super::latent::Model, usize, u32),
}
struct Network {
    first: Vec<[Node; 2]>,
    second: Vec<Node>,
    output: Vec<Node>,
    trust: [u32; 128],
}
impl Network {
    fn new() -> Self {
        let identity = Node([4096, 0, 0, 0, 0, 0, 0, 0]);
        Self {
            trust: [32768; 128],
            first: vec![[identity; 2]; 2048],
            second: vec![Node([2048, 1024, 1024, 0, 0, 0, 0, 0]); 1024],
            output: vec![Node([2048, 512, 512, 1024, 0, 0, 0, 0]); 128],
        }
    }
    #[inline]
    fn code<C: Codes, const FAST: bool>(
        &mut self,
        lut: &Tables,
        c: &mut C,
        bit: u32,
        plain: u32,
        gates: [usize; 3],
        a: [i32; 8],
        b: [i32; 8],
        focus: Option<Route<'_>>,
    ) -> u32 {
        let [i, j, k] = gates;
        let [one, two] = &mut self.first[i];
        let mid = &mut self.second[j];
        let head = &mut self.output[k];
        let prob = |s: i32| lut.prob[(512 + s) as usize] as i32;
        let squash = |s: i32| (prob(s) >> 9) - 64;
        let h = one.forward(a);
        let z = two.forward(b);
        let m = [a[0], h, z, squash(h), squash(z), a[1], b[1], 32];
        let u = mid.forward(m);
        let x = [a[0], h, z, u, squash(h), squash(z), squash(u), 32];
        let p = prob(head.forward(x));
        // Bayesian expert mixture. Keep a small floor for both experts
        // so a change of material can change which one is favoured.
        let mix = Mixture::new(self.trust[k], p as u32, plain);
        let learned = mix.prediction();
        let y = match focus {
            Some(Route::Copy(model, k)) => model.code(lut, c, bit, plain, learned, k),
            Some(Route::Residual(model, group, prefix)) => {
                model.residual(lut, c, bit, plain, learned, group, prefix)
            }
            None => c.predicted(bit, plain, learned),
        };
        self.trust[k] = mix.posterior(y);
        let target = (y as i32) << 16;
        if FAST {
            one.train::<3>(a, target - prob(h));
            two.train::<3>(b, target - prob(z));
            mid.train::<4>(m, target - prob(u));
            head.train::<5>(x, target - p);
        } else {
            one.train::<4>(a, target - prob(h));
            two.train::<4>(b, target - prob(z));
            mid.train::<5>(m, target - prob(u));
            head.train::<6>(x, target - p);
        }
        y
    }
}

const SLOTS: usize = 1 << 16;
#[derive(Clone, Copy)]
pub(super) struct Reference {
    pub(super) symbol: u8,
    rows: [usize; 2],
    base: usize,
}
pub(super) struct Predictor {
    pub(super) focus: Option<Box<super::attention::Focus>>,
    transitions: Vec<super::conditional::Cdf>,
    pub(super) mode: u8,
    guide: Option<Guide>,
    counts: Vec<u16>,
    colors: Vec<u16>,
    copy_model: Network,
    residual_model: Network,
    pub(super) decisions: [usize; 2],
}
impl Predictor {
    pub(super) fn new(mode: u8) -> Self {
        Self {
            focus: None,
            mode,
            guide: None,
            transitions: vec![
                super::conditional::Cdf::empty();
                if mode & RESIDUAL != 0 { 4096 } else { 0 }
            ],
            counts: vec![0; 8 * SLOTS],
            colors: vec![0; 8 * 4096],
            copy_model: Network::new(),
            residual_model: Network::new(),
            decisions: [0; 2],
        }
    }
    #[inline]
    pub(super) fn prepare(&mut self, patch: Option<Patch>, a: Pixel, b: Pixel) {
        self.guide = patch.map(|p| Guide::new(p, a, b));
    }
    #[inline]
    pub(super) fn reference(&self, j: usize, base: i32, gray: bool) -> Option<Reference> {
        let g = self
            .guide
            .filter(|g| self.mode & RESIDUAL != 0 && (g.moved != 0 || g.agree & 3 != 0))?;
        let s = g.reference[j];
        let k = j + 4 * usize::from(gray);
        // Absolute colour transfer, plus a second histogram conditioned on
        // local agreement. Both are queried in folded residual order.
        let rows = [
            k * 256 + s as usize,
            2048 + k * 256 + (g.agree & 3) * 64 + g.moved * 32 + (s >> 3) as usize,
        ];
        Some(Reference {
            symbol: super::encode(s, base),
            rows,
            base: base as usize,
        })
    }
    #[inline]
    pub(super) fn learn(&mut self, reference: Reference, actual: u8) {
        for i in reference.rows {
            self.transitions[i].learn(actual);
        }
    }
    #[inline]
    pub(super) fn copy<C: Codes>(
        &mut self,
        lut: &Tables,
        c: &mut C,
        bit: u32,
        logit: i32,
        k: usize,
        ctx: usize,
        eq: usize,
        run: usize,
        x: &[i32; 15],
    ) -> u32 {
        let p = lut.prob[(512 + logit) as usize] as u32;
        let Some(g) = self.guide.filter(|_| self.mode & COPY != 0) else {
            if let Some(focus) = self.focus.as_mut() {
                return focus.code(lut, c, bit, p, p, k);
            }
            return c.code(bit, p);
        };
        let t = g.shape + 8 * g.agree + 128 * g.moved;
        let f = k % 16;
        let set = k / 64;
        let event = (k / 32) * 16 + f;
        let inputs = [
            t + 256 * event,
            t + 256 * (eq + 64 * set),
            t + 256 * (run.min(7) + 8 * event),
            t + 256 * (g.support + 8 * f + 128 * set),
            g.shape + 8 * (g.support + 8 * k),
            t + 256 * (ctx / 36 + 9 * event),
            t + 256 * (ctx % 36 + 36 * set),
            event + 96 * (eq + 64 * (g.agree % 4)),
        ];
        let slots: [usize; 8] = std::array::from_fn(|i| {
            i * SLOTS + ((inputs[i] as u32).wrapping_mul(0x9e3779b9) >> 16) as usize
        });
        let v = slots.map(|s| lut.odds[self.counts[s] as usize] as i32);
        let a = [logit, v[0], v[1], v[2], v[3], v[4], v[5], v[6]];
        let b = [logit, v[7], x[0], x[3], x[4], x[10], x[12], x[14]];
        let gates = [event * 16 + g.agree, k / 32 * 128 + t % 128, event];
        let y = self.copy_model.code::<_, true>(
            lut,
            c,
            bit,
            p,
            gates,
            a,
            b,
            self.focus.as_deref_mut().map(|f| Route::Copy(f, k)),
        );
        for s in slots {
            self.counts[s] = lut.step[self.counts[s] as usize][y as usize];
        }
        self.decisions[0] += 1;
        y
    }
    #[inline]
    pub(super) fn region<C: Codes>(&mut self, c: &mut C, bit: u32, plain: u32, ctx: usize) -> u32 {
        let Some(g) = self.guide.filter(|_| self.mode & COPY != 0) else {
            return c.code(bit, plain);
        };
        let lut = super::tables();
        let id = ctx - 20;
        let event = 96 + id;
        let t = g.shape + 8 * g.agree;
        let rgb = (u32::from_le_bytes(g.reference).wrapping_mul(0x9e3779b9) >> 20) as usize;
        let inputs = [
            id * 128 + t,
            id * 16 + g.agree,
            id * 8 + g.support,
            id * 4096 + rgb,
            (id / 4) * 1024 + t + 128 * g.support,
            (id / 4) * 4096 + rgb,
            t + 128 * g.support,
            id * 256 + g.reference[3] as usize,
        ];
        let slots: [usize; 8] = std::array::from_fn(|i| {
            i * 4096 + ((inputs[i] as u32).wrapping_mul(0x9e3779b9) >> 20) as usize
        });
        let v = slots.map(|s| lut.odds[self.colors[s] as usize] as i32);
        let logit = lut.inverse[plain as usize] as i32;
        let a = [logit, v[0], v[1], v[2], v[3], v[4], v[5], v[6]];
        let b = [logit, v[7], v[1], v[2], v[4], v[5], v[6], 32];
        let gates = [event * 16 + g.agree, 768 + id * 16 + g.agree, event];
        let y = self
            .copy_model
            .code::<_, true>(lut, c, bit, plain, gates, a, b, None);
        for s in slots {
            self.colors[s] = lut.step[self.colors[s] as usize][y as usize];
        }
        self.decisions[0] += 1;
        y
    }
    #[inline]
    pub(super) fn residual<C: Codes>(
        &mut self,
        lut: &Tables,
        c: &mut C,
        bit: u32,
        plain: u32,
        logit: i32,
        group: usize,
        shift: usize,
        match_ref: i32,
        reference: Reference,
        prefix: u32,
        x: &[i32; super::N],
    ) -> u32 {
        let g = self.guide.expect("active reference");
        let channel = group / 32;
        let id = channel * 8 + shift;
        let quality = (g.agree % 4) + 4 * g.moved;
        let calibrated = lut.inverse[plain as usize] as i32;
        let start = ((prefix as usize) << (shift + 1)) - 256;
        let [u, v] = reference
            .rows
            .map(|i| self.transitions[i].vote(reference.base, start, 1 << shift, lut));
        let a = [calibrated, u, match_ref, v, x[4], x[13], x[16], x[17]];
        let b = [calibrated, v, u, x[20], x[24], x[25], x[18], logit];
        let gates = [id * 32 + group % 32, id * 8 + quality, id];
        self.decisions[1] += 1;
        let route = self
            .focus
            .as_mut()
            .and_then(|f| f.latent.as_deref_mut())
            .map(|m| Route::Residual(m, group, prefix));
        self.residual_model
            .code::<_, false>(lut, c, bit, plain, gates, a, b, route)
    }
}
