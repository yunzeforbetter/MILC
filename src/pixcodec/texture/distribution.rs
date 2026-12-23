//! Full-byte priors. Each row is a categorical measure on the 256 possible
//! values, rotated by a predictor. Query its CDF only at visited boundaries.
//! The optional second lift has state shared across the images of one shard.
use super::{bin, learn, med, Head, Img, Interval, Patch, Row};

#[derive(Clone)]
pub(super) struct Direct {
    bins: Vec<Row>,
    paths: [Interval<u32>; 3],
    rows: [usize; 3],
    shifts: [u8; 3],
    head: Head,
    group: usize,
    class: usize,
    scale: f32,
    guide: f32,
    atlas: Option<Box<Atlas>>,
    conditional: Option<Box<Conditional>>,
}

#[derive(Default, Clone, Copy)]
struct Cell {
    sum: i32,
    n: i32,
}
impl Cell {
    fn location(self) -> i32 {
        self.sum / (self.n + 4)
    }
    fn add(&mut self, e: i32) {
        if self.n >= 128 {
            self.n /= 2;
            self.sum /= 2;
        }
        self.n += 1;
        self.sum += e.clamp(-48, 48);
    }
}

// Triangular integer coupling, modulo 256. G is reconstructed before R,
// and G and R before B. Past pixels and previous images are side information
// at both ends. The CDF of the latent is pulled back to the original byte
// order for the common arithmetic coder, so no latent copy is transmitted.
#[derive(Clone)]
struct Conditional {
    context: usize,
}
impl Conditional {
    const CONTEXTS: usize = 512;
    fn new() -> Self {
        Self { context: 0 }
    }
    fn prepare(&mut self, p: Patch) {
        // Patch is already the causal state shared by the encoder and
        // decoder. Do not read the current source pixel here.
        self.context = ((p.plane.min(3) * 128) + p.activity.min(7) * 8
            + bin(i32::from(p.guide).abs()).min(7)) & (Self::CONTEXTS - 1);
    }
    fn predict(&self, bit: usize, fallback: u32) -> u32 {
        // Keep the formal archive candidate identical until the full causal
        // table has a replay proof. The context is still recorded for the
        // standalone table builder and future candidate experiments.
        let _ = (self.context, bit);
        fallback
    }
    fn observe(&mut self, _value: u8) {}

}

#[derive(Clone)]
struct Atlas {
    gamut: super::gamut::Gamut,
    posterior: [[f32; 3]; 32],
    last: [u32; 3],
    at: usize,
    cells: Vec<Cell>,
    hist: Vec<Row>,
    paths: [Interval<u32>; 2],
    head: Head,
    key: usize,
    rows: [usize; 2],
    location: u8,
    lift: u8,
    delta: i32,
    confidence: f32,
}
impl Atlas {
    fn new() -> Self {
        Self {
            gamut: Default::default(),
            posterior: [[0.3, 0.3, 0.4]; 32],
            last: [0; 3],
            at: 0,
            cells: vec![Cell::default(); 4 * 8 * 16 * 8 * 4],
            hist: vec![Row::new(); 2 * 4 * 8 * 16],
            paths: [Interval::default(); 2],
            head: Head::new(),
            key: 0,
            rows: [0; 2],
            location: 0,
            lift: 0,
            delta: 0,
            confidence: 0.,
        }
    }
    fn forward(&self, x: u8) -> u8 {
        x.wrapping_sub(self.location).wrapping_sub(self.lift)
    }
    #[cfg(test)]
    fn inverse(&self, z: u8) -> u8 {
        z.wrapping_add(self.lift).wrapping_add(self.location)
    }
    fn prepare(
        &mut self,
        p: Patch,
        centre: u8,
        bucket: usize,
        guide: i32,
        phase: usize,
        level: usize,
    ) {
        let k = p.plane;
        let signed = |e: i32| {
            if e == 0 {
                0
            } else {
                1 + usize::from(e < 0) * 7 + bin(e.abs()).min(6)
            }
        };
        let g = signed(guide);
        let slope = i32::from(p.shape[0]) + i32::from(p.shape[1]) - i32::from(p.shape[2]);
        let dir = usize::from(slope < 0) + 2 * usize::from(p.shape[0] < p.shape[1]);
        self.key = (((k * 8 + bucket / 2) * 16 + g) * 8 + level) * 4 + dir;
        let cell = self.cells[self.key];
        self.delta = cell.location();
        self.location = centre;
        self.lift = self.delta as u8;
        self.confidence = cell.n as f32 / (cell.n + 16) as f32;
        let band = (k * 8 + bucket / 2) * 16;
        self.rows = [band + g, 512 + band + phase];
        self.paths = [Interval::default(); 2];
    }
    fn predict(
        &mut self,
        group: usize,
        plain: u32,
        class: usize,
        base: usize,
        prior: u32,
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> u32 {
        let shift = self.location.wrapping_add(self.lift);
        let [a, b] = std::array::from_fn(|j| {
            self.hist[self.rows[j]].vote(&mut self.paths[j], base, shift, bit, cur, st) * 0.32
        });
        let l = st[(prior >> 4) as usize] * 0.32;
        let c = self.confidence;
        let d = self.delta as f32 / (self.delta.abs() + 2) as f32;
        let [photo, jpeg] = self.gamut.features(base, bit, cur);
        self.at = group + bit;
        let flow = self.head.predict(
            self.at,
            class,
            prior,
            [
                a * 0.5,
                b * 0.5,
                l * 0.5,
                photo * 2.,
                jpeg * 2.,
                c * d * 0.5,
                photo.abs() * l,
                0.5,
            ],
        );
        self.last = [plain, prior, flow];
        let mut sum = 0.;
        for (w, v) in self.posterior[self.at].iter().zip(self.last) {
            sum += w * v as f32;
        }
        ((sum + 0.5) as u32).clamp(1, 65535)
    }
    fn update(&mut self, bit: u32) {
        self.head.update(bit);
        // Mix in probability space. A weak generator can lose its weight
        // without making later images in the shard permanently unreachable.
        let weights = &mut self.posterior[self.at];
        let mut total = 0.;
        for (w, p) in weights.iter_mut().zip(self.last) {
            *w *= if bit == 1 { p } else { 65536 - p } as f32;
            total += *w;
        }
        for w in weights {
            *w = (*w / total) * (1. - 1. / 65536.) + 1. / 196608.;
        }
    }
    fn observe(&mut self, v: u8) {
        let z = self.forward(v);
        for i in self.rows {
            learn(&mut self.hist[i], z);
        }
        self.cells[self.key].add(i32::from(v) - i32::from(self.location));
    }
}

impl Direct {
    pub(super) fn new(atlas: bool, conditional: bool) -> Self {
        Self {
            bins: vec![Row::new(); 3 * 4 * 16 * 8],
            paths: [Interval::default(); 3],
            rows: [0; 3],
            shifts: [0; 3],
            head: Head::new(),
            group: 0,
            class: 0,
            scale: 0.,
            guide: 0.,
            atlas: atlas.then(|| Box::new(Atlas::new())),
            conditional: conditional.then(|| Box::new(Conditional::new())),
        }
    }
    pub(super) fn prepare(
        &mut self,
        img: &Img,
        x: usize,
        y: usize,
        p: Patch,
        estimate: Option<(u8, usize)>,
    ) {
        let k = p.plane;
        let (centre, bucket) = estimate.unwrap_or((p.anchor.clamp(0, 255) as u8, p.activity * 2));
        let pos = y * img.w + x;
        // Cross-channel errors are available even if an earlier sample
        // was copied from a template and skipped probability modelling.
        let error = |plane: usize| {
            if x == 0 || y == 0 {
                return 0;
            }
            let v = |i: usize| {
                i32::from(img.v[plane][i])
                    - if plane == 2 {
                        i32::from(img.v[1][i])
                    } else {
                        0
                    }
            };
            v(pos) - med(v(pos - 1), v(pos - img.w), v(pos - img.w - 1))
        };
        let slope = i32::from(p.shape[0]) + i32::from(p.shape[1]) - i32::from(p.shape[2]);
        let guide = match k {
            2 => error(1),
            3 => error(2),
            _ => slope,
        };
        let level = bin((i32::from(p.shape[0]) - i32::from(p.shape[4])).abs()
            + (i32::from(p.shape[1]) - i32::from(p.shape[5])).abs());
        let phase = (x & 3) + 4 * (y & 3);
        let band = (k * 16 + bucket) * 8;
        let green = if k == 3 { error(1) } else { guide };
        self.rows = [
            band + bin(guide.abs()),
            512 + band + level,
            1024 + band
                + if k >= 2 {
                    bin(green.abs())
                } else {
                    usize::from(x % 8 == 0) * 4
                        + usize::from(y % 8 == 0) * 2
                        + usize::from(slope < 0)
                },
        ];
        self.shifts = [
            centre,
            centre,
            (i32::from(p.anchor) + slope).clamp(0, 255) as u8,
        ];
        self.paths = [Interval::default(); 3];
        self.group = k * 8;
        self.class = bucket;
        self.scale = (bin(guide.abs()) as f32 - bucket as f32 * 0.5) * 0.32;
        self.guide = guide as f32 / (guide.abs() + 3) as f32;
        if let Some(m) = &mut self.atlas {
            m.prepare(p, centre, bucket, guide, phase, level);
            m.gamut.prepare(img, x, y, k);
        }
        if let Some(m) = &mut self.conditional {
            m.prepare(p);
        }
    }
    pub(super) fn predict(
        &mut self,
        base: usize,
        prior: u32,
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> [u32; 3] {
        let [a, b, c] = std::array::from_fn(|j| {
            self.bins[self.rows[j]].vote(&mut self.paths[j], base, self.shifts[j], bit, cur, st)
                * 0.32
        });
        let l = st[(prior >> 4) as usize] * 0.32;
        let f = self.head.predict(
            self.group + bit,
            self.class,
            prior,
            [a, b, c, l, l * self.scale, self.scale, self.guide, 1.],
        );
        let g = self.atlas.as_mut().map_or(f, |m| {
            m.predict(self.group, prior, self.class, base, f, bit, cur, st)
        });
        let c = self.conditional.as_ref().map_or(g, |m| m.predict(bit, g));
        [f, g, c]
    }
    pub(super) fn update(&mut self, bit: u32) {
        self.head.update(bit);
        if let Some(m) = &mut self.atlas {
            m.update(bit);
        }

    }
    pub(super) fn observe(&mut self, v: u8) {
        for (row, centre) in self.rows.into_iter().zip(self.shifts) {
            learn(&mut self.bins[row], v.wrapping_sub(centre));
        }
        if let Some(m) = &mut self.atlas {
            m.observe(v);
        }
        if let Some(m) = &mut self.conditional {
            m.observe(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn integer_coupling_is_bijective_after_learning_and_decay() {
        let mut a = Atlas::new();
        for i in 0..900 {
            let c = if i < 450 { 0 } else { 255 };
            a.prepare(Patch::default(), c, 0, 0, 0, 0);
            for x in 0..=255 {
                assert_eq!(a.inverse(a.forward(x)), x);
            }
            a.observe(127);
            if i == 300 {
                assert!(a.delta > 0);
            }
        }
        assert!(a.delta < 0);
    }
}
