//! MLC 12. Integer predictions modulo 256, followed by exact exceptions.
//! The decoder only evaluates bounded formulas. Fitting is encoder-only.
use super::{bits, code_ref, motion, regions, templates, Coder, Enc, Img, Job, VecDeque};
type Pixel = [u8; 4];
const MAX_TILE: usize = 8192;
const MAX_PERIOD: usize = 256;
const PROBABILITY: u32 = 2048;

pub(super) fn marker<C: Coder>(c: &mut C, is_pattern: bool) -> bool {
    c.code(u32::from(is_pattern), PROBABILITY) != 0
}

fn supported(img: &Img) -> bool {
    img.w.min(img.h) >= 3 && img.w.max(img.h) <= 16384 && (64..=4194304).contains(&(img.w * img.h))
}

fn mode(values: impl Iterator<Item = u8>) -> u8 {
    let mut counts = [0u32; 256];
    let mut best = 0;
    for v in values {
        counts[v as usize] += 1;
        if counts[v as usize] > counts[best] {
            best = v as usize;
        }
    }
    best as u8
}

#[derive(Default)]
enum Formula {
    #[default]
    Empty,
    Polynomial([Pixel; 6]),
    Tile {
        w: usize,
        h: usize,
        dx: Pixel,
        dy: Pixel,
        seed: Vec<Pixel>,
    },
}

fn basis(x: usize, y: usize) -> [usize; 6] {
    [1, x, y, x * (x.saturating_sub(1)) / 2, x * y, y * (y.saturating_sub(1)) / 2]
}

impl Formula {
    fn predict(&self, x: usize, y: usize) -> Pixel {
        match self {
            Self::Polynomial(c) => {
                let b = basis(x, y);
                std::array::from_fn(|k| (0..6).fold(0u8, |s, j| s.wrapping_add(c[j][k].wrapping_mul(b[j] as u8))))
            }
            Self::Tile { w, h, dx, dy, seed } => std::array::from_fn(|k| {
                (seed[(y % h) * w + x % w][k])
                    .wrapping_add(dx[k].wrapping_mul((x / w) as u8))
                    .wrapping_add(dy[k].wrapping_mul((y / h) as u8))
            }),
            Self::Empty => unreachable!(),
        }
    }
}

fn fit(img: &Img) -> Formula {
    let (w, h) = (img.w, img.h);
    let n = (w - 2) * (h - 2);
    let points = || {
        (0..n.min(1024)).map(|i| {
            let p = i * n / n.min(1024);
            p / (w - 2) * w + p % (w - 2)
        })
    };
    let mut c = [[0; 4]; 6];
    for (k, v) in img.v.iter().enumerate() {
        let d = |i: usize, s: usize| v[i + s].wrapping_sub(v[i]);
        let xx = mode(points().map(|i| d(i + 1, 1).wrapping_sub(d(i, 1))));
        let xy = mode(points().map(|i| d(i + w, 1).wrapping_sub(d(i, 1))));
        let yy = mode(points().map(|i| d(i + w, w).wrapping_sub(d(i, w))));
        let ax = mode(points().map(|i| {
            d(i, 1)
                .wrapping_sub(xx.wrapping_mul((i % w) as u8))
                .wrapping_sub(xy.wrapping_mul((i / w) as u8))
        }));
        let ay = mode(points().map(|i| {
            d(i, w)
                .wrapping_sub(xy.wrapping_mul((i % w) as u8))
                .wrapping_sub(yy.wrapping_mul((i / w) as u8))
        }));
        let a = [0, ax, ay, xx, xy, yy];
        let bias = mode(points().map(|i| {
            let b = basis(i % w, i / w);
            (1..6).fold(v[i], |s, j| s.wrapping_sub(a[j].wrapping_mul(b[j] as u8)))
        }));
        c[0][k] = bias;
        for j in 1..6 {
            c[j][k] = a[j];
        }
    }
    Formula::Polynomial(c)
}

// A lag must predict all four channels at the same time. A repeated flat
// background alone is not evidence for a period.
fn period(img: &Img, vertical: bool) -> Option<(usize, Pixel)> {
    let (major, minor, stride) = if vertical { (img.h, img.w, img.w) } else { (img.w, img.h, 1) };
    let mut best = None;
    let mut score = 0;
    for lag in 1..=MAX_PERIOD.min(major / 2) {
        let n = (major - lag) * minor;
        let count = n.min(192);
        let delta = |j: usize| {
            let p = (j * n + n / 3) / count;
            let i = if vertical {
                p
            } else {
                p / (major - lag) * img.w + p % (major - lag)
            };
            let a = img.pixel(i);
            let b = img.pixel(i + stride * lag);
            std::array::from_fn::<_, 4, _>(|k| b[k].wrapping_sub(a[k]))
        };
        let mut cand = [0; 4];
        let mut votes = 0;
        for i in 0..count {
            let d = delta(i);
            if votes == 0 {
                cand = d;
            }
            if cand == d {
                votes += 1
            } else {
                votes -= 1
            }
        }
        let same = (0..count).filter(|&i| delta(i) == cand).count();
        if same * 4 < count * 3 {
            continue;
        }
        let gain = same * 1024 / count - lag * 128 / major;
        if gain > score {
            score = gain;
            best = Some((lag, cand));
            if same == count {
                break;
            }
        }
    }
    best
}

fn tile(img: &Img, job: &Job) -> Result<Option<Formula>, String> {
    let (w, dx) = period(img, false).unwrap_or((img.w, [0; 4]));
    let (h, dy) = period(img, true).unwrap_or((img.h, [0; 4]));
    if w * h > MAX_TILE || w * h * 2 > img.w * img.h {
        return Ok(None);
    }
    let mut seed = Vec::with_capacity(w * h);
    for y in 0..h {
        if y % 16 == 0 {
            job.check()?;
        }
        for x in 0..w {
            // Majority of drift-corrected repeats, even if the first tile is damaged.
            let mut best = [0; 4];
            let mut votes = 0;
            for j in (y..img.h).step_by(h) {
                for i in (x..img.w).step_by(w) {
                    let px = img.pixel(j * img.w + i);
                    let p = std::array::from_fn(|k| {
                        px[k]
                            .wrapping_sub(dx[k].wrapping_mul((i / w) as u8))
                            .wrapping_sub(dy[k].wrapping_mul((j / h) as u8))
                    });
                    if votes == 0 {
                        best = p;
                    }
                    if best == p {
                        votes += 1
                    } else {
                        votes -= 1
                    }
                }
            }
            seed.push(best);
        }
    }
    Ok(Some(Formula::Tile { w, h, dx, dy, seed }))
}

fn parameter<C: Coder>(c: &mut C, p: Pixel) -> Pixel {
    p.map(|v| {
        if c.code(u32::from(v != 0), 16384) == 0 {
            0
        } else {
            bits(c, v as u32, 8) as u8
        }
    })
}

fn params<C: Coder>(c: &mut C, img: &Img, f: &Formula) -> Result<Formula, String> {
    let periodic = matches!(f, Formula::Tile { .. });
    if c.code(u32::from(periodic), 32768) == 0 {
        let a = if let Formula::Polynomial(a) = f { *a } else { [[0; 4]; 6] };
        return Ok(Formula::Polynomial(a.map(|p| parameter(c, p))));
    }
    let (w, h, dx, dy, seed) = match f {
        Formula::Tile { w, h, dx, dy, seed } => (*w, *h, *dx, *dy, seed.as_slice()),
        _ => (1, 1, [0; 4], [0; 4], &[][..]),
    };
    let w = bits(c, (w - 1) as u32, 14) as usize + 1;
    let h = bits(c, (h - 1) as u32, 14) as usize + 1;
    if w > img.w || h > img.h || w * h > MAX_TILE || w * h * 2 > img.w * img.h {
        return Err("规律图周期尺寸越界".into());
    }
    let dx = parameter(c, dx);
    let dy = parameter(c, dy);
    let seed = (0..w * h)
        .map(|i| seed.get(i).copied().unwrap_or_default().map(|v| bits(c, v as u32, 8) as u8))
        .collect();
    Ok(Formula::Tile { w, h, dx, dy, seed })
}

#[derive(Clone, Copy)]
struct Count([u32; 2]);
impl Count {
    fn flag<C: Coder>(&mut self, c: &mut C, bit: bool) -> bool {
        let b = c.code(u32::from(bit), self.0[1] * 65536 / (self.0[0] + self.0[1])) as usize;
        self.0[b] += 1;
        if self.0[0] + self.0[1] >= 16384 {
            self.0 = self.0.map(|n| n.div_ceil(2));
        }
        b != 0
    }
}

fn exceptions<C: Coder>(c: &mut C, img: &mut Img, f: &Formula, encode: bool, job: &Job) -> Result<usize, String> {
    let mut flags = [Count([32, 1]); 4];
    let mut changed = [Count([1, 1]); 4];
    let mut tree = [[Count([1, 1]); 256]; 4];
    let mut n = 0;
    let mut top = vec![false; img.w];
    for y in 0..img.h {
        if y % 16 == 0 {
            job.check()?;
        }
        let mut left = false;
        for (x, above) in top.iter_mut().enumerate() {
            let i = y * img.w + x;
            let mut px = f.predict(x, y);
            let value = img.pixel(i);
            let ctx = usize::from(left) + 2 * usize::from(*above);
            left = flags[ctx].flag(c, px != value);
            *above = left;
            if left {
                n += 1;
                for k in 0..4 {
                    if changed[k].flag(c, px[k] != value[k]) {
                        let diff = value[k].wrapping_sub(px[k]);
                        let mut node = 1;
                        for b in (0..8).rev() {
                            node = 2 * node + usize::from(tree[k][node].flag(c, (diff >> b) & 1 != 0));
                        }
                        px[k] = px[k].wrapping_add(node as u8);
                    }
                }
            }
            if !encode {
                for (v, t) in img.v.iter_mut().zip(px) {
                    v[i] = t;
                }
            }
        }
    }
    Ok(n)
}

pub(super) fn decode<C: super::deferred::ImageCoder>(c: &mut C, img: &mut Img, job: &Job) -> Result<(), String> {
    if !supported(img) {
        return Err("规律图尺寸越界".into());
    }
    if c.code(0, 16384) != 0 {
        grid_code(c, img, None, job)?;
        return Ok(());
    }
    let f = params(c, img, &Formula::Empty)?;
    exceptions(c, img, &f, false, job)?;
    Ok(())
}

#[derive(Clone)]
pub(super) struct Grid {
    pub x: Vec<u8>,
    pub y: Vec<u8>,
}

impl Grid {
    fn estimate(img: &Img, job: &Job) -> Result<Option<Self>, String> {
        if img.w.min(img.h) < 64 || img.w * img.h < 16384 {
            return Ok(None);
        }
        let mut cols = vec![0u32; img.w];
        let mut rows = vec![0u32; img.h];
        let mut total = 0;
        for y in 1..img.h {
            if y % 64 == 0 {
                job.check()?;
            }
            for x in 1..img.w {
                let p = y * img.w + x;
                if img.v[0][p] != 255 {
                    return Ok(None);
                }
                let mut dx = 0;
                let mut dy = 0;
                for v in &img.v[1..] {
                    dx += v[p].abs_diff(v[p - 1]) as u32;
                    dy += v[p].abs_diff(v[p - img.w]) as u32;
                }
                cols[x] += dx;
                rows[y] += dy;
                total += usize::from(dx > 0 && dy > 0);
            }
        }
        if total * 4 < img.w * img.h * 3 {
            return Ok(None);
        }
        fn classify(v: Vec<u32>) -> Option<Vec<u8>> {
            let mut sorted = v[1..].to_vec();
            sorted.sort_unstable();
            let n = sorted.len();
            let lo = sorted[n / 4];
            let hi = sorted[3 * n / 4];
            if lo == 0 || 4 * hi < 5 * lo {
                return None;
            }
            Some(
                v.into_iter()
                    .map(|d| {
                        if d < (lo + sorted[n / 2]) / 2 {
                            0
                        } else if d < hi {
                            1
                        } else if d < 2 * hi {
                            2
                        } else {
                            3
                        }
                    })
                    .collect(),
            )
        }
        Ok(classify(cols).zip(classify(rows)).map(|(x, y)| Grid { x, y }))
    }
}

// The dense predictor uses a fresh adaptive model with an empty reference window.
// Its residual workspace must not leak into the outer stream.
fn grid_code<C: super::deferred::ImageCoder>(c: &mut C, img: &mut Img, grid: Option<Grid>, job: &Job) -> Result<usize, String> {
    let encode = grid.is_some();
    let mut g = grid.unwrap_or_else(|| Grid {
        x: vec![0; img.w],
        y: vec![0; img.h],
    });
    for v in g.x.iter_mut().chain(g.y.iter_mut()) {
        *v = bits(c, *v as u32, 2) as u8;
    }
    let mut model = super::Model::<{ super::CONTEXTS }>::new(super::ModelKind::Adaptive);
    model.grid = Some(g);
    model.experts = super::prediction::Experts::new(127);
    model.sharing = super::shared::Sharing::new(127);
    super::code_image(&mut model, c, img, &VecDeque::new(), false, encode, job, None)?;
    let edits = if encode {
        (0..img.w * img.h).filter(|&p| img.r.iter().any(|v| v[p] != 0)).count()
    } else {
        0
    };
    for v in &mut img.r {
        v.fill(0);
    }
    Ok(edits)
}

pub(super) struct Trial {
    pub enc: Enc,
    pub kind: &'static str,
    pub changed: usize,
}

pub(super) fn search(start: &Enc, img: &mut Img, window: &VecDeque<Img>, job: &Job) -> Result<Option<Trial>, String> {
    if !supported(img) || !job.patterns() {
        return Ok(None);
    }
    job.check()?;
    let mut best: Option<Trial> = None;
    let n = img.w * img.h;
    let count = n.min(512);
    let poly = fit(img);
    let periodic = tile(img, job)?;
    let mut attempt = |formula: Formula, kind| -> Result<(), String> {
        let good = (0..count)
            .filter(|&i| {
                let p = i * n / count;
                img.pixel(p) == formula.predict(p % img.w, p / img.w)
            })
            .count();
        if good * 4 < count * 3 {
            return Ok(());
        }
        let mut enc = start.fork();
        templates::signal(&mut enc, templates::Plan::default(), img, window)?;
        motion::signal(&mut enc, None, window)?;
        code_ref(&mut enc, regions::affine::MODE);
        marker(&mut enc, true);
        enc.code(0, 16384);
        params(&mut enc, img, &formula)?;
        let changed = exceptions(&mut enc, img, &formula, true, job)?;
        if best.as_ref().is_none_or(|b| enc.cost() < b.enc.cost()) {
            best = Some(Trial { enc, kind, changed });
        }
        Ok(())
    };
    attempt(poly, "polynomial")?;
    if let Some(f) = periodic {
        attempt(f, "period")?;
    }
    if best.is_none() {
        if let Some(g) = Grid::estimate(img, job)? {
            let mut enc = start.fork();
            templates::signal(&mut enc, templates::Plan::default(), img, window)?;
            motion::signal(&mut enc, None, window)?;
            code_ref(&mut enc, regions::affine::MODE);
            marker(&mut enc, true);
            enc.code(1, 16384);
            let changed = grid_code(&mut enc, img, Some(g), job)?;
            if std::env::var_os("MILC_PATTERN_TRACE").is_some() {
                eprintln!("grid trial {}", enc.cost().0);
            }
            best = Some(Trial {
                enc,
                kind: "grid",
                changed,
            });
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ac::Dec;
    use crate::pixcodec::{Decoder, Encoder, PATTERN_TAG};

    fn make(w: usize, h: usize, f: &Formula) -> Img {
        let mut im = Img::new(w, h);
        for i in 0..w * h {
            for (v, z) in im.v.iter_mut().zip(f.predict(i % w, i / w)) {
                v[i] = z;
            }
        }
        im
    }

    fn example() -> Formula {
        Formula::Polynomial([
            [0, 8, 220, 2],
            [0, 2, 37, 1],
            [0, 3, 5, 6],
            [0, 9, 70, 213],
            [0, 18, 61, 4],
            [0, 153, 20, 0],
        ])
    }

    fn periodic() -> Formula {
        Formula::Tile {
            w: 7,
            h: 11,
            dx: [0, 23, 4, 7],
            dy: [0, 8, 0, 253],
            seed: (0..77).map(|i| super::super::mix(i + 38).to_le_bytes()).collect(),
        }
    }

    #[test]
    fn detect_formulas_recover_seed_and_sparse_exceptions() {
        for (f, name) in [(example(), "polynomial"), (periodic(), "period")] {
            let mut img = make(77, 91, &f);
            for i in [0, 3, 90, 7006] {
                img.v[3][i] ^= 87;
            }
            let trial = search(&Enc::new(), &mut img, &VecDeque::new(), &Job::new()).unwrap().unwrap();
            assert_eq!((trial.kind, trial.changed), (name, 4));
            assert!(trial.enc.cost().0 < 390);
            let mut job = Job::new();
            job.set_patterns(false);
            assert!(search(&Enc::new(), &mut img, &VecDeque::new(), &job).unwrap().is_none());
        }
    }

    #[test]
    fn formulas_in_mixed_stream_and_hidden_colours() {
        let job = Job::new();
        let mut enc = Encoder::new(false);
        let mut a = make(61, 55, &example());
        a.v[2][0] = 144;
        let mut b = make(64, 73, &periodic());
        b.v[3][60] = 105;
        let inputs = [
            a.to_rgba(),
            b.to_rgba(),
            make(
                23,
                29,
                &Formula::Tile {
                    w: 23,
                    h: 29,
                    dx: [0; 4],
                    dy: [0; 4],
                    seed: (0..23 * 29).map(|i| super::super::mix(i + 79).to_le_bytes()).collect(),
                },
            )
            .to_rgba(),
            b.to_rgba(),
        ];
        for image in &inputs {
            enc.add(image, &job).unwrap();
        }
        let bytes = enc.finish();
        assert!(bytes.starts_with(PATTERN_TAG));
        let mut dec = Decoder::new(&bytes).unwrap();
        for im in &inputs {
            assert_eq!(dec.next(im.w, im.h, &job).unwrap().px, im.px);
        }
        dec.finish().unwrap();
    }

    #[test]
    fn grid_is_reversible_and_does_not_leak_residuals() {
        let mut img = make(36, 29, &periodic());
        let g = Grid { x: (0..36).map(|x| x%4).collect(), y: (0..29).map(|y| y%4).collect() };
        let expect = img.v.clone();
        let job = Job::new();
        let mut enc = Enc::new();
        grid_code(&mut enc, &mut img, Some(g), &job).unwrap();
        let data = enc.finish();
        let mut dec = Dec::new(&data);
        let mut dst = Img::new(36, 29);
        grid_code(&mut dec, &mut dst, None, &job).unwrap();
        assert!(dec.complete());
        assert_eq!(dst.v, expect);
        assert_eq!(dst.r, img.r);
        assert!(img.r.iter().flatten().all(|&v| v==0));
    }

    #[test]
    fn reject_impossible_tile_before_allocating() {
        let mut enc = Enc::new();
        enc.code(0, 16384);
        enc.code(1, 32768);
        bits(&mut enc, 16383, 14);
        bits(&mut enc, 16383, 14);
        let data = enc.finish();
        assert!(decode(&mut Dec::new(&data), &mut Img::new(64, 64), &Job::new()).is_err());
    }
}
