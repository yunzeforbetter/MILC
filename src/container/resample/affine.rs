//! Encoder-only search. The decoder uses only integer coordinates and the
//! serialized inverse map, so search precision cannot affect reconstruction.
use super::{dims, pixel, premul, straight, take, Job, RgbaImage, BAD};

const Q: i64 = 1 << 20;
#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Map {
    rect: [u16; 4],
    coeff: [i32; 6],
    nearest: bool,
    cubic: bool,
}
// Separable cubic convolution, with slope at each knot given by the
// difference of its neighbours. Both passes retain 20 fractional bits.
fn cubic(src: &RgbaImage, u: i64, v: i64) -> [u8; 4] {
    fn interp([a, b, c, d]: [i64; 4], t: i64) -> i64 {
        let slope = c - a;
        let second = 2 * a - 2 * b + c - d;
        let third = b - a - c + d;
        b + t * (slope + t * (second + t * third / Q) / Q) / Q
    }
    let i = u.div_euclid(Q);
    let j = v.div_euclid(Q);
    let rows: [[i64; 4]; 4] = std::array::from_fn(|y| {
        let r = (j + y as i64 - 1).clamp(0, src.h as i64 - 1) as usize;
        let p: [[u8; 4]; 4] = std::array::from_fn(|x| {
            let col = (i + x as i64 - 1).clamp(0, src.w as i64 - 1) as usize;
            premul(pixel(src, col, r))
        });
        std::array::from_fn(|k| interp(p.map(|px| px[k] as i64 * Q), u.rem_euclid(Q)))
    });
    straight(std::array::from_fn(|k| {
        (interp(rows.map(|row| row[k]), v.rem_euclid(Q)) / Q).clamp(0, 255) as u8
    }))
}
impl Map {
    pub(super) fn put(self, out: &mut Vec<u8>) {
        for x in self.rect {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.coeff {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.push(if self.cubic { 2 } else { self.nearest as u8 });
    }
    pub(super) fn read(input: &mut &[u8]) -> Result<Self, String> {
        let mut map = Map::default();
        for x in &mut map.rect {
            *x = u16::from_le_bytes(take(input, 2)?.try_into().unwrap());
        }
        for x in &mut map.coeff {
            *x = i32::from_le_bytes(take(input, 4)?.try_into().unwrap());
        }
        map.nearest = match take(input, 1)?[0] {
            0 => false,
            1 => true,
            2 => {
                map.cubic = true;
                false
            }
            _ => return Err(BAD.into()),
        };
        Ok(map)
    }
    fn sample(self, src: &RgbaImage, x: usize, y: usize) -> [u8; 4] {
        let [x0, y0, x1, y1] = self.rect.map(i64::from);
        let [a, b, c, d, tx, ty] = self.coeff.map(i64::from);
        let dx = 2 * x as i64 + 1 - x0 - x1;
        let dy = 2 * y as i64 + 1 - y0 - y1;
        let u = ((x0 + x1 - 1) * Q + a * dx + b * dy).div_euclid(2) + tx;
        let v = ((y0 + y1 - 1) * Q + c * dx + d * dy).div_euclid(2) + ty;
        let (w, h) = (src.w as i64, src.h as i64);
        if u < -Q / 2 || v < -Q / 2 || u >= w * Q - Q / 2 || v >= h * Q - Q / 2 {
            return [0; 4];
        }
        if self.nearest {
            return pixel(src, ((u + Q / 2) / Q) as usize, ((v + Q / 2) / Q) as usize);
        }
        if self.cubic {
            return cubic(src, u, v);
        }
        let (u, v) = (u.clamp(0, (w - 1) * Q), v.clamp(0, (h - 1) * Q));
        let (i, j) = ((u / Q) as usize, (v / Q) as usize);
        let (i1, j1) = ((i + 1).min(w as usize - 1), (j + 1).min(h as usize - 1));
        let (fx, fy) = (u % Q, v % Q);
        let aa = premul(pixel(src, i, j));
        let ab = premul(pixel(src, i1, j));
        let ba = premul(pixel(src, i, j1));
        let bb = premul(pixel(src, i1, j1));
        straight(std::array::from_fn(|k| {
            let row = |p: u8, r: u8| i64::from(p) * (Q - fx) + i64::from(r) * fx;
            ((row(aa[k], ab[k]) * (Q - fy) + row(ba[k], bb[k]) * fy) / (Q * Q)) as u8
        }))
    }
    #[cfg(test)]
    pub(super) fn draw(self, src: &RgbaImage, job: &Job) -> Result<RgbaImage, String> {
        Maps::one(self).draw(src, job)
    }
    fn draw_into(self, src: &RgbaImage, out: &mut RgbaImage, job: &Job) -> Result<(), String> {
        let [l, t, r, b] = self.rect.map(usize::from);
        if l >= r || t >= b || r > src.w as usize || b > src.h as usize {
            return Err(BAD.into());
        }
        for y in t..b {
            job.check()?;
            for x in l..r {
                let i = 4 * (y * src.w as usize + x);
                out.px[i..i + 4].copy_from_slice(&self.sample(src, x, y));
            }
        }
        Ok(())
    }
}

const MAX: usize = 4;
#[derive(Clone, Copy, Default)]
pub(super) struct Maps {
    pub(super) n: usize,
    items: [Map; MAX],
}
impl Maps {
    pub(super) fn one(m: Map) -> Self {
        let mut g = Self {
            n: 1,
            ..Self::default()
        };
        g.items[0] = m;
        g
    }
    pub(super) fn put(self, out: &mut Vec<u8>) {
        if self.n > 1 {
            out.push(self.n as u8);
        }
        for m in &self.items[..self.n] {
            m.put(out)
        }
    }
    pub(super) fn read(input: &mut &[u8], multi: bool) -> Result<Self, String> {
        let n = if multi {
            take(input, 1)?[0] as usize
        } else {
            1
        };
        if n > MAX || n < 1 + usize::from(multi) {
            return Err(BAD.into());
        }
        let mut maps = Self {
            n,
            ..Default::default()
        };
        for i in 0..n {
            let map = Map::read(input)?;
            let [l, t, r, b] = map.rect;
            for other in &maps.items[..i] {
                let [x, y, u, v] = other.rect;
                if l < u && x < r && t < v && y < b {
                    return Err(BAD.into());
                }
            }
            maps.items[i] = map;
        }
        Ok(maps)
    }
    pub(super) fn draw(self, src: &RgbaImage, job: &Job) -> Result<RgbaImage, String> {
        let mut out = src.clone();
        for m in &self.items[..self.n] {
            m.draw_into(src, &mut out, job)?;
        }
        Ok(out)
    }
}

// Find separating strips of unchanged pixels. Recompute tight child
// bounds so their inverse maps use independent centres of rotation.
fn divide(
    src: &RgbaImage,
    dst: &RgbaImage,
    area: [u16; 4],
    slots: usize,
    parts: &mut Vec<[u16; 4]>,
    job: &Job,
) -> Result<(), String> {
    let [l, t, r, b] = area.map(usize::from);
    let mut cols = vec![false; r - l];
    let mut rows = vec![false; b - t];
    for y in t..b {
        if y % 64 == 0 {
            job.check()?;
        }
        for x in l..r {
            if pixel(src, x, y) != pixel(dst, x, y) {
                cols[x - l] = true;
                rows[y - t] = true;
            }
        }
    }
    let mut rect = area;
    let mut best = (0, 0, 0, 0);
    for (axis, values) in [cols, rows].into_iter().enumerate() {
        let Some(first) = values.iter().position(|&v| v) else {
            return Ok(());
        };
        let last = values.iter().rposition(|&v| v).unwrap() + 1;
        let base = area[axis] as usize;
        rect[axis] = (base + first) as u16;
        rect[axis + 2] = (base + last) as u16;
        let mut prev = first;
        for (i, &set) in values.iter().enumerate().take(last).skip(first + 1) {
            if set {
                if i - prev >= 3 && prev + 1 - first >= 10 && last - i >= 10 && i - prev > best.0 {
                    best = (i - prev, axis, base + prev + 1, base + i);
                }
                prev = i;
            }
        }
    }
    if slots < 2 || best.0 == 0 {
        if rect[2] - rect[0] >= 10 && rect[3] - rect[1] >= 10 {
            parts.push(rect);
        }
    } else {
        let mut a = rect;
        let mut b = rect;
        a[best.1 + 2] = best.2 as u16;
        b[best.1] = best.3 as u16;
        let start = parts.len();
        divide(src, dst, a, slots - 1, parts, job)?;
        divide(src, dst, b, slots - (parts.len() - start), parts, job)?;
    }
    Ok(())
}
pub(super) fn regions(
    src: &RgbaImage,
    dst: &RgbaImage,
    job: &Job,
) -> Result<Option<(usize, Maps)>, String> {
    let mut rects = Vec::new();
    divide(
        src,
        dst,
        [0, 0, src.w as u16, src.h as u16],
        MAX,
        &mut rects,
        job,
    )?;
    if rects.len() < 2 {
        return Ok(None);
    }
    let mut result = Maps::default();
    let mut total = 0;
    for rect in rects {
        if let Some((score, m)) = fit_rect(src, dst, rect, true, job)? {
            result.items[result.n] = m;
            result.n += 1;
            total += score;
        }
    }
    Ok(if result.n >= 2 {
        Some((total / result.n, result))
    } else {
        None
    })
}

fn changed(a: &RgbaImage, b: &RgbaImage) -> Option<[u16; 4]> {
    let (w, h) = dims(a);
    let (mut l, mut t, mut r, mut bottom) = (w, h, 0, 0);
    for (pos, (p, q)) in a.px.chunks_exact(4).zip(b.px.chunks_exact(4)).enumerate() {
        if p != q {
            let (x, y) = (pos % w, pos / w);
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            bottom = bottom.max(y + 1);
        }
    }
    if r <= l || bottom <= t {
        return None;
    }
    Some([l, t, r, bottom].map(|x| x as u16))
}

#[derive(Clone, Copy)]
struct Params {
    // Inverse angle, scale X/Y, translation X/Y in source pixels, shear.
    p: [f64; 6],
    nearest: bool,
}
impl Params {
    fn map(self, rect: [u16; 4]) -> Map {
        let [angle, sx, sy, x, y, shear] = self.p;
        let (s, c) = angle.to_radians().sin_cos();
        let coeff = [c * sx, c * shear - s * sy, s * sx, s * shear + c * sy, x, y]
            .map(|z| (z * Q as f64).round() as i32);
        Map {
            rect,
            coeff,
            nearest: self.nearest,
            cubic: false,
        }
    }
}
struct Search<'a> {
    src: &'a RgbaImage,
    rect: [u16; 4],
    points: Vec<(usize, usize, [u8; 4])>,
    best: Params,
    error: u64,
}
impl Search<'_> {
    fn test(&mut self, p: Params) {
        let map = p.map(self.rect);
        let mut sum = 0;
        for &(x, y, v) in &self.points {
            let guess = map.sample(self.src, x, y);
            for k in 0..4 {
                sum += u64::from(guess[k].abs_diff(v[k]).min(32));
            }
            if sum >= self.error {
                return;
            }
        }
        self.best = p;
        self.error = sum;
    }
    fn sweep(&mut self, k: usize, step: f64, n: i32) {
        let initial = self.best;
        for i in -n..=n {
            if i == 0 {
                continue;
            }
            let mut trial = initial;
            trial.p[k] += i as f64 * step;
            self.test(trial);
        }
    }
    fn refine(&mut self, job: &Job) -> Result<(), String> {
        let span = f64::from((self.rect[2] - self.rect[0]).max(self.rect[3] - self.rect[1]));
        let mut step = if self.error > self.points.len() as u64 * 2 {
            4.0
        } else {
            1.0
        };
        for _ in 0..16 {
            job.check()?;
            if self.error == 0 {
                break;
            }
            for _ in 0..2 {
                let before = self.error;
                self.sweep(0, step * 95.0 / span, 2);
                self.sweep(3, step, 2);
                self.sweep(4, step, 2);
                for k in [1, 2, 5] {
                    self.sweep(k, step * 1.6 / span, 2);
                }
                if self.error == before {
                    break;
                }
            }
            step *= 0.5;
        }
        Ok(())
    }
}

// Simultaneously refine the six inverse coefficients. Gradients use only the
// sampled points. Downweight edits and transparent edges that disagree.
fn align(src: &RgbaImage, dst: &RgbaImage, mut map: Map, job: &Job) -> Result<Map, String> {
    let [l, t, r, b] = map.rect.map(usize::from);
    let span = (r - l).max(b - t) as f64;
    let step_x = (r - l).div_ceil(32);
    let step_y = (b - t).div_ceil(32);
    map.nearest = false;
    let mut best = (u64::MAX, map);
    for &radius in &[
        2.0,
        1.5,
        1.,
        1.,
        0.75,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.015625,
        0.0078125,
        0.00390625,
        0.001953125,
        0.001,
    ] {
        job.check()?;
        let mut eq = [[0f64; 7]; 6];
        let mut loss = 0u64;
        let dx = (radius * Q as f64) as i32;
        for y in (t + step_y / 2..b).step_by(step_y) {
            for x in (l + step_x / 2..r).step_by(step_x) {
                let u = (2 * x + 1) as f64 - (l + r) as f64;
                let v = (2 * y + 1) as f64 - (t + b) as f64;
                let (u, v) = (u / span, v / span);
                let p = premul(map.sample(src, x, y));
                let target = premul(pixel(dst, x, y));
                let offset = |k: usize, d: i32| {
                    let mut m = map;
                    m.coeff[k] = m.coeff[k].saturating_add(d);
                    premul(m.sample(src, x, y))
                };
                let (left, right, top, bottom) =
                    (offset(4, -dx), offset(4, dx), offset(5, -dx), offset(5, dx));
                for k in 0..4 {
                    let e = f64::from(target[k]) - f64::from(p[k]);
                    loss += e.abs().min(32.) as u64;
                    let gx = (f64::from(right[k]) - f64::from(left[k])) / (2. * radius);
                    let gy = (f64::from(bottom[k]) - f64::from(top[k])) / (2. * radius);
                    if gx == 0. && gy == 0. {
                        continue;
                    }
                    let jac = [gx * u, gx * v, gy * u, gy * v, gx, gy, e];
                    let weight = 1. / (1. + (e / (radius * 15. + 1.)).powi(2));
                    for row in 0..6 {
                        for col in row..7 {
                            eq[row][col] += jac[row] * jac[col] * weight;
                        }
                    }
                }
            }
        }
        if loss < best.0 {
            best = (loss, map);
        }
        if loss == 0 {
            break;
        }
        // Damped normal equations, positive definite even on flat regions.
        for i in 0..6 {
            eq[i][i] = eq[i][i] * 1.001 + 0.01;
            for j in 0..i {
                eq[i][j] = eq[j][i];
            }
        }
        for i in 0..6 {
            let pivot = eq[i][i];
            for j in i..7 {
                eq[i][j] /= pivot;
            }
            for row in 0..6 {
                if row != i {
                    let f = eq[row][i];
                    for j in i..7 {
                        eq[row][j] -= f * eq[i][j];
                    }
                }
            }
        }
        let old = map;
        for (i, row) in eq.iter().enumerate() {
            let unit = if i < 4 { 2. / span } else { 1. };
            map.coeff[i] = map.coeff[i]
                .saturating_add((row[6].clamp(-3., 3.) * unit * Q as f64).round() as i32);
        }
        if old.coeff == map.coeff && radius < 0.01 {
            break;
        }
    }
    Ok(best.1)
}

pub(super) fn fit(
    src: &RgbaImage,
    dst: &RgbaImage,
    job: &Job,
) -> Result<Option<(usize, Map)>, String> {
    job.check()?;
    let Some(rect) = changed(src, dst) else {
        return Ok(None);
    };
    let [l, t, r, b] = rect.map(usize::from);
    let full = [0, 0, src.w as u16, src.h as u16];
    let local = (r - l) * (b - t) * 10 < dims(src).0 * dims(src).1 * 8;
    fit_rect(src, dst, if local { rect } else { full }, local, job)
}
fn fit_rect(
    src: &RgbaImage,
    dst: &RgbaImage,
    rect: [u16; 4],
    local: bool,
    job: &Job,
) -> Result<Option<(usize, Map)>, String> {
    let [l, t, r, b] = rect.map(usize::from);
    let mut points = Vec::new();
    let sy = (b - t).div_ceil(18);
    let sx = (r - l).div_ceil(18);
    for y in (t + sy / 2..b).step_by(sy) {
        for x in (l + sx / 2..r).step_by(sx) {
            points.push((x, y, pixel(dst, x, y)));
        }
    }
    // Score changed samples first, so poor candidates terminate early.
    points.sort_by_key(|&(x, y, p)| p == pixel(src, x, y));
    let init = Params {
        p: [0., 1., 1., 0., 0., 0.],
        nearest: false,
    };
    let mut search = Search {
        src,
        rect,
        points,
        best: init,
        error: u64::MAX,
    };
    search.test(init);
    search.test(Params {
        nearest: true,
        ..init
    });
    if search.error > 0 {
        for i in -60..=59 {
            if i % 20 == 0 {
                job.check()?;
            }
            let mut rot = init;
            rot.p[0] = 3. * i as f64;
            search.test(rot);
            if i % 30 == 0 {
                search.test(Params {
                    nearest: true,
                    ..rot
                });
            }
        }
        for u in -4..=4 {
            for v in -4..=4 {
                let mut p = init;
                p.p[3] = u as f64;
                p.p[4] = v as f64;
                search.test(p);
            }
        }
        if local {
            for u in -6..=6 {
                for v in -6..=6 {
                    let mut p = init;
                    p.p[1] += u as f64 * 0.05;
                    p.p[2] += v as f64 * 0.05;
                    search.test(p);
                }
            }
        }
        // Solve simpler models first. Extra degrees of freedom can fit a few
        // sampled edge pixels while moving thousands of unsampled positions.
        if !search.best.nearest {
            if local {
                for i in 0..12 {
                    let step = 0.025 / (1u32 << i) as f64;
                    search.sweep(1, step, 2);
                    search.sweep(2, step, 2);
                }
            } else if search.best.p[0].abs() > 0.0 {
                for i in 0..16 {
                    search.sweep(0, 1.0 / (1u32 << i) as f64, 2);
                }
            } else {
                for i in 0..13 {
                    let step = 0.5 / (1u32 << i) as f64;
                    search.sweep(3, step, 2);
                    search.sweep(4, step, 2);
                }
            }
            // Common export settings use whole degrees or decimal increments.
            for scale in [1., 10., 100., 1000.] {
                let mut trial = search.best;
                trial.p = trial.p.map(|x| (x * scale).round() / scale);
                search.test(trial);
            }
        }
        if search.error > search.points.len() as u64 * 48 {
            return Ok(None);
        }
        search.refine(job)?;
    }
    let unit = search.points.len().max(1) as u64;
    let err = (search.error * 256 / unit) as usize;
    let mut map = search.best.map(rect);
    let evaluate = |m: Map| -> u64 {
        search
            .points
            .iter()
            .map(|&(x, y, p)| {
                m.sample(src, x, y)
                    .iter()
                    .zip(p)
                    .map(|(a, b)| u64::from(a.abs_diff(b).min(32)))
                    .sum::<u64>()
            })
            .sum()
    };
    if err > 12 && err <= 6500 {
        let fine = align(src, dst, map, job)?;
        let sum = evaluate(fine);
        if sum < search.error {
            map = fine;
            search.error = sum;
        }
        if search.error > unit / 2 {
            let cubic = Map {
                cubic: true,
                nearest: false,
                ..map
            };
            let cost = evaluate(cubic);
            if cost * 4 < search.error * 3 {
                let tuned = align(src, dst, cubic, job)?;
                let opt = evaluate(tuned);
                (map, search.error) = if opt < cost {
                    (tuned, opt)
                } else {
                    (cubic, cost)
                };
            }
        }
    }
    let err = (search.error * 256 / unit) as usize;
    if err > 1024 {
        return Ok(None);
    }
    // Confirm on another grid before rearranging shards. A near-constant
    // background can hide expensive errors in a textured foreground.
    let mut tested = 0;
    let mut mismatches = 0;
    for y in (t..b).step_by((b - t).div_ceil(29)) {
        for x in (l..r).step_by((r - l).div_ceil(29)) {
            tested += 4;
            mismatches += map
                .sample(src, x, y)
                .iter()
                .zip(pixel(dst, x, y))
                .filter(|(a, b)| **a != *b)
                .count();
        }
    }
    // A small patch can be economical even if its entire interior differs.
    let area = (r - l) * (b - t);
    let frame = src.w as usize * src.h as usize;
    if mismatches as u64 * area as u64 * 8 > tested as u64 * frame as u64 {
        return Ok(None);
    }
    Ok(Some((err + 256 * mismatches / tested, map)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_translations_and_reject_overlap() {
        let job = Job::new();
        let mut src = RgbaImage {
            w: 80,
            h: 48,
            px: vec![],
        };
        for i in 0..80 * 48 {
            src.px
                .extend_from_slice(&[i as u8, (i * 3) as u8, (i / 2) as u8, 255]);
        }
        let mut dst = src.clone();
        for y in 8..41 {
            for (x0, tx) in [(3, 1), (49, -2)] {
                for x in x0..x0 + 25 {
                    let off = (y * 80 + x) * 4;
                    let from = (off + tx * 4) as usize;
                    dst.px[off as usize..off as usize + 4].copy_from_slice(&src.px[from..from + 4]);
                }
            }
        }
        let (_, maps) = regions(&src, &dst, &job).unwrap().unwrap();
        assert_eq!(maps.n, 2);
        let mut wire = vec![];
        maps.put(&mut wire);
        assert_eq!(
            Maps::read(&mut &wire[..], true)
                .unwrap()
                .draw(&src, &job)
                .unwrap()
                .px,
            dst.px
        );
        for n in [0, 1, 5, 255] {
            assert!(Maps::read(&mut &[n][..], true).is_err());
        }
        assert!(Maps::read(&mut &wire[..60], true).is_err());
        wire.copy_within(1..34, 34);
        assert!(Maps::read(&mut &wire[..], true).is_err());
    }
    #[test]
    fn refine_rotation_with_fractional_motion_and_unrelated_edits() {
        let job = Job::new();
        let mut src = RgbaImage {
            w: 97,
            h: 95,
            px: vec![],
        };
        for y in 0..95i32 {
            for x in 0..97i32 {
                src.px.extend_from_slice(&[
                    (x * 3 + y) as u8,
                    (x - y * 4) as u8,
                    ((x / 8 + y / 10) % 2 * 160) as u8,
                    255,
                ]);
            }
        }
        let rect = [0, 0, 97, 95];
        let map = Params {
            p: [8.4, 1.02, 0.98, 0.65, -0.4, 0.004],
            nearest: false,
        }
        .map(rect);
        let mut dst = map.draw(&src, &job).unwrap();
        dst.px[1000] ^= 117;
        let (_, recovered) = fit(&src, &dst, &job).unwrap().expect("no affine match");
        let pred = recovered.draw(&src, &job).unwrap();
        let errors = pred.px.iter().zip(&dst.px).filter(|(a, b)| a != b).count();
        assert!(errors < src.px.len() / 20, "{errors} mismatched bytes");
        let mut wire = Vec::new();
        recovered.put(&mut wire);
        let decoded = Map::read(&mut &wire[..]).unwrap().draw(&src, &job).unwrap();
        assert_eq!(decoded.px, pred.px);
        let smooth = Map { cubic: true, ..map };
        let dst = smooth.draw(&src, &job).unwrap();
        let mut wire = vec![];
        smooth.put(&mut wire);
        assert_eq!(
            Map::read(&mut &wire[..])
                .unwrap()
                .draw(&src, &job)
                .unwrap()
                .px,
            dst.px
        );
    }
}
