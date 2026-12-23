//! Causal colour regression and bitwise calibration of the existing predictor.
//! All samples are either strictly earlier pixels or already decoded channels.
use super::{clamp8, ilog2, med, mix, probability::Interval, residual, Img};

const VOTES: usize = 28;
const INPUTS: usize = VOTES + 12;
const SLOTS: usize = 1 << 19;
const KEYS: usize = 16;

#[derive(Clone)]
pub(super) struct Mixer {
    rows: Vec<[f32; INPUTS]>,
    offsets: Vec<f32>,
    keys: [u32; KEYS],
    slots: [usize; KEYS],
    guesses: [u32; VOTES],
    features: [f32; INPUTS],
    pub(super) evidence: [f32; 5],
    pub(super) packets: Option<Box<super::packet::Packets>>,
    pub(super) bands: Option<Box<super::subband::Banks>>,
    pub(super) multiscale: Option<Box<super::multiscale::Network>>,
    pub(super) network: Option<Box<super::gln::Network>>,
    row: [usize; 2],
    score: f32,
    band: usize,
    base: i32,
    priors: [(i32, i32); 4],
    interval: Interval<[f32; 4]>,
    lifted_path: Interval<u32>,
    // One colour-difference histogram for each possible R-G, plus R-G
    // itself. Channels use modular offsets, never clipped sample values.
    chroma: Vec<super::chroma::Row>,
    bucket: Option<usize>,
    green: u8,
}

// Regress the target colour on a guide, anchored at the current guide
// value. A small ridge shrinks unstable slopes in nearly flat regions.
fn fit(pairs: &[(i32, i32); 12]) -> (i32, i32, i32) {
    let (mut x, mut y, mut xx, mut xy) = (0, 0, 0, 0);
    for &(a, b) in pairs {
        x += a;
        y += b;
        xx += a * a;
        xy += a * b;
    }
    let slope = ((12 * xy - x * y) * 128 / (12 * xx - x * x + 144)).clamp(-512, 512);
    let c = (y * 128 - slope * x) / 12;
    let mut sum = 0;
    for &(a, b) in pairs {
        sum += (b * 128 - slope * a - c).abs();
    }
    (clamp8((c + 64) >> 7), sum / (12 * 128), slope)
}

// Use two already decoded guides to model chroma near colour edges.
// Products use i64 throughout. Variance regularization also covers
// collinear guides and constant alpha.
fn plane(samples: &[(i32, i32); 12], second: [i32; 12]) -> (i32, i32) {
    let [mut x, mut z, mut y, mut xx, mut zz, mut xz, mut xy, mut zy] = [0i64; 8];
    for (&(a, b), c) in samples.iter().zip(second) {
        let (a, b, c) = (a as i64, b as i64, c as i64);
        x += a;
        z += c;
        y += b;
        xx += a * a;
        zz += c * c;
        xz += a * c;
        xy += a * b;
        zy += b * c;
    }
    let u = 12 * xx - x * x + 256;
    let v = 12 * zz - z * z + 256;
    let w = 12 * xz - x * z;
    let r = 12 * xy - x * y;
    let t = 12 * zy - z * y;
    let det = u * v - w * w;
    let ax = ((r * v - w * t) * 128 / det).clamp(-512, 512);
    let az = ((t * u - w * r) * 128 / det).clamp(-512, 512);
    let c = (y * 128 - ax * x - az * z) / 12;
    let mut err = 0;
    for (&(a, b), d) in samples.iter().zip(second) {
        err += (128 * b as i64 - ax * a as i64 - az * d as i64 - c).abs();
    }
    (clamp8(((c + 64) >> 7) as i32), (err / 1536) as i32)
}

fn quant(v: i32) -> i32 {
    v.signum() * ilog2(v.unsigned_abs())
}

impl Mixer {
    pub(super) fn new() -> Self {
        Self {
            packets: None,
            bands: None,
            multiscale: None,
            network: None,
            evidence: [0.0; 5],
            rows: vec![[0.0; INPUTS]; 32 * 9],
            offsets: vec![0.0; SLOTS],
            keys: [0; KEYS],
            slots: [0; KEYS],
            guesses: [0; VOTES],
            features: [0.0; INPUTS],
            row: [0; 2],
            score: 0.0,
            band: 0,
            base: 0,
            priors: [(0, 1); 4],
            interval: Interval::default(),
            lifted_path: Interval::default(),
            chroma: vec![super::chroma::Row::new(); 257],
            bucket: None,
            green: 0,
        }
    }

    pub(super) fn with_network() -> Self {
        Self {
            network: Some(Box::new(super::gln::Network::new())),
            ..Self::new()
        }
    }

    pub(super) fn with_multiscale(shared: bool) -> Self {
        Self {
            multiscale: Some(Box::new(super::multiscale::Network::new(shared))),
            ..Self::with_network()
        }
    }

    pub(super) fn with_bands() -> Self {
        Self {
            bands: Some(Box::new(super::subband::Banks::new())),
            ..Self::with_multiscale(true)
        }
    }

    pub(super) fn with_texture(count: usize, encoding: bool) -> Self {
        use crate::job::PacketMode;
        let mut m = Self::with_packets(if encoding { PacketMode::Auto } else { PacketMode::Joint });
        m.packets.as_mut().unwrap().texture = Some(Box::new(super::texture::Models::new(count)));
        m
    }

    pub(super) fn with_packets(mode: crate::job::PacketMode) -> Self {
        Self {
            packets: Some(Box::new(super::packet::Packets::new(mode))),
            ..Self::with_bands()
        }
    }

    pub(super) fn prepare(
        &mut self,
        img: &Img,
        reference: i32,
        x: usize,
        y: usize,
        k: usize,
        base: i32,
    ) {
        if let Some(banks) = &mut self.bands {
            banks.prepare(img, x, y, k, base);
        }
        if let Some(packets) = &mut self.packets {
            packets.prepare(img, x, y, k, base);
        }
        let p = y * img.w + x;
        let v = &img.v[k];
        let w = if x > 0 {
            p - 1
        } else {
            p.saturating_sub(img.w)
        };
        let n = if y > 0 { p - img.w } else { w };
        let nw = if y > 0 && x > 0 { n - 1 } else { n };
        let ne = if y > 0 && x + 1 < img.w { n + 1 } else { n };
        let ww = if x >= 2 { p - 2 } else { w };
        let nn = if y >= 2 { p - img.w * 2 } else { n };
        let guide = &img.v[if k >= 2 { 1 } else { 0 }];
        let g = if k > 0 { guide[p] as i32 } else { 0 };
        let red = if k == 3 { img.v[2][p] as i32 } else { g };
        let points = [
            w,
            n,
            nw,
            ne,
            ww,
            nn,
            if x >= 2 && y > 0 { n - 2 } else { nw },
            if x + 2 < img.w && y > 0 { n + 2 } else { ne },
            if x > 0 && y >= 2 { nn - 1 } else { nw },
            if x + 1 < img.w && y >= 2 { nn + 1 } else { ne },
            w,
            n,
        ];
        let mut nearest = base;
        let mut best = i32::MAX;
        let pairs = points.map(|q| {
            let value = if q < p { v[q] as i32 } else { 0 };
            let dx = if k > 0 && q < p {
                guide[q] as i32 - g
            } else {
                0
            };
            let cost = dx.abs() * 2
                + if k == 3 && q < p {
                    (img.v[2][q] as i32 - red).abs()
                } else {
                    0
                };
            if cost < best {
                best = cost;
                nearest = value;
            }
            (dx, value)
        });
        let [(gw, l), (gn, t), (gnw, tl), (gne, tr), (_, ll), (_, tt), ..] = pairs;
        let (centre, spread, slope) = fit(&pairs);
        let alt = if k == 3 {
            fit(&std::array::from_fn(|i| {
                let q = points[i];
                (if q < p { img.v[2][q] as i32 - red } else { 0 }, pairs[i].1)
            }))
            .0
        } else {
            (l + t + 1) / 2
        };
        let delta = |q: usize| if q < p { img.r[k][q] as i32 } else { 0 };
        let e = ilog2((delta(w) + delta(n) + delta(nw) + delta(ne)) as u32);
        let activity = ilog2(((l - tl).abs() + (t - tl).abs() + (tr - t).abs()) as u32);
        let cond = if k > 0 {
            ilog2(img.r[k - 1][p] as u32)
        } else {
            0
        };
        let q = quant(centre - base);
        let scale = ilog2(spread as u32);
        self.band = (scale as usize).min(7);
        self.base = base;
        self.interval.reset();
        self.lifted_path.reset();
        let spatial = med(l, t, tl);
        let gradient = clamp8(l + t - tl);
        let horizontal = (l - ll).abs() + (t - tl).abs() + (tr - t).abs();
        let vertical = (t - tt).abs() + (l - tl).abs() + (tr - pairs[9].1).abs();
        let edge = (l * (vertical + 1) + t * (horizontal + 1) + (horizontal + vertical + 2) / 2)
            / (horizontal + vertical + 2);
        let activity_width = 1 + (delta(w) + delta(n) + delta(nw) + delta(ne)) / 8;
        let (joint, joint_err) = if k >= 2 {
            let other = &img.v[if k == 3 { 2 } else { 0 }];
            plane(
                &pairs,
                points.map(|q| {
                    if q < p {
                        other[q] as i32 - other[p] as i32
                    } else {
                        0
                    }
                }),
            )
        } else {
            (edge, (horizontal.min(vertical) + 1) / 3)
        };
        let d = (l - gw + t - gn + 1) >> 1;
        let cross = if k >= 2 {
            med(l - gw, t - gn, tl - gnw)
        } else {
            spatial
        };
        let cross_err = if k >= 2 {
            ((l - gw - cross).abs() + (t - gn - cross).abs() + (tr - gne - cross).abs()) / 3
        } else {
            activity_width
        };
        let phase = (x & 1) + 2 * (y & 1);
        self.bucket = match k {
            2 => Some(256),
            3 => Some((red - g).rem_euclid(256) as usize),
            _ => None,
        };
        self.green = g as u8;
        // Estimate chroma in the coordinate system of the current green.
        let [cw, cn, cnw, cne, cww, cnn] =
            std::array::from_fn(|i| pairs[i].1 - if k >= 2 { pairs[i].0 } else { 0 });
        let h = 2 * cw - cww;
        let v = 2 * cn - cnn;
        let diag = cw + cn - cnw;
        let centre2 = clamp8((2 * diag + h + v + 2 * cne + 2 * cw + 4) >> 3);
        if let Some(net) = &mut self.network {
            let other = if k == 3 {
                let rg = |q: usize| {
                    if q < p {
                        img.v[2][q] as i32 - guide[q] as i32
                    } else {
                        0
                    }
                };
                [rg(w), rg(n), rg(nw), rg(ne)].map(|z| red - g - z)
            } else {
                [-gw, -gn, -gnw, -gne]
            };
            if let Some(deep) = &mut self.multiscale {
                deep.prepare(img, x, y, k, base, [centre, joint, cross, centre2]);
            }
            net.prepare(
                k,
                phase,
                base,
                g,
                pairs,
                other,
                [centre, joint, cross, centre2],
                [e, cond, scale],
            );
        }
        self.priors = [
            (centre, spread + 1),
            (joint, joint_err + 1),
            (clamp8(cross), cross_err + 1),
            (centre2, activity_width),
        ];
        self.guesses = [
            0,
            255,
            1,
            254,
            l,
            t,
            tl,
            tr,
            med(l, t, tl),
            l + t - tl,
            2 * l - ll,
            2 * t - tt,
            g,
            l - gw,
            t - gn,
            nearest,
            centre,
            alt,
            reference,
            red,
            joint,
            edge,
            d,
            cross,
            h,
            v,
            diag,
            centre2,
        ]
        .map(|v| residual(clamp8(v) as u8, base));
        let key = |i: u32, b: i32, c: i32, d: i32| {
            mix((i << 28)
                ^ ((k as u32) << 24)
                ^ (((b & 255) as u32) << 16)
                ^ (((c & 255) as u32) << 8)
                ^ (d & 255) as u32)
        };
        self.keys = [
            key(0, q, scale, quant(slope / 16)),
            key(1, quant(l - base), quant(t - base), quant(tr - base)),
            key(2, cond, scale, e),
            key(3, quant(g - base), quant(red - base), activity),
            key(4, quant(gw), quant(gn), quant(gne - gnw)),
            key(5, quant(l - ll), quant(t - tt), quant(l - t)),
            key(6, quant(centre - l), quant(centre - t), q),
            key(
                7,
                quant(joint - base),
                ilog2(joint_err as u32),
                quant(centre - joint),
            ),
            key(
                8,
                quant(l - gw - base),
                quant(t - gn - base),
                quant(tr - gne - base),
            ),
            key(9, quant(gradient - base), quant(edge - base), e),
            key(10, quant(d - base), cond, ilog2(cross_err as u32)),
            key(11, quant(h - base), quant(v - base), phase as i32),
            key(
                12,
                quant(cw - cn),
                quant(cnw - cn),
                quant(cne - cn) * 4 + phase as i32,
            ),
            key(13, quant(diag - base), quant(cne - base), phase as i32),
            key(
                14,
                quant(cw - 2 * cnw + cn),
                quant(cw - cww),
                quant(cn - cnn),
            ),
            0,
        ];
    }

    // The first n residual ranks describe one contiguous interval. Integrate
    // a heavy-tailed prior over it, including the asymmetric tails at 0/255.
    #[inline]
    fn mass(&self, n: i32, centre: i32, width: i32) -> f32 {
        let lo = (self.base - n / 2).clamp(0, 256 - n);
        let cdf = |edge: i32| {
            let x = 2 * (edge - centre) - 1;
            x as f32 / (x.abs() + 2 * width) as f32
        };
        cdf(lo + n) - cdf(lo)
    }

    #[inline]
    pub(super) fn predict(
        &mut self,
        p: u32,
        k: usize,
        bit: usize,
        cur: usize,
        st: &[f32; 4096],
    ) -> u32 {
        let start = ((cur << (8 - bit)) - 256) as i32;
        let half = 128 >> bit;
        self.interval = self.interval.split(cur, start, half, |n| {
            self.priors
                .map(|(centre, width)| self.mass(n, centre, width))
        });
        let [lo, mid, hi] = self.interval.bounds;
        let [colour, second, edge, diagonal] = std::array::from_fn(|i| {
            let ratio = ((hi[i] - mid[i] + 0.00001) / (hi[i] - lo[i] + 0.00002)).clamp(0.0, 1.0);
            st[(ratio * 4095.0) as usize] * 0.4
        });
        let logit = st[(p >> 4) as usize];
        let mut mask = 0u32;
        for i in 0..VOTES {
            let branch = (self.guesses[i] as i32 - start) >> (7 - bit);
            let vote = i32::from(branch == 1) - i32::from(branch == 0);
            self.features[i] = vote as f32;
            if i < 8 {
                mask = mask * 3 + (vote + 1) as u32;
            }
        }
        let lifted = self.bucket.map_or(0.0, |index| {
            self.chroma[index].vote(
                &mut self.lifted_path,
                self.base as usize,
                self.green,
                bit,
                cur,
                st,
            )
        });
        self.evidence = [colour, second, edge, diagonal, lifted * 0.4];
        let sign = if bit == 7 && start > 0 { 1.0 } else { 0.0 };
        self.features[VOTES..].copy_from_slice(&[
            1.0,
            logit * 0.4,
            colour,
            second,
            edge,
            diagonal,
            lifted * 0.4,
            sign,
            sign * diagonal,
            if start == 0 { 1.0 } else { 0.0 },
            if start == 0 { logit * 0.4 } else { 0.0 },
            (p as f32 - 32768.0) / 32768.0,
        ]);
        let at = k * 8 + bit;
        self.row = [at, 32 + at * 8 + self.band];
        let mut bias = 0.0;
        for i in 0..INPUTS {
            bias += (self.rows[self.row[0]][i] + self.rows[self.row[1]][i]) * self.features[i];
        }
        for i in 0..KEYS {
            let hash = if i == KEYS - 1 {
                mix(mask + ((at as u32) << 16))
            } else {
                self.keys[i]
            };
            let slot = (hash ^ (cur as u32).wrapping_mul(0x9e37_79b1)) as usize & (SLOTS - 1);
            self.slots[i] = slot;
            bias += self.offsets[slot];
        }
        // Adjust odds without rounding away highly confident baseline predictions.
        let odds = super::exp_det(bias.clamp(-10.0, 10.0)) * p as f32;
        self.score = odds / (odds + (65536 - p) as f32);
        ((self.score * 65536.0) as u32).clamp(1, 65535)
    }

    pub(super) fn observe(&mut self, value: u8) {
        if let Some(net) = &mut self.network {
            net.observe(value);
        }
        if let Some(deep) = &mut self.multiscale {
            deep.observe(value);
        }
        if let Some(banks) = &mut self.bands {
            banks.observe(value);
        }
        if let Some(packets) = &mut self.packets {
            packets.observe(value);
        }
        if let Some(index) = self.bucket {
            let row = &mut self.chroma[index];
            if row.full() {
                row.halve();
            }
            row.change(value.wrapping_sub(self.green), 1);
        }
    }

    #[inline]
    pub(super) fn update(&mut self, bit: u32) {
        let error = bit as f32 - self.score;
        for (j, rate) in [0.0008, 0.0018].into_iter().enumerate() {
            let row = &mut self.rows[self.row[j]];
            for i in 0..INPUTS {
                row[i] += self.features[i] * (error * rate);
            }
        }
        for &i in &self.slots {
            self.offsets[i] = (self.offsets[i] + 0.009 * error).clamp(-4.0, 4.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        job::Job,
        pixcodec::{Decoder, Encoder, DETAIL_TAG, RAW_RGBA},
        RgbaImage,
    };

    #[test]
    fn constant_and_collinear_guides_have_bounded_predictions() {
        for v in [0, 1, 127, 254, 255] {
            let pairs = [(255, v); 12];
            assert_eq!(fit(&pairs), (v, 0, 0));
            assert_eq!(plane(&pairs, [-255; 12]), (v, 0));
        }
        let pairs = std::array::from_fn(|i| if i % 2 == 0 { (-255, 0) } else { (255, 255) });
        assert!((126..=129).contains(&plane(&pairs, pairs.map(|p| p.0)).0));
        let extreme = std::array::from_fn(|i| if i % 2 == 0 { (255, 0) } else { (-255, 255) });
        assert!((126..=129).contains(&fit(&extreme).0));
    }

    #[test]
    fn future_pixels_and_unknown_components_do_not_leak_into_predictions() {
        let mut a = Mixer::with_network();
        let mut b = Mixer::with_network();
        let logits = std::array::from_fn(|i| (i as f32 - 2048.0) / 512.0);
        for (width, height) in [(1, 1), (1, 7), (7, 1), (2, 2), (7, 5)] {
            let mut full = Img::new(width, height);
            for k in 0..4 {
                for p in 0..width * height {
                    full.v[k][p] = mix((p * 4 + k + 1) as u32) as u8;
                    full.r[k][p] = !full.v[k][p];
                }
            }
            let mut partial = Img::new(width, height);
            for p in 0..width * height {
                for k in 0..4 {
                    a.prepare(&full, 123, p % width, p / width, k, 123);
                    b.prepare(&partial, 123, p % width, p / width, k, 123);
                    assert_eq!(a.guesses, b.guesses);
                    assert_eq!(a.keys, b.keys);
                    assert_eq!(a.priors, b.priors);
                    assert_eq!(a.bucket, b.bucket);
                    assert_eq!(a.green, b.green);
                    let (u, v) = (a.network.as_mut().unwrap(), b.network.as_mut().unwrap());
                    let mut cur = 1;
                    for bit in 0..8 {
                        let actual = u.predict(20566, 36100, bit, cur, &logits, [0.0; 5]);
                        let q = v.predict(20566, 36100, bit, cur, &logits, [0.0; 5]);
                        assert_eq!(actual, q, "pixel {p} and channel {k}");
                        let value = u32::from((full.r[k][p] >> (7 - bit)) & 1);
                        u.update(value);
                        v.update(value);
                        cur = 2 * cur + value as usize;
                    }
                    a.observe(full.v[k][p]);
                    b.observe(full.v[k][p]);
                    partial.v[k][p] = full.v[k][p];
                    partial.r[k][p] = full.r[k][p];
                }
            }
        }
    }

    #[test]
    fn integrated_mass_tracks_folded_values_even_at_endpoints() {
        let mut m = Mixer::new();
        for base in [0, 1, 3, 63, 127, 128, 244, 254, 255] {
            m.base = base;
            for (c, w) in [(0, 1), (127, 18), (254, 1), (255, 9)] {
                for rank in 0..256 {
                    let v = i32::from(super::super::restore(rank as u32, base));
                    let f = |x: i32| x as f32 / (x.abs() + 2 * w) as f32;
                    let want = f(2 * (v - c) + 1) - f(2 * (v - c) - 1);
                    let got = m.mass(rank + 1, c, w) - m.mass(rank, c, w);
                    assert!((want - got).abs() < 0.000001);
                }
            }
        }
    }

    #[test]
    fn detail_frames_keep_hidden_rgb_template_edits_and_odd_borders() {
        frame_round_trip(DETAIL_TAG);
    }

    #[test]
    fn gated_frames_keep_hidden_rgb_template_edits_and_odd_borders() {
        frame_round_trip(super::super::GATED_TAG);
    }

    #[test]
    fn multiscale_frames_keep_hidden_rgb_template_edits_and_odd_borders() {
        frame_round_trip(super::super::MULTISCALE_TAG);
        frame_round_trip(super::super::LOCAL_TAG);
    }

    #[test]
    fn bands_frames_keep_hidden_rgb_template_edits_and_odd_borders() {
        frame_round_trip(super::super::BANDS_TAG);
    }

    #[test]
    fn packet_streams_preserve_hidden_rgb_and_reject_bad_flags() {
        for tag in [super::super::COEFFICIENT_TAG, super::super::TREE_TAG, super::super::JOINT_TAG] {
            frame_round_trip(tag);
        }
    }

    #[test]
    fn all_texture_prefixes_decode_hidden_rgb_odd_edges_and_reject_damaged_streams() {
        for tag in super::super::texture::TAGS {
            frame_round_trip(tag);
        }
    }

    fn frame_round_trip(tag: &[u8; 4]) {
        let texture = super::super::texture::TAGS.iter().position(|&v| v == tag);
        let gated = tag == super::super::GATED_TAG;
        let deep = matches!(tag, super::super::MULTISCALE_TAG | super::super::LOCAL_TAG);
        let job = Job::new();
        let mut enc = Encoder::new(false);
        let bands = tag == super::super::BANDS_TAG;
        use crate::job::PacketMode;
        let mode = match tag {
            super::super::COEFFICIENT_TAG => PacketMode::Shared,
            super::super::TREE_TAG => PacketMode::Tree,
            super::super::JOINT_TAG => PacketMode::Joint,
            _ => PacketMode::Off,
        };
        let packets = mode != PacketMode::Off || texture.is_some();
        if texture.is_some() {
            enc.enable_texture(super::super::texture::TAGS.len());
        } else if packets {
            enc.enable_packets(mode);
        } else if bands {
            enc.enable_bands();
        } else if deep {
            enc.enable_multiscale(tag == super::super::MULTISCALE_TAG);
        } else if gated {
            enc.enable_gated();
        } else {
            enc.model.detail = Some(Box::new(Mixer::new()));
            enc.enc.enable_detail();
        }
        let mut px = Vec::new();
        for i in 0..99 * 97 {
            let g = mix(i) as u8;
            let a = if i % 7 == 0 { 0 } else { 255 };
            let r = if i % 3 == 0 { 255 } else { g / 2 };
            px.extend_from_slice(&[r, g, g / 2 + r / 2, a]);
        }
        let first = RgbaImage { w: 99, h: 97, px };
        let mut edit = first.clone();
        edit.px[37] ^= 1;
        let line = |w: u32, h: u32| RgbaImage {
            w,
            h,
            px: (0..4 * w * h).map(|i| mix(i) as u8).collect(),
        };
        let imgs = [first, edit, line(1, 29), line(35, 1), line(19, 23)];
        for img in &imgs {
            enc.add(img, &job).unwrap();
        }
        let old_cost = enc.enc.cost().0.min(enc.enc.detail_len().unwrap()) + 9;
        // Exercise the new path even when a competing model wins this fixture.
        let bytes = if deep || bands || packets {
            let mut b = tag.to_vec();
            b.push(0xfe);
            if bands || packets {
                let index = match mode {
                    PacketMode::Tree => 5,
                    PacketMode::Shared => 6,
                    PacketMode::Joint => 7,
                    _ => texture.map_or(4, |i| 8 + i),
                };
                b.extend(enc.enc.finish_all()[index].take().unwrap());
            } else {
                b.extend(enc.enc.finish_multiscale());
            }
            b
        } else {
            let b = enc.finish();
            assert!(b.len() <= old_cost);
            if gated {
                assert!(b.len() < old_cost);
            }
            b
        };
        assert_eq!(&bytes[..4], tag);
        if gated || deep || bands || packets {
            for flags in [0, 1, 126, 190, 255] {
                let mut broken = bytes.clone();
                broken[4] = flags;
                assert!(Decoder::new(&broken).is_err());
            }
        }
        let mut dec = Decoder::new(&bytes).unwrap();
        for img in &imgs {
            assert_eq!(dec.next(img.w, img.h, &job).unwrap().px, img.px);
        }
        dec.finish().unwrap();
        let mut bad = bytes.clone();
        bad[4] = RAW_RGBA;
        assert!(Decoder::new(&bad).is_err());
        let mut short = Decoder::new(&bytes[..bytes.len() - 1]).unwrap();
        let failed = imgs
            .iter()
            .any(|img| short.next(img.w, img.h, &job).is_err());
        assert!(failed || short.finish().is_err());
        let mut extra = bytes;
        extra.push(0);
        let mut dec = Decoder::new(&extra).unwrap();
        for img in &imgs {
            dec.next(img.w, img.h, &job).unwrap();
        }
        assert!(dec.finish().is_err());
    }
}
