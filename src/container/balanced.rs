//! Compact, integer-only adaptive model for the balanced profile.
use super::*;
use crate::ac::{Coder, Dec, Enc};
use std::collections::VecDeque;
use std::sync::OnceLock;

mod adaptive;
pub(super) mod detail;
pub(super) mod expert;
mod atlas;
mod attention;
const ATTENTION: &[u8; 4] = b"BATT";
mod chroma;
const CHROMA: &[u8; 4] = b"BCLR";
mod conditional;
pub(super) mod factor;
mod latent;
const FACTOR: &[u8; 4] = b"BFAC";
mod lifting;
const LIFT: &[u8; 4] = b"BLFT";
const LATENT: &[u8; 4] = b"BLAT";
mod neural;
mod regions;
pub(super) use regions::choose as choose_regions;
const REGIONS: &[u8; 4] = b"BREG";
const ATLAS: &[u8; 4] = b"BATL";
const NEURAL: &[u8; 4] = b"BNET";
pub(super) mod structure;
mod texture;
const TEXTURE: &[u8; 4] = b"B19D";
const APPROX: &[u8; 4] = b"B20D";
use conditional::{bins, Conditional, VOTES};
const LOCAL: &[u8; 4] = b"B18D";
const LEGACY: &[u8; 4] = b"B14D";
pub(super) const TAG: &[u8; 4] = b"B15D";
pub(super) fn supports(data: &[u8]) -> bool {
    data.starts_with(TAG)
        || data.starts_with(detail::TAG)
        || data.starts_with(detail::SWITCH)
        || data.starts_with(LEGACY)
        || data.starts_with(LOCAL)
        || data.starts_with(TEXTURE)
        || data.starts_with(APPROX)
        || data.starts_with(REGIONS)
        || data.starts_with(ATLAS)
        || data.starts_with(NEURAL)
        || data.starts_with(ATTENTION)
        || data.starts_with(LATENT)
        || data.starts_with(LIFT)
        || data.starts_with(FACTOR)
        || data.starts_with(CHROMA)
}
const N: usize = FEATURES + 2 + VOTES;
const CELLS: usize = 1 << 19;
const FEATURES: usize = 18;
const SLOT_BITS: usize = 16;
const OLD_BITS: usize = 14;

struct Tables {
    odds: Box<[i16; 65536]>,
    inverse: Box<[i16; 65536]>,
    step: Box<[[u16; 2]; 65536]>,
    gray_step: Box<[[u16; 2]; 65536]>,
    prob: [u16; 1025],
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tagged_tree_keeps_hits_and_resets_collisions() {
        let mut states = vec![0; CELLS];
        let prefix = 1;
        let key = 0x85ebca6bu32;
        // The first key hashes to zero. Find a different tag in the same slot.
        let collision = (1u32..)
            .find(|v| v.wrapping_mul(0x9e3779b9) >> 17 == 0)
            .unwrap();
        assert_eq!(tagged_trees(&mut states, &[key], prefix), [0]);
        states[1..16].fill(77);
        states[16] = 12;
        assert_eq!(tagged_trees(&mut states, &[key], prefix), [0]);
        assert_eq!(&states[1..16], &[77; 15]);
        assert_eq!(tagged_trees(&mut states, &[key ^ collision], prefix), [0]);
        assert_ne!(states[0], 0);
        assert_eq!(&states[1..16], &[0; 15]);
        assert_eq!(states[16], 12);
    }

    #[test]
    fn bounded_residual_is_bijective() {
        for p in 0..256 {
            for x in 0..=255 {
                assert_eq!(restore(encode(x, p), p), x);
            }
        }
    }
    #[test]
    fn local_features_roundtrip_and_bounded_replay() {
        let job = Job::new();
        let mut img = RgbaImage {
            w: 31,
            h: 29,
            px: vec![0; 31 * 29 * 4],
        };
        let mut frames = vec![];
        let mut writer = Writer::local(false);
        for i in 0..15 {
            for (n, v) in img.px.chunks_exact_mut(4).enumerate() {
                let c = ((n + i) % 13) as u8;
                v.copy_from_slice(&[
                    c,
                    c.wrapping_mul(22),
                    c ^ 111,
                    if c % 3 == 0 { 0 } else { 255 },
                ]);
            }
            writer.add(&img, &job).unwrap();
            frames.push(img.clone());
        }
        let data = writer.finish();
        assert!(data.starts_with(LOCAL));
        let mut rd = Reader::new(&data).unwrap();
        for frame in frames {
            assert_eq!(frame.px, rd.next(31, 29, &job).unwrap().px);
        }
        rd.finish().unwrap();
        let mut trial = Trial::default();
        trial.push(&img);
        trial.push(&RgbaImage {
            w: 3072,
            h: 1024,
            px: vec![0; 12 << 20],
        });
        assert!(trial.frames.is_empty());
        assert_eq!(trial.choose(vec![1], false, &job).unwrap(), vec![1]);
    }
    #[test]
    fn replay_stops_only_when_header_and_emitted_bytes_cannot_win() {
        let job = Job::new();
        let mut trial = Trial::default();
        let frame = RgbaImage {
            w: 19,
            h: 7,
            px: (0..19 * 7 * 4).map(|n| n as u8).collect(),
        };
        trial.push(&frame);
        trial.push(&frame);
        for texture in [false, true] {
            let make = || {
                let mut w = Writer::local(false);
                if texture {
                    w.mem.texture = Some(texture::Dictionary::default());
                }
                w
            };
            let mut full = make();
            full.add(&frame, &job).unwrap();
            let boundary = full.committed() + 9;
            full.add(&frame, &job).unwrap();
            let expected = full.finish();
            let mut losing = make();
            assert!(!trial.replay(&mut losing, boundary, &job).unwrap());
            assert_eq!(losing.finish().len(), boundary);
            let mut possible = make();
            assert!(trial.replay(&mut possible, boundary + 1, &job).unwrap());
            assert_eq!(possible.finish(), expected);
        }
    }

    #[test]
    fn contexts_tiles_and_odd_edges_roundtrip() {
        let job = Job::new();
        let mut frames = Vec::new();
        for (w, h, mode) in [
            (1, 1, 0),
            (7, 17, 1),
            (67, 51, 2),
            (67, 51, 2),
            (32, 32, 3),
            (32, 32, 3),
            (17, 1, 4),
        ] {
            let mut img = RgbaImage {
                w,
                h,
                px: Vec::new(),
            };
            for i in 0..w * h {
                let g = (i * 23 + i / 3) as u8;
                img.px.extend_from_slice(&match mode {
                    0 => [255, 1, 77, 0],
                    1 => [g, g, g, 255],
                    2 => [g, g / 2, g ^ 99, if i % 2 == 0 { 0 } else { g }],
                    3 => [i as u8 % 8, g % 4, i as u8, 255],
                    _ => [g, g, g, g],
                });
            }
            frames.push(img);
        }
        for small in [false, true] {
            let mut writer = Writer::new(small);
            for img in &frames {
                writer.add(img, &job).unwrap();
            }
            let data = writer.finish();
            let verify = |buf: &[u8]| -> Result<(), String> {
                let mut reader = Reader::new(buf)?;
                for img in &frames {
                    let out = reader.next(img.w, img.h, &job)?;
                    if img.px != out.px {
                        return Err("像素不一致".into());
                    }
                }
                reader.finish()
            };
            verify(&data).unwrap();
            assert!(verify(&data[..data.len() - 1]).is_err());
            let mut bad = data;
            bad[4] = 9;
            assert!(Reader::new(&bad).is_err());
        }
    }
    #[test]
    fn legacy_tiles_and_hidden_colours() {
        let job = Job::new();
        let white = RgbaImage {
            w: 8,
            h: 8,
            px: (0..64)
                .flat_map(|i| {
                    if (i + i / 8) % 2 == 0 {
                        [255, 255, 255, 0]
                    } else {
                        [32, 40, 48, 255]
                    }
                })
                .collect(),
        };
        // Two identical 8x8 frames from the original B14D encoder.
        let legacy = [
            66, 49, 52, 68, 8, 255, 254, 1, 255, 255, 128, 5, 222, 180, 164, 156, 43, 84, 60, 131,
            226, 45, 232, 64, 15, 191, 67, 157, 96, 241, 79, 177, 128, 181, 227, 41, 39, 99, 0,
        ];
        let mut reader = Reader::new(&legacy).unwrap();
        for _ in 0..2 {
            assert_eq!(reader.next(8, 8, &job).unwrap().px, white.px);
        }
        reader.finish().unwrap();

        let mut black = white.clone();
        for p in black.px.chunks_exact_mut(4) {
            if p[3] == 0 {
                p[..3].fill(0);
            }
        }
        let mut mixed = white.clone();
        mixed.px[0] = 254;
        let frames = [&white, &black, &white, &mixed, &black];
        let mut writer = Writer::new(false);
        for img in frames {
            writer.add(img, &job).unwrap();
        }
        let mut data = writer.finish();
        assert!(data.starts_with(TAG));
        let mut reader = Reader::new(&data).unwrap();
        for img in frames {
            assert_eq!(reader.next(8, 8, &job).unwrap().px, img.px);
        }
        reader.finish().unwrap();
        data[0] = 0;
        assert!(Reader::new(&data).is_err());
    }
    #[test]
    fn bypass_noise_and_handle_cancellation() {
        let mut image = RgbaImage {
            w: 256,
            h: 256,
            px: vec![0; 256 * 256 * 4],
        };
        assert!(!noisy(&image));
        let mut seed = 1093u32;
        for v in &mut image.px {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (seed >> 24) as u8;
        }
        assert!(noisy(&image));
        let job = Job::new();
        job.cancel();
        assert!(Writer::new(false).add(&image, &job).is_err());
    }
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        // Deterministic Q5 log odds. Rounded 2^(1/32) in Q20.
        let mut ratio = 1u64 << 20;
        let mut prob = [0u16; 1025];
        for i in 0..=512 {
            let low = ((1u64 << 36) / (ratio + (1 << 20))).max(1) as u16;
            prob[512 - i] = low;
            prob[512 + i] = (65536 - low as u32) as u16;
            ratio = (ratio * 1_071_537 + (1 << 19)) >> 20;
        }
        // Heap-backed, but with statically known lengths: every u16 is
        // a valid index and no per-feature length check is necessary.
        fn table<T>(f: impl Fn(u16) -> T) -> Box<[T; 65536]> {
            let values: Vec<_> = (0..=u16::MAX).map(f).collect();
            values
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!())
        }
        let inverse = table(|p| prob.partition_point(|&x| x < p) as i16 - 512);
        let odds = table(|s| {
            let i = usize::from(s);
            let (a, b) = (4 * (i & 255) + 1, 4 * (i >> 8) + 1);
            inverse[b * 65536 / (a + b)]
        });
        Tables {
            odds,
            inverse,
            prob,
            step: table(|s| [next(s, 0), next(s, 1)]),
            gray_step: table(|s| {
                let (a, z) = (s & 255, s >> 8);
                let age = |n: u16| if n > 2 { n - n / 2 } else { n };
                [
                    (a + 1).min(255) | (age(z) << 8),
                    age(a) | ((z + 1).min(255) << 8),
                ]
            }),
        }
    })
}
// The 15 decision nodes use offsets 1..=15. Offset 0 stores the tag,
// so a lookup touches one row and a collision clears only this tree.
#[inline]
fn tagged_trees<const K: usize>(states: &mut [u16], keys: &[u32; K], prefix: u32) -> [usize; K] {
    let salt = prefix.wrapping_mul(0x85ebca6b);
    let hashes = keys.map(|k| (k ^ salt).wrapping_mul(0x9e3779b9));
    let offsets = std::array::from_fn(|i| i * CELLS + ((hashes[i] >> 17) as usize) * 16);
    #[cfg(target_arch = "x86_64")]
    for &offset in &offsets {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: SSE is baseline on x86-64. Each feature has its own
        // CELLS-entry bank, and the hash selects one complete 16-slot row.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(states.as_ptr().wrapping_add(offset).cast()) };
    }
    for (offset, hash) in offsets.into_iter().zip(hashes) {
        let row = &mut states[offset..offset + 16];
        if row[0] != hash as u16 {
            row.fill(0);
            row[0] = hash as u16;
        }
    }
    offsets
}

struct Model {
    net: Option<Box<neural::Predictor>>,
    conditional: Conditional,
    states: Vec<u16>,
    calibrate: Vec<u16>,
    weights: Vec<[i32; N]>,
    lut: &'static Tables,
    flags: Vec<u16>,
}
#[inline]
fn next(old: u16, bit: u32) -> u16 {
    let mut a = old & 255;
    let mut b = old >> 8;
    if bit == 1 {
        b = (b + 1).min(255);
        if a > 5 {
            a -= a / 3;
        }
    } else {
        a = (a + 1).min(255);
        if b > 5 {
            b -= b / 3;
        }
    }
    a | (b << 8)
}
impl Model {
    fn new(modern: bool) -> Self {
        let lut = tables();
        Self {
            net: None,
            conditional: Conditional::new(modern),
            states: vec![0; FEATURES * CELLS],
            calibrate: (0..4 * 256 * 33).map(|i| lut.prob[i % 33 * 32]).collect(),
            weights: vec![
                [
                    640, 400, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 150, 150,
                    150, 150, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
                ];
                4 * 8 * 32
            ],
            lut,
            flags: vec![0; 131072],
        }
    }
    #[inline]
    fn copy<C: neural::Codes, const MODERN: bool>(
        &mut self,
        c: &mut C,
        k: usize,
        ctx: usize,
        b: bool,
        near: [[u8; 4]; 6],
        run: usize,
        layer: Option<usize>,
    ) -> bool {
        if MODERN {
            return self.conditional.copy(
                self.lut,
                c,
                k,
                ctx,
                b,
                near,
                run,
                layer,
                self.net.as_deref_mut(),
            );
        }
        let slot = 8192 + (ctx * 192 + k);
        let old = self.flags[slot];
        let total = (old & 255) + (old >> 8);
        let strength = (total as i32 * 14).min(216);
        let p1 = self.lut.odds[self.flags[k] as usize] as i32;
        let p2 = self.lut.odds[old as usize] as i32;
        let p = self.lut.prob[(512 + ((p1 * (256 - strength) + p2 * strength) >> 8)) as usize];
        let result = c.code(b as u32, p as u32);
        self.flags[slot] = next(old, result);
        self.flags[k] = next(self.flags[k], result);
        result != 0
    }
    fn flag<C: Coder>(&mut self, c: &mut C, k: usize, b: bool) -> bool {
        let s = &mut self.flags[k];
        let (a, z) = ((*s & 255) as u32, (*s >> 8) as u32);
        let p = (4 * z + 1) * 65536 / (4 * a + 4 * z + 2);
        let v = c.code(b as u32, p);
        *s = next(*s, v);
        v != 0
    }
    // The first four bits and the low nibble have separate tagged prefix trees.
    #[inline]
    fn symbol<C: neural::Codes, const MODERN: bool>(
        &mut self,
        c: &mut C,
        keys: [u32; FEATURES],
        group: usize,
        value: u8,
        palette: [u8; 4],
        gray: bool,
        base: usize,
        rows: [usize; VOTES],
        reference: Option<neural::Reference>,
        detail: bool,
    ) -> u8 {
        let steps = if gray {
            &self.lut.gray_step
        } else {
            &self.lut.step
        };
        let mut votes = MODERN.then(|| self.conditional.votes(rows));
        let rate_shift = if detail && group % 4 == 1 {
            18
        } else if gray {
            20
        } else if MODERN {
            17
        } else {
            18
        };
        let mut prefix = 1u32;
        for high in [4, 0] {
            let at = tagged_trees(&mut self.states, &keys, prefix);
            // Borrow each disjoint bank once for this nibble.
            let mut banks = self.states.chunks_exact_mut(CELLS);
            let trees: [&mut [u16; 16]; FEATURES] = std::array::from_fn(|i| {
                let offset = at[i] - i * CELLS;
                let bank = banks.next().unwrap();
                (&mut bank[offset..offset + 16]).try_into().unwrap()
            });
            let mut node = 1;
            for shift in (high..high + 4).rev() {
                let w = &mut self.weights[group * 8 + shift];
                let mut x = [0i32; N];
                let mut sum = 0;
                for i in 0..FEATURES {
                    x[i] = self.lut.odds[trees[i][node] as usize] as i32;
                    sum += x[i] * w[i];
                }
                let matched = |v: u8| -> i32 {
                    let full = v as u32 + 256;
                    if (full >> (shift + 1)) == prefix {
                        (((full >> shift) & 1) as i32 * 2 - 1) * 48
                    } else {
                        0
                    }
                };
                x[18] = matched(palette[0]) + matched(palette[1]);
                x[19] = matched(palette[2]) + matched(palette[3]);
                sum += x[18] * w[18] + x[19] * w[19];
                if let Some(votes) = &mut votes {
                    let values = votes.split(prefix as usize, shift, base, self.lut);
                    for (i, value) in values.into_iter().enumerate() {
                        x[i + 20] = value;
                        sum += value * w[i + 20];
                    }
                }
                let logit = (512 + ((sum + 2048) >> 12)).clamp(0, 1023) as usize;
                let p = self.lut.prob[logit] as u32;
                let idx = ((group / 32) * 256 + prefix as usize) * 33 + logit / 32;
                let fraction = logit as u32 % 32;
                let ap = &mut self.calibrate[idx..idx + 2];
                let adjusted = (ap[0] as u32 * (32 - fraction) + ap[1] as u32 * fraction) >> 5;
                let bit = ((value >> shift) & 1) as u32;
                let plain = (p + adjusted) >> 1;
                let b = if let (Some(s), Some(net)) = (reference, &mut self.net) {
                    net.residual(
                        self.lut,
                        c,
                        bit,
                        plain,
                        logit as i32 - 512,
                        group,
                        shift,
                        matched(s.symbol),
                        s,
                        prefix,
                        &x,
                    )
                } else if let Some(m) = self
                    .net
                    .as_mut()
                    .and_then(|n| n.focus.as_mut())
                    .and_then(|f| f.latent.as_mut())
                {
                    m.residual(self.lut, c, bit, plain, plain, group, prefix)
                } else {
                    c.code(bit, plain)
                };
                let error = ((b as i32) << 16) - p as i32;
                for v in ap {
                    *v = (*v as i32 + ((((b as i32) << 16) - *v as i32 + 64) >> 7)).clamp(1, 65535)
                        as u16;
                }
                for i in 0..FEATURES {
                    let slot = &mut trees[i][node];
                    *slot = steps[*slot as usize][b as usize];
                }
                for i in 0..if MODERN { N } else { FEATURES + 2 } {
                    w[i] = (w[i] + ((x[i] * error + (1 << (rate_shift - 1))) >> rate_shift))
                        .clamp(-4096, 12288);
                }
                prefix = prefix * 2 + b;
                node = node * 2 + b as usize;
            }
        }
        prefix as u8
    }
}
#[inline]
fn q(v: i32) -> u32 {
    let a = 32 - v.unsigned_abs().leading_zeros();
    if v < 0 {
        a + 8
    } else {
        a
    }
}
#[inline]
fn med(a: i32, b: i32, d: i32) -> i32 {
    (a + b - d).clamp(a.min(b), a.max(b))
}
#[inline]
fn fold(v: i32) -> u8 {
    let x = v as i8 as i32;
    ((x << 1) ^ (x >> 31)) as u8
}
#[inline]
fn encode(v: u8, p: i32) -> u8 {
    let d = v as i32 - p;
    if d.abs() > p.min(255 - p) {
        if p < 128 {
            v
        } else {
            255 - v
        }
    } else {
        fold(d)
    }
}
fn restore(s: u8, p: i32) -> u8 {
    if s as i32 > 2 * p.min(255 - p) {
        if p < 128 {
            s
        } else {
            255 - s
        }
    } else {
        (p + unfold(s)) as u8
    }
}
fn unfold(s: u8) -> i32 {
    ((s >> 1) as i32) ^ -((s & 1) as i32)
}
fn number<C: Coder>(c: &mut C, x: usize, bits: usize) -> usize {
    (0..bits).rev().fold(0, |v, i| {
        v * 2 + c.code(((x >> i) & 1) as u32, 32768) as usize
    })
}
type Patch = [[u8; 32]; 8];
// Retain at most 4 MiB of reference frames and a bounded tile dictionary.
// A causal six-pixel context can recur away from the tile grid.
// Both sides update only on escapes from the spatial and frame predictors.
#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    pixel: [u8; 4],
    confidence: u8,
}
fn feature(near: [[u8; 4]; 6]) -> u64 {
    near.into_iter().fold(0x517cc1b727220a95u64, |h, p| {
        (h ^ u64::from(u32::from_le_bytes(p)))
            .rotate_left(21)
            .wrapping_mul(0x9e3779b185ebca87)
    })
}

struct Memory {
    detail: Option<Box<detail::State>>,
    regions: Option<regions::Predictor>,
    atlas: Option<atlas::Atlas>,
    texture: Option<texture::Dictionary>,
    features: Vec<Entry>,
    model: Model,
    patches: Vec<Option<Box<Patch>>>,
    recent: VecDeque<RgbaImage>,
    bytes: usize,
}
impl Memory {
    fn new(modern: bool) -> Self {
        Self {
            detail: None,
            texture: None,
            regions: None,
            atlas: None,
            features: Vec::new(),
            model: Model::new(modern),
            patches: vec![None; 1 << if modern { SLOT_BITS } else { OLD_BITS }],
            recent: VecDeque::new(),
            bytes: 0,
        }
    }
    fn reference(&self, img: &RgbaImage) -> usize {
        let mut best = (0, 0);
        for (i, p) in self.recent.iter().enumerate() {
            if (p.w, p.h) != (img.w, img.h) {
                continue;
            }
            let same = img
                .px
                .chunks_exact(4)
                .zip(p.px.chunks_exact(4))
                .step_by((img.px.len() / 4096).max(1))
                .filter(|(a, b)| a == b)
                .count();
            if same > best.0 {
                best = (same, i + 1);
            }
        }
        best.1
    }
    fn remember(&mut self, img: RgbaImage) {
        if img.px.len() > 4 << 20 {
            return;
        }
        self.bytes += img.px.len();
        self.recent.push_front(img);
        while self.bytes > 4 << 20 || self.recent.len() > 7 {
            self.bytes -= self.recent.pop_back().unwrap().px.len();
        }
    }
    fn image<C: neural::Codes, const WRITE: bool, const TILE: usize, const MODERN: bool>(
        &mut self,
        c: &mut C,
        img: &mut RgbaImage,
        job: &Job,
    ) -> Result<(), String> {
        let (w, h) = (img.w as usize, img.h as usize);
        if let Some(state) = &mut self.detail {
            state.begin(img.w, img.h)?;
        }
        if let Some(r) = &mut self.regions {
            r.begin::<_, WRITE>(c, img, job)?;
            if let Some(focus) = self.model.net.as_mut().and_then(|n| n.focus.as_mut()) {
                focus.begin::<_, WRITE>(c, w, h, r.bank.len())?;
            }
        }
        if let Some(t) = &mut self.atlas {
            t.begin(w, h);
        }
        let id = number(c, if WRITE { self.reference(img) } else { 0 }, 3);
        let prior = if id == 0 {
            None
        } else {
            Some(
                self.recent
                    .get(id - 1)
                    .filter(|p| p.w == img.w && p.h == img.h)
                    .ok_or("无效的均衡档参考图")?,
            )
        };
        let gray = c.code(
            (WRITE && img.px.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2])) as u32,
            32768,
        ) == 1;
        let opaque = c.code(
            (WRITE && img.px.chunks_exact(4).all(|p| p[3] == 255)) as u32,
            32768,
        ) == 1;
        let mut copy = vec![false; w.div_ceil(TILE)];
        let mut err = vec![[0i16; 4]; w];
        let data = &mut img.px;
        let model = &mut self.model;
        model.conditional.begin();
        let slot_bits = if MODERN { SLOT_BITS } else { OLD_BITS };
        let mut last_hit = false;
        for y in 0..h {
            if y % TILE == 0 {
                job.check()?;
                copy.fill(false);
                if y + TILE <= h {
                    for (tx, skip) in copy.iter_mut().take(w / TILE).enumerate() {
                        let start = (y * w + tx * TILE) * 4;
                        let mut slot = 0;
                        let mut matched = false;
                        if WRITE {
                            let tile = patch::<TILE>(data, start, w);
                            slot = key(&tile, slot_bits);
                            matched = self.patches[slot].as_deref() == Some(&tile)
                                && tile.iter().take(TILE).any(|row| {
                                    row[..TILE * 4].chunks_exact(4).any(|v| v != &tile[0][..4])
                                });
                        }
                        *skip = model.flag(c, 4096 + last_hit as usize, matched);
                        if *skip {
                            slot = number(c, slot, slot_bits);
                            let p = self.patches[slot].as_ref().ok_or("无效的共享图块")?;
                            if !WRITE {
                                for (r, row) in p.iter().take(TILE).enumerate() {
                                    let off = start + r * w * 4;
                                    data[off..off + TILE * 4].copy_from_slice(&row[..TILE * 4]);
                                }
                            }
                        } else if let Some(dict) = &mut self.texture {
                            *skip =
                                dict.code::<_, WRITE>(c, model, data, start / 4, w, last_hit)?;
                        }
                        last_hit = *skip;
                    }
                }
            }
            let mut left_err = [0i16; 4];
            let mut matched = false;
            let mut run = 0usize;
            for x in 0..w {
                let pos = 4 * (y * w + x);
                let mut copied = copy[x / TILE];
                let source = self.regions.as_ref().and_then(|r| r.reference(x, y));
                let exact = source.filter(|_| self.regions.as_ref().is_some_and(|r| r.exact(x, y)));
                if let Some(t) = &mut self.atlas {
                    copied |= t.texture::<_, WRITE>(c, data, w, x, y, copied || exact.is_some());
                }
                let px = |off: usize| -> [u8; 4] { data[off..off + 4].try_into().unwrap() };
                let a = if x > 0 { px(pos - 4) } else { [0; 4] };
                let b = if y > 0 { px(pos - w * 4) } else { [0; 4] };
                let d = if y > 0 && x > 0 {
                    px(pos - w * 4 - 4)
                } else {
                    [0; 4]
                };
                let ne = if y > 0 && x + 1 < w {
                    px(pos - w * 4 + 4)
                } else {
                    b
                };
                let mut val = if WRITE { px(pos) } else { [0; 4] };
                let mut residual = [0i16; 4];
                let mut context = None;
                let near = [
                    a,
                    b,
                    d,
                    ne,
                    if x > 1 { px(pos - 8) } else { a },
                    if y > 1 { px(pos - 8 * w) } else { b },
                ];
                if let Some(p) = exact {
                    val = p;
                    copied = true;
                } else if !copied {
                    let k = usize::from(a == b)
                        + 2 * usize::from(a == d)
                        + 4 * usize::from(b == d)
                        + 8 * usize::from(b == ne)
                        + 16 * usize::from(matched)
                        + 32 * usize::from(gray);
                    let ctx = (usize::from(a[3] == 0)
                        + 2 * usize::from(a[3] == 255)
                        + 3 * usize::from(b[3] == 0)
                        + 6 * usize::from(b[3] == 255))
                        * 36
                        + 6 * (q(a[1].abs_diff(b[1]) as i32).min(5) as usize)
                        + q(b[1].abs_diff(ne[1]) as i32).min(5) as usize;
                    if let Some(net) = &mut model.net {
                        let patch = self
                            .regions
                            .as_ref()
                            .and_then(|r| r.patch(x, y))
                            .or_else(|| prior.map(|p| neural::Patch::at(&p.px, w, pos / 4, false)));
                        if let (Some(focus), Some(r)) = (&mut net.focus, &self.regions) {
                            focus.prepare(&r.bank, x, y, a, b, patch, &data[..pos]);
                        }
                        net.prepare(patch, a, b);
                    }
                    let guess = if a == d { b } else { a };
                    let layer = self
                        .atlas
                        .as_ref()
                        .and_then(|t| t.layer(pos / 4, x, source, a, b));
                    if model.copy::<_, MODERN>(c, k, ctx, WRITE && val == guess, near, run, layer) {
                        val = guess;
                        copied = true;
                    } else if a != b {
                        let other = if guess == a { b } else { a };
                        if model.copy::<_, MODERN>(
                            c,
                            64 + k,
                            ctx,
                            WRITE && val == other,
                            near,
                            run,
                            layer,
                        ) {
                            val = other;
                            copied = true;
                        }
                    }
                    if !copied {
                        if let (Some(r), Some(src)) = (&mut self.regions, source) {
                            if let Some(p) = r.predict(c, src, val, a, b, model.net.as_deref_mut())
                            {
                                val = p;
                                copied = true;
                            }
                        }
                    }
                    if !copied {
                        if let Some(t) = &mut self.atlas {
                            if let Some(p) = t.predict(c, pos / 4, x, source, val, a, b) {
                                val = p;
                                copied = true;
                            }
                        }
                    }
                    if !copied {
                        if let Some(prev) = prior {
                            let s = &prev.px[pos..pos + 4];
                            if s != a
                                && s != b
                                && model.copy::<_, MODERN>(
                                    c,
                                    128 + k,
                                    ctx,
                                    WRITE && val == s,
                                    near,
                                    run,
                                    layer,
                                )
                            {
                                val.copy_from_slice(s);
                                copied = true;
                            }
                        }
                    }
                    if !copied && !self.features.is_empty() {
                        let hash = feature(near);
                        let entry = &self.features[(hash as usize) & 65535];
                        context = Some(hash);
                        if entry.confidence != 0
                            && entry.key == hash
                            && model.flag(
                                c,
                                5000 + usize::from(entry.confidence) + 8 * usize::from(a == b),
                                WRITE && entry.pixel == val,
                            )
                        {
                            copied = true;
                            val = entry.pixel;
                        }
                    }
                } else if !WRITE {
                    val = px(pos);
                }
                if !opaque && !copied {
                    if let Some(state) = &mut self.detail {
                        if let Some(p) = state.propose(model, c, val, near) {
                            val = p;
                            copied = true;
                        }
                    }
                }
                run = if copied { run + 1 } else { 0 };
                matched = copied;
                if !copied {
                    if opaque {
                        val[3] = 255;
                    }
                    // Opaque grayscale may also carry reversible palette ranks.
                    // Tiny frames rarely have enough samples for the local CDF.
                    let joint = self.atlas.as_mut().filter(|t| t.mode & atlas::JOINT != 0);
                    let rank = gray && opaque && w * h >= 512 && joint.is_some();
                    let joint = if let Some(t) = joint {
                        t.stats.ranks += usize::from(rank);
                        t.stats.paired += usize::from(!gray);
                        true
                    } else {
                        false
                    };
                    for (channel, &j) in [3usize, 1, 0, 2].iter().enumerate() {
                        if (channel == 0 && opaque) || (channel >= 2 && gray) {
                            continue;
                        }
                        let (l, u, ul, ur) = (a[j] as i32, b[j] as i32, d[j] as i32, ne[j] as i32);
                        let g = if channel >= 2 { residual[1] as i32 } else { 0 };
                        let base = med(l, u, ul);
                        let pred = if rank {
                            0
                        } else if channel >= 2 {
                            let p = med(l - a[1] as i32, u - b[1] as i32, ul - d[1] as i32)
                                + val[1] as i32;
                            p.clamp(0, 255)
                        } else {
                            base
                        };
                        let prediction = self.detail.as_ref().map(|state| state.predict(x, j, near, val, pred));
                        let pred = prediction.as_ref().map_or(pred, |p| p.value);
                        let eg = if channel >= 2 {
                            g
                        } else if channel == 1 {
                            residual[3] as i32
                        } else {
                            0
                        };
                        let le = left_err[j] as i32;
                        let ue = err[x][j] as i32;
                        let act = q((le.abs() + ue.abs()).min(255));
                        let band = if channel == 0 {
                            0
                        } else if val[3] == 255 || (self.detail.is_some() && val[3] >= 240) {
                            1
                        } else if val[3] == 0 {
                            2
                        } else {
                            3
                        };
                        let k = channel as u32 + 4 * gray as u32;
                        let shape = q(l - ul) + 17 * q(u - ul) + 289 * q(ur - u);
                        let equal = (l == u) as u32
                            + 2 * (l == ul) as u32
                            + 4 * (u == ul) as u32
                            + 8 * (u == ur) as u32;
                        let ww = near[4][j] as i32;
                        let nn = near[5][j] as i32;
                        let e = |v: i32| encode(v.clamp(0, 255) as u8, pred) as u32;
                        let color = if channel >= 2 {
                            e(l + val[1] as i32 - a[1] as i32)
                                + 256 * e(u + val[1] as i32 - b[1] as i32)
                        } else {
                            e(ul) + 256 * e(ur)
                        };
                        let above = if channel >= 2 {
                            let delta = val[1] as i32 - b[1] as i32;
                            e(u + delta)
                        } else {
                            e(ul)
                        };
                        let left = if channel >= 2 {
                            e(l + val[1] as i32 - a[1] as i32)
                        } else {
                            e(ur)
                        };
                        let r = prior.map_or(0, |frame| e(frame.px[pos + j] as i32));
                        let mut keys = [
                            k + 8 * (act + 9 * band),
                            k + 8 * (q(le) + 17 * q(ue) + 289 * q(eg)),
                            k + 8 * (shape + 4913 * band),
                            k + 8 * (l as u32 + 256 * u as u32 + 65536 * equal),
                            k + 8 * (pred as u32 + 256 * act + 2304 * q(eg)),
                            k + 8 * (equal + 16 * q(eg) + 272 * act + 2448 * band),
                            k + 8
                                * ((pred as u32 >> 3)
                                    + 32 * q(l - u)
                                    + 544 * q(eg)
                                    + 9248 * (ur > u) as u32),
                            k + 8 * (e(l) + 256 * e(u)),
                            k + 8 * (e(l + u - ul) + 256 * band),
                            k + 8 * (color + 65536 * band),
                            k + 8 * (e(2 * l - ww) + 256 * e(2 * u - nn)),
                            k + 8 * (fold(eg) as u32 + 256 * e(l) + 65536 * band),
                            k + 8 * if channel >= 2 {
                                (pred - val[1] as i32 + 255) as u32 + 512 * fold(eg) as u32
                            } else {
                                q(u - l) + 17 * (pred as u32)
                            },
                            k + 8 * if channel == 3 {
                                fold(residual[2] as i32) as u32 + 256 * fold(eg) as u32
                            } else {
                                r + 256 * equal
                            },
                            k + 8 * (e(u) + 256 * e(ur) + 65536 * band),
                            k + 8 * (e((l + u + 1) >> 1) + 256 * band),
                            k + 8 * if channel == 3 {
                                e(l + val[0] as i32 - a[0] as i32)
                                    + 256 * e(u + val[0] as i32 - b[0] as i32)
                            } else {
                                e(l + ur - u) + 256 * e(u + ul - l)
                            },
                            k + 8
                                * ((pred as u32)
                                    + 256 * (val[1] as u32) * u32::from(channel >= 2)
                                    + 65536 * band),
                        ];
                        let activity = if let Some(p) = &prediction {
                            p.refine(&mut keys, channel, k, band, act, equal, eg, residual[0], le, ue);
                            p.noise
                        } else {
                            act
                        };
                        let group = channel * 32 + (activity.min(7) as usize) * 4 + band as usize;
                        let mut rows = bins(channel, val, l, u, gray);
                        if rank {
                            conditional::rank_bins(&mut rows, l, u, ur, source.map(|p| p[j]));
                            keys[4] = k + 8 * (base as u32 + 256 * act);
                            keys[17] = k + 8 * (l as u32 + 256 * ur as u32);
                        }
                        if joint {
                            // Factor the joint residual using only channels already decoded.
                            let mix = |z: u32| k + 8 * z;
                            if channel == 3 {
                                let er = residual[0] as i32;
                                keys[13] = mix(fold(er) as u32 + 256 * fold(eg) as u32);
                                keys[14] = mix(q(er) + 17 * q(eg) + 289 * act + 2601 * band);
                                keys[10] =
                                    mix(e(pred + er) + 256 * e(l + val[0] as i32 - a[0] as i32));
                            } else if channel == 2 {
                                keys[13] =
                                    mix(fold(eg) as u32 + 256 * q(residual[3] as i32) + 4352 * act);
                                keys[14] = mix(q(eg)
                                    + 17 * act
                                    + 153 * band
                                    + 612 * (pred == val[1] as i32) as u32);
                            }
                            if let Some(p) = source {
                                keys[16] = mix(e(p[j] as i32) + 256 * equal + 4096 * q(eg));
                            }
                        }
                        if let Some(m) = model
                            .net
                            .as_mut()
                            .and_then(|n| n.focus.as_mut())
                            .and_then(|f| f.latent.as_mut())
                        {
                            m.channel(j, pred);
                            if let Some(lift) = &mut m.lift {
                                // Only forward channels that precede j in A,G,R,B order.
                                let known = [
                                    if channel >= 1 { val[3] } else { 0 },
                                    if channel >= 2 { val[1] } else { 0 },
                                    if channel >= 3 { val[0] } else { 0 },
                                ];
                                lift.channel(channel, pred, [a, b, d, ne], known, gray, eg, le, ue);
                            }
                        }
                        let reference = model
                            .net
                            .as_ref()
                            .and_then(|net| net.reference(j, pred, gray));
                        let sym = model.symbol::<_, MODERN>(
                            c,
                            keys,
                            group,
                            encode(val[j], pred),
                            [e(l) as u8, e(u) as u8, left as u8, above as u8],
                            gray,
                            pred as usize,
                            rows,
                            reference,
                            self.detail.is_some(),
                        );
                        val[j] = restore(sym, pred);
                        if let (Some(state), Some(p)) = (&mut self.detail, &prediction) {
                            state.learn(j, val[j], p);
                        }
                        if let (Some(s), Some(net)) = (reference, &mut model.net) {
                            net.learn(s, val[j]);
                        }
                        if MODERN {
                            model.conditional.learn(rows, val[j]);
                        }
                        let origin = if channel >= 2 { pred } else { base };
                        residual[j] = (val[j] as i32 - origin) as i16;
                    }
                    if gray {
                        val[0] = val[1];
                        val[2] = val[1];
                    }
                }
                if let Some(t) = &mut self.atlas {
                    t.learn(pos / 4, x, source, val);
                }
                if !WRITE {
                    data[pos..pos + 4].copy_from_slice(&val);
                }
                if let (Some(r), Some(src)) = (&mut self.regions, source) {
                    r.learn(src, val);
                }
                if let Some(key) = context {
                    let entry = &mut self.features[(key as usize) & 65535];
                    if entry.key == key && entry.pixel == val {
                        entry.confidence = (entry.confidence + 1).min(7);
                    } else {
                        *entry = Entry {
                            key,
                            pixel: val,
                            confidence: 1,
                        };
                    }
                }
                if let Some(state) = &mut self.detail {
                    state.finish_pixel(x, val);
                }
                err[x] = residual;
                left_err = residual;
            }
            if (y + 1) % TILE == 0 {
                for tx in 0..w / TILE {
                    let p = patch::<TILE>(data, ((y + 1 - TILE) * w + tx * TILE) * 4, w);
                    let slot = key(&p, slot_bits);
                    if self.patches[slot].as_deref() != Some(&p) {
                        self.patches[slot] = Some(Box::new(p));
                    }
                }
            }
        }
        Ok(())
    }
}
fn patch<const TILE: usize>(data: &[u8], start: usize, w: usize) -> Patch {
    let mut tile = [[0; 32]; 8];
    for (i, row) in tile.iter_mut().take(TILE).enumerate() {
        let off = start + i * w * 4;
        row[..TILE * 4].copy_from_slice(&data[off..off + TILE * 4]);
    }
    tile
}
fn key(p: &Patch, slot_bits: usize) -> usize {
    let mut h = 0u32;
    for row in p {
        h = h.rotate_left(5) ^ crc32fast::hash(row);
    }
    (h.wrapping_mul(0x9e3779b9) >> (32 - slot_bits)) as usize
}
// Cheap gate for raw noise: low adjacent correlation in all three colour channels.
// A false positive only bypasses this candidate; the original predictor is kept.
pub(super) fn noisy(img: &RgbaImage) -> bool {
    if img.px.len() < 65536 {
        return false;
    }
    let step = (img.px.len() / 4 / 1024).max(1);
    let mut close = 0usize;
    let mut n = 0;
    for i in (1..img.px.len() / 4).step_by(step) {
        for c in 0..3 {
            close += usize::from(img.px[4 * i + c].abs_diff(img.px[4 * i - 4 + c]) <= 8);
            n += 1;
        }
    }
    close * 10 < n
}

pub(super) struct Writer {
    switched: bool,
    mem: Memory,
    enc: neural::Streams,
    small: bool,
}
impl Writer {
    pub(super) fn new(small: bool) -> Self {
        Self {
            switched: false,
            mem: Memory::new(true),
            enc: neural::Streams::default(),
            small,
        }
    }
    pub(super) fn committed(&self) -> usize {
        self.enc.committed()
    }

    fn enable_network(&mut self, mode: u8) {
        self.mem.model.net = Some(Box::new(neural::Predictor::new(mode)));
        self.enc.learned = Some(Enc::new());
    }
    fn local(small: bool) -> Self {
        let mut w = Self::new(small);
        w.mem.features = vec![Entry::default(); 65536];
        w
    }
    // A single range coder, reference bank and probability model span all
    // frames. Park only the detail-specific state during ordinary frames.
    fn add_switched(&mut self, img: &RgbaImage, rich: bool, job: &Job) -> Result<(), String> {
        job.check()?;
        detail::check_size(img.w, img.h)?;
        self.switched = true;
        let active = self.mem.model.flag(&mut self.enc, 4101, rich);
        let parked = if active { None } else { self.mem.detail.take() };
        let result = self.add(img, job);
        if let Some(state) = parked {
            self.mem.detail = Some(state);
        }
        result
    }

    pub(super) fn add(&mut self, img: &RgbaImage, job: &Job) -> Result<(), String> {
        job.check()?;
        let mut frame = img.clone();
        // Store a single flag only when every fully transparent pixel can be restored exactly.
        let white = img
            .px
            .chunks_exact(4)
            .all(|p| p[3] != 0 || p[..3] == [255; 3]);
        if self.mem.model.flag(&mut self.enc, 4100, white) {
            for p in frame.px.chunks_exact_mut(4) {
                if p[3] == 0 {
                    p[..3].fill(0)
                }
            }
        }
        if self.small {
            self.mem
                .image::<_, true, 4, true>(&mut self.enc, &mut frame, job)?;
        } else {
            self.mem
                .image::<_, true, 8, true>(&mut self.enc, &mut frame, job)?;
        }
        if let Some(d) = &mut self.mem.texture {
            d.remember(&frame, true, job)?;
        }
        if let Some(r) = &mut self.mem.regions {
            r.remember(&frame);
        }
        if let Some(t) = &mut self.mem.atlas {
            t.remember(&frame, job)?;
        }
        self.mem.remember(frame);
        Ok(())
    }
    pub(super) fn finish(self) -> Vec<u8> {
        let detail = self.mem.detail.is_some();
        let mut data = if self.switched {
            detail::SWITCH
        } else if detail {
            detail::TAG
        } else if self.mem.atlas.is_some() {
            ATLAS
        } else if self.mem.regions.is_some() {
            REGIONS
        } else if let Some(dict) = &self.mem.texture {
            if dict.approximate {
                APPROX
            } else {
                TEXTURE
            }
        } else if self.mem.features.is_empty() {
            TAG
        } else {
            LOCAL
        }
        .to_vec();
        data.push(if self.small {
            4
        } else if self.mem.texture.is_some() && !self.mem.features.is_empty() {
            0x88
        } else {
            8
        });
        if let Some(t) = &self.mem.atlas {
            data.push(t.mode);
        }
        let mut stream = self.enc.plain.finish();
        if let (Some(net), Some(alt)) = (self.mem.model.net, self.enc.learned) {
            let learned = alt.finish();
            if learned.len() < stream.len() {
                data[..4].copy_from_slice(NEURAL);
                data[5] = net.mode;
                stream = learned;
            }
            if let (Some(focus), Some(alt)) = (net.focus, self.enc.attention) {
                let attention = alt.finish();
                if attention.len() < stream.len() {
                    data[..4].copy_from_slice(ATTENTION);
                    data[5] = focus.mode;
                    stream = attention;
                }
                if let (Some(model), Some(alt)) = (focus.latent, self.enc.latent) {
                    let candidate = alt.finish();
                    if candidate.len() < stream.len() {
                        data[..4].copy_from_slice(LATENT);
                        data[5] = focus.mode | (model.mode << 2);
                        stream = candidate;
                    }
                    if let (Some(lift), Some(alt)) = (model.lift, self.enc.lifting) {
                        let candidate = alt.finish();
                        if candidate.len() < stream.len() {
                            data[..4].copy_from_slice(LIFT);
                            data[5] = focus.mode | (lift.mode << 2);
                            stream = candidate;
                        }
                        if let Some(alt) = self.enc.identity {
                            let identity = alt.finish();
                            if identity.len() < stream.len() {
                                data[..4].copy_from_slice(LIFT);
                                data[5] = focus.mode | (lifting::GLOBAL << 2);
                                stream = identity;
                            }
                        }
                        if let (Some(f), Some(enc)) = (lift.factor, self.enc.factor) {
                            let alt = enc.finish();
                            if alt.len() < stream.len() {
                                data[..4].copy_from_slice(FACTOR);
                                data[5] = focus.mode | (f.mode << 2);
                                stream = alt;
                            }
                        }
                        if let Some(enc) = self.enc.scale {
                            let alt = enc.finish();
                            if alt.len() < stream.len() {
                                data[..4].copy_from_slice(FACTOR);
                                data[5] = focus.mode | (factor::SCALE << 2);
                                stream = alt;
                            }
                        }
                        if let Some(enc) = self.enc.chroma {
                            let alt = enc.finish();
                            if alt.len() < stream.len() {
                                data[..4].copy_from_slice(CHROMA);
                                data[5] = focus.mode;
                                stream = alt;
                            }
                        }
                    }
                }
            }
        }
        data.extend_from_slice(&stream);
        if detail {
            let crc = crc32fast::hash(&data);
            data.extend_from_slice(&crc.to_le_bytes());
        }
        data
    }
}
// Keep a bounded replay buffer for a second, local-context stream.
#[derive(Default)]
pub(super) struct Trial {
    frames: Vec<RgbaImage>,
    bytes: usize,
}
impl Trial {
    pub(super) fn push(&mut self, img: &RgbaImage) {
        self.bytes += img.px.len();
        if self.bytes <= 12 << 20 {
            self.frames.push(img.clone());
        } else {
            self.frames.clear();
        }
    }
    // A local or texture replay has a five-byte header and four-byte
    // finalizer. Only strict improvements displace the earlier candidate.
    fn replay(&self, extra: &mut Writer, budget: usize, job: &Job) -> Result<bool, String> {
        for img in &self.frames {
            if extra.committed() + 9 >= budget {
                job.check()?;
                return Ok(false);
            }
            extra.add(img, job)?;
        }
        Ok(true)
    }

    pub(super) fn choose(self, base: Vec<u8>, small: bool, job: &Job) -> Result<Vec<u8>, String> {
        if self.frames.len() < 2 {
            return Ok(base);
        }
        let mut best = base;
        if self.frames.len() >= 12 && self.bytes <= 4 << 20 {
            let mut extra = Writer::local(small);
            if self.replay(&mut extra, best.len(), job)? {
                let data = extra.finish();
                if data.len() < best.len() {
                    best = data;
                }
            }
        }
        if small {
            return Ok(best);
        }
        let (exact, near) = texture::worthwhile(&self.frames, self.bytes, job)?;
        let local = best.starts_with(LOCAL);
        // B20D already searches exact matches. Avoid a third full replay
        // on large shards. Tiny sprites can still benefit from B19D.
        for approximate in [false, true] {
            if approximate && !near || !approximate && (!exact || near && self.bytes > 4 << 20) {
                continue;
            }
            let mut extra = if local {
                Writer::local(false)
            } else {
                Writer::new(false)
            };
            extra.mem.texture = Some(if approximate {
                texture::Dictionary::with_residuals()
            } else {
                texture::Dictionary::default()
            });
            if !self.replay(&mut extra, best.len(), job)? {
                continue;
            }
            let d = extra.mem.texture.as_ref().unwrap();
            let stats = (
                d.hits,
                d.shifted,
                d.mapped,
                d.reused,
                d.partial,
                d.corrections,
            );
            let data = extra.finish();
            job.log(format!(
                "{}纹理候选 {} B，原候选 {} B，引用 {}，错位 {}，映射 {}，参数复用 {}，残差块 {}，修正像素 {}",
                if approximate {"近似"} else {"精确"},data.len(),best.len(),stats.0,stats.1,stats.2,stats.3,stats.4,stats.5
            ));
            if data.len() < best.len() {
                best = data;
            }
        }
        Ok(best)
    }
}

pub(super) struct Reader<'a> {
    switched: bool,
    mem: Memory,
    dec: Dec<'a>,
    modern: bool,
    small: bool,
}
impl<'a> Reader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Result<Self, String> {
        let switched = data.starts_with(detail::SWITCH);
        let detail = switched || data.starts_with(detail::TAG);
        let data = if detail { detail::checked(data)? } else { data };
        if !supports(data)
            || data.len() < 9
            || !(if data.starts_with(TEXTURE) || data.starts_with(APPROX) {
                matches!(data[4], 8 | 0x88)
            } else {
                matches!(data[4], 4 | 8)
            })
        {
            return Err("均衡码流截断".into());
        }
        let chroma = data.starts_with(CHROMA);
        let factor = chroma || data.starts_with(FACTOR);
        let lifting = factor || data.starts_with(LIFT);
        let latent = lifting || data.starts_with(LATENT);
        let attention = latent || data.starts_with(ATTENTION);
        let network = attention || data.starts_with(NEURAL);
        let layered = network || data.starts_with(ATLAS);
        if layered {
            let allowed = if chroma {
                attention::ALL
            } else if factor {
                if data[5] & attention::ALL == 0 || !(1..=factor::BOTH).contains(&(data[5] >> 2)) {
                    return Err("低秩联合编码标记无效".into());
                }
                attention::ALL | (factor::BOTH << 2)
            } else if lifting {
                if data[5] & attention::ALL == 0 || !lifting::valid(data[5] >> 2) {
                    return Err("可逆耦合标记无效".into());
                }
                attention::ALL | ((lifting::ALL | lifting::HEAD) << 2)
            } else if latent {
                if data[5] & attention::ALL == 0 || !latent::valid(data[5] >> 2) {
                    return Err("隐空间编码标记无效".into());
                }
                attention::ALL | (latent::ALL << 2)
            } else if attention {
                attention::ALL
            } else if network {
                neural::ALL
            } else {
                atlas::ALL
            };
            if data.len() < 10 || data[5] == 0 || data[5] & !allowed != 0 {
                return Err("共享纹理图集标记无效".into());
            }
        }
        let modern = !data.starts_with(LEGACY);
        let mut mem = Memory::new(modern);
        if detail {
            mem.detail = Some(Box::default());
        }
        if data.starts_with(APPROX) {
            mem.texture = Some(texture::Dictionary::with_residuals());
        } else if data.starts_with(TEXTURE) {
            mem.texture = Some(texture::Dictionary::default());
        }
        if layered {
            if network {
                let mut net = neural::Predictor::new(if attention { neural::ALL } else { data[5] });
                if attention {
                    let mut focus = attention::Focus::new(data[5] & attention::ALL, Vec::new());
                    if latent {
                        let mut model =
                            latent::Model::new(if lifting { latent::ALL } else { data[5] >> 2 });
                        if lifting {
                            let mut lift = lifting::Model::new(if factor {
                                lifting::ALL
                            } else {
                                data[5] >> 2
                            });
                            if factor {
                                let mut f = factor::Model::new(if chroma {
                                    factor::SCALE
                                } else {
                                    data[5] >> 2
                                });
                                if chroma {
                                    f.enable_chroma();
                                }
                                lift.factor = Some(Box::new(f));
                            }
                            model.lift = Some(Box::new(lift));
                        }
                        focus.latent = Some(Box::new(model));
                    }
                    net.focus = Some(Box::new(focus));
                }
                mem.model.net = Some(Box::new(net));
            }
            mem.atlas = Some(atlas::Atlas::new(if network {
                atlas::ALL
            } else {
                data[5]
            }));
        }
        if layered || data.starts_with(REGIONS) {
            mem.regions = Some(regions::Predictor::default());
        }
        if layered || data.starts_with(LOCAL) || data.starts_with(REGIONS) || data[4] == 0x88 {
            mem.features = vec![Entry::default(); 65536];
        }
        Ok(Self {
            switched,
            modern,
            mem,
            dec: Dec::new(&data[5 + usize::from(layered)..]),
            small: data[4] == 4,
        })
    }
    pub(super) fn next(&mut self, w: u32, h: u32, job: &Job) -> Result<RgbaImage, String> {
        let n = w as u64 * h as u64;
        if !(1..=32 * 1024 * 1024).contains(&n) || w > 4 * 1024 * 1024 || h > 4 * 1024 * 1024 {
            return Err("均衡码流尺寸错误".into());
        }
        if self.mem.detail.is_some() {
            detail::check_size(w, h)?;
        }
        let parked = if self.switched && !self.mem.model.flag(&mut self.dec, 4101, false) {
            self.mem.detail.take()
        } else {
            None
        };
        let white = self.modern && self.mem.model.flag(&mut self.dec, 4100, false);
        let mut img = RgbaImage {
            w,
            h,
            px: vec![0; n as usize * 4],
        };
        let result = match (self.modern, self.small) {
            (true, false) => self
                .mem
                .image::<_, false, 8, true>(&mut self.dec, &mut img, job),
            (true, true) => self
                .mem
                .image::<_, false, 4, true>(&mut self.dec, &mut img, job),
            (false, false) => self
                .mem
                .image::<_, false, 8, false>(&mut self.dec, &mut img, job),
            (false, true) => self
                .mem
                .image::<_, false, 4, false>(&mut self.dec, &mut img, job),
        };
        if let Some(state) = parked {
            self.mem.detail = Some(state);
        }
        result?;
        // References must use the normalized colours on both sides.
        if let Some(d) = &mut self.mem.texture {
            d.remember(&img, false, job)?;
        }
        if let Some(r) = &mut self.mem.regions {
            r.remember(&img);
        }
        if let Some(t) = &mut self.mem.atlas {
            t.remember(&img, job)?;
        }
        self.mem.remember(img.clone());
        if white {
            for p in img.px.chunks_exact_mut(4) {
                if p[3] == 0 {
                    p[..3].fill(255)
                }
            }
        }
        Ok(img)
    }
    pub(super) fn finish(self) -> Result<(), String> {
        if self.dec.complete() {
            Ok(())
        } else {
            Err("均衡码流结尾错误".into())
        }
    }
}
