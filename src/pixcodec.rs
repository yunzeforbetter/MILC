//! MILC 像素编码器：多图共享的自适应上下文混合模型 + 二进制算术编码。
//!
//! 一条码流内所有图片共用同一个模型，按顺序逐张编码；最近 REF_WINDOW 张图可作为平移、换色和缩放模板，同尺寸图还可提供分块参考。
//! 图片尺寸与分片方式由外层容器保存，像素码流保存模板参数与残差，或直接保存整片 RGBA。
//!
//! 算术编码的每一位都依赖此前所有位更新过的模型状态，单条码流无法并行。外层容器因此把图片切成多条
//! 互不相干的码流（见 `container::plan_shards`），每条由独立线程编码：模型与跨图引用只在流内共享，
//! 这是取得多核加速的唯一途径，代价是跨流无法互相引用，压缩率略降。

mod adaptive;
mod shift;
mod chroma;
mod detail;
mod deferred;
mod gln;
mod multiscale;
mod subband;
mod packet;
mod texture;
mod colour;
mod motion;
mod prediction;
mod probability;
mod pattern;
mod regions;
pub(crate) mod scale;
mod shared;
mod templates;

use crate::ac::{Coder, Dec, Enc, Stream};
use crate::job::{Job, PacketMode};
use crate::RgbaImage;
use std::collections::VecDeque;

const TBITS: u32 = 24;
const OLD_CONTEXTS: usize = 24;
const CONTEXTS: usize = 36;
const MIXER_EXTRA: usize = 7 + chroma::EXTRA + shared::EXTRA;
const GROUPS: usize = 4 * 3 * 4; // 活动度、透明度类别、模板匹配程度
const N1SETS: usize = 4 * 8 * GROUPS;
const N2SETS: usize = 4 * 256;
const PLANE_BYTE: [usize; 4] = [3, 1, 0, 2]; // 编码顺序 A,G,R,B 对应 RGBA 字节下标
#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    Legacy,
    BalancedMix,
    FullContext,
    Adaptive,
    Template,
    Region,
}

impl ModelKind {
    fn has_templates(self) -> bool {
        matches!(self, Self::Adaptive | Self::Template | Self::Region)
    }
}
const BLOCK: usize = 16;
/// 参考图候选窗口（最近若干张已编码图），限制内存占用。
pub(crate) const REF_WINDOW: usize = 16;
const REF_BITS: u32 = 5; // 0 = 无参考，1..=16 = 距今第几张，MLC 5 的 17..=27 为扩展模式。
const LEGACY: &[u8; 4] = b"MLC\x01";
const MIXED_TAG: &[u8; 4] = b"MLC\x02";
const CONTEXT_TAG: &[u8; 4] = b"MLC\x03";
const ADAPTIVE_TAG: &[u8; 4] = b"MLC\x04";
const MAGIC: &[u8; 4] = b"MLC\x05";
const REGION_TAG: &[u8; 4] = b"MLC\x06";
const PREDICTION_TAG: &[u8; 4] = b"MLC\x07";
const COLOUR_TAG: &[u8; 4] = b"MLC\x08";
const SHARED_TAG: &[u8; 4] = b"MLC\x09";
const CYCLIC_TAG: &[u8; 4] = b"MLC\x0a";
const AFFINE_TAG: &[u8; 4] = b"MLC\x0b";
const PATTERN_TAG: &[u8; 4] = b"MLC\x0c";
const DETAIL_TAG: &[u8; 4] = b"MLC\x0d";
const GATED_TAG: &[u8; 4] = b"MLC\x0e";
const MULTISCALE_TAG: &[u8; 4] = b"MLC\x0f";
const BANDS_TAG: &[u8; 4] = b"MLC\x11";
const LOCAL_TAG: &[u8; 4] = b"MLC\x10";
const COEFFICIENT_TAG: &[u8; 4] = b"MLC\x12";
const TREE_TAG: &[u8; 4] = b"MLC\x13";
const JOINT_TAG: &[u8; 4] = b"MLC\x14";
const RAW_RGBA: u8 = 2; // 版本 3 起的标志位 1，位 0 仍表示透明 RGB 归零。

#[inline]
fn mix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

#[inline]
fn hc(i: u32, k: u32, a: i32, b: i32, c: i32) -> u32 {
    let mut h = mix(i.wrapping_mul(0x0100_0193) ^ (k << 24) ^ 0x5bd1_e995);
    h = mix(h.wrapping_add(a as u32));
    h = mix(h ^ (b as u32).wrapping_mul(0x9E37_79B1));
    mix(h.wrapping_add((c as u32).wrapping_mul(0x85EB_CA6B)))
}

#[inline]
fn med(a: i32, b: i32, c: i32) -> i32 {
    let hi = a.max(b);
    let lo = a.min(b);
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        a + b - c
    }
}

#[inline]
fn clamp8(v: i32) -> i32 {
    v.clamp(0, 255)
}

#[inline]
fn zig(r: i32) -> u32 {
    if r < 128 {
        (r * 2) as u32
    } else {
        ((256 - r) * 2 - 1) as u32
    }
}

#[inline]
fn unzig(s: u32) -> i32 {
    if s & 1 == 0 {
        (s / 2) as i32
    } else {
        256 - ((s + 1) / 2) as i32
    }
}

#[inline]
fn ilog2(x: u32) -> i32 {
    (32 - x.leading_zeros()) as i32
}

#[inline]
fn aclass(a: i32) -> i32 {
    if a == 0 {
        0
    } else if a == 255 {
        1
    } else {
        2
    }
}

// 编解码两端必须算出逐位相同的概率。系统 libm 的 expf/logf 在 Windows 与 macOS 上结果可能差 1 ulp，
// 会让跨平台解压错乱，所以 exp/ln 只用 IEEE 加减乘除（各平台结果确定）自行实现。

const ROUND_OFFSET: f32 = f32::from_bits(0x3eff_ffff);
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const EXP_COEFS: [f32; 6] = [1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.];

// Nearest integer, half ties away from zero. For |x| <= 30, adding
// the previous float below 0.5 keeps the last representable value below
// each half-integer on the low side. Adding 0.5 itself fails just below
// 0.5. The conversion truncates, and avoids a roundf call per activation.
#[inline]
fn exp_exponent(x: f32) -> i32 {
    (x + ROUND_OFFSET.copysign(x)) as i32
}

/// 确定性 e^x，x 需在 [-20, 20]。
#[inline]
fn exp_det(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    let exponent = exp_exponent(x * LOG2E);
    let k = exponent as f32;
    let r = (x - k * LN2_HI) - k * LN2_LO; // |r| <= 0.35
    let mut p = 1. / 720.;
    for c in EXP_COEFS {
        p = c + r * p;
    }
    p * f32::from_bits(((exponent + 127) as u32) << 23)
}

/// 确定性自然对数，x > 0 且为正规数。
fn ln_det(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000); // [1, 2)
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // ln(m) = 2·atanh(t)，t = (m-1)/(m+1)，|t| <= 0.172
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut sum = 0.0;
    let mut term = t;
    for n in 0..12 {
        sum += term / (2 * n + 1) as f64;
        term *= t2;
    }
    e as f64 * std::f64::consts::LN_2 + 2.0 * sum
}

#[inline]
fn squash(x: f32) -> f32 {
    1.0 / (1.0 + exp_det(-x.clamp(-20.0, 20.0)))
}

// 小图试编只复制访问过的 16 槽概率表块。相同基址始终映射到同一块，保留哈希碰撞语义。
#[derive(Clone)]
struct SparseTable {
    source: Vec<u32>,
    slots: Vec<u32>,
    offsets: Vec<usize>,
}

#[derive(Clone)]
struct Model<const NCTX: usize> {
    cyclic: bool,
    affine: bool,
    extended: bool,
    grid: Option<pattern::Grid>,
    kind: ModelKind,
    rate: f32,
    apm_rate: f32,
    t: Vec<u32>,
    sparse: Option<SparseTable>,
    st: &'static [f32; 4096],
    recip: [i32; 256],
    w1: Vec<f32>,
    w2: Vec<f32>,
    apm: Vec<f32>,
    base: [usize; NCTX],
    chk: [u32; NCTX],
    inp: [f32; CONTEXTS + MIXER_EXTRA],
    experts: prediction::Experts,
    sharing: shared::Sharing,
    chroma_paths: [probability::Interval<u32>; chroma::EXTRA],
    detail: Option<Box<detail::Mixer>>,
    set1: usize,
    set2: usize,
    actx: usize,
    p1: f32,
    p2: f32,
    alo: usize,
    aw: f32,
}

impl<const NCTX: usize> Model<NCTX> {
    fn new(kind: ModelKind) -> Self {
        static LOGITS: std::sync::OnceLock<[f32; 4096]> = std::sync::OnceLock::new();
        let st = LOGITS.get_or_init(|| {
            std::array::from_fn(|j| {
                let p = (j as f64 + 0.5) / 4096.0;
                ln_det(p / (1.0 - p)) as f32
            })
        });
        let recip = std::array::from_fn(|n| (65536.0 / (n as f32 + 1.5)) as i32);
        let curve: [f32; 33] = std::array::from_fn(|j| squash((j as f32) / 2.0 - 8.0));
        let rate = match kind {
            ModelKind::Legacy => 0.004,
            ModelKind::BalancedMix => 0.0035,
            ModelKind::FullContext => 0.003,
            ModelKind::Adaptive | ModelKind::Template | ModelKind::Region => 0.0027,
        };
        let weight = if kind.has_templates() { 0.04 } else { 0.12 };
        let apm = curve.repeat(if kind.has_templates() { N2SETS * 4 } else { N2SETS });
        Model {
            cyclic: false,
            affine: false,
            extended: false,
            grid: None,
            kind,
            rate,
            apm_rate: if kind.has_templates() { 0.006 } else { 0.02 },
            t: vec![0u32; 1 << TBITS],
            sparse: None,
            st,
            recip,
            w1: vec![weight; N1SETS * (NCTX + MIXER_EXTRA)],
            w2: vec![weight; N2SETS * (NCTX + MIXER_EXTRA)],
            apm,
            base: [0; NCTX],
            chk: [0; NCTX],
            inp: [0.0; CONTEXTS + MIXER_EXTRA],
            experts: prediction::Experts::new(0),
            sharing: shared::Sharing::new(0),
            chroma_paths: Default::default(),
            detail: None,
            set1: 0,
            set2: 0,
            actx: 0,
            p1: 0.5,
            p2: 0.5,
            alo: 0,
            aw: 0.0,
        }
    }

    #[inline]
    fn predict(&mut self, node: usize, cur: usize, k: usize, bitpos: usize, group: usize, ev: &chroma::Evidence) -> u32 {
        for i in 0..NCTX {
            let s = self.base[i] + node;
            let mut e = self.t[s];
            if e >> 24 != self.chk[i] {
                e = (self.chk[i] << 24) | 32768;
                self.t[s] = e;
            }
            self.inp[i] = self.st[(e & 0xffff) as usize >> 4];
        }
        self.inp[NCTX] = 0.3;
        self.set1 = ((k * 8 + bitpos) * GROUPS + group) * (NCTX + MIXER_EXTRA);
        self.set2 = (k * 256 + cur) * (NCTX + MIXER_EXTRA);
        if self.experts.features != 0 {
            self.experts.input(cur, bitpos, self.st, &mut self.inp[NCTX + 1..]);
        }
        if self.experts.features & (chroma::LIFT | chroma::MULTI) != 0 {
            ev.input(&mut self.chroma_paths, self.experts.base, bitpos, cur, self.st, &mut self.inp[NCTX + 7..]);
        }
        if self.experts.features & (shared::CROSS | shared::INDEX) != 0 {
            self.sharing.input(ev.palette, k, self.experts.base, bitpos, cur, self.st, &mut self.inp[NCTX + 7 + chroma::EXTRA..]);
        }
        let width = NCTX + MIXER_EXTRA;
        let w1 = &self.w1[self.set1..self.set1 + width];
        let w2 = &self.w2[self.set2..self.set2 + width];
        let (mut d1, mut d2) = (0f32, 0f32);
        for i in 0..width {
            d1 += w1[i] * self.inp[i];
            d2 += w2[i] * self.inp[i];
        }
        let s = 0.5 * (d1 + d2);
        let [p1, p2, pm, _] = probability::squash4([d1, d2, s, 0.]);
        self.p1 = p1;
        self.p2 = p2;
        let apm_group = k * 256 + cur;
        self.actx = if self.kind.has_templates() { apm_group * 4 + group % 4 } else { apm_group } * 33;
        let pos = (s.clamp(-7.999, 7.999) + 8.0) * 2.0;
        self.alo = pos as usize;
        self.aw = pos - self.alo as f32;
        let pa = self.apm[self.actx + self.alo] * (1.0 - self.aw) + self.apm[self.actx + self.alo + 1] * self.aw;
        let p = if self.kind == ModelKind::Legacy { 0.25 * pm + 0.75 * pa } else { 0.5 * pm + 0.5 * pa };
        let floor = if self.kind == ModelKind::Legacy { 64 } else { 2 };
        ((p * 65536.0) as i32).clamp(floor, 65536 - floor) as u32
    }

    #[inline]
    fn update(&mut self, bit: u32, node: usize) {
        let y = bit as f32;
        let rate = self.rate;
        let e1 = (y - self.p1) * rate;
        let e2 = (y - self.p2) * rate;
        let width = NCTX + MIXER_EXTRA;
        let w1 = &mut self.w1[self.set1..self.set1 + width];
        let w2 = &mut self.w2[self.set2..self.set2 + width];
        for i in 0..width {
            w1[i] += e1 * self.inp[i];
            w2[i] += e2 * self.inp[i];
        }
        let target = if bit == 1 { 65535 } else { 0 };
        self.experts.update(target, &self.recip);
        for i in 0..NCTX {
            let s = self.base[i] + node;
            let e = self.t[s];
            let p = (e & 0xffff) as i32;
            let cnt = (e >> 16) & 0xff;
            let np = (p + (((target - p) * self.recip[cnt as usize]) >> 16)).clamp(1, 65535);
            let nc = (cnt + 1).min(if self.kind == ModelKind::Legacy { 60 } else { 128 });
            self.t[s] = (e & 0xff00_0000) | (nc << 16) | np as u32;
        }
        let a = &mut self.apm;
        let (lo, w) = (self.actx + self.alo, self.aw);
        a[lo] += (y - a[lo]) * self.apm_rate * (1.0 - w);
        a[lo + 1] += (y - a[lo + 1]) * self.apm_rate * w;
    }

    fn trial(&mut self, small: bool, slots: &mut Vec<u32>, code: impl FnOnce(&mut Self) -> Result<(), String>) -> Result<Self, String> {
        if !small {
            let mut copy = self.clone();
            code(&mut copy)?;
            return Ok(copy);
        }
        let source = std::mem::take(&mut self.t);
        let mut copy = self.clone();
        // Only the active trial needs the block index. Reuse one per
        // encoder and return it clean on either success or cancellation.
        if slots.is_empty() {
            *slots = vec![0; 1 << (TBITS - 4)];
        }
        copy.sparse = Some(SparseTable { source, slots: std::mem::take(slots), offsets: Vec::new() });
        let result = code(&mut copy);
        let table = copy.sparse.as_mut().unwrap();
        self.t = std::mem::take(&mut table.source);
        *slots = std::mem::take(&mut table.slots);
        if table.offsets.len() < slots.len() / 16 {
            for &offset in &table.offsets {
                slots[offset >> 4] = 0;
            }
        } else {
            slots.fill(0);
        }
        result.map(|_| copy)
    }

    fn accept(&mut self, mut copy: Self) {
        if let Some(table) = copy.sparse.take() {
            for (offset, block) in table.offsets.into_iter().zip(copy.t.chunks_exact(16)) {
                self.t[offset..offset + 16].copy_from_slice(block);
            }
            copy.t = std::mem::take(&mut self.t);
        }
        *self = copy;
    }

    fn code_sym<C: Coder>(&mut self, c: &mut C, h: &[u32; NCTX], k: usize, group: usize, sym: u32, ev: &chroma::Evidence) -> u32 {
        let mut cur = 1usize;
        for nib in 0..2u32 {
            let tag = if nib == 0 { 0 } else { cur as u32 };
            for i in 0..NCTX {
                let hh = mix(h[i] ^ tag.wrapping_mul(0x9E37_79B1).wrapping_add(nib));
                self.base[i] = ((hh >> (32 - TBITS)) as usize) & !15;
                self.chk[i] = (hh & 0xff) | 1; // 校验字节恒非 0，空槽必然重置
            }
            if let Some(table) = &mut self.sparse {
                for offset in &mut self.base {
                    let slot = &mut table.slots[*offset >> 4];
                    if *slot == 0 {
                        *slot = self.t.len() as u32 + 1;
                        table.offsets.push(*offset);
                        self.t.extend_from_slice(&table.source[*offset..*offset + 16]);
                    }
                    *offset = (*slot - 1) as usize;
                }
            }
            // The four bits of a nibble all use the same 16-slot blocks.
            // Issue the independent reads before the first tag check.
            #[cfg(target_arch = "x86_64")]
            for &offset in &self.base {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                // SAFETY: x86-64 includes SSE. Every remapped block has 16
                // slots in t, including while encoding a sparse trial.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(self.t.as_ptr().wrapping_add(offset + 1).cast()) };
            }
            let mut node = 1usize;
            for b in 0..4usize {
                let bitpos = nib as usize * 4 + b;
                let p = self.predict(node, cur, k, bitpos, group, ev);
                let flip = self.sharing.flip;
                let logical = (sym >> (7 - bitpos)) & 1;
                let bit = if let Some(detail) = &mut self.detail {
                    deferred::refine(detail, c, logical, flip, p, k, bitpos, cur, self.st)
                } else {
                    c.code(logical ^ flip, if flip == 0 { p } else { 65536 - p }) ^ flip
                };
                self.sharing.learn_bit(bit);
                self.update(bit, node);
                node = node * 2 + bit as usize;
                cur = cur * 2 + bit as usize;
            }
        }
        (cur & 255) as u32
    }
}

/// 按通道拆分的图像：v 为像素值，r 为该像素的编码符号（残差），两者都参与上下文。
struct Img {
    w: usize,
    h: usize,
    v: [Vec<u8>; 4],
    r: [Vec<u8>; 4],
}

impl Img {
    fn new(w: usize, h: usize) -> Self {
        let n = w * h;
        Img { w, h, v: std::array::from_fn(|_| vec![0; n]), r: std::array::from_fn(|_| vec![0; n]) }
    }

    fn from_rgba(img: &RgbaImage) -> Self {
        let mut im = Img::new(img.w as usize, img.h as usize);
        for (i, p) in img.px.chunks_exact(4).enumerate() {
            for k in 0..4 {
                im.v[k][i] = p[PLANE_BYTE[k]];
            }
        }
        im
    }

    #[inline]
    fn pixel(&self, p: usize) -> [u8; 4] {
        std::array::from_fn(|k| self.v[k][p])
    }

    fn to_rgba(&self) -> RgbaImage {
        let mut px = vec![0u8; self.w * self.h * 4];
        for i in 0..self.w * self.h {
            for k in 0..4 {
                px[i * 4 + PLANE_BYTE[k]] = self.v[k][i];
            }
        }
        RgbaImage { w: self.w as u32, h: self.h as u32, px }
    }
}

#[inline]
fn gv(p: &[u8], w: usize, h: usize, x: i64, y: i64) -> i32 {
    if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
        0
    } else {
        p[y as usize * w + x as usize] as i32
    }
}

/// 计算当前像素某通道的基准预测、上下文哈希与混合器选择档位。
fn contexts<const NCTX: usize>(
    cur: &Img,
    reference: Option<Reference>,
    x: usize,
    y: usize,
    k: usize,
    h: &mut [u32; NCTX],
    legacy: bool,
    ev: &chroma::Evidence,
    grid: Option<&pattern::Grid>,
) -> (i32, usize) {
    let (w, hh) = (cur.w, cur.h);
    let (xi, yi) = (x as i64, y as i64);
    let pos = y * w + x;
    let pl = &cur.v[k];
    let rs = &cur.r[k];
    let g = |xx: i64, yy: i64| gv(pl, w, hh, xx, yy);
    let (wv, nv, nw, ne) = (g(xi - 1, yi), g(xi, yi - 1), g(xi - 1, yi - 1), g(xi + 1, yi - 1));
    let (ww, nn, nne) = (g(xi - 2, yi), g(xi, yi - 2), g(xi + 1, yi - 2));
    let gp = &cur.v[1];
    let gc = gp[pos] as i32;
    let (g_w, g_n, g_nw) = (gv(gp, w, hh, xi - 1, yi), gv(gp, w, hh, xi, yi - 1), gv(gp, w, hh, xi - 1, yi - 1));
    let base = if k <= 1 { med(wv, nv, nw) } else { clamp8(gc + med(wv - g_w, nv - g_n, nw - g_nw)) };
    let base = if let Some(g) = grid {
        let (a,b) = (g.x[x] as i32, g.y[y] as i32);
        let horizontal = 1 << (2*b);
        let vertical = 1 << (2*a);
        let grad = clamp8(wv + nv - nw);
        clamp8((horizontal * wv + vertical * nv + (horizontal+vertical)*grad + (horizontal+vertical)) / (2*(horizontal+vertical)))
    } else { ev.base(base) };
    let e = |p: i32| clamp8(p) - base;
    let r = |xx: i64, yy: i64| gv(rs, w, hh, xx, yy);
    let (r_w, r_n, r_nw, r_ne) = (r(xi - 1, yi), r(xi, yi - 1), r(xi - 1, yi - 1), r(xi + 1, yi - 1));
    let act = (wv - nw).abs() + (nv - nw).abs() + (ne - nv).abs();
    let ab = ilog2(act as u32);
    let act4 = match ab {
        0 => 0,
        1 | 2 => 1,
        3 | 4 => 2,
        _ => 3,
    };
    let ac = if k == 0 { aclass(wv) * 3 + aclass(nv) } else { aclass(cur.v[0][pos] as i32) };
    let ku = k as u32;
    h[0] = hc(0, ku, 0, 0, 0);
    h[1] = hc(1, ku, e(wv), e(nv), 0);
    h[2] = hc(2, ku, e(wv + nv - nw), 0, 0);
    if legacy || k < 2 {
        h[3] = hc(3, ku, e(nv + ne - nne), 0, 0);
        h[4] = hc(4, ku, e(wv + ne - nv), 0, 0);
        h[5] = hc(5, ku, e(ne), e(nw), 0);
    } else {
        h[3] = hc(3, ku, gc - base, cur.r[1][pos] as i32, ac);
        h[4] = hc(4, ku, wv - g_w, nv - g_n, gc - base);
        h[5] = hc(5, ku, e(gc + wv - g_w), e(gc + nv - g_n), ac);
    }
    h[6] = hc(6, ku, e(2 * wv - ww), 0, 0);
    h[7] = hc(7, ku, e(2 * nv - nn), 0, 0);
    h[8] = hc(8, ku, r_w, r_n, 0);
    h[9] = hc(9, ku, r_w.min(15), r_n.min(15), (r_ne.min(15) << 4) | r_nw.min(15));
    h[10] = hc(10, ku, ab, ac, 0);
    h[11] = hc(11, ku, ac, e(wv) >> 2, 0);
    h[12] = match k {
        0 => hc(12, ku, (wv == nv) as i32 | (((nw == nv) as i32) << 1) | (((ne == nv) as i32) << 2), wv, 0),
        1 => hc(12, ku, cur.r[0][pos] as i32, ac, e(wv)),
        2 => hc(12, ku, cur.r[1][pos] as i32, e(wv), 0),
        _ => hc(12, ku, cur.r[1][pos] as i32, cur.r[2][pos] as i32, 0),
    };
    if k == 3 {
        let red = &cur.v[2];
        let rc = red[pos] as i32;
        let left = e(rc + wv - gv(red, w, hh, xi - 1, yi));
        let above = e(rc + nv - gv(red, w, hh, xi, yi - 1));
        h[15] = hc(15, ku, left, above, 0);
        if !legacy {
            h[13] = hc(13, ku, left, above, ac);
            h[14] = hc(14, ku, gc - rc, gc - base, ac);
        }
    } else if !legacy && k == 0 {
        h[15] = hc(15, ku, wv, nv, nw);
    } else {
        h[15] = hc(15, ku, e(nv), e(nn), 0);
    }
    match k {
        0 | 1 if legacy => {
            h[13] = hc(13, ku, e((wv + nv + 1) >> 1), 0, 0);
            h[14] = hc(14, ku, e((wv + ne + 1) >> 1), 0, 0);
        }
        0 => {
            h[13] = hc(13, ku, wv, nv, ne);
            h[14] = hc(14, ku, e((wv + ne + 1) >> 1), 0, 0);
        }
        1 => {
            let alpha = &cur.v[0];
            let a = alpha[pos] as i32;
            let da = a - gv(alpha, w, hh, xi - 1, yi);
            let dn = a - gv(alpha, w, hh, xi, yi - 1);
            h[13] = hc(13, ku, da, dn, ac);
            h[14] = hc(14, ku, a, base, ac);
        }
        _ if legacy => {
            h[13] = hc(13, ku, e(gc + wv - g_w), 0, 0);
            h[14] = hc(14, ku, e(gc + nv - g_n), 0, 0);
        }
        2 => {
            h[13] = hc(13, ku, e(gc + wv - g_w), 0, 0);
            h[14] = hc(14, ku, gc - base, ab, ac);
        }
        _ => {} // 蓝色通道的上下文与 h[15] 共用红色梯度。
    }
    let mut similarity = 3;
    match reference {
        Some(template) => {
            let ri = template.img;
            let rx = xi + template.dx;
            let ry = yi + template.dy;
            let rp = ry as usize * w + rx as usize;
            let rv = &ri.v[k];
            let rc = rv[rp] as i32;
            let rw = gv(rv, w, hh, rx - 1, ry);
            let rn = gv(rv, w, hh, rx, ry - 1);
            let mut diff = (wv - rw).abs() + (nv - rn).abs();
            if NCTX == CONTEXTS {
                // 只能使用当前像素已经恢复的分量，确保预测在编码与解码端一致。
                for previous in 0..k {
                    diff += cur.v[previous][pos].abs_diff(ri.v[previous][rp]) as i32;
                }
            }
            similarity = match diff {
                0 => 0,
                1..=4 => 1,
                5..=24 => 2,
                _ => 3,
            };
            h[16] = hc(16, ku, e(rc), 1, 0);
            h[17] = hc(17, ku, ri.r[k][rp] as i32, r_w, 1);
            h[18] = hc(18, ku, e(wv + rc - rw), 1, 0);
            h[19] = hc(19, ku, e(nv + rc - rn), 1, 0);
            let rnw = gv(rv, w, hh, rx - 1, ry - 1);
            // 把补偿局部偏移后的预测作为独立上下文，由混合器决定其权重。
            h[20] = if legacy {
                hc(20, ku, e(rc), e(wv), 1)
            } else {
                hc(20, ku, e(rc + med(wv - rw, nv - rn, nw - rnw)), similarity as i32, 1)
            };
        }
        None => {
            for (i, slot) in h.iter_mut().enumerate().take(21).skip(16) {
                *slot = hc(i as u32, ku, 0, 0, 0);
            }
        }
    }
    if let Some(g) = grid {
        let (a,b) = (g.x[x] as i32, g.y[y] as i32);
        let pair = 4*a + b;
        h[16] = hc(16, ku, pair, 0, 0);
        h[17] = hc(17, ku, pair, e(wv), 0);
        h[18] = hc(18, ku, pair, e(nv), 0);
        h[19] = hc(19, ku, pair, e(wv + nv - nw), 0);
        h[20] = hc(20, ku, pair, ilog2((r_n+r_w) as u32), ab);
    }
    h[21] = hc(21, ku, wv, nv, 0);
    h[22] = hc(22, ku, e(wv) >> 2, e(nv) >> 2, e(ne) >> 2);
    h[23] = hc(23, ku, ilog2((r_w + r_n + r_nw + r_ne) as u32), ac, 0);
    if legacy {
        return (base, act4);
    }
    if NCTX == CONTEXTS {
        // 当前颜色与边界值，覆盖完全透明像素中的隐藏 RGB。
        let alpha = if k == 0 { wv } else { cur.v[0][pos] as i32 };
        let green = if k < 2 { nv } else { gc };
        let colour = if k == 3 { cur.v[2][pos] as i32 } else { wv };
        h[24] = hc(24, ku, base, ac, ab);
        h[25] = hc(25, ku, base, green, ac);
        h[26] = hc(26, ku, base, colour, alpha);
        h[27] = hc(27, ku, base, colour, green);
        // 保留边缘方向，让相近的梯度幅度共用统计量。
        let q = |v: i32| v.signum() * ilog2(v.unsigned_abs());
        h[28] = hc(28, ku, q(wv - nw), q(nv - nw), q(ne - nv));
        h[29] = hc(29, ku, q(wv - ww), q(nv - nn), q(wv - nv));
        h[30] = hc(30, ku, q(wv - nw), q(nv - nw), ac);
        h[31] = hc(31, ku, q(wv - base), q(nv - base), ab);
        let previous = match k {
            0 => r_nw,
            1 => cur.r[0][pos] as i32,
            _ => cur.r[1][pos] as i32,
        };
        let scale = ilog2(previous as u32);
        h[32] = hc(32, ku, previous, ab, ac);
        h[33] = hc(33, ku, scale, ilog2((r_w + r_n) as u32), ac);
        h[34] = hc(34, ku, scale, ilog2((r_w + r_n + r_nw + r_ne) as u32), ab);
        h[35] = hc(35, ku, scale, e(wv), e(nv));
    }
    (base, act4 + 4 * (ac as usize % 3) + 12 * similarity)
}

/// 在窗口中挑选 Alpha 与 G 梯度差异最小的同尺寸图；返回距今序号（1 = 最近一张），0 表示无参考。
fn choose_ref(cur: &Img, window: &VecDeque<Img>) -> usize {
    let mut best = (u64::MAX, 0usize);
    for (d, b) in window.iter().enumerate() {
        if b.w != cur.w || b.h != cur.h || cur.w < 2 || cur.h < 2 {
            continue;
        }
        let w = cur.w;
        let mut score = 0u64;
        'scan: for y in (1..cur.h).step_by(2) {
            for x in (1..w).step_by(2) {
                let p = y * w + x;
                let gx = |m: &Img| m.v[1][p] as i32 - m.v[1][p - 1] as i32;
                let gy = |m: &Img| m.v[1][p] as i32 - m.v[1][p - w] as i32;
                score += ((cur.v[0][p] as i32 - b.v[0][p] as i32).abs() + (gx(cur) - gx(b)).abs() + (gy(cur) - gy(b)).abs()) as u64;
                if score >= best.0 {
                    break 'scan;
                }
            }
        }
        if score < best.0 {
            best = (score, d + 1);
        }
    }
    best.1
}

fn code_ref<C: Coder>(c: &mut C, v: usize) -> usize {
    let mut out = 0usize;
    for b in (0..REF_BITS).rev() {
        out = (out << 1) | c.code(((v >> b) & 1) as u32, 32768) as usize;
    }
    out
}

#[derive(Clone, Copy)]
struct Reference<'a> {
    img: &'a Img,
    dx: i64,
    dy: i64,
}

#[derive(Clone, Copy, Default)]
struct BlockMode {
    distance: usize,
    dx: i64,
    dy: i64,
    copy: bool,
    transparent_fill: Option<u8>,
}

#[derive(Clone, Copy)]
struct Tile {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Tile {
    fn fits(self, img: &Img, dx: i64, dy: i64) -> bool {
        self.x as i64 + dx >= 0
            && self.y as i64 + dy >= 0
            && (self.x + self.width) as i64 + dx <= img.w as i64
            && (self.y + self.height) as i64 + dy <= img.h as i64
    }

    fn equal(self, cur: &Img, other: &Img, dx: i64, dy: i64) -> bool {
        (self.y..self.y + self.height).all(|y| {
            let a = y * cur.w + self.x;
            let b = (a as i64 + dy * cur.w as i64 + dx) as usize;
            (0..4).all(|k| cur.v[k][a..a + self.width] == other.v[k][b..b + self.width])
        })
    }

    // 透明黑与透明白单独编码，只有所有像素的四个分量均相同时才跳过残差。
    fn transparent_fill(self, cur: &Img) -> Option<u8> {
        let value = cur.v[1][self.y * cur.w + self.x];
        if !matches!(value, 0 | 255) {
            return None;
        }
        for y in self.y..self.y + self.height {
            let start = y * cur.w + self.x;
            for (plane, expected) in cur.v.iter().zip([0, value, value, value]) {
                if !plane[start..start + self.width].iter().all(|&v| v == expected) {
                    return None;
                }
            }
        }
        Some(value)
    }

    // 只对有纹理的块发送引用。用稀疏梯度误差估算候选的残差成本，给模式和位移留出余量。
    fn select(self, cur: &Img, window: &VecDeque<Img>, primary: usize) -> BlockMode {
        let w = cur.w;
        let mut samples = [0; BLOCK * BLOCK / 4];
        let mut count = 0;
        let mut spatial = 0;
        for y in (self.y + 1..self.y + self.height).step_by(2) {
            for x in (self.x + 1..self.x + self.width).step_by(2) {
                let p = y * w + x;
                samples[count] = p;
                count += 1;
                for plane in &cur.v {
                    spatial += sample_cost(plane, p, w, None);
                }
            }
        }
        if spatial < 40 {
            return BlockMode::default();
        }
        let mut best = spatial * 3 / 5;
        let mut mode = BlockMode::default();
        let mut consider = |distance: usize, dx: i64, dy: i64| {
            let other = &window[distance - 1];
            if (other.w, other.h) != (cur.w, cur.h) || !self.fits(other, dx, dy) {
                return;
            }
            let mut cost = if dx == 0 && dy == 0 { 10 } else { 18 };
            for &p in &samples[..count] {
                let q = (p as i64 + dy * w as i64 + dx) as usize;
                for k in 0..4 {
                    cost += sample_cost(&cur.v[k], p, w, Some((&other.v[k], q)));
                }
                if cost >= best {
                    return;
                }
            }
            best = cost;
            mode = BlockMode { distance, dx, dy, copy: self.equal(cur, other, dx, dy), transparent_fill: None };
        };
        for distance in 1..=window.len() {
            consider(distance, 0, 0);
        }
        // 主参考支持二维移动。其他历史图只比较原位，控制搜索开销。
        for dy in -4..=4 {
            for dx in -4..=4 {
                if dx != 0 || dy != 0 {
                    consider(primary, dx, dy);
                }
            }
        }
        mode
    }
}

#[inline]
fn sample_cost(plane: &[u8], p: usize, w: usize, reference: Option<(&[u8], usize)>) -> i32 {
    let val = |offset| {
        let delta = reference.map_or(0, |(other, q)| other[q - offset] as i32);
        plane[p - offset] as i32 - delta
    };
    ilog2((val(0) - med(val(1), val(w), val(w + 1))).unsigned_abs())
}

fn bits<C: Coder>(coder: &mut C, value: u32, width: u32) -> u32 {
    let mut out = 0;
    for pos in (0..width).rev() {
        out = out * 2 + coder.code((value >> pos) & 1, 32768);
    }
    out
}

fn block_modes<C: Coder>(
    coder: &mut C,
    cur: &Img,
    window: &VecDeque<Img>,
    primary: usize,
    encode: bool,
    fills: bool,
    job: &Job,
) -> Result<Vec<BlockMode>, String> {
    let mut modes = Vec::new();
    for y in (0..cur.h).step_by(BLOCK) {
        job.check()?;
        for x in (0..cur.w).step_by(BLOCK) {
            let tile = Tile { x, y, width: BLOCK.min(cur.w - x), height: BLOCK.min(cur.h - y) };
            if fills {
                let fill = if encode { tile.transparent_fill(cur) } else { None };
                if coder.code(fill.is_some() as u32, 23000) != 0 {
                    let white = coder.code((fill == Some(255)) as u32, 52000) != 0;
                    modes.push(BlockMode { transparent_fill: Some(if white { 255 } else { 0 }), ..BlockMode::default() });
                    continue;
                }
            }
            let mode = if encode { tile.select(cur, window, primary) } else { BlockMode::default() };
            if coder.code((mode.distance != 0) as u32, 4096) == 0 {
                modes.push(BlockMode::default());
                continue;
            }
            let distance = bits(coder, mode.distance.saturating_sub(1) as u32, 4) as usize + 1;
            let other = window.get(distance - 1).ok_or("模板索引无效")?;
            let mut dx = 0;
            let mut dy = 0;
            if coder.code((mode.dx != 0 || mode.dy != 0) as u32, 8192) != 0 {
                dx = bits(coder, (mode.dx + 4) as u32, 4) as i64 - 4;
                dy = bits(coder, (mode.dy + 4) as u32, 4) as i64 - 4;
            }
            if (other.w, other.h) != (cur.w, cur.h) || !tile.fits(other, dx, dy) {
                return Err("模板范围无效".into());
            }
            let copy = coder.code(mode.copy as u32, 32768) != 0;
            modes.push(BlockMode { distance, dx, dy, copy, transparent_fill: None });
        }
    }
    Ok(modes)
}

/// 预测在 0 或 255 附近时，大误差只剩一个可行方向，省去无效的符号分支。
#[inline]
fn residual(value: u8, base: i32) -> u32 {
    let diff = value as i32 - base;
    let edge = base.min(255 - base);
    if diff.abs() > edge {
        (edge + diff.abs()) as u32
    } else {
        zig(diff & 255)
    }
}

#[inline]
fn restore(symbol: u32, base: i32) -> u8 {
    let edge = base.min(255 - base);
    if symbol <= (2 * edge) as u32 {
        return ((base + unzig(symbol)) & 255) as u8;
    }
    if base < 128 {
        symbol as u8
    } else {
        255 - symbol as u8
    }
}

/// 引用、模式和残差共用一条算术码流。版本 1 只有整图引用，版本 2 增加了分块引用。
#[allow(clippy::too_many_arguments)]
fn code_image<C: deferred::ImageCoder, const NCTX: usize>(
    model: &mut Model<NCTX>,
    coder: &mut C,
    cur: &mut Img,
    window: &VecDeque<Img>,
    transparent: bool,
    encode: bool,
    job: &Job,
    region: Option<(&regions::History, Option<&regions::Plan>)>,
) -> Result<(), String> {
    let modern = NCTX == CONTEXTS;
    let patch = encode && region.is_some();
    let chosen = if modern && encode && !patch { motion::choose(cur, window, job)? } else { None };
    let mut composite = if model.kind.has_templates() {
        let plan = if encode && !patch { templates::choose(cur, window, chosen.is_some(), job)? } else { templates::Plan::default() };
        templates::signal(coder, plan, cur, window)?
    } else {
        None
    };
    let mut overlay = None;
    if modern && composite.is_none() {
        if let Some(m) = motion::signal(coder, chosen, window)? {
            overlay = Some(motion::Overlay::new(coder, m, cur, &window[m.distance - 1], encode, job)?);
        }
    }
    let mut primary = if overlay.is_some() || composite.is_some() {
        0
    } else if patch {
        let extra = region.and_then(|(_, p)| p).is_some_and(|p| p.extra.is_some());
        code_ref(coder, if extra { regions::affine::MODE } else { regions::MODE })
    } else {
        code_ref(coder, if encode { choose_ref(cur, window) } else { 0 })
    };
    let mut copied = Vec::new();
    if primary == regions::affine::MODE && (patch || model.affine) {
        if model.extended && pattern::marker(coder, false) {
            return pattern::decode(coder, cur, job);
        }
        let (history, plan) = region.ok_or("缺少仿射模板字典")?;
        let enhanced = model.extended && coder.code(u32::from(history.extra.enhanced), 61440) != 0;
        copied = regions::affine::signal(coder, cur, history, plan.and_then(|p| p.extra.as_ref()), enhanced, job)?;
        primary = 0;
    } else if primary == regions::MODE && (patch || model.kind == ModelKind::Region) {
        let (history, plan) = region.ok_or("缺少区域模板字典")?;
        copied = regions::signal(coder, cur, history, plan, job)?;
        primary = code_ref(coder, if encode { choose_ref(cur, window) } else { 0 });
        if primary > REF_WINDOW {
            return Err("区域预测参考序号越界".into());
        }
    } else if matches!(primary, shift::MODE | shift::PERMUTE) && model.cyclic {
        return shift::decode(coder, primary, cur, window, job);
    } else if primary > REF_WINDOW && matches!(model.kind, ModelKind::Template | ModelKind::Region) {
        return adaptive::decode(coder, primary, cur, window, job);
    }
    let mut alpha_copy = false;
    let mut modes = Vec::new();
    let mut reference = None;
    if primary != 0 {
        let img = window.get(primary - 1).ok_or("参考图序号越界")?;
        if (img.w, img.h) != (cur.w, cur.h) {
            return Err("参考图尺寸不符".into());
        }
        reference = Some(Reference { img, dx: 0, dy: 0 });
        if model.kind != ModelKind::Legacy {
            let matching = if encode { window.iter().position(|im| im.w == cur.w && im.h == cur.h && im.v[0] == cur.v[0]) } else { None };
            alpha_copy = coder.code(matching.is_some() as u32, 8192) != 0;
            if alpha_copy {
                let index = bits(coder, matching.unwrap_or(0) as u32, 4) as usize;
                let source = window.get(index).ok_or("Alpha 模板索引无效")?;
                if (source.w, source.h) != (cur.w, cur.h) {
                    return Err("Alpha 模板尺寸不符".into());
                }
                cur.v[0].copy_from_slice(&source.v[0]);
            }
            if copied.is_empty() {
                modes = block_modes(coder, cur, window, primary, encode, modern, job)?;
            }
        }
    }
    if let Some(deep) = model.detail.as_mut().and_then(|d| d.multiscale.as_mut()) {
        deep.begin_image();
    }
    let columns = cur.w.div_ceil(BLOCK);
    let mut local = (model.experts.features & shared::INDEX != 0).then(shared::Local::new);
    let mut chroma = chroma::History::new(model.experts.features);
    let mut spatial = (model.experts.features & prediction::WEIGHTED != 0).then(|| prediction::Spatial::new(cur.w));
    let mut h = [0u32; NCTX];
    for y in 0..cur.h {
        if y % 16 == 0 {
            job.check()?;
        }
        for x in 0..cur.w {
            let pos = y * cur.w + x;
            // A trial can only lose once it emits strictly more whole bytes.
            // Check by pixels, so a wide row cannot delay rejection by 16 lines.
            if pos % 64 == 0 && coder.exceeded_budget() {
                return Ok(());
            }
            if let Some(local) = &mut local {
                local.advance(cur, pos);
            }
            if let Some(history) = &mut chroma {
                history.advance(cur, pos);
            }
            if pos % 256 == 0 {
                if let Some(recent) = &mut model.experts.recent {
                    recent.refresh(cur, pos);
                }
            }
            if !copied.is_empty() && copied[pos] {
                continue;
            }
            if let Some(templates) = &mut composite {
                if templates.try_copy(coder, cur, x, y, encode) {
                    continue;
                }
            }
            if let Some(m) = &mut overlay {
                if m.try_copy(coder, cur, x, y, encode)? {
                    continue;
                }
            }
            let mode = modes.get(y / BLOCK * columns + x / BLOCK).copied().unwrap_or_default();
            if let Some(value) = mode.transparent_fill {
                cur.v[0][pos] = 0;
                for plane in &mut cur.v[1..] {
                    plane[pos] = value;
                }
                continue;
            }
            let template = if mode.distance == 0 {
                reference
            } else {
                let img = &window[mode.distance - 1];
                if mode.copy {
                    let q = (pos as i64 + mode.dy * cur.w as i64 + mode.dx) as usize;
                    for k in 0..4 {
                        cur.v[k][pos] = img.v[k][q];
                    }
                    continue;
                }
                Some(Reference { img, dx: mode.dx, dy: mode.dy })
            };
            for k in usize::from(alpha_copy)..4 {
                if k >= 1 && transparent && cur.v[0][pos] == 0 {
                    cur.v[k][pos] = 0;
                    continue;
                }
                let mut ev = chroma.as_ref().map(|history| history.select(cur, pos, k)).unwrap_or_default();
                ev.palette = local.as_ref().and_then(|palette| palette.lookup(cur, pos, k));
                model.sharing.prepare(cur, pos, k);
                let (base, activity) = contexts(cur, template, x, y, k, &mut h, model.kind == ModelKind::Legacy, &ev, model.grid.as_ref());
                if let Some(w) = &mut spatial {
                    model.experts.keys = w.predict(cur, template, x, y, k, base);
                }
                if model.experts.palette.is_some() {
                    model.experts.channel = k;
                    model.experts.base = base as usize;
                    model.experts.row = prediction::Palette::row(cur, pos, k);
                }
                let guide = template.map_or(base, |r| {
                    let q = (y as i64 + r.dy) as usize * cur.w + (x as i64 + r.dx) as usize;
                    r.img.v[k][q] as i32
                });
                if let Some(detail) = &mut model.detail {
                    detail.prepare(cur, guide, x, y, k, base);
                } else {
                    coder.sample(pos, k, base, guide);
                }
                let sym = if encode { residual(cur.v[k][pos], base) } else { 0 };
                let s = model.code_sym(coder, &h, k, activity, sym, &ev);
                cur.v[k][pos] = if modern { restore(s, base) } else { ((base + unzig(s)) & 255) as u8 };
                cur.r[k][pos] = s as u8;
                if let Some(detail) = &mut model.detail {
                    detail.observe(cur.v[k][pos]);
                }
                if let Some(w) = &mut spatial {
                    w.learn(x, k, i32::from(cur.v[k][pos]));
                }
            }
        }
    }
    Ok(())
}

fn push_window(window: &mut VecDeque<Img>, img: Img) {
    window.push_front(img);
    window.truncate(REF_WINDOW);
}

/// 查找能近似复现至少两张异尺寸图的母图。只用于小批量 PNG 的额外排序试编。
pub(crate) fn scale_anchor(images: &[RgbaImage], job: &Job) -> Result<Option<usize>, String> {
    let planes: Vec<_> = images.iter().map(Img::from_rgba).collect();
    let mut best = None;
    for (i, src) in planes.iter().enumerate() {
        let mut count = 0;
        for dst in &planes {
            job.check()?;
            if adaptive::supported(dst)
                && scale::eligible(src, dst)
                && scale::candidates(src, dst, job)?.iter().any(|&(error, _)| error <= 3 * 1024)
            {
                count += 1;
            }
        }
        // 最近邻放大图也可能精确复现其它尺寸。覆盖相同时先试像素更少的母图。
        if count >= 2 {
            let rank = (std::cmp::Reverse(count), src.w * src.h, i);
            best = Some(best.map_or(rank, |old| rank.min(old)));
        }
    }
    Ok(best.map(|(_, _, i)| i).filter(|&i| i != 0))
}

/// 流式编码器：依次 add 图片，最后 finish 得到码流。
pub struct Encoder {
    trial_slots: Vec<u32>,
    try_shift: bool,
    try_patterns: bool,
    model: Model<CONTEXTS>,
    enc: Enc,
    window: VecDeque<Img>,
    history: regions::History,
    tree: bool,
    global: bool,
    transparent: bool,
    images: usize,
}

impl Encoder {
    // Format-specific tests override model features after construction.
    #[cfg(test)]
    fn legacy_test(visual: bool) -> Self {
        let mut enc = Self::new(visual);
        enc.history.extra = Default::default();
        enc.try_shift = false;
        enc.try_patterns = false;
        enc.model.extended = false;
        enc
    }

    fn configured_features() -> u8 {
        let features = match std::env::var("MILC_PREDICT").as_deref() {
            Ok("off") => 0,
            Ok("weighted") => prediction::WEIGHTED,
            Ok("colour") => prediction::DICT,
            Ok("both") => prediction::WEIGHTED | prediction::DICT,
            _ => {
                let color = match std::env::var("MILC_COLOR").as_deref() {
                    Ok("off") => 0,
                    Ok("lift") => chroma::LIFT,
                    Ok("multi") => chroma::MULTI,
                    _ => chroma::LIFT | chroma::MULTI,
                };
                prediction::WEIGHTED | prediction::DICT | prediction::RECENT | color
            }
        };
        if features == 31 {
            let extra = match std::env::var("MILC_SHARE").as_deref() {
                Ok("off") => 0,
                Ok("cross") => shared::CROSS,
                Ok("index") => shared::INDEX,
                _ => shared::CROSS | shared::INDEX,
            };
            features | extra
        } else {
            features
        }
    }

    pub(crate) fn indexed_enabled() -> bool {
        Self::configured_features() & shared::INDEX != 0
    }

    /// transparent = true 时完全透明像素的 RGB 不编码（解码为 0），用于视觉无损档。
    pub fn new(transparent: bool) -> Self {
        let config = std::env::var("MILC_REGIONS").unwrap_or_default();
        let features = Self::configured_features();
        let mut model = Model::new(ModelKind::Adaptive);
        model.experts = prediction::Experts::new(features);
        model.sharing = shared::Sharing::new(features);
        let mut history = regions::History::default();
        let mode = std::env::var("MILC_AFFINE").unwrap_or_default();
        let enabled = features == 127 && config != "off" && mode != "off";
        history.extra.geometry = enabled && mode != "sparse";
        history.extra.sparse = enabled && mode != "affine";
        let pattern_mode = std::env::var("MILC_PATTERN_MODE").unwrap_or_default();
        model.extended = features == 127 && pattern_mode != "off";
        history.extra.enhanced = model.extended && enabled && pattern_mode != "pattern";
        Encoder {
            trial_slots: Vec::new(),
            try_patterns: model.extended && pattern_mode != "cross",
            try_shift: features == 127 && crate::pngbytes::compact_enabled("shift"),
            model,
            enc: Enc::new(),
            window: VecDeque::new(),
            transparent,
            images: 0,
            history,
            tree: !matches!(config.as_str(), "fixed" | "off"),
            global: !matches!(config.as_str(), "tree" | "off"),
        }
    }

    pub(crate) fn enable_gated(&mut self) {
        if self.model.extended && !self.transparent {
            self.model.detail = Some(Box::new(detail::Mixer::with_network()));
            self.enc.enable_gated();
        }
    }

    pub(crate) fn enable_multiscale(&mut self, shared: bool) {
        if self.model.extended && !self.transparent {
            self.model.detail = Some(Box::new(detail::Mixer::with_multiscale(shared)));
            self.enc.enable_multiscale();
        }
    }

    pub(crate) fn enable_bands(&mut self) {
        if self.model.extended && !self.transparent {
            self.model.detail = Some(Box::new(detail::Mixer::with_bands()));
            self.enc.enable_bands();
        }
    }

    pub(crate) fn enable_packets(&mut self, mode: PacketMode) {
        if self.model.extended && !self.transparent && mode != PacketMode::Off {
            self.model.detail = Some(Box::new(detail::Mixer::with_packets(mode)));
            self.enc.enable_packet(mode);
        }
    }

    pub(crate) fn enable_texture(&mut self, count: usize) {
        if self.model.extended && !self.transparent && count > 0 {
            self.model.detail = Some(Box::new(detail::Mixer::with_texture(count, true)));
            self.enc.enable_texture(count);
        }
    }

    pub(crate) fn finish_logged(self, job: &Job) -> Vec<u8> {
        for (i, bytes) in self.enc.texture_sizes() {
            job.log(format!("纹理预测候选 {} {} B", texture::NAMES[i], bytes + 9));
        }
        for (mode, bytes) in self.enc.packet_sizes() {
            job.log(format!("子带系数与小波包候选 {:?} {} B", mode, bytes + 9));
        }
        if let Some(bytes) = self.enc.bands_len() {
            job.log(format!("局部子带模型候选 {} B", bytes + 9));
        }
        if let Some(bytes) = self.enc.multiscale_len() {
            job.log(format!("多尺度网络 {} B", bytes + 9));
        }
        if let Some(bytes) = self.enc.gated_len() {
            job.log(format!("门控网络 {} B", bytes + 9));
        }
        if let Some(bytes) = self.enc.detail_len() {
            job.log(format!("纹理预测 {} B，原像素流 {} B", bytes + 9, self.enc.cost().0 + 9));
        }
        self.finish()
    }

    fn trial_image(
        &mut self, stream: &mut Enc, cur: &mut Img, job: &Job, plan: Option<&regions::Plan>,
    ) -> Result<(Model<CONTEXTS>, Option<deferred::Log>), String> {
        let region = plan.map(|p| (&self.history, Some(p)));
        let pixels = cur.w * cur.h;
        let small = pixels <= 16_384;
        if pixels > deferred::MAX_PIXELS || self.model.detail.is_none() {
            let model = self.model.trial(small, &mut self.trial_slots, |model| {
                code_image(model, stream, cur, &self.window, self.transparent, true, job, region)
            })?;
            return Ok((model, None));
        }

        // No secondary predictor feeds the primary cost. Keep its weights
        // outside the cloned trial and restore them even on cancellation.
        let detail = self.model.detail.take();
        let mut log = deferred::Log::default();
        let result = self.model.trial(small, &mut self.trial_slots, |model| {
            code_image(model, &mut log.record(stream), cur, &self.window, self.transparent, true, job, region)
        });
        self.model.detail = detail;
        result.map(|model| (model, Some(log)))
    }

    pub fn add(&mut self, img: &RgbaImage, job: &Job) -> Result<(), String> {
        let mut cur = Img::from_rgba(img);
        if self.transparent {
            for i in 0..cur.v[0].len() {
                if cur.v[0][i] == 0 {
                    for channel in &mut cur.v[1..] {
                        channel[i] = 0;
                    }
                }
            }
        }
        if let Some(texture) = self.model.detail.as_mut()
            .and_then(|d| d.packets.as_mut()).and_then(|p| p.texture.as_mut()) {
            texture.precompute(&cur, job)?;
        }
        let plan = regions::plan(&cur, &self.history, job, self.tree, self.global)?;
        let mut adaptive = adaptive::search(&self.enc, &mut cur, &self.window, job)?;
        let mut cyclic = false;
        if self.try_shift {
            if let Some(candidate) = shift::search(&self.enc, &cur, &self.window, job)? {
                if adaptive.as_ref().is_none_or(|old| candidate.cost() < old.cost()) {
                    adaptive = Some(candidate);
                    cyclic = true;
                }
            }
        }
        let mut formula = None;
        if self.try_patterns {
            if let Some(candidate) = pattern::search(&self.enc, &mut cur, &self.window, job)? {
                if adaptive.as_ref().is_none_or(|old| candidate.enc.cost() < old.cost()) {
                    formula = Some((candidate.kind, candidate.changed));
                    adaptive = Some(candidate.enc);
                    cyclic = false;
                }
            }
        }
        let extra = regions::affine::plan(&cur, &self.history, self.global, job)?;
        if plan.is_none() && adaptive.is_none() && extra.is_none() {
            code_image(&mut self.model, &mut self.enc, &mut cur, &self.window, self.transparent, true, job, None)?;
        } else {
            // 两条共享模型的候选分别试编。颜色/缩放候选使用独立模型，胜出时无需提交概率表。
            let mut normal = self.enc.fork();
            if let Some(alt) = &adaptive {
                normal.limit(alt.cost().0);
            }
            let regular = self.trial_image(&mut normal, &mut cur, job, None)?;
            let mut winner = if let Some(alt) = adaptive.filter(|alt| alt.cost() < normal.cost()) {
                for plane in &mut cur.r {
                    plane.fill(0);
                }
                (alt, None)
            } else {
                (normal, Some(regular))
            };
            let ordinary = if self.history.extra.enhanced && self.history.extra.geometry {
                extra.as_ref().and_then(|p| p.extra.as_ref()).and_then(|layout| layout.without_dictionary())
            } else { None };
            for plan in plan.iter().chain(extra.iter()).chain(ordinary.iter()) {
                let mut trial = self.enc.fork();
                trial.limit(winner.0.cost().0);
                let saved = std::mem::replace(&mut cur.r, std::array::from_fn(|_| vec![0; cur.w * cur.h]));
                let patch = self.trial_image(&mut trial, &mut cur, job, Some(plan))?;
                if trial.cost() < winner.0.cost() {
                    if std::env::var_os("MILC_REGION_TRACE").is_some() {
                        let (splits, leaves, far) = plan.stats();
                        eprintln!("region {} {} {} {} {}", self.images, splits, leaves, far, winner.0.cost().0 - trial.cost().0);
                    }
                    if let Some(layout) = &plan.extra {
                        self.model.affine = true;
                        if std::env::var_os("MILC_AFFINE_TRACE").is_some() {
                            let (maps, sparse, edits) = layout.stats();
                            eprintln!("affine {} {} {} {} {}", self.images, maps, sparse, edits, winner.0.cost().0 - trial.cost().0);
                        }
                    }
                    self.model.kind = ModelKind::Region;
                    winner = (trial, Some(patch));
                } else {
                    cur.r = saved;
                }
            }
            if winner.1.is_none() {
                if cyclic { self.model.cyclic = true; }
                if let Some((kind, edits)) = formula {
                    self.model.affine = true;
                    if std::env::var_os("MILC_PATTERN_TRACE").is_some() {
                        eprintln!("pattern {} {} {} {}", self.images, kind, edits, winner.0.cost().0);
                    }
                }
            }
            if let Some((mut model, log)) = winner.1 {
                if let Some(log) = log {
                    log.replay(&mut winner.0, self.model.detail.as_mut().unwrap(), &cur, model.st, job)?;
                    model.detail = self.model.detail.take();
                }
                model.kind = self.model.kind;
                model.affine = self.model.affine;
                self.model.accept(model);
            } else if self.model.kind != ModelKind::Region {
                self.model.kind = ModelKind::Template;
            }
            self.enc.commit(winner.0);
        }
        if let Some(bank) = &mut self.model.sharing.bank {
            std::sync::Arc::make_mut(bank).learn(&cur, job)?;
        }
        if let Some(palette) = &mut self.model.experts.palette {
            std::sync::Arc::make_mut(palette).learn(&cur, job)?;
        }
        if let Some(packets) = self.model.detail.as_mut().and_then(|d| d.packets.as_mut()) {
            packets.remember(&cur, job)?;
        }
        if self.global || self.tree {
            self.history.remember(&cur, true, job)?;
        }
        push_window(&mut self.window, cur);
        self.images += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Vec<u8> {
        let mut out = match self.model.kind {
            ModelKind::Region => REGION_TAG,
            ModelKind::Template => MAGIC,
            _ => ADAPTIVE_TAG,
        }
        .to_vec();
        out.push(self.transparent as u8);
        if self.model.experts.features != 0 {
            out[..4].copy_from_slice(match self.model.experts.features {
                127 if self.model.affine && self.model.extended => PATTERN_TAG,
                127 if self.model.affine => AFFINE_TAG,
                127 if self.model.cyclic => CYCLIC_TAG,
                63 | 95 | 127 => SHARED_TAG,
                15 | 23 | 31 => COLOUR_TAG,
                _ => PREDICTION_TAG,
            });
            out[4] |= self.model.experts.features << 1;
        }
        match self.enc.select_shortest() {
            Stream::Primary => {}
            Stream::Detail => out[..4].copy_from_slice(DETAIL_TAG),
            Stream::Gated => out[..4].copy_from_slice(GATED_TAG),
            Stream::Packet(mode) => {
                out[..4].copy_from_slice(match mode {
                    PacketMode::Shared => COEFFICIENT_TAG,
                    PacketMode::Tree => TREE_TAG,
                    PacketMode::Joint => JOINT_TAG,
                    PacketMode::Off | PacketMode::Auto => unreachable!(),
                });
            }
            Stream::Texture(i) => out[..4].copy_from_slice(texture::TAGS[i]),
            Stream::Bands => out[..4].copy_from_slice(BANDS_TAG),
            Stream::Multiscale => {
                let shared = self.model.detail.as_ref().unwrap().multiscale.as_ref().unwrap().shared;
                out[..4].copy_from_slice(if shared { MULTISCALE_TAG } else { LOCAL_TAG });
            }
        }
        let encoded = self.enc.finish();
        // 若整片仍在参考窗口内，直接比较两种载荷的精确字节数，无需缓存额外的原图。
        if self.images == self.window.len() {
            let rgba_size: usize = self.window.iter().map(|img| img.w * img.h * 4).sum();
            if rgba_size + 4 < encoded.len() {
                out[..4].copy_from_slice(ADAPTIVE_TAG);
                out[4] = self.transparent as u8 | RAW_RGBA;
                out.reserve(rgba_size + 4);
                for img in self.window.iter().rev() {
                    for i in 0..img.w * img.h {
                        out.extend_from_slice(&[img.v[2][i], img.v[1][i], img.v[3][i], img.v[0][i]]);
                    }
                }
                out.extend_from_slice(&crc32fast::hash(&out[5..]).to_le_bytes());
                return out;
            }
        }
        out.extend_from_slice(&encoded);
        out
    }
}

enum Payload<'a> {
    Previous(Model<OLD_CONTEXTS>, Dec<'a>),
    Current(Model<CONTEXTS>, Dec<'a>),
    Raw(&'a [u8]),
}

/// 流式解码器：按编码顺序传入每张图的尺寸，依次取回图片。
pub struct Decoder<'a> {
    payload: Payload<'a>,
    window: VecDeque<Img>,
    history: regions::History,
    transparent: bool,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 9 {
            return Err("像素码流格式错误".into());
        }
        let header: &[u8; 4] = data[..4].try_into().unwrap();
        let flags = data[4];
        let texture = texture::TAGS.iter().position(|&tag| tag == header);
        // A texture stream uses the joint tree+dictionary prior, including
        // its strict flags and all extended template semantics.
        let header = if texture.is_some() { JOINT_TAG } else { header };
        let payload = match header {
            SHARED_TAG | CYCLIC_TAG | AFFINE_TAG | PATTERN_TAG | DETAIL_TAG | GATED_TAG | MULTISCALE_TAG | LOCAL_TAG | BANDS_TAG | COEFFICIENT_TAG | TREE_TAG | JOINT_TAG
                if (flags >> 1 == 127 && (!matches!(header, GATED_TAG | MULTISCALE_TAG | LOCAL_TAG | BANDS_TAG | COEFFICIENT_TAG | TREE_TAG | JOINT_TAG) || flags == 0xfe))
                    || (header == SHARED_TAG && matches!(flags >> 1, 63 | 95)) => {
                let mut model = Model::new(ModelKind::Region);
                model.extended = matches!(header, PATTERN_TAG | DETAIL_TAG | GATED_TAG | MULTISCALE_TAG | LOCAL_TAG | BANDS_TAG | COEFFICIENT_TAG | TREE_TAG | JOINT_TAG);
                if let Some(i) = texture {
                    model.detail = Some(Box::new(detail::Mixer::with_texture(i + 1, false)));
                } else if matches!(header, COEFFICIENT_TAG | TREE_TAG | JOINT_TAG) {
                    let mode = match header {
                        COEFFICIENT_TAG => PacketMode::Shared,
                        TREE_TAG => PacketMode::Tree,
                        _ => PacketMode::Joint,
                    };
                    model.detail = Some(Box::new(detail::Mixer::with_packets(mode)));
                } else if header == BANDS_TAG {
                    model.detail = Some(Box::new(detail::Mixer::with_bands()));
                } else if matches!(header, MULTISCALE_TAG | LOCAL_TAG) {
                    model.detail = Some(Box::new(detail::Mixer::with_multiscale(header == MULTISCALE_TAG)));
                } else if header == GATED_TAG {
                    model.detail = Some(Box::new(detail::Mixer::with_network()));
                } else if header == DETAIL_TAG {
                    model.detail = Some(Box::new(detail::Mixer::new()));
                }
                model.affine = header == AFFINE_TAG || model.extended;
                model.cyclic = header == CYCLIC_TAG || model.affine;
                model.experts = prediction::Experts::new(flags >> 1);
                model.sharing = shared::Sharing::new(flags >> 1);
                Payload::Current(model, Dec::new(&data[5..]))
            }
            COLOUR_TAG if matches!(flags >> 1, 15 | 23 | 31) => {
                let mut model = Model::new(ModelKind::Region);
                model.experts = prediction::Experts::new(flags >> 1);
                Payload::Current(model, Dec::new(&data[5..]))
            }
            PREDICTION_TAG if matches!(flags,2..=7 | 14..=15) => {
                let mut model = Model::new(ModelKind::Region);
                model.experts = prediction::Experts::new(flags >> 1);
                Payload::Current(model, Dec::new(&data[5..]))
            }
            REGION_TAG | MAGIC | ADAPTIVE_TAG | CONTEXT_TAG if flags <= 1 => {
                let kind = match header {
                    CONTEXT_TAG => ModelKind::FullContext,
                    ADAPTIVE_TAG => ModelKind::Adaptive,
                    REGION_TAG => ModelKind::Region,
                    _ => ModelKind::Template,
                };
                Payload::Current(Model::new(kind), Dec::new(&data[5..]))
            }
            ADAPTIVE_TAG | CONTEXT_TAG if flags & !1 == RAW_RGBA => {
                let (rgba, crc) = data[5..].split_at(data.len() - 9);
                if crc32fast::hash(rgba).to_le_bytes() != crc {
                    return Err("原始像素校验失败".into());
                }
                Payload::Raw(rgba)
            }
            MIXED_TAG | LEGACY if flags <= 1 => {
                Payload::Previous(Model::new(if header == LEGACY { ModelKind::Legacy } else { ModelKind::BalancedMix }), Dec::new(&data[5..]))
            }
            _ => return Err("未知的像素码流版本或标记".into()),
        };
        Ok(Decoder { payload, window: VecDeque::new(), history: regions::History::default(), transparent: flags & 1 != 0 })
    }

    pub fn next(&mut self, w: u32, h: u32, job: &Job) -> Result<RgbaImage, String> {
        if let Payload::Raw(data) = &mut self.payload {
            job.check()?;
            let size = (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)).ok_or("图像尺寸越界")?;
            let (px, rest) = data.split_at_checked(size).ok_or("原始像素长度不足")?;
            *data = rest;
            return Ok(RgbaImage { w, h, px: px.to_vec() });
        }
        let mut cur = Img::new(w as usize, h as usize);
        match &mut self.payload {
            Payload::Previous(model, dec) => code_image(model, dec, &mut cur, &self.window, self.transparent, false, job, None)?,
            Payload::Current(model, dec) => {
                code_image(model, dec, &mut cur, &self.window, self.transparent, false, job, Some((&self.history, None)))?;
                if let Some(bank) = &mut model.sharing.bank {
                    std::sync::Arc::make_mut(bank).learn(&cur, job)?;
                }
                if let Some(palette) = &mut model.experts.palette {
                    std::sync::Arc::make_mut(palette).learn(&cur, job)?;
                }
                if let Some(packets) = model.detail.as_mut().and_then(|d| d.packets.as_mut()) {
                    packets.remember(&cur, job)?;
                }
                if model.kind == ModelKind::Region {
                    self.history.extra.sparse = model.affine;
                    self.history.extra.enhanced = model.extended;
                    self.history.remember(&cur, false, job)?;
                }
            }
            Payload::Raw(_) => unreachable!(),
        }
        let out = cur.to_rgba();
        push_window(&mut self.window, cur);
        Ok(out)
    }

    pub(crate) fn finish(self) -> Result<(), String> {
        if let Payload::Current(model, dec) = &self.payload {
            if matches!(model.kind, ModelKind::Template | ModelKind::Region) && !dec.complete() {
                return Err("扩展像素码流长度或结束区间错误".into());
            }
        }
        if matches!(self.payload, Payload::Raw(data) if !data.is_empty()) {
            return Err("原始像素码流有多余数据".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_exponent_preserves_every_rounding_boundary() {
        for i in 0..=30 {
            for pivot in [i as f32, i as f32 + 0.5] {
                for bits in pivot.to_bits().saturating_sub(16)..=pivot.to_bits() + 16 {
                    let v = f32::from_bits(bits);
                    for x in [v, -v] {
                        assert_eq!(exp_exponent(x), x.round() as i32, "{x:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn exp_ln_match_std() {
        for i in -2000..=2000 {
            let x = i as f32 / 100.0;
            let rel = (exp_det(x) - x.exp()).abs() / x.exp();
            assert!(rel < 2e-6, "exp({x}) rel err {rel}");
        }
        for j in 0..4096 {
            let p = (j as f64 + 0.5) / 4096.0;
            let v = p / (1.0 - p);
            assert!((ln_det(v) - v.ln()).abs() < 1e-12, "ln({v})");
        }
    }

    #[test]
    fn sparse_model_and_full_model_agree() {
        let mut base = Model::<CONTEXTS>::new(ModelKind::Adaptive);
        let run = |m: &mut Model<CONTEXTS>| {
            let mut stream = Enc::new();
            for i in 0..1536 {
                let ctx = std::array::from_fn(|j| mix(i % 37 + j as u32 % 13));
                m.code_sym(&mut stream, &ctx, i as usize % 4, i as usize % GROUPS, mix(i) & 255, &chroma::Evidence::default());
            }
            stream.finish()
        };
        run(&mut base);
        let mut full = base.clone();
        let expected = run(&mut full);
        let mut slots = Vec::new();
        let small = base
            .trial(true, &mut slots, |m| {
                assert_eq!(run(m), expected);
                Ok(())
            })
            .unwrap();
        let index = slots.as_ptr();
        assert!(slots.iter().all(|&v| v == 0));
        base.accept(small);
        assert!(base.t == full.t);
        assert_eq!(run(&mut base), run(&mut full));
        let cancelled = base.trial(true, &mut slots, |m| {
            run(m);
            Err("cancel".into())
        });
        assert!(cancelled.is_err() && base.t == full.t);
        assert_eq!(index, slots.as_ptr());
        assert!(slots.iter().all(|&v| v == 0));
    }

    #[test]
    fn residual_is_a_permutation_for_every_prediction() {
        for base in 0..=255 {
            let mut seen = [false; 256];
            for value in 0..=255u8 {
                let symbol = residual(value, base);
                assert!(!seen[symbol as usize]);
                seen[symbol as usize] = true;
                assert_eq!(restore(symbol, base), value);
            }
        }
    }

    fn noise(w: u32, h: u32) -> RgbaImage {
        let px = (0..w * h * 4).map(|i| mix(i + 1) as u8).collect();
        RgbaImage { w, h, px }
    }

    #[test]
    fn cropped_recoloured_and_edited_template() {
        let job = Job::new();
        let source = noise(72, 60);
        let mut crop = RgbaImage { w: 49, h: 40, px: Vec::new() };
        for y in 0..crop.h {
            for x in 0..crop.w {
                let start = ((y + 9) * source.w + x + 11) as usize * 4;
                for (k, offset) in [253, 18, 77, 3].into_iter().enumerate() {
                    crop.px.push(source.px[start + k].wrapping_add(offset));
                }
            }
        }
        let mut edit = crop.clone();
        edit.px[40..125].fill(0);
        let mut enc = Encoder::legacy_test(false);
        enc.add(&source, &job).unwrap();
        for im in [&crop, &edit] {
            let chosen = motion::choose(&Img::from_rgba(im), &enc.window, &job).unwrap();
            assert!(chosen.is_some());
            enc.add(im, &job).unwrap();
        }
        let flags = enc.model.experts.features << 1;
        let data = enc.finish();
        assert_eq!(data[4], flags);
        assert_eq!(data.starts_with(PREDICTION_TAG), flags > 0 && flags < 16);
        assert_eq!(data.starts_with(COLOUR_TAG), (16..64).contains(&flags));
        assert_eq!(data.starts_with(SHARED_TAG), flags >= 64);
        let mut dec = Decoder::new(&data).unwrap();
        for im in [&source, &crop, &edit] {
            assert_eq!(dec.next(im.w, im.h, &job).unwrap().px, im.px);
        }
        dec.finish().unwrap();
    }

    #[test]
    fn raw_fallback_checks_crc_dimensions_and_order() {
        let job = Job::new();
        let mut enc = Encoder::new(false);
        let mut images = [noise(32, 24), noise(25, 23)];
        images[1].px.reverse();
        for img in &images {
            enc.add(img, &job).unwrap();
        }
        let mut data = enc.finish();
        assert_eq!(data[4], RAW_RGBA);
        assert!(Decoder::new(&data).unwrap().finish().is_err());
        let mut dec = Decoder::new(&data).unwrap();
        assert!(dec.next(u32::MAX, u32::MAX, &job).is_err());
        for im in images {
            assert_eq!(dec.next(im.w, im.h, &job).unwrap().px, im.px);
        }
        assert!(dec.next(1, 1, &job).is_err());
        dec.finish().unwrap();
        data[5] ^= 1;
        assert!(Decoder::new(&data).is_err());
    }

    #[test]
    fn roundtrip() {
        let job = Job::new();
        let mk = |seed: u32| {
            let (w, h) = (37u32, 23u32);
            let px = (0..w * h * 4).map(|i| ((i / 4 % w) * 7 + (i / 4 / w) * 3 + (i % 4) * 50 + seed) as u8).collect();
            RgbaImage { w, h, px }
        };
        let imgs = [mk(0), mk(5), mk(9)];
        let mut enc = Encoder::new(false);
        for im in &imgs {
            enc.add(im, &job).unwrap();
        }
        let data = enc.finish();
        let mut dec = Decoder::new(&data).unwrap();
        for im in &imgs {
            assert_eq!(dec.next(im.w, im.h, &job).unwrap().px, im.px);
        }
    }
}
