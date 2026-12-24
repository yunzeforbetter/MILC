//! MILC 归档格式与压缩/解压/校验流程。
//!
//! 布局：b"MILC2" | level u8 | shards u16 | 若干段 [tag 4 字节][len u64 LE][data]
//!   TABL  xz 压缩的文件表：每项 name(u16 长度 + UTF-8) | kind u8 (0 像素编码, 1 原样) | w u32 | h u32 | size u64 | shard u16
//!   PIXL  像素级上下文混合码流：shards u16 | 每片 [len u64][data]（无损为 MLC，有损为带长度和 CRC32 的 WebP、AVIF 或 JPEG XL 帧）
//!   TXTR  有损图集选用共享纹理时替代 PIXL，含校验、块级颜色与透明度字典、分片引用。
//!   TXTC  合并纹理帧头、尺寸和分片引用，展开后按 TXTR 校验。EDGE 对透明轮廓跨图建模。
//!         RGBD 扩展在颜色表内混用原编码帧与跨图片局部纹理预测流。
//!   STRU  PNG 结构信息：shards u16 | 每片 [len u64][XZ、SCMX 或 SJNT，可带 STOK 前缀]（仅文件字节无损档）
//!   TOKN  deflate 选择码流：shards u16 | 每片 [len u64][data]（仅文件字节无损档）
//!   JXLR  JPEG 原件重建数据和其余原始内容，与 RAWF 互斥
//!   RAWF  xz 压缩的原样文件内容（按表顺序拼接）
//!
//! 普通像素流按尺寸分片，每片独立编码。共享纹理对各片选好的帧做块级试压，
//! 解码时先恢复块级字典，各片再并行读取只读条目。

use crate::imageio::{canonicalize, decode_8bit, encode_png, peek_dims, pixel_format};
use crate::job::{Job, Speed};
use crate::lossy;
mod balanced;
mod search;
use balanced::expert;
mod jpeg;
pub(crate) use balanced::structure::TokenMixer;
mod bases;
mod fast;
mod families;
mod resample;
mod stream;
mod tga;
mod textures;
mod colour;
use crate::pixcodec::{Decoder, Encoder, REF_WINDOW};
use crate::pngbytes::{Joiner, Order, SplitStats, Splitter};
use crate::RgbaImage;
use std::borrow::Cow;
use std::collections::HashSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const MAGIC: &[u8; 5] = b"MILC2";
const XZ_PRESET: u32 = 6 | 0x8000_0000; // 6 级 + extreme
/// 单片模型表的额外内存开销，仅用于向界面说明。
const MODEL_MIB: usize = (1 << 24) * 4 / (1024 * 1024);

/// 压缩档位。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    /// 视觉无损：完全透明像素的 RGB 不保存，解压为 PNG。
    Visual,
    /// 像素无损：RGBA 逐像素一致，解压为 PNG。
    Pixel,
    /// 文件字节无损：解压后与原文件逐字节相同。
    Bytes,
    /// 有损 WebP，每张图片保持尺寸和 Alpha，解包为 PNG。
    Lossy(u8),
}

impl Level {
    pub const ALL: [Level; 4] = [Level::Visual, Level::Pixel, Level::Bytes, Level::Lossy(80)];

    pub fn quality(self) -> Option<u8> {
        if let Self::Lossy(q) = self {
            Some(q)
        } else {
            None
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Lossy(q) => format!("有损 · 质量 {q}"),
            _ => self.name().to_owned(),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Level::Visual => "视觉无损",
            Level::Pixel => "像素无损",
            Level::Bytes => "文件字节无损",
            Level::Lossy(_) => "有损压缩",
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            Level::Visual => "重编码 PNG，清零全透明 RGB。",
            Level::Pixel => "保留像素，重编码 PNG，元数据可能丢失。",
            Level::Bytes => "保留原文件哈希、大小及内嵌元数据。",
            Level::Lossy(_) => "保留尺寸和透明度，允许颜色变化。",
        }
    }

    /// 一句话概括该档的核心取舍，用于界面卡片副标题。
    pub fn tagline(self) -> &'static str {
        match self {
            Level::Visual => "保留可见像素",
            Level::Pixel => "像素完全一致",
            Level::Bytes => "原文件可还原",
            Level::Lossy(_) => "按质量或体积调节",
        }
    }

    fn code(self) -> u8 {
        match self {
            Level::Visual => 0,
            Level::Pixel => 1,
            Level::Bytes => 2,
            Level::Lossy(q) => 3 + q,
        }
    }

    fn from_code(c: u8) -> Result<Self, String> {
        match c {
            0 => Ok(Level::Visual),
            1 => Ok(Level::Pixel),
            2 => Ok(Level::Bytes),
            3..=103 => Ok(Level::Lossy(c - 3)),
            _ => Err(format!("未知压缩档位 {c}")),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "visual" => Some(Level::Visual),
            "pixel" => Some(Level::Pixel),
            "bytes" => Some(Level::Bytes),
            "lossy" => Some(Level::Lossy(80)),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct Entry {
    name: String,
    coded: bool,
    w: u32,
    h: u32,
    size: u64,
    /// 该条目所在的像素码流分片；coded = false 时无意义。
    shard: u16,
}

/// 压缩结果统计。
#[derive(Clone, Debug)]
pub struct Summary {
    pub level: Level,
    pub files: usize,
    pub coded: usize,
    pub raw: usize,
    /// 实际使用的并行码流数，纯原样归档为 0。
    pub shards: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub elapsed: Duration,
    pub png: SplitStats,
    /// None 表示未校验
    pub verify: Option<Duration>,
}

impl Summary {
    pub fn ratio(&self) -> f64 {
        self.input_bytes as f64 / self.output_bytes.max(1) as f64
    }
}

/// 解压结果统计。
#[derive(Clone, Debug)]
pub struct Extracted {
    pub level: Level,
    pub files: usize,
    pub bytes: u64,
    pub elapsed: Duration,
}

// ---------------- 文件列表 ----------------

/// 列出输入（目录递归或单个文件），返回 (根目录, 相对路径列表)，相对路径用 '/' 分隔并排序。
fn list_input(input: &Path) -> Result<(PathBuf, Vec<String>), String> {
    let meta = fs::metadata(input).map_err(|e| format!("无法访问 {}：{e}", input.display()))?;
    if meta.is_file() {
        let root = input.parent().map(Path::to_path_buf).unwrap_or_default();
        let name = input.file_name().ok_or("无效文件名")?.to_string_lossy().into_owned();
        return Ok((root, vec![name]));
    }
    let mut out = Vec::new();
    let mut stack = vec![input.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = fs::read_dir(&dir).map_err(|e| format!("无法读取目录 {}：{e}", dir.display()))?;
        for ent in rd {
            let ent = ent.map_err(|e| e.to_string())?;
            let ft = ent.file_type().map_err(|e| e.to_string())?;
            let path = ent.path();
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file() {
                let rel = path.strip_prefix(input).map_err(|e| e.to_string())?;
                let name = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                out.push(name);
            }
        }
    }
    out.sort();
    Ok((input.to_path_buf(), out))
}

/// 归档内路径只允许普通路径段，防止解压写到目标目录之外。
fn safe_join(root: &Path, name: &str) -> Result<PathBuf, String> {
    let rel = Path::new(name);
    if name.is_empty() || !rel.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(format!("归档内含非法路径：{name}"));
    }
    Ok(root.join(rel))
}

// ---------------- 序列化工具 ----------------

fn xz_compress(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut e = xz2::write::XzEncoder::new(Vec::new(), XZ_PRESET);
    e.write_all(data).map_err(|e| e.to_string())?;
    e.finish().map_err(|e| e.to_string())
}

fn xz_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    xz2::read::XzDecoder::new(data)
        .read_to_end(&mut out)
        .map_err(|e| format!("xz 解压失败：{e}"))?;
    Ok(out)
}

fn encode_table(entries: &[Entry]) -> Vec<u8> {
    let mut t = Vec::new();
    t.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        let n = e.name.as_bytes();
        t.extend_from_slice(&(n.len() as u16).to_le_bytes());
        t.extend_from_slice(n);
        t.push(if e.coded { 0 } else { 1 });
        t.extend_from_slice(&e.w.to_le_bytes());
        t.extend_from_slice(&e.h.to_le_bytes());
        t.extend_from_slice(&e.size.to_le_bytes());
        t.extend_from_slice(&e.shard.to_le_bytes());
    }
    t
}

struct Cursor<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.d.len()).ok_or("归档数据截断")?;
        let s = &self.d[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

fn decode_table(t: &[u8], legacy: bool) -> Result<Vec<Entry>, String> {
    let mut c = Cursor { d: t, p: 0 };
    let n = c.u32()? as usize;
    let mut out = Vec::with_capacity(n.min(1 << 20));
    for _ in 0..n {
        let len = c.u16()? as usize;
        let name = String::from_utf8(c.take(len)?.to_vec()).map_err(|_| "文件名编码错误")?;
        let coded = c.u8()? == 0;
        let (w, h, size) = (c.u32()?, c.u32()?, c.u64()?);
        let shard = if legacy { 0 } else { c.u16()? };
        out.push(Entry {
            name,
            coded,
            w,
            h,
            size,
            shard,
        });
    }
    Ok(out)
}

struct Sections<'a> {
    textures: Option<Cow<'a, [u8]>>,
    profiles: Vec<Option<colour::Profile>>,
    level: Level,
    table: Vec<Entry>,
    /// 每个像素码流分片的原始字节（已拆掉外层长度前缀）。
    shards: Vec<Cow<'a, [u8]>>,
    structure: Vec<Vec<u8>>,
    tokens: Vec<&'a [u8]>,
    raw: Vec<u8>,
    plane: Option<&'a [u8]>,
    exact_graphics: bool,
}

/// 读取「分片数 u16 + 每片 [len u64][data]」这种打包形式。
fn unpack_shards<'a>(body: &'a [u8]) -> Result<Vec<&'a [u8]>, String> {
    let mut c = Cursor { d: body, p: 0 };
    let n = c.u16()? as usize;
    let mut out = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let len = usize::try_from(c.u64()?).map_err(|_| "分片长度过大")?;
        out.push(c.take(len)?);
    }
    Ok(out)
}

fn parse_archive(data: &[u8]) -> Result<Sections<'_>, String> {
    let mut s = parse_sections(data)?;
    if let Some(plane) = s.plane {
        s.raw = crate::pngbytes::planes::unpack(plane, s.table[0].size).ok_or("P16Z 恢复校验失败")?;
    }
    Ok(s)
}

// The streaming extractor can schedule the expensive replay after validating
// the table and reserving the original path on the reader thread.
fn parse_sections(data: &[u8]) -> Result<Sections<'_>, String> {
    let legacy = data.starts_with(b"MILC1");
    if data.len() < 8 || (!legacy && !data.starts_with(MAGIC)) {
        return Err("不是 MILC 归档文件".into());
    }
    let mut s = Sections {
        textures: None,
        profiles: Vec::new(),
        level: Level::from_code(data[5])?,
        table: Vec::new(),
        shards: Vec::new(),
        structure: Vec::new(),
        tokens: Vec::new(),
        raw: Vec::new(),
        plane: None,
        exact_graphics: false,
    };
    let mut c = Cursor {
        d: data,
        p: if legacy { 6 } else { 8 },
    };
    while c.p < data.len() {
        let tag: [u8; 4] = c.take(4)?.try_into().unwrap();
        let len = usize::try_from(c.u64()?).map_err(|_| "段长度过大")?;
        let body = c.take(len)?;
        if s.plane.is_some() {
            return Err("P16Z 尾部异常".into());
        }
        match &tag {
            b"TABL" => s.table = decode_table(&xz_decompress(body)?, legacy)?,
            b"TXTR" | b"TXTC" => {
                if legacy || (s.level.quality().is_none() && s.level!=Level::Pixel) || !s.shards.is_empty() {
                    return Err("共享纹理与档位不匹配或像素段重复".into());
                }
                if &tag == b"TXTC" {
                    let (dictionary, shards) = textures::compact::decode(body)?;
                    s.textures = Some(Cow::Owned(dictionary));
                    s.shards = shards.into_iter().map(Cow::Owned).collect();
                } else {
                    let (dictionary, shards) = textures::split(body)?;
                    s.textures = Some(Cow::Borrowed(dictionary));
                    s.shards = shards.into_iter().map(Cow::Borrowed).collect();
                }
                if s.level == Level::Pixel {
                    textures::validate_source(s.textures.as_deref().ok_or("缺少原图字典")?)?;
                }
            }
            b"PCOL" => {
                if s.textures.is_none() || !s.profiles.is_empty() || c.p != data.len() {
                    return Err("共享色彩段位置错误".into());
                }
                s.profiles = colour::read(body, &s.table)?;
            }
            b"PIXL" | b"PXLS" => {
                if !s.shards.is_empty() {return Err("重复像素段".into())}
                s.exact_graphics=&tag==b"PXLS";
                if s.exact_graphics && (legacy || s.level.quality().is_none()) {return Err("图标模式与档位不匹配".into())}
                s.shards = if legacy { vec![Cow::Borrowed(body)] } else { unpack_shards(body)?.into_iter().map(Cow::Borrowed).collect() };
            },
            b"STRU" => {
                s.structure = if legacy {
                    vec![xz_decompress(body)?]
                } else {
                    unpack_shards(body)?.into_iter().map(balanced::structure::unpack).collect::<Result<_, _>>()?
                }
            }
            b"TOKN" => s.tokens = if legacy { vec![body] } else { unpack_shards(body)? },
            b"P16Z" => {
                if legacy || s.table.len() != 1 || s.table[0].coded || !s.raw.is_empty()
                    || !s.shards.is_empty() || !s.tokens.is_empty() || !s.structure.is_empty()
                    || s.textures.is_some() || !s.profiles.is_empty() || data[6..8] != [0, 0]
                {
                    return Err("P16Z 文件表错误".into());
                }
                // Exact original-file fallback, also valid for visual/pixel/lossy.
                s.plane = Some(body);
            }
            b"JXLR" => {
                // A lossy block may also contain a final colour profile
                // section. PCOL independently checks its own position.
                let photo = !legacy && s.level.quality().is_some();
                let at_end = c.p == data.len() || (photo && data[c.p..].starts_with(b"PCOL"));
                if !(s.level == Level::Bytes || photo) || !s.raw.is_empty() || !at_end {
                    return Err("JPEG 原件段位置错误".into());
                }
                s.raw = jpeg::unpack(body, &s.table)?;
            }
            b"TGRP" => {
                if s.level != Level::Bytes || !s.raw.is_empty() || c.p != data.len() {
                    return Err("TGA 分离段位置错误".into());
                }
                s.raw = tga::unpack(body, &s.table)?;
            }
            b"RAWF" => s.raw = xz_decompress(body)?,
            b"LZ4F" => s.raw = stream::lz(body, 256 * 1024 * 1024)?,
            b"STOR" => s.raw = body.to_vec(),
            _ => {} // 未知段跳过，便于以后扩展
        }
    }
    if s.table.is_empty() || s.table.iter().any(|e| e.coded && e.shard as usize >= s.shards.len()) {
        return Err("归档文件表缺失或分片索引无效".into());
    }
    Ok(s)
}

/// 按「分片数 u16 + 每片 [len u64][data]」打包。
fn pack_shards<'a>(parts: impl ExactSizeIterator<Item = &'a [u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(parts.len() as u16).to_le_bytes());
    for d in parts {
        out.extend_from_slice(&(d.len() as u64).to_le_bytes());
        out.extend_from_slice(d);
    }
    out
}

fn push_section(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(tag);
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(body);
}

// ---------------- 分片规划 ----------------

/// 单片像素模型的常驻内存（2^24 个 u32 槽位）。
pub const SHARD_MODEL_MIB: usize = MODEL_MIB;

/// 全部线程可用的逻辑核数。
pub fn max_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// 线程数对压缩率的经验影响：返回 (相对压缩率变化百分比, 相对加速倍数)。
///
/// 数值来自 283 张图标集（8.34 Mpx）的实测：1→1.0×/0%、2→2.0×/-0.16%、4→3.9×/-0.42%、
/// 8→7.7×/-0.74%、14→11.7×/-2.0%，中间档位线性插值。实际损失取决于同尺寸图片的聚集程度：
/// 尺寸杂乱时跨图引用本来就少，损失会更小。
pub fn shard_tradeoff(threads: usize) -> (f32, f32) {
    const POINTS: [(usize, f32, f32); 5] = [(1, 0.0, 1.0), (2, -0.16, 2.0), (4, -0.42, 3.9), (8, -0.74, 7.7), (14, -2.0, 11.7)];
    let t = threads.clamp(1, 64);
    for w in POINTS.windows(2) {
        let (t0, r0, s0) = w[0];
        let (t1, r1, s1) = w[1];
        if t <= t1 {
            let f = (t - t0) as f32 / (t1 - t0) as f32;
            return (r0 + (r1 - r0) * f, s0 + (s1 - s0) * f);
        }
    }
    let (_, r, s) = POINTS[POINTS.len() - 1];
    // 超过 14 片按核数线性外推，压缩率损失按片数缓慢增长
    let extra = t.saturating_sub(14) as f32;
    (r - extra * 0.35, s + extra * 0.82)
}

/// 把待编码图片分配到若干分片：同尺寸图片尽量留在同一片以保住跨图引用，各片像素量尽量均衡。
///
/// idx 为参与像素编码的文件下标（调用方已完成模板排序），dims 与之对齐；返回每个 idx 位置的分片号。
fn plan_shards(idx: &[usize], dims: &[Option<(u32, u32)>], shards: usize) -> Vec<u16> {
    let mut groups: std::collections::BTreeMap<(u32, u32), Vec<usize>> = std::collections::BTreeMap::new();
    for (pos, &i) in idx.iter().enumerate() {
        groups.entry(dims[i].unwrap_or((0, 0))).or_default().push(pos);
    }
    let weight = |k: &(u32, u32), n: usize| (k.0 as u64 * k.1 as u64).max(1) * n as u64;
    let total: u64 = groups.iter().map(|(k, v)| weight(k, v.len())).sum();
    let target = (total / shards as u64).max(1);

    let mut ordered: Vec<_> = groups.into_iter().collect();
    ordered.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    let mut load = vec![0u64; shards];
    let mut assign = vec![0u16; idx.len()];
    for (key, members) in ordered {
        // 大组拆成若干连续小块分散到各片；小组整块塞进当前最轻的片
        let pieces = (weight(&key, members.len()).div_ceil(target) as usize)
            .clamp(1, shards)
            .min(members.len());
        let per = members.len().div_ceil(pieces);
        for chunk in members.chunks(per) {
            let sid = (0..shards).min_by_key(|&s| load[s]).unwrap_or(0);
            for &p in chunk {
                assign[p] = sid as u16;
            }
            load[sid] += weight(&key, chunk.len());
        }
    }
    assign
}

// 每个网格记 Alpha、G 水平与垂直梯度的平均值。仅用于编码端排序，解码按文件表顺序工作。
const GRID: usize = 12;
type Signature = [u8; GRID * GRID * 3];

fn signature(img: &RgbaImage) -> Signature {
    let (w, h) = (img.w as usize, img.h as usize);
    let mut sums = [[0u64; 3]; GRID * GRID];
    let mut counts = [0u64; GRID * GRID];
    for (y, row) in img.px.chunks_exact(4 * w).enumerate() {
        for (x, pixel) in row.chunks_exact(4).enumerate() {
            let cell = y * GRID / h * GRID + x * GRID / w;
            counts[cell] += 1;
            sums[cell][0] += pixel[3] as u64;
            if x > 0 {
                sums[cell][1] += pixel[1].abs_diff(row[4 * (x - 1) + 1]) as u64;
            }
            if y > 0 {
                sums[cell][2] += pixel[1].abs_diff(img.px[4 * ((y - 1) * w + x) + 1]) as u64;
            }
        }
    }
    std::array::from_fn(|i| {
        let count = counts[i / 3].max(1);
        ((sums[i / 3][i % 3] + count / 2) / count) as u8
    })
}

fn signature_distance(a: &Signature, b: &Signature) -> u32 {
    a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u32).sum()
}

/// 从离中心最远的图片开始，依次追加最近邻，避免在相似系列之间来回跳转。
fn nearest_order(features: &[Signature], job: &Job) -> Result<Vec<usize>, String> {
    if features.is_empty() {
        return Ok(Vec::new());
    }
    let mean = std::array::from_fn(|i| (features.iter().map(|feature| feature[i] as usize).sum::<usize>() / features.len()) as u8);
    let distances = job.distance_matrix(features);
    if distances.is_some() {
        job.log(format!("设备匹配完成，共 {} 张图片", features.len()));
    }
    let mut remaining: Vec<usize> = (0..features.len()).collect();
    let mut next = features
        .iter()
        .enumerate()
        .max_by_key(|(_, feature)| signature_distance(&mean, feature))
        .map_or(0, |(i, _)| i);
    let mut order = Vec::with_capacity(features.len());
    while !remaining.is_empty() {
        job.check()?;
        let index = remaining.remove(next);
        order.push(index);
        next = remaining
            .iter()
            .enumerate()
            .min_by_key(|(_, &i)| {
                distances
                    .as_ref()
                    .map_or_else(|| signature_distance(&features[index], &features[i]), |d| d[index * features.len() + i])
            })
            .map_or(0, |(pos, _)| pos);
    }
    Ok(order)
}

/// 只重排同尺寸 PNG 占用的文件表位置，保持其他文件的顺序和重名转换规则。
fn group_templates(root: &Path, names: &mut [String], level: Level, job: &Job) -> Result<(), String> {
    let mut groups = std::collections::BTreeMap::<_, Vec<usize>>::new();
    for (i, name) in names.iter().enumerate() {
        job.check()?;
        if pixel_format(name) == Some(image::ImageFormat::Png) {
            if let Some(size) = peek_dim(&root.join(name), image::ImageFormat::Png) {
                groups.entry(size).or_default().push(i);
            }
        }
    }
    let groups: Vec<_> = groups.values().filter(|g| g.len() > REF_WINDOW).collect();
    if groups.is_empty() {
        return Ok(());
    }
    job.begin("匹配相似图片", groups.iter().map(|g| g.len() as u64).sum());
    for group in groups {
        // 限制单次最近邻搜索的工作量，避免大目录的总开销随文件数平方增长。
        for batch in group.chunks(512) {
            let mut positions = Vec::with_capacity(batch.len());
            let mut features = Vec::with_capacity(batch.len());
            for &i in batch {
                job.check()?;
                let bytes = fs::read(root.join(&names[i])).map_err(|e| format!("读取 {} 失败：{e}", names[i]))?;
                if let Some(mut image) = decode_8bit(&bytes, image::ImageFormat::Png) {
                    if level == Level::Visual {
                        canonicalize(&mut image);
                    }
                    features.push(signature(&image));
                    positions.push(i);
                }
                job.advance(1);
            }
            if positions.len() <= REF_WINDOW {
                continue;
            }
            let order = nearest_order(&features, job)?;
            let sorted: Vec<_> = order.iter().map(|&index| names[positions[index]].clone()).collect();
            for (position, name) in positions.into_iter().zip(sorted) {
                names[position] = name;
            }
        }
    }
    Ok(())
}

/// 只读文件头拿尺寸，失败返回 None（交给分片 0 自行解码后再定位）。
fn peek_dim(path: &Path, format: image::ImageFormat) -> Option<(u32, u32)> {
    let (buf, n) = peek_header(path)?;
    peek_dims(&buf[..n], format)
}

fn peek_header(path: &Path) -> Option<([u8; 512], usize)> {
    let mut buf = [0u8; 512];
    let mut f = fs::File::open(path).ok()?;
    let mut n = 0usize;
    while n < buf.len() {
        match f.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(_) => return None,
        }
    }
    Some((buf, n))
}

// ---------------- 压缩 ----------------

/// 单个分片的编码结果。
struct ShardOut {
    profiles: Vec<(usize, colour::Profile)>,
    choices: Vec<lossy::joint::Choices>,
    side_savings: usize,
    pixel: Vec<u8>,
    structure: Vec<u8>,
    tokens: Vec<u8>,
    stats: SplitStats,
    /// (文件下标, 结果)，按该片内的编码顺序。
    items: Vec<(usize, ShardItem)>,
}

// Keep matched STRU/TOKN streams and statistics together, including
// entropy-model markers and the original raw-file fallback threshold.
struct PngSide {
    structure: Vec<u8>,
    tokens: Vec<u8>,
    stats: SplitStats,
    saved: usize,
}

impl PngSide {
    fn size(&self) -> usize { self.structure.len() + self.tokens.len() }

    fn pack(sp: Splitter, job: &Job) -> Result<Self, String> {
        let mut stats = sp.stats;
        let crate::pngbytes::Packed { structure, tokens, saved, joint, model_input, parser } = sp.finish_packed(
            |buf| {
                job.check()?;
                xz_compress(buf)
            },
            |msg| job.log(msg),
            &mut stats,
        )?;
        let original = structure.len();
        let mut structure = match model_input {
            Some(mut raw) => balanced::structure::choose(structure, &mut raw, job)?,
            None => structure,
        };
        for mut raw in joint {
            job.check()?;
            if let Some(alt) = balanced::structure::joint(&mut raw, job)? {
                job.log(format!("PNG 联合决策 {}，候选 {} B，已有 {} B", raw[4], alt.len(), structure.len()));
                if alt.len() < structure.len() { structure = alt; }
            }
        }
        let saved = saved + original - structure.len();
        if parser {
            balanced::structure::mark_tokens(&mut structure);
        }
        Ok(Self { structure, tokens, stats, saved })
    }

    fn choose(self, mut candidate: Self) -> Self {
        if candidate.size() >= self.size() { return self; }
        candidate.saved = self.saved + (self.size() - candidate.size());
        candidate
    }
}

enum ShardItem {
    Coded {
        w: u32,
        h: u32,
    },
    /// 无法做像素编码，交回主线程原样存储。
    Raw(Vec<u8>),
}

/// 压缩 input（目录或单个文件）到 output 归档。
///
/// `threads` 为并行码流上限。小批量无损归档还会实测单流成本。
/// `verify` 为 true 时压缩后完整解码一遍并与原文件比对。
pub fn compress(input: &Path, output: &Path, level: Level, verify: bool, threads: usize, job: &Job) -> Result<Summary, String> {
    compress_with_target(input, output, level, verify, threads, None, job)
}

/// 有损目标为归档占原文件总字节数的百分比，包含文件表和所有原样文件。
pub fn compress_with_target(
    input: &Path,
    output: &Path,
    level: Level,
    verify: bool,
    threads: usize,
    target: Option<u8>,
    job: &Job,
) -> Result<Summary, String> {
    let start = Instant::now();
    if job.gradient_replay && (level != Level::Bytes || job.speed == Speed::Fast) {
        return Err("--gradient-replay 仅支持文件字节无损的均衡、高压缩及极限档".into());
    }
    if job.local_fast && !job.local_quality {
        return Err("局部快速搜索需要启用局部感知质量".into());
    }
    if job.detail_fast && !job.detail_pixels {
        return Err("细节快速选择需要细节像素预测".into());
    }
    if job.detail_pixels && (job.speed != Speed::Balanced || !matches!(level, Level::Bytes | Level::Pixel)
        || target.is_some() || job.target_bytes.is_some()) {
        return Err("--detail-pixels 仅适用于均衡档文件字节无损和像素无损".into());
    }
    if job.source_textures && (target.is_some() || job.target_bytes.is_some()
        || !(level == Level::Pixel || level.quality().is_some())) {
        return Err("--source-textures 仅适用于像素无损和按质量有损压缩".into());
    }
    if job.rgb_textures && !job.shared_textures {
        return Err("局部 RGB 需要启用共享纹理字典".into());
    }
    if job.photo_max && (!job.photo_rd || job.photo_fast) {
        return Err("照片极限搜索需要开启照片深度试压，不能与快速搜索同时开启".into());
    }
    if job.photo_fast && !job.photo_rd {
        return Err("照片快速搜索需要开启照片深度试压".into());
    }
    if job.photo_rd {
        if !crate::NATIVE_CODECS { return Err(crate::native::MISSING.into()); }
        if level.quality().is_none() || target.is_some() || job.target_bytes.is_some() || job.lossy_codec != crate::job::LossyCodec::Webp {
            return Err("--photo-rd 仅适用于按质量压缩的有损档，请保留默认 WebP 作为画质基准".into());
        }
    }
    if (job.shared_textures || job.joint_rd) && (level.quality().is_none() || target.is_some() || job.target_bytes.is_some()) {
        return Err("--shared-textures、--rgb-textures 和 --joint-rd 仅适用于按质量压缩的有损档".into());
    }
    if job.joint_rd && !crate::NATIVE_CODECS {
        return Err("--joint-rd 需要具备 SSIMULACRA2 的完整构建".into());
    }
    if job.local_quality && (level.quality().is_none() || target.is_some() || job.target_bytes.is_some()) {
        return Err("--local-quality 仅适用于按质量压缩的有损档".into());
    }
    if level.quality().is_none() && (job.lossy_codec!=crate::job::LossyCodec::Webp || job.webp_method!=crate::job::WebpMethod::Thorough) {
        return Err("照片编码器和 WebP 搜索选项只用于有损模式".into());
    }
    if job.lossy_codec!=crate::job::LossyCodec::Webp && !crate::NATIVE_CODECS {
        return Err(crate::native::MISSING.into());
    }
    if job.deflate_replay && (job.speed != Speed::Max || level != Level::Bytes) {
        return Err("--deflate-replay 仅用于文件字节无损极限档".into());
    }
    if job.texture_mode != crate::job::TextureMode::Off && !matches!(job.packet_mode, crate::job::PacketMode::Off | crate::job::PacketMode::Auto) {
        return Err("纹理预测已包括小波包自动比较，请移除单独的 --packet-mode 或使用 auto".into());
    }
    if job.uses_bands() && (job.speed != Speed::Max || !matches!(level, Level::Bytes | Level::Pixel)
        || job.classic_pixel) {
        return Err("局部子带和小波包仅用于文件或像素极限档，请关闭经典像素模型".into());
    }
    if (job.wavelet||job.context_mix) && (job.speed.quick()||!matches!(level,Level::Bytes|Level::Pixel)||job.adaptive) {
        return Err("模型试压仅用于文件或像素高压缩和极限档，请先关闭自适应试压".into());
    }
    if job.alpha_error>127 || (job.alpha_error>0 && level.quality().is_none()) {
        return Err("透明度误差只能用于有损档，范围为 0 到 127".into());
    }
    if job.target_bytes.is_some_and(|n|n==0 || target.is_some() || level.quality().is_none()) {
        return Err("字节上限须为有损档正整数，不能同时指定比例".into());
    }
    let target=target.or(job.target_bytes.map(|_|100));
    if job.min_s2.is_some_and(|m|m>100 || level.quality().is_none() || !crate::NATIVE_CODECS) {
        return Err("最低 S2 仅适用于完整构建的有损档，范围为 0 到 100".into());
    }
    if job.jpeg_xl && (level!=Level::Bytes || job.speed==Speed::Fast || !crate::NATIVE_CODECS) {
        return Err("JPEG 可逆转码需要完整构建的文件无损档，极速档除外".into());
    }
    if job.adaptive && !(job.shared_bases && job.speed == Speed::Max && level == Level::Bytes) {
        return Err("自适应试压需要文件极限档并开启跨图共享".into());
    }
    if job.classic_pixel && !(job.speed == Speed::Max && level == Level::Pixel) {
        return Err("经典像素模型仅适用于像素极限档".into());
    }
    if level.quality().is_some_and(|q| q > 100) {
        return Err("有损质量须在 0 到 100 之间".into());
    }
    if let Some(percent) = target {
        if level.quality().is_none() || !(1..=100).contains(&percent) {
            return Err("目标体积仅适用于有损模式，范围为 1% 到 100%".into());
        }
    }
    job.check()?;
    let (root, mut names) = list_input(input)?;
    if let Ok(dest) = fs::canonicalize(output) {
        if input.is_file() && fs::canonicalize(input).ok().as_ref() == Some(&dest) {
            return Err("归档输出位置与输入文件相同".into());
        }
        names.retain(|name| fs::canonicalize(root.join(name)).ok().as_ref() != Some(&dest));
    }
    if let Ok(part) = fs::canonicalize(stream::partial(output)) {
        if input.is_file() && fs::canonicalize(input).ok().as_ref() == Some(&part) {
            return Err("输入文件与续压文件重合".into());
        }
        names.retain(|n| fs::canonicalize(root.join(n)).ok().as_ref() != Some(&part));
    }
    if names.is_empty() {
        return Err("输入目录中没有文件".into());
    }
    if names.len() > u32::MAX as usize || names.iter().any(|name| name.len() > u16::MAX as usize) {
        return Err("文件数或相对路径长度超出归档格式上限".into());
    }
    if families::enabled(level, job) {
        families::group(&root, &mut names, job)?;
    }
    job.set_lossy_budget(target.is_some());
    let result = stream::run(&root, &names, output, level, verify, threads, target, job, start);
    job.set_lossy_budget(false);
    result
}

fn legacy(
    root: &Path,
    mut names: Vec<String>,
    output: &Path,
    level: Level,
    verify: bool,
    threads: usize,
    target: Option<u8>,
    job: &Job,
    start: Instant,
) -> Result<Summary, String> {
    let selected = match target {
        Some(percent) => search_quality(percent, job, |q| build_archive(root, &names, q, threads, job))?,
        None => search::block(root, &mut names, level, threads, job)?,
    };
    let (out, mut summary) = selected;
    summary.elapsed = start.elapsed();
    if verify {
        let vstart = Instant::now();
        verify_archive(&out, &root, job)?;
        summary.verify = Some(vstart.elapsed());
        job.log(format!("校验通过（{:.1}s）", vstart.elapsed().as_secs_f64()));
    }
    job.check()?;
    job.begin("写出归档", 1);
    let dir = output.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(dir).map_err(|e| format!("创建输出目录失败：{e}"))?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|e| e.to_string())?;
    tmp.write_all(&out).map_err(|e| format!("写出归档失败：{e}"))?;
    tmp.as_file().sync_all().map_err(|e| e.to_string())?;
    job.check()?;
    tmp.persist(output).map_err(|e| format!("写出 {} 失败：{e}", output.display()))?;
    job.advance(1);
    job.log(format!(
        "{}，{} → {}，压缩比 {:.3}x，{} 条码流，用时 {:.1}s",
        summary.level.label(),
        human(summary.input_bytes),
        human(summary.output_bytes),
        summary.ratio(),
        summary.shards,
        summary.elapsed.as_secs_f64()
    ));
    Ok(summary)
}

type Candidate = (Vec<u8>, Summary);

fn search_quality(percent: u8, job: &Job, encode: impl Fn(Level) -> Result<Candidate, String>) -> Result<Candidate, String> {
    let mut best = None;
    let label=job.target_bytes.map_or_else(||format!("{percent}%"),|n|format!("{n} B"));
    let mut smallest = u64::MAX;
    let mut budget = 0;
    let (mut low, mut high) = (0i16, 100i16);
    // 保留每次已实际编码且达标的候选，最终按整个归档的字节数验收。
    while low <= high {
        job.check()?;
        let quality = (low + high) / 2;
        job.log(format!("尝试质量 {quality}，目标体积 ≤ {label}"));
        let candidate = encode(Level::Lossy(quality as u8))?;
        budget = job.target_bytes.unwrap_or((candidate.1.input_bytes as u128 * percent as u128 / 100) as u64);
        let size = candidate.1.output_bytes;
        smallest = smallest.min(size);
        if size <= budget {
            best = Some(candidate);
            low = quality + 1;
        } else {
            high = quality - 1;
        }
    }
    best.ok_or_else(|| format!("目标 {label}（{budget} B）未达成，实测最小 {smallest} B。请调高目标体积。"))
}

fn archive_header(level: Level, shards: usize, entries: &[Entry]) -> Result<Vec<u8>, String> {
    let mut out = MAGIC.to_vec();
    out.push(level.code());
    out.extend_from_slice(&(shards as u16).to_le_bytes());
    push_section(&mut out, b"TABL", &xz_compress(&encode_table(entries))?);
    Ok(out)
}

fn append_raw(out: &mut Vec<u8>, root: &Path, entries: &[Entry], cached: &mut [Option<Vec<u8>>], level: Level, job: &Job) -> Result<(), String> {
    let mut raw = xz2::write::XzEncoder::new(Vec::new(), XZ_PRESET);
    let tga_ok = level == Level::Bytes && job.shared_bases && matches!(job.speed, Speed::Balanced | Speed::Max) && tga::eligible(entries);
    let jpeg_ok = jpeg::eligible(entries, level, job);
    let mut originals = (tga_ok || jpeg_ok).then(Vec::new);
    for (e, payload) in entries.iter().zip(cached) {
        if e.coded {
            continue;
        }
        job.check()?;
        let bytes = match payload.take() {
            Some(b) => b,
            None => fs::read(root.join(&e.name)).map_err(|err| format!("读取 {} 失败：{err}", e.name))?,
        };
        if bytes.len() as u64 != e.size {
            return Err(format!("压缩期间文件大小变化：{}", e.name));
        }
        raw.write_all(&bytes).map_err(|e| e.to_string())?;
        if let Some(data) = &mut originals { data.extend_from_slice(&bytes); }
    }
    let packed = raw.finish().map_err(|e| e.to_string())?;
    if let Some(data) = originals {
        let tga = if tga_ok {tga::pack(&data, entries, job)?.filter(|b| b.len() < packed.len())} else {None};
        if jpeg_ok {
            let limit = tga.as_ref().map_or(packed.len(), Vec::len).min(data.len());
            if let Some(body) = jpeg::pack(&data, entries, limit, job)? {
                push_section(out, b"JXLR", &body);
                return Ok(());
            }
        }
        if let Some(body) = tga {
            push_section(out, b"TGRP", &body);
            return Ok(());
        }
        if jpeg_ok && data.len() < packed.len() {
            push_section(out, b"STOR", &data);
            return Ok(());
        }
    }
    push_section(out, b"RAWF", &packed);
    Ok(())
}

// 小批量按完整归档择优，包括文件表和 PNG 结构。只调整 PNG 文件的编码顺序。
fn compare_batch(root: &Path, names: &[String], level: Level, threads: usize, selected: &mut Candidate, job: &Job) -> Result<(), String> {
    let mut pixels = 0u64;
    let mut png_only = true;
    let mut sizes = HashSet::new();
    for name in names.iter() {
        job.check()?;
        let Some(fmt) = pixel_format(name) else { return Ok(()) };
        let Some((w, h)) = peek_dim(&root.join(name), fmt) else { return Ok(()) };
        png_only &= fmt == image::ImageFormat::Png;
        sizes.insert((w, h));
        pixels = pixels.saturating_add(u64::from(w) * u64::from(h));
        if pixels > 1_048_576 {
            return Ok(());
        }
    }
    let mut compare = |order: &[String], label: &str| -> Result<(), String> {
        job.check()?;
        job.log(format!("比较{label}归档体积"));
        let candidate = build_archive(root, order, level, 1, job)?;
        if candidate.0.len() < selected.0.len() {
            job.log(format!("{label}归档节省 {} B", selected.0.len() - candidate.0.len()));
            *selected = candidate;
        }
        Ok(())
    };
    if threads > 1 {
        compare(names, "单流")?;
    }
    if !png_only || sizes.len() < 2 || names.len() < 3 {
        return Ok(());
    }
    let mut images = Vec::with_capacity(names.len());
    for name in names.iter() {
        job.check()?;
        let bytes = fs::read(root.join(name)).map_err(|e| format!("读取 {name} 失败：{e}"))?;
        let Some(mut img) = decode_8bit(&bytes, image::ImageFormat::Png) else {
            return Ok(());
        };
        if level == Level::Visual {
            canonicalize(&mut img);
        }
        images.push(img);
    }
    if let Some(anchor) = crate::pixcodec::scale_anchor(&images, job)? {
        let mut order = names.to_vec();
        order[..=anchor].rotate_right(1);
        compare(&order, "母图优先")?;
    }
    Ok(())
}

fn build_archive(root: &Path, names: &[String], level: Level, threads: usize, job: &Job) -> Result<Candidate, String> {
    let tiny_batch = job.lossy_codec == crate::job::LossyCodec::Webp
        && names.len() >= 16 && !job.lossy_budget();
    if level.quality().is_some() && (job.lossy_codec == crate::job::LossyCodec::Auto || tiny_batch) {
        let best=build_ordered(root,names,level,threads,job,Order::Raw,job.speed)?;
        return search::graphics(root,names,level,best,job);
    }
    if job.speed != Speed::Max {
        let mode = if Encoder::indexed_enabled() && std::env::var("MILC_PNG_INDEX").as_deref() != Ok("raw") {
            Order::Plain
        } else {
            Order::Raw
        };
        let best = build_ordered(root, names, level, threads, job, mode, job.speed)?;
        if job.small_png_trial && job.speed == Speed::High && level == Level::Bytes {
            return search::small_png(root, names, mode, best, job);
        }
        return Ok(best);
    }
    let mut best = build_ordered(root, names, level, threads, job, Order::Raw, Speed::Max)?;
    if level != Level::Bytes || !Encoder::indexed_enabled() {
        return Ok(best);
    }
    let setting = std::env::var("MILC_PNG_INDEX").unwrap_or_default();
    if setting == "raw" {
        return Ok(best);
    }
    // Probe only IHDR. Unsupported images retain their original file bytes.
    let mut indexed = false;
    for name in names {
        job.check()?;
        if pixel_format(name) != Some(image::ImageFormat::Png) {
            continue;
        }
        let mut header = [0u8; 29];
        if fs::File::open(root.join(name)).and_then(|mut f| f.read_exact(&mut header)).is_ok()
            && &header[..8] == b"\x89PNG\r\n\x1a\n"
            && &header[12..16] == b"IHDR"
            && matches!(header[24], 1 | 2 | 4 | 8)
            && header[25] == 3
            && header[28] == 0
        {
            indexed = true;
            break;
        }
    }
    if indexed {
        for (mode, label) in [(Order::Plain, "plain"), (Order::Recent, "recent"), (Order::Adjacent, "adj")] {
            if mode == Order::Adjacent && !crate::pngbytes::compact_enabled("adj") {
                continue;
            }
            if matches!(setting.as_str(), "plain" | "recent" | "adj") && setting != label {
                continue;
            }
            let candidate = build_ordered(root, names, level, threads, job, mode, Speed::Max)?;
            job.log(format!("索引 PNG {label} 试编 {} B，当前最小 {} B", candidate.0.len(), best.0.len()));
            if candidate.0.len() < best.0.len() {
                best = candidate;
            }
        }
    }
    Ok(best)
}

// Once per block, after the existing maximum-effort order search. Keep
// the complete winning archive together with its matching statistics.
fn compare_shared(
    root: &Path, names: &[String], level: Level, threads: usize,
    best: &mut Candidate, job: &Job,
) -> Result<(), String> {
    if level != Level::Bytes || job.speed != Speed::Max || !job.shared_bases
        || names.iter().filter(|n| pixel_format(n) == Some(image::ImageFormat::Png)).take(2).count() < 2
    {
        return Ok(());
    }
    job.check()?;
    let trial = shared_trial(root, names, level, threads, job)?;
    job.log(format!("极限择优，跨图共享 {} B，原候选 {} B", trial.0.len(), best.0.len()));
    if trial.0.len() < best.0.len() {
        *best = trial;
    }
    Ok(())
}

fn shared_trial(root: &Path, names: &[String], level: Level, threads: usize, job: &Job) -> Result<Candidate, String> {
    let mut ordered = names.to_vec();
    ordered.sort();
    families::group(root, &mut ordered, job)?;
    let order = if Encoder::indexed_enabled() && std::env::var("MILC_PNG_INDEX").as_deref() != Ok("raw") {
        Order::Plain
    } else {
        Order::Raw
    };
    job.log("跨图共享试压");
    build_ordered(root, &ordered, level, threads, job, order, Speed::Balanced)
}

fn build_ordered(root: &Path, names: &[String], level: Level, threads: usize, job: &Job, order: Order, speed: Speed) -> Result<Candidate, String> {
    build_payload(root, names, (level, level), threads, job, order, speed)
}

// A lossy archive may use a complete exact RGBA stream for a group of icons.
// Write its outer level directly, without patching a serialized header.
fn build_payload(
    root: &Path, names: &[String], (level, outer): (Level, Level), threads: usize,
    job: &Job, order: Order, speed: Speed,
) -> Result<Candidate, String> {
    debug_assert!(level == outer || (level == Level::Pixel && outer.quality().is_some()));
    let mut total = 0u64;
    let mut formats = Vec::with_capacity(names.len());
    let mut sizes = Vec::with_capacity(names.len());
    let mut dims = Vec::with_capacity(names.len());
    for n in names {
        job.check()?;
        let path = root.join(n);
        let size = fs::metadata(&path).map_err(|e| format!("读取 {n} 的大小失败：{e}"))?.len();
        sizes.push(size);
        total += size;
        let fmt = pixel_format(n);
        dims.push(fmt.and_then(|f| peek_dim(&path, f)));
        formats.push(fmt);
    }

    let links = if speed == Speed::Balanced && level == Level::Bytes && names.len() > 1 {
        resample::plan(root, names, &dims, job)?
    } else {
        vec![resample::Link::default(); names.len()]
    };
    // Keep each anchor before all of its children in the archive table.
    let ordered;
    let mut links = links;
    let names = if links.iter().any(|l| l.parent.is_some()) {
        let perm = resample::ordering(&links);
        let mut inverse = vec![0; names.len()];
        for (i, &old) in perm.iter().enumerate() {
            inverse[old] = i;
        }
        links = perm.iter().map(|&old| {
            let mut link = links[old];
            link.parent = link.parent.map(|id| inverse[id]);
            link
        }).collect();
        sizes = perm.iter().map(|&old| sizes[old]).collect();
        dims = perm.iter().map(|&old| dims[old]).collect();
        formats = perm.iter().map(|&old| formats[old]).collect();
        ordered = perm.iter().map(|&old| names[old].clone()).collect::<Vec<_>>();
        ordered.as_slice()
    } else { names };

    // 字节无损档只对 PNG 做像素编码，其它格式没有字节级重建路径，直接原样存储
    let codable = |i: usize| match formats[i] {
        None => false,
        Some(f) => level != Level::Bytes || f == image::ImageFormat::Png,
    };
    let coded_idx: Vec<usize> = (0..names.len()).filter(|&i| codable(i)).collect();
    let mut shards = threads.clamp(1, 64).min(coded_idx.len().max(1));
    let mut small_tiles = false;
    if speed == Speed::Balanced && level.quality().is_none() {
        let (mut pixels, mut largest) = (0u64, 0u64);
        for &i in &coded_idx {
            if let Some((w, h)) = dims[i] {
                let p = w as u64 * h as u64;
                pixels += p;
                largest = largest.max(p);
            }
        }
        // Tiny images benefit from amortizing the probability tables and
        // sharing PNG side information across more images per stream.
        if level == Level::Bytes && coded_idx.len() >= 64 && pixels <= 3 * 1024 * 1024 {
            shards = shards.min(if pixels <= 1024 * 1024 { 1 } else { 2 });
        }
        // A small sheet and its many sprites can share exact tiles in one stream.
        if pixels <= 1024 * 1024 && coded_idx.len() > 64 && largest * 4 > pixels {
            shards = 1;
            small_tiles = coded_idx.iter().filter(|&&i| dims[i].is_some_and(|(w, h)| w < 8 || h < 8)).count() * 10 >= coded_idx.len() * 9;
        }
    }
    let mut plan = plan_shards(&coded_idx, &dims, shards);
    if links.iter().any(|l| l.parent.is_some()) {
        let mut loads = vec![0u64; shards];
        let mut owner = vec![0u16; names.len()];
        for (pos, &i) in coded_idx.iter().enumerate() {
            let sid = if let Some(parent) = links[i].parent.filter(|&p| p < i) {
                owner[parent] as usize
            } else {
                (0..shards).min_by_key(|&j| loads[j]).unwrap()
            };
            owner[i] = sid as u16;
            plan[pos] = sid as u16;
            loads[sid] += dims[i].map_or(1, |(w,h)| w as u64 * h as u64);
        }
        shards = loads.iter().filter(|&&n| n > 0).count().max(1);
    }
    job.log(format!(
        "共 {} 个文件，{}，档位：{}，{} 条并行码流",
        names.len(),
        human(total),
        level.label(),
        shards
    ));
    let coded_bytes = coded_idx.iter().map(|&i| sizes[i]).sum();
    job.begin("压缩中", coded_bytes);

    // Keep only one extreme-preset XZ workspace live across shards.
    let pack_lock = std::sync::Mutex::new(());
    let outs: Vec<Result<ShardOut, String>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..shards)
            .map(|sid| {
                let mine: Vec<usize> = coded_idx.iter().zip(&plan).filter(|(_, &s)| s as usize == sid).map(|(&i, _)| i).collect();
                let pack_lock = &pack_lock;
                let links = &links;
                let formats = &formats;
                let sizes = &sizes;
                let dims = &dims;
                sc.spawn(move || -> Result<ShardOut, String> {
                    let quick = level.quality().is_none() && speed.quick();
                    let mut enc = (!quick && level.quality().is_none()).then(|| Encoder::new(level == Level::Visual));
                    // Amortize the extra statistics over at least 4096 pixels in this shard.
                    if (level == Level::Bytes || (level == Level::Pixel && !job.classic_pixel)) && speed == Speed::Max
                        && mine.iter().filter_map(|&i| dims[i]).fold(0u64, |n, (w,h)| n.saturating_add(w as u64 * h as u64)) >= 4096
                    {
                        if let Some(e) = &mut enc {
                            // Ablation is encoder-only. The stream header always controls decoding.
                            match std::env::var("MILC_MULTISCALE").as_deref() {
                                _ if job.texture_mode != crate::job::TextureMode::Off => e.enable_texture(job.texture_mode as usize),
                                _ if job.packet_mode != crate::job::PacketMode::Off => e.enable_packets(job.packet_mode),
                                _ if job.local_bands => e.enable_bands(),
                                Ok("off") => e.enable_gated(),
                                Ok("local") => e.enable_multiscale(false),
                                _ => e.enable_multiscale(true),
                            }
                        }
                    }
                    let mut rapid = quick.then(|| fast::Writer::new(speed == Speed::Balanced));
                    let small_trial = job.small_png_trial && level == Level::Bytes && speed == Speed::Balanced;
                    let mut detail = ((job.detail_pixels || small_trial) && speed == Speed::Balanced && quick && !small_tiles)
                        .then(balanced::detail::Trial::default);
                    // Delay the ordinary pass until we know the shard makeup.
                    // Shared-base pruning must still see its original baseline.
                    let mut selection = ((job.detail_fast || small_trial) && detail.is_some() && !job.shared_bases
                        && mine.len() <= 4096
                        && balanced::detail::Trial::can_defer(mine.iter().map(|&i| dims[i])))
                        .then(balanced::detail::Selection::default);
                    let mut adaptive = (quick && speed == Speed::Balanced && selection.is_none())
                        .then(|| balanced::Writer::new(small_tiles));
                    let mut scaled = resample::Writer::default();
                    let mut trial = (quick && level == Level::Bytes && speed == Speed::Balanced && mine.len()>=2).then(balanced::Trial::default);
                    let mut shared = (job.shared_bases && trial.is_some()).then(bases::Trial::default);
                    let mut experts = [
                        (enc.is_some() && job.context_mix).then(||expert::Writer::new(false)),
                        (enc.is_some() && job.wavelet).then(||expert::Writer::new(true)),
                    ];
                    let mut webp = Vec::new();
                    let mut alpha_cache = lossy::alpha::Cache::default();
                    let mut choices = Vec::new();
                    let mut profiles = Vec::new();
                    let mut splitter = (level == Level::Bytes).then(Splitter::new);
                    let mut replay = job.deflate_replay.then(crate::pngbytes::ReplayTrial::default);
                    if job.shared_bases && (shared.is_some() || speed == Speed::Max) && balanced::factor::options().1 {
                        if let Some(sp) = &mut splitter { sp.enable_joint(); }
                    }
                    let mut items = Vec::with_capacity(mine.len());
                    for i in mine {
                        job.check()?;
                        let bytes = fs::read(root.join(&names[i])).map_err(|e| format!("读取 {} 失败：{e}", names[i]))?;
                        let size = bytes.len() as u64;
                        if size != sizes[i] {
                            return Err(format!("压缩期间文件大小变化：{}", names[i]));
                        }
                        let decoded = match &mut splitter {
                            Some(sp) => match &mut replay {
                                Some(trial) => sp.add_replay(&bytes, order, trial),
                                None => sp.add_ordered(&bytes, order),
                            },
                            None => decode_8bit(&bytes, formats[i].ok_or("内部错误：格式缺失")?),
                        };
                        match decoded {
                            Some(mut img) => {
                                let (w, h) = (img.w, img.h);
                                if job.photo_rd && outer.quality().is_some() {
                                    match colour::photo_reference(&bytes, &mut img, job.min_s2 == Some(100)) {
                                        Some(true) => job.log("照片 RGB ICC 已转换为 sRGB"),
                                        Some(false) => (),
                                        None => {
                                            items.push((i, ShardItem::Raw(bytes)));
                                            job.advance(size);
                                            continue;
                                        }
                                    }
                                }
                                if let Some(quality) = level.quality() {
                                    let options = (job.joint_rd && names.len() > 1).then_some(&mut choices);
                                    if !lossy::append_options(&mut webp, &img, quality, bytes.len(), job, options, &mut alpha_cache)? {
                                        items.push((i, ShardItem::Raw(bytes)));
                                        job.advance(size);
                                        continue;
                                    }
                                    if job.shared_textures && names.len() > 1 {
                                        if let Some(profile) = colour::extract(&bytes) {
                                            profiles.push((i,profile));
                                        }
                                    }
                                } else if let Some(encoder) = &mut enc {
                                    encoder.add(&img, job)?;
                                    for slot in &mut experts {
                                        if let Some(writer)=slot {
                                            if !writer.add(&img,job)? { *slot=None; }
                                        }
                                    }
                                } else if let Some(encoder) = &mut rapid {
                                    if level == Level::Visual {
                                        canonicalize(&mut img);
                                    }
                                    if level == Level::Bytes && speed == Speed::Balanced && scaled.add(links[i], &img, &bytes, job)? {
                                        items.push((i, ShardItem::Coded { w, h }));
                                        job.advance(size);
                                        continue;
                                    }
                                    if let Some(t) = &mut shared { t.push(&img); }
                                    if (adaptive.is_some() || selection.is_some()) && balanced::noisy(&img) {
                                        adaptive = None;
                                        selection = None;
                                        trial = None;
                                    }
                                    if adaptive.is_some() || selection.is_some() {
                                        if let Some(t) = &mut detail { t.push(w, h); }
                                        if let Some(t) = &mut trial { t.push(&img); }
                                        if let Some(plan) = &mut selection { plan.observe(&img); }
                                        if let Some(b) = &mut adaptive { b.add(&img, job)?; }
                                    }
                                    encoder.add(img, job)?;
                                }
                                items.push((i, ShardItem::Coded { w, h }));
                            }
                            None => items.push((i, ShardItem::Raw(bytes))),
                        }
                        job.advance(size);
                    }
                    let mut out = ShardOut {
                        profiles,
                        choices,
                        side_savings: 0,
                        pixel: {
                            let simple = rapid.map_or_else(|| enc.map_or(webp, |e| e.finish_logged(job)), fast::Writer::finish);
                            let mut detail_stream = None;
                            let chosen = if let Some(plan) = selection {
                                detail.ok_or("缺少细节分片计划")?.select(plan, simple, trial, job)?
                            } else if let Some(b) = adaptive {
                                let mixed = b.finish();
                                let mixed = if let Some(t) = trial { t.choose(mixed, small_tiles, job)? } else { mixed };
                                job.log(format!("均衡像素流 {} B，轻量混合 {} B", simple.len(), mixed.len()));
                                if mixed.len() < simple.len() {
                                    if let Some(t) = detail {
                                        detail_stream = t.choose(&simple, mixed.len(), job)?;
                                    }
                                    mixed
                                } else {
                                    simple
                                }
                            } else {
                                simple
                            };
                            let chosen = if let Some(t) = shared { t.choose(chosen, small_tiles, job)? } else { chosen };
                            let chosen=experts.into_iter().flatten().fold(chosen,|buf,writer|writer.choose(buf,job));
                            // Compare after all existing trials so their pruning thresholds do not change.
                            let chosen = detail_stream.filter(|v| v.len() < chosen.len()).unwrap_or(chosen);
                            scaled.finish(chosen, job)
                        },
                        structure: Vec::new(),
                        tokens: Vec::new(),
                        stats: SplitStats::default(),
                        items,
                    };
                    if let Some(sp) = splitter {
                        let _guard = pack_lock.lock().map_err(|_| "结构编码异常")?;
                        let mut side = PngSide::pack(sp, job)?;
                        if let Some(trial) = replay {
                            let hits = trial.hits;
                            if let Some(alt) = trial.finish() {
                                job.check()?;
                                let candidate = PngSide::pack(alt, job)?;
                                job.log(format!("PNG Deflate 回放命中 {hits}，结构与令牌 {} B，原候选 {} B", candidate.size(), side.size()));
                                side = side.choose(candidate);
                            }
                        }
                        out.stats = side.stats;
                        out.side_savings = side.saved;
                        out.structure = side.structure;
                        out.tokens = side.tokens;
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("编码线程异常退出".into())))
            .collect()
    });
    let mut outs = outs.into_iter().collect::<Result<Vec<_>, _>>()?;

    job.begin("组装归档", 1);
    // 按编码顺序还原文件表，并复用分片线程已读取的原文件。
    let mut entries: Vec<_> = names
        .iter()
        .zip(&sizes)
        .map(|(name, &size)| Entry {
            name: name.clone(),
            coded: false,
            w: 0,
            h: 0,
            size,
            shard: 0,
        })
        .collect();
    let mut raw_payload = vec![None; names.len()];
    for (sid, out) in outs.iter_mut().enumerate() {
        for (i, item) in out.items.drain(..) {
            match item {
                ShardItem::Coded { w, h } => {
                    let entry = &mut entries[i];
                    entry.coded = true;
                    entry.w = w;
                    entry.h = h;
                    entry.shard = sid as u16;
                }
                ShardItem::Raw(bytes) => raw_payload[i] = Some(bytes),
            }
        }
    }

    let mut coded = entries.iter().filter(|e| e.coded).count();
    let mut out = archive_header(outer, if coded == 0 { 0 } else { shards }, &entries)?;
    let mut profile_section = Vec::new();
    if coded > 0 {
        let tag = if level != outer { b"PXLS" } else { b"PIXL" };
        if level.quality().is_some() && coded > 1 && (job.shared_textures || job.joint_rd) {
            let parts = outs.iter().map(|o| o.pixel.as_slice()).collect::<Vec<_>>();
            let profiles = colour::pack(entries.len(), outs.iter().flat_map(|o| o.profiles.iter().copied()));
            let overhead = if profiles.is_empty() { 0 } else { 12 + profiles.len() };
            let cost = |tag: &[u8; 4], len| if tag == b"TXTR" { len + overhead } else { len };
            let mut best = textures::select(&parts, &entries, job, overhead)?;
            if job.joint_rd {
                let inputs = outs.iter().map(|o| (o.pixel.as_slice(), o.choices.as_slice()));
                if let Some(trial) = lossy::joint::allocate(inputs, job)? {
                    let candidate = textures::select(&trial.iter().map(Vec::as_slice).collect::<Vec<_>>(), &entries, job, overhead)?;
                    let prior = cost(best.0,best.1.len());
                    let next = cost(candidate.0,candidate.1.len());
                    if next < prior && !(overhead > 0 && best.0 == b"TXTR" && candidate.0 != b"TXTR") {
                        job.log(format!("图集联合净节省 {} B", prior-next));
                        best = candidate;
                    }
                }
            }
            push_section(&mut out, best.0, &best.1);
            if best.0 == b"TXTR" { profile_section = profiles; }
        } else {
            push_section(&mut out, tag, &pack_shards(outs.iter().map(|o| o.pixel.as_slice())));
        }
    }
    if level == Level::Bytes && coded > 0 {
        push_section(&mut out, b"STRU", &pack_shards(outs.iter().map(|o| o.structure.as_slice())));
        push_section(&mut out, b"TOKN", &pack_shards(outs.iter().map(|o| o.tokens.as_slice())));
    }
    let mut png = SplitStats::default();
    for o in &outs {
        png.zlib += o.stats.zlib;
        png.modeled += o.stats.modeled;
        png.raw_zlib += o.stats.raw_zlib;
    }
    let side_savings = outs.iter().map(|o| o.side_savings).sum::<usize>();
    drop(outs);
    let planes = if level == Level::Bytes && coded == 0 && entries.len() == 1 {
        job.check()?;
        raw_payload[0].as_deref().and_then(crate::pngbytes::planes::pack)
    } else {
        None
    };
    if let Some(body) = planes {
        job.check()?;
        job.log(format!("P16Z 16 位通道分离 {} B，原文件 {} B", body.len(), total));
        push_section(&mut out, b"P16Z", &body);
        png.zlib += 1;
        coded = 1;
    } else if coded < entries.len() {
        append_raw(&mut out, root, &entries, &mut raw_payload, level, job)?;
    }
    if !profile_section.is_empty() {
        job.log(format!("共享 PNG 伽马与色度，含段头 {} B",profile_section.len()+12));
        push_section(&mut out, b"PCOL", &profile_section);
    }
    // 随机或已高度优化的 PNG 有时会被结构与模型开销放大。仅在字节档膨胀时再试整批原文件。
    if level == Level::Bytes && coded > 0 && (out.len() + side_savings) as u64 >= total {
        job.begin("比较原文件压缩体积", 1);
        let mut originals = entries.clone();
        for e in &mut originals {
            e.coded = false;
            e.w = 0;
            e.h = 0;
            e.shard = 0;
        }
        let mut alternative = archive_header(level, 0, &originals)?;
        append_raw(&mut alternative, root, &originals, &mut raw_payload, level, job)?;
        if alternative.len() < out.len() {
            job.log(format!("原文件合并压缩节省 {} B", out.len() - alternative.len()));
            out = alternative;
            coded = 0;
            png = SplitStats::default();
        }
    }
    job.advance(1);
    let summary = Summary {
        level: outer,
        files: entries.len(),
        coded,
        raw: entries.len() - coded,
        shards: if coded == 0 { 0 } else { shards },
        input_bytes: total,
        output_bytes: out.len() as u64,
        elapsed: Duration::ZERO,
        png,
        verify: None,
    };
    Ok((out, summary))
}

// ---------------- 解码 ----------------

enum Item {
    Image(RgbaImage, Option<colour::Profile>),
    File(Vec<u8>),
}

/// 按表顺序解出每个条目，交给 sink 处理（sink 收到该条目在文件表中的下标）。
///
/// 各分片互不相干，因此每片由一个线程独立解码，sink 必须可并发调用：
/// 解压时输出名已提前算好，sink 只做纯写入，互不影响。
fn decode_sections(
    s: Sections<'_>,
    job: &Job,
    stage: &str,
    sink: impl Fn(usize, &Entry, Item) -> Result<(), String> + Sync,
) -> Result<Level, String> {
    let total = s.table.iter().try_fold(0u64, |n, e| n.checked_add(e.size)).ok_or("归档总大小溢出")?;
    job.begin(stage, total);
    if s.level == Level::Bytes && (s.structure.len() != s.shards.len() || s.tokens.len() != s.shards.len()) {
        return Err("PNG 结构信息与码流分片数不匹配".into());
    }
    let bytes_level = s.level == Level::Bytes;
    let framed = s.textures.is_some() || (s.level.quality().is_some() && !s.exact_graphics);
    let dictionary = s.textures.as_deref().map(|body| textures::Dictionary::read_with_job(body,job)).transpose()?;
    let dictionary = dictionary.as_ref();
    let profiles = &s.profiles;
    let shards = s.shards.len();
    let table = &s.table;
    let (structure, tokens) = (&s.structure, &s.tokens);
    // parse_archive has validated the shard indices. Preserve table order within each shard.
    let mut per_shard: Vec<Vec<(usize, &Entry)>> = vec![Vec::new(); shards];
    for (i, e) in table.iter().enumerate() {
        if e.coded { per_shard[e.shard as usize].push((i, e)); }
    }
    let limit = stream::decode_limit(
        job,
        !framed && s.shards.iter().any(|d| !d.starts_with(fast::TAG) && !balanced::supports(d) && !bases::supports(d) && !resample::supports(d)),
        !framed && s.shards.iter().any(|d| balanced::supports(d) || bases::supports(d) || resample::supports(d)),
    );
    for (group, batch) in per_shard.chunks(limit).enumerate() {
        let result: Result<(), String> = std::thread::scope(|sc| {
            let handles: Vec<_> = batch
                .iter()
                .enumerate()
                .map(|(offset, mine)| {
                    let sid = group * limit + offset;
                    let shard = s.shards[sid].as_ref();
                    let stru = if bytes_level { Some(structure[sid].as_slice()) } else { None };
                    let tok = if bytes_level { Some(tokens[sid]) } else { None };
                    let sink = &sink;
                    sc.spawn(move || -> Result<(), String> {
                        if framed {
                            let mut data = shard;
                            for &(i, e) in mine {
                                job.check()?;
                                let image = match dictionary {
                                    Some(d) => d.next(&mut data, e.w, e.h)?,
                                    None => lossy::next(&mut data, e.w, e.h)?,
                                };
                                sink(i, e, Item::Image(image,profiles.get(i).copied().flatten()))?;
                                job.advance(e.size);
                            }
                            if !data.is_empty() {
                                return Err("有损码流有多余数据".into());
                            }
                            return Ok(());
                        }
                        if !bytes_level && resample::supports(shard) { return Err("跨分辨率码流需要文件字节档".into()); }
                        let (mut scaled, shard) = resample::Reader::split(shard)?;
                        if !bytes_level && bases::supports(shard) { return Err("共享基础图需要文件字节档".into()); }
                        let (mut shared, shard) = bases::Reader::split(shard)?;
                        let mut rapid = shard.starts_with(fast::TAG).then(|| fast::Reader::new(shard)).transpose()?;
                        let mut adaptive = balanced::supports(shard).then(|| balanced::Reader::new(shard)).transpose()?;
                        let mut alternative=expert::Reader::open(shard)?;
                        let mut decoder = if rapid.is_none() && adaptive.is_none() && alternative.is_none() {
                            Some(Decoder::new(shard)?)
                        } else {
                            None
                        };
                        let mut joiner = stru.zip(tok).map(|(a, b)| Joiner::new(a, b));
                        for &(i, e) in mine {
                            job.check()?;
                            let img = scaled.next(e.w, e.h, job, || {
                                let frame = match (&mut rapid, &mut adaptive) {
                                    _ if alternative.is_some() => alternative.as_mut().unwrap().next(e.w,e.h,job),
                                    (Some(r), _) => r.next(e.w, e.h, job),
                                    (_, Some(r)) => r.next(e.w, e.h, job),
                                    _ => decoder.as_mut().unwrap().next(e.w, e.h, job),
                                }?;
                                shared.restore(frame, job)
                            })?;
                            let item = match &mut joiner {
                                Some(j) => {
                                    let bytes = j.next(&img);
                                    if bytes.len() as u64 != e.size { return Err(format!("{} PNG 文件长度错误", e.name)); }
                                    scaled.check_file(&bytes).map_err(|err| format!("{} {err}",e.name))?;
                                    Item::File(bytes)
                                },
                                None => Item::Image(img,None),
                            };
                            sink(i, e, item)?;
                            job.advance(e.size);
                        }
                        if let Some(j) = joiner { j.finish()?; }
                        scaled.finish()?;
                        shared.finish()?;
                        if let Some(r)=alternative {return r.finish()}
                        match (rapid, adaptive) {
                            (Some(r), _) => r.finish(),
                            (_, Some(r)) => r.finish(),
                            _ => decoder.unwrap().finish(),
                        }
                    })
                })
                .collect();
            let mut first = Ok(());
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first.is_ok() {
                            first = Err(e);
                        }
                    }
                    Err(_) => {
                        if first.is_ok() {
                            first = Err("解码线程异常退出".into());
                        }
                    }
                }
            }
            first
        });
        result?;
    }

    // 原样存储的文件按表顺序从 RAWF 段顺序切出，无并行收益
    let mut raw_pos = 0usize;
    for (i, e) in s.table.iter().enumerate().filter(|(_, e)| !e.coded) {
        job.check()?;
        let end = usize::try_from(e.size)
            .ok()
            .and_then(|n| raw_pos.checked_add(n))
            .filter(|&n| n <= s.raw.len())
            .ok_or("原样文件数据截断")?;
        let bytes = s.raw[raw_pos..end].to_vec();
        raw_pos = end;
        sink(i, e, Item::File(bytes))?;
        job.advance(e.size);
    }
    Ok(s.level)
}

/// 解码归档并与 root 下的原文件比对：原样文件比对字节，像素与视觉档比对 RGBA，有损档检查码流、尺寸及 Alpha。
fn verify_archive(data: &[u8], root: &Path, job: &Job) -> Result<(), String> {
    verify_sections(parse_archive(data)?, root, job)
}
fn verify_sections(s: Sections<'_>, root: &Path, job: &Job) -> Result<(), String> {
    let level = s.level;
    let failed: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    decode_sections(s, job, "校验中", |_, e, item| {
        safe_join(root, &e.name)?;
        let orig = fs::read(root.join(&e.name)).map_err(|err| format!("读取原文件 {} 失败：{err}", e.name))?;
        let ok = match item {
            Item::File(bytes) => bytes == orig,
            Item::Image(img,profile) => {
                if profile.is_some() && colour::extract(&orig) != profile {
                    return Err("PNG 色彩描述与原图不一致".into());
                }
                let fmt = pixel_format(&e.name).ok_or("内部错误：非图片被像素编码")?;
                let mut o = decode_8bit(&orig, fmt).ok_or_else(|| format!("原图无法解码：{}", e.name))?;
                if job.photo_rd && level.quality().is_some() {
                    colour::photo_reference(&orig, &mut o, job.min_s2 == Some(100)).ok_or("照片色彩转换复核失败")?;
                }
                if level == Level::Visual {
                    canonicalize(&mut o);
                }
                let same_size = o.w == img.w && o.h == img.h;
                if level.quality().is_some() {
                    same_size && job.min_s2.is_none_or(|min|crate::native::meets(&o,&img,min)) && o.px.chunks_exact(4).zip(img.px.chunks_exact(4)).all(|(a, b)| a[3].abs_diff(b[3])<=job.alpha_error && (!matches!(a[3],0|255) || a[3]==b[3]))
                } else {
                    same_size && o.px == img.px
                }
            }
        };
        if !ok {
            let mut f = failed.lock().unwrap();
            if f.is_none() {
                *f = Some(format!("校验失败：{} 与原文件不一致", e.name));
            }
        }
        Ok(())
    })?;
    match failed.into_inner().unwrap() {
        Some(msg) => Err(msg),
        None => Ok(()),
    }
}

/// 解压归档到 out_dir。像素档位的图片输出为 PNG（扩展名改为 .png，重名时追加序号）。
pub fn decompress(input: &Path, out_dir: &Path, job: &Job) -> Result<Extracted, String> {
    let start = Instant::now();
    let mut file = fs::File::open(input).map_err(|e| e.to_string())?;
    let mut magic = [0u8; 5];
    file.read_exact(&mut magic).map_err(|_| "归档头截断")?;
    if &magic == stream::MAGIC3 {
        return stream::extract(file, out_dir, job, start);
    }
    if &magic != MAGIC && &magic != b"MILC1" {
        return Err("不是 MILC 归档文件".into());
    }
    let data = fs::read(input).map_err(|e| format!("读取 {} 失败：{e}", input.display()))?;
    let s = parse_archive(&data)?;
    // 输出名先按表顺序全部算好：名字分配依赖顺序，不能放进并行解码里做
    let mut used: HashSet<String> = s
        .table
        .iter()
        .filter(|e| !e.coded || e.name.to_ascii_lowercase().ends_with(".png"))
        .map(|e| e.name.to_ascii_lowercase())
        .collect();
    let out_names: Vec<String> = s
        .table
        .iter()
        .map(|e| if e.coded { png_name(&e.name, &mut used) } else { e.name.clone() })
        .collect();
    let level = s.level;
    let shards = s.shards.len();
    let files = AtomicUsize::new(0);
    let bytes_out = AtomicU64::new(0);
    decode_sections(s, job, "解压中", |i, _e, item| {
        let name = out_names[i].clone();
        let bytes = match item {
            Item::File(b) => b,
            Item::Image(img,profile) => colour::png(&img,profile)?,
        };
        let path = safe_join(out_dir, &name)?;
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|err| format!("创建目录失败：{err}"))?;
        }
        fs::write(&path, &bytes).map_err(|err| format!("写出 {name} 失败：{err}"))?;
        files.fetch_add(1, Ordering::Relaxed);
        bytes_out.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(())
    })?;
    let elapsed = start.elapsed();
    let (files, bytes_out) = (files.load(Ordering::Relaxed), bytes_out.load(Ordering::Relaxed));
    job.log(format!(
        "解压完成：{files} 个文件，{}，{shards} 条码流，用时 {:.1}s",
        human(bytes_out),
        elapsed.as_secs_f64()
    ));
    Ok(Extracted {
        level,
        files,
        bytes: bytes_out,
        elapsed,
    })
}

/// 像素档位输出名：原名为 .png 保持不变，否则把扩展名换成 .png 并避开已占用的名字。
fn png_name(name: &str, used: &mut HashSet<String>) -> String {
    if name.to_ascii_lowercase().ends_with(".png") {
        return name.to_string();
    }
    let stem = match name.rfind('.') {
        Some(i) if !name[i..].contains('/') => &name[..i],
        _ => name,
    };
    let mut cand = format!("{stem}.png");
    let mut n = 1;
    while used.contains(&cand.to_ascii_lowercase()) {
        cand = format!("{stem}_{n}.png");
        n += 1;
    }
    used.insert(cand.to_ascii_lowercase());
    cand
}

/// 读取归档头的档位（界面用于展示）。
pub fn peek_level(input: &Path) -> Result<Level, String> {
    let mut f = fs::File::open(input).map_err(|e| e.to_string())?;
    let mut head = [0u8; 6];
    f.read_exact(&mut head).map_err(|_| "不是 MILC 归档文件")?;
    if &head[..5] != MAGIC && &head[..5] != b"MILC1" && &head[..5] != stream::MAGIC3 {
        return Err("不是 MILC 归档文件".into());
    }
    Level::from_code(head[5])
}

/// 字节数的可读形式。
pub fn human(n: u64) -> String {
    let f = n as f64;
    if f >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GB", f / 1024.0 / 1024.0 / 1024.0)
    } else if f >= 1024.0 * 1024.0 {
        format!("{:.2} MB", f / 1024.0 / 1024.0)
    } else if f >= 1024.0 {
        format!("{:.1} KB", f / 1024.0)
    } else {
        format!("{n} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_compares_the_entire_side_and_keeps_raw_fallback_threshold() {
        let side = |s, t, saved| PngSide {
            structure: vec![0; s], tokens: vec![0; t], stats: SplitStats::default(), saved,
        };
        for candidate in [side(29, 1, 20), side(31, 1, 0)] {
            let selected = side(10, 20, 4).choose(candidate);
            assert_eq!((selected.structure.len(), selected.saved), (10, 4));
        }
        let best = side(10, 20, 4).choose(side(15, 4, 2));
        assert_eq!((best.size(), best.size() + best.saved), (19, 34));
    }

    fn texture() -> RgbaImage {
        let mut state = 1u32;
        let mut px = Vec::new();
        for i in 0..67 * 51 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let [_, r, g, b] = state.to_le_bytes();
            px.extend_from_slice(&[r, g, b, (i % 256) as u8]);
        }
        RgbaImage { w: 67, h: 51, px }
    }

    #[test]
    fn lossless_shifts_alpha_and_partial_tiles() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in");
        fs::create_dir(&input).unwrap();
        let image = texture();
        let mut shifted = image.clone();
        for row in shifted.px.chunks_exact_mut(image.w as usize * 4) {
            row.rotate_right(8);
        }
        let mut edited = image.clone();
        edited.px[4 * 109] ^= 0x55;
        for (i, img) in [&image, &shifted, &edited, &image].iter().enumerate() {
            fs::write(input.join(format!("{i}.png")), encode_png(img).unwrap()).unwrap();
        }
        for level in [Level::Pixel, Level::Bytes, Level::Visual] {
            let archive = dir.path().join("a.imgp");
            let job = Job::new();
            let result = compress(&input, &archive, level, true, 1, &job).unwrap();
            assert_eq!(result.coded, 4);
            let out = dir.path().join("out");
            assert_eq!(decompress(&archive, &out, &job).unwrap().files, 4);
            let restored = fs::read(out.join("0.png")).unwrap();
            if level == Level::Bytes {
                assert_eq!(restored, fs::read(input.join("0.png")).unwrap());
            } else {
                let mut expected = image.clone();
                if level == Level::Visual {
                    canonicalize(&mut expected);
                }
                assert_eq!(decode_8bit(&restored, image::ImageFormat::Png).unwrap().px, expected.px);
            }
        }
    }

    #[test]
    fn tiny_lossy_batch_can_keep_exact_rgba_and_its_outer_quality() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("icons");
        fs::create_dir(&input).unwrap();
        let mut image = RgbaImage {
            w: 24,
            h: 24,
            px: (0..24 * 24 * 4).map(|i| (i * 71 + i / 3) as u8).collect(),
        };
        let mut originals = Vec::new();
        for i in 0..20 {
            image.px[0] = i;
            image.px[3] = 0;
            fs::write(input.join(format!("{i}.png")), encode_png(&image).unwrap()).unwrap();
            originals.push(image.px.clone());
        }
        let mut job = Job::new();
        job.speed = Speed::Balanced;
        job.webp_method = crate::job::WebpMethod::Fast;
        let archive = dir.path().join("icons.imgp");
        let level = Level::Lossy(80);
        compress(&input, &archive, level, true, 2, &job).unwrap();
        assert_eq!(peek_level(&archive).unwrap(), level);
        assert!(job.take_logs().iter().any(|line| line.contains("整组无损候选")));
        let dest = dir.path().join("out");
        decompress(&archive, &dest, &job).unwrap();
        for (i, pixels) in originals.into_iter().enumerate() {
            let bytes = fs::read(dest.join(format!("{i}.png"))).unwrap();
            assert_eq!(decode_8bit(&bytes, image::ImageFormat::Png).unwrap().px, pixels);
        }
    }

    #[test]
    fn lossy_budget_covers_archive_and_crc_rejects_changes() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("sample.png");
        let output = dir.path().join("a.imgp");
        let img = texture();
        fs::write(&input, encode_png(&img).unwrap()).unwrap();
        let job = Job::new();
        let result = compress_with_target(&input, &output, Level::Lossy(80), true, 1, Some(25), &job).unwrap();
        assert_eq!(result.coded, 1);
        assert!(result.output_bytes * 100 <= result.input_bytes * 25);
        assert_eq!(peek_level(&output).unwrap(), result.level);
        let bytes = fs::read(&output).unwrap();
        let mut shard = parse_archive(&bytes).unwrap().shards[0].to_vec();
        let decoded = lossy::next(&mut shard.as_slice(), img.w, img.h).unwrap();
        assert!(decoded.px.chunks_exact(4).zip(img.px.chunks_exact(4)).all(|(a, b)| a[3] == b[3]));
        shard[8] ^= 1;
        assert!(lossy::next(&mut shard.as_slice(), img.w, img.h).is_err());
    }

    #[test]
    fn cancelled_or_unattainable_output_keeps_existing_archive() {
        let dir = tempfile::tempdir().unwrap();
        let archive = dir.path().join("existing.imgp");
        let input = dir.path().join("data.bin");
        fs::write(&input, b"tiny").unwrap();
        fs::write(&archive, b"keep").unwrap();
        let job = Job::new();
        for (level, target) in [(Level::Lossy(80), Some(1)), (Level::Lossy(101), None), (Level::Pixel, Some(10))] {
            assert!(compress_with_target(&input, &archive, level, true, 1, target, &job).is_err());
            assert_eq!(fs::read(&archive).unwrap(), b"keep");
        }
        job.cancel();
        assert!(compress(&input, &archive, Level::Bytes, true, 1, &job).is_err());
        assert_eq!(fs::read(&archive).unwrap(), b"keep");
        let summary = compress(dir.path(), &archive, Level::Bytes, true, 2, &Job::new()).unwrap();
        assert_eq!((summary.coded, summary.raw), (0, 1));
    }

    #[test]
    fn similar_templates_are_adjacent_even_with_duplicate_signatures() {
        let features = [[1; GRID * GRID * 3], [200; GRID * GRID * 3], [1; GRID * GRID * 3]];
        let mut indices = nearest_order(&features, &Job::new()).unwrap();
        assert!(indices.windows(2).any(|pair| features[pair[0]] == features[pair[1]]));
        indices.sort_unstable();
        assert_eq!(indices, [0, 1, 2]);
    }

    #[test]
    fn small_lossless_batch_can_choose_a_complete_single_shard_archive() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in");
        fs::create_dir(&input).unwrap();
        let bytes = encode_png(&texture()).unwrap();
        for name in ["a.png", "b.png", "c.png"] {
            fs::write(input.join(name), &bytes).unwrap();
        }
        let job = Job::new();
        let one = dir.path().join("single.imgp");
        let automatic = dir.path().join("auto.imgp");
        compress(&input, &one, Level::Bytes, true, 1, &job).unwrap();
        let result = compress(&input, &automatic, Level::Bytes, true, 3, &job).unwrap();
        assert_eq!(result.shards, 1);
        assert_eq!(fs::read(one).unwrap(), fs::read(automatic).unwrap());
    }

    #[test]
    fn small_batch_can_move_a_late_scale_anchor_to_the_front() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in");
        fs::create_dir(&input).unwrap();
        let src = texture();
        for (name, scale) in [("a.png", 2), ("b.png", 3), ("z.png", 1)] {
            let mut image = RgbaImage {
                w: src.w * scale,
                h: src.h * scale,
                px: Vec::new(),
            };
            for y in 0..image.h {
                for x in 0..image.w {
                    let start = 4 * ((y / scale) * src.w + x / scale) as usize;
                    image.px.extend_from_slice(&src.px[start..start + 4]);
                }
            }
            fs::write(input.join(name), encode_png(&image).unwrap()).unwrap();
        }
        let job = Job::new();
        let path = dir.path().join("ordered.imgp");
        compress(&input, &path, Level::Bytes, true, 1, &job).unwrap();
        let data = fs::read(&path).unwrap();
        let table = parse_archive(&data).unwrap().table;
        assert_eq!(table[0].name, "z.png");
    }
}
