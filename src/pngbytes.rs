//! PNG 文件字节级重建：把 PNG 拆成“像素 + 结构信息 + deflate 选择序列”，并能逐字节还原。
//! 压缩流优先用经典 zlib 参数重压（允许少量差异字节补丁），其次对 deflate token 选择建模，最后原样存 zlib 流。

pub(crate) mod planes;
mod decisions;
mod token_model;
mod replay;
pub(crate) use replay::Trial as ReplayTrial;
pub(crate) use token_model::PREFIX as TOKEN_PREFIX;
#[cfg(test)]
mod boundaries;
use crate::ac::{Coder, Dec, Enc};
use crate::RgbaImage;
use std::os::raw::{c_char, c_int, c_uint, c_ulong, c_void};

// ---------------- 通用：CRC32 / Adler32 ----------------
fn chunk_crc(kind: &[u8; 4], body: &[u8]) -> u32 {
    let mut hash = crc32fast::Hasher::new();
    hash.update(kind);
    hash.update(body);
    hash.finalize()
}

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in d.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

// ---------------- 经典 zlib 1.3.1 重压 ----------------
#[repr(C)]
// 布局与 zlib.h 的 z_stream 一致：uLong 在 Windows 为 32 位、在 macOS/Linux 为 64 位，因此用 c_ulong。
struct ZStream {
    next_in: *const u8,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: usize,
    zfree: usize,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

// 符号由 build.rs 编译的静态库 zclassic 提供。
extern "C" {
    fn deflateInit2_(s: *mut ZStream, level: c_int, method: c_int, wbits: c_int, mem: c_int, strat: c_int, ver: *const c_char, size: c_int) -> c_int;
    fn deflate(s: *mut ZStream, flush: c_int) -> c_int;
    fn deflateEnd(s: *mut ZStream) -> c_int;
    fn milc_far_init2(s: *mut ZStream, level: c_int, method: c_int, wbits: c_int, mem: c_int, strat: c_int, ver: *const c_char, size: c_int) -> c_int;
    fn milc_far_deflate(s: *mut ZStream, flush: c_int) -> c_int;
    fn milc_far_end(s: *mut ZStream) -> c_int;
}

/// 压缩流中的刷新点：(未压缩偏移, zlib flush 模式)。
/// 例如 Adobe ImageReady 在每个 Adam7 隔行扫描 pass 结束处调用 Z_PARTIAL_FLUSH，流中会出现空的固定哈夫曼块。
type Flushes = Vec<(u32, u8)>;

/// 从解析出的块序列推断刷新点：空固定块 → Z_PARTIAL_FLUSH(1)，空存储块 → Z_SYNC_FLUSH(2)。
fn find_flushes(blocks: &[Block]) -> Flushes {
    let mut out = Vec::new();
    let mut pos = 0usize;
    for (i, b) in blocks.iter().enumerate() {
        for t in &b.toks {
            pos += match t { Tok::Lit => 1, Tok::Match(l, _) => *l as usize };
        }
        pos += b.stored_len;
        let empty = b.toks.is_empty() && b.stored_len == 0 && i + 1 < blocks.len();
        if empty && (b.btype == 1 || b.btype == 0) {
            out.push((pos as u32, if b.btype == 1 { 1 } else { 2 }));
        }
    }
    out
}

// Keep identical zlib flush points for replay and for early rejection of costly trials.
fn zlib_chunks(data: &[u8], prm: [u8; 4], flushes: &[(u32, u8)], mut consume: impl FnMut(&[u8]) -> bool) -> Option<()> {
    let segments = flushes.iter().map(|&(o, m)| (o as usize, m as c_int));
    zlib_segments(data, prm, segments, |part, _| consume(part))
}

// Report the end of each input segment, independently of output buffer fills.
// An empty final callback can close a segment whose output exactly filled buf.
fn zlib_segments(
    data: &[u8],
    prm: [u8; 4],
    segments: impl Iterator<Item = (usize, c_int)>,
    mut consume: impl FnMut(&[u8], bool) -> bool,
) -> Option<()> {
    if data.len() > c_uint::MAX as usize { return None; }
    let [level, mem, strat, wbits] = prm;
    let mut s = ZStream {
        next_in: data.as_ptr(), avail_in: data.len() as c_uint, total_in: 0, next_out: std::ptr::null_mut(), avail_out: 0, total_out: 0,
        msg: std::ptr::null(), state: std::ptr::null_mut(), zalloc: 0, zfree: 0, opaque: std::ptr::null_mut(), data_type: 0, adler: 0, reserved: 0,
    };
    let ver = b"1.3.1\0";
    let far = strat == replay::FAR;
    if far && (!(4..=9).contains(&level) || !(13..=15).contains(&wbits)) { return None; }
    let init = if far { milc_far_init2 } else { deflateInit2_ };
    let run = if far { milc_far_deflate } else { deflate };
    let end_stream = if far { milc_far_end } else { deflateEnd };
    let strat = if far { 0 } else { strat };
    let rc = unsafe { init(&mut s, level as c_int, 8, wbits as c_int, mem as c_int, strat as c_int, ver.as_ptr() as *const c_char, std::mem::size_of::<ZStream>() as c_int) };
    if rc != 0 {
        return None;
    }
    let mut buf = [0u8; 16384];
    let mut fed = 0usize;
    let segments = segments.chain(std::iter::once((data.len(), 4))); // 4 = Z_FINISH
    let mut result = Some(());
    'seg: for (end, mode) in segments {
        if end < fed || end > data.len() {
            result = None;
            break;
        }
        s.next_in = data[fed..].as_ptr();
        s.avail_in = (end - fed) as c_uint;
        fed = end;
        loop {
            s.next_out = buf.as_mut_ptr();
            s.avail_out = buf.len() as c_uint;
            let rc = unsafe { run(&mut s, mode) };
            let produced = buf.len() - s.avail_out as usize;
            let complete = rc == 1 || (mode != 4 && s.avail_out != 0);
            if !consume(&buf[..produced], complete) {
                result = None;
                break 'seg;
            }
            if rc == 1 {
                break; // Z_STREAM_END
            }
            if (rc != 0 && rc != -5) || (mode == 4 && produced == 0) {
                result = None;
                break 'seg;
            }
            // 非结束刷新：输出缓冲区未写满说明本段已全部输出
            if mode != 4 && s.avail_out != 0 {
                break;
            }
        }
    }
    unsafe { end_stream(&mut s) };
    result
}

fn zlib_run(data: &[u8], prm: [u8; 4], flushes: &[(u32, u8)], target: Option<&[u8]>) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    zlib_chunks(data, prm, flushes, |part| {
        if target.is_some_and(|t| t.get(out.len()..out.len() + part.len()) != Some(part)) {
            return false;
        }
        out.extend_from_slice(part);
        true
    })?;
    if target.is_some_and(|t| out.len() != t.len()) { return None; }
    Some(out)
}

const ZDIFF_LIMIT: usize = 1024;

/// 用参数 prm 重压后与原流 z 比较，返回差异字节 (位置, 原值) 与生成流的长度；差异数超过 limit 返回 None。
fn zlib_diffs(data: &[u8], prm: [u8; 4], flushes: &[(u32, u8)], z: &[u8], limit: usize) -> Option<(Vec<(u32, u8)>, usize)> {
    let mut generated = 0usize;
    let mut diffs = Vec::new();
    zlib_chunks(data, prm, flushes, |part| {
        let start = generated;
        generated += part.len();
        if start >= z.len() { return true; }
        let expected = &z[start..generated.min(z.len())];
        if expected != &part[..expected.len()] {
            for (i, (&a, &b)) in expected.iter().zip(part).enumerate() {
                if a != b {
                    if diffs.len() == limit { return false; }
                    diffs.push(((start + i) as u32, a));
                }
            }
        }
        true
    })?;
    if z.len().saturating_sub(generated) > limit - diffs.len() { return None; }
    for i in generated..z.len() { diffs.push((i as u32, z[i])); }
    Some((diffs, generated))
}

/// 搜索代价最小的经典 zlib 参数（允许少量字节差异用补丁记录）。已命中过的参数优先，代价很小时直接采用。
fn zlib_search(data: &[u8], z: &[u8], flushes: &[(u32, u8)], cache: &mut Vec<[u8; 4]>) -> Option<([u8; 4], Vec<(u32, u8)>, bool)> {
    if z.len() < 2 {
        return None;
    }
    let wbits = (z[0] >> 4) + 8;
    let mut best: Option<([u8; 4], Vec<(u32, u8)>)> = None;
    // 用补丁字节数与生成流的多余长度估算不同参数的代价。
    let cost = |d: &[(u32, u8)], gen: usize| d.len() as i64 * 5 + (gen as i64 - z.len() as i64).max(0);
    let mut best_cost = i64::MAX;
    let try_param = |p: [u8; 4], limit: usize, best: &mut Option<([u8; 4], Vec<(u32, u8)>)>, best_cost: &mut i64| -> bool {
        match zlib_diffs(data, p, flushes, z, limit) {
            Some((d, gen)) => {
                let c = cost(&d, gen);
                if c < *best_cost {
                    *best_cost = c;
                    *best = Some((p, d));
                }
                c <= 8
            }
            None => false,
        }
    };
    let mut done = false;
    for &p in cache.iter() {
        if p[3] == wbits && try_param(p, ZDIFF_LIMIT, &mut best, &mut best_cost) {
            done = true;
            break;
        }
    }
    // 按 FLEVEL 选层级无差异时再试其余层级；ImageReady 等工具常用 Z_BEST_COMPRESSION
    let levels: &[u8] = match z[1] >> 6 { 0 => &[1, 0], 1 => &[2, 3, 4, 5], 2 => &[6], _ => &[7, 8, 9] };
    if !done {
        'search: for &level in levels {
            let defaults = [8, 9, 7, 6, 5, 4, 3, 2, 1].into_iter().map(|mem| (mem, 0));
            // 附加测试常见的 filtered、fixed、Huffman-only 和 RLE 策略。
            for (mem, strategy) in defaults.chain([(8, 1), (9, 1), (8, 4), (8, 2), (8, 3)]) {
                let p = [level, mem, strategy, wbits];
                if cache.contains(&p) { continue; }
                // Five bytes per difference. A tie cannot replace an earlier candidate.
                let limit = ((best_cost - 1) / 5).min(ZDIFF_LIMIT as i64) as usize;
                if try_param(p, limit, &mut best, &mut best_cost) {
                    break 'search;
                }
            }
        }
    }
    if let Some((p, _)) = &best {
        cache.retain(|c| c != p);
        cache.insert(0, *p);
    }
    best.map(|(p, diffs)| (p, diffs, best_cost == 0))
}

#[inline]
fn cbit<C: Coder>(c: &mut C, m: &mut [u16], idx: usize, bit: u32) -> u32 {
    let p = (m[idx] as u32).clamp(64, 65472);
    let b = c.code(bit, p);
    if b == 1 { m[idx] += (65535 - m[idx]) >> 4 } else { m[idx] -= m[idx] >> 4 }
    b
}

/// 二叉树方式编码 nbits 位整数，m 需至少 base + 2^nbits 项。
fn cint<C: Coder>(c: &mut C, m: &mut [u16], base: usize, nbits: u32, v: u32) -> u32 {
    let mut node = 1usize;
    for b in (0..nbits).rev() {
        let bit = cbit(c, m, base + node, (v >> b) & 1);
        node = node * 2 + bit as usize;
    }
    (node - (1 << nbits)) as u32
}

// ---------------- deflate 常量表 ----------------
const LBASE: [u32; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u32; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CLORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

fn len_code(len: u32) -> usize {
    (0..29).rev().find(|&k| LBASE[k] <= len).unwrap()
}

fn dist_code(d: u32) -> usize {
    (0..30).rev().find(|&k| DBASE[k] <= d).unwrap()
}

struct BR<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> BR<'a> {
    fn bit(&mut self) -> Result<u32, ()> {
        let byte = *self.d.get(self.pos >> 3).ok_or(())?;
        let b = ((byte >> (self.pos & 7)) & 1) as u32;
        self.pos += 1;
        Ok(b)
    }
    fn bits(&mut self, n: u32) -> Result<u32, ()> {
        let mut v = 0;
        for k in 0..n {
            v |= self.bit()? << k;
        }
        Ok(v)
    }
}

struct Huff {
    count: [i32; 16],
    symbol: Vec<i32>,
}

fn build_huff(lens: &[u8]) -> Huff {
    let mut count = [0i32; 16];
    for &l in lens {
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut offs = [0i32; 16];
    for l in 1..16 {
        offs[l] = offs[l - 1] + count[l - 1];
    }
    let mut symbol = vec![0i32; lens.len()];
    for (s, &l) in lens.iter().enumerate() {
        if l != 0 {
            symbol[offs[l as usize] as usize] = s as i32;
            offs[l as usize] += 1;
        }
    }
    Huff { count, symbol }
}

fn hdecode(br: &mut BR, h: &Huff) -> Result<i32, ()> {
    let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
    for len in 1..16 {
        code |= br.bit()? as i32;
        let count = h.count[len];
        if code - count < first {
            return Ok(h.symbol[(index + (code - first)) as usize]);
        }
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    Err(())
}

fn canon_codes(lens: &[u8]) -> Vec<u32> {
    let mut bl = [0u32; 16];
    for &l in lens {
        bl[l as usize] += 1;
    }
    bl[0] = 0;
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for b in 1..16 {
        code = (code + bl[b - 1]) << 1;
        next[b] = code;
    }
    lens.iter().map(|&l| if l == 0 { 0 } else { let c = next[l as usize]; next[l as usize] += 1; c }).collect()
}

fn fixed_lens() -> (Vec<u8>, Vec<u8>) {
    let mut l = vec![0u8; 288];
    for (s, x) in l.iter_mut().enumerate() {
        *x = if s < 144 { 8 } else if s < 256 { 9 } else if s < 280 { 7 } else { 8 };
    }
    (l, vec![5u8; 30])
}

/// 解析动态块头，返回 (字面量/长度码长, 距离码长)。
fn parse_dyn_header(br: &mut BR) -> Result<(Vec<u8>, Vec<u8>), ()> {
    let nlen = br.bits(5)? as usize + 257;
    let ndist = br.bits(5)? as usize + 1;
    let ncode = br.bits(4)? as usize + 4;
    let mut cl = [0u8; 19];
    for &o in CLORDER.iter().take(ncode) {
        cl[o] = br.bits(3)? as u8;
    }
    let ch = build_huff(&cl);
    let mut lens = vec![0u8; nlen + ndist];
    let mut i = 0;
    while i < nlen + ndist {
        let sym = hdecode(br, &ch)?;
        if sym < 16 {
            lens[i] = sym as u8;
            i += 1;
        } else {
            let (val, rep) = match sym {
                16 => {
                    if i == 0 { return Err(()); }
                    (lens[i - 1], 3 + br.bits(2)?)
                }
                17 => (0, 3 + br.bits(3)?),
                _ => (0, 11 + br.bits(7)?),
            };
            for _ in 0..rep {
                if i >= lens.len() { return Err(()); }
                lens[i] = val;
                i += 1;
            }
        }
    }
    Ok((lens[..nlen].to_vec(), lens[nlen..].to_vec()))
}

#[derive(Clone, Copy)]
enum Tok {
    Lit,
    Match(u32, u32),
}

struct Block {
    bfinal: u32,
    btype: u32,
    hdr_bits: Vec<u8>, // 动态块：BTYPE 之后到码长结束的原始比特（每元素 1 比特）
    toks: Vec<Tok>,
    stored_pad: u32,
    stored_padn: u32,
    stored_lenfield: u32,
    stored_len: usize,
}

struct Inflated<'a> {
    blocks: Vec<Block>,
    data: Vec<u8>,
    end_padn: u32,
    end_pad: u32,
    tail: &'a [u8], // deflate 结束后剩余字节（含 adler）
}

fn inflate(z: &[u8], limit: usize) -> Result<Inflated<'_>, ()> {
    let mut br = BR { d: z, pos: 0 };
    let mut data = Vec::new();
    let mut blocks = Vec::new();
    loop {
        let bfinal = br.bit()?;
        let btype = br.bits(2)?;
        let mut blk = Block { bfinal, btype, hdr_bits: Vec::new(), toks: Vec::new(), stored_pad: 0, stored_padn: 0, stored_lenfield: 0, stored_len: 0 };
        match btype {
            0 => {
                let padn = ((8 - (br.pos & 7)) & 7) as u32;
                blk.stored_padn = padn;
                blk.stored_pad = br.bits(padn)?;
                let lf = br.bits(32)?;
                let len = (lf & 0xffff) as usize;
                blk.stored_lenfield = lf;
                blk.stored_len = len;
                if len > limit - data.len() { return Err(()); }
                let start = br.pos >> 3;
                data.extend_from_slice(z.get(start..start + len).ok_or(())?);
                br.pos += len * 8;
            }
            1 | 2 => {
                let (ll, dl) = if btype == 1 {
                    fixed_lens()
                } else {
                    let start = br.pos;
                    let r = parse_dyn_header(&mut br)?;
                    blk.hdr_bits = (start..br.pos).map(|p| (z[p >> 3] >> (p & 7)) & 1).collect();
                    r
                };
                let lh = build_huff(&ll);
                let dh = build_huff(&dl);
                loop {
                    let sym = hdecode(&mut br, &lh)?;
                    if sym < 256 {
                        if data.len() == limit { return Err(()); }
                        data.push(sym as u8);
                        blk.toks.push(Tok::Lit);
                    } else if sym == 256 {
                        break;
                    } else {
                        let k = (sym - 257) as usize;
                        if k >= 29 { return Err(()); }
                        let len = LBASE[k] + br.bits(LEXT[k])?;
                        if len_code(len) != k { return Err(()); } // 非标准长度码（如 284+31）
                        let dk = hdecode(&mut br, &dh)? as usize;
                        if dk >= 30 { return Err(()); }
                        let dist = DBASE[dk] + br.bits(DEXT[dk])?;
                        if dist as usize > data.len() || len as usize > limit - data.len() { return Err(()); }
                        let start = data.len() - dist as usize;
                        for t in 0..len as usize {
                            let b = data[start + t];
                            data.push(b);
                        }
                        blk.toks.push(Tok::Match(len, dist));
                    }
                }
            }
            _ => return Err(()),
        }
        blocks.push(blk);
        if bfinal == 1 {
            break;
        }
    }
    let end_padn = ((8 - (br.pos & 7)) & 7) as u32;
    let end_pad = br.bits(end_padn)?;
    let tail = &z[br.pos >> 3..];
    Ok(Inflated { blocks, data, end_padn, end_pad, tail })
}

struct BW {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BW {
    fn put(&mut self, v: u32, nbits: u32) {
        self.acc |= (v as u64) << self.n;
        self.n += nbits;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    fn put_code(&mut self, code: u32, len: u32) {
        let mut r = 0u32;
        for k in 0..len {
            r |= ((code >> k) & 1) << (len - 1 - k);
        }
        self.put(r, len);
    }
    fn bitpos(&self) -> u32 {
        self.n
    }
}

/// 根据块信息、token 与数据重建 deflate 字节（不含 tail）。
fn deflate_rebuild(blocks: &[Block], data: &[u8], end_pad: u32) -> Result<Vec<u8>, ()> {
    let mut bw = BW { out: Vec::new(), acc: 0, n: 0 };
    let mut pos = 0usize;
    for blk in blocks {
        bw.put(blk.bfinal, 1);
        bw.put(blk.btype, 2);
        match blk.btype {
            0 => {
                let padn = (8 - bw.bitpos()) & 7;
                if padn != blk.stored_padn { return Err(()); }
                bw.put(blk.stored_pad, padn);
                bw.put(blk.stored_lenfield, 32);
                for &b in &data[pos..pos + blk.stored_len] {
                    bw.put(b as u32, 8);
                }
                pos += blk.stored_len;
            }
            _ => {
                let (ll, dl) = if blk.btype == 1 {
                    fixed_lens()
                } else {
                    for &b in &blk.hdr_bits {
                        bw.put(b as u32, 1);
                    }
                    let packed = pack_bits(&blk.hdr_bits);
                    parse_dyn_header(&mut BR { d: &packed, pos: 0 })?
                };
                let lc = canon_codes(&ll);
                let dc = canon_codes(&dl);
                for t in &blk.toks {
                    match *t {
                        Tok::Lit => {
                            let s = data[pos] as usize;
                            bw.put_code(lc[s], ll[s] as u32);
                            pos += 1;
                        }
                        Tok::Match(len, dist) => {
                            let k = len_code(len);
                            bw.put_code(lc[257 + k], ll[257 + k] as u32);
                            bw.put(len - LBASE[k], LEXT[k]);
                            let dk = dist_code(dist);
                            bw.put_code(dc[dk], dl[dk] as u32);
                            bw.put(dist - DBASE[dk], DEXT[dk]);
                            pos += len as usize;
                        }
                    }
                }
                bw.put_code(lc[256], ll[256] as u32);
            }
        }
    }
    let padn = (8 - bw.bitpos()) & 7;
    bw.put(end_pad, padn);
    Ok(bw.out)
}

fn pack_bits(bits: &[u8]) -> Vec<u8> {
    let mut v = vec![0u8; bits.len().div_ceil(8) + 1];
    for (i, &b) in bits.iter().enumerate() {
        v[i >> 3] |= b << (i & 7);
    }
    v
}

// ---------------- 匹配选择模型 ----------------
const CHAIN: usize = 128;
const WINDOW: usize = 32768;

#[derive(Clone)]
struct MatchModel {
    head: Vec<i32>,
    links: Vec<(u32, i32)>,
    is_match: Vec<u16>,
    len_eq: Vec<u16>,
    len_val: Vec<u16>,
    found: Vec<u16>,
    rank_unary: Vec<u16>,
    rank_bits: Vec<u16>,
    dist_raw: Vec<u16>,
    parser: Option<token_model::Model>,
}

fn lbucket(l: usize) -> usize {
    match l {
        0..=2 => 0,
        3 => 1,
        4 => 2,
        5..=6 => 3,
        7..=10 => 4,
        11..=32 => 5,
        33..=257 => 6,
        _ => 7,
    }
}

impl MatchModel {
    fn new() -> Self {
        MatchModel {
            head: Vec::new(), links: Vec::new(),
            is_match: vec![32768; 18 * 18 * 2],
            len_eq: vec![32768; 16],
            len_val: vec![32768; 8 * 512],
            found: vec![32768; 8],
            rank_unary: vec![32768; 8 * 17],
            rank_bits: vec![32768; 16 * 16],
            dist_raw: vec![32768; 1 << 16],
            parser: None,
        }
    }

    // Preserve the exact 24-bit prefix key. Only positions in the last 32 KiB
    // can be referenced. Links within a bucket are ordered newest first and
    // retain at most one live position per key. Check distance before ring reuse.
    fn build_prev(&mut self, d: &[u8], four: bool) -> Vec<u16> {
        let count = d.len().saturating_sub(if four { 3 } else { 2 });
        let mut prev = vec![0; d.len()];
        if count == 0 { return prev; }
        if self.head.is_empty() {
            self.head.resize(1 << 16, -1);
            self.links.resize(WINDOW, (0, -1));
        } else {
            self.head.fill(-1);
        }
        for i in 0..count {
            let key = prefix_key(d, i, four);
            // Multiplication by an odd constant permutes the low 24 bits.
            let slot = ((key.wrapping_mul(0x9e37_79b1) >> 8) & 65535) as usize;
            let root = &mut self.head[slot];
            let mut link = *root;
            let mut parent: Option<usize> = None;
            while link >= 0 && i - link as usize <= WINDOW {
                let j = link as usize % WINDOW;
                let (tag, next) = self.links[j];
                if tag == key {
                    prev[i] = (i - link as usize) as u16;
                    // Move the new occurrence to the front and unlink the old one.
                    match parent {
                        Some(p) => self.links[p].1 = next,
                        None => *root = next,
                    }
                    break;
                }
                parent = Some(j);
                link = next;
            }
            self.links[i % WINDOW] = (key, *root);
            *root = i as i32;
        }
        prev
    }
}

#[inline]
fn prefix_key(d: &[u8], i: usize, four: bool) -> u32 {
    if four {
        u32::from_le_bytes(d[i..i + 4].try_into().unwrap()).wrapping_mul(0x9e37_79b1) >> 8
    } else {
        u32::from_be_bytes([0, d[i], d[i + 1], d[i + 2]])
    }
}

// Both encoding alternatives have the same search window, prefix key and token.
// Compute their match lengths and distance ranks once, independently of probabilities.
fn chain(prev: &[u16], i: usize) -> impl Iterator<Item = usize> + '_ {
    let mut j = i;
    std::iter::from_fn(move || {
        let distance = prev[j] as usize;
        if distance == 0 { return None; }
        j -= distance;
        (i - j <= WINDOW).then_some(j)
    }).take(CHAIN)
}

fn maxlen(d: &[u8], prev: &[u16], i: usize) -> usize {
    let cap = (d.len() - i).min(258);
    if cap < 3 { return 0; }
    let mut best = 0;
    for j in chain(prev, i) {
        if d[j + best] != d[i + best] { continue; }
        let mut l = 0;
        while l < cap && d[j + l] == d[i + l] { l += 1; }
        best = best.max(l);
        if best == cap { break; }
    }
    best
}

fn matches_at<'a>(d: &'a [u8], prev: &'a [u16], i: usize, len: usize) -> impl Iterator<Item = usize> + 'a {
    let target = &d[i..i + len];
    chain(prev, i).filter(move |&j| &d[j..j + len] == target)
}

#[derive(Clone, Copy)]
struct TokenSearch {
    lengths: [usize; 2],
    rank: u32,
}
impl TokenSearch {
    fn new(d: &[u8], prev: &[u16], i: usize, token: Option<Tok>, mode: u8) -> Self {
        let mut result = Self { lengths: [0; 2], rank: u32::MAX };
        if mode != 0 && prev[i] == 0 { return result; }
        result.lengths = [maxlen(d, prev, i), maxlen(d, prev, i + 1)];
        if let Some(Tok::Match(len, dist)) = token {
            if let Some(rank) = matches_at(d, prev, i, len as usize).position(|j| i - j == dist as usize) {
                result.rank = rank as u32;
            }
        }
        result
    }
}

fn code_token<C: Coder>(
    c: &mut C, m: &mut MatchModel, d: &[u8], prev: &[u16], i: usize,
    prev_match: usize, enc_tok: Option<Tok>, mode: u8,
) -> Tok {
    let search = TokenSearch::new(d, prev, i, enc_tok, mode);
    if let Some(model) = &mut m.parser {
        return model.code(c, d, prev, i, prev_match, enc_tok, search);
    }
    code_choice(c, m, d, prev, i, prev_match, enc_tok, mode, search)
}

fn code_choice<C: Coder>(
    c: &mut C, m: &mut MatchModel, d: &[u8], prev: &[u16], i: usize,
    prev_match: usize, enc_tok: Option<Tok>, mode: u8, search: TokenSearch,
) -> Tok {
    if mode != 0 && prev[i] == 0 {
        return Tok::Lit;
    }
    let [ml0, ml1] = search.lengths;
    let ctx = match mode {
        0 => (lbucket(ml0) * 8 + lbucket(ml1)) * 2 + prev_match,
        3 => {
            let distance = prev[i] as usize;
            let distance_class = (distance.ilog2() as usize / 4).min(3);
            let lookahead = if ml1 > ml0 { 3 } else if ml1 == ml0 { 2 } else if ml1 >= 6 { 1 } else { 0 };
            ((ml0.min(17) * 4 + lookahead) * 2 + prev_match) * 4 + distance_class
        }
        4 => (ml0.min(17) * 18 + ml1.min(17)) * 2 + prev_match,
        // Lazy parsing: predict a literal when delaying one byte buys a longer match.
        // Share confidence across similar lengths, keeping far short matches separate.
        5 | 6 => {
            let distance = prev[i] as usize;
            let short = if ml0 <= 3 { 0 } else if ml0 <= 5 { 1 } else if ml0 <= 8 { 2 } else { 3 };
            let gain = if ml1 > ml0 + 1 { 3 } else if ml1 > ml0 { 2 } else if ml1 == ml0 { 1 } else { 0 };
            ((short * 4 + gain) * 2 + prev_match) * 2 + usize::from(distance > 4096)
        }
        _ => panic!("未知的匹配编码模式"),
    };
    let is_m = match enc_tok { Some(Tok::Match(..)) => 1, _ => 0 };
    let guess = u32::from(mode >= 5 && ml0 >= 3 && ml1 <= ml0 && (ml0 > 3 || prev[i] as usize <= 4096));
    if cbit(c, &mut m.is_match, ctx, is_m ^ guess) == guess {
        return Tok::Lit;
    }
    let (elen, edist) = match enc_tok { Some(Tok::Match(l, d)) => (l, d), _ => (0, 0) };
    let b0 = lbucket(ml0);
    let len = if cbit(c, &mut m.len_eq, b0 * 2 + prev_match, (elen as usize == ml0) as u32) == 1 {
        ml0 as u32
    } else {
        cint(c, &mut m.len_val, b0 * 512, 8, elen.wrapping_sub(3) & 255) + 3
    };
    // 在候选链中按 L>=len 计数，找实际距离的名次
    let lb = lbucket(len as usize);
    let rank_enc = search.rank;
    let found = cbit(c, &mut m.found, lb, (rank_enc != u32::MAX) as u32);
    let dist = if found == 1 {
        // Elias-gamma 编码 rank
        let v = rank_enc.wrapping_add(1);
        let nb_enc = if enc_tok.is_some() { 31 - v.leading_zeros() } else { 0 };
        let mut nb = 0u32;
        while nb < 16 && cbit(c, &mut m.rank_unary, lb * 17 + nb as usize, (nb < nb_enc) as u32) == 1 {
            nb += 1;
        }
        let mut val = 1u32;
        for b in (0..nb).rev() {
            let bit = cbit(c, &mut m.rank_bits, (nb as usize) * 16 + b as usize, (v >> b) & 1);
            val = val * 2 + bit;
        }
        if enc_tok.is_some() {
            edist
        } else {
            let rank = (val - 1) as usize;
            assert!(rank < CHAIN && len as usize <= d.len() - i, "PNG 匹配索引越界");
            let j = matches_at(d, prev, i, len as usize).nth(rank).expect("PNG 匹配索引越界");
            (i - j) as u32
        }
    } else {
        cint(c, &mut m.dist_raw, 0, 15, edist.wrapping_sub(1) & 0x7fff) + 1
    };
    Tok::Match(len, dist)
}

// ---------------- PNG 滤波与像素 ----------------
const ADAM7: [(usize, usize, usize, usize); 7] = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

fn passes(w: usize, h: usize, interlace: u8) -> Vec<(usize, usize, usize, usize, usize, usize)> {
    // (x0, y0, dx, dy, pw, ph)
    if interlace == 0 {
        return vec![(0, 0, 1, 1, w, h)];
    }
    ADAM7.iter().filter_map(|&(x0, y0, dx, dy)| {
        let pw = if x0 >= w { 0 } else { (w - x0).div_ceil(dx) };
        let ph = if y0 >= h { 0 } else { (h - y0).div_ceil(dy) };
        if pw == 0 || ph == 0 { None } else { Some((x0, y0, dx, dy, pw, ph)) }
    }).collect()
}

#[inline]
fn paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

/// 反滤波：返回 RGBA 像素与每行滤波类型。
fn unfilter(raw: &[u8], w: usize, h: usize, bpp: usize, interlace: u8) -> Result<(Vec<u8>, Vec<u8>), ()> {
    let mut rgba = vec![255u8; w * h * 4];
    let mut ftypes = Vec::new();
    let mut p = 0usize;
    for (x0, y0, dx, dy, pw, ph) in passes(w, h, interlace) {
        let stride = pw * bpp;
        let mut prior = vec![0u8; stride];
        let mut cur = vec![0u8; stride];
        for r in 0..ph {
            let ft = *raw.get(p).ok_or(())?;
            if ft > 4 { return Err(()); }
            ftypes.push(ft);
            let row = raw.get(p + 1..p + 1 + stride).ok_or(())?;
            p += 1 + stride;
            for i in 0..stride {
                let a = if i >= bpp { cur[i - bpp] as i32 } else { 0 };
                let b = prior[i] as i32;
                let c = if i >= bpp { prior[i - bpp] as i32 } else { 0 };
                let pred = match ft { 0 => 0, 1 => a, 2 => b, 3 => (a + b) >> 1, _ => paeth(a, b, c) };
                cur[i] = (row[i] as i32 + pred) as u8;
            }
            let y = y0 + r * dy;
            for k in 0..pw {
                let x = x0 + k * dx;
                let o = (y * w + x) * 4;
                rgba[o..o + bpp].copy_from_slice(&cur[k * bpp..k * bpp + bpp]);
            }
            std::mem::swap(&mut prior, &mut cur);
        }
    }
    if p != raw.len() { return Err(()); }
    Ok((rgba, ftypes))
}

mod filters;
mod indexed;
mod compact;
pub(crate) const STRUCTURE_LIMIT: usize = 1 << 20;
pub(crate) use compact::Packed;
pub(crate) use compact::enabled as compact_enabled;
pub(crate) use indexed::Order;

fn refilter(rgba: &[u8], ftypes: &[u8], w: usize, h: usize, bpp: usize, interlace: u8) -> Vec<u8> {
    let mut raw = Vec::new();
    let mut fi = 0;
    for (x0, y0, dx, dy, pw, ph) in passes(w, h, interlace) {
        let stride = pw * bpp;
        let mut prior = vec![0u8; stride];
        let mut cur = vec![0u8; stride];
        for r in 0..ph {
            let y = y0 + r * dy;
            for k in 0..pw {
                let o = (y * w + x0 + k * dx) * 4;
                cur[k * bpp..k * bpp + bpp].copy_from_slice(&rgba[o..o + bpp]);
            }
            let ft = ftypes[fi];
            fi += 1;
            raw.push(ft);
            for i in 0..stride {
                let a = if i >= bpp { cur[i - bpp] as i32 } else { 0 };
                let b = prior[i] as i32;
                let c = if i >= bpp { prior[i - bpp] as i32 } else { 0 };
                let pred = match ft { 0 => 0, 1 => a, 2 => b, 3 => (a + b) >> 1, _ => paeth(a, b, c) };
                raw.push((cur[i] as i32 - pred) as u8);
            }
            std::mem::swap(&mut prior, &mut cur);
        }
    }
    raw
}

// ---------------- 结构信息序列化 ----------------
#[derive(Clone)]
struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) { self.0.push(v); }
    fn u32(&mut self, v: u32) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn bytes(&mut self, b: &[u8]) { self.u32(b.len() as u32); self.0.extend_from_slice(b); }
}

struct R<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> R<'a> {
    fn u8(&mut self) -> u8 { self.p += 1; self.d[self.p - 1] }
    fn u32(&mut self) -> u32 { let v = u32::from_le_bytes(self.d[self.p..self.p + 4].try_into().unwrap()); self.p += 4; v }
    fn take(&mut self, n: usize) -> &'a [u8] { self.p += n; &self.d[self.p - n..self.p] }
    fn bytes(&mut self) -> &'a [u8] { let n = self.u32() as usize; self.take(n) }
}

struct Chunk<'a> {
    kind: [u8; 4],
    data: &'a [u8],
    crc: u32,
}

fn parse_png(f: &[u8]) -> Option<(Vec<Chunk<'_>>, &[u8])> {
    if f.len() < 8 || &f[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut p = 8;
    let mut chunks = Vec::new();
    loop {
        if f.len() - p < 12 { return None; }
        let len = u32::from_be_bytes(f[p..p + 4].try_into().unwrap()) as usize;
        if len > f.len() - p - 12 { return None; }
        let mut kind = [0u8; 4];
        kind.copy_from_slice(&f[p + 4..p + 8]);
        let data = &f[p + 8..p + 8 + len];
        let crc = u32::from_be_bytes(f[p + 8 + len..p + 12 + len].try_into().unwrap());
        p += 12 + len;
        let end = &kind == b"IEND";
        chunks.push(Chunk { kind, data, crc });
        if end { break; }
    }
    Some((chunks, &f[p..]))
}

/// 单张 PNG 允许的最大像素数（超过则按原文件存储，避免内存暴涨）。
const MAX_PIXELS: usize = 1 << 27;

// Bound inflation before decoding a single token, including packed rows and empty Adam7 passes.
fn scan_size(header: &[u8]) -> Option<usize> {
    if header.len() != 13 || header[12] > 1 { return None; }
    let w = u32::from_be_bytes(header[..4].try_into().ok()?) as usize;
    let h = u32::from_be_bytes(header[4..8].try_into().ok()?) as usize;
    if w == 0 || h == 0 || w.checked_mul(h)? > MAX_PIXELS { return None; }
    let channels = match header[9] { 0 | 3 => 1, 2 => 3, 4 => 2, 6 => 4, _ => return None };
    let depth = header[8] as usize;
    if !matches!(depth, 1 | 2 | 4 | 8 | 16) { return None; }
    passes(w, h, header[12]).into_iter().try_fold(0usize, |n, (_, _, _, _, pw, ph)| {
        let stride = pw.checked_mul(channels * depth)?.div_ceil(8);
        n.checked_add((stride + 1).checked_mul(ph)?)
    })
}

// Most images have a single IDAT. Only allocate a contiguous copy for split streams.
fn idat<'a>(chunks: &[Chunk<'a>]) -> std::borrow::Cow<'a, [u8]> {
    use std::borrow::Cow;
    let mut parts = chunks.iter().filter(|c| &c.kind == b"IDAT").map(|c| c.data);
    let first = parts.next().unwrap_or_default();
    if let Some(second) = parts.next() {
        let mut bytes = Vec::with_capacity(first.len() + second.len() + parts.clone().map(<[u8]>::len).sum::<usize>());
        bytes.extend_from_slice(first);
        bytes.extend_from_slice(second);
        for part in parts { bytes.extend_from_slice(part); }
        Cow::Owned(bytes)
    } else {
        Cow::Borrowed(first)
    }
}

/// 压缩流的还原方式统计。
#[derive(Default, Clone, Copy, Debug)]
pub struct SplitStats {
    /// 经典 zlib 参数重压（含少量差异补丁）
    pub zlib: usize,
    /// deflate token 选择建模
    pub modeled: usize,
    /// 原样保存 zlib 流
    pub raw_zlib: usize,
}

/// 把单个 PNG 拆分：结构信息写入 st，token 选择写入编码器。
/// 不支持的 PNG（非 8 位 RGB/RGBA、损坏、无法解压）返回 None 且不写任何内容，调用方应原样保存文件。
fn split_one(f: &[u8], base: &mut Splitter, order: Order, replay: Option<&mut ReplayTrial>) -> Option<RgbaImage> {
    let (chunks, trailing) = parse_png(f)?;
    let ihdr = chunks.iter().find(|c| &c.kind == b"IHDR")?;
    let d = ihdr.data;
    let expected = scan_size(d)?;
    let w = u32::from_be_bytes(d[0..4].try_into().unwrap()) as usize;
    let h = u32::from_be_bytes(d[4..8].try_into().unwrap()) as usize;
    let (depth, ctype, interlace) = (d[8], d[9], d[12]);
    let palette = ctype == 3 && matches!(depth, 1 | 2 | 4 | 8) && interlace == 0 && order != Order::Raw;
    let direct = depth == 8 && matches!(ctype, 2 | 6) && interlace <= 1;
    if !(direct || palette) {
        return None;
    }
    let bpp = if ctype == 6 { 4 } else { 3 };
    let z = idat(&chunks);
    let inf = inflate(z.get(2..)?, expected).ok()?;
    let raw = inf.data.as_slice();
    if raw.len() != expected { return None; }
    let (rgba, ftypes) = if palette {
        indexed::unpack(raw, w, h, depth, order)?
    } else {
        unfilter(raw, w, h, bpp, interlace).ok()?
    };
    let compact = if palette { ftypes } else { filters::encode(&rgba, &ftypes, w, h, bpp, interlace) };
    let flushes = find_flushes(&inf.blocks);
    let normal = zlib_search(raw, &z, &flushes, &mut base.zcache);
    // Parse and unfilter once. Both candidates see the same source bytes
    // and the same classic search result, including the parameter cache.
    if let Some(trial) = replay {
        let extra = trial.prepare(base, &inf, &z, &flushes, normal.as_ref());
        if let Some(alt) = &mut trial.alternate {
            record_chunks(alt, &chunks, trailing, &compact);
            record_stream(alt, &inf, &z, &flushes, extra.as_ref().or(normal.as_ref()));
        }
    }
    record_chunks(base, &chunks, trailing, &compact);
    record_stream(base, &inf, &z, &flushes, normal.as_ref());
    Some(RgbaImage { w: w as u32, h: h as u32, px: rgba })
}

fn record_chunks(sp: &mut Splitter, chunks: &[Chunk], trailing: &[u8], compact: &[u8]) {
    let Splitter { st, trials, .. } = sp;
    st.u32(chunks.len() as u32);
    for c in chunks {
        st.0.extend_from_slice(&c.kind);
        if &c.kind == b"IDAT" {
            st.u32(c.data.len() as u32);
        } else {
            if &c.kind == b"PLTE" { trials.palette(st.0.len() + 4, c.data.len()); }
            st.bytes(c.data);
        }
        let ok = chunk_crc(&c.kind, c.data) == c.crc;
        st.u8(ok as u8);
        if !ok { st.u32(c.crc); }
    }
    st.bytes(trailing);
    st.bytes(compact);
}

fn record_stream(sp: &mut Splitter, inf: &Inflated, z: &[u8], flushes: &[(u32,u8)], recipe: Option<&replay::Recipe>) {
    let Splitter { st, enc, mm, stats, trials, .. } = sp;
    let raw = inf.data.as_slice();
    let mut patch = None;
    if let Some(&(prm, ref diffs, exact)) = recipe {
        let start = st.0.len();
        let expensive = trials.predict && diffs.len() >= 12 && raw.len() <= 4 * 1024 * 1024;
        if exact && flushes.is_empty() {
            trials.param(st.0.len(), prm);
        }
        st.u8(2);
        st.0.extend_from_slice(&prm);
        st.u32(flushes.len() as u32);
        for &(o, m) in flushes {
            st.u32(o);
            st.u8(m);
        }
        st.u32(z.len() as u32);
        st.u32(diffs.len() as u32);
        for &(pos, b) in diffs {
            st.u32(pos);
            st.u8(b);
        }
        stats.zlib += 1;
        if !expensive { return; }
        patch = Some(start..st.0.len());
    }
    // 其次：deflate 可精确重建时对选择序列建模
    if deflate_rebuild(&inf.blocks, raw, inf.end_pad).is_ok_and(|bytes| z[2..].starts_with(&bytes)) {
        let mut replacement = W(Vec::new());
        let mut trees = Vec::new();
        let st = if patch.is_some() { &mut replacement } else { stats.modeled += 1; st };
        let x = inf;
        let has_short = x.blocks.iter().any(|block| block.toks.iter().any(|t| matches!(t, Tok::Match(3, _))));
        let mode = if has_short { 3 } else { 4 };
        if patch.is_some() {
            trials.alternative.get_or_insert_with(|| (Enc::new(), MatchModel::new()));
            st.u8(mode + 2);
        } else {
            trials.modeled(st.0.len());
            st.u8(mode);
        }
        st.0.extend_from_slice(&z[..2]);
        st.u32(x.blocks.len() as u32);
        let mut raw_start = 0;
        for b in &x.blocks {
            let record = st.0.len();
            st.u8(b.btype as u8);
            st.u8(b.bfinal as u8);
            match b.btype {
                0 => { st.u8(b.stored_padn as u8); st.u8(b.stored_pad as u8); st.u32(b.stored_lenfield); }
                1 => st.u32(b.toks.len() as u32),
                _ => { st.u32(b.hdr_bits.len() as u32); st.0.extend_from_slice(&pack_bits(&b.hdr_bits)); st.u32(b.toks.len() as u32); }
            }
            if trials.joint && trials.tree_bytes < (2 << 20) && st.0.len() <= (16 << 20) {
                if b.btype == 2 {
                    if let Some(recipe) = decisions::describe(b, &x.data, raw_start) {
                        // Type 3 is private to the joint structure, never emitted to PNG.
                        let mut alt = W(vec![3, b.bfinal as u8]);
                        alt.bytes(&recipe);
                        alt.u32(b.toks.len() as u32);
                        trials.tree_bytes += alt.0.len();
                        if patch.is_some() {
                            trees.push((record..st.0.len(), alt.0));
                        } else {
                            trials.tree(record..st.0.len(), alt.0);
                        }
                    }
                }
                raw_start += b.stored_len + b.toks.iter().map(|t| match t {
                    Tok::Lit => 1,
                    Tok::Match(l, _) => *l as usize,
                }).sum::<usize>();
            }
        }
        st.u8(x.end_padn as u8);
        st.u8(x.end_pad as u8);
        let adler_ok = x.tail.len() >= 4 && u32::from_be_bytes(x.tail[..4].try_into().unwrap()) == adler32(&x.data);
        st.u8(adler_ok as u8);
        let rest = if adler_ok { &x.tail[4..] } else { &x.tail[..] };
        st.bytes(rest);
        let prev = mm.build_prev(&x.data, mode == 4);
        let mut pos = 0usize;
        let mut pm = 0usize;
        for b in &x.blocks {
            if b.btype == 0 {
                pos += b.stored_len;
                continue;
            }
            for t in &b.toks {
                let search = TokenSearch::new(&x.data, &prev, pos, Some(*t), mode);
                if let Some(candidate) = &mut trials.parser {
                    candidate.record(patch.is_some(), &x.data, &prev, pos, pm, *t, search);
                }
                if patch.is_none() {
                    code_choice(enc, mm, &x.data, &prev, pos, pm, Some(*t), mode, search);
                }
                if let Some((alt, model)) = &mut trials.alternative {
                    code_choice(alt, model, &x.data, &prev, pos, pm, Some(*t), mode + 2, search);
                }
                match *t {
                    Tok::Lit => { pos += 1; pm = 0; }
                    Tok::Match(l, _) => { pos += l as usize; pm = 1; }
                }
            }
        }
        if let Some(range) = patch { trials.patch(range, replacement.0, trees); }
    } else if patch.is_none() {
        st.u8(1);
        st.bytes(z);
        stats.raw_zlib += 1;
    }
}

/// 用像素与结构信息还原单个 PNG 文件的原始字节。
fn join_one(r: &mut R, dec: &mut Dec, mm: &mut MatchModel, rgba: &[u8],
    shared: &mut Option<compact::Shared>, previous: &mut Option<[u8; 4]>, joint: u8) -> Vec<u8> {
    let nch = r.u32() as usize;
    let mut chunks: Vec<([u8; 4], Option<Vec<u8>>, usize, Option<u32>)> = Vec::new();
    for _ in 0..nch {
        let mut kind = [0u8; 4];
        kind.copy_from_slice(r.take(4));
        let len = r.u32() as usize;
        let data = match (&kind, shared.as_mut()) {
            (b"IDAT", _) => None,
            (b"PLTE", Some(p)) => Some(p.expand(r, len)),
            (b"PLTE", None) if joint & 2 != 0 && (3..=768).contains(&len) && len % 3 == 0 => {
                let mut v = r.take(len).to_vec();
                decisions::color(&mut v, true);
                Some(v)
            }
            _ => Some(r.take(len).to_vec()),
        };
        let crc = if r.u8() == 1 { None } else { Some(r.u32()) };
        chunks.push((kind, data, len, crc));
    }
    let trailing = r.bytes();
    let ftypes = r.bytes().to_vec();
    let ihdr = chunks.iter().find(|c| &c.0 == b"IHDR").unwrap().1.as_deref().unwrap();
    assert!(scan_size(ihdr).is_some(), "PNG 尺寸或位深无效");
    let w = u32::from_be_bytes(ihdr[0..4].try_into().unwrap()) as usize;
    let h = u32::from_be_bytes(ihdr[4..8].try_into().unwrap()) as usize;
    assert!(matches!((ihdr[9], ihdr[8], ihdr[12]), (2 | 6, 8, 0 | 1) | (3, 1 | 2 | 4 | 8, 0)),
        "PNG 像素格式无效");
    let bpp = if ihdr[9] == 6 { 4 } else { 3 };
    assert_eq!(w.checked_mul(h).and_then(|n| n.checked_mul(4)), Some(rgba.len()), "PNG 尺寸和像素长度不匹配");
    let data = if ihdr[9] == 3 {
        indexed::pack(rgba, &ftypes, w, h, ihdr[8])
    } else {
        let filters = filters::decode(rgba, ftypes, w, h, bpp, ihdr[12]);
        refilter(rgba, &filters, w, h, bpp, ihdr[12])
    };
    let idat_len = chunks.iter().filter(|c| c.1.is_none())
        .try_fold(0usize, |n, c| n.checked_add(c.2)).expect("PNG 数据长度溢出");
    let zmode = r.u8();
    let z: Vec<u8> = if zmode == 1 {
        r.bytes().to_vec()
    } else if zmode == 7 || zmode == 8 {
        if zmode == 8 { *previous = Some(r.take(4).try_into().unwrap()); }
        zlib_run(&data, previous.expect("缺少上次压缩参数"), &[], None).expect("zlib 重压失败")
    } else if zmode == 2 {
        let p = r.take(4);
        let prm = [p[0], p[1], p[2], p[3]];
        let count = r.u32() as usize;
        assert!(count <= (r.d.len() - r.p) / 5, "PNG 刷新记录截断");
        let flushes: Flushes = (0..count).map(|_| (r.u32(), r.u8())).collect();
        let mut z = zlib_run(&data, prm, &flushes, None).expect("zlib 重压失败");
        let size = r.u32() as usize;
        let patches = r.u32() as usize;
        assert!(size == idat_len && size.saturating_sub(z.len()) <= patches
            && patches <= (r.d.len() - r.p) / 5, "PNG 补丁长度无效");
        z.resize(size, 0);
        for _ in 0..patches {
            let pos = r.u32() as usize;
            z[pos] = r.u8();
        }
        z
    } else {
        let mut z = r.take(2).to_vec();
        let nb = r.u32() as usize;
        let mut blocks = Vec::new();
        for _ in 0..nb {
            let btype = r.u8() as u32;
            let bfinal = r.u8() as u32;
            let mut b = Block { bfinal, btype, hdr_bits: Vec::new(), toks: Vec::new(), stored_pad: 0, stored_padn: 0, stored_lenfield: 0, stored_len: 0 };
            let mut recipe = None;
            let ntok = match btype {
                0 => { b.stored_padn = r.u8() as u32; b.stored_pad = r.u8() as u32; b.stored_lenfield = r.u32(); b.stored_len = (b.stored_lenfield & 0xffff) as usize; 0 }
                1 => r.u32() as usize,
                3 if joint & 1 != 0 => {
                    let desc = r.bytes();
                    assert!(desc.len() <= 1400, "PNG 码表记录越界");
                    recipe = Some(desc);
                    b.btype = 2;
                    r.u32() as usize
                }
                2 => {
                    let nbits = r.u32() as usize;
                    assert!(nbits <= 14 + 19 * 3 + 320 * (7 + 7), "PNG 动态码表过长");
                    let packed = r.take(nbits.div_ceil(8) + 1);
                    b.hdr_bits = (0..nbits).map(|p| (packed[p >> 3] >> (p & 7)) & 1).collect();
                    r.u32() as usize
                }
                _ => panic!("PNG 块标记无效"),
            };
            blocks.push((b, ntok, recipe));
        }
        let _end_padn = r.u8();
        let end_pad = r.u8() as u32;
        let adler_ok = r.u8() == 1;
        let rest = r.bytes();
        assert!(matches!(zmode, 0 | 3..=6));
        let prev = mm.build_prev(&data, matches!(zmode, 4 | 6));
        let mut pos = 0usize;
        let mut pm = 0usize;
        for (b, ntok, recipe) in blocks.iter_mut() {
            let start = pos;
            if b.btype == 0 {
                assert!(b.stored_len <= data.len() - pos, "PNG 数据块越界");
                pos += b.stored_len;
                continue;
            }
            assert!(*ntok <= data.len() - pos, "PNG 令牌数越界");
            for _ in 0..*ntok {
                assert!(pos < data.len(), "PNG 令牌位置越界");
                let t = code_token(dec, mm, &data, &prev, pos, pm, None, zmode);
                match t {
                    Tok::Lit => { pos += 1; pm = 0; }
                    Tok::Match(l, d) => {
                        assert!(l >= 3 && l as usize <= data.len() - pos && d as usize <= pos, "PNG 匹配越界");
                        pos += l as usize; pm = 1;
                    }
                }
                b.toks.push(t);
            }
            if let Some(desc) = recipe {
                let hist = decisions::histogram(b, &data, start);
                b.hdr_bits = decisions::restore(desc, &hist).expect("PNG 条件码表无效");
            }
        }
        assert_eq!(pos, data.len(), "PNG 令牌流长度错误");
        let blocks: Vec<Block> = blocks.into_iter().map(|(b, _, _)| b).collect();
        z.extend_from_slice(&deflate_rebuild(&blocks, &data, end_pad).unwrap());
        if adler_ok {
            z.extend_from_slice(&adler32(&data).to_be_bytes());
        }
        z.extend_from_slice(rest);
        z
    };
    assert_eq!(z.len(), idat_len, "PNG 压缩流长度错误");
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut zp = 0usize;
    for (kind, data, len, crc) in &chunks {
        let body = match data {
            Some(d) => d.as_slice(),
            None => { let s = &z[zp..zp + len]; zp += len; s }
        };
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        let c = crc.unwrap_or_else(|| chunk_crc(kind, body));
        out.extend_from_slice(&c.to_be_bytes());
    }
    out.extend_from_slice(trailing);
    out
}

/// 流式拆分器：逐个传入 PNG 文件，取得像素；最后 finish 得到 (结构信息, token 码流)。
#[derive(Clone)]
pub struct Splitter {
    st: W,
    enc: Enc,
    mm: MatchModel,
    zcache: Vec<[u8; 4]>,
    pub stats: SplitStats,
    trials: compact::Trials,
}

impl Splitter {
    pub fn new() -> Self {
        Splitter { st: W(Vec::new()), enc: Enc::new(), mm: MatchModel::new(), zcache: Vec::new(), stats: SplitStats::default(), trials: compact::Trials::new() }
    }

    /// 返回 None 表示该文件不支持字节级重建，调用方原样保存；此时不产生任何记录。
    pub fn add(&mut self, file: &[u8]) -> Option<RgbaImage> {
        self.add_ordered(file, Order::Raw)
    }

    pub(crate) fn add_ordered(&mut self, file: &[u8], order: Order) -> Option<RgbaImage> {
        split_one(file, self, order, None)
    }

    pub(crate) fn add_replay(&mut self, file: &[u8], order: Order, trial: &mut ReplayTrial) -> Option<RgbaImage> {
        split_one(file, self, order, Some(trial))
    }

    pub(crate) fn enable_joint(&mut self) {
        self.trials.joint = true;
        if std::env::var("MILC_TOKEN_MODEL").as_deref() != Ok("off") {
            self.trials.parser = Some(token_model::Trial::new());
        }
    }

    pub(crate) fn finish_packed(self, compress: impl Fn(&[u8]) -> Result<Vec<u8>, String>, trace: impl FnMut(String),
        stats: &mut SplitStats) -> Result<Packed, String> {
        self.trials.best(self.st.0, self.enc.finish(), compress, trace, stats)
    }

    pub fn finish(self) -> (Vec<u8>, Vec<u8>) {
        (self.st.0, self.enc.finish())
    }
}

impl Default for Splitter {
    fn default() -> Self {
        Self::new()
    }
}

/// 流式合成器：按 add 的顺序传入像素，还原 PNG 原始字节。
pub struct Joiner<'a> {
    joint: u8,
    shared: Option<compact::Shared<'a>>,
    previous: Option<[u8; 4]>,
    r: R<'a>,
    dec: Dec<'a>,
    mm: MatchModel,
}

impl<'a> Joiner<'a> {
    pub fn new(structure: &'a [u8], tokens: &'a [u8]) -> Self {
        let mut mm = MatchModel::new();
        let structure = if let Some(inner) = structure.strip_prefix(&TOKEN_PREFIX.to_le_bytes()) {
            mm.parser = Some(token_model::Model::new());
            inner
        } else { structure };
        let (joint, structure) = if structure.starts_with(&decisions::PREFIX.to_le_bytes()) {
            assert!((1..=3).contains(&structure[4]), "PNG 联合模式无效");
            (structure[4], &structure[5..])
        } else { (0, structure) };
        let mut r = R { d: structure, p: 0 };
        let shared = compact::Shared::read(&mut r);
        assert!(joint & 2 == 0 || shared.is_none());
        Joiner { r, joint, shared, previous: None, dec: Dec::new(tokens), mm }
    }

    pub(crate) fn finish(self) -> Result<(), String> {
        if self.r.p != self.r.d.len() || self.shared.as_ref().is_some_and(|p| !p.complete()) {
            return Err("PNG 结构有未消费的数据".into());
        }
        if !self.dec.complete() {
            return Err("PNG 令牌流截断或尾部异常".into());
        }
        Ok(())
    }

    /// 结构信息损坏时会 panic（由调用方的 catch_unwind 兜底）。
    pub fn next(&mut self, img: &RgbaImage) -> Vec<u8> {
        join_one(&mut self.r, &mut self.dec, &mut self.mm, &img.px, &mut self.shared, &mut self.previous, self.joint)
    }
}

/// 诊断用：分析 PNG 压缩流为何无法用经典 zlib 参数重建。返回一行说明；不支持的文件返回 None。
pub fn diagnose(f: &[u8]) -> Option<String> {
    let (chunks, _) = parse_png(f)?;
    let z = idat(&chunks);
    let header = chunks.iter().find(|c| &c.kind == b"IHDR")?.data;
    let expected = scan_size(header)?;
    let idat_n = chunks.iter().filter(|c| &c.kind == b"IDAT").count();
    let soft: Vec<String> = chunks.iter().filter(|c| &c.kind == b"tEXt" || &c.kind == b"iTXt")
        .map(|c| String::from_utf8_lossy(&c.data[..c.data.len().min(40)]).replace('\0', "=")).collect();
    let kinds: Vec<String> = chunks.iter().map(|c| String::from_utf8_lossy(&c.kind).into_owned()).collect();
    let inf = inflate(z.get(2..)?, expected).ok()?;
    if inf.data.len() != expected { return None; }
    let flushes = find_flushes(&inf.blocks);
    let btypes: Vec<u32> = inf.blocks.iter().map(|b| b.btype).collect();
    let ntok: usize = inf.blocks.iter().map(|b| b.toks.len()).sum();
    let nmatch: usize = inf.blocks.iter().flat_map(|b| b.toks.iter()).filter(|t| matches!(t, Tok::Match(..))).count();
    let maxdist = inf.blocks.iter().flat_map(|b| b.toks.iter()).filter_map(|t| if let Tok::Match(_, d) = t { Some(*d) } else { None }).max().unwrap_or(0);
    let wbits = (z[0] >> 4) + 8;
    let mut best: Option<([u8; 4], usize)> = None;
    for strat in 0u8..=4 {
        for level in 0u8..=9 {
            for mem in 1u8..=9 {
                let p = [level, mem, strat, wbits];
                let lim = best.map_or(usize::MAX, |b| b.1);
                if let Some((d, gen)) = zlib_diffs(&inf.data, p, &flushes, &z, lim.min(1_000_000)) {
                    let c = d.len() * 5 + gen.saturating_sub(z.len());
                    if best.is_none_or(|b| c < b.1) {
                        best = Some((p, c));
                    }
                }
            }
        }
    }
    let blk_sizes: Vec<usize> = inf.blocks.iter().map(|b| b.toks.len()).collect();
    let mut ends = Vec::new();
    let mut pos = 0usize;
    for b in &inf.blocks {
        for t in &b.toks {
            pos += match t { Tok::Lit => 1, Tok::Match(l, _) => *l as usize };
        }
        pos += b.stored_len;
        ends.push(pos);
    }
    let blk_sizes = format!("{:?} ends={:?}", blk_sizes, ends);
    Some(format!(
        "zhdr={:02x}{:02x} flevel={} idat={} raw={} z={} blocks={} btypes={:?} blk_toks={} toks={} matches={} maxdist={} best={:?} chunks={:?} text={:?}",
        z[0], z[1], z[1] >> 6, idat_n, inf.data.len(), z.len(), inf.blocks.len(), &btypes[..btypes.len().min(6)], blk_sizes, ntok, nmatch, maxdist, best, kinds, soft
    ))
}

#[cfg(test)]
mod token_tests {
    use super::*;

    #[test]
    fn prefix_chain_fallback_and_end_of_input() {
        for (mode, length) in [(0, 3), (3, 3), (4, 4), (5, 3), (6, 4)] {
            let mut model = MatchModel::new();
            // 第一个匹配超过搜索链长，须原样保存距离；第二个匹配位于输入末尾。
            let bytes = vec![42; 320 + length * 2];
            let prev = model.build_prev(&bytes, matches!(mode, 4 | 6));
            let mut enc = Enc::new();
            let mut de_model = MatchModel::new();
            let mut pos = 0;
            for _ in 0..320 {
                code_token(&mut enc, &mut model, &bytes, &prev, pos, 0, Some(Tok::Lit), mode);
                pos += 1;
            }
            for (flag, dist) in [(0, 320), (1, 1)] {
                let token = Tok::Match(length as u32, dist);
                code_token(&mut enc, &mut model, &bytes, &prev, pos, flag, Some(token), mode);
                pos += length;
            }
            let stream = enc.finish();
            let mut dec = Dec::new(&stream);
            let chain = de_model.build_prev(&bytes, matches!(mode, 4 | 6));
            for i in 0..320 {
                assert!(matches!(code_token(&mut dec, &mut de_model, &bytes, &chain, i, 0, None, mode), Tok::Lit));
            }
            for (flag, expected) in [(0, 320), (1, 1)] {
                let token = code_token(&mut dec, &mut de_model, &bytes, &chain, 320 + flag * length, flag, None, mode);
                assert!(matches!(token, Tok::Match(l, dist) if l == length as u32 && dist == expected));
            }
        }
    }
}
