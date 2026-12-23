//! Conditional representation of a dynamic DEFLATE header. A symbol's
//! frequency is known after restoring the original LZ tokens. Sort active
//! symbols by frequency, transmit length differences, and retain the *actual*
//! code-length alphabet and exceptions to the run parser. No assumptions
//! about the library, tree tie-breaking or optimality of the original PNG.
use super::{
    build_huff, canon_codes, dist_code, hdecode, len_code, pack_bits, parse_dyn_header, Block, Tok,
    BR, BW, CLORDER,
};

pub(super) const PREFIX: u32 = u32::MAX - 1;
const MAX_SYMBOLS: usize = 288 + 32;
pub(super) fn histogram(block: &Block, raw: &[u8], mut pos: usize) -> [u32; MAX_SYMBOLS] {
    let mut hist = [0; MAX_SYMBOLS];
    hist[256] = 1;
    for &t in &block.toks {
        match t {
            Tok::Lit => {
                hist[raw[pos] as usize] += 1;
                pos += 1;
            }
            Tok::Match(l, d) => {
                hist[257 + len_code(l)] += 1;
                hist[288 + dist_code(d)] += 1;
                pos += l as usize;
            }
        }
    }
    hist
}
fn order(hist: &[u32; MAX_SYMBOLS], nl: usize, nd: usize) -> Vec<usize> {
    let mut active = Vec::new();
    for range in [0..nl, 288..288 + nd] {
        let start = active.len();
        active.extend(range.filter(|&i| hist[i] != 0));
        active[start..].sort_unstable_by_key(|&i| (std::cmp::Reverse(hist[i]), i));
    }
    active
}
// One byte represents a direct code length (0) or an exact repeat
// instruction including its extra bits. A zero run may cross the seam.
fn predict(l: &[u8], i: usize) -> u8 {
    let n = l[i..].iter().take(138).take_while(|&&v| v == l[i]).count();
    if n < 3 {
        0
    } else if l[i] == 0 {
        (n + 2) as u8
    } else if i > 0 && l[i] == l[i - 1] {
        (n.min(6) - 2) as u8
    } else {
        0
    }
}
fn instruction(op: u8, l: &[u8], i: usize) -> Option<(usize, u32, u32, usize)> {
    let r = match op {
        0 => (l[i] as usize, 0, 0, 1),
        1..=4 if i > 0 && l[i - 1] == l[i] => (16, (op - 1) as u32, 2, op as usize + 2),
        5..=12 if l[i] == 0 => (17, (op - 5) as u32, 3, op as usize - 2),
        13..=140 if l[i] == 0 => (18, (op - 13) as u32, 7, op as usize - 2),
        _ => return None,
    };
    l.get(i..i + r.3)?.iter().all(|&v| v == l[i]).then_some(r)
}
pub(super) fn describe(block: &Block, raw: &[u8], start: usize) -> Option<Vec<u8>> {
    let bits = &block.hdr_bits;
    let packed = pack_bits(bits);
    let mut br = BR { d: &packed, pos: 0 };
    let (ll, dl) = parse_dyn_header(&mut br).ok()?;
    let (nl, nd) = (ll.len(), dl.len());
    let hist = histogram(block, raw, start);
    let mut br = BR { d: &packed, pos: 0 };
    let mut out = vec![
        br.bits(5).ok()? as u8,
        br.bits(5).ok()? as u8,
        br.bits(4).ok()? as u8,
    ];
    let mut cl = [0; 19];
    for &j in &CLORDER[..out[2] as usize + 4] {
        cl[j] = br.bits(3).ok()? as u8;
        out.push(cl[j]);
    }
    let mut last = 0u8;
    for i in order(&hist, nl, nd) {
        let v = if i < 288 { ll[i] } else { dl[i - 288] };
        out.push(v.wrapping_sub(last));
        last = v;
    }
    let lens = [ll, dl].concat();
    let tree = build_huff(&cl);
    let mut i = 0;
    while i < lens.len() {
        let op = match hdecode(&mut br, &tree).ok()? {
            0..=15 => 0,
            16 => 1 + br.bits(2).ok()? as u8,
            17 => 5 + br.bits(3).ok()? as u8,
            18 => 13 + br.bits(7).ok()? as u8,
            _ => return None,
        };
        if op != predict(&lens, i) {
            out.extend_from_slice(&(i as u16).to_le_bytes());
            out.push(op);
        }
        i += instruction(op, &lens, i)?.3;
    }
    // Unused symbols with nonzero lengths, unusual encoders or invalid
    // trees simply retain the original packed header.
    (restore(&out, &hist)? == *bits).then_some(out)
}
pub(super) fn restore(record: &[u8], hist: &[u32; MAX_SYMBOLS]) -> Option<Vec<u8>> {
    let mut r = record.iter().copied();
    let (a, b, c) = (r.next()?, r.next()?, r.next()?);
    if a > 31 || b > 31 || c > 15 {
        return None;
    }
    let (nl, nd) = (257 + a as usize, 1 + b as usize);
    let mut bw = BW {
        out: Vec::new(),
        n: 0,
        acc: 0,
    };
    bw.put(a as u32, 5);
    bw.put(b as u32, 5);
    bw.put(c as u32, 4);
    let mut cl = [0; 19];
    for &j in &CLORDER[..c as usize + 4] {
        let v = r.next()?;
        if v > 7 {
            return None;
        }
        cl[j] = v;
        bw.put(v as u32, 3);
    }
    let codes = canon_codes(&cl);
    let mut l = vec![0u8; nl + nd];
    let mut last = 0u8;
    for i in order(hist, nl, nd) {
        last = last.wrapping_add(r.next()?);
        if !(1..=15).contains(&last) {
            return None;
        }
        l[if i < 288 { i } else { nl + i - 288 }] = last;
    }
    let mut i = 0;
    let patches = r.collect::<Vec<_>>();
    let mut rest = patches.as_slice();
    if rest.len() % 3 != 0 {
        return None;
    }
    while i < l.len() {
        let op = if !rest.is_empty() && u16::from_le_bytes([rest[0], rest[1]]) as usize == i {
            let op = rest[2];
            rest = &rest[3..];
            op
        } else {
            predict(&l, i)
        };
        let (sym, val, n, step) = instruction(op, &l, i)?;
        if cl[sym] == 0 {
            return None;
        }
        bw.put_code(codes[sym], cl[sym] as u32);
        bw.put(val, n);
        i += step;
    }
    if !rest.is_empty() {
        return None;
    }
    let n = 8 * bw.out.len() + bw.n as usize;
    bw.out.push(bw.acc as u8);
    Some((0..n).map(|i| (bw.out[i / 8] >> (i % 8)) & 1).collect())
}

// Preserve palette position and duplicates. The green channel is available
// before both chroma residuals, including in unused entries.
pub(super) fn color(data: &mut [u8], inverse: bool) {
    for p in data.chunks_exact_mut(3) {
        for i in [0, 2] {
            p[i] = if inverse {
                p[i].wrapping_add(p[1])
            } else {
                p[i].wrapping_sub(p[1])
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{inflate, zlib_run};
    use super::*;
    #[test]
    fn recover_dynamic_headers_at_nonzero_offsets() {
        let raw: Vec<u8> = (0..60000u32)
            .map(|i| ((i * (i / 43) + i % 115) % 253) as u8)
            .collect();
        let z = zlib_run(&raw, [6, 8, 0, 15], &[(30000, 2)], None).unwrap();
        let x = inflate(&z[2..], raw.len()).unwrap();
        let mut start = 0;
        let mut seen = 0;
        for b in &x.blocks {
            if b.btype == 2 {
                let d = describe(b, &raw, start).unwrap();
                let freq = histogram(b, &raw, start);
                assert_eq!(restore(&d, &freq).unwrap(), b.hdr_bits);
                assert!(restore(&d[..4], &freq).is_none());
                let mut bad = d.clone();
                bad[2] = 255;
                assert!(restore(&bad, &freq).is_none());
                let mut bad = d;
                bad.extend_from_slice(&[255, 255, 0]);
                assert!(restore(&bad, &freq).is_none());
                seen += 1;
            }
            start += b.stored_len
                + b.toks
                    .iter()
                    .map(|t| {
                        if let Tok::Match(n, _) = t {
                            *n as usize
                        } else {
                            1
                        }
                    })
                    .sum::<usize>();
        }
        assert_eq!(start, raw.len());
        assert!(seen >= 2);
    }
    #[test]
    fn chroma_wrapping_roundtrip() {
        let mut data: Vec<u8> = (0..768).map(|i| (i * 113 + i / 9) as u8).collect();
        let original = data.clone();
        color(&mut data, false);
        assert_ne!(data, original);
        color(&mut data, true);
        assert_eq!(data, original);
    }
}
