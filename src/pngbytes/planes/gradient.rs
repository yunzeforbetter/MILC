// SPDX-License-Identifier: Apache-2.0
//! Exact reconstruction for coordinate gradients in the high RGBA lane.
//! The low lane is opaque. No payload format or key is required.
use super::{take, word, zlib_run, MAX_PARTS};
use flate2::{Decompress, FlushDecompress, Status};

// Outside the range of valid legacy IDAT counts. Older readers fail closed.
pub(super) const MARK: u32 = u32::from_be_bytes(*b"GRAD");
pub(super) const ROW_MARK: u32 = u32::from_be_bytes(*b"GROW");
const MAX_AXIS: usize = 65536;

fn axis(i: usize, n: usize) -> u8 {
    (i * 255 / (n - 1).max(1)) as u8
}

// Visit filtered high bytes. Only the first row and changes of red need
// arithmetic. Unchanged rows have a constant all-zero Up residual.
fn rows(
    width: usize,
    height: usize,
    mut visit: impl FnMut(usize, &[u8]) -> Option<()>,
) -> Option<()> {
    if width > MAX_AXIS || height > MAX_AXIS {
        return None;
    }
    let mut line = vec![0u8; width * 4];
    let mut prev = 0;
    let mut zero = false;
    for y in 0..height {
        let r = axis(y, height);
        if y == 0 || r != prev {
            for (x, p) in line.chunks_exact_mut(4).enumerate() {
                let g = axis(x, width);
                let blue = |red: u8| ((u16::from(red) + u16::from(g)) / 2) as u8;
                if y == 0 {
                    p.copy_from_slice(&[r, g, blue(r), 255]);
                } else {
                    p.copy_from_slice(&[r - prev, 0, blue(r) - blue(prev), 0]);
                }
            }
            zero = false;
        } else if !zero {
            line.fill(0);
            zero = true;
        }
        visit(y, &line)?;
        prev = r;
    }
    Some(())
}

// IDAT sizes often recur with a four-block cadence. Use a reversible
// signed difference and group bytes by significance before zlib coding.
fn table(lengths: &[u8]) -> Option<Vec<u8>> {
    let mut prev = [0u32; 4];
    let mut lanes = vec![0; lengths.len()];
    let n = lengths.len() / 4;
    for (i, b) in lengths.chunks_exact(4).enumerate() {
        let size = u32::from_be_bytes(b.try_into().ok()?);
        let d = size.wrapping_sub(prev[i % 4]) as i32;
        prev[i % 4] = size;
        let u = ((d as u32) << 1) ^ ((d >> 31) as u32);
        for (j, value) in u.to_le_bytes().into_iter().enumerate() {
            lanes[n * j + i] = value;
        }
    }
    zlib_run(&lanes, [6, 9, 0, 15], &[], None)
}

fn read_table(packed: &[u8], count: usize) -> Option<Vec<u8>> {
    let mut dec = Decompress::new(true);
    let mut lanes = vec![0; 4 * count + 1];
    let status = dec
        .decompress(packed, &mut lanes, FlushDecompress::Finish)
        .ok()?;
    if status != Status::StreamEnd
        || dec.total_in() != packed.len() as u64
        || dec.total_out() != (4 * count) as u64
    {
        return None;
    }
    let mut lengths = Vec::with_capacity(count * 4);
    let mut prev = [0u32; 4];
    for i in 0..count {
        let u = u32::from_le_bytes(std::array::from_fn(|j| lanes[count * j + i]));
        let d = (u >> 1) ^ (0u32.wrapping_sub(u & 1));
        let size = prev[i % 4].wrapping_add(d);
        prev[i % 4] = size;
        lengths.extend_from_slice(&size.to_be_bytes());
    }
    Some(lengths)
}

/// Test every high byte and filter, then encode the original IDAT boundaries.
/// Only mutate low after deciding that the compact form wins.
pub(super) fn compact(
    stride: usize,
    high: &[u8],
    low: &mut Vec<u8>,
    lengths: &[u8],
    legacy_side: usize,
) -> Option<Vec<u8>> {
    let h = low.len() / stride;
    if high.first() != Some(&2) {
        return None;
    }
    rows(stride / 4, h, |y, line| {
        let base = y * (stride + 1);
        (high[base] == 2 && high[base + 1..base + 1 + stride] == *line).then_some(())
    })?;
    let packed = table(lengths)?;
    if packed.len() > MAX_PARTS * 4 || 8 + packed.len() >= legacy_side {
        return None;
    }
    let mut side = Vec::with_capacity(12 + packed.len());
    side.extend_from_slice(&MARK.to_be_bytes());
    side.extend_from_slice(&((lengths.len() / 4) as u32).to_be_bytes());
    side.extend_from_slice(&(packed.len() as u32).to_be_bytes());
    side.extend_from_slice(&packed);
    // Invert Up modulo 256. Only a zero suffix of the last row may be omitted.
    for y in 1..h {
        let (before, after) = low.split_at_mut(y * stride);
        let above = &before[before.len() - stride..];
        for (v, &u) in after[..stride].iter_mut().zip(above) {
            *v = v.wrapping_add(u);
        }
    }
    let end = low.len() - stride;
    let keep = low[end..]
        .iter()
        .rposition(|&b| b != 0)
        .map_or(0, |i| i + 1);
    low.truncate(end + keep);
    Some(side)
}

pub(super) fn expand(mut input: &[u8], row: usize, h: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    let count = word(&mut input)?;
    let n = word(&mut input)?;
    if !(1..=MAX_PARTS).contains(&count) || n > MAX_PARTS * 4 {
        return None;
    }
    let packed = take(&mut input, n)?;
    Some((read_table(packed, count)?, restore_scan(input, row, h)?))
}

pub(super) fn restore_scan(input: &[u8], row: usize, h: usize) -> Option<Vec<u8>> {
    let stride = row / 2;
    let total = stride * h;
    if h > MAX_AXIS || stride / 4 > MAX_AXIS || !(total - stride..=total).contains(&input.len()) {
        return None;
    }
    let mut scan = vec![0u8; row * h];
    rows(stride / 4, h, |y, high| {
        let base = y * stride;
        let current = &input[base..(base + stride).min(input.len())];
        let line = &mut scan[y * row..(y + 1) * row];
        line[0] = 2;
        if y == 0 {
            for (p, &v) in line[1..].chunks_exact_mut(2).zip(high) {
                p[0] = v;
            }
            for (p, &v) in line[2..].iter_mut().step_by(2).zip(current) {
                *p = v;
            }
        } else {
            let above = &input[base - stride..base];
            let (body, tail) = line[1..].split_at_mut(current.len() * 2);
            for ((p, &v), (&u, &a)) in body
                .chunks_exact_mut(2)
                .zip(high)
                .zip(current.iter().zip(above))
            {
                p[0] = v;
                p[1] = u.wrapping_sub(a);
            }
            for (i, p) in tail.chunks_exact_mut(2).enumerate() {
                let j = current.len() + i;
                p[0] = high[j];
                p[1] = 0u8.wrapping_sub(above[j]);
            }
        }
        Some(())
    })?;
    Some(scan)
}

/// One Z_NO_FLUSH per complete scanline. Each nonempty output, including
/// Z_FINISH, becomes exactly one IDAT even if it spans several output buffers.
pub(super) fn row_png(
    header: &[u8], digest: &[u8], scan: &[u8], row: usize, expected: usize,
) -> Option<Vec<u8>> {
    use sha2::{Digest, Sha256};
    let limit = expected.checked_sub(super::END.len())?;
    if row >= 32767 || limit < header.len() {
        return None;
    }
    let mut out = Vec::with_capacity(expected);
    out.extend_from_slice(header);
    let mut pending = Vec::new();
    let mut count = 0;
    let ends = (row..=scan.len()).step_by(row).map(|end| (end, 0));
    super::super::zlib_segments(scan, super::PARAMS, ends, |bytes, complete| {
        if out.len() + pending.len() + bytes.len() > limit {
            return false;
        }
        pending.extend_from_slice(bytes);
        if complete && !pending.is_empty() {
            if count == MAX_PARTS || out.len() + pending.len() + 12 > limit {
                return false;
            }
            super::append_idat(&mut out, &pending);
            pending.clear();
            count += 1;
        }
        true
    })?;
    if !pending.is_empty() || out.len() != limit {
        return None;
    }
    out.extend_from_slice(super::END);
    (&Sha256::digest(&out)[..] == digest).then_some(out)
}

#[cfg(test)]
mod tests;
