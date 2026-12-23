//! Cross-file pixel differences. The search index never enters the archive.
//! References point to complete tiles of earlier, already restored frames.
use super::{balanced, fast, Job, RgbaImage, BAD, FRAME_LIMIT, LIMIT};
use std::io::Write;

pub(super) const TAG: &[u8; 4] = b"BDLT";
const N: usize = 8;
const SLOTS: usize = 1 << 17;
const MAX_COMMANDS: usize = 3 << 20;
type Tile = [u8; N * N * 4];

fn cols(img: &RgbaImage) -> usize {
    img.w as usize / N
}

fn count(img: &RgbaImage) -> usize {
    cols(img) * (img.h as usize / N)
}

fn start(img: &RgbaImage, tile: usize) -> usize {
    (tile / cols(img) * img.w as usize + tile % cols(img)) * N * 4
}

fn read_tile(img: &RgbaImage, tile: usize) -> Tile {
    let mut out = [0; N * N * 4];
    let p = start(img, tile);
    for (i, row) in out.chunks_exact_mut(N * 4).enumerate() {
        let j = p + i * img.w as usize * 4;
        row.copy_from_slice(&img.px[j..j + N * 4]);
    }
    out
}

// Each quadrant can independently nominate a reference. Suppress flat
// backgrounds, which would otherwise evict informative entries.
fn features(tile: &Tile) -> impl Iterator<Item = usize> + '_ {
    [0, 4, 32, 36].into_iter().filter_map(move |q| {
        let mut hash = 2166136261u32 ^ q as u32;
        let mut changes = 0;
        let mut prev = 0;
        for i in 0..16 {
            let pos = (q + i % 4 + N * (i / 4)) * 4;
            let p = u32::from_le_bytes(tile[pos..pos + 4].try_into().unwrap()) & 0xf8f8f8f8;
            changes += usize::from(p != prev);
            hash = (hash ^ p).wrapping_mul(16777619).rotate_left(7);
            prev = p;
        }
        (changes >= 3).then_some(hash as usize >> 15)
    })
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Source {
    frame: u16, // one-based, zero denotes a vacant slot
    tile: u32,
}

fn cost(tile: &Tile) -> u32 {
    let mut bits = 0;
    for i in 0..tile.len() {
        let pred = if i % (N * 4) >= 4 {
            tile[i - 4]
        } else if i >= N * 4 {
            tile[i - N * 4]
        } else {
            0
        };
        let d = tile[i].wrapping_sub(pred) as i8;
        bits += u8::BITS - d.unsigned_abs().leading_zeros();
    }
    bits
}

fn apply(img: &mut RgbaImage, target: usize, base: &RgbaImage, from: usize, inverse: bool) {
    let p = start(img, target);
    let q = start(base, from);
    for y in 0..N {
        let a = p + y * img.w as usize * 4;
        let b = q + y * base.w as usize * 4;
        for j in 0..N * 4 {
            let v = &mut img.px[a + j];
            let d = base.px[b + j];
            *v = if inverse {
                v.wrapping_add(d)
            } else {
                v.wrapping_sub(d)
            };
        }
    }
}

// A small causal palette learns recolouring without sending a table.
// The decoder makes every prediction before updating it with the restored pixel.
fn remap(img: &mut RgbaImage, base: &RgbaImage, inverse: bool, job: &Job) -> Result<(), String> {
    if img.w != base.w || img.h != base.h {
        return Err(BAD.into());
    }
    let mut map = [(0u32, [0u8; 4]); 1024];
    for (i, (pixel, used)) in img
        .px
        .chunks_exact_mut(4)
        .zip(base.px.chunks_exact(4))
        .enumerate()
    {
        if i & 65535 == 0 {
            job.check()?;
        }
        let key = u32::from_le_bytes(used.try_into().unwrap());
        let bucket = &mut map[(key.wrapping_mul(0x9e3779b9) >> 22) as usize];
        let pred = if bucket.0 == key && key != 0 {
            &bucket.1[..]
        } else {
            used
        };
        let mut actual = [0; 4];
        for k in 0..4 {
            if inverse {
                pixel[k] = pixel[k].wrapping_add(pred[k]);
                actual[k] = pixel[k];
            } else {
                actual[k] = pixel[k];
                pixel[k] = pixel[k].wrapping_sub(pred[k]);
            }
        }
        *bucket = (key, actual);
    }
    Ok(())
}

fn shape(tile: &Tile) -> Option<usize> {
    let mut key = 0x811c9dc5u32;
    let mut changes = 0;
    for (i, pair) in tile.chunks_exact(4).enumerate().skip(1) {
        let edge = u32::from(pair != &tile[4 * i - 4..4 * i]);
        changes += edge;
        key = (key ^ (edge | ((pair[3] as u32 >> 5) << 1))).wrapping_mul(16777619);
    }
    (changes >= 5).then_some((key >> 15) as usize)
}

fn energy(px: &[u8]) -> u64 {
    px.iter()
        .enumerate()
        .map(|(i, &p)| {
            let delta = p.wrapping_sub(if i < 4 { 0 } else { px[i - 4] }) as i8;
            (u8::BITS - delta.unsigned_abs().leading_zeros()) as u64
        })
        .sum()
}

const WHOLE: u32 = 1 << 31;

#[derive(Default)]
struct Plan {
    whole: usize,
    covered: usize,
    commands: Vec<u8>,
    linked: usize,
    tiles: usize,
    near: usize,
}

fn plan(frames: &[RgbaImage], job: &Job) -> Result<Plan, String> {
    let mut out = Plan::default();
    let mut index = vec![[Source::default(); 2]; SLOTS];
    let mut shapes = vec![[Source::default(); 2]; SLOTS];
    let mut votes = vec![0usize; frames.len()];
    for (id, img) in frames.iter().enumerate() {
        job.check()?;
        let header = out.commands.len();
        out.commands.extend_from_slice(&0u32.to_le_bytes());
        let mut num = 0u32;
        let mut near = 0;
        votes.fill(0);
        for i in 0..count(img) {
            if i % 1024 == 0 {
                job.check()?;
            }
            let tile = read_tile(img, i);
            if let Some(key) = shape(&tile) {
                for src in shapes[key] {
                    if src.frame != 0 && src.tile as usize == i {
                        votes[src.frame as usize - 1] += 2;
                    }
                }
            }
            let mut seen = [Source::default(); 8];
            let mut n = 0;
            let mut best = None;
            let mut score = cost(&tile);
            for key in features(&tile) {
                for source in index[key] {
                    if source.frame == 0 || seen[..n].contains(&source) {
                        continue;
                    }
                    seen[n] = source;
                    n += 1;
                    if source.tile as usize == i {
                        votes[source.frame as usize - 1] += 1;
                    }
                    let base = read_tile(&frames[source.frame as usize - 1], source.tile as usize);
                    let residual = std::array::from_fn(|k| tile[k].wrapping_sub(base[k]));
                    let diff = tile
                        .chunks_exact(4)
                        .zip(base.chunks_exact(4))
                        .filter(|(a, b)| a != b)
                        .count();
                    if diff > 6 {
                        continue;
                    }
                    let bits = cost(&residual) * 2 + 240;
                    if bits < score {
                        score = bits;
                        best = Some((source, diff));
                    }
                }
            }
            if let Some((src, diff)) = best {
                out.commands.extend_from_slice(&(i as u32).to_le_bytes());
                out.commands.extend_from_slice(&src.frame.to_le_bytes());
                out.commands.extend_from_slice(&src.tile.to_le_bytes());
                num += 1;
                near += usize::from(diff != 0);
            }
        }
        let mut choice = None;
        let mut threshold = energy(&img.px);
        let mut candidates: Vec<_> = (0..id)
            .filter(|&k| votes[k] >= 2 && frames[k].w == img.w && frames[k].h == img.h)
            .collect();
        candidates.sort_unstable_by_key(|&k| std::cmp::Reverse((votes[k], k)));
        for &k in candidates.iter().take(3) {
            let mut buf = img.clone();
            remap(&mut buf, &frames[k], false, job)?;
            let e = (energy(&buf.px) + 64) * 3;
            if e < threshold {
                choice = Some(k);
                threshold = e;
            }
        }
        if let Some(k) = choice {
            out.commands.truncate(header);
            out.commands
                .extend_from_slice(&(WHOLE | k as u32).to_le_bytes());
            out.linked += 1;
            out.whole += 1;
            out.covered += img.px.len();
        } else {
            out.commands[header..header + 4].copy_from_slice(&num.to_le_bytes());
            out.linked += usize::from(num > 0);
            out.tiles += num as usize;
            out.covered += num as usize * N * N * 4;
            out.near += near;
        }
        // Commit only after completing the frame so cycles are impossible.
        for i in 0..count(img) {
            if i % 1024 == 0 {
                job.check()?;
            }
            let tile = read_tile(img, i);
            if let Some(key) = shape(&tile) {
                let pair = &mut shapes[key];
                pair[1] = pair[0];
                pair[0] = Source {
                    frame: id as u16 + 1,
                    tile: i as u32,
                };
            }
            for key in features(&tile) {
                let pair = &mut index[key];
                pair[1] = pair[0];
                pair[0] = Source {
                    frame: id as u16 + 1,
                    tile: i as u32,
                };
            }
        }
    }
    Ok(out)
}

fn consume<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    let (head, tail) = bytes.split_at_checked(n).ok_or(BAD)?;
    *bytes = tail;
    Ok(head)
}

fn number(bytes: &mut &[u8]) -> Result<usize, String> {
    Ok(u32::from_le_bytes(consume(bytes, 4)?.try_into().unwrap()) as usize)
}

fn transform(
    img: &mut RgbaImage,
    frames: &[RgbaImage],
    cmd: &mut &[u8],
    inverse: bool,
    job: &Job,
) -> Result<(), String> {
    let n = number(cmd)?;
    if n & WHOLE as usize != 0 {
        return remap(
            img,
            frames.get(n ^ WHOLE as usize).ok_or(BAD)?,
            inverse,
            job,
        );
    }
    if n > count(img) {
        return Err(BAD.into());
    }
    let mut min = 0;
    for i in 0..n {
        if i % 1024 == 0 {
            job.check()?;
        }
        let target = number(cmd)?;
        let id = u16::from_le_bytes(consume(cmd, 2)?.try_into().unwrap()) as usize;
        let base = frames.get(id.checked_sub(1).ok_or(BAD)?).ok_or(BAD)?;
        let from = number(cmd)?;
        if target < min || target >= count(img) || from >= count(base) {
            return Err(BAD.into());
        }
        apply(img, target, base, from, inverse);
        min = target + 1;
    }
    Ok(())
}

pub(super) fn choose(
    frames: &[RgbaImage],
    best: Vec<u8>,
    small: bool,
    job: &Job,
) -> Result<Vec<u8>, String> {
    if frames.len() < 2 {
        return Ok(best);
    }
    let p = plan(frames, job)?;
    if p.linked == 0 {
        return Ok(best);
    }
    // Avoid another full encode on weak matches when the whole-frame trial
    // has already beaten the baseline. This heuristic affects encoding only.
    let total: usize = frames.iter().map(|frame| frame.px.len()).sum();
    if best.starts_with(super::TAG) && p.covered * 16 < total {
        job.log(format!(
            "跨图增量覆盖 {} / {total} B，保留整图共享",
            p.covered
        ));
        return Ok(best);
    }
    let mut zip = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    zip.write_all(&p.commands).map_err(|e| e.to_string())?;
    let commands = zip.finish().map_err(|e| e.to_string())?;
    let budget = best.len().saturating_sub(8 + commands.len());
    if budget == 0 {
        return Ok(best);
    }
    let mut read = p.commands.as_slice();
    let mut adaptive = Some(balanced::Writer::new(small));
    let mut rapid = Some(fast::Writer::new(true));
    for (i, frame) in frames.iter().enumerate() {
        job.check()?;
        let mut residual = frame.clone();
        transform(&mut residual, &frames[..i], &mut read, false, job)?;
        if balanced::noisy(&residual) {
            adaptive = None;
        }
        if let Some(b) = &mut adaptive {
            b.add(&residual, job)?;
        }
        if let Some(w) = &mut rapid {
            w.add(residual, job)?;
        }
        // Only flushed bytes count towards the lower bound.
        if rapid.as_ref().is_some_and(|r| r.committed() >= budget) {
            rapid = None;
        }
        if adaptive.as_ref().is_some_and(|r| r.committed() >= budget) {
            adaptive = None;
        }
        if rapid.is_none() && adaptive.is_none() {
            job.log(format!("跨图增量已达到 {} B，停止试压", best.len()));
            return Ok(best);
        }
    }
    let stream = rapid
        .map(fast::Writer::finish)
        .into_iter()
        .chain(adaptive.map(balanced::Writer::finish))
        .min_by_key(Vec::len)
        .ok_or(BAD)?;
    let size = 8 + commands.len() + stream.len();
    job.log(format!(
        "跨图增量 {} 帧，整图 {}，图块 {}，近似 {}，指令 {} B，候选 {size} B，已有 {} B",
        p.linked,
        p.whole,
        p.tiles,
        p.near,
        commands.len() + 8,
        best.len()
    ));
    if size >= best.len() {
        return Ok(best);
    }
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(TAG);
    out.extend_from_slice(&(commands.len() as u32).to_le_bytes());
    out.extend_from_slice(&commands);
    out.extend_from_slice(&stream);
    Ok(out)
}

pub(super) struct Reader {
    commands: Vec<u8>,
    pos: usize,
    bank: Vec<RgbaImage>,
    bytes: usize,
}

impl Reader {
    pub(super) fn split(data: &[u8]) -> Result<(Self, &[u8]), String> {
        let mut inner = data.get(4..).ok_or(BAD)?;
        let n = number(&mut inner)?;
        if n == 0 || n > MAX_COMMANDS {
            return Err(BAD.into());
        }
        let raw = consume(&mut inner, n)?;
        if !balanced::supports(inner) && !inner.starts_with(fast::TAG) {
            return Err(BAD.into());
        }
        let mut z = flate2::Decompress::new(true);
        let mut commands = Vec::with_capacity(MAX_COMMANDS + 1);
        let status = z
            .decompress_vec(raw, &mut commands, flate2::FlushDecompress::Finish)
            .map_err(|_| BAD)?;
        if status != flate2::Status::StreamEnd
            || commands.len() > MAX_COMMANDS
            || commands.len() < 4
            || z.total_in() != n as u64
        {
            return Err(BAD.into());
        }
        commands.shrink_to_fit();
        Ok((
            Self {
                commands,
                pos: 0,
                bank: Vec::new(),
                bytes: 0,
            },
            inner,
        ))
    }

    pub(super) fn restore(&mut self, img: &mut RgbaImage, job: &Job) -> Result<(), String> {
        if self.bank.len() >= FRAME_LIMIT || img.px.len() > LIMIT - self.bytes {
            return Err(BAD.into());
        }
        let mut cmd = &self.commands[self.pos..];
        transform(img, &self.bank, &mut cmd, true, job)?;
        self.pos = self.commands.len() - cmd.len();
        self.bytes += img.px.len();
        self.bank.push(img.clone());
        Ok(())
    }

    pub(super) fn finish(self) -> Result<(), String> {
        if self.pos != self.commands.len() {
            return Err(BAD.into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: u32, h: u32) -> RgbaImage {
        RgbaImage {
            w,
            h,
            px: (0..w * h)
                .flat_map(|i| {
                    [
                        (i * 29) as u8,
                        (i * 79) as u8,
                        (i * i * 11) as u8,
                        if i % 5 == 0 { 0 } else { 255 },
                    ]
                })
                .collect(),
        }
    }

    #[test]
    fn shifted_tiles_with_changes_and_partial_edges() {
        let job = Job::new();
        let first = frame(16, 8);
        let mut second = frame(9, 11);
        for (i, row) in read_tile(&first, 1).chunks_exact(32).enumerate() {
            second.px[i * 36..i * 36 + 32].copy_from_slice(row);
        }
        second.px[6] ^= 17;
        let frames = [first, second];
        let p = plan(&frames, &job).unwrap();
        assert_eq!((p.tiles, p.near), (1, 1));
        let mut cmd = p.commands.as_slice();
        let mut restored = Vec::new();
        let mut reader = Reader {
            pos: 0,
            bytes: 0,
            commands: p.commands.clone(),
            bank: vec![],
        };
        for raw in &frames {
            let mut copy = raw.clone();
            transform(&mut copy, &restored, &mut cmd, false, &job).unwrap();
            reader.restore(&mut copy, &job).unwrap();
            assert_eq!(copy.px, raw.px);
            restored.push(copy);
        }
        reader.finish().unwrap();
    }

    #[test]
    fn palette_delta_hidden_rgb_and_distant_frame() {
        let job = Job::new();
        let mut src = frame(32, 24);
        for p in src.px.chunks_exact_mut(4) {
            p[3] = 0;
        }
        let mut other = src.clone();
        for p in other.px.chunks_exact_mut(4) {
            p[2] ^= 77;
        }
        let mut buf = other.clone();
        remap(&mut buf, &src, false, &job).unwrap();
        remap(&mut buf, &src, true, &job).unwrap();
        assert_eq!(other.px, buf.px);
        let mut v = vec![src];
        v.extend((0..20).map(|_| frame(3, 5)));
        v.push(other);
        let p = plan(&v, &job).unwrap();
        assert_eq!(p.whole, 1);
        let data = choose(&v, vec![0; 1 << 16], false, &job).unwrap();
        assert!(data.starts_with(TAG));
        let mut truncated = data.clone();
        let n = u32::from_le_bytes(data[4..8].try_into().unwrap());
        truncated.remove(7 + n as usize);
        truncated[4..8].copy_from_slice(&(n - 1).to_le_bytes());
        assert!(Reader::split(&truncated).is_err());
        let (mut r, inner) = Reader::split(&data).unwrap();
        let mut fast = inner
            .starts_with(fast::TAG)
            .then(|| fast::Reader::new(inner).unwrap());
        let mut balanced = balanced::supports(inner).then(|| balanced::Reader::new(inner).unwrap());
        for original in v {
            let mut img = if let Some(f) = &mut fast {
                f.next(original.w, original.h, &job)
            } else {
                balanced
                    .as_mut()
                    .unwrap()
                    .next(original.w, original.h, &job)
            }
            .unwrap();
            r.restore(&mut img, &job).unwrap();
            assert_eq!(original.px, img.px);
        }
        r.finish().unwrap();
        job.cancel();
        assert!(plan(&[frame(8, 8)], &job).is_err());
    }

    #[test]
    fn invalid_tile_references_fail_closed() {
        let job = Job::new();
        let bank = [frame(8, 8)];
        for (target, source, from) in [(0u32, 0u16, 0u32), (0, 1, 1), (1, 1, 0), (0, 2, 0)] {
            let mut raw = 1u32.to_le_bytes().to_vec();
            raw.extend(target.to_le_bytes());
            raw.extend(source.to_le_bytes());
            raw.extend(from.to_le_bytes());
            assert!(transform(&mut frame(8, 8), &bank, &mut raw.as_slice(), true, &job).is_err());
        }
        assert!(transform(
            &mut frame(8, 8),
            &[],
            &mut WHOLE.to_le_bytes().as_slice(),
            true,
            &job
        )
        .is_err());
        assert!(Reader::split(b"BDLT").is_err());
    }
}
