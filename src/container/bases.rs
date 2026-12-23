//! Inline base images. Only frames marked as bases survive for later references.
//! The inner pixel codec sees either a full base or reversible byte differences.
use super::{balanced, fast, Job, RgbaImage};
use std::collections::BTreeMap;

mod delta;

const TAG: &[u8; 4] = b"BDIC";
const LIMIT: usize = 48 << 20;
const FRAME_LIMIT: usize = 4096;
const BAD: &str = "共享基础图码流损坏";
const KEEP: u8 = 0x80;
const LINK: u8 = 4;
const SAMPLES: usize = 128;

pub(super) fn supports(data: &[u8]) -> bool {
    data.starts_with(TAG) || data.starts_with(delta::TAG)
}

#[derive(Default)]
pub(super) struct Trial {
    frames: Vec<RgbaImage>,
    bytes: usize,
}

#[derive(Clone, Copy)]
struct Prediction {
    id: usize,
    flip: u8,
    delta: [u8; 4],
}

fn offset(w: usize, h: usize, i: usize, flip: u8) -> usize {
    let x = i % w;
    let y = i / w;
    let x = if flip & 1 == 0 { x } else { w - 1 - x };
    let y = if flip & 2 == 0 { y } else { h - 1 - y };
    (y * w + x) * 4
}

// Compare the best constant channel differences on a deterministic sample.
// Ignore matches that only describe a flat background in two unrelated images.
fn estimate(img: &RgbaImage, base: &RgbaImage, flip: u8) -> (usize, [u8; 4]) {
    let mut counts = [[0u8; 256]; 4];
    let mut modes = [0u8; 4];
    let mut total = 0;
    let mut signal = 0;
    let (w, h) = (img.w as usize, img.h as usize);
    let n = w * h;
    for j in 0..SAMPLES.min(n) {
        let i = if n <= SAMPLES {
            j
        } else {
            let left = j * n / SAMPLES;
            left + (j * 137 + 91) % ((j + 1) * n / SAMPLES - left)
        };
        let a = i * 4;
        let b = offset(w, h, i, flip);
        for c in 0..4 {
            let x = img.px[a + c];
            let d = x.wrapping_sub(base.px[b + c]);
            let hist = &mut counts[c];
            hist[d as usize] += 1;
            if hist[d as usize] > hist[modes[c] as usize] {
                modes[c] = d;
            }
        }
    }
    for (c, &v) in modes.iter().enumerate() {
        total += counts[c][v as usize] as usize;
    }
    for j in 0..SAMPLES.min(n) {
        let i = j * n / SAMPLES.min(n);
        let a = i * 4;
        let b = offset(w, h, i, flip);
        if i > 0
            && img.px[a..a + 4] != img.px[a - 4..a]
            && (0..4).all(|c| img.px[a + c].wrapping_sub(base.px[b + c]) == modes[c])
        {
            signal += 1;
        }
    }
    let count = SAMPLES.min(n);
    let score = if total >= count * 3 && (signal >= 2 || total == count * 4) {
        total + 3 * signal
    } else {
        0
    };
    (score, modes)
}

fn transform(
    img: &mut RgbaImage,
    base: &RgbaImage,
    p: Prediction,
    inverse: bool,
    job: &Job,
) -> Result<(), String> {
    if img.w != base.w || img.h != base.h || img.px.len() != base.px.len() {
        return Err(BAD.into());
    }
    for (i, pixel) in img.px.chunks_exact_mut(4).enumerate() {
        if i & 65535 == 0 {
            job.check()?;
        }
        let b = offset(img.w as usize, img.h as usize, i, p.flip);
        for (c, x) in pixel.iter_mut().enumerate() {
            let y = base.px[b + c].wrapping_add(p.delta[c]);
            *x = if inverse {
                x.wrapping_add(y)
            } else {
                x.wrapping_sub(y)
            };
        }
    }
    Ok(())
}

impl Trial {
    pub(super) fn push(&mut self, img: &RgbaImage) {
        if self.bytes > LIMIT {
            return;
        }
        if self.frames.len() >= FRAME_LIMIT || img.px.len() > LIMIT - self.bytes {
            self.frames.clear();
            self.bytes = LIMIT + 1;
            return;
        }
        self.bytes += img.px.len();
        self.frames.push(img.clone());
    }

    pub(super) fn choose(
        self,
        original: Vec<u8>,
        small: bool,
        job: &Job,
    ) -> Result<Vec<u8>, String> {
        let best = self.whole(original, small, job)?;
        let best = delta::choose(&self.frames, best, small, job)?;
        balanced::choose_regions(&self.frames, best, small, job)
    }

    fn whole(&self, original: Vec<u8>, small: bool, job: &Job) -> Result<Vec<u8>, String> {
        let mut bank = BTreeMap::<(u32, u32), Vec<usize>>::new();
        let mut refs = vec![None; self.frames.len()];
        let mut used = vec![false; self.frames.len()];
        let mut links = 0;
        for (i, img) in self.frames.iter().enumerate() {
            job.check()?;
            if img.px.len() < 256 {
                continue;
            }
            let group = bank.entry((img.w, img.h)).or_default();
            let mut best = 0;
            // Retain early bases as well as the latest images.
            for &id in group
                .iter()
                .take(4)
                .chain(group.iter().skip(4).rev().take(12))
            {
                for flip in 0..4 {
                    let (score, delta) = estimate(img, &self.frames[id], flip);
                    if score > best {
                        best = score;
                        refs[i] = Some(Prediction { id, flip, delta });
                    }
                }
            }
            if let Some(p) = refs[i] {
                used[p.id] = true;
                links += 1;
            }
            group.push(i);
        }
        if links == 0 {
            return Ok(original);
        }
        let mut cmd = Vec::new();
        let mut ids = vec![0u16; self.frames.len()];
        let mut bases = 0u16;
        let mut rapid = fast::Writer::new(true);
        let mut adaptive = Some(balanced::Writer::new(small));
        for (i, img) in self.frames.iter().enumerate() {
            job.check()?;
            let mut residual = img.clone();
            let keep = if used[i] { KEEP } else { 0 };
            if let Some(p) = refs[i] {
                cmd.push(keep | LINK | p.flip);
                cmd.extend_from_slice(&ids[p.id].to_le_bytes());
                cmd.extend_from_slice(&p.delta);
                transform(&mut residual, &self.frames[p.id], p, false, job)?;
            } else {
                cmd.push(keep);
            }
            if used[i] {
                ids[i] = bases;
                bases += 1;
            }
            if balanced::noisy(&residual) {
                adaptive = None;
            }
            if let Some(writer) = &mut adaptive {
                writer.add(&residual, job)?;
            }
            rapid.add(residual, job)?;
        }
        let mut stream = rapid.finish();
        if let Some(writer) = adaptive {
            let data = writer.finish();
            if data.len() < stream.len() {
                stream = data;
            }
        }
        let size = 8 + cmd.len() + stream.len();
        job.log(format!(
            "共享基础图 {bases}，引用 {links}，指令 {} B，候选 {size} B，原像素流 {} B",
            cmd.len() + 8,
            original.len()
        ));
        if size >= original.len() {
            return Ok(original);
        }
        let mut data = Vec::with_capacity(size);
        data.extend_from_slice(TAG);
        data.extend_from_slice(&(cmd.len() as u32).to_le_bytes());
        data.extend_from_slice(&cmd);
        data.extend_from_slice(&stream);
        Ok(data)
    }
}

#[derive(Default)]
pub(super) struct Reader<'a> {
    commands: Option<&'a [u8]>,
    delta: Option<delta::Reader>,
    bank: Vec<RgbaImage>,
    bytes: usize,
    frames: usize,
}

impl<'a> Reader<'a> {
    pub(super) fn split(data: &'a [u8]) -> Result<(Self, &'a [u8]), String> {
        if data.starts_with(delta::TAG) {
            let (reader, inner) = delta::Reader::split(data)?;
            return Ok((Self { delta: Some(reader), ..Self::default() }, inner));
        }
        if !supports(data) {
            return Ok((Self::default(), data));
        }
        let n = u32::from_le_bytes(data.get(4..8).ok_or(BAD)?.try_into().unwrap()) as usize;
        if !(1..=7 * FRAME_LIMIT).contains(&n) {
            return Err(BAD.into());
        }
        let (cmd, inner) = data[8..].split_at_checked(n).ok_or(BAD)?;
        if !balanced::supports(inner) && !inner.starts_with(fast::TAG) {
            return Err(BAD.into());
        }
        Ok((
            Self {
                commands: Some(cmd),
                ..Default::default()
            },
            inner,
        ))
    }

    pub(super) fn restore(&mut self, mut img: RgbaImage, job: &Job) -> Result<RgbaImage, String> {
        if let Some(reader) = &mut self.delta {
            reader.restore(&mut img, job)?;
            return Ok(img);
        }
        let Some(cmd) = self.commands.as_mut() else {
            return Ok(img);
        };
        let (&op, tail) = cmd.split_first().ok_or(BAD)?;
        *cmd = tail;
        self.frames += 1;
        self.bytes += img.px.len();
        if self.frames > FRAME_LIMIT || self.bytes > LIMIT {
            return Err(BAD.into());
        }
        match op & !KEEP {
            0 => (),
            4..=7 => {
                let (args, tail) = cmd.split_at_checked(6).ok_or(BAD)?;
                *cmd = tail;
                let id = u16::from_le_bytes([args[0], args[1]]) as usize;
                let p = Prediction {
                    id,
                    flip: op & 3,
                    delta: args[2..].try_into().unwrap(),
                };
                transform(&mut img, self.bank.get(id).ok_or(BAD)?, p, true, job)?;
            }
            _ => return Err(BAD.into()),
        }
        if op & KEEP != 0 {
            self.bank.push(img.clone());
        }
        Ok(img)
    }

    pub(super) fn finish(self) -> Result<(), String> {
        if let Some(reader) = self.delta {
            return reader.finish();
        }
        if self.commands.is_some_and(|c| !c.is_empty()) {
            return Err(BAD.into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> RgbaImage {
        RgbaImage {
            w: 23,
            h: 19,
            px: (0u32..23 * 19)
                .flat_map(|i| {
                    [
                        (i * 19) as u8,
                        (i * i) as u8,
                        (i * 37) as u8,
                        if i % 3 == 0 { 0 } else { 255 },
                    ]
                })
                .collect(),
        }
    }

    #[test]
    fn dictionary_roundtrip_with_hidden_rgb_and_exceptions() {
        let job = Job::new();
        let base = image();
        let mut frames = vec![base.clone()];
        for flip in 0..4 {
            let mut frame = base.clone();
            for (i, pixel) in frame.px.chunks_exact_mut(4).enumerate() {
                let b = offset(23, 19, i, flip);
                for c in 0..4 {
                    pixel[c] = base.px[b + c].wrapping_add([247, 33, 128, 0][c]);
                }
            }
            frame.px[17] ^= 63;
            frames.push(frame);
        }
        let mut trial = Trial::default();
        for frame in &frames {
            trial.push(frame);
        }
        let data = trial.choose(vec![0; 65536], false, &job).unwrap();
        assert!(supports(&data));
        let (mut reader, inner) = Reader::split(&data).unwrap();
        assert_eq!(reader.commands.unwrap().len(), 1 + 4 * 7);
        let mut quick = inner
            .starts_with(fast::TAG)
            .then(|| fast::Reader::new(inner).unwrap());
        let mut adaptive = balanced::supports(inner).then(|| balanced::Reader::new(inner).unwrap());
        for frame in frames {
            let residual = if let Some(r) = &mut quick {
                r.next(23, 19, &job)
            } else {
                adaptive.as_mut().unwrap().next(23, 19, &job)
            }
            .unwrap();
            assert_eq!(reader.restore(residual, &job).unwrap().px, frame.px);
        }
        reader.finish().unwrap();
        if let Some(r) = quick {
            r.finish().unwrap();
        }
        if let Some(r) = adaptive {
            r.finish().unwrap();
        }
    }

    #[test]
    fn rejects_truncated_commands_forward_refs_and_wrong_size() {
        let job = Job::new();
        assert!(Reader::split(b"BDIC").is_err());
        assert!(Reader::split(b"BDIC\x03\0\0\0x").is_err());
        for cmd in [&[LINK, 0, 0, 0, 0, 0, 0][..], &[LINK, 0], &[1], &[8], &[]] {
            let mut reader = Reader {
                commands: Some(cmd),
                ..Default::default()
            };
            assert!(reader.restore(image(), &job).is_err());
        }
        let mut reader = Reader {
            commands: Some(&[KEEP, LINK, 0, 0, 0, 0, 0, 0]),
            ..Default::default()
        };
        reader.restore(image(), &job).unwrap();
        let mut wrong = image();
        std::mem::swap(&mut wrong.w, &mut wrong.h);
        assert!(reader.restore(wrong, &job).is_err());
        assert!(Reader {
            commands: Some(&[0]),
            ..Default::default()
        }
        .finish()
        .is_err());
    }

    #[test]
    fn skips_expensive_or_oversize_trials_and_honors_cancel() {
        let job = Job::new();
        let pair = || {
            let mut t = Trial::default();
            t.push(&image());
            t.push(&image());
            t
        };
        assert_eq!(pair().choose(vec![9], false, &job).unwrap(), vec![9]);
        let mut t = pair();
        t.bytes = LIMIT;
        t.push(&image());
        t.push(&image());
        assert!(t.frames.is_empty());
        assert_eq!(t.choose(vec![7], false, &job).unwrap(), vec![7]);
        job.cancel();
        assert!(pair().choose(vec![], false, &job).is_err());
    }
}
