//! Exact byte residuals in RGBA order. Bounded history per anchor.
use super::{dims, patch, restore, RgbaImage, BAD};
use lz4_flex::block::{compress, decompress_into};

#[derive(Default)]
pub(super) struct History(std::collections::VecDeque<RgbaImage>);
pub(super) const DEPTH: usize = 8;

impl History {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
    pub(super) fn remember(&mut self, pred: &RgbaImage, target: &RgbaImage) {
        let px = target
            .px
            .iter()
            .zip(&pred.px)
            .map(|(a, b)| a.wrapping_sub(*b))
            .collect();
        self.0.push_front(RgbaImage {
            w: target.w,
            h: target.h,
            px,
        });
        while self.0.len() > DEPTH || self.0.iter().map(|f| f.px.len()).sum::<usize>() > 8 << 20 {
            self.0.pop_back();
        }
    }
    fn project(&self, img: &mut RgbaImage, index: usize) -> Result<(), String> {
        let prior = self.0.get(index).ok_or(BAD)?;
        let (w, h) = dims(img);
        let (sw, sh) = dims(prior);
        for y in 0..h {
            let j = (2 * y + 1) * sh / (2 * h);
            for x in 0..w {
                let i = (2 * x + 1) * sw / (2 * w);
                let dst = (y * w + x) * 4;
                let src = (j * sw + i) * 4;
                for c in 0..4 {
                    img.px[dst + c] = img.px[dst + c].wrapping_add(prior.px[src + c]);
                }
            }
        }
        Ok(())
    }
    pub(super) fn choose(
        &self,
        pred: &RgbaImage,
        target: &RgbaImage,
        limit: usize,
    ) -> Option<(u8, Vec<u8>)> {
        let mut best = None;
        let mut room = limit;
        let mut tmp;
        for age in 0..=self.0.len() {
            let frame = if age > 0 {
                if room == 0 {
                    break;
                }
                tmp = pred.clone();
                self.project(&mut tmp, age - 1).ok()?;
                &tmp
            } else {
                pred
            };
            let code = (2 * age) as u8;
            if let Some(delta) = patch(&frame.px, &target.px, room) {
                room = delta.len().saturating_sub(1);
                best = Some((code, delta));
            }
            if room < 16 {
                break;
            }
            let diff: Vec<u8> = target
                .px
                .iter()
                .zip(&frame.px)
                .map(|(a, b)| a.wrapping_sub(*b))
                .collect();
            let packed = compress(&diff);
            if packed.len() <= room {
                room = packed.len().saturating_sub(1);
                best = Some((code + 1, packed));
            }
        }
        best
    }
    pub(super) fn decode(
        &mut self,
        pred: RgbaImage,
        code: u8,
        bytes: &[u8],
    ) -> Result<RgbaImage, String> {
        if code as usize / 2 > DEPTH || bytes.len() > pred.px.len() / 12 {
            return Err(BAD.into());
        }
        let mut out = pred.clone();
        if code >= 2 {
            self.project(&mut out, code as usize / 2 - 1)?;
        }
        if code & 1 == 0 {
            restore(&mut out.px, bytes)?;
        } else {
            let mut delta = vec![0; out.px.len()];
            if decompress_into(bytes, &mut delta).map_err(|_| BAD)? != delta.len() {
                return Err(BAD.into());
            }
            for (v, d) in out.px.iter_mut().zip(delta) {
                *v = v.wrapping_add(d);
            }
        }
        self.remember(&pred, &out);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn older_residuals_obey_age_and_anchor_boundaries() {
        let mut dict = History::default();
        let src = RgbaImage {
            w: 32,
            h: 32,
            px: vec![247; 4096],
        };
        let mut a = src.clone();
        for (k, v) in a.px.iter_mut().enumerate() {
            *v = (k * 17 + 11) as u8;
        }
        dict.remember(&src, &a);
        dict.remember(&src, &src);
        let (code, data) = dict.choose(&src, &a, 300).unwrap();
        assert_eq!(code, 4);
        assert!(data.is_empty());
        assert_eq!(dict.decode(src.clone(), code, &data).unwrap().px, a.px);
        for _ in 0..DEPTH {
            dict.remember(&src, &src);
        }
        assert_eq!(dict.0.len(), DEPTH);
        assert!(dict.decode(src.clone(), 18, &[]).is_err());
        dict.clear();
        assert!(dict.decode(src, code, &data).is_err());
    }
}
