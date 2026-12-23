// SPDX-License-Identifier: Apache-2.0
//! A bounded per-shard cache for the lossless ALPH part of lossy WebP.
//! Search changes RGB quality, not the alpha plane. The bundled encoder's
//! alpha effort does depend on the method, so keep distinct prefixes.
use super::{codec, local, webp, RgbaImage};

#[derive(Default)]
struct Entry {
    width: u32,
    height: u32,
    samples: Vec<u8>,
    prefixes: [Vec<u8>; 2],
}

#[derive(Default)]
pub(crate) struct Cache {
    entries: Vec<Entry>,
    scratch: Vec<u8>,
}

pub(super) struct Probes<'a> {
    img: &'a RgbaImage,
    entry: Option<&'a mut Entry>,
}

impl Cache {
    pub(super) fn probes<'a>(&'a mut self, img: &'a RgbaImage, enabled: bool) -> Probes<'a> {
        let area = img.px.len() / 4;
        if !enabled || area > 262144 || img.px.chunks_exact(4).all(|p| p[3] == 255) {
            return Probes { img, entry: None };
        }
        self.scratch.clear();
        self.scratch.extend(img.px.chunks_exact(4).map(|p| p[3]));
        // At most 128 small entries and one large entry per worker.
        let slot = if area <= 8192 {
            crc32fast::hash(&self.scratch) as usize % 128
        } else {
            128
        };
        if self.entries.is_empty() {
            self.entries.resize_with(129, Entry::default)
        }
        let e = &mut self.entries[slot];
        if (e.width, e.height) != (img.w, img.h) || e.samples != self.scratch {
            e.width = img.w;
            e.height = img.h;
            e.samples.clone_from(&self.scratch);
            for p in &mut e.prefixes {
                p.clear()
            }
        }
        Probes {
            img,
            entry: Some(e),
        }
    }
}
impl Probes<'_> {
    pub(super) fn encode(&mut self, q: u8, method: i32) -> Result<Vec<u8>, String> {
        let Some(e) = &mut self.entry else {
            return webp(self.img, q, method, false);
        };
        let idx = match method {
            4 => 0,
            6 => 1,
            _ => return webp(self.img, q, method, false),
        };
        let prefix = &mut e.prefixes[idx];
        if !prefix.is_empty() {
            if let Ok(raw) = codec::encode(self.img, q, method, false, codec::Trial::ReuseAlpha(50))
            {
                if let Some(bytes) = local::join_alpha(prefix, &raw) {
                    return Ok(bytes);
                }
            }
        }
        let full = webp(self.img, q, method, false)?;
        if let Some(n) = local::colour_offset(&full) {
            if n <= e.samples.len() + 64 {
                prefix.clear();
                prefix.extend_from_slice(&full[..n]);
            }
        }
        Ok(full)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_probes_equal_full_encoding_for_each_effort() {
        let mut cache = Cache::default();
        for (w, h) in [(71, 69), (71, 69), (69, 71), (97, 99), (101, 123)] {
            let mut img = RgbaImage {
                w,
                h,
                px: (0..w * h * 4).map(|i| i.wrapping_mul(173) as u8).collect(),
            };
            for i in 0..3 {
                img.px[0] ^= 71;
                if i == 2 {
                    img.px[3] ^= 1
                }
                let mut probes = cache.probes(&img, true);
                for (q, m) in [(79, 6), (89, 4), (100, 6), (96, 4), (80, 6)] {
                    assert_eq!(
                        probes.encode(q, m).unwrap(),
                        webp(&img, q, m, false).unwrap()
                    )
                }
            }
        }
        let opaque = RgbaImage {
            w: 9,
            h: 8,
            px: vec![255; 9 * 8 * 4],
        };
        assert!(cache.probes(&opaque, true).entry.is_none());
        assert!(cache.probes(&opaque, false).entry.is_none());
    }
}
