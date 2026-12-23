//! Optional static codecs. Only opaque RGB images enter the lossy bridge.
use crate::RgbaImage;
const MAX_PIXELS: u64 = 16 * 1024 * 1024;
const MAX_FILE: usize = 32 * 1024 * 1024;

#[cfg(feature = "native-codecs")]
extern "C" {
    fn milc_jxl_encode(
        src: *const u8,
        len: usize,
        w: u32,
        h: u32,
        distance: f32,
        out: *mut u8,
        cap: usize,
    ) -> usize;
    fn milc_jxl_decode(src: *const u8, len: usize, w: u32, h: u32, out: *mut u8, cap: usize)
        -> i32;
    fn milc_avif_encode(
        src: *const u8,
        w: u32,
        h: u32,
        q: i32,
        subsample: i32,
        speed: i32,
        out: *mut u8,
        cap: usize,
    ) -> usize;
    fn milc_avif_decode(src: *const u8, len: usize, w: u32, h: u32, out: *mut u8) -> i32;
}
pub const AVAILABLE: bool = cfg!(feature = "native-codecs");
pub const MISSING: &str = "该归档或选项需要包含 JPEG XL 和 AVIF 的 MILC 完整构建";
pub fn allowed(w: u32, h: u32) -> bool {
    w > 0 && h > 0 && w <= 16383 && h <= 16383 && w as u64 * h as u64 <= MAX_PIXELS
}

// Only pass a bounded JPEG to libjxl. This check is a filter, not a parser for decoding.
fn jpeg_header(src: &[u8]) -> Option<(u32, u32)> {
    let mut p = src.strip_prefix(&[0xff, 0xd8])?;
    while p.first() == Some(&0xff) {
        while p.first() == Some(&0xff) {
            p = &p[1..]
        }
        let marker = *p.first()?;
        let len = u16::from_be_bytes(p.get(1..3)?.try_into().ok()?) as usize;
        if len < 2 || len >= p.len() {
            return None;
        }
        match marker {
            0xc0..=0xc2 if len >= 8 && p[3] == 8 => {
                let w = u16::from_be_bytes([p[6], p[7]]) as u32;
                let h = u16::from_be_bytes([p[4], p[5]]) as u32;
                return allowed(w, h).then_some((w, h));
            }
            0xda | 0xd9 => return None,
            _ => p = &p[1 + len..],
        }
    }
    None
}
pub fn jpeg(src: &[u8]) -> Option<Vec<u8>> {
    if !AVAILABLE || !(256..=MAX_FILE).contains(&src.len()) {
        return None;
    }
    jpeg_header(src)?;
    #[cfg(feature = "native-codecs")]
    {
        let mut dst = vec![0; src.len() - 36];
        // SAFETY: w=h=0 selects byte input; lengths match live, disjoint slices.
        let n = unsafe {
            milc_jxl_encode(
                src.as_ptr(),
                src.len(),
                0,
                0,
                0.0,
                dst.as_mut_ptr(),
                dst.len(),
            )
        };
        if n > 0 && n < dst.len() {
            dst.truncate(n);
            if restore(&dst, src.len()).ok()?.as_slice() == src {
                return Some(dst);
            }
        }
    }
    None
}
pub fn restore(src: &[u8], len: usize) -> Result<Vec<u8>, String> {
    if !AVAILABLE {
        return Err(MISSING.into());
    }
    if !(256..=MAX_FILE).contains(&len) || src.is_empty() || src.len() >= len {
        return Err("JPEG 重建长度错误".into());
    }
    #[cfg(feature = "native-codecs")]
    {
        let mut dst = vec![0; len];
        // SAFETY: output is sized to the recorded byte limit. The decoder checks bytes written.
        if unsafe { milc_jxl_decode(src.as_ptr(), src.len(), 0, 0, dst.as_mut_ptr(), len) } != 0 {
            return Ok(dst);
        }
    }
    Err("JPEG 重建失败".into())
}
pub(crate) fn avif_iq_steps() -> bool {
    #[cfg(feature = "native-codecs")]
    {
        unsafe extern "C" {
            fn milc_avif_iq_steps() -> i32;
        }
        static IQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: the function queries immutable codec version strings only.
        *IQ.get_or_init(|| unsafe { milc_avif_iq_steps() != 0 })
    }
    #[cfg(not(feature = "native-codecs"))]
    false
}

pub(crate) fn avif_quality(q: u8) -> u8 {
    // Calibration at Q80 maps to AVIF Q61. Keep the endpoints monotonic.
    if q <= 80 {
        ((u16::from(q) * 61 + 40) / 80) as u8
    } else {
        61 + (u16::from(q.min(100) - 80) * 39 / 20) as u8
    }
}
pub fn photo(img: &RgbaImage, q: u8, avif: bool, cap: usize) -> Option<Vec<u8>> {
    encode_photo(
        img,
        if avif { avif_quality(q) } else { q },
        avif.then_some(false),
        cap,
    )
}
/// Some(true) uses AVIF 4:2:0, Some(false) uses 4:4:4, None uses JPEG XL.
pub(crate) fn encode_photo(
    img: &RgbaImage,
    q: u8,
    subsample: Option<bool>,
    cap: usize,
) -> Option<Vec<u8>> {
    encode_with_effort(img, q, subsample, cap, false)
}

#[cfg(feature = "native-codecs")]
pub(crate) fn encode_with_effort(
    img: &RgbaImage,
    q: u8,
    subsample: Option<bool>,
    cap: usize,
    slow: bool,
) -> Option<Vec<u8>> {
    let (w, h) = (img.w, img.h);
    if !allowed(w, h)
        || cap < 16
        || img.px.len() != w as usize * h as usize * 4
        || img.px.chunks_exact(4).any(|p| p[3] != 255)
    {
        return None;
    }
    let mut dst = vec![0; cap.min(MAX_FILE)];
    let n = if let Some(subsample) = subsample {
        // SAFETY: source is checked RGBA8. Only cap bytes may be copied to dst.
        unsafe {
            milc_avif_encode(
                img.px.as_ptr(),
                w,
                h,
                i32::from(q),
                i32::from(subsample),
                if slow { 4 } else { 6 },
                dst.as_mut_ptr(),
                dst.len(),
            )
        }
    } else {
        let distance = if q <= 80 {
            2.2 + (80 - q) as f32 * 0.095
        } else {
            2.2 - (q - 80) as f32 * 0.10
        };
        let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
        for p in img.px.chunks_exact(4) {
            rgb.extend_from_slice(&p[..3])
        }
        // SAFETY: packed RGB input and bounded byte output stay alive through the call.
        unsafe {
            milc_jxl_encode(
                rgb.as_ptr(),
                rgb.len(),
                w,
                h,
                distance,
                dst.as_mut_ptr(),
                dst.len(),
            )
        }
    };
    if n == 0 || n > dst.len() {
        return None;
    }
    dst.truncate(n);
    Some(dst)
}
#[cfg(not(feature = "native-codecs"))]
pub(crate) fn encode_with_effort(
    _: &RgbaImage,
    _: u8,
    _: Option<bool>,
    _: usize,
    _: bool,
) -> Option<Vec<u8>> {
    None
}
pub fn decode(src: &[u8], w: u32, h: u32, avif: bool) -> Result<RgbaImage, String> {
    if !AVAILABLE {
        return Err(MISSING.into());
    }
    if !allowed(w, h) || src.is_empty() || src.len() > MAX_FILE {
        return Err("照片尺寸或数据长度异常".into());
    }
    #[cfg(feature = "native-codecs")]
    {
        let mut px = vec![0; w as usize * h as usize * 4];
        // SAFETY: dimensions are bounded here and checked by both decoders before writing RGBA.
        let ok = unsafe {
            if avif {
                milc_avif_decode(src.as_ptr(), src.len(), w, h, px.as_mut_ptr())
            } else {
                milc_jxl_decode(src.as_ptr(), src.len(), w, h, px.as_mut_ptr(), px.len())
            }
        };
        if ok != 0 && px.chunks_exact(4).all(|p| p[3] == 255) {
            return Ok(RgbaImage { w, h, px });
        }
    }
    let name = if avif { "AVIF" } else { "JPEG XL" };
    Err(format!("{name} 图像重建失败"))
}

/// Only fully evaluated scores can satisfy a requested quality threshold.
/// Keep black and white and also match libjxl's two CLI backgrounds.
pub fn meets(a: &RgbaImage, b: &RgbaImage, min: u8) -> bool {
    s2_scores(a, b, Some(min as f64)).is_some()
}

/// Return separate background scores for local quality comparisons. A
/// threshold-only caller can stop as soon as any background fails.
pub(crate) fn s2_scores(a: &RgbaImage, b: &RgbaImage, min: Option<f64>) -> Option<[f64; 4]> {
    if a.w != b.w || a.h != b.h || a.px.len() != b.px.len() {
        return None;
    }
    if a.px == b.px {
        return Some([100.0; 4]);
    }
    if min == Some(100.0)
        || a.w.min(a.h) < 64
        || a.w as u64 * a.h as u64 > 2_097_152
        || a.px.len() != a.w as usize * a.h as usize * 4
    {
        return None;
    }
    #[cfg(feature = "native-codecs")]
    {
        unsafe extern "C" {
            fn milc_s2(a: *const u8, b: *const u8, w: u32, h: u32, bg: f32, score: *mut f64)
                -> i32;
        }
        let check = |bg| {
            let mut score = 0.0;
            // SAFETY: both slices have exactly w*h*4 bytes, score lives for the call.
            let ok = unsafe { milc_s2(a.px.as_ptr(), b.px.as_ptr(), a.w, a.h, bg, &mut score) };
            (ok != 0 && score.is_finite() && min.is_none_or(|v| score >= v)).then_some(score)
        };
        let opaque =
            a.px.chunks_exact(4)
                .zip(b.px.chunks_exact(4))
                .all(|(p, q)| p[3] == 255 && q[3] == 255);
        let black = check(0.0)?;
        return Some(if opaque {
            [black; 4]
        } else {
            [black, check(0.1)?, check(0.9)?, check(1.0)?]
        });
    }
    #[cfg(not(feature = "native-codecs"))]
    None
}
