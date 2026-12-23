// SPDX-License-Identifier: Apache-2.0
//! Only the native wrapper sees WebP's internal structures.
use super::RgbaImage;

unsafe extern "C" {
    fn milc_webp_encode(
        pixels: *const u8,
        len: usize,
        w: i32,
        h: i32,
        quality: i32,
        method: i32,
        lossless: i32,
        shaping: i32,
        zones: *const u8,
        count: usize,
        strength: i32,
        out: *mut *mut u8,
    ) -> usize;
    fn WebPFree(ptr: *mut std::ffi::c_void);
    fn milc_webp_matches(data: *const u8, len: usize, w: i32, h: i32) -> i32;
    fn milc_webp_decode(
        data: *const u8,
        len: usize,
        w: i32,
        h: i32,
        dest: *mut u8,
        size: usize,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub(super) enum Trial<'a> {
    Standard,
    ReuseAlpha(i32),
    Segments(&'a [u8]),
    Weighted(&'a [u8], u8),
}

pub(super) fn encode(
    img: &RgbaImage,
    q: u8,
    method: i32,
    lossless: bool,
    trial: Trial<'_>,
) -> Result<Vec<u8>, String> {
    let (shaping, map, strength) = match trial {
        Trial::Standard => (-1, None, 0),
        Trial::ReuseAlpha(sns) => (sns, None, 0),
        Trial::Segments(zones) => (50, Some(zones), 0),
        Trial::Weighted(zones, n) => (50, Some(zones), i32::from(n)),
    };
    let mut ptr = std::ptr::null_mut();
    // SAFETY: the slices and output slot live through this synchronous call.
    // C checks both counts before reading. Successful output belongs to WebP.
    let n = unsafe {
        milc_webp_encode(
            img.px.as_ptr(),
            img.px.len(),
            img.w as i32,
            img.h as i32,
            i32::from(q),
            method,
            i32::from(lossless),
            shaping,
            map.map_or(std::ptr::null(), |v| v.as_ptr()),
            map.map_or(0, |v| v.len()),
            strength,
            &mut ptr,
        )
    };
    if ptr.is_null() {
        return Err("WebP 编码失败".into());
    }
    // SAFETY: the writer returned one buffer of n initialized bytes. Copy
    // without keeping a reference across the matching WebPFree.
    let mut result = Vec::new();
    let reserved = result.try_reserve_exact(n);
    unsafe {
        if reserved.is_ok() {
            result.extend_from_slice(std::slice::from_raw_parts(ptr, n));
        }
        WebPFree(ptr.cast());
    }
    reserved.map_err(|_| "WebP 编码缓冲区不足")?;
    Ok(result)
}

pub(super) fn decode(data: &[u8], w: u32, h: u32) -> Result<RgbaImage, String> {
    if !(1..=16383).contains(&w) || !(1..=16383).contains(&h) {
        return Err("WebP 尺寸超出范围".into());
    }
    // SAFETY: inspect the input slice first, before allocating for untrusted dimensions.
    if unsafe { milc_webp_matches(data.as_ptr(), data.len(), w as i32, h as i32) } == 0 {
        return Err("WebP 头无效或尺寸与文件表不符".into());
    }
    let size = w as usize * h as usize * 4;
    let mut px = Vec::new();
    px.try_reserve_exact(size)
        .map_err(|_| "WebP 解码缓冲区不足")?;
    px.resize(size, 0);
    // SAFETY: the output is an independent, initialized RGBA slice of exactly size bytes.
    if unsafe {
        milc_webp_decode(
            data.as_ptr(),
            data.len(),
            w as i32,
            h as i32,
            px.as_mut_ptr(),
            size,
        )
    } == 0
    {
        return Err("WebP 解码失败".into());
    }
    Ok(RgbaImage { w, h, px })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> RgbaImage {
        let (w, h) = (79, 65);
        let mut px = vec![0; w * h * 4];
        for (i, p) in px.chunks_exact_mut(4).enumerate() {
            let x = i % w;
            let y = i / w;
            let v = if x < 32 {
                (x + y) as u8
            } else {
                (x * y + 19 * x + 7 * y) as u8
            };
            p.copy_from_slice(&[v, (v / 2).wrapping_add(y as u8), 255 - v, 255]);
        }
        RgbaImage {
            w: w as u32,
            h: h as u32,
            px,
        }
    }

    #[test]
    fn reject_malformed_control_and_buffers() {
        let mut img = sample();
        for t in [
            Trial::Segments(&[]),
            Trial::Segments(&[0; 24]),
            Trial::Segments(&[1; 26]),
            Trial::Weighted(&[4; 25], 18),
            Trial::Weighted(&[2; 25], 41),
        ] {
            assert!(encode(&img, 80, 6, false, t).is_err());
        }
        assert!(encode(&img, 80, 6, true, Trial::Segments(&[1; 25])).is_err());
        let frame = encode(&img, 80, 6, false, Trial::Standard).unwrap();
        assert!(decode(&frame, 78, 65).is_err());
        assert!(decode(&frame, 79, 0).is_err());
        assert!(decode(&frame, 16384, 1).is_err());
        assert!(decode(&[], 79, 65).is_err());
        assert!(decode(&frame[..frame.len() / 2], 79, 65).is_err());
        img.px.pop();
        assert!(encode(&img, 80, 6, false, Trial::Standard).is_err());
    }

    #[test]
    fn controls_are_local_and_do_not_leak_between_encoders() {
        let img = sample();
        let run = |trial| encode(&img, 80, 6, false, trial).unwrap();
        let base = run(Trial::Standard);
        assert_eq!(base, run(Trial::Weighted(&[0; 25], 18)));
        assert_eq!(base, run(Trial::Segments(&[1; 25])));
        let mut map = [0; 25];
        for i in (3..25).step_by(5) {
            map[i] = 2;
        }
        let weighted = run(Trial::Weighted(&map, 18));
        let segments = run(Trial::Segments(&[3; 25]));
        assert_ne!(base, weighted);
        assert_ne!(base, segments);
        assert_ne!(weighted, run(Trial::Weighted(&[2; 25], 18)));
        for b in [&weighted, &segments] {
            assert_eq!(decode(b, 79, 65).unwrap().px.len(), img.px.len());
        }
        std::thread::scope(|scope| {
            for (mode, expected) in [
                (Trial::Weighted(&map, 18), &weighted),
                (Trial::Segments(&[3; 25]), &segments),
                (Trial::Standard, &base),
            ] {
                scope.spawn(move || {
                    for _ in 0..4 {
                        assert_eq!(&run(mode), expected);
                    }
                });
            }
        });
    }

    #[test]
    fn exact_webp_keeps_hidden_colours() {
        let mut img = sample();
        for (i, p) in img.px.chunks_exact_mut(4).enumerate() {
            p[3] = [0, 17, 255][i % 3];
        }
        let frame = encode(&img, 75, 4, true, Trial::Standard).unwrap();
        assert_eq!(decode(&frame, img.w, img.h).unwrap().px, img.px);
    }
}
