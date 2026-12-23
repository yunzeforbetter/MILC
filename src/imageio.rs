//! 图片读写：仅对无损格式（PNG/BMP/TGA）的 8 位图像做像素编码，其余文件由调用方原样存储。

use crate::RgbaImage;
use image::codecs::png::{CompressionType, FilterType, PngDecoder, PngEncoder};
use image::{ColorType, ExtendedColorType, ImageEncoder, ImageFormat};

/// 按扩展名判断是否可做像素编码。
pub fn pixel_format(name: &str) -> Option<ImageFormat> {
    let ext = name.rsplit('.').next()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some(ImageFormat::Png),
        "bmp" => Some(ImageFormat::Bmp),
        "tga" => Some(ImageFormat::Tga),
        _ => None,
    }
}

/// 解码为 RGBA8；16 位/浮点等非 8 位图像返回 None（转 8 位会丢信息）。
pub fn decode_8bit(bytes: &[u8], format: ImageFormat) -> Option<RgbaImage> {
    let img = if format == ImageFormat::Png {
        // Avoid inflating an entire 16-bit image only to discard it below.
        if bytes.get(24) == Some(&16) && peek_dims(bytes, format).is_some() {
            return None;
        }
        let decoder = PngDecoder::with_limits(std::io::Cursor::new(bytes), image::Limits::default()).ok()?;
        // 静态像素编码无法表示后续帧，将 APNG 交给原文件通道。
        if decoder.is_apng().ok()? {
            return None;
        }
        image::DynamicImage::from_decoder(decoder).ok()?
    } else {
        image::load_from_memory_with_format(bytes, format).ok()?
    };
    match img.color() {
        ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8 => {}
        _ => return None,
    }
    let rgba = img.into_rgba8();
    Some(RgbaImage { w: rgba.width(), h: rgba.height(), px: rgba.into_raw() })
}

/// 只从文件头推断尺寸，不解码像素；头部不完整或格式无法识别时返回 None。
///
/// 用于分片规划：先扫一遍尺寸再决定每张图进哪一片，避免为了拿尺寸而解码整批图片。
pub fn peek_dims(bytes: &[u8], format: ImageFormat) -> Option<(u32, u32)> {
    match format {
        ImageFormat::Png => {
            let head = bytes.get(..24)?;
            (head[..8] == [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a] && &head[12..16] == b"IHDR")
                .then(|| (u32::from_be_bytes(head[16..20].try_into().unwrap()), u32::from_be_bytes(head[20..24].try_into().unwrap())))
                .filter(|&(w, h)| w > 0 && h > 0)
        }
        ImageFormat::Bmp => {
            let head = bytes.get(..26)?;
            if &head[..2] != b"BM" {
                return None;
            }
            let w = i32::from_le_bytes(head[18..22].try_into().unwrap()).unsigned_abs();
            let h = i32::from_le_bytes(head[22..26].try_into().unwrap()).unsigned_abs();
            (w > 0 && h > 0).then_some((w, h))
        }
        ImageFormat::Tga => {
            let head = bytes.get(..18)?;
            let w = u16::from_le_bytes(head[12..14].try_into().unwrap()) as u32;
            let h = u16::from_le_bytes(head[14..16].try_into().unwrap()) as u32;
            (w > 0 && h > 0).then_some((w, h))
        }
        _ => None,
    }
}

/// 完全透明像素的 RGB 置 0（视觉无损档的规范化）。
pub fn canonicalize(img: &mut RgbaImage) {
    for p in img.px.chunks_exact_mut(4) {
        if p[3] == 0 {
            p[0] = 0;
            p[1] = 0;
            p[2] = 0;
        }
    }
}

/// 编码为 PNG；全不透明时写 RGB，否则写 RGBA。
pub fn encode_png(img: &RgbaImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let enc = PngEncoder::new_with_quality(&mut out, CompressionType::Best, FilterType::Adaptive);
    let opaque = img.px.chunks_exact(4).all(|p| p[3] == 255);
    let result = if opaque {
        let rgb: Vec<u8> = img.px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        enc.write_image(&rgb, img.w, img.h, ExtendedColorType::Rgb8)
    } else {
        enc.write_image(&img.px, img.w, img.h, ExtendedColorType::Rgba8)
    };
    result.map_err(|e| format!("PNG 编码失败：{e}"))?;
    Ok(out)
}
