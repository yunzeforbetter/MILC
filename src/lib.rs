//! MILC 多图编解码库：像素级上下文混合编码（pixcodec）、PNG 字节级重建（pngbytes）、归档格式（container）。

pub mod ac;
pub mod container;
pub mod cuda;
pub mod imageio;
pub mod job;
mod lossy;
mod native;
pub use native::AVAILABLE as NATIVE_CODECS;
pub mod pixcodec;
mod prior;
pub mod rans;
pub mod pngbytes;

/// 8 位 RGBA 图像，像素按行优先、每像素 4 字节存放。
#[derive(Clone)]
pub struct RgbaImage {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
}
