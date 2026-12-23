//! 临时计时：测量读文件+解码、PNG 拆分、PNG 编码各自的耗时。
use milc::imageio::{decode_8bit, encode_png, pixel_format};
use milc::pngbytes::Splitter;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let dir = PathBuf::from(std::env::args().nth(1).unwrap());
    let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()?.file_name().into_string().ok()).collect();
    names.sort();
    let mut bytes_all = Vec::new();
    let t0 = Instant::now();
    for n in &names {
        if pixel_format(n) == Some(image::ImageFormat::Png) {
            bytes_all.push(std::fs::read(dir.join(n)).unwrap());
        }
    }
    println!("读文件 {} 个: {:.2}s", bytes_all.len(), t0.elapsed().as_secs_f64());

    let t0 = Instant::now();
    let imgs: Vec<_> = bytes_all.iter().map(|b| decode_8bit(b, image::ImageFormat::Png)).collect();
    let n = imgs.iter().filter(|i| i.is_some()).count();
    println!("PNG 解码 {n} 张: {:.2}s", t0.elapsed().as_secs_f64());

    let t0 = Instant::now();
    let mut sp = Splitter::new();
    let mut ok = 0;
    for b in &bytes_all {
        if sp.add(b).is_some() {
            ok += 1;
        }
    }
    let (s, t) = sp.finish();
    println!("PNG 拆分 {ok} 张: {:.2}s (STRU {} B, TOKN {} B)", t0.elapsed().as_secs_f64(), s.len(), t.len());

    let t0 = Instant::now();
    let mut total = 0usize;
    for img in imgs.iter().flatten() {
        total += encode_png(img).unwrap().len();
    }
    println!("PNG 编码 {n} 张: {:.2}s ({} B)", t0.elapsed().as_secs_f64(), total);
}
