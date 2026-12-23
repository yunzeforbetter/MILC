//! 诊断工具：列出无法用经典 zlib 参数重建的 PNG 及其压缩流特征，用于排查 PNG 字节级还原的失败原因。
//! 用法：pngdiag <目录>
fn main() {
    let dir = std::env::args().nth(1).expect("用法: pngdiag <目录>");
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
    names.sort();
    for p in names {
        let f = std::fs::read(&p).unwrap();
        let mut sp = milc::pngbytes::Splitter::new();
        if sp.add(&f).is_none() { continue; }
        if sp.stats.zlib > 0 { continue; }
        println!("{} | {}", p.file_name().unwrap().to_string_lossy(), milc::pngbytes::diagnose(&f).unwrap_or_default());
    }
}
