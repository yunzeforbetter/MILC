//! 命令行入口：
//!   milc-cli compress <目录或文件> <输出.imgp> [--auto] [--level visual|pixel|bytes|lossy] [--quality 0..100 | --target-percent 1..100] [--threads N] [--pattern auto|off] [--no-verify]
//!   milc-cli decompress <输入.imgp> <输出目录>

use milc::container::{compress_with_target, decompress, human, max_threads, Level};
use milc::job::{Job, Speed, LossyCodec, WebpMethod};
use std::path::Path;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!(
        "用法:\n  milc-cli pixpack --help\n  milc-cli compress <目录或文件> <输出.imgp> [--auto] [--level visual|pixel|bytes|lossy] [--quality 0..100 | --target-percent 1..100] [--threads N] [--pattern auto|off] [--no-verify]\n  milc-cli decompress <输入.imgp> <输出目录> [--memory-mib N]\n\n\
         --level bytes|pixel|visual|lossy  默认 bytes，逐字节恢复原文件，其他档位可能重新编码。\n\
         --quality Q  有损质量，默认 80，越大画质越高。100 仍是有损模式。\n\
         --target-percent P  有损归档最多占原文件总字节数的 P%，未达标时返回错误。\n\
         --auto  与图形界面相同的自动档位，不与单项算法开关混用。省略时沿用原命令行行为。\n\
         --speed fast|balanced|high|max  极速/均衡（默认）/高压缩/极限\n\
         --memory-mib N  内存规划预算 512–65536，默认自动\n\
         --block-mib N  每块输入上限 1–256，默认 128，受预算限制\n\
         --gradient-replay  文件字节无损非极速档试压渐变 PNG 可逆重建，需配套解压器\n\
         --shared-bases  文件字节无损的均衡或极限档试压跨图模板、局部颜色回归、PNG 匹配决策和 TGA 通道分离。极限档额外比较整块编码体积\n\
         --adaptive  文件极限档按组调节试压量，自动开启共享，可能略大于完整搜索\n\
         --classic-pixel  像素极限档使用原预测器，降低解码耗时\n\
         --lossy-codec webp|auto|avif|jxl  默认 webp，完整构建支持照片择优\n\
         --webp-method 4|6|auto  默认 6，auto 对小图或有透明度的图片用 4\n\
         --local-quality  有损按质量模式，比较 WebP 局部预处理和宏块码率控制\n\
         --local-fast  启用局部快速搜索，仅做最多两次宏块码率试压\n\
         --shared-textures  有损按质量模式，比较跨图颜色和透明纹理字典，命中时需要新版解压\n\
         --detail-fast  自动启用细节预测，抽样选码并在混合分片试验逐图切换，可能错过最小包\n\
         --detail-pixels  均衡档文件字节无损或像素无损额外试压细节预测，需新版解压器\n\
         --source-textures  在像素无损或按质量有损模式下，额外试压原始 PNG 图集 RGBA 字典\n\
         --rgb-textures  包含共享纹理，试压跨图 RGB、形状索引与换色表，命中时需新版解压器\n\
         --photo-max  开启照片深度试压，额外比较慢速 AVIF 与 JPEG XL，不能与 --photo-fast 同用\n\
         --photo-fast  开启照片试压并缩短搜索，保留画质检查。可能错过更小的候选\n\
         --photo-rd  默认 WebP 基准下试压两种 AVIF 采样，JPEG 原件试可逆转码。仅完整构建按质量有损，较慢\n\
         --joint-rd  完整构建，有损按质量模式，按图集联合分配 WebP 码率\n\
         --target-bytes N  有损归档总字节上限，与比例和质量互斥\n\
         --alpha-error 0..127  有损透明度最大绝对误差，默认 0，保留全透明及全不透明端点\n\
         --min-s2 0..100  完整构建逐图检查最低 SSIMULACRA2，无法满足时保留原图\n\
         --context-mix / --wavelet  文件或像素高压缩及极限档额外试压上下文混合或可逆小波\n\
         --local-bands  文件或像素极限档试压局部子带，需配套新版解压\n\
         --deflate-replay  文件极限档试压 PNG 原始 Deflate 参数回放，选中扩展参数时需新版解压\n\
         --texture-mode dictionary|nonlocal|deep|auto|pretrained|distribution|atlas|conditional  极限档依次加入稀疏字典、非局部、深度条件、区域择优、离线预训练、像素分布、图集整数流、因果颜色表实验，含小波包自动比较\n\
         --packet-mode auto|shared|tree|joint  极限档自动择优、跨图系数、小波包或联合，含局部子带候选\n\
         --jpeg-xl  文件档尝试可逆转码 JPEG，要求完整构建解压\n\
         --gpu  使用 CUDA 批量计算特征距离及离线模型推理，失败时回退 CPU\n\
         --resume / --no-resume  自动续压（默认）或使用新临时文件\n\
         --threads N  并行码流上限（默认 {}，受预算限制）",
        max_threads()
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("pixpack") {
        let status = std::env::current_exe().and_then(|exe| {
            let tool = exe.with_file_name(format!("milc-pixpack{}", std::env::consts::EXE_SUFFIX));
            std::process::Command::new(tool).args(&args[1..]).status()
        });
        return match status {
            Ok(status) if status.success() => ExitCode::SUCCESS,
            Ok(_) => ExitCode::FAILURE,
            Err(err) => {
                eprintln!("请将 milc-pixpack 放在 milc-cli 同目录。{err}");
                ExitCode::FAILURE
            }
        };
    }
    let mut job = Job::new();
    job.speed = Speed::Balanced;
    let result = match args.first().map(String::as_str) {
        Some("compress") if args.len() >= 3 => {
            let mut level = Level::Bytes;
            let mut verify = true;
            let mut quality = None;
            let mut target = None;
            let auto = args[3..].iter().any(|arg| arg == "--auto");
            let mut threads = None;
            let mut i = 3;
            while i < args.len() {
                let flag = args[i].as_str();
                if auto && !matches!(flag,
                    "--auto" | "--level" | "--speed" | "--quality" | "--target-percent" | "--target-bytes"
                    | "--min-s2" | "--alpha-error" | "--threads" | "--memory-mib" | "--block-mib"
                    | "--resume" | "--no-resume" | "--no-verify"
                ) {
                    eprintln!("--auto 不支持选项 {flag}，如需手动指定算法请去掉 --auto");
                    return ExitCode::FAILURE;
                }
                match flag {
                    "--auto" => (),
                    "--level" => {
                        let Some(l) = args.get(i + 1).and_then(|s| Level::parse(s)) else {
                            return usage();
                        };
                        level = l;
                        i += 1;
                    }
                    "--quality" | "--target-percent" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<u8>().ok()) else {
                            return usage();
                        };
                        if args[i] == "--quality" {
                            quality = Some(n);
                        } else {
                            target = Some(n);
                        }
                        i += 1;
                    }
                    "--speed" => {
                        job.speed = match args.get(i + 1).map(String::as_str) {
                            Some("fast") => Speed::Fast,
                            Some("balanced") => Speed::Balanced,
                            Some("high") => Speed::High,
                            Some("max") => Speed::Max,
                            _ => return usage(),
                        };
                        i += 1;
                    }
                    "--memory-mib" | "--block-mib" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            return usage();
                        };
                        if args[i] == "--memory-mib" {
                            job.memory_mib = n;
                        } else {
                            job.block_mib = n;
                        }
                        i += 1;
                    }
                    "--gpu" => job.matcher = Some(milc::cuda::Cuda::batched()),
                    "--shared-bases" => job.shared_bases = true,
                    "--gradient-replay" => job.gradient_replay = true,
                    "--local-quality" => job.local_quality = true,
                    "--shared-textures" => job.shared_textures = true,
                    "--detail-pixels" => job.detail_pixels = true,
                    "--detail-fast" => {
                        job.detail_pixels = true;
                        job.detail_fast = true;
                    }
                    "--source-textures" => job.source_textures = true,
                    "--rgb-textures" => {
                        job.shared_textures = true;
                        job.rgb_textures = true;
                    }
                    "--joint-rd" => job.joint_rd = true,
                    "--photo-rd" => job.photo_rd = true,
                    "--photo-max" => {
                        job.photo_rd = true;
                        job.photo_max = true;
                    }
                    "--photo-fast" => {
                        job.photo_rd = true;
                        job.photo_fast = true;
                    }
                    "--local-fast" => { job.local_quality = true; job.local_fast = true; },
                    "--adaptive" => {job.adaptive = true; job.shared_bases = true;},
                    "--lossy-codec" => {
                        job.lossy_codec = match args.get(i+1).map(String::as_str) {
                            Some("webp") => LossyCodec::Webp,
                            Some("auto") => LossyCodec::Auto,
                            Some("avif") => LossyCodec::Avif,
                            Some("jxl") => LossyCodec::Jxl,
                            _ => return usage(),
                        };
                        i += 1;
                    }
                    "--webp-method" => {
                        job.webp_method = match args.get(i+1).map(String::as_str) {
                            Some("auto") => WebpMethod::Auto,
                            Some("4") => WebpMethod::Fast,
                            Some("6") => WebpMethod::Thorough,
                            _ => return usage(),
                        };
                        i += 1;
                    }
                    "--target-bytes" => {
                        let Some(n)=args.get(i+1).and_then(|s|s.parse::<u64>().ok()).filter(|&x|x>0) else {return usage()};
                        job.target_bytes=Some(n);
                        i+=1;
                    }
                    "--alpha-error" => {
                        let Some(v)=args.get(i+1).and_then(|s|s.parse::<u8>().ok()).filter(|&v|v<=127) else {return usage()};
                        job.alpha_error=v;
                        i+=1;
                    }
                    "--min-s2" => {
                        let Some(v)=args.get(i+1).and_then(|x|x.parse::<u8>().ok()).filter(|&q|q<=100) else {return usage()};
                        i+=1;
                        job.min_s2=Some(v);
                    }
                    "--context-mix" => job.context_mix = true,
                    "--wavelet" => job.wavelet = true,
                    "--local-bands" => job.local_bands = true,
                    "--deflate-replay" => job.deflate_replay = true,
                    "--texture-mode" => {
                        use milc::job::TextureMode;
                        job.texture_mode = match args.get(i + 1).map(String::as_str) {
                            Some("dictionary") => TextureMode::Dictionary,
                            Some("nonlocal") => TextureMode::Nonlocal,
                            Some("deep") => TextureMode::Deep,
                            Some("pretrained") => TextureMode::Pretrained,
                            Some("distribution") => TextureMode::Distribution,
                            Some("atlas") => TextureMode::Atlas,
                            Some("conditional") => TextureMode::Conditional,
                            Some("auto") => TextureMode::Auto,
                            _ => return usage(),
                        };
                        i += 1;
                    }
                    "--packet-mode" => {
                        use milc::job::PacketMode;
                        job.packet_mode = match args.get(i + 1).map(String::as_str) {
                            Some("shared") => PacketMode::Shared,
                            Some("tree") => PacketMode::Tree,
                            Some("joint") => PacketMode::Joint,
                            Some("auto") => PacketMode::Auto,
                            _ => return usage(),
                        };
                        i += 1;
                    }
                    "--jpeg-xl" => job.jpeg_xl = true,
                    "--classic-pixel" => job.classic_pixel = true,
                    "--resume" => job.no_resume = false,
                    "--no-resume" => job.no_resume = true,
                    "--threads" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            return usage();
                        };
                        threads = Some(n);
                        i += 1;
                    }
                    "--pattern" => {
                        match args.get(i + 1).map(String::as_str) {
                            Some("auto") => job.set_patterns(true),
                            Some("off") => job.set_patterns(false),
                            _ => return usage(),
                        }
                        i += 1;
                    }
                    "--no-verify" => verify = false,
                    _ => return usage(),
                }
                i += 1;
            }
            if job.shared_bases && (level != Level::Bytes || !matches!(job.speed, Speed::Balanced | Speed::Max)) {
                eprintln!("--shared-bases 需要 --level bytes 且 --speed 为 balanced 或 max");
                return usage();
            }
            if (quality.is_some() || target.is_some()) && level.quality().is_none() {
                eprintln!("--quality 和 --target-percent 需配合 --level lossy");
                return usage();
            }
            if let Some(q) = quality {
                if target.is_some() || job.target_bytes.is_some() {
                    return usage();
                }
                level = Level::Lossy(q);
            }
            let threads = threads.unwrap_or_else(|| if auto { job.speed.preset_threads() } else { max_threads() });
            if auto {
                let mut preset = Job::preset(level, job.speed, target.is_some() || job.target_bytes.is_some());
                preset.target_bytes = job.target_bytes;
                preset.min_s2 = job.min_s2;
                preset.alpha_error = job.alpha_error;
                preset.memory_mib = job.memory_mib;
                preset.block_mib = job.block_mib;
                preset.no_resume = job.no_resume;
                job = preset;
            }
            compress_with_target(Path::new(&args[1]), Path::new(&args[2]), level, verify, threads.clamp(1, 64), target, &job).map(|s| {
                println!("level={}",s.level.label());
                if let Some(q) = s.level.quality() {
                    println!("quality={q} archive_percent={:.2}%", 100.0 * s.output_bytes as f64 / s.input_bytes.max(1) as f64);
                }
                println!(
                    "files={} coded={} raw={} shards={} input={} output={} ratio={:.4} time={:.1}s png(zlib={} modeled={} raw_zlib={}) verify={}",
                    s.files, s.coded, s.raw, s.shards, s.input_bytes, s.output_bytes, s.ratio(), s.elapsed.as_secs_f64(),
                    s.png.zlib, s.png.modeled, s.png.raw_zlib,
                    s.verify.map_or("skipped".to_string(), |d| format!("ok {:.1}s", d.as_secs_f64()))
                );
            })
        }
        Some("decompress") if args.len() == 3 || args.len() == 5 => {
            if args.len() == 5 {
                let Some(n) = args[4]
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (512..=65536).contains(n))
                else {
                    return usage();
                };
                if args[3] != "--memory-mib" {
                    return usage();
                }
                job.memory_mib = n;
            }
            decompress(Path::new(&args[1]), Path::new(&args[2]), &job).map(|x| {
                println!(
                    "level={} files={} bytes={} ({}) time={:.1}s",
                    x.level.label(),
                    x.files,
                    x.bytes,
                    human(x.bytes),
                    x.elapsed.as_secs_f64()
                )
            })
        }
        _ => return usage(),
    };
    for line in job.take_logs() {
        eprintln!("{line}");
    }
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("错误：{e}");
            ExitCode::FAILURE
        }
    }
}
