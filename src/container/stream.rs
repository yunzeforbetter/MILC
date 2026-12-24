//! MILC3. Independent 16-bit PNG frames can share a bounded worker window.
//! Each record is length, SHA-256 of source manifest, SHA-256 of record, payload.
//! The footer binds record offsets and digests in order, including the header.
use super::*;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom};
use std::ops::Range;
use tempfile::NamedTempFile;

mod planes;

pub(super) const MAGIC3: &[u8; 5] = b"MILC3";
const MIB: u64 = 1 << 20;
const LIMIT: u64 = 512 * MIB;
const HEADER: usize = 10;
const FRAME: u64 = 72;
const END: &[u8; 8] = b"END13IDX";
type Hash = [u8; 32];
fn err(e: std::io::Error) -> String {
    format!("归档读写失败：{e}")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_gradient_respects_block_cap_and_memory() {
        let temp = tempfile::tempdir().unwrap();
        let names = vec!["sample.png".to_string()];
        let mut header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        header.extend_from_slice(&2047u32.to_be_bytes());
        header.extend_from_slice(&2046u32.to_be_bytes());
        header.extend_from_slice(&[16, 6, 0, 0, 0]);
        header.extend_from_slice(&crc32fast::hash(&header[12..]).to_be_bytes());
        header.extend_from_slice(b"\0\0\0\x02IDAT\x78\x01");
        let path = temp.path().join(&names[0]);
        fs::write(&path, header).unwrap();
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(21 * MIB).unwrap();
        let mut job = Job::new();
        job.memory_mib = 512;
        job.speed = Speed::Max;
        let plan = |job: &Job| layout(temp.path(), &names, Level::Bytes, 1, job).unwrap();
        assert!(plan(&job).plans[0].slice);
        job.gradient_replay = true;
        let selected = plan(&job);
        assert_eq!(selected.plans.len(), 1);
        assert!(selected.plans[0].plane_memory > 0);
        assert!(selected.plans[0].bytes > selected.ordinary_limit);
        job.block_mib = 16;
        assert!(plan(&job).plans[0].slice);
        job.block_mib = 128;
        f.set_len(120 * MIB).unwrap();
        assert!(plan(&job).plans[0].slice);
    }

    fn fast_job() -> Job {
        let mut job = Job::new();
        job.speed = Speed::Fast;
        job.block_mib = 1;
        job.memory_mib = 512;
        job
    }
    #[test]
    fn resume_rechecks_bytes_torn_tail_and_duplicate_references() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();
        let file = src.join("res.imgp");
        let job = fast_job();
        for (n, b) in [("a", 4), ("b", 4), ("c", 5)] {
            fs::write(src.join(n), vec![b; 690000]).unwrap();
        }
        compress(&src, &file, Level::Bytes, true, 8, &job).unwrap();
        assert!(job
            .take_logs()
            .iter()
            .any(|s| s.contains("跨块复用 1 个文件")));
        let bytes = fs::read(&file).unwrap();
        assert_eq!(peek_level(&file).unwrap(), Level::Bytes);
        let out = dir.path().join("out");
        assert_eq!(decompress(&file, &out, &job).unwrap().files, 3);
        assert_eq!(fs::read(out.join("b")).unwrap(), vec![4; 690000]);
        fs::write(partial(&file), &bytes[..bytes.len() - 3 * 40 - 48 - 1]).unwrap();
        compress(&src, &file, Level::Bytes, true, 8, &job).unwrap();
        assert!(job.take_logs().iter().any(|s| s.contains("复用 2 块")));
        assert_eq!(fs::read(&file).unwrap(), bytes);
        fs::write(partial(&file), &bytes).unwrap();
        fs::write(src.join("b"), vec![8; 690000]).unwrap();
        compress(&src, &file, Level::Bytes, true, 8, &job).unwrap();
        assert!(job.take_logs().iter().any(|s| s.contains("复用 1 块")));
        decompress(&file, &out, &job).unwrap();
        assert_eq!(fs::read(out.join("b")).unwrap(), vec![8; 690000]);
        fs::write(partial(&file), b"not an archive").unwrap();
        let keep = fs::read(&file).unwrap();
        assert!(compress(&src, &file, Level::Bytes, true, 8, &job).is_err());
        assert_eq!(fs::read(&file).unwrap(), keep);
        assert_eq!(fs::read(partial(&file)).unwrap(), b"not an archive");
    }
    #[test]
    fn detail_prediction_isolates_resume() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir(&src).unwrap();
        for i in 0..2 {
            fs::write(src.join(i.to_string()), vec![i as u8; 600_000]).unwrap();
        }
        let file = dir.path().join("out.imgp");
        let mut job = fast_job();
        job.speed = Speed::Balanced;
        for (detail, fast, reused) in [(false, false, 0), (true, false, 0), (true, false, 2),
            (true, true, 0), (true, true, 2), (true, false, 0), (false, false, 0)] {
            job.detail_pixels = detail;
            job.detail_fast = fast;
            compress(&src, &file, Level::Pixel, true, 1, &job).unwrap();
            let logs = job.take_logs();
            assert!(logs.iter().any(|s| s.contains(&format!("复用 {reused} 块"))), "{logs:?}");
            fs::copy(&file, partial(&file)).unwrap();
        }
    }
    #[test]
    fn local_quality_isolates_resume_and_rejects_budgets() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir(&src).unwrap();
        for i in 0..2 {
            fs::write(src.join(i.to_string()), vec![i as u8; 600_000]).unwrap();
        }
        let file = dir.path().join("out.imgp");
        let mut job = fast_job();
        let level = Level::Lossy(80);
        for (local, fast, reused) in [(false,false,0), (true,false,0), (true,false,2),
            (true,true,0), (true,true,2), (true,false,0), (false,false,0)] {
            job.local_quality = local;
            job.local_fast = fast;
            compress(&src, &file, level, true, 1, &job).unwrap();
            let logs = job.take_logs();
            assert!(logs.iter().any(|s| s.contains(&format!("复用 {reused} 块"))), "{logs:?}");
            fs::copy(&file, partial(&file)).unwrap();
        }
        job.local_quality = true;
        let previous = fs::read(&file).unwrap();
        assert!(compress(&src,&file,Level::Bytes,true,1,&job).is_err());
        assert!(compress_with_target(&src,&file,level,true,1,Some(50),&job).is_err());
        job.target_bytes = Some(99999);
        assert!(compress(&src,&file,level,true,1,&job).is_err());
        assert_eq!(previous,fs::read(&file).unwrap());
    }

    #[test]
    fn photo_rd_separates_resume_and_rejects_incompatible_modes() {
        let dir=tempfile::tempdir().unwrap();
        let src=dir.path().join("src");
        fs::create_dir(&src).unwrap();
        // A single unsliced block uses the non-resumable legacy writer.
        // Force two blocks and exercise the invalid-JPEG fallback as well.
        fs::write(src.join("bad.jpg"), vec![17; 600_000]).unwrap();
        fs::write(src.join("second.bin"), vec![23; 600_000]).unwrap();
        let file=dir.path().join("photos.imgp");
        let level=Level::Lossy(80);
        let mut job=fast_job();
        job.photo_rd=true;
        for other in [Level::Bytes,Level::Pixel,Level::Visual] {
            assert!(compress(&src,&file,other,true,1,&job).is_err());
        }
        assert!(compress_with_target(&src,&file,level,true,1,Some(75),&job).is_err());
        job.lossy_codec=crate::job::LossyCodec::Auto;
        assert!(compress(&src,&file,level,true,1,&job).is_err());
        job.lossy_codec=crate::job::LossyCodec::Webp;
        if !crate::NATIVE_CODECS {
            assert!(compress(&src,&file,level,true,1,&job).is_err());
            return;
        }
        job.photo_rd = false;
        job.photo_fast = true;
        assert!(compress(&src, &file, level, true, 1, &job).is_err());
        job.photo_max = true;
        assert!(compress(&src, &file, level, true, 1, &job).is_err());
        job.photo_rd = true;
        assert!(compress(&src, &file, level, true, 1, &job).is_err());
        job.photo_max = false;
        for (active, fast, reused) in [
            (false, false, 0), (true, false, 0), (true, false, 2),
            (true, true, 0), (true, true, 2), (true, false, 0), (false, false, 0)
        ] {
            job.photo_rd = active;
            job.photo_fast = fast;
            compress(&src,&file,level,true,1,&job).unwrap();
            let logs=job.take_logs();
            assert!(logs.iter().any(|s|s.contains(&format!("复用 {reused} 块"))),"{logs:?}");
            fs::copy(&file,partial(&file)).unwrap();
        }
        job.photo_rd=true;
        for (max,reuse) in [(false,0),(true,0),(true,2),(false,0)] {
            job.photo_max=max;
            compress(&src,&file,level,true,1,&job).unwrap();
            assert!(job.take_logs().iter().any(|s|s.contains(&format!("复用 {reuse} 块"))));
            fs::copy(&file,partial(&file)).unwrap();
        }
    }
    #[test]
    fn atlas_options_isolate_blocks_and_reject_wrong_levels() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir(&src).unwrap();
        for k in 0..2 {
            fs::write(src.join(k.to_string()), vec![k as u8;600_000]).unwrap();
        }
        let path = dir.path().join("test.imgp");
        let mut job = fast_job();
        let level = Level::Lossy(80);
        job.rgb_textures = true;
        assert!(compress(&src,&path,level,true,1,&job).is_err());
        for (shared, rgb, joint, reused) in [
                (false,false,false,0), (true,false,false,0), (true,false,false,2),
                (true,true,false,0), (true,true,false,2), (true,false,false,0),
                (true,false,true,0), (false,false,true,0), (false,false,false,0)] {
            job.shared_textures = shared;
            job.rgb_textures = rgb;
            job.joint_rd = joint;
            if joint && !crate::NATIVE_CODECS {
                assert!(compress(&src, &path, level, true, 1, &job).is_err());
                continue;
            }
            compress(&src, &path, level, true, 1, &job).unwrap();
            let logs = job.take_logs();
            assert!(logs.iter().any(|s|s.contains(&format!("复用 {reused} 块"))),"{logs:?}");
            fs::copy(&path,partial(&path)).unwrap();
        }
        let original=fs::read(&path).unwrap();
        for (shared,rgb,joint) in [(true,false,false),(true,true,false),(false,false,true)] {
            job.shared_textures=shared;
            job.rgb_textures=rgb;
            job.joint_rd=joint;
            job.target_bytes=None;
            for mode in [Level::Visual,Level::Pixel,Level::Bytes] {
                assert!(compress(&src,&path,mode,true,1,&job).is_err());
            }
            assert!(compress_with_target(&src,&path,level,true,1,Some(80),&job).is_err());
            job.target_bytes=Some(4000);
            assert!(compress(&src,&path,level,true,1,&job).is_err());
        }
        assert_eq!(fs::read(&path).unwrap(),original);
    }
    #[test]
    fn resume_separates_texture_depth_and_replay() {
        use crate::job::TextureMode::*;
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir(&src).unwrap();
        for i in 0..2 {
            fs::write(src.join(i.to_string()), vec![i as u8; 600_000]).unwrap();
        }
        let file = dir.path().join("file.imgp");
        let mut job = fast_job();
        job.speed = Speed::Max;
        job.packet_mode = crate::job::PacketMode::Auto;
        for (mode, replay, reused) in [
            (Off, false, 0), (Auto, false, 0), (Auto, false, 2),
            (Auto, true, 0), (Pretrained, true, 0), (Pretrained, true, 2),
            (Distribution, true, 0), (Atlas, true, 0), (Atlas, true, 2),
            (Deep, true, 0), (Nonlocal, true, 0),
            (Dictionary, true, 0), (Off, true, 0), (Off, true, 2),
        ] {
            job.texture_mode = mode;
            job.deflate_replay = replay;
            compress(&src, &file, Level::Bytes, true, 1, &job).unwrap();
            let logs = job.take_logs();
            assert!(logs.iter().any(|s| s.contains(&format!("复用 {reused} 块"))), "{logs:?}");
            fs::copy(&file, partial(&file)).unwrap();
        }
    }

    #[test]
    fn large_slices_corrupt_data_and_index() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("large.bin");
        let mut v = vec![0; 2100000];
        v[2030768] = 27;
        fs::write(&src, &v).unwrap();
        let file = dir.path().join("file.imgp");
        let mut job = fast_job();
        job.no_resume = true;
        compress(&src, &file, Level::Bytes, true, 4, &job).unwrap();
        let out = dir.path().join("out");
        assert_eq!(decompress(&file, &out, &job).unwrap().bytes, v.len() as u64);
        assert_eq!(fs::read(out.join("large.bin")).unwrap(), v);
        let original = fs::read(&file).unwrap();
        for at in [
            HEADER + FRAME as usize + 6,
            original.len() - 60,
            original.len() - 1,
        ] {
            let mut bad = original.clone();
            bad[at] ^= 16;
            fs::write(&file, bad).unwrap();
            assert!(decompress(&file, &out, &job).is_err());
            assert_eq!(fs::read(out.join("large.bin")).unwrap(), v);
        }
    }
    #[test]
    fn all_quick_levels_and_extreme_dimension_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir(&src).unwrap();
        let img = RgbaImage {
            w: 143,
            h: 127,
            px: (0..143 * 127 * 4)
                .map(|i| {
                    if i % 19 == 0 {
                        0
                    } else {
                        (i * 33 + i / 78) as u8
                    }
                })
                .collect(),
        };
        let png = encode_png(&img).unwrap();
        fs::write(src.join("image.png"), &png).unwrap();
        let mut big = png.clone();
        big[16..20].copy_from_slice(&u32::MAX.to_be_bytes());
        fs::write(src.join("oversize.png"), &big).unwrap();
        let out = dir.path().join("out");
        let file = dir.path().join("file.imgp");
        let mut job = fast_job();
        for speed in [Speed::Fast, Speed::Balanced] {
            job.speed = speed;
            for level in Level::ALL {
                let s = compress(&src, &file, level, true, 8, &job).unwrap();
                assert_eq!(s.files, 2);
                let d = decompress(&file, &out, &job).unwrap();
                assert_eq!(d.level, level);
                assert_eq!(fs::read(out.join("oversize.png")).unwrap(), big);
                if level == Level::Bytes {
                    assert_eq!(fs::read(out.join("image.png")).unwrap(), png);
                }
            }
        }
    }
    #[test]
    fn multi_block_lossy_target_counts_index() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir(&src).unwrap();
        let img = RgbaImage {
            w: 160,
            h: 160,
            px: (0..160 * 160 * 4)
                .map(|i| (i * 37 + i / 11) as u8)
                .collect(),
        };
        fs::write(src.join("a.png"), encode_png(&img).unwrap()).unwrap();
        fs::write(src.join("large.dat"), vec![0; 1100000]).unwrap();
        let out = dir.path().join("result.imgp");
        let job = fast_job();
        let s =
            compress_with_target(&src, &out, Level::Lossy(80), true, 2, Some(25), &job).unwrap();
        assert_eq!(s.output_bytes, fs::metadata(&out).unwrap().len());
        assert!(s.output_bytes * 4 <= s.input_bytes);
        assert_eq!(
            decompress(&out, &dir.path().join("out"), &job)
                .unwrap()
                .files,
            2
        );
    }
}

#[cfg(windows)]
fn available() -> u64 {
    #[repr(C)]
    struct Status {
        size: u32,
        load: u32,
        total: u64,
        free: u64,
        rest: [u64; 5],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(s: *mut Status) -> i32;
    }
    let mut s = Status {
        size: std::mem::size_of::<Status>() as u32,
        load: 0,
        total: 0,
        free: 0,
        rest: [0; 5],
    };
    // SAFETY: MEMORYSTATUSEX is initialized with its required byte size.
    if unsafe { GlobalMemoryStatusEx(&mut s) } != 0 {
        s.free / MIB
    } else {
        2048
    }
}
#[cfg(not(windows))]
fn available() -> u64 {
    fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemAvailable:"))?
                .split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()
        })
        .map_or(2048, |v| v / 1024)
}

struct Plan {
    files: Range<usize>,
    offset: u64,
    bytes: u64,
    total: u64,
    slice: bool,
    plane_memory: u64,
}
impl Plan {
    fn batch(files: Range<usize>, bytes: u64) -> Self {
        Self {
            files,
            offset: 0,
            bytes,
            total: bytes,
            slice: false,
            plane_memory: 0,
        }
    }
}
struct Layout {
    plans: Vec<Plan>,
    threads: usize,
    budget: u64,
    ordinary_limit: u64,
}
fn memory_budget(job: &Job) -> u64 {
    if job.memory_mib == 0 {
        (available() / 2).clamp(512, 4096)
    } else {
        (job.memory_mib as u64).min(65536)
    }
}

pub(super) fn decode_limit(job: &Job, heavy: bool, b15: bool) -> usize {
    (memory_budget(job) / if heavy { 240 } else if b15 { 128 } else { 64 })
        .max(1)
        .min(max_threads() as u64) as usize
}

fn layout(
    root: &Path,
    names: &[String],
    level: Level,
    requested: usize,
    job: &Job,
) -> Result<Layout, String> {
    if job.block_mib > 256 || (job.memory_mib != 0 && !(512..=65536).contains(&job.memory_mib)) {
        return Err("块大小应为 1–256 MiB，内存预算为 512–65536 MiB，0 表示自动".into());
    }
    let budget = memory_budget(job);
    let heavy = !job.speed.quick() && level.quality().is_none();
    let per = if job.min_s2.is_some() || job.joint_rd || job.photo_rd || (job.local_quality && crate::NATIVE_CODECS) {
        512
    } else if level.quality().is_some() && (job.lossy_codec!=crate::job::LossyCodec::Webp || job.local_quality) {
        256
    } else if heavy {
        if job.texture_mode != crate::job::TextureMode::Off {
            if job.context_mix || job.wavelet { 448 } else { 352 }
        } else if job.context_mix||job.wavelet {384} else {288}
    } else if job.speed == Speed::Balanced && level.quality().is_none() {
        // B15D distributions, shared tiles and bounded reference/residual frames.
        if level == Level::Bytes { 144 } else { 112 }
    } else {
        48
    };
    let threads = requested
        .clamp(1, 64)
        .min(max_threads())
        .min((budget / (2 * per)).max(1) as usize);
    let room = budget.saturating_sub(per * threads as u64).max(128);
    let requested_mib = if job.block_mib == 0 { 128 } else { job.block_mib as u64 };
    let limit = requested_mib.min(room / 12).max(1) * MIB;
    // Independent replay has its own working-set estimate. Keep a complete
    // PNG when it fits both that budget and the requested block size.
    let plane_limit = if job.gradient_replay { requested_mib * MIB } else { limit };
    let pixels = (room * MIB / if heavy { 96 } else { 64 }).min(32 * MIB);
    let raw = job.speed == Speed::Fast && level == Level::Bytes;
    let mut plans = Vec::new();
    let (mut start, mut bytes, mut px, mut paths) = (0, 0, 0, 0);
    job.begin("规划分块", names.len() as u64);
    for (i, name) in names.iter().enumerate() {
        job.check()?;
        let path = root.join(name);
        let n = fs::metadata(&path).map_err(err)?.len();
        let fmt = pixel_format(name)
            .filter(|f| !raw && (level != Level::Bytes || *f == image::ImageFormat::Png));
        let mut plane_memory = 0;
        let p = match fmt {
            None => 0,
            Some(f) => match peek_header(&path).and_then(|(head, len)| {
                let bytes = &head[..len];
                if f == image::ImageFormat::Png {
                    plane_memory = crate::pngbytes::planes::working_set(bytes, n)
                        .filter(|&cost| cost <= budget * MIB && n <= plane_limit)
                        .unwrap_or(0);
                }
                peek_dims(bytes, f)
            }) {
                Some((w, h)) if w <= 4 * 1024 * 1024 && h <= 4 * 1024 * 1024 && w > 0 && h > 0 => {
                    w as u64 * h as u64
                }
                _ => pixels + 1,
            },
        };
        if i > start
            && (plane_memory > 0
                || n > limit - bytes
                || p > pixels - px
                || i - start >= 4096
                || paths + name.len() > 1024 * 1024)
        {
            plans.push(Plan::batch(start..i, bytes));
            (start, bytes, px, paths) = (i, 0, 0, 0);
        }
        if plane_memory > 0 {
            // Each P16Z section is a single-file archive. Keep the existing
            // wire format and let the stream writer schedule adjacent frames.
            let mut plan = Plan::batch(i..i + 1, n);
            plan.plane_memory = plane_memory;
            plans.push(plan);
            start = i + 1;
        } else if n > limit || p > pixels {
            let mut offset = 0;
            loop {
                let len = (n - offset).min(limit.min(16 * MIB));
                plans.push(Plan {
                    files: i..i + 1,
                    offset,
                    bytes: len,
                    total: n,
                    slice: true,
                    plane_memory: 0,
                });
                offset += len;
                if offset == n {
                    break;
                }
            }
            start = i + 1;
        } else {
            bytes += n;
            px += p;
            paths += name.len();
        }
        job.advance(1);
    }
    if start < names.len() {
        plans.push(Plan::batch(start..names.len(), bytes));
    }
    job.log(format!(
        "{} · {} 块，输入上限 {} MiB / 块，像素上限 {}，预算 {budget} MiB，并行上限 {threads}",
        job.speed.label(),
        plans.len(),
        limit / MIB,
        pixels
    ));
    if plans.iter().any(|p| p.plane_memory > 0 && p.bytes > limit) {
        job.log(format!("独立 PNG 按回放工作内存调度，单文件上限 {requested_mib} MiB"));
    }
    Ok(Layout {
        plans,
        threads,
        budget,
        ordinary_limit: limit,
    })
}

pub(super) fn partial(output: &Path) -> PathBuf {
    let mut p = output.as_os_str().to_os_string();
    p.push(".partial");
    p.into()
}
fn parent(output: &Path) -> &Path {
    output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub(super) fn run(
    root: &Path,
    names: &[String],
    output: &Path,
    level: Level,
    verify: bool,
    threads: usize,
    target: Option<u8>,
    job: &Job,
    start: Instant,
) -> Result<Summary, String> {
    let layout = layout(root, names, level, threads, job)?;
    if layout.plans.len() == 1
        && !layout.plans[0].slice
        && layout.plans[0].plane_memory == 0
        && (job.speed == Speed::Max || level.quality().is_some())
    {
        return legacy(
            root,
            names.to_vec(),
            output,
            level,
            verify,
            layout.threads,
            target,
            job,
            start,
        );
    }
    fs::create_dir_all(parent(output)).map_err(err)?;
    let session = Session {
        root,
        names,
        layout,
        job,
    };
    // All these plans are exact P16Z or raw fallbacks. Q cannot change
    // their size. Write and check one complete archive instead of 6–7 probes.
    let fixed = target.is_some() && session.layout.plans.iter().all(|p| p.plane_memory > 0);
    let level = if fixed {
        job.log("全部为需完整保留的 16 位 PNG，跳过重复质量搜索");
        Level::Lossy(100)
    } else if let Some(p) = target {
        // The budget includes the actual index, all raw data and every frame.
        search_quality(p, job, |q| {
            let mut tmp = NamedTempFile::new_in(parent(output)).map_err(err)?;
            let summary = session.write(tmp.as_file_mut(), q, false, false)?;
            Ok((vec![], summary))
        })?
        .1
        .level
    } else {
        level
    };
    let path = partial(output);
    let mut temp = None;
    // As with ordinary target probes, discard a failed fixed-size candidate
    // rather than leaving a full, over-budget .partial beside the input.
    let mut file = if job.no_resume || fixed {
        let t = NamedTempFile::new_in(parent(output)).map_err(err)?;
        let f = t.reopen().map_err(err)?;
        temp = Some(t);
        f
    } else {
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if !meta.is_file() || meta.is_symlink() {
                return Err("续压文件路径无效".into());
            }
        }
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(err)?
    };
    file.try_lock()
        .map_err(|e| format!("无法独占续压文件：{e}"))?;
    let mut summary = session.write(&mut file, level, verify, temp.is_none())?;
    if let Some(p) = target {
        let budget = job.target_bytes.unwrap_or((summary.input_bytes as u128 * p as u128 / 100) as u64);
        if summary.output_bytes > budget {
            if fixed {
                return Err(format!("16 位 PNG 需要保留完整数据，归档 {} B 超出目标 {budget} B，降低质量不会缩小这些文件", summary.output_bytes));
            }
            return Err("输入发生变化，归档超出目标体积".into());
        }
    }
    job.check()?;
    file.sync_all().map_err(err)?;
    if let Some(t) = temp {
        t.persist(output).map_err(|e| e.to_string())?;
    } else {
        fs::rename(&path, output).map_err(err)?;
    }
    drop(file);
    summary.elapsed = start.elapsed();
    job.block(String::new());
    job.begin("归档完成", 1);
    job.advance(1);
    Ok(summary)
}

struct Session<'a> {
    root: &'a Path,
    names: &'a [String],
    layout: Layout,
    job: &'a Job,
}

fn hash_file(path: &Path, job: &Job) -> Result<(u64, Hash), String> {
    let mut f = File::open(path).map_err(err)?;
    let mut sha = Sha256::new();
    let mut buf = [0; 65536];
    let mut n = 0;
    loop {
        job.check()?;
        let len = f.read(&mut buf).map_err(err)?;
        if len == 0 {
            break;
        }
        sha.update(&buf[..len]);
        n += len as u64;
    }
    Ok((n, sha.finalize().into()))
}
fn put_name(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
fn name(c: &mut Cursor<'_>) -> Result<String, String> {
    let n = c.u16()? as usize;
    let s = std::str::from_utf8(c.take(n)?).map_err(|_| "文件名编码错误")?;
    safe_join(Path::new(""), s)?;
    Ok(s.to_owned())
}

// Only exact source templates from earlier frames. No pixels or whole files are pinned.
#[derive(Default)]
struct Templates {
    items: HashMap<Hash, String>,
    queue: VecDeque<Hash>,
    bytes: usize,
}
impl Templates {
    fn add(&mut self, k: Hash, n: String) {
        if self.items.contains_key(&k) {
            return;
        }
        self.bytes += n.len();
        self.queue.push_back(k);
        self.items.insert(k, n);
        while self.items.len() > 8192 || self.bytes > 2 * 1024 * 1024 {
            self.bytes -= self
                .items
                .remove(&self.queue.pop_front().unwrap())
                .unwrap()
                .len();
        }
    }
}

struct Input {
    key: Hash,
    names: Vec<String>,
    refs: Vec<u8>,
    count: u32,
    chunk: Vec<u8>,
}

fn slice(root: &Path, n: &str, plan: &Plan) -> Result<Vec<u8>, String> {
    let mut f = File::open(root.join(n)).map_err(err)?;
    if f.metadata().map_err(err)?.len() != plan.total {
        return Err(format!("文件大小变化：{n}"));
    }
    f.seek(SeekFrom::Start(plan.offset)).map_err(err)?;
    let mut buf = vec![0; plan.bytes as usize];
    f.read_exact(&mut buf).map_err(err)?;
    Ok(buf)
}

impl Session<'_> {
    fn source(&self, plan: &Plan, level: Level, dict: &mut Templates, loaded: Option<Hash>) -> Result<Input, String> {
        debug_assert!(loaded.is_none() || (plan.plane_memory != 0 && plan.files.len() == 1 && !plan.slice));
        let mut digest = Sha256::new();
        let mut names = vec![];
        let mut refs = vec![];
        let mut count = 0;
        let mut chunk = vec![];
        let mut added = vec![];
        let mut size = 0;
        if level.quality().is_some() {
            // A budget trial can skip the automatic visual floor. Do not reuse
            // those frames in a fixed-quality job, even for the same Q.
            digest.update(b"lossy-visible-guard");
            if self.job.shared_textures || self.job.joint_rd {
                digest.update(b"atlas-mask-colour-textures-joint-rd");
                digest.update([self.job.shared_textures as u8, self.job.joint_rd as u8]);
                if self.job.rgb_textures {
                    digest.update(b"rgb-patch-shape-palette-region-edge-compact");
                }
            }
            if self.job.photo_rd {
                digest.update(b"photo-rd-chroma-tiles-jxlr-srgb");
                if self.job.photo_fast {
                    digest.update(b"short-avif-search");
                } else if self.job.photo_max {
                    digest.update(b"photo-extra-avif-jxl");
                }
            }
            if self.job.local_quality {
                digest.update(b"local-quality-macroblock-rate");
                digest.update([crate::NATIVE_CODECS as u8, self.job.local_fast as u8]);
            }
            digest.update([
                self.job.lossy_codec as u8,
                self.job.webp_method as u8,
                self.job.min_s2.unwrap_or(255),
                self.job.alpha_error,
                self.job.lossy_budget() as u8,
            ]);
        }
        if self.job.small_png_trial { digest.update(b"small-png-single-stream-trial"); }
        if self.job.detail_fast { digest.update(b"detail-pilot-and-switch"); }
        if self.job.detail_pixels { digest.update(b"balanced-detail-pixels"); }
        if self.job.source_textures { digest.update(b"exact-source-rgba-dictionary"); }
        digest.update([plan.slice as u8]);
        if plan.plane_memory != 0 {
            digest.update(b"independent-p16z");
            if self.job.gradient_replay {
                digest.update(b"coordinate-gradient-replay");
                if self.row_layout() {
                    digest.update(b"row-idat-replay");
                }
            }
        }
        digest.update(plan.offset.to_le_bytes());
        digest.update(plan.total.to_le_bytes());
        for n in &self.names[plan.files.clone()] {
            self.job.check()?;
            digest.update((n.len() as u32).to_le_bytes());
            digest.update(n.as_bytes());
            if plan.slice {
                chunk = slice(self.root, n, plan)?;
                digest.update(&chunk);
                size = plan.bytes;
                names.push(n.clone());
                break;
            }
            let (len, hash) = match loaded {
                Some(hash) => (plan.bytes, hash),
                None => hash_file(&self.root.join(n), self.job)?,
            };
            size += len;
            digest.update(len.to_le_bytes());
            digest.update(hash);
            if level == Level::Bytes {
                if let Some(base) = dict.items.get(&hash) {
                    put_name(&mut refs, base);
                    put_name(&mut refs, n);
                    refs.extend_from_slice(&hash);
                    count += 1;
                    continue;
                }
                added.push((hash, n.clone()));
            }
            names.push(n.clone());
        }
        if size != plan.bytes {
            return Err("压缩期间文件大小变化，请重试".into());
        }
        for (k, n) in added {
            dict.add(k, n);
        }
        digest.update(&refs);
        Ok(Input {
            key: digest.finalize().into(),
            names,
            refs,
            count,
            chunk,
        })
    }
}

fn raw_batch(root: &Path, names: &[String], level: Level, job: &Job) -> Result<Vec<u8>, String> {
    let mut entries = Vec::new();
    let mut data = vec![];
    for n in names {
        job.check()?;
        let before = data.len();
        File::open(root.join(n))
            .map_err(err)?
            .take(256 * MIB + 1 - before as u64)
            .read_to_end(&mut data)
            .map_err(err)?;
        if data.len() as u64 > 256 * MIB {
            return Err("原文件超出块上限".into());
        }
        entries.push(Entry {
            name: n.clone(),
            size: (data.len() - before) as u64,
            coded: false,
            w: 0,
            h: 0,
            shard: 0,
        });
    }
    let mut out = archive_header(level, 0, &entries)?;
    let packed = lz4_flex::block::compress_prepend_size(&data);
    let mut best=if packed.len()<data.len(){(b"LZ4F",packed)}else{(b"STOR",Vec::new())};
    let mut limit=if best.0==b"STOR"{data.len()}else{best.1.len()};
    if level == Level::Bytes && job.shared_bases && job.speed == Speed::Balanced && tga::eligible(&entries) {
        let xz = xz_compress(&data)?;
        job.log(format!("TGA 分离前 XZ {} B，原候选 {} B", xz.len(), limit));
        if xz.len()<limit {limit=xz.len();best=(b"RAWF",xz)}
        if let Some(body) = tga::pack(&data, &entries, job)?.filter(|b| b.len() < limit) {
            limit=body.len();
            best=(b"TGRP",body);
        }
    }
    if level == Level::Bytes && jpeg::eligible(&entries, level, job) {
        if let Some(body) = jpeg::pack(&data, &entries, limit, job)? {
            best=(b"JXLR",body);
        }
    }
    push_section(&mut out,best.0,if best.0==b"STOR"{&data}else{&best.1});
    Ok(out)
}

fn payload(input: &Input, plan: &Plan, inner: &[u8], stats: &SplitStats) -> Vec<u8> {
    if !plan.slice {
        return batch_payload(input, inner, stats);
    }
    let mut out = vec![];
    out.push(1);
    put_name(&mut out, &input.names[0]);
    out.extend_from_slice(&plan.total.to_le_bytes());
    out.extend_from_slice(&plan.offset.to_le_bytes());
    let packed = lz4_flex::block::compress_prepend_size(&input.chunk);
    if packed.len() < input.chunk.len() {
        out.push(1);
        out.extend_from_slice(&packed);
    } else {
        out.push(0);
        out.extend_from_slice(&input.chunk);
    }
    out
}

fn batch_payload(input: &Input, inner: &[u8], stats: &SplitStats) -> Vec<u8> {
    let mut out = Vec::with_capacity(17 + input.refs.len() + inner.len());
    out.push(0);
    for n in [stats.zlib, stats.modeled, stats.raw_zlib] {
        out.extend_from_slice(&(n as u32).to_le_bytes());
    }
    out.extend_from_slice(&input.count.to_le_bytes());
    out.extend_from_slice(&input.refs);
    out.extend_from_slice(inner);
    out
}

pub(super) fn lz(data: &[u8], limit: u64) -> Result<Vec<u8>, String> {
    let mut c = Cursor { d: data, p: 0 };
    let len = c.u32()? as usize;
    if len as u64 > limit {
        return Err("LZ4 长度超限".into());
    }
    let out = lz4_flex::block::decompress(&data[4..], len).map_err(|e| e.to_string())?;
    if out.len() != len {
        return Err("LZ4 实际长度不符".into());
    }
    Ok(out)
}

enum Body<'a> {
    Segment(String, u64, u64, Vec<u8>),
    Batch(SplitStats, Vec<(String, String, Hash)>, &'a [u8]),
}
fn body(bytes: &[u8]) -> Result<Body<'_>, String> {
    let mut c = Cursor { d: bytes, p: 0 };
    match c.u8()? {
        1 => {
            let n = name(&mut c)?;
            let total = c.u64()?;
            let offset = c.u64()?;
            let raw = match c.u8()? {
                0 if bytes.len() - c.p <= 16 * MIB as usize => bytes[c.p..].to_vec(),
                1 => lz(&bytes[c.p..], 16 * MIB)?,
                _ => return Err("文件分段格式错误".into()),
            };
            if offset > total || raw.len() as u64 > total - offset || (total > 0 && raw.is_empty())
            {
                return Err("文件分段范围无效".into());
            }
            Ok(Body::Segment(n, total, offset, raw))
        }
        0 => {
            let mut stats = SplitStats::default();
            stats.zlib = c.u32()? as usize;
            stats.modeled = c.u32()? as usize;
            stats.raw_zlib = c.u32()? as usize;
            let count = c.u32()?;
            if count > 4096 {
                return Err("块内引用数超限".into());
            }
            let mut refs = vec![];
            for _ in 0..count {
                refs.push((
                    name(&mut c)?,
                    name(&mut c)?,
                    c.take(32)?.try_into().unwrap(),
                ));
            }
            Ok(Body::Batch(stats, refs, &bytes[c.p..]))
        }
        _ => Err("未知数据块".into()),
    }
}

fn record_hash(key: &Hash, bytes: &[u8]) -> Hash {
    let mut d = Sha256::new();
    d.update(key);
    d.update(bytes);
    d.finalize().into()
}
fn read_frame(f: &mut File, expected: Option<&Hash>) -> Result<(Vec<u8>, Hash), String> {
    let mut buf = [0; FRAME as usize];
    f.read_exact(&mut buf).map_err(err)?;
    let mut c = Cursor { d: &buf, p: 0 };
    let size = c.u64()?;
    let key: Hash = c.take(32)?.try_into().unwrap();
    let hash: Hash = c.take(32)?.try_into().unwrap();
    if expected.is_some_and(|v| *v != key) {
        return Err("源数据已变更".into());
    }
    if size == 0
        || size > LIMIT
        || size
            > f.metadata()
                .map_err(err)?
                .len()
                .saturating_sub(f.stream_position().map_err(err)?)
    {
        return Err("归档块截断或过大".into());
    }
    let mut bytes = vec![0; size as usize];
    f.read_exact(&mut bytes).map_err(err)?;
    if record_hash(&key, &bytes) != hash {
        return Err("数据块 SHA-256 错误".into());
    }
    Ok((bytes, hash))
}

fn footer(header: &[u8], index: &[(u64, Hash)]) -> Vec<u8> {
    let mut b = Vec::new();
    for (pos, h) in index {
        b.extend_from_slice(&pos.to_le_bytes());
        b.extend_from_slice(h);
    }
    let mut sha = Sha256::new();
    sha.update(header);
    sha.update(&b);
    b.extend_from_slice(&sha.finalize());
    b.extend_from_slice(&(index.len() as u64).to_le_bytes());
    b.extend_from_slice(END);
    b
}

impl Session<'_> {
    fn encode(&self, input: &mut Input, plan: &Plan, level: Level) -> Result<Vec<u8>, String> {
        let job = self.job;
        if plan.slice || input.names.is_empty() {
            return Ok(payload(input, plan, &[], &SplitStats::default()));
        }
        let passthrough = job.speed == Speed::Fast
            || (job.speed == Speed::Balanced
                && input
                    .names
                    .iter()
                    .all(|name| pixel_format(name) != Some(image::ImageFormat::Png)));
        // A 16-bit fallback never enters the 8-bit quality search. Retain
        // the ordinary byte-mode search for non-replayable byte archives.
        // Oversized replay candidates must not enter a general search that
        // was budgeted for much smaller blocks. Preserve their bytes directly.
        let replay_only = plan.plane_memory > 0
            && (level != Level::Bytes || plan.bytes > self.layout.ordinary_limit);
        if (level == Level::Bytes && passthrough) || replay_only {
            let data = raw_batch(self.root, &input.names, level, job)?;
            return Ok(payload(input, plan, &data, &SplitStats::default()));
        }
        let best = search::block(self.root, &mut input.names, level, self.layout.threads, job)?;
        Ok(payload(input, plan, &best.0, &best.1.png))
    }

    fn write(
        &self,
        f: &mut File,
        level: Level,
        verify: bool,
        resume: bool,
    ) -> Result<Summary, String> {
        let job = self.job;
        let mut summary = Summary {
            level,
            files: self.names.len(),
            coded: 0,
            raw: 0,
            shards: 0,
            input_bytes: 0,
            output_bytes: 0,
            elapsed: Duration::ZERO,
            png: SplitStats::default(),
            verify: verify.then_some(Duration::ZERO),
        };
        let mut header = MAGIC3.to_vec();
        // Bits 2..4 store packet settings, bit 5 is reserved for PNG replay.
        // Use bit 6 as a discriminator and reuse bits 2..4 for texture depth.
        let predictor = if job.texture_mode != crate::job::TextureMode::Off {
            0x40 | ((job.texture_mode as u8) << 2)
        } else {
            (job.packet_mode as u8) << 2
        };
        header.extend_from_slice(&[
            level.code(),
            1,
            job.speed as u8 | predictor | ((job.deflate_replay as u8) << 5),
            job.patterns() as u8 | ((job.shared_bases as u8) << 1)
                | ((job.adaptive as u8) << 2) | ((job.classic_pixel as u8) << 3) | ((job.jpeg_xl as u8) << 4)
                | ((job.context_mix as u8) << 5) | ((job.wavelet as u8) << 6) | ((job.uses_bands() as u8) << 7),
            verify as u8,
        ]);
        let mut old = [0; HEADER];
        let len = f.metadata().map_err(err)?.len();
        let mut reuse = resume && len > 0;
        if reuse {
            f.read_exact(&mut old)
                .map_err(|_| "续压文件头不完整，请检查 .partial 文件或关闭续压")?;
            if !old.starts_with(MAGIC3) || old[6] != 1 {
                return Err("已有同名 .partial 文件，未覆盖，请检查路径或关闭续压".into());
            }
            reuse = old[..9] == header[..9];
            if !reuse {
                f.set_len(0).map_err(err)?;
            }
        }
        f.rewind().map_err(err)?;
        f.write_all(&header).map_err(err)?;
        let mut dict = Templates::default();
        let mut index = Vec::new();
        let (mut resumed, mut duplicates, mut segments) = (0, 0, 0);
        let mut ready = VecDeque::new();
        let high_cache = crate::pngbytes::planes::HighCache::default();
        let mut planes = 0;
        let mut gradients = 0;
        for (i, plan) in self.layout.plans.iter().enumerate() {
            job.check()?;
            job.block(format!("块 {}/{} · ", i + 1, self.layout.plans.len()));
            job.begin("计算源文件摘要", 1);
            let pos = f.stream_position().map_err(err)?;
            // Check the resume cursor before prefetch. A torn or stale first
            // frame still gets the same encoder as a clean run. Keep its
            // manifest so that we never register a source twice.
            let mut first = None;
            let cached = if reuse && pos < len {
                let src = self.source(plan, level, &mut dict, None)?;
                let frame = read_frame(f, Some(&src.key)).ok();
                first = Some(src);
                if frame.is_none() {
                    f.seek(SeekFrom::Start(pos)).map_err(err)?;
                    f.set_len(pos).map_err(err)?;
                    reuse = false;
                }
                frame
            } else {
                None
            };
            if ready.is_empty() && plan.plane_memory > 0 && cached.is_none() {
                ready = self.plane_window(i, level, &mut dict, first.take(), &high_cache, &mut summary.verify)?;
            }
            let (mut src, prepared, gradient) = match ready.pop_front() {
                Some(pair) => pair,
                None => (match first {
                    Some(src) => src,
                    None => self.source(plan, level, &mut dict, None)?,
                }, None, false),
            };
            gradients += usize::from(gradient);
            let checked_plane = prepared.is_some();
            let (data, hash) = match (cached, prepared) {
                (Some(v), _) => {
                    resumed += 1;
                    v
                }
                (None, Some(v)) => {
                    reuse = false;
                    planes += 1;
                    v
                }
                (None, None) => {
                    reuse = false;
                    let bytes = self.encode(&mut src, plan, level)?;
                    if bytes.len() as u64 > LIMIT {
                        return Err("编码块过大，请降低块大小".into());
                    }
                    let h = record_hash(&src.key, &bytes);
                    (bytes, h)
                }
            };
            let t = Instant::now();
            match body(&data)? {
                Body::Segment(n, total, offset, buf) => {
                    if !plan.slice
                        || n != src.names[0]
                        || total != plan.total
                        || offset != plan.offset
                        || buf != src.chunk
                    {
                        return Err("原文件分段校验失败".into());
                    }
                    segments += 1;
                }
                Body::Batch(stats, refs, inner) => {
                    duplicates += refs.len();
                    if verify {
                        for (base, n, h) in refs {
                            if hash_file(&self.root.join(&base), job)?.1 != h
                                || hash_file(&self.root.join(&n), job)?.1 != h
                            {
                                return Err(format!("共享文件校验失败：{n}"));
                            }
                        }
                    }
                    if checked_plane {
                        summary.coded += 1;
                    } else if !inner.is_empty() {
                        let s = parse_archive(inner)?;
                        if s.level != level || s.table.len() != src.names.len() {
                            return Err("块文件表不匹配".into());
                        }
                        summary.shards = summary.shards.max(s.shards.len());
                        summary.coded += s.table.iter().filter(|e| e.coded).count() + usize::from(s.plane.is_some());
                        if verify {
                            verify_sections(s, self.root, job)?;
                        }
                    }
                    summary.png.zlib += stats.zlib;
                    summary.png.modeled += stats.modeled;
                    summary.png.raw_zlib += stats.raw_zlib;
                }
            }
            if let Some(d) = &mut summary.verify {
                *d += t.elapsed();
            }
            job.check()?;
            if !reuse {
                f.write_all(&(data.len() as u64).to_le_bytes())
                    .map_err(err)?;
                f.write_all(&src.key).map_err(err)?;
                f.write_all(&hash).map_err(err)?;
                f.write_all(&data).map_err(err)?;
                if resume {
                    f.sync_data().map_err(err)?;
                }
            }
            summary.input_bytes += plan.bytes;
            index.push((pos, hash));
        }
        f.write_all(&footer(&header, &index)).map_err(err)?;
        summary.output_bytes = f.stream_position().map_err(err)?;
        f.set_len(summary.output_bytes).map_err(err)?;
        summary.raw = summary.files - summary.coded;
        if job.gradient_replay {
            job.log(format!("渐变 PNG 可逆重建新增 {gradients} 帧"));
        }
        if planes != 0 {
            job.log(format!("P16Z 已逐字节回放 {planes} 个独立 16 位 PNG 文件"));
            if level != Level::Bytes {
                job.log("这些 16 位 PNG 按原文件保留，质量设置不影响其体积");
            }
        }
        job.log(format!("共 {} 块，复用 {resumed} 块，跨块复用 {duplicates} 个文件，原文件分段 {segments} 块，预算 {} MiB",index.len(),self.layout.budget));
        Ok(summary)
    }
}

fn index(f: &mut File, head: &[u8]) -> Result<Vec<(u64, Hash)>, String> {
    let size = f.metadata().map_err(err)?.len();
    f.seek(SeekFrom::End(-16)).map_err(err)?;
    let mut tail = [0; 16];
    f.read_exact(&mut tail).map_err(err)?;
    let n = u64::from_le_bytes(tail[..8].try_into().unwrap());
    if &tail[8..] != END || n == 0 || n > 16_777_216 || size < HEADER as u64 + 48 + (FRAME + 41) * n
    {
        return Err("归档未完成或索引损坏".into());
    }
    let start = size - 48 - n * 40;
    f.seek(SeekFrom::Start(start)).map_err(err)?;
    let mut records = vec![0; (40 * n) as usize];
    f.read_exact(&mut records).map_err(err)?;
    let mut check = [0; 32];
    f.read_exact(&mut check).map_err(err)?;
    let mut hash = Sha256::new();
    hash.update(head);
    hash.update(&records);
    if hash.finalize()[..] != check {
        return Err("归档索引 SHA-256 错误".into());
    }
    let mut indices = vec![];
    let mut last = 0;
    for r in records.chunks_exact(40) {
        let pos = u64::from_le_bytes(r[..8].try_into().unwrap());
        if pos <= last || pos >= start || (last == 0 && pos != HEADER as u64) {
            return Err("归档块位置错误".into());
        }
        indices.push((pos, r[8..].try_into().unwrap()));
        last = pos;
    }
    indices.push((start, [0; 32]));
    Ok(indices)
}

fn dest(root: &Path, n: &str) -> Result<PathBuf, String> {
    let path = safe_join(root, n)?;
    let mut current = root.to_path_buf();
    for part in Path::new(n).components() {
        current.push(part);
        if fs::symlink_metadata(&current).is_ok_and(|m| m.is_symlink()) {
            return Err(format!("拒绝写入符号链接：{n}"));
        }
    }
    fs::create_dir_all(parent(&path)).map_err(err)?;
    Ok(path)
}
fn reserve(used: &mut HashSet<String>, n: &str) -> Result<(), String> {
    if !used.insert(n.to_lowercase()) {
        return Err(format!("重复输出路径：{n}"));
    }
    Ok(())
}

// Only a conversion (e.g. BMP -> PNG) can collide with a later original.
// Until then, collect original names on the normal authenticated read. A
// conversion scans the remaining frames once and restores the reader cursor.
fn reserve_remaining(
    f: &mut File,
    idx: &[(u64, Hash)],
    allocated: &mut HashSet<String>,
    job: &Job,
) -> Result<(), String> {
    let resume = f.stream_position().map_err(err)?;
    for pair in idx.windows(2) {
        job.check()?;
        let (data, h) = read_frame(f, None)?;
        if h != pair[0].1 || f.stream_position().map_err(err)? != pair[1].0 {
            return Err("块索引不匹配".into());
        }
        match body(&data)? {
            Body::Segment(n, _, _, _) => {
                allocated.insert(n.to_ascii_lowercase());
            }
            Body::Batch(_, _, inner) => {
                let mut c = Cursor { d: inner, p: 8 };
                if c.take(4)? != b"TABL" {
                    return Err("缺少块文件表".into());
                }
                let size = c.u64()? as usize;
                for e in decode_table(&xz_decompress(c.take(size)?)?, false)? {
                    if !e.coded || e.name.to_ascii_lowercase().ends_with(".png") {
                        allocated.insert(e.name.to_ascii_lowercase());
                    }
                }
            }
        }
    }
    f.seek(SeekFrom::Start(resume)).map_err(err)?;
    Ok(())
}

pub(super) fn extract(
    mut f: File,
    out: &Path,
    job: &Job,
    start: Instant,
) -> Result<Extracted, String> {
    f.rewind().map_err(err)?;
    let mut header = [0; HEADER];
    f.read_exact(&mut header).map_err(err)?;
    let level = Level::from_code(header[5])?;
    if header[6] != 1 {
        return Err("不支持的分块版本".into());
    }
    let idx = index(&mut f, &header)?;
    f.seek(SeekFrom::Start(HEADER as u64)).map_err(err)?;
    let mut used = HashSet::new();
    let mut allocated = HashSet::new();
    let bytes = AtomicU64::new(0);
    let mut pending: Option<(String, u64, u64, NamedTempFile)> = None;
    let mut planes = planes::ReplayQueue::new(job);
    let mut names_ready = level == Level::Bytes;
    for (i, pair) in idx.windows(2).enumerate() {
        job.check()?;
        job.block(format!("块 {}/{} · ", i + 1, idx.len() - 1));
        planes.make_room(pair[1].0 - pair[0].0, job)?;
        job.begin("读取并核验", 1);
        let (data, h) = read_frame(&mut f, None)?;
        if h != pair[0].1 || f.stream_position().map_err(err)? != pair[1].0 {
            return Err("块索引不匹配".into());
        }
        match body(&data)? {
            Body::Segment(n, total, offset, raw) => {
                planes.flush(job)?;
                if !names_ready {
                    allocated.insert(n.to_ascii_lowercase());
                }
                if pending.is_none() {
                    reserve(&mut used, &n)?;
                    let path = dest(out, &n)?;
                    pending = Some((
                        n.clone(),
                        total,
                        0,
                        NamedTempFile::new_in(parent(&path)).map_err(err)?,
                    ));
                }
                let (saved, size, pos, t) = pending.as_mut().unwrap();
                if saved != &n || *size != total || *pos != offset {
                    return Err("文件分段顺序错误".into());
                }
                t.write_all(&raw).map_err(err)?;
                *pos += raw.len() as u64;
                if *pos == total {
                    let t = pending.take().unwrap().3;
                    t.persist(dest(out, &n)?).map_err(|e| e.to_string())?;
                    bytes.fetch_add(total, Ordering::Relaxed);
                }
            }
            Body::Batch(_, refs, inner) => {
                if pending.is_some() {
                    return Err("分段文件不完整".into());
                }
                if !refs.is_empty() {
                    planes.flush(job)?;
                }
                for (base, n, hash) in refs {
                    job.check()?;
                    if level != Level::Bytes || !used.contains(&base.to_lowercase()) {
                        return Err("跨块引用缺失".into());
                    }
                    reserve(&mut used, &n)?;
                    let base = dest(out, &base)?;
                    let path = dest(out, &n)?;
                    let mut tmp = NamedTempFile::new_in(parent(&path)).map_err(err)?;
                    let len = std::io::copy(&mut File::open(base).map_err(err)?, &mut tmp)
                        .map_err(err)?;
                    if hash_file(tmp.path(), job)?.1 != hash {
                        return Err("跨块模板摘要错误".into());
                    }
                    tmp.persist(path).map_err(|e| e.to_string())?;
                    bytes.fetch_add(len, Ordering::Relaxed);
                }
                if inner.is_empty() {
                    continue;
                }
                let s = parse_sections(inner)?;
                if s.level != level || s.shards.len() > 64 {
                    return Err("块档位或码流数不符".into());
                }
                if s.plane.is_none() {
                    planes.flush(job)?;
                }
                if !names_ready {
                    let mut convert = false;
                    for e in &s.table {
                        if e.coded && !e.name.to_ascii_lowercase().ends_with(".png") {
                            convert = true;
                        } else {
                            allocated.insert(e.name.to_ascii_lowercase());
                        }
                    }
                    if convert {
                        reserve_remaining(&mut f, &idx[i + 1..], &mut allocated, job)?;
                        names_ready = true;
                    }
                }
                if let Some(plane) = s.plane {
                    // parse_sections requires P16Z to be the final section.
                    let offset = data.len() - plane.len();
                    let e = &s.table[0];
                    reserve(&mut used, &e.name)?;
                    let path = dest(out, &e.name)?;
                    let size = e.size;
                    drop(s);
                    planes.push(data, offset, size, path, job)?;
                    bytes.fetch_add(size, Ordering::Relaxed);
                    continue;
                }
                let mut paths = Vec::new();
                for e in &s.table {
                    let n = if e.coded && level != Level::Bytes {
                        png_name(&e.name, &mut allocated)
                    } else {
                        e.name.clone()
                    };
                    reserve(&mut used, &n)?;
                    paths.push(dest(out, &n)?);
                }
                decode_sections(s, job, "解压中", |i, _, item| {
                    let b = match item {
                        Item::Image(img,profile) => colour::png(&img,profile)?,
                        Item::File(data) => data,
                    };
                    let path = &paths[i];
                    let mut tmp = NamedTempFile::new_in(parent(path)).map_err(err)?;
                    tmp.write_all(&b).map_err(err)?;
                    tmp.persist(path).map_err(|e| e.to_string())?;
                    bytes.fetch_add(b.len() as u64, Ordering::Relaxed);
                    Ok(())
                })?;
            }
        }
        job.advance(1);
    }
    planes.finish(job)?;
    if pending.is_some() {
        return Err("末尾文件不完整".into());
    }
    job.block(String::new());
    Ok(Extracted {
        level,
        files: used.len(),
        bytes: bytes.load(Ordering::Relaxed),
        elapsed: start.elapsed(),
    })
}
