//! Reproducible full-byte entropy experiment, separate from .imgp. Measures
//! CPU and GPU on exactly the same intervals and checks the inverse on CPU.
//! The image sizes, model tables and paths are external to the timed kernel.
use milc::{
    cuda::Cuda,
    imageio,
    job::BatchMatcher,
    rans::{self, Decoder, Event, BATCH, TOTAL},
};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const REPS: usize = 5;
const MAX_PIXELS: u64 = 16 * 1024 * 1024;
const COLOR_BINS: usize = 4 * 16 * 16 * 2;
#[derive(Default)]
struct Bench {
    cpu: [u128; REPS],
    gpu: [u128; REPS],
    verify: u128,
    prepare: u128,
    color_cpu: u128,
    color_gpu: u128,
    color_events: usize,
    color_nonzero: usize,
    first: u128,
    symbols: usize,
    bytes: usize,
    batches: usize,
    pixels: usize,
    images: usize,
    skipped: usize,
}

// One probability distribution for each lifted plane, including non-opaque
// alpha. Reserve one slot for each present symbol before splitting the rest.
type Table = [u32; 257];
fn table(src: &[u8], plane: usize) -> Table {
    let mut count = [0; 256];
    for &x in src.iter().skip(plane).step_by(4) {
        count[x as usize] += 1;
    }
    let support = count.iter().filter(|&&n| n > 0).count() as u32;
    let mut sum = 0u32;
    let mut seen = 0;
    let mut cdf = [0; 257];
    for (i, n) in count.into_iter().enumerate() {
        sum += n;
        seen += u32::from(n > 0);
        cdf[i + 1] = seen + sum * (TOTAL - support) / (src.len() / 4) as u32;
    }
    cdf
}
fn symbol(row: &Table, k: usize) -> Event {
    Event::new(row[k], row[k + 1] - row[k]).expect("nonzero frequency")
}
fn transform(raw: &[u8], w: usize, buf: &mut Vec<u8>) {
    for row in raw.chunks_exact(4 * w) {
        let mut prev = [0; 4];
        for p in row.chunks_exact(4) {
            let v = [p[1], p[0].wrapping_sub(p[1]), p[2].wrapping_sub(p[1]), p[3]];
            for i in 0..4 {
                buf.push(v[i].wrapping_sub(prev[i]));
            }
            prev = v;
        }
    }
}
fn inverse(z: &mut [u8], w: usize) {
    for row in z.chunks_exact_mut(4 * w) {
        let mut v = [0u8; 4];
        for p in row.chunks_exact_mut(4) {
            for i in 0..4 {
                v[i] = v[i].wrapping_add(p[i]);
            }
            p.copy_from_slice(&[v[1].wrapping_add(v[0]), v[0], v[2].wrapping_add(v[0]), v[3]]);
        }
    }
}

// One packed event per transformed byte. The context is causal in the
// channel order used by MILC: green is decoded first, red/blue are represented
// as chroma residuals, and alpha is independent. Across a batch these events
// form the shared colour-state table for all images in the shard.
fn causal_events(raw: &[u8], w: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(raw.len());
    for row in raw.chunks_exact(4 * w) {
        for p in row.chunks_exact(4) {
            let g = p[1] >> 4;
            let rg = ((i16::from(p[0]) - i16::from(p[1]) + 128).clamp(0, 255) as u8) >> 4;
            let bg = ((i16::from(p[2]) - i16::from(p[1]) + 128).clamp(0, 255) as u8) >> 4;
            let values = [p[1], p[0].wrapping_sub(p[1]), p[2].wrapping_sub(p[1]), p[3]];
            for (plane, &value) in values.iter().enumerate() {
                let green_q = if plane == 0 { 0 } else { g };
                let chroma_q = match plane {
                    1 => rg,
                    2 => bg,
                    _ => 0,
                };
                out.push(
                    ((plane as u32) << 24)
                        | ((green_q as u32) << 16)
                        | ((chroma_q as u32) << 8)
                        | u32::from(value >> 7),
                );
            }
        }
    }
    out
}

fn color_table(events: &[u32]) -> Vec<u32> {
    let mut table = vec![0u32; COLOR_BINS];
    for &event in events {
        let plane = ((event >> 24) & 3) as usize;
        let green = ((event >> 16) & 15) as usize;
        let chroma = ((event >> 8) & 15) as usize;
        let bit = (event & 1) as usize;
        let index = (((plane * 16 + green) * 16 + chroma) * 2) + bit;
        table[index] += 1;
    }
    table
}

fn measure(
    ev: &[Event],
    dev: Option<&dyn BatchMatcher>,
    total: &mut u128,
) -> Result<Vec<u8>, String> {
    let t = Instant::now();
    let b = rans::encode(ev, dev)?;
    *total += t.elapsed().as_nanos();
    Ok(b)
}
impl Bench {
    fn batch(
        &mut self,
        src: &[u8],
        color_events: &[u32],
        dev: Option<&dyn BatchMatcher>,
    ) -> Result<(), String> {
        if src.len() != color_events.len() {
            return Err("颜色事件与残差长度不一致".into());
        }
        let t = Instant::now();
        let tables: [Table; 4] = std::array::from_fn(|i| table(src, i));
        let events: Vec<_> = src
            .iter()
            .enumerate()
            .map(|(i, &b)| symbol(&tables[i % 4], b as usize))
            .collect();
        self.prepare += t.elapsed().as_nanos();
        let t = Instant::now();
        let expected_color = color_table(color_events);
        self.color_cpu += t.elapsed().as_nanos();
        self.color_events += color_events.len();
        self.color_nonzero += expected_color.iter().filter(|&&v| v != 0).count();
        if let Some(device) = dev {
            let t = Instant::now();
            let actual_color = device.color_table(color_events)?;
            self.color_gpu += t.elapsed().as_nanos();
            if actual_color != expected_color {
                return Err("GPU 颜色概率表不匹配".into());
            }
        }
        let reference = rans::encode(&events, None)?;
        if dev.is_some() && self.batches == 0 {
            if measure(&events, dev, &mut self.first)? != reference {
                return Err("GPU warmup mismatch".into());
            }
        }
        let mut result = Vec::new();
        for j in 0..REPS {
            for gpu in [j % 2 == 0, j % 2 != 0] {
                if gpu && dev.is_none() {
                    continue;
                }
                let bytes = if gpu {
                    measure(&events, dev, &mut self.gpu[j])?
                } else {
                    measure(&events, None, &mut self.cpu[j])?
                };
                if bytes != reference {
                    return Err("rANS stream mismatch".into());
                }
                if gpu || dev.is_none() {
                    result = bytes;
                }
            }
        }
        let t = Instant::now();
        let mut dec = Decoder::new(&result, src.len())?;
        for (i, &original) in src.iter().enumerate() {
            let row = &tables[i % 4];
            let slot = dec.slot().ok_or("missing event")?;
            let k = row.partition_point(|&v| v <= slot) - 1;
            dec.take(symbol(row, k))?;
            if k != original as usize {
                return Err("decoded residual mismatch".into());
            }
        }
        dec.finish()?;
        self.verify += t.elapsed().as_nanos();
        self.symbols += src.len();
        self.bytes += result.len();
        self.batches += 1;
        Ok(())
    }
}

fn gather(path: &Path, files: &mut Vec<PathBuf>) -> Result<(), String> {
    let ty = path
        .symlink_metadata()
        .map_err(|e| e.to_string())?
        .file_type();
    if ty.is_dir() {
        for child in fs::read_dir(path).map_err(|e| e.to_string())? {
            gather(&child.map_err(|e| e.to_string())?.path(), files)?;
        }
    } else if ty.is_file() {
        files.push(path.into());
    }
    Ok(())
}
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.is_empty() || args.len() > 2 || args.len() == 2 && args[1] != "--gpu" {
        return Err("用法 milc-entropy <目录或图片> [--gpu]".into());
    }
    let mut bench = Bench::default();
    let gpu = (args.len() == 2).then(Cuda::batched);
    let mut files = Vec::new();
    gather(Path::new(&args[0]), &mut files)?;
    files.sort();
    let mut pending = Vec::with_capacity(BATCH);
    let mut pending_color = Vec::with_capacity(BATCH);
    for path in files {
        let Some(fmt) = imageio::pixel_format(&path.to_string_lossy()) else {
            bench.skipped += 1;
            continue;
        };
        if fs::metadata(&path).map_err(|e| e.to_string())?.len() > 128 * 1024 * 1024 {
            bench.skipped += 1;
            continue;
        }
        let b = fs::read(&path).map_err(|e| e.to_string())?;
        let bounded = imageio::peek_dims(&b, fmt)
            .is_some_and(|(w, h)| u64::from(w) * u64::from(h) <= MAX_PIXELS);
        let Some(im) = bounded.then(|| imageio::decode_8bit(&b, fmt)).flatten() else {
            bench.skipped += 1;
            continue;
        };
        bench.images += 1;
        bench.pixels += im.px.len() / 4;
        let mut z = Vec::with_capacity(im.px.len());
        transform(&im.px, im.w as usize, &mut z);
        let color = causal_events(&im.px, im.w as usize);
        if color.len() != z.len() {
            return Err("颜色事件构建长度错误".into());
        }
        let mut rest = &z[..];
        let mut color_rest = &color[..];
        while !rest.is_empty() {
            let n = (BATCH - pending.len()).min(rest.len());
            pending.extend_from_slice(&rest[..n]);
            pending_color.extend_from_slice(&color_rest[..n]);
            rest = &rest[n..];
            color_rest = &color_rest[n..];
            if pending.len() == BATCH {
                bench.batch(&pending, &pending_color, gpu.as_deref())?;
                pending.clear();
                pending_color.clear();
            }
        }
        inverse(&mut z, im.w as usize);
        if z != im.px {
            return Err("RGBA mismatch".into());
        }
    }
    if !pending.is_empty() {
        bench.batch(&pending, &pending_color, gpu.as_deref())?;
    }
    if bench.images == 0 || bench.pixels * 4 != bench.symbols {
        return Err("没有可测试图片或符号计数不符".into());
    }
    println!(
        r#"{{"images":{},"skipped":{},"pixels":{},"events":{},"batches":{},"payload_bytes":{},"cpu_ns":{:?},"gpu_ns":{:?},"gpu":{},"first_gpu_batch_ns":{},"tables_and_events_ns":{},"decode_check_ns":{},"color_events":{},"color_nonzero_bins_sum":{},"color_cpu_ns":{},"color_gpu_ns":{},"verified":true}}"#,
        bench.images,
        bench.skipped,
        bench.pixels,
        bench.symbols,
        bench.batches,
        bench.bytes,
        bench.cpu,
        bench.gpu,
        gpu.is_some(),
        bench.first,
        bench.prepare,
        bench.verify,
        bench.color_events,
        bench.color_nonzero,
        bench.color_cpu,
        bench.color_gpu
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_and_odd_rgba() {
        for raw in [
            vec![255; 1028],
            (0..1028).map(|i| (i * 31 + i / 5) as u8).collect(),
        ] {
            let mut v = Vec::new();
            transform(&raw, 257, &mut v);
            let c = causal_events(&raw, 257);
            Bench::default().batch(&v, &c, None).unwrap();
            inverse(&mut v, 257);
            assert_eq!(raw, v);
        }
    }
}
