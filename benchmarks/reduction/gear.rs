//! Emit one (length, 4 local features) record per variable-sized chunk.
//! Little-endian, no source text or raw bytes in the index.
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::{env, fs::File};

fn gear() -> [u64; 256] {
    let mut table = [0; 256];
    let mut state = 0x9e3779b97f4a7c15u64;
    for val in &mut table {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        *val = state.wrapping_mul(0x2545f4914f6cdd1d);
    }
    table
}

fn cut(bytes: &[u8], t: &[u64; 256]) -> usize {
    let mut hash = 0u64;
    for (i, &v) in bytes.iter().enumerate().skip(2048) {
        hash = (hash << 1).wrapping_add(t[v as usize]);
        let mask = if i < 8192 { 16383 } else { 4095 };
        if (hash >> 32) & mask == 0 {
            return i + 1;
        }
    }
    bytes.len()
}

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let mut f = File::open(args.next().expect("file"))?;
    let start = args
        .next()
        .expect("offset")
        .to_string_lossy()
        .parse()
        .expect("offset");
    f.seek(SeekFrom::Start(start))?;
    let t = gear();
    let mut out = BufWriter::new(io::stdout().lock());
    let mut buf = vec![0; 1 << 20];
    let mut have = 0;
    loop {
        let n = f.read(&mut buf[have..])?;
        let end = have + n;
        let mut pos = 0;
        while pos < end && (n == 0 || end - pos >= 32768) {
            let size = cut(&buf[pos..end.min(pos + 32768)], &t);
            let data = &buf[pos..pos + size];
            out.write_all(&(size as u32).to_le_bytes())?;
            for k in 0..4 {
                let mut hash = 0u64;
                let mut best = 0u64;
                for &v in &data[k * size / 4..(k + 1) * size / 4] {
                    hash = (hash << 1).wrapping_add(t[v as usize]);
                    best = best.max(hash);
                }
                out.write_all(&best.to_le_bytes())?;
            }
            pos += size;
        }
        if n == 0 {
            break;
        }
        buf.copy_within(pos..end, 0);
        have = end - pos;
    }
    out.flush()
}
