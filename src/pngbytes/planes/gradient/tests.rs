// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::pngbytes::planes::{is_gradient, pack, trial, unpack, HighCache, END, PARAMS, PREFIX};
use sha2::{Digest, Sha256};
use crate::pngbytes::planes::try_row_layout;

fn chunk(f: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    f.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = f.len();
    f.extend_from_slice(tag);
    f.extend_from_slice(data);
    f.extend_from_slice(&crc32fast::hash(&f[start..]).to_be_bytes());
}

// Independently generate unfiltered RGBA, then apply PNG Up byte by byte.
fn sample(tail: usize, altered: bool) -> Vec<u8> {
    sample_layout(tail, altered, None)
}

// Some(true) moves one byte between two IDAT chunks. The count, DEFLATE
// stream, file size and pixels are unchanged, but the PNG bytes must differ.
fn sample_layout(tail: usize, altered: bool, shifted: Option<bool>) -> Vec<u8> {
    let (w, h) = (109usize, 301usize);
    let mut f = PREFIX[..8].to_vec();
    let mut ihdr = (w as u32).to_be_bytes().to_vec();
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[16, 6, 0, 0, 0]);
    chunk(&mut f, b"IHDR", &ihdr);
    let mut up = vec![0u8; w * 8];
    let mut scan = Vec::new();
    let mut seed = 0xc04f7a27u32;
    for y in 0..h {
        scan.push(2);
        for x in 0..w {
            let r = y * 255 / (h - 1);
            let g = x * 255 / (w - 1);
            for (j, high) in [r, g, (r + g) / 2, 255].into_iter().enumerate() {
                let k = 4 * x + j;
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let low = if y + 1 == h && k >= w * 4 - tail {
                    0
                } else {
                    (seed >> 24) as u8
                };
                let high = high as u8 ^ u8::from(altered && x == w - 2 && y == h - 1 && j == 3);
                for (lane, value) in [high, low].into_iter().enumerate() {
                    let above = &mut up[2 * k + lane];
                    scan.push(value.wrapping_sub(*above));
                    *above = value;
                }
            }
        }
    }
    let stream = zlib_run(&scan, PARAMS, &[], None).unwrap();
    if let Some(shift) = shifted {
        let row = 8 * w + 1;
        let mut parts = Vec::new();
        let mut part = Vec::new();
        let ends = (1..=h).map(|y| (y * row, 0));
        crate::pngbytes::zlib_segments(&scan, PARAMS, ends, |buf, end| {
            part.extend_from_slice(buf);
            if end && !part.is_empty() {
                parts.push(std::mem::take(&mut part));
            }
            true
        }).unwrap();
        assert_eq!(parts.len(), 2 + scan.len() / 32767);
        assert!(parts.iter().any(|p| p.len() > 16384));
        if shift {
            let b = parts[1].pop().unwrap();
            parts[2].insert(0, b);
        }
        assert_eq!(parts.concat(), stream);
        for part in parts {
            chunk(&mut f, b"IDAT", &part);
        }
        f.extend_from_slice(END);
        return f;
    }
    chunk(&mut f, b"IDAT", &stream[..2]);
    chunk(&mut f, b"IDAT", &[]);
    for b in stream[2..].chunks(211) {
        chunk(&mut f, b"IDAT", b);
    }
    f.extend_from_slice(END);
    f
}

#[test]
fn row_recipe_is_exact_bounded_and_checked() {
    for tail in [0, 1, 436] {
        let f = sample_layout(tail, false, Some(false));
        let size = f.len() as u64;
        let mut a = trial(&f, Sha256::digest(&f).into(), &HighCache::default(), true).unwrap();
        let old = a.len();
        assert!(try_row_layout(&mut a, &f));
        assert!(a.len() < old && is_gradient(&a));
        assert_eq!(&a[65..69], b"GROW");
        assert!(!try_row_layout(&mut a, &f));
        assert_eq!(unpack(&a, size).unwrap(), f);
        for invalid in [0, 10, size - 1, size + 1, u64::MAX] {
            assert!(unpack(&a, invalid).is_none());
        }
        for end in [65, 69, a.len() - 1] {
            assert!(unpack(&a[..end], size).is_none());
        }
        for off in [33, 65, 69, a.len() - 1] {
            let mut b = a.clone();
            b[off] ^= 1;
            assert!(unpack(&b, size).is_none());
        }
        a.push(1);
        assert!(unpack(&a, size).is_none());
    }
}

#[test]
fn row_profile_retries_the_table_even_without_optional_verification() {
    use crate::container::{compress, decompress, Level};
    use crate::job::{Job, Speed};
    use std::fs;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("images");
    fs::create_dir(&root).unwrap();
    let normal = sample_layout(50, false, Some(false));
    let other = sample_layout(50, false, Some(true));
    assert_eq!(normal.len(), other.len());
    assert_ne!(normal, other);
    fs::write(root.join("a.png"), &normal).unwrap();
    fs::write(root.join("b.png"), &other).unwrap();
    let mut candidate = trial(&other, Sha256::digest(&other).into(), &HighCache::default(), true).unwrap();
    assert!(try_row_layout(&mut candidate, &other));
    assert!(unpack(&candidate, other.len() as u64).is_none());
    for (speed, count) in [(Speed::Balanced, 0), (Speed::High, 1), (Speed::Max, 1)] {
        let out = tmp.path().join(speed.label());
        let arc = out.with_extension("imgp");
        let mut job = Job::new();
        job.speed = speed;
        job.gradient_replay = true;
        compress(&root, &arc, Level::Bytes, false, 2, &job).unwrap();
        let archive = fs::read(&arc).unwrap();
        let seen = |tag: &[u8]| archive.windows(4).filter(|x| *x == tag).count();
        assert_eq!(seen(b"GROW"), count);
        assert_eq!(seen(b"GRAD"), 2 - count);
        decompress(&arc, &out, &Job::new()).unwrap();
        assert_eq!(fs::read(out.join("a.png")).unwrap(), normal);
        assert_eq!(fs::read(out.join("b.png")).unwrap(), other);
    }
}

#[test]
fn exact_gradient_and_fallback() {
    let cache = HighCache::default();
    for zeros in [0, 1, 267, 436] {
        let f = sample(zeros, false);
        let digest = Sha256::digest(&f).into();
        let compact = trial(&f, digest, &cache, true).unwrap();
        let legacy = trial(&f, digest, &cache, false).unwrap();
        assert_eq!(legacy, pack(&f).unwrap());
        assert!(compact.len() < legacy.len() && is_gradient(&compact) && !is_gradient(&legacy));
        assert_eq!(unpack(&compact, f.len() as u64).unwrap(), f);
        assert_eq!(unpack(&legacy, f.len() as u64).unwrap(), f);
    }
    let f = sample(120, true);
    let digest = Sha256::digest(&f).into();
    let alternate = trial(&f, digest, &cache, true).unwrap();
    assert!(!is_gradient(&alternate));
    assert_eq!(alternate, trial(&f, digest, &cache, false).unwrap());
    assert_eq!(unpack(&alternate, f.len() as u64).unwrap(), f);
}

#[test]
fn reject_bad_lengths_truncation_and_pixel_changes() {
    let f = sample(0, false);
    let a = trial(&f, Sha256::digest(&f).into(), &HighCache::default(), true).unwrap();
    let size = f.len() as u64;
    assert!(is_gradient(&a));
    for idx in [0, 16, 33, 65, 69, 73, 77, a.len() - 1] {
        let mut damaged = a.clone();
        damaged[idx] ^= 0x80;
        assert!(unpack(&damaged, size).is_none());
    }
    for end in [0, 32, 65, 69, 73, 76, 77, a.len() - 437, a.len() - 1] {
        assert!(unpack(&a[..end], size).is_none());
    }
    let mut long = a.clone();
    long.push(0);
    assert!(unpack(&long, size).is_none());
    assert!(unpack(&a, size - 1).is_none());
    assert!(unpack(&a, 0).is_none());
    assert!(unpack(&a, u64::MAX).is_none());
}

#[test]
fn dimensions_and_table_stream_are_bounded() {
    for (w, h) in [(1, 1), (1, 78), (81, 1)] {
        let mut high = Vec::new();
        rows(w, h, |_, line| {
            high.push(2);
            high.extend(line);
            Some(())
        })
        .unwrap();
        let mut low = vec![0; 4 * w * h];
        let z = compact(4 * w, &high, &mut low, &[0; 4], 1024).unwrap();
        let mut body = z[4..].to_vec();
        body.extend(low);
        let (lengths, scan) = expand(&body, 8 * w + 1, h).unwrap();
        assert_eq!(lengths, [0; 4]);
        assert_eq!(scan.len(), (8 * w + 1) * h);
        assert_eq!(&scan[..9], &[2, 0, 0, 0, 0, 0, 0, 255, 0]);
    }
    assert!(rows(MAX_AXIS + 1, 2, |_, _| Some(())).is_none());
    let b: Vec<u8> = [0, 2, 65535, u32::MAX, 7, 65536, 0, 0, 2, 1]
        .into_iter()
        .flat_map(u32::to_be_bytes)
        .collect();
    let mut z = table(&b).unwrap();
    assert_eq!(read_table(&z, 10).unwrap(), b);
    assert!(read_table(&z, 11).is_none());
    assert!(read_table(&z, 9).is_none());
    assert!(read_table(&z[..z.len() - 1], 10).is_none());
    z.push(0);
    assert!(read_table(&z, 10).is_none());
}

#[test]
fn archive_switch_is_opt_in_and_invalidates_resume() {
    use crate::container::{compress, decompress, Level};
    use crate::job::{Job, Speed};
    use std::fs;
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("input");
    let dst = tmp.path().join("output");
    let arc = tmp.path().join("trial.imgp");
    let part = tmp.path().join("trial.imgp.partial");
    fs::create_dir(&src).unwrap();
    let a = sample(135, false);
    let b = sample(37, true);
    for (name, f) in [("a.png", &a), ("b.png", &b), ("c.png", &a)] {
        fs::write(src.join(name), f).unwrap();
    }
    let mut job = Job::new();
    job.speed = Speed::Balanced;
    let run = |job: &Job| {
        compress(&src, &arc, Level::Bytes, false, 2, job).unwrap();
        fs::read(&arc).unwrap()
    };
    let standard = run(&job);
    fs::write(&part, &standard).unwrap();
    job.gradient_replay = true;
    let compact = run(&job);
    assert!(compact.len() < standard.len());
    assert!(job
        .take_logs()
        .iter()
        .any(|s| s.contains("可逆重建新增 1 帧")));
    fs::write(&part, &compact[..compact.len() * 3 / 4]).unwrap();
    assert_eq!(run(&job), compact);
    decompress(&arc, &dst, &job).unwrap();
    assert_eq!(fs::read(dst.join("a.png")).unwrap(), a);
    assert_eq!(fs::read(dst.join("b.png")).unwrap(), b);
    assert_eq!(fs::read(dst.join("c.png")).unwrap(), a);
    fs::write(&part, &compact).unwrap();
    job.gradient_replay = false;
    assert_eq!(run(&job), standard);
    job.gradient_replay = true;
    assert!(compress(&src, &arc, Level::Visual, true, 2, &job).is_err());
    job.speed = Speed::Fast;
    assert!(compress(&src, &arc, Level::Bytes, true, 2, &job).is_err());
}
