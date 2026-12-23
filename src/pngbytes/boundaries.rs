//! Regression checks for the bounded PNG paths. Reference code here deliberately
//! avoids the rolling table, vector kernels and streaming difference matcher.
use super::*;
use std::collections::HashMap;

fn sequence(n: usize) -> Vec<u8> {
    let mut seed = 71u32;
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect()
}

#[test]
fn window_matches_unbounded_index_including_collisions() {
    let mut model = MatchModel::new();
    let mut bytes = sequence(4 * WINDOW + 7);
    bytes.copy_within(0..WINDOW, WINDOW);
    bytes.copy_within(0..WINDOW, WINDOW * 3 + 1);
    for four in [false, true] {
        for d in [
            &bytes[..],
            &[7; 320],
            &[],
            &[1, 2],
            &[1, 2, 3],
            &bytes[..WINDOW + 4],
        ] {
            let prev = model.build_prev(d, four);
            let mut map = HashMap::new();
            for (i, &distance) in prev.iter().enumerate() {
                let expected = if i + if four { 4 } else { 3 } <= d.len() {
                    let key = if four {
                        u32::from_le_bytes(d[i..i + 4].try_into().unwrap())
                            .wrapping_mul(0x9e37_79b1)
                            >> 8
                    } else {
                        ((d[i] as u32) << 16) | ((d[i + 1] as u32) << 8) | d[i + 2] as u32
                    };
                    map.insert(key, i).map(|j| i - j).filter(|&v| v <= WINDOW)
                } else {
                    None
                };
                assert_eq!(
                    distance as usize,
                    expected.unwrap_or(0),
                    "position {i}, four {four}"
                );
            }
        }
        for distance in [WINDOW - 1, WINDOW, WINDOW + 1] {
            let mut d = vec![99; distance + 4];
            d[..4].copy_from_slice(&[1, 2, 3, 4]);
            d.copy_within(0..4, distance);
            assert_eq!(
                model.build_prev(&d, four)[distance] as usize,
                if distance > WINDOW { 0 } else { distance }
            );
        }
    }
    assert_eq!(model.head.len() * 4 + model.links.len() * 8, 512 * 1024);
}

#[test]
fn streaming_differences_match_full_comparison_and_cutoff() {
    let input = sequence(85000);
    for prm in [[0, 8, 0, 15], [6, 8, 0, 15], [9, 9, 4, 15]] {
        let flushes = [(900, 1), (18077, 2), (71000, 2)];
        let encoded = zlib_run(&input, prm, &flushes, None).unwrap();
        for shape in [0, 1, 2, 3] {
            let mut target = encoded.clone();
            if shape != 0 {
                for pos in [0, 16383, 16384, 32768, 71001] {
                    target[pos] ^= 71;
                }
            }
            if shape == 2 {
                target.truncate(target.len() - 3);
            }
            if shape == 3 {
                target.extend([1, 2, 3, 0]);
            }
            let expected: Vec<_> = target
                .iter()
                .enumerate()
                .filter(|(i, b)| encoded.get(*i) != Some(*b))
                .map(|(i, &b)| (i as u32, b))
                .collect();
            assert_eq!(
                zlib_diffs(&input, prm, &flushes, &target, expected.len()),
                Some((expected.clone(), encoded.len()))
            );
            if !expected.is_empty() {
                assert!(zlib_diffs(&input, prm, &flushes, &target, expected.len() - 1).is_none());
            }
        }
    }
}

#[test]
fn inflation_rejects_one_extra_byte_for_each_block_type() {
    let plain = vec![1; 60_000];
    for (level, strategy, ty) in [(0, 0, 0), (6, 4, 1), (6, 0, 2)] {
        let z = zlib_run(&plain, [level, 8, strategy, 15], &[], None).unwrap();
        assert_eq!((z[2] >> 1) & 3, ty);
        assert_eq!(inflate(&z[2..], plain.len()).unwrap().data, plain);
        assert!(inflate(&z[2..], plain.len() - 1).is_err());
        assert!(inflate(&z[2..], 0).is_err());
        assert!(inflate(&z[2..4], plain.len()).is_err());
    }
}

fn header(w: u32, h: u32, depth: u8, kind: u8, interlace: u8) -> Vec<u8> {
    let mut v = w.to_be_bytes().to_vec();
    v.extend(h.to_be_bytes());
    v.extend([depth, kind, 0, 0, interlace]);
    v
}

fn file(hdr: &[u8], z: &[u8]) -> Vec<u8> {
    let mut f = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |name: &[u8; 4], body: &[u8], mask: u32| {
        f.extend((body.len() as u32).to_be_bytes());
        f.extend(name);
        f.extend(body);
        f.extend((chunk_crc(name, body) ^ mask).to_be_bytes());
    };
    chunk(b"IHDR", hdr, 0);
    chunk(b"tEXt", b"Title\0Test", 31);
    if hdr[9] == 3 {
        chunk(b"PLTE", &[0; 6], 0);
    }
    let split = z.len().min(1);
    chunk(b"IDAT", &z[..split], 0);
    chunk(b"IDAT", &[], 0);
    chunk(b"IDAT", &z[split..], 1);
    chunk(b"IEND", &[], 0);
    f.extend([0, 3, 255, 17]);
    f
}

#[test]
fn tiny_adam7_packed_rows_and_filtered_edges() {
    let mut sp = Splitter::new();
    let mut pairs = vec![];
    for (w, h) in [(1, 1), (1, 9), (9, 1), (3, 5), (17, 13)] {
        for (depth, kind, interlace) in [
            (8, 2, 0),
            (8, 6, 0),
            (8, 2, 1),
            (8, 6, 1),
            (1, 3, 0),
            (2, 3, 0),
            (4, 3, 0),
            (8, 3, 0),
        ] {
            let hdr = header(w, h, depth, kind, interlace);
            let raw = if kind == 3 {
                vec![0; (1 + (w as usize * depth as usize).div_ceil(8)) * h as usize]
            } else {
                let rgba = sequence((w * h * 4) as usize);
                let filters: Vec<_> = (0..h * 7).map(|i| (i % 5) as u8).collect();
                refilter(
                    &rgba,
                    &filters,
                    w as usize,
                    h as usize,
                    if kind == 2 { 3 } else { 4 },
                    interlace,
                )
            };
            assert_eq!(scan_size(&hdr), Some(raw.len()));
            let z = zlib_run(&raw, [6, 8, 0, 15], &[], None).unwrap();
            let png = file(&hdr, &z);
            let img = sp.add_ordered(&png, Order::Plain).unwrap();
            pairs.push((img, png));
        }
    }
    let (st, tok) = sp.finish();
    let mut j = Joiner::new(&st, &tok);
    for (img, original) in pairs {
        assert_eq!(j.next(&img), original);
    }
    j.finish().unwrap();
}

#[test]
fn rejected_input_leaves_splitter_clean() {
    let mut sp = Splitter::new();
    let hdr = header(1, 1, 8, 6, 0);
    let z = zlib_run(&[0; 6], [6, 8, 0, 15], &[], None).unwrap();
    for png in [
        file(&hdr, &[]),
        file(&hdr, &[120]),
        file(&hdr, &z),
        file(&header(0, 1, 8, 6, 0), &z),
        file(&header(u32::MAX, u32::MAX, 8, 6, 0), &z),
    ] {
        assert!(sp.add(&png).is_none());
        assert!(diagnose(&png).is_none());
        assert!(sp.st.0.is_empty());
    }
    let z = zlib_run(&[0; 5], [6, 8, 0, 15], &[], None).unwrap();
    let png = file(&hdr, &z);
    let img = sp.add(&png).unwrap();
    let (st, tok) = sp.finish();
    for (extra, cut) in [(true, 0), (false, 1)] {
        let mut structure = st.clone();
        if extra {
            structure.push(1);
        }
        let mut j = Joiner::new(&structure, &tok[..tok.len() - cut]);
        assert_eq!(j.next(&img), png);
        assert!(j.finish().is_err());
    }
}

// Source decisions must be preserved even across ordinary/modeled members,
// noncanonical CRCs, split IDATs and an in-stream flush.
fn replay_input() -> (Vec<u8>, Vec<u8>) {
    let hdr = header(185, 91, 8, 2, 0);
    let mut raw = sequence(scan_size(&hdr).unwrap());
    for row in raw.chunks_exact_mut(556) {
        row[0] = 0;
        for b in &mut row[1..] {
            *b &= 31;
        }
    }
    (hdr, raw)
}

#[test]
fn alternate_profile_forks_after_modeled_prefix_and_roundtrips() {
    let (hdr, raw) = replay_input();
    let original = zlib_run(&raw, [9, 8, 0, 15], &[], None).unwrap();
    let far = zlib_run(&raw, [9, 8, replay::FAR, 15], &[], None).unwrap();
    assert_ne!(original, far);
    let mut changed = far.clone();
    changed[1] = 0x9c;
    let mut unmatched = far.clone();
    *unmatched.last_mut().unwrap() ^= 1;
    let sync = zlib_run(&raw, [9, 8, replay::FAR, 15], &[(20000, 2)], None).unwrap();
    let mut base = Splitter::new();
    let mut trial = ReplayTrial::default();
    let mut images = Vec::new();
    for (z, hits) in [
        (&unmatched, 0),
        (&original, 0),
        (&far, 1),
        (&changed, 2),
        (&unmatched, 2),
        (&sync, 3),
    ] {
        let f = file(&hdr, z);
        let img = base.add_replay(&f, Order::Raw, &mut trial).unwrap();
        assert_eq!(trial.hits, hits);
        images.push((img, f));
    }
    let alt = trial.finish().unwrap();
    assert_eq!(alt.stats.zlib, 4);
    assert_eq!(base.stats.modeled, 5);
    for branch in [base, alt] {
        let (st, tok) = branch.finish();
        let mut joiner = Joiner::new(&st, &tok);
        for (img, f) in &images {
            assert_eq!(&joiner.next(img), f);
        }
        joiner.finish().unwrap();
    }
}

#[test]
fn replay_recovers_small_filtered_symbol_buffers() {
    let (hdr, raw) = replay_input();
    let z = zlib_run(&raw, [9, 5, 1, 15], &[], None).unwrap();
    let png = file(&hdr, &z);
    let mut sp = Splitter::new();
    let mut trial = ReplayTrial::default();
    let img = sp.add_replay(&png, Order::Raw, &mut trial).unwrap();
    assert_eq!(trial.hits, 1);
    let (st, tok) = trial.finish().unwrap().finish();
    let mut j = Joiner::new(&st, &tok);
    assert_eq!(j.next(&img), png);
    j.finish().unwrap();
}

#[test]
fn replay_ignores_invalid_profiles_and_abandons_large_prefix() {
    let (hdr, raw) = replay_input();
    for p in [
        [9, 8, 129, 15],
        [9, 8, replay::FAR, 12],
        [3, 8, replay::FAR, 15],
        [9, 0, replay::FAR, 15],
    ] {
        assert!(zlib_run(&raw, p, &[], None).is_none());
    }
    let far = zlib_run(&raw, [9, 8, replay::FAR, 15], &[], None).unwrap();
    let mut sp = Splitter::new();
    let mut trial = ReplayTrial::default();
    sp.st.0.resize((4 << 20) + 1, 0);
    sp.add_replay(&file(&hdr, &far), Order::Raw, &mut trial)
        .unwrap();
    assert_eq!(trial.hits, 0);
    assert!(trial.finish().is_none());
}
