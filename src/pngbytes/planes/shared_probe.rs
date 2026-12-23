//! Measurement only. Store one compressed high lane per distinct value and
//! replay a temporary self-contained stream, without changing the archive format.
use super::*;
use std::io::{Seek, Write};

fn write_part(out: &mut impl Write, data: &[u8]) {
    out.write_all(&u32::try_from(data.len()).unwrap().to_le_bytes())
        .unwrap();
    out.write_all(data).unwrap();
}

fn read_num(input: &mut impl Read) -> usize {
    let mut buf = [0; 4];
    input.read_exact(&mut buf).unwrap();
    u32::from_le_bytes(buf) as usize
}

fn read_part(input: &mut impl Read) -> Vec<u8> {
    let n = read_num(input);
    assert!(n <= LIMIT);
    let mut v = vec![0; n];
    input.read_exact(&mut v).unwrap();
    v
}

#[test]
#[ignore = "requires MILC_PLANE_DIR with compatible 16-bit PNGs"]
fn shared_high_bytes() {
    let root = std::env::var_os("MILC_PLANE_DIR").unwrap();
    let mut files: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|x| x.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
        .collect();
    files.sort();
    assert!(!files.is_empty());
    let mut archive = tempfile::tempfile().unwrap();
    archive.write_all(b"PSHR").unwrap();
    archive
        .write_all(&(files.len() as u32).to_le_bytes())
        .unwrap();
    let mut expected = std::collections::BTreeMap::new();
    let mut bank: Vec<Vec<u8>> = Vec::new();
    let mut low_total = 0u64;
    let mut repeated = 0u64;
    for path in &files {
        let f = std::fs::read(path).unwrap();
        let name = path.file_name().unwrap().to_str().unwrap().as_bytes();
        expected.insert(name.to_vec(), Sha256::digest(&f));
        let body = pack(&f).expect("unsupported P16Z input");
        let (row, h) = shape(&body[..33]).unwrap();
        let n = row / 2 * h;
        low_total += n as u64;
        let count = u32::from_be_bytes(body[65..69].try_into().unwrap()) as usize;
        let start = 69 + 4 * count;
        let end = body.len() - n;
        let high = &body[start..end];
        let index = bank.iter().position(|b| b == high).unwrap_or(bank.len());
        write_part(&mut archive, name);
        archive.write_all(&(f.len() as u32).to_le_bytes()).unwrap();
        write_part(&mut archive, &body[..start]);
        archive.write_all(&(index as u32).to_le_bytes()).unwrap();
        if index == bank.len() {
            write_part(&mut archive, high);
            bank.push(high.to_vec());
        } else {
            repeated += high.len() as u64;
        }
        write_part(&mut archive, &body[end..]);
    }
    let size = archive.stream_position().unwrap();
    drop(bank);
    archive.rewind().unwrap();
    let mut magic = [0; 4];
    archive.read_exact(&mut magic).unwrap();
    assert_eq!(&magic, b"PSHR");
    let count = read_num(&mut archive);
    let mut dictionary = Vec::new();
    for _ in 0..count {
        let name = read_part(&mut archive);
        let size = read_num(&mut archive);
        let mut body = read_part(&mut archive);
        let i = read_num(&mut archive);
        if i == dictionary.len() {
            dictionary.push(read_part(&mut archive));
        }
        body.extend_from_slice(&dictionary[i]);
        body.extend_from_slice(&read_part(&mut archive));
        let restored = unpack(&body, size as u64).unwrap();
        assert_eq!(expected.remove(&name), Some(Sha256::digest(restored)));
    }
    assert!(expected.is_empty());
    assert_eq!(archive.stream_position().unwrap(), size);
    println!("files={count} high_entries={} low_bytes={low_total} reused_bytes={repeated} archive_bytes={size} verified={count}",dictionary.len());
}
