use std::fs;
use std::process::Command;

const CLI: &str = env!("CARGO_BIN_EXE_milc-cli");

#[test]
fn default_archive_preserves_png_metadata_duplicate_paths_and_opaque_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let work = dir.path();
    fs::create_dir_all(work.join("source/ui")).unwrap();
    let mut png = include_bytes!("../assets/icon.png").to_vec();
    png.extend_from_slice(b"after-IEND\0");
    let files: [(&str, &[u8]); 4] = [
        ("icon.png", &png),
        ("ui/图标 copy.png", &png),
        ("ui/data.bin", b"\0\xff\x10"),
        ("empty", b""),
    ];
    for (name, bytes) in files {
        fs::write(work.join("source").join(name), bytes).unwrap();
    }
    let run = |args: &[&str]| {
        Command::new(CLI)
            .current_dir(work)
            .args(args)
            .output()
            .unwrap()
    };
    for args in [
        ["compress", "source", "sample.imgp"],
        ["decompress", "sample.imgp", "restored"],
    ] {
        let output = run(&args);
        assert!(output.status.success(), "{output:?}");
    }
    for (name, bytes) in files {
        assert_eq!(fs::read(work.join("restored").join(name)).unwrap(), bytes);
    }

    let mut arc = fs::read(work.join("sample.imgp")).unwrap();
    arc.truncate(arc.len() - 1);
    fs::write(work.join("truncated.imgp"), arc).unwrap();
    let result = run(&["decompress", "truncated.imgp", "incomplete"]);
    assert!(!result.status.success());
    assert!(!String::from_utf8_lossy(&result.stderr).contains("panicked"));
}

#[test]
fn shared_bases_restore_without_originals_or_sidecar() {
    let work = tempfile::tempdir().unwrap();
    let arc = work.path().join("sample.imgp");
    let mut files = Vec::new();
    {
        let source = tempfile::tempdir().unwrap();
        let mut seed = 17u32;
        let px: Vec<u8> = (0..96 * 96 * 4)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect();
        for n in 0..12u8 {
            let mut img = milc::RgbaImage {
                w: 96,
                h: 96,
                px: px.iter().map(|x| x.wrapping_add(n * 7)).collect(),
            };
            if n % 2 == 1 {
                for row in img.px.chunks_exact_mut(96 * 4) {
                    for x in 0..48 {
                        for c in 0..4 {
                            row.swap(4 * x + c, 4 * (95 - x) + c);
                        }
                    }
                }
            }
            img.px[n as usize * 37] ^= 87;
            let data = milc::imageio::encode_png(&img).unwrap();
            let name = format!("item{n:02}.png");
            fs::write(source.path().join(&name), &data).unwrap();
            files.push((name, data));
        }
        let result = Command::new(CLI)
            .arg("compress")
            .arg(source.path())
            .arg(&arc)
            .args([
                "--level",
                "bytes",
                "--speed",
                "balanced",
                "--shared-bases",
                "--threads",
                "1",
            ])
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        assert!(
            fs::read(&arc).unwrap().windows(4).any(|s| s == b"BDIC"),
            "{result:?}"
        );
    }
    let dest = tempfile::tempdir().unwrap();
    let only = dest.path().join("independent.imgp");
    fs::copy(&arc, &only).unwrap();
    work.close().unwrap();
    let result = Command::new(CLI)
        .current_dir(dest.path())
        .args(["decompress", "independent.imgp", "restored"])
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    for (name, data) in files {
        assert_eq!(
            fs::read(dest.path().join("restored").join(name)).unwrap(),
            data
        );
    }
}

#[test]
fn maximum_shared_selects_a_complete_readable_candidate() {
    let work = tempfile::tempdir().unwrap();
    let root = work.path();
    fs::create_dir(root.join("source")).unwrap();
    let mut files = Vec::new();
    for i in 0..4u8 {
        let mut img = milc::RgbaImage {
            w: 17,
            h: 9,
            px: (0..17 * 9 * 4)
                .map(|j| (j as u8).wrapping_mul(29))
                .collect(),
        };
        img.px[i as usize * 21] ^= 255;
        img.px[3] = 0;
        let mut data = milc::imageio::encode_png(&img).unwrap();
        data.extend_from_slice(&[0, 0, 0xff, i, 0]);
        let name = format!("测试-{i}.png");
        fs::write(root.join("source").join(&name), &data).unwrap();
        files.push((name, data));
    }
    let run = |args: &[&str]| {
        Command::new(CLI)
            .current_dir(root)
            .args(args)
            .output()
            .unwrap()
    };
    for (label, shared) in [("max.imgp", false), ("shared.imgp", true)] {
        let mut args = vec![
            "compress",
            "source",
            label,
            "--level",
            "bytes",
            "--speed",
            "max",
            "--threads",
            "1",
            "--no-resume",
        ];
        if shared {
            args.push("--shared-bases");
        }
        let result = run(&args);
        assert!(result.status.success(), "{result:?}");
        if shared {
            let log = String::from_utf8_lossy(&result.stderr).to_string()
                + &String::from_utf8_lossy(&result.stdout);
            assert!(log.contains("极限择优"), "{log}");
        }
    }
    let size = |name: &str| fs::metadata(root.join(name)).unwrap().len();
    assert!(size("shared.imgp") <= size("max.imgp"));
    assert!(run(&["decompress", "shared.imgp", "out"]).status.success());
    for (n, bytes) in files {
        assert_eq!(fs::read(root.join("out").join(n)).unwrap(), bytes);
    }
    for (mode, speed) in [("pixel", "max"), ("bytes", "fast"), ("bytes", "high")] {
        assert!(!run(&[
            "compress",
            "source",
            "bad.imgp",
            "--level",
            mode,
            "--speed",
            speed,
            "--shared-bases"
        ])
        .status
        .success());
        assert!(!root.join("bad.imgp").exists());
    }
}

#[test]
fn maximum_detail_keeps_the_original_png_and_requires_no_sidecar() {
    let work = tempfile::tempdir().unwrap();
    let root = work.path();
    let mut seed = 47u32;
    let mut img = milc::RgbaImage {
        w: 131,
        h: 97,
        px: Vec::new(),
    };
    for i in 0..img.w * img.h {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let g = (seed >> 24) as u8;
        let r = if i % 3 == 0 { 255 } else { g / 2 };
        let a = if i % 7 == 0 { 0 } else { 255 };
        img.px.extend_from_slice(&[r, g, r / 2 + g / 2, a]);
    }
    let mut png = milc::imageio::encode_png(&img).unwrap();
    let comment = b"tEXtComment\0unmodified!";
    let mut chunk = ((comment.len() - 4) as u32).to_be_bytes().to_vec();
    chunk.extend_from_slice(comment);
    chunk.extend_from_slice(&crc32fast::hash(comment).to_be_bytes());
    png.splice(33..33, chunk);
    png.extend_from_slice(b"\x00post-IEND\xff");
    let run = |args: &[&str], disable_deep: bool| {
        let mut cmd = Command::new(CLI);
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("MILC_") {
                cmd.env_remove(key);
            }
        }
        if disable_deep {
            cmd.env("MILC_MULTISCALE", "off");
        }
        let result = cmd.current_dir(root).args(args).output().unwrap();
        assert!(result.status.success(), "{result:?}");
    };
    fs::write(root.join("texture.png"), &png).unwrap();
    for out in ["first.imgp", "second.imgp", "previous.imgp"] {
        run(
            &[
                "compress",
                "texture.png",
                out,
                "--level",
                "bytes",
                "--speed",
                "max",
                "--threads",
                "1",
                "--no-resume",
            ],
            out == "previous.imgp",
        );
    }
    let arc = fs::read(root.join("first.imgp")).unwrap();
    let previous = fs::read(root.join("previous.imgp")).unwrap();
    assert!(previous.windows(5).any(|s| s == b"MLC\x0e\xfe"));
    if arc.len() < previous.len() {
        assert!(arc.windows(5).any(|s| s == b"MLC\x0f\xfe"));
    } else {
        assert_eq!(arc, previous);
    }
    assert_eq!(arc, fs::read(root.join("second.imgp")).unwrap());
    fs::remove_file(root.join("texture.png")).unwrap();
    run(&["decompress", "first.imgp", "decoded"], true);
    assert_eq!(png, fs::read(root.join("decoded/texture.png")).unwrap());
}
