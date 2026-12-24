use std::{fs, path::Path, process::Command};
const CLI: &str = env!("CARGO_BIN_EXE_milc-cli");
fn run(root: &Path, args: &[&str], ok: bool) {
    let out = Command::new(CLI)
        .current_dir(root)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(out.status.success(), ok, "{args:?} {out:?}");
    assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked"));
}
fn sample() -> milc::RgbaImage {
    let mut state = 17u32;
    let mut px = vec![0; 128 * 128 * 4];
    for (i, p) in px.chunks_exact_mut(4).enumerate() {
        for x in &mut p[..3] {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *x = (state >> 24) as u8;
        }
        p[3] = i as u8;
    }
    milc::RgbaImage { w: 128, h: 128, px }
}
#[test]
fn incompatible_policies_fail_without_overwriting() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path();
    fs::write(root.join("in.png"), include_bytes!("../assets/icon.png")).unwrap();
    fs::write(root.join("out"), "keep").unwrap();
    for args in [
        "--auto --gpu",
        "--pattern off --auto",
        "--auto --detail-fast",
        "--level lossy --webp-method auto --auto",
        "--level lossy --auto --target-bytes 1",
        "--adaptive",
        "--level bytes --classic-pixel --speed max",
        "--level visual --wavelet --speed max",
        "--level pixel --context-mix",
        "--level lossy --target-bytes 0",
        "--level lossy --target-bytes 10 --target-percent 35",
        "--level lossy --quality 80 --target-bytes 10",
        "--level lossy --min-s2 101",
        "--level lossy --alpha-error 128",
        "--level bytes --alpha-error 1",
        "--speed max --adaptive --wavelet",
        "--speed max --level pixel --classic-pixel --local-bands",
        "--speed max --level visual --local-bands",
        "--speed max --level lossy --local-bands",
        "--speed high --local-bands",
        "--speed high --packet-mode joint",
        "--level bytes --speed high --deflate-replay",
        "--level bytes --speed balanced --deflate-replay",
        "--level pixel --speed max --deflate-replay",
        "--level visual --speed max --deflate-replay",
        "--level lossy --speed max --deflate-replay",
        "--speed max --packet-mode",
        "--speed max --packet-mode unknown",
        "--speed max --texture-mode",
        "--speed max --texture-mode unknown",
        "--speed high --texture-mode dictionary",
        "--speed max --level pixel --classic-pixel --texture-mode nonlocal",
        "--speed max --level visual --texture-mode deep",
        "--speed max --level lossy --texture-mode auto",
        "--speed max --level lossy --texture-mode pretrained",
        "--speed max --level lossy --texture-mode distribution",
        "--speed max --level lossy --texture-mode atlas",
        "--speed max --packet-mode joint --texture-mode auto",
        "--speed max --level pixel --classic-pixel --packet-mode shared",
        "--speed max --level visual --packet-mode tree",
        "--speed max --level lossy --packet-mode joint",
    ] {
        let mut c = vec!["compress", "in.png", "out"];
        c.extend(args.split_whitespace());
        run(root, &c, false);
        assert_eq!(fs::read(root.join("out")).unwrap(), b"keep");
    }
}
#[test]
fn absolute_budget_and_bounded_alpha() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path();
    let img = sample();
    fs::write(
        root.join("in.png"),
        milc::imageio::encode_png(&img).unwrap(),
    )
    .unwrap();
    run(
        root,
        &[
            "compress",
            "in.png",
            "out",
            "--level",
            "lossy",
            "--target-bytes",
            "18500",
            "--alpha-error",
            "5",
            "--webp-method",
            "4",
        ],
        true,
    );
    assert!(fs::metadata(root.join("out")).unwrap().len() <= 18500);
    run(root, &["decompress", "out", "restored"], true);
    let pixels = image::open(root.join("restored/in.png"))
        .unwrap()
        .to_rgba8();
    let mut changed = false;
    for (&a, &b) in img
        .px
        .iter()
        .skip(3)
        .step_by(4)
        .zip(pixels.as_raw().iter().skip(3).step_by(4))
    {
        assert!(a.abs_diff(b) <= 5);
        if a == 0 || a == 255 {
            assert_eq!(a, b)
        }
        changed |= a != b;
    }
    assert!(changed);
    let old = fs::read(root.join("out")).unwrap();
    run(
        root,
        &[
            "compress",
            "in.png",
            "out",
            "--level",
            "lossy",
            "--target-bytes",
            "2",
        ],
        false,
    );
    assert_eq!(fs::read(root.join("out")).unwrap(), old);
}
#[test]
fn local_bands_preserve_png_tail_and_accept_multiple_shards() {
    run_subband_shards(&["--local-bands"]);
}

#[test]
fn packet_modes_preserve_png_tail_and_accept_multiple_shards() {
    for mode in ["tree", "shared", "joint", "auto"] {
        run_subband_shards(&["--packet-mode", mode]);
    }
}

#[test]
fn texture_prefixes_preserve_png_tail_across_shards() {
    for mode in ["dictionary", "nonlocal", "deep", "auto", "pretrained", "distribution", "atlas"] {
        run_subband_shards(&["--texture-mode", mode]);
    }
}

fn run_subband_shards(options: &[&str]) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let src = root.join("src");
    fs::create_dir(&src).unwrap();
    let mut image = sample();
    for i in 0..3 {
        image.px[i] ^= 1;
        let mut bytes = milc::imageio::encode_png(&image).unwrap();
        bytes.extend(b"\0after-IEND");
        fs::write(src.join(format!("{i}.png")), bytes).unwrap();
    }
    let mut args = vec![
        "compress", "src", "out", "--speed", "max", "--threads", "2",
        "--level", "bytes", "--no-resume",
    ];
    args.extend_from_slice(options);
    run(root, &args, true);
    run(root, &["decompress", "out", "restored"], true);
    for i in 0..3 {
        let name = format!("{i}.png");
        assert_eq!(
            fs::read(root.join("restored").join(&name)).unwrap(),
            fs::read(src.join(&name)).unwrap()
        );
    }
}

#[test]
fn extra_models_roundtrip_hidden_rgb_and_trailing_bytes() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path();
    let mut bytes = milc::imageio::encode_png(&sample()).unwrap();
    bytes.extend(b"tail\0after-IEND");
    fs::write(root.join("in.png"), &bytes).unwrap();
    run(
        root,
        &[
            "compress",
            "in.png",
            "out",
            "--speed",
            "high",
            "--context-mix",
            "--wavelet",
        ],
        true,
    );
    run(root, &["decompress", "out", "restored"], true);
    assert_eq!(fs::read(root.join("restored/in.png")).unwrap(), bytes);
}
#[cfg(feature = "native-codecs")]
#[test]
fn jpeg_roundtrip_and_tamper_detection() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path();
    let orig = include_bytes!("data/grain.jpg");
    fs::write(root.join("in.jpg"), orig).unwrap();
    run(
        root,
        &["compress", "in.jpg", "out", "--speed", "max", "--jpeg-xl"],
        true,
    );
    let mut bytes = fs::read(root.join("out")).unwrap();
    let tag = bytes.windows(4).position(|p| p == b"JXLR").unwrap();
    assert!(bytes.len() < orig.len());
    run(root, &["decompress", "out", "restored"], true);
    assert_eq!(fs::read(root.join("restored/in.jpg")).unwrap(), orig);
    bytes[tag + 16] ^= 1;
    fs::write(root.join("damaged"), bytes).unwrap();
    run(root, &["decompress", "damaged", "bad"], false);
}
#[cfg(feature = "native-codecs")]
#[test]
fn min_s2_hundred_never_allows_pixel_errors() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path();
    let img = sample();
    fs::write(
        root.join("in.png"),
        milc::imageio::encode_png(&img).unwrap(),
    )
    .unwrap();
    run(
        root,
        &[
            "compress",
            "in.png",
            "out",
            "--level",
            "lossy",
            "--quality",
            "5",
            "--min-s2",
            "100",
            "--lossy-codec",
            "auto",
        ],
        true,
    );
    run(root, &["decompress", "out", "restored"], true);
    assert_eq!(
        image::open(root.join("restored/in.png"))
            .unwrap()
            .to_rgba8()
            .as_raw(),
        &img.px
    );
}

#[test]
fn automatic_modes_verify_and_preserve_constraints() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path();
    let img = sample();
    let bytes = milc::imageio::encode_png(&img).unwrap();
    fs::write(root.join("in.png"), &bytes).unwrap();
    for speed in ["fast", "balanced", "high", "max"] {
        run(root, &["compress", "in.png", "a.imgp", "--auto", "--speed", speed,
            "--level", "bytes", "--memory-mib", "512"], true);
        run(root, &["decompress", "a.imgp", speed], true);
        assert_eq!(fs::read(root.join(speed).join("in.png")).unwrap(), bytes);
    }
    run(root, &["compress", "in.png", "target.imgp", "--speed", "high",
        "--level", "lossy", "--target-bytes", "65536", "--alpha-error", "2", "--auto"], true);
    assert!(fs::metadata(root.join("target.imgp")).unwrap().len() <= 65536);
    run(root, &["compress", "in.png", "q.imgp", "--auto", "--level", "lossy",
        "--quality", "80", "--speed", "max", "--min-s2", "100"], milc::NATIVE_CODECS);
    if !milc::NATIVE_CODECS {
        assert!(!root.join("q.imgp").exists());
    }
}

#[test]
fn high_preset_compares_tiny_png_groups_and_restores_originals() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = root.join("set");
    fs::create_dir(&source).unwrap();
    let mut img = sample();
    for n in 0..3 {
        img.px[0] = n;
        let mut file = milc::imageio::encode_png(&img).unwrap();
        file.extend_from_slice(b"keep the tail");
        fs::write(source.join(format!("{n}.png")), file).unwrap();
    }
    for speed in ["balanced", "high"] {
        let result = Command::new(CLI)
            .current_dir(root)
            .args(["compress", "set", speed, "--auto", "--speed", speed, "--threads", "1"])
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        let mut log = result.stdout;
        log.extend_from_slice(&result.stderr);
        assert_eq!(String::from_utf8_lossy(&log).contains("小图整块比较"), speed == "high");
    }
    let length = |name: &str| fs::metadata(root.join(name)).unwrap().len();
    assert!(length("high") <= length("balanced"));
    run(root, &["decompress", "high", "restored"], true);
    for n in 0..3 {
        let name = format!("{n}.png");
        assert_eq!(fs::read(root.join("restored").join(&name)).unwrap(), fs::read(source.join(name)).unwrap());
    }
}
