// SPDX-License-Identifier: Apache-2.0
fn build_webp() {
    let root = std::path::Path::new("third_party/libwebp");
    let mut build = cc::Build::new();
    build
        .include(root)
        .include("src/lossy")
        .define("NDEBUG", "1")
        .define("_THREAD_SAFE", "1")
        .file("src/lossy/webp.c");
    if build.get_compiler().is_like_msvc() {
        build.define("_CRT_SECURE_NO_WARNINGS", "1");
    } else {
        build.flag_if_supported("-fvisibility=hidden");
    }
    match std::env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
        "x86_64" => {
            build.define("WEBP_HAVE_SSE2", "1");
        }
        "aarch64" => {
            build.define("WEBP_HAVE_NEON", "1");
        }
        _ => {}
    }
    for dir in ["sharpyuv", "src/dec", "src/enc", "src/dsp", "src/utils"] {
        let mut files: Vec<_> = std::fs::read_dir(root.join(dir))
            .unwrap()
            .map(|f| f.unwrap().path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "c"))
            .collect();
        files.sort();
        build.files(files);
    }
    build.compile("milc_webp");
    println!("cargo:rerun-if-changed=third_party/libwebp");
    println!("cargo:rerun-if-changed=src/lossy/webp.c");
    println!("cargo:rerun-if-changed=src/lossy/milc_rate.h");
}

// 编译随仓库附带的 zlib 1.3.1，用于 PNG 压缩流的逐字节重建。
fn main() {
    build_webp();
    let files = [
        "adler32.c",
        "crc32.c",
        "deflate.c",
        "inffast.c",
        "inflate.c",
        "inftrees.c",
        "trees.c",
        "zutil.c",
    ];
    let mut build = cc::Build::new();
    build.file("src/pngbytes/far.c");
    println!("cargo:rerun-if-changed=src/pngbytes/far.c");
    for f in files {
        build.file(format!("zlib-1.3.1/{f}"));
    }
    build
        .include("zlib-1.3.1")
        .opt_level(2)
        .warnings(false)
        .compile("zclassic");
    println!("cargo:rerun-if-changed=zlib-1.3.1");

    if std::env::var_os("CARGO_FEATURE_NATIVE_CODECS").is_some() {
        let mut codec = cc::Build::new();
        codec
            .file("src/native.c")
            .define("JXL_STATIC_DEFINE", None)
            .define("AVIF_STATIC", None);
        for key in ["MILC_JXL_DIR", "MILC_AVIF_DIR"] {
            println!("cargo:rerun-if-env-changed={key}");
            let sdk = std::path::PathBuf::from(
                std::env::var_os(key)
                    .unwrap_or_else(|| panic!("Set {key} to the static SDK directory")),
            );
            codec.include(sdk.join("include"));
            println!(
                "cargo:rustc-link-search=native={}",
                sdk.join("lib").display()
            );
        }
        codec.compile("milc_codecs");
        println!("cargo:rerun-if-env-changed=MILC_JXL_SRC");
        let src = std::path::PathBuf::from(
            std::env::var_os("MILC_JXL_SRC")
                .expect("Set MILC_JXL_SRC to the matching libjxl source"),
        );
        let sdk = std::path::PathBuf::from(std::env::var_os("MILC_JXL_DIR").unwrap());
        let mut score = cc::Build::new();
        score
            .cpp(true)
            .std("c++17")
            .warnings(false)
            .debug(false)
            .opt_level(2)
            .include(&src)
            .include(src.join("third_party/highway"))
            .include(sdk.join("include"))
            .define("JXL_STATIC_DEFINE", None)
            .define("NDEBUG", None)
            .define("JPEGXL_ENABLE_SKCMS", "1")
            .define("JPEGXL_ENABLE_TRANSCODE_JPEG", "1")
            .define("JPEGXL_ENABLE_BOXES", "1")
            .define("JXL_INTERNAL_LIBRARY_BUILD", None)
            .flag_if_supported("/EHsc")
            .file("src/quality.cc");
        for file in [
            "tools/no_memory_manager.cc",
            "tools/gauss_blur.cc",
            "tools/ssimulacra2.cc",
        ] {
            let path = src.join(file);
            println!("cargo:rerun-if-changed={}", path.display());
            score.file(path);
        }
        score.compile("milc_quality");
        println!("cargo:rerun-if-changed=src/quality.cc");
        for lib in [
            "jxl",
            "jxl_cms",
            "hwy",
            "brotlienc",
            "brotlidec",
            "brotlicommon",
            "avif",
            "aom",
        ] {
            println!("cargo:rustc-link-lib=static={lib}");
        }
        match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
            Ok("windows") => println!("cargo:rustc-link-lib=advapi32"),
            Ok("macos") => println!("cargo:rustc-link-lib=c++"),
            _ => println!("cargo:rustc-link-lib=stdc++"),
        }
        println!("cargo:rerun-if-changed=src/native.c");
    }

    // Windows：把 assets/icon.ico 作为资源嵌入 exe，资源管理器与任务栏即显示应用图标。
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed=assets/icon.ico");
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        if let Err(e) = res.compile() {
            println!("cargo:warning=嵌入图标失败（不影响功能）：{e}");
        }
    }
}
