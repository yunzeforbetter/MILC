<p align="center"><img src="assets/logo.png" width="92" height="92" alt="MILC"></p>

# MILC · Multi-Image Lossless Codec

**English** · [简体中文](README-zh.md) · By **云泽** · [Apache-2.0](LICENSE) · [NOTICE](NOTICE)

MILC packs images into a single `.imgp` archive. It reuses shapes, color relationships and prediction history across icons, sprites, textures, emoji and related PNGs at different resolutions. A graphical application and a command-line tool are available. Recipients need MILC to unpack an archive. Use standalone image files when direct display in a browser matters.

**For matching SHA-256 hashes, choose file lossless with balanced speed.** Use pixel lossless when a workflow only needs the decoded RGBA samples. Choose lossy for previews or a strict output budget. Compression verifies the archive by default. Keep the originals until you have tested extraction, and keep a compatible decoder alongside long-lived archives.

**Choosing a preset.** On 635 PNGs packed as four directories, Balanced saved **42.94%** in file mode and **44.71%** in pixel mode. Keeping the originals cost just 109,661 B more. File mode saved **21.53%** on 162 specialized 16-bit PNGs. The bundled assets compressed best with tar + XZ. [See times, verification and limits](#bench)

[Quick start](#start) · [Modes](#modes) · [Codec comparisons](#bench) · [How it works](#design) · [Tuning and testing](#tuning) · [License and contributions](#license)

<a id="start"></a>
## Quick start

On Windows, extract the release bundle, open `milc-gui.exe`, select a file or directory and choose an archive outside the input tree. Pick lossless or lossy compression. Extract to a fresh directory for validation.

**Choose a fidelity mode and a speed preset.** The GUI defaults to balanced file lossless with verification and resumable blocks enabled. Lossy mode also takes a quality, a percentage cap or a byte cap. Advanced settings contain resource limits and verification. Add `--auto` to use the GUI policy in the CLI. Omit it to keep existing commands unchanged. Manual algorithm flags cannot be mixed with `--auto`.

To build from source, install Rust, Cargo and a C/C++ toolchain. Windows requires MSVC and the Windows SDK. Run this example from the repository root to round-trip the included assets.

```powershell
cargo build --release --locked --bin milc-cli --bin milc-gui
.\target\release\milc-cli.exe compress .\assets .\sample.imgp --auto --level bytes --speed balanced
.\target\release\milc-cli.exe decompress .\sample.imgp .\restored
```

`build_windows.cmd` writes to `dist\windows`. On macOS, install rustup and the Xcode command line tools, then run `sh build_macos.sh`. The standard build includes WebP. The optional Windows build uses `tools/build_native_windows.ps1` and writes to `dist\windows-full`. It needs VS 2022, CMake, NASM, Perl and the native sources specified by the script. It adds AVIF, JPEG XL and SSIMULACRA2 support.

**macOS CI.** Pushes and pull requests run native tests on Intel (`macos-26-intel`). For native Apple Silicon tests, go to **Actions → CI → Run workflow**, enable `macos_arm64` and select the branch. Both paths build `dist/macos/MILC.app` and `dist/macos/milc-cli`, verify the x86_64 and arm64 slices and ad hoc signatures, then use the packaged CLI to round-trip `assets` and compare every file byte for byte.

<a id="modes"></a>
## Choose what must survive, then choose a search budget

| `--level` | What survives extraction | When to use it |
|---|---|---|
| `bytes` · file lossless | Original contents, embedded metadata, compressed streams and hidden colors. Each file can be checked by hash. | Default. Backups, signed files and source delivery. Filesystem dates, permissions, empty directories and hard-link relationships are outside the guarantee. |
| `pixel` · pixel lossless | Dimensions and all RGBA8 values of supported static images, including RGB under zero alpha. | Image processing, textures and editing. Coded images are written as PNG. File hashes, palette order, color profiles and metadata can change. |
| `visual` · visible pixels | Alpha and colors at every pixel with nonzero alpha. RGB under zero alpha may become zero. | Composited display. Prefer `pixel` if later filtering, resizing or editing uses hidden colors. |
| `lossy` | Dimensions and, by default, exact alpha. Color changes are allowed. | Previews and size-limited delivery. Defaults to WebP at quality 80. Even quality 100 allows loss. |

The last three modes primarily process static PNG, BMP and TGA images that decode to 8-bit samples. APNG, 16-bit inputs and unsupported files can use the original-file path. All four modes can process eligible 16-bit RGBA PNGs in parallel. Use `bytes` to preserve ICC, EXIF, text chunks and animation. Archives do not provide encryption.

**16-bit RGBA PNGs.** Use Balanced file mode with verification and default block sizing for exact recovery. All four modes can split the byte lanes of eligible PNGs and restore the original files. Fast file mode skips that analysis. The lossy quality control does not affect files preserved on the original-file path. A small block size can split a PNG.

**Exact gradient replay.** Balanced file mode tries a high-byte gradient formula and a compressed list of chunk lengths. High and Max also try to derive chunk boundaries scanline by scanline. MILC omits the list only after the entire PNG matches byte for byte. Keep a compatible reader for `GROW` frames. [Gradient replay](docs/gradient-replay.md) · [Parallel extraction](docs/bulk-png.md) · [Low-byte study](docs/low-byte-analysis.md)

**Compatibility.** The new reader accepts previous archives. Older readers reject P16Z outside file mode. For an older reader, select the basic file encoding option in advanced settings and test extraction. Keep a matching reader for extended frames. JPEG XL and AVIF frames require a full build. Extraction automatically limits parallel PNG replays by memory budget. To reduce concurrency on a low-memory machine, use `--memory-mib 512`.

| `--speed` | GUI and `--auto` search strategy | Use case |
|---|---|---|
| `fast` | Prioritizes packing existing bytes in file mode, with less image analysis. | Fast packaging or already compressed inputs |
| `balanced` | Uses fast detail selection in file and pixel modes. Fixed-quality lossy jobs test shared textures with automatic WebP effort. | Default in the CLI and GUI for routine batches |
| `high` | Uses deeper prediction and local lossy search. Full builds can also test photo candidates at fixed quality. | More time available, test a sample first |
| `max` | Adds PNG replay, cross-image bases and atlas prediction in file mode. Full builds add joint and deeper photo search at fixed quality. | Cold storage. Encoding and decoding may cost substantially more for a small gain. |

For lossy compression choose one of `--quality 0..100`, `--target-percent 1..100` and `--target-bytes N`. Percent sets the **maximum output as a fraction of input**, including the file table and unchanged files. Unattainable limits return an error. These independent examples assume the CLI and the indicated input directories are in the current directory.

```powershell
.\milc-cli.exe compress .\icons .\files.imgp --auto --level bytes --speed balanced
.\milc-cli.exe compress .\icons .\pixels.imgp --auto --level pixel --speed balanced
.\milc-cli.exe compress .\sprites .\display.imgp --auto --level visual --speed balanced
.\milc-cli.exe compress .\photos .\preview.imgp --auto --level lossy --quality 80
.\milc-cli.exe compress .\photos .\budget.imgp --auto --level lossy --target-percent 25
.\milc-cli.exe compress .\photos .\checked.imgp --level lossy --quality 80 --photo-fast --min-s2 75
```

The first five commands use automatic presets. The last uses manual options and needs the full build. `--photo-fast` tests a limited set of photo encodings against the default WebP reference. `--min-s2` applies a per-image perceptual floor. Target-size mode excludes fixed-quality local optimization, photo search and shared textures.

<a id="bench"></a>
## Codec comparisons · 2026-12-25

We tested the standard Windows x64 build at `96ed9a6` on an Intel Core i5-14600K. **Savings = 1 − total output bytes ÷ total input bytes**. Negative values mean growth. Differences between two outputs use the comparison output as the denominator. MILC sizes include the file table, reconstruction data and checksums in each standalone `.imgp`. Extraction needs no previous archive or external dictionary.

**Timing.** We summed one wall-clock run per directory. Some test suites overlapped on the host, so load and disk caching can affect timing. The first four tables used one logical CPU per run. MILC used `--auto`, one stream and 2,048 MiB, with resume and internal readback disabled for timing. Each output was separately decoded and checked. Keep verification enabled for regular use. The large batch and bundled assets have their own settings below.

[Group records, tool hashes and per-image scores](benchmarks/auto-comparison.json) · [Manual CLI and full builds, December 21–23](docs/codec-comparison-history.md) · [Repeat with your files](#tuning)

### Original file bytes · 635 PNGs

We packed four folders separately, with 32 high-color icons, 6 Kodak photos, 447 game sprites and 150 Twemoji skin-tone variants totaling **6,217,954 B**. Every method restored all 635 paths and file contents exactly. ZIP and 7z used 7-Zip 26.00, with solid mode for 7z. Zstd, XZ and Brotli used a stream of files with paths and lengths.

<!-- auto:bytes -->

| Method | Output B | Saved | Encode s | Decode s |
|---|---:|---:|---:|---:|
| MILC fast | 6,136,666 | 1.31% | 0.181 | 0.533 |
| MILC balanced | 3,547,685 | 42.94% | 20.736 | 9.895 |
| MILC high | 3,339,127 | 46.30% | 98.522 | 51.914 |
| MILC max | 2,864,567 | 53.93% | 326.345 | 124.784 |
| ZIP Deflate 9 | 6,319,199 | -1.63% | 1.246 | 0.474 |
| 7-Zip LZMA2 9 | 6,093,828 | 2.00% | 1.284 | 0.445 |
| 7-Zip PPMd | 6,127,896 | 1.45% | 1.702 | 1.995 |
| Zstd 3 | 6,104,665 | 1.82% | 0.101 | 0.292 |
| Zstd 22 | 6,097,880 | 1.93% | 0.718 | 0.282 |
| XZ 9 extreme | 6,094,236 | 1.99% | 1.206 | 0.425 |
| Brotli 11 | 6,093,348 | 2.00% | 6.130 | 0.267 |

**Size versus time.** Zstd 3 encoded fastest. MILC Balanced used **41.78% fewer bytes** than 7-Zip LZMA2 9 and took **16.1×** as long to encode. Max saved another **683,118 B** over Balanced and took **15.7×** as long to encode. Six photos accounted for about 74% of the input and **84.13%** of the additional savings from Max. Test icon-only folders separately.

**Historical comparison.** On identical inputs, the earlier manual Max run with shared bases took 3,007,964 B. Automatic Max took 2,864,567 B, a reduction of **143,397 B (4.77%)**. Both the build and search settings changed, so this difference cannot be attributed to a single algorithm.

### Exact RGBA · Same 635 PNGs

Every row preserved dimensions and every RGBA8 sample, including RGB under zero alpha. Individual codecs include names, lengths and bitstreams. Atlases include layout. PNG optimizer timings exclude staging and framing. **External image codecs decode to memory. MILC extracts to disk**, including PNG encoding where needed. The photo table follows the same convention.

<!-- auto:pixel -->

| Method | Output B | Saved | Encode s | Decode s |
|---|---:|---:|---:|---:|
| MILC balanced | 3,438,024 | 44.71% | 10.668 | 9.159 |
| OxiPNG 6 | 5,902,937 | 5.07% | 22.817 | 0.086 |
| OxiPNG 6 · strip safe | 5,874,550 | 5.52% | 23.111 | 0.098 |
| libcaesium PNG 6 | 5,914,863 | 4.87% | 25.881 | 0.087 |
| PNG 9 | 6,501,808 | -4.57% | 1.012 | 0.121 |
| WebP exact m4 | 4,462,990 | 28.22% | 6.384 | 0.162 |
| WebP exact m6 | 4,386,898 | 29.45% | 92.273 | 0.159 |
| JPEG XL e7 | 4,125,996 | 33.64% | 5.085 | 0.740 |
| JPEG XL e10 | 4,020,205 | 35.35% | 89.917 | 0.761 |
| Atlas JPEG XL e7 | 4,277,816 | 31.20% | 4.737 | 0.708 |
| AVIF lossless s6 | 6,003,090 | 3.46% | 7.461 | 0.360 |

For direct PNG delivery, the OxiPNG 6 `--strip safe` files alone total **5,844,312 B**. The table adds paths and lengths. For archive delivery, MILC Balanced used **41.48% fewer bytes** than that framed set and **16.67% fewer** than JPEG XL e7. JPEG XL e7 encoded faster. Preserving the original PNG bytes in MILC cost another **109,661 B** on this set.

### Visible pixels · Same 635 PNGs

<!-- auto:visual -->

| Method | Output B | Saved | Encode s | Decode s |
|---|---:|---:|---:|---:|
| MILC balanced | 3,514,733 | 43.47% | 9.142 | 9.304 |
| WebP m6 · exact off | 4,323,668 | 30.46% | 91.011 | 0.149 |

All 635 images retained exact alpha and RGB at every nontransparent pixel. MILC preserved full RGBA in 343 images and changed hidden RGB at 871,158 transparent pixels. Visible mode took **76,709 B more** than pixel mode. The Balanced pixel preset also tries original-image texture sharing and detail prediction. The candidate sets differ, so relaxing hidden-color requirements need not produce a smaller archive.

### Lossy photos · 24 Kodak images

The **15,394,305 B** input was encoded in groups of 6 and 18. The first six also appear in the lossless tests. S2 is SSIMULACRA2 per image, higher is better. The minimum shows the weakest image in the set. Scoring is outside the timers. Quality numbers vary by codec and JPEG XL uses distance. These are measured points without interpolation to equal quality.

<!-- auto:lossy -->

| Method | Output B | Saved | Encode s | Decode s | Mean S2 | Min S2 |
|---|---:|---:|---:|---:|---:|---:|
| MILC balanced Q80 | 1,391,666 | 90.96% | 2.189 | 2.445 | 74.46 | 67.85 |
| JPEG Q76 | 1,626,565 | 89.43% | 0.217 | 0.072 | 74.90 | 69.93 |
| MozJPEG Q79 | 1,416,585 | 90.80% | 0.796 | 0.076 | 74.15 | 70.82 |
| Jpegli Q78 | 1,495,176 | 90.29% | 0.230 | 0.108 | 74.76 | 71.02 |
| WebP Q80 | 1,362,184 | 91.15% | 2.080 | 0.202 | 73.78 | 66.88 |
| WebP Q81 | 1,420,200 | 90.77% | 2.172 | 0.260 | 74.86 | 68.39 |
| JPEG XL d2.2 | 1,216,218 | 92.10% | 3.532 | 0.260 | 74.52 | 69.62 |
| AVIF 4:2:0 Q62 | 1,090,110 | 92.92% | 4.915 | 0.137 | 74.19 | 70.66 |
| AVIF 4:4:4 Q61 | 1,077,891 | 93.00% | 5.863 | 0.166 | 74.05 | 71.27 |

At the closest measured mean to MILC Q80, JPEG XL d2.2 used **12.61% fewer bytes** and took about 1.34 s longer to encode. AVIF 4:2:0 Q62 used **21.67% fewer bytes**, scored 0.27 lower on average and had a higher minimum. Both are strong options for standalone photos when size matters most. The standard MILC build used WebP here. The archived comparison includes full-build photo search.

### 16-bit gradients · 162 data-carrying PNGs

**3,457,723,050 B**, 2047 × 2046 RGBA16 each. Every method restored **162/162** relative paths, lengths and SHA-256 hashes. Four logical CPUs were available. MILC used up to four streams, 2,048 MiB and built-in verification. 7z used up to four threads and a 64 MiB dictionary at level 9. The tar + Zstd 3 run used three workers. Independent hash checks are outside the timers.

<!-- auto:rgba16 -->

| Method | Output B | Saved | Encode s | Decode s |
|---|---:|---:|---:|---:|
| MILC balanced | 2,713,154,405 | 21.53350% | 18.294 | 12.248 |
| MILC high | 2,713,014,232 | 21.53755% | 20.779 | 11.820 |
| tar + Zstd 3 | 3,457,927,213 | -0.00590% | 4.511 | 8.400 |
| 7-Zip LZMA2 1 | 3,455,424,163 | 0.06649% | 62.343 | 14.830 |
| 7-Zip LZMA2 9 | 3,407,264,939 | 1.45929% | 213.696 | 27.693 |

**Use Balanced file mode for this batch.** High saved another 140,173 B, about 0.0052% of the Balanced archive. MILC regenerates the high-byte gradient from coordinates, retains the low-byte data and replays the original PNG stream. Balanced keeps chunk lengths. High can omit them after exact replay. The roughly 21.53% reduction came mainly from the PNG representation. We found no comparable gain in the low-byte payload. Other 16-bit images and ordinary photos can behave differently.

### Bundled assets · A counterexample for file compression

The `assets` directory contains two byte-identical PNGs, an ICO and an ICNS totaling **142,842 B**. We used `compare.py --auto` with one MILC stream and no CPU pinning. All methods restored the hashes of all four files.

<!-- auto:assets -->

| Method | Output B | Saved | Encode s | Decode s |
|---|---:|---:|---:|---:|
| MILC fast | 96,164 | 32.68% | 0.0236 | 0.0219 |
| MILC balanced | 105,871 | 25.88% | 1.2424 | 0.3526 |
| MILC high | 83,916 | 41.25% | 23.0646 | 15.2640 |
| MILC max | 81,740 | 42.78% | 30.0361 | 26.1716 |
| ZIP Deflate 9 | 133,602 | 6.47% | 0.0045 | 0.0052 |
| 7-Zip LZMA2 9 | 72,339 | 49.36% | 0.0363 | 0.0268 |
| 7-Zip PPMd | 93,938 | 34.24% | 0.0748 | 0.0695 |
| tar + XZ 9 extreme | 72,224 | 49.44% | 0.0423 | 0.0124 |
| tar + Zstd 22 | 72,538 | 49.22% | 0.1884 | 0.0113 |

Here tar + XZ gave the smallest output, and MILC Fast beat Balanced on size. Presets change the search strategy. File types, group size and the location of repetition matter. Try a representative folder before estimating savings for a larger archive.

<a id="design"></a>
## How MILC saves bytes and time

Consider 20 PNG frames of a character walking. Independent PNG streams describe many of the same edges, colors and textures repeatedly. A general-purpose compressor sees the already compressed bytes. MILC can recover the pixels first and look for a helmet, outline or color pattern from an earlier frame. Even if the helmet moves one pixel or changes color, a reference, a transform and a few corrections may cost less than encoding it again.

```mermaid
flowchart TD
  A["Input files and recovery requirements"] --> B["Partition, deduplicate and group related images"]
  B --> C["Supported pixels"]
  B --> D["PNG structure and original coding decisions in file mode"]
  B --> E["Originals, duplicate references or format-specific data"]
  C --> F["Lossless predictors and exact residuals"]
  C --> G["Lossy candidates and decoded quality checks"]
  F --> H["Measure the candidates actually encoded"]
  G --> H
  D --> I["Write file table, selected streams and checksums"]
  E --> I
  H --> I
  I --> J["Reconstruct and verify at the selected level"]
```

1. **Find references.** Exact duplicates can reference stored data. Similar images can use a base image, local patches, remapping tables or scale transforms. A shape stored separately from color can support multiple palettes. The cost includes the reference, location, parameters, mask and corrections. A short match can cost more than encoding the pixels directly.
2. **Make errors reversible.** Suppose a reference predicts 120 for a channel whose value is 123. A residual of +3 restores it exactly. Predictors use neighborhoods, channels and earlier images available to the decoder. Frequent small residuals concentrate the distribution, allowing shorter entropy codes. With independent random pixels, coordinates and corrections can cost as much as the original values.
3. **Restore the original PNG representation.** Identical RGBA samples can come from different filters, DEFLATE matches and code tables. File mode keeps the necessary chunk structure, metadata and coding information. It replays reproducible choices and stores decisions, corrections or original data for the rest. On 283 icons, file mode used 4,147,405 B against 4,129,759 B for pixel mode. The 17,646 B difference was small enough to make exact file recovery a practical choice for this set.
4. **Spend CPU time selectively.** Balanced mode uses the fast rANS stream both as a candidate and as input for replay. `--detail-pixels` adds whole-shard detail trials. `--detail-fast` samples complexity and encodes up to two central crops of at most 160 × 160 each. A strong signal can skip the ordinary full pass. A mixed shard that would otherwise miss the detail trial can switch predictors per image. The comparison includes signaling and checksums. Sampling can miss a smaller candidate while preserving the requested fidelity.
5. **Check size and decoded quality.** Max speed can compare more models by actual stream length. Lossy mode can spend different amounts on text, edges, texture and smooth areas, then evaluate decoded results. Independent lossy frames can add header overhead and make shared patterns less alike. An original-pixel dictionary can therefore win even in lossy mode.

### Separate detail-selection study · 2026-12-23

The same CLI ran both configurations with detail prediction enabled. **Compression time includes built-in verification.** Arrows show full detail search → fast detail selection. For the icon pixel test we alternated the order and report the median of two runs per configuration. Other rows have one run each. Memory is peak process working set, taking the maximum when repeated.

| Dataset and mode | Archive B | Encode s | Peak MiB |
|---|---:|---:|---:|
| 283 icons, pixel | 4,129,759 → 4,129,759 | 30.43 → 19.68 | 110.47 → 106.55 |
| 283 icons, bytes | 4,147,405 → 4,147,405 | 39.47 → 31.04 | 115.48 → 109.04 |
| 6 Kodak, pixel | 2,652,189 → 2,652,189 | 16.06 → 10.72 | 88.86 → 85.91 |
| 418 sprites and icons, pixel | 570,042 → 550,505 | 5.52 → 8.34 | 48.76 → 51.21 |

Across 12 directories with 6,371 PNGs, total pixel-lossless size stayed at 19,098,741 B. The separate 683-file check stayed at 7,052,239 B with every original hash restored. The 418-image mixture traded 2.82 extra seconds for a 3.43% smaller archive. A mixture of 256 emoji and 3 photos went from 1,510,196 to 1,485,548 B. Mixtures reuse primary inputs. **Time your own sample before enabling this for frequent mixed batches.** Fast detail selection is enabled in the balanced GUI file and pixel presets. Manual CLI mode leaves it off.

[Pipeline diagrams](docs/architecture.md) · [PNG replay](docs/deflate-replay.md) · [Shared bases](docs/delta.md) · [Shape and color](docs/shape-colour.md) · [Originals and photo search](docs/contours.md) · [Timing and verification](docs/smart-detail.md)

<a id="tuning"></a>
## Tuning and reproducing the tests

| Goal | Controls and limits |
|---|---|
| Better balanced compression | In file or pixel mode use `--detail-pixels`. The balanced GUI preset includes fast selection. `--detail-fast` implies detail prediction. Pixel mode can also try an original RGBA dictionary with `--source-textures`. |
| Similar files | File mode supports `--shared-bases` at balanced or max speed. Balanced retains the full base comparison when enabled. In max mode `--adaptive` enables sharing and limits search, potentially missing a smaller result. The full build can try reversible JPEG transcoding with `--jpeg-xl` outside fast mode. |
| Deep search | File and pixel max support `--local-bands`, `--packet-mode auto` or `--texture-mode atlas`. Atlas already includes packet candidates. File mode can add `--deflate-replay`. In pixel max, `--classic-pixel` can reduce some decoding costs. |
| Lossy icons | `--local-fast` limits WebP macroblock trials. `--local-quality` adds local preprocessing. `--rgb-textures` implies `--shared-textures` and tries shapes, remapping and patches. `--source-textures` adds the original-image candidate. The full build supports joint selection with `--joint-rd`. |
| Lossy photos | Use `--lossy-codec auto` in a full build, or keep WebP and choose `--photo-fast`, `--photo-rd` or `--photo-max` in increasing search order. `--webp-method auto` can limit WebP search. `--alpha-error` defaults to 0. |
| Large folders and resume | `--threads` caps concurrent streams. One stream can extend shared history. `--memory-mib` is a planning budget, not a hard cap. `--block-mib` limits input per block. Small blocks can split shared history. Keep the `.partial` file and rerun with the same options to resume. Use `--no-resume` for benchmarks. |
| GPU and compatibility | On Windows x64, `--gpu` can accelerate selected distance calculations and inference. CPU decoding is supported. Keep the matching build when using BDTL, BDMX, TXTR or optional native codecs. Older readers may reject new streams. |

`check_codec_comparison.py` recomputes the bilingual tables from group records with the Python standard library. Private inputs are unnecessary for that check. `compare.py --auto` actually packs and extracts the bundled sample, comparing paths, sizes and SHA-256. The full sample command requires Python 3.14, the built CLI and `7z` or `7zz` on PATH. Use `--seven` for a custom executable and choose a fresh JSON output path.

```powershell
cargo test --release --locked --all-targets
python benchmarks/check_codec_comparison.py
python benchmarks/compare.py assets assets-run.json --label assets --auto --methods fast balanced high max zip 7z-lzma2 7z-ppmd tar-xz tar-zstd
```

For a quick test with your own folder, replace `assets` with its path and shorten the list to `--methods fast balanced zip`. This needs no 7-Zip. Keep output and temporary directories outside the input. Omitting `--auto` selects the historical CLI behavior. For the separate pixel predictor test below, use Pillow and a directory of static 8-bit PNGs.

```powershell
python benchmarks/detail_pixels.py .\icons --cli .\target\release\milc-cli.exe --level pixel --source-textures --compare-fast --repeat 2
```

[Benchmark procedures](docs/benchmarks.md) · [Local rate control](docs/local-rate.md) · [Joint selection](docs/lossy-atlas.md) · [Options and constraints](docs/smart-compression.md) · [Research notes](docs/research-notes.md)

<a id="license"></a>
## License and contributions

**Author 云泽 · Copyright 2026 云泽**. Original MILC code and documentation are distributed under the [Apache License 2.0](LICENSE), including original cross-image prediction, dictionary, residual coding, rate control and detail selection implementations. Use, modification and commercial distribution are permitted under its terms. When redistributing, include the license, retain applicable attributions and [NOTICE](NOTICE) content, and prominently mark changed files. See the license for the patent grant, trademark limits and warranty disclaimer.

zlib, libwebp, adapted gated linear networks, Rust dependencies and optional native codecs retain their respective terms and credits. See [third-party software](THIRD-PARTY.md), [native licenses](docs/NATIVE-LICENSES.txt) and [Windows notices](docs/WINDOWS-NOTICES.txt). Benchmark images are excluded from the distribution and remain subject to their own rights.

[Contributing](CONTRIBUTING.md) · [Security reports](SECURITY.md) · [Release checklist](docs/release.md)
