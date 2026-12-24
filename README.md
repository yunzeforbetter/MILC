<p align="center"><img src="assets/logo.png" width="92" height="92" alt="MILC"></p>

# MILC · Multi-Image Lossless Codec

**English** · [简体中文](README-zh.md) · By **云泽** · [Apache-2.0](LICENSE) · [NOTICE](NOTICE)

MILC packs images into a single `.imgp` archive. It reuses shapes, color relationships and prediction history across icons, sprites, textures, emoji and related PNGs at different resolutions. A graphical application and a command-line tool are available. Recipients need MILC to unpack an archive. Use standalone image files when direct display in a browser matters.

**For matching SHA-256 hashes, choose file lossless with balanced speed.** Use pixel lossless when a workflow only needs the decoded RGBA samples. Choose lossy for previews or a strict output budget. Compression verifies the archive by default. Keep the originals until you have tested extraction, and keep a compatible decoder alongside long-lived archives.

**A trade-off on 635 images.** From 6,217,954 B of originals, balanced file mode with fast detail selection used 3,547,685 B in 23.68 s. Pixel mode with original texture trials and fast detail selection used 3,438,024 B in 15.30 s. For a backup, retaining the originals cost only 109,661 B more on this set. See the matched comparison below.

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

`build_windows.cmd` writes to `dist\windows`. On macOS, install rustup and the Xcode command line tools, then run `sh build_macos.sh`. The standard build includes WebP. The optional Windows build uses `tools/build_native_windows.ps1` and writes to `dist\windows-full`. It needs VS 2022, CMake, NASM, Perl and the native sources specified by the script. It adds AVIF, JPEG XL and SSIMULACRA2 support. The new measurements below were made on Windows x64.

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

**Large 16-bit RGBA PNG batches.** For data-carrying PNGs, choose file lossless at balanced speed with verification and the default block size. All modes can separate the two byte lanes, replay the original stream in parallel and verify it byte for byte. Even in lossy mode, eligible 16-bit files stay exact. The quality slider only affects images eligible for lossy encoding. On [162 data-carrying PNGs](docs/bulk-png.md), this reduced 3,457,723,050 B to 2,719,873,940 B (21.34% saved). This result is specific to the input layout. The fast preset in file mode skips this analysis.

**Exact gradient PNG replay.** For eligible 16-bit RGBA gradients, Balanced stores a compressed list of PNG chunk lengths. High and Max also try to reproduce those boundaries one scanline at a time. MILC omits the list only when the reconstructed PNG matches every source byte. The 162 images above took 2,713,154,405 B on Balanced and 2,713,014,232 B on High (21.5375% saved). Use `--level bytes --speed high --auto`. Archives with `GROW` frames require an updated reader. [Format and verification details in Chinese](docs/gradient-replay.md) · [Low-byte structure and transfer study](docs/low-byte-analysis.md)

**Compatibility.** The new reader accepts previous archives. Older readers reject P16Z outside file mode. For an older reader, select the basic file encoding option in advanced settings and test extraction. Keep a matching reader for extended frames. JPEG XL and AVIF frames require a full build. Extraction automatically limits parallel PNG replays by memory budget. To reduce concurrency on a low-memory machine, use `--memory-mib 512`.

| `--speed` | GUI and `--auto` search strategy | Use case |
|---|---|---|
| `fast` | Prioritizes packing existing bytes in file mode, with less image analysis. | Fast packaging or already compressed inputs |
| `balanced` | Uses fast detail selection in file and pixel modes. Fixed-quality lossy jobs test shared textures with automatic WebP effort. | Default in the CLI and GUI for routine batches |
| `high` | Uses deeper prediction and local lossy search. Full builds can also test photo candidates at fixed quality. | More time available, test a sample first |
| `max` | Adds PNG replay, cross-image bases and atlas prediction in file mode. Full builds add joint and deeper photo search at fixed quality. | Cold storage. Encoding and decoding may cost substantially more for a small gain. |

For lossy compression choose one of `--quality 0..100`, `--target-percent 1..100` and `--target-bytes N`. Percent sets the **maximum output as a fraction of input**, including the file table and unchanged files. Unattainable limits return an error. These independent examples assume the CLI and the indicated input directories are in the current directory.

```powershell
.\milc-cli.exe compress .\icons .\files.imgp --level bytes --speed balanced --detail-fast
.\milc-cli.exe compress .\icons .\pixels.imgp --level pixel --speed balanced --source-textures --detail-fast
.\milc-cli.exe compress .\sprites .\display.imgp --level visual --speed balanced
.\milc-cli.exe compress .\photos .\preview.imgp --level lossy --quality 80
.\milc-cli.exe compress .\photos .\budget.imgp --level lossy --target-percent 25
.\milc-cli.exe compress .\photos .\checked.imgp --level lossy --quality 80 --photo-fast --min-s2 75
```

The last command needs the full build. `--photo-fast` tests a limited set of photo encodings against the default WebP reference. `--min-s2` applies a per-image perceptual floor. Target-size mode excludes fixed-quality local optimization, photo search and shared textures.

<a id="bench"></a>
## Measurements against open-source codecs

Historical default rows below use manual CLI settings without `--auto`. Their results describe the recorded commands. GUI presets can enable additional candidates.

**Accounting.** Savings = 1 − total output bytes ÷ total source bytes. Negative savings mean growth. Compression factor = total source bytes ÷ total output bytes. File and pixel tests use the same 635 PNGs totaling 6,217,954 B. We packed four directories separately, covering 32 high-color icons, 6 Kodak photos, 447 game sprites and 150 Twemoji skin-tone variants. The photos account for about 74% of the input bytes, so the totals depend heavily on them.

**Setup.** Windows 11 x64, Intel Core i5-14600K. Rows labeled “current” were rerun on 2026-12-23 with the full build. Other rows come from the 2026-12-21 comparison, recomputed from the original group records with matching input manifests. Times sum a single wall-clock run per directory. Machine load could differ between sessions. MILC used one stream and a 2,048 MiB budget with resume and built-in readback disabled for timing. All outputs were independently decoded and checked. Leave verification enabled in normal use.

[Group records and settings](benchmarks/codec-comparison.json) · [Separate five-directory archive study](docs/benchmarks.md) · [Detail selection measurements](docs/smart-detail.md)

### Exact file recovery

Tests checked relative paths and complete file contents. ZIP and solid 7z used 7-Zip 26.00. Zstd, XZ, Brotli and PAQ8px compressed a sequence of files framed with paths and lengths. The MILC figures include the entire .imgp.

| Method | Output B | Savings | Encode s | Decode s |
|---|---:|---:|---:|---:|
| ZIP Deflate 9 | 6,319,199 | -1.63% | 1.470 | 0.518 |
| 7-Zip LZMA2 9 | 6,093,828 | 2.00% | 1.421 | 0.538 |
| 7-Zip PPMd | 6,127,896 | 1.45% | 1.957 | 2.271 |
| Zstd 3 | 6,104,665 | 1.82% | 0.102 | 0.328 |
| Zstd 22 | 6,097,880 | 1.93% | 0.750 | 0.327 |
| XZ 9 extreme | 6,094,236 | 1.99% | 1.320 | 0.510 |
| Brotli 11 | 6,093,348 | 2.00% | 7.103 | 0.329 |
| PAQ8px -5 | 5,444,223 | 12.44% | 1381.156 | 1482.142 |
| MILC fast | 6,136,666 | 1.31% | 0.211 | 0.532 |
| MILC balanced · current | 3,625,471 | 41.69% | 22.681 | 10.755 |
| MILC balanced + detail-fast · current | 3,547,685 | 42.94% | 23.681 | 11.782 |
| MILC high | 3,339,127 | 46.30% | 107.008 | 51.985 |
| MILC max | 3,053,591 | 50.89% | 196.405 | 95.744 |
| MILC max + shared-bases | 3,007,964 | 51.62% | 292.766 | 83.183 |

Current balanced with fast detail selection produced **41.78% fewer bytes** than 7-Zip LZMA2, taking 23.68 s to encode against 1.42 s. It saved 77,786 B over current default balanced at an extra 1.00 s. The earlier max run with shared bases reached 3,007,964 B in nearly five minutes. Zstd 3 provides a useful speed reference for quick packaging.

In a separate 658-file study, max speed with `--shared-bases --deflate-replay --texture-mode atlas` reduced 20,417,927 B to 9,706,392 B, saving 52.46%. The 24 Kodak photos accounted for 98.86% of the incremental gain over the pretrained setting. See the [atlas study](docs/atlas-generation.md) for its distinct inputs.

### Exact RGBA recovery

Every row passed dimension and RGBA8 checks on all 635 images. Individual image formats include a name and length per image. Atlas methods include layout data. Most external codecs decoded to memory, while MILC wrote PNGs to disk. Caesium encoding timed the tool on pre-staged files. The decode times measure different output workflows.

| Method | Output B | Savings | Encode s | Decode s |
|---|---:|---:|---:|---:|
| OxiPNG 10.2.1 -o 6 · current | 5,874,550 | 5.52% | 29.419 | 0.142 |
| libcaesium 0.17.4 · PNG 6 | 5,914,863 | 4.87% | 20.822 | 0.099 |
| PNG 9 | 6,501,808 | -4.57% | 1.106 | 0.118 |
| ZopfliPNG | 5,931,956 | 4.60% | 138.284 | 0.125 |
| WebP exact m4 | 4,462,990 | 28.22% | 6.651 | 0.152 |
| WebP exact m6 | 4,386,898 | 29.45% | 98.209 | 0.149 |
| JPEG XL e3 | 4,422,276 | 28.88% | 1.064 | 0.442 |
| JPEG XL e7 | 4,125,996 | 33.64% | 6.710 | 0.836 |
| JPEG XL e10 | 4,020,205 | 35.35% | 104.817 | 0.826 |
| Atlas JPEG XL e9 | 4,237,787 | 31.85% | 23.316 | 0.786 |
| AVIF s6 | 6,003,090 | 3.46% | 7.539 | 0.347 |
| JPEG 2000 | 6,179,412 | 0.62% | 1.237 | 0.855 |
| JPEG-LS | 6,482,738 | -4.26% | 0.428 | 0.199 |
| FFV1 | 4,778,960 | 23.14% | 1.516 | 1.409 |
| MILC balanced · current | 3,558,492 | 42.77% | 16.295 | 16.281 |
| MILC balanced + source-textures + detail-fast · current | 3,438,024 | 44.71% | 15.301 | 12.628 |

OxiPNG used `--strip safe -t 1` on staged copies. Encoding excludes copying and path framing. Decoding starts from memory. The resulting PNGs are directly viewable. MILC with original textures and fast detail selection used **41.48% fewer bytes** than the framed OxiPNG files and **16.67% fewer** than JPEG XL e7. JPEG XL e7 encoded faster.

**Visible-pixel mode is separate.** On these inputs, the current `visual` run produced 3,514,733 B, saving 43.47% in 10.05 s with an 11.06 s decode. All 635 images retained alpha and all nontransparent samples. Only 343 had identical full RGBA. Hidden RGB changed at 871,158 fully transparent pixels.

### Lossy photography

The 24 Kodak PNGs total 15,394,305 B, packed in groups of 6 and 18. Historical rows use measured operating points from the earlier study. JPEG XL uses a distance parameter. S2 is the mean SSIMULACRA2 score across images, higher is better. Quality scales differ by codec, and similar averages can hide per-image variation. These are measured points without interpolation to equal quality.

| Method | Output B | Savings | Encode s | Decode s | S2 |
|---|---:|---:|---:|---:|---:|
| JPEG Q76 | 1,626,565 | 89.43% | 0.227 | 0.071 | 74.90 |
| MozJPEG Q79 | 1,416,585 | 90.80% | 0.858 | 0.088 | 74.15 |
| Jpegli Q78 | 1,495,176 | 90.29% | 0.215 | 0.070 | 74.76 |
| WebP Q81 | 1,420,200 | 90.77% | 2.518 | 0.261 | 74.86 |
| JPEG XL d2.2 | 1,216,218 | 92.10% | 3.798 | 0.260 | 74.52 |
| AVIF 4:2:0 Q62 | 1,090,110 | 92.92% | 6.059 | 0.169 | 74.19 |
| AVIF 4:2:0 Q66 | 1,229,327 | 92.01% | 4.722 | 0.150 | 76.54 |
| AVIF 4:4:4 Q61 | 1,077,891 | 93.00% | 5.251 | 0.156 | 74.05 |
| HEIC Q47 | 1,292,800 | 91.60% | 5.475 | 0.394 | 75.64 |
| JPEG 2000 Q38 | 1,661,225 | 89.21% | 1.331 | 0.398 | 74.38 |
| MILC WebP Q80 · current | 1,391,666 | 90.96% | 2.274 | 2.593 | 74.46 |
| MILC Q80 + photo-fast · current | 1,312,118 | 91.48% | 78.957 | 4.295 | 76.59 |

`--photo-fast` saved **5.72%** over current default Q80 and raised mean S2 from 74.46 to 76.59. Encoding rose from 2.27 s to 78.96 s. “Fast” refers to a shorter multi-codec search. For standalone photographs, AVIF Q66 delivered 76.54 at 1,229,327 B with a shorter encode. Choose photo search with the required quality floor and delivery format in mind.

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

### When fast detail selection pays off

In this separate 2026-12-23 experiment, the same CLI ran both configurations with detail prediction enabled. **Compression time includes built-in verification.** Arrows show full detail search → fast detail selection. For the icon pixel test we alternated the order and report the median of two runs per configuration. Other rows have one run each. Memory is peak process working set, taking the maximum when repeated.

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

The following commands check published comparisons and measure detail search on your own static 8-bit PNG directory. The image benchmark needs Python and Pillow. Use a PNG-only directory, and use new paths for any outputs.

```powershell
cargo test --release --locked --all-targets
python benchmarks/check_codec_comparison.py
python benchmarks/detail_pixels.py .\icons --cli .\target\release\milc-cli.exe --level pixel --source-textures --compare-fast --repeat 2
```

[Benchmark procedures](docs/benchmarks.md) · [Local rate control](docs/local-rate.md) · [Joint selection](docs/lossy-atlas.md) · [Options and constraints](docs/smart-compression.md) · [Research notes](docs/research-notes.md)

<a id="license"></a>
## License and contributions

**Author 云泽 · Copyright 2026 云泽**. Original MILC code and documentation are distributed under the [Apache License 2.0](LICENSE), including original cross-image prediction, dictionary, residual coding, rate control and detail selection implementations. Use, modification and commercial distribution are permitted under its terms. When redistributing, include the license, retain applicable attributions and [NOTICE](NOTICE) content, and prominently mark changed files. See the license for the patent grant, trademark limits and warranty disclaimer.

zlib, libwebp, adapted gated linear networks, Rust dependencies and optional native codecs retain their respective terms and credits. See [third-party software](THIRD-PARTY.md), [native licenses](docs/NATIVE-LICENSES.txt) and [Windows notices](docs/WINDOWS-NOTICES.txt). Benchmark images are excluded from the distribution and remain subject to their own rights.

[Contributing](CONTRIBUTING.md) · [Security reports](SECURITY.md) · [Release checklist](docs/release.md)
