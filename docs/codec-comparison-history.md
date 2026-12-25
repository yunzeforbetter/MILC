# Codec comparison archive · 历史压缩对照

[Current README](../README.md#bench) · [当前中文说明](../README-zh.md#bench) · [Group records / 逐组记录](../benchmarks/codec-comparison.json)

These measurements predate the 2026-12-25 preset comparison. Rows tagged **12-23** were timed on 2026-12-23, using the full MILC build where applicable. The remaining rows were measured on 2026-12-21. MILC used manual CLI settings, one stream and 2,048 MiB, with resume and internal readback disabled. Each group ran once on Windows 11 x64, Intel Core i5-14600K. Each output was decoded and checked separately. Input manifests match the later comparison.

本页保留 2026 年 12 月 21 日与 23 日的手动参数对照，标注 **12-23** 的行来自 23 日，其他行来自 21 日。MILC 在 23 日使用完整构建，单码流、2,048 MiB 预算，计时关闭续压与内置回读，随后独立解包验收。四组输入按目录独立编码，计时和字节求和。不同日期的耗时受机器负载影响。当前界面会按档位自动组合算法。

### File bytes · 文件字节无损

635 PNGs in four groups (32 icons, 6 Kodak, 447 game sprites, 150 Twemoji), totaling 6,217,954 B. Archives include paths and lengths. Savings use total output over total input. Each method restored all original files.

四组 635 张 PNG 合计 6,217,954 B，核对路径和文件字节。通用压缩器使用含路径和长度的序列或原生归档。节省率按总字节计算。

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
| MILC balanced · 12-23 | 3,625,471 | 41.69% | 22.681 | 10.755 |
| MILC balanced + detail-fast · 12-23 | 3,547,685 | 42.94% | 23.681 | 11.782 |
| MILC high | 3,339,127 | 46.30% | 107.008 | 51.985 |
| MILC max | 3,053,591 | 50.89% | 196.405 | 95.744 |
| MILC max + shared-bases | 3,007,964 | 51.62% | 292.766 | 83.183 |

### Exact RGBA · 像素无损

The same 635 images passed RGBA8 comparison. OxiPNG used `--strip safe -t 1`. PNG optimizer timing excludes input staging. External decoders typically stop in memory. MILC writes PNGs to disk.

同一批 635 张的完整 RGBA8 全部一致。逐图格式计入路径与长度，拼图计入布局。PNG 优化器不计输入准备，外部图像库通常解码到内存，MILC 会写出文件。

| Method | Output B | Savings | Encode s | Decode s |
|---|---:|---:|---:|---:|
| OxiPNG 10.2.1 -o 6 · 12-23 | 5,874,550 | 5.52% | 29.419 | 0.142 |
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
| MILC balanced · 12-23 | 3,558,492 | 42.77% | 16.295 | 16.281 |
| MILC balanced + source-textures + detail-fast · 12-23 | 3,438,024 | 44.71% | 15.301 | 12.628 |

### Lossy photos · 有损照片

24 Kodak PNGs (6 + 18), totaling 15,394,305 B. S2 is mean SSIMULACRA2. Quality scales vary by codec. JPEG XL uses distance.

24 张 Kodak 分两组编码，合计 15,394,305 B。S2 为逐张 SSIMULACRA2 的平均值，各格式的质量刻度不同。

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
| MILC WebP Q80 · 12-23 | 1,391,666 | 90.96% | 2.274 | 2.593 | 74.46 |
| MILC Q80 + photo-fast · 12-23 | 1,312,118 | 91.48% | 78.957 | 4.295 | 76.59 |
