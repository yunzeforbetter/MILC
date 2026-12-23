第三方组件
==========

MILC 的原创代码与文档按 Apache-2.0 发布，作者为云泽。见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。细节像素预测、快速选择和逐图切换的原创实现沿用项目许可。下列第三方源码、依赖和上游改编内容各自保留署名与适用条款。

1. zlib —— 位于 `zlib-1.3.1/`，源码版本标识为 `1.3.1.1-motley`（即 1.3.1 系列）
   许可为 zlib License，全文见 `zlib-1.3.1/LICENSE`。
   仅用于 PNG 压缩流的逐字节重建（见 `src/pngbytes.rs`）。

2. Google DeepMind 的门控线性网络（GLN），Copyright 2020 DeepMind Technologies Limited。
   上游 [Bernoulli GLN](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/gated_linear_networks/bernoulli.py)
   与 [Gaussian GLN](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/gated_linear_networks/gaussian.py)
   采用 Apache License 2.0，条款全文见随附的 [LICENSE](LICENSE)。
   MILC 在 `src/pixcodec/gln.rs` 用 Rust 改写了这两种模型。改动包括基于像素邻域的离散门控、
   等输入方差和锚点约束、分离的误差尺度学习、重尾区间积分与按位对数几率校正。
   权重由每个分片的历史数据在线生成。没有打包上游 Python 代码、预训练权重或运行时。

3. libwebp 和 SharpYUV 的静态图片子集位于 `third_party/libwebp/`。源自原锁定的 libwebp-sys 0.9.6 包内 vendor 目录，原生头文件版本为 1.3.1。源码保留 Google 及贡献者的版权声明、BSD-3-Clause 条款、AUTHORS 和附加专利授权 PATENTS。完整内容见该目录的 COPYING 与 PATENTS，二进制发布包中同时收录于 NATIVE-LICENSES.txt。MILC 在 `src/enc/quant_enc.c` 中接入分段选择与宏块权重钩子，并标注修改。来源、摘要及更新步骤见 `third_party/libwebp/MILC.md`。本项目不再通过 webp 和 libwebp-sys 两个 Rust 包构建该库。

Rust 依赖由 Cargo.lock 锁定，包括 eframe / egui（MIT OR Apache-2.0）、rfd（MIT）、image（MIT OR Apache-2.0）、xz2（MIT OR Apache-2.0，内置 xz/liblzma 的静态构建）及 cc（MIT OR Apache-2.0）。归档校验使用 crc32fast，临时文件与输出替换使用 tempfile，许可均为 MIT OR Apache-2.0。

分块归档使用 sha2 0.10.9（MIT OR Apache-2.0）计算 SHA-256，使用 lz4_flex 0.13.2（MIT）压缩原文件和残差。Windows 上通过 libloading 0.8.9（ISC）按需调用系统 NVIDIA 驱动。发布包不含 NVIDIA 驱动。

16 位 PNG 通道分离使用 flate2 1.1.11 解开 zlib 流，许可为 MIT 或 Apache-2.0。完整构建在 NATIVE-LICENSES.txt 中附两份许可。

可选研究工具
------------

`benchmarks/reduction/decisions` 是单独构建的可执行程序，使用 preflate-rs 0.7.6（Apache-2.0），间接使用 cabac 0.15.0（LGPL-3.0-or-later）。完整版本见该目录的 Cargo.lock，许可声明见各依赖的 Cargo.toml 和许可文件。此工具没有链接到 MILC 主程序，研究结果未附预编译辅助程序。若要重新分发辅助程序，请单独审核依赖许可和对应分发要求。

完整构建的本机编码器
--------------------

Windows 完整构建静态链接 libjxl 0.13.0、Brotli、Highway、skcms、libavif 1.4.2 及 libaom 3.14.1。SSIMULACRA2 来自同一份 libjxl 工具源码。构建入口为 tools/build_native_windows.ps1。版权、许可证和随附专利文本见 docs/NATIVE-LICENSES.txt 或二进制发布包中的 NATIVE-LICENSES.txt。

局部感知质量与 Windows 分发
--------------------------

MILC 自主编写的算法实现按项目根目录 LICENSE 中的 Apache-2.0 分发。包括跨图匹配与预测、残差及概率编码、可逆变换、局部感知分析、宏块码率分配、质量验收和候选择优中的原创代码。本轮新增的 `src/lossy/codec.rs`、`src/lossy/webp.c`、`src/lossy/milc_rate.h` 与局部控制模块标有 SPDX 许可标识。跨图感知特征排序、透明纹理预测与联合选码实现位于 `src/container/textures.rs`、`src/container/textures/masks.rs`、`src/container/colour.rs`、`src/lossy/joint.rs`，同样适用项目的 Apache-2.0。局部 RGB 纹理匹配、稀疏修正和逐图择优的原创实现位于 `src/container/textures/rgb.rs` 与 `src/container/textures/refine.rs`。自适应局部颜色字典、多尺度非对齐匹配、预筛选与 `src/lossy/alpha.rs` 透明度缓存同样按 Apache-2.0 分发，未新增第三方库。使用既有的 libwebp、xz2、liblzma、SSIMULACRA2 等组件时各自的许可继续适用。上述声明限于 MILC 原创部分。第三方源文件、改编所依据的上游作品、依赖与测试图集保留各自权利和许可。测试图片与独立评分程序不随包分发。

- Windows 包保留项目 LICENSE、NOTICE、本文、NATIVE-LICENSES.txt 和 WINDOWS-NOTICES.txt。后两份文件在源码树的 docs 下。原生许可合集也列出精简构建未启用的组件。
- 更新 Cargo.lock 后，在已准备好 Windows 依赖的仓库执行 `python tools/windows_notices.py` 刷新普通依赖的声明，复核新增组件、字体、版权及额外条款。脚本也会校验随附 libwebp 的两份许可文本与原生声明合集一致。
- 发布其他平台前按目标平台重新核对依赖和版权文件。Windows 清单只覆盖标明的目标。
