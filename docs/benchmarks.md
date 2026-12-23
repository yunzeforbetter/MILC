# 基准说明与复测

[首页](../README.md) · [全部 45 次往返](measurements.md) · [原始数据](../benchmarks/results.json) · [测试程序](../benchmarks/compare.py)

## 评估的对象

2026-12-17 在 Windows x64、Intel Core i5-14600K 上测量。五个真实 PNG 目录分别生成归档，另设一组伪随机对照。每个方案执行一次完整压缩和解压。按相对路径、文件长度和 SHA-256 检查全部常规文件，多文件、缺文件、重命名和内容错误均视为失败。清单不记录目录时间、权限、空目录和链接。校验摘要和测试报告均在本地计算，结果不含原图及文件名。

**统计方式**。归档大小包含目录、文件表及校验开销。节省率为 `1 − 归档字节 / 输入字节`，压缩倍数为 `输入字节 / 归档字节`。合并时先求字节总和，再计算百分比。五组总计只纳入覆盖全部五组的方案。图标组占输入约 77%，合计收益会受它主导。

**耗时范围**。包含程序启动、实际编解码与文件读写，不含输入清单扫描、外部 SHA-256 比对及临时目录清理。MILC 关闭内置回读，常规使用请保留。Python 的 ZIP、tar 封装与外部进程开销不同。未控制文件缓存、后台负载或 CPU 频率，部分测试期间有其他构建任务。此处是单次端到端时间，不能当作稳定的吞吐量排名。没有测量峰值内存。若要作容量规划，在目标机器交替顺序运行至少三次，另报中位数和峰值工作集。

| 方法 | 关键配置 |
|---|---|
| MILC | Rust release，`--level bytes --threads 1 --memory-mib 2048 --no-verify`，默认块上限 128 MiB，未启用 GPU。`--threads` 为并行码流上限。 |
| ZIP | Python 3.14.0，zipfile，逐文件 Deflate 9，zlib 1.3.1.zlib-ng |
| tar + XZ | tar 常规文件按路径排序，权限和时间使用固定默认值，LZMA 预设 9 加 EXTREME |
| tar + Zstd | 同一 tar 写法，Zstandard 1.5.7，级别 22 |
| 7-Zip 26.00 | `-t7z -mx=9 -ms=on -mmt=1`，关闭文件时间字段。LZMA2 使用 64 MiB 字典、273 个快速字节，PPMd 使用 256 MiB、16 阶。 |

各工具保留的文件系统属性不同。这里比较的是各自可解包的完整归档。工具选择和参数有边界，最高档设置不代表理论最小值。

## 迁移后的独立复验

首次对照使用迁移前的 Windows release 程序，二进制指纹见原始数据。迁移后从空构建目录编译，Rust 编解码源码、随附 zlib 和 Cargo.lock 与迁移前逐文件一致。重新构建的 CLI 的 SHA-256 为 `7992905e9fd03773dc699418a7d0098f182968e0d48f8d860c47a556de4fe289`。新程序对五组实图重跑均衡档，每组输入指纹、归档长度与首轮一致，全部解包校验通过。此处未声称两次归档的内部字节排列相同。计时表保留首轮数据。

## 极限压缩值得吗

| 输入 | 模式 | 归档 B | 编码 s | 解码 s | 较均衡再省 |
|---|---|---:|---:|---:|---:|
| 283 图标 | 均衡 | 4,369,317 | 23.6076 | 20.2114 | 基线 |
| 283 图标 | 极限 | 4,029,569 | 249.5947 | 87.8091 | 7.78% |
| 447 游戏素材 | 均衡 | 96,733 | 1.3841 | 0.5465 | 基线 |
| 447 游戏素材 | 高压缩 | 95,052 | 10.3174 | 14.4503 | 1.74% |
| 447 游戏素材 | 极限 | 94,865 | 47.0140 | 6.3379 | 1.93% |

图标组为减少 339,748 B 付出约 226 秒额外编码时间。游戏组从高压缩到极限只差 187 B。单包极限和分块封装可能走不同路径，这里测得的是最终文件大小，不能把差异全部归因于某个预测器。独立噪声即使能在其他图上找到相同颜色，像素位置和引用代价也会消耗收益。对照组均衡档仅减少 1,897 B。

## 较早的图像与极限压缩记录

以下来自项目迁移前的图标组实验，记录的输入是 283 张 172×172 图标，原始合计 8,589,529 B。缺少可与本轮核对的完整历史清单或执行环境，未纳入本轮排名。

| 方案 | 历史输出 B | 还原范围 |
|---|---:|---|
| paq8px -8 | 4,761,804 | 通用文件归档。历史名次不能代替本轮逐文件复验。 |
| WebP 无损精确 | 5,506,596 | 图像重编码，原 PNG 文件结构不保留。 |
| libcaesium 0.17.4，PNG 优化 6，保留元数据 | 7,798,817 | 283 张 RGBA 一致，0 张文件字节一致。 |
| libcaesium，质量 80 | 2,489,323 | 有损，历史测试记录中 283 张透明度有差异。 |

[旧研究记录](research-notes.md)包含更多模型消融和有损画质指标。独立图像可直接展示，归档需要解包。不同还原目标不共用一份压缩率排名。

## 在自己的图集上复测

从项目根目录执行。完整矩阵使用 Python 3.14 和 7-Zip。只测 MILC 与 ZIP 时可省略 `--seven` 与其他方法。输入请使用独立常规文件目录，临时目录、输出 JSON 和归档均需在输入外，报告名每次使用新名称。临时解包需足够可用空间。

```powershell
cargo build --locked --release --bin milc-cli
python -B benchmarks/compare.py assets assets-run.json --label assets --methods fast balanced zip
python -B benchmarks/compare.py images images-run.json --label local --seven "C:\Program Files\7-Zip\7z.exe" --methods zip tar-xz tar-zstd 7z-lzma2 7z-ppmd fast balanced high max
python -B benchmarks/noise.py noise-input
python -B benchmarks/compare.py noise-input noise-run.json --label noise --methods fast balanced zip
python -B benchmarks/report.py --check
```

`compare.py` 只把全部通过的本次结果写入指定位置，支持 `--milc` 指定程序和 `--threads` 指定并行数。`report.py --check` 核对随仓库提供的观测与明细是否一致，并不重新编码。更新公开结果时先复验样本及所有观察值，再运行 `python benchmarks/report.py` 生成明细，同步检查首页摘要。

## 输入清单与来源

发布的是聚合清单指纹。对相对路径使用正斜杠，按路径排序，将路径到 `[字节数, 小写 SHA-256]` 的映射编码成紧凑 UTF-8 JSON，计算其 SHA-256。各组指纹见[完整明细](measurements.md)。输入快照未随仓库发布，使用不同来源的同名素材时先检查指纹。

| 标识 | 输入选取 |
|---|---|
| icons | 本地图标基准的 283 张 PNG，未公开原图。 |
| game | Minetest Game 快照的 `mods` 游戏素材，保留相对层次。 |
| silk | Silk 包中的 PNG，去掉首层包目录，保留 `dist/png`。 |
| emoji512 | Twemoji 14.0.2 的 72×72 PNG。按文件名 UTF-8 字节的 SHA-256 升序取前 512 张，平铺文件名。 |
| open512 | OpenMoji 快照中以十六进制大写码位与连字符命名的 PNG，同上取 512 张。 |
| noise | 16 张 128×128 RGBA，固定输入的 SHAKE-256 输出作为像素。使用固定 PNG 存储块，可由[生成脚本](../benchmarks/noise.py)独立复现。 |

本轮保留的输入包 SHA-256 如下。源包改版或重新打包可能改变这些值，实际验收请使用解出后目录的清单。

```text
8799ae28f74ef22c4c6712c310953172f55d61c56293dd6da5fd3b47b6243459  minetest.zip
97197a1d1f00500c2588fff23740f332d1e1385720ed060e4485625347f78c70  silk.tgz
e10e955c58b49d1de9218f08b48bf52913c6deeee7c569daa97ba7a4df4a3716  twemoji.zip
3dfe7c3771a5f4b5f3c8d422cfba94e45e7de9bf64495cfdf197cc38aa048697  openmoji.zip
```
