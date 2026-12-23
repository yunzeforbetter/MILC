# MILC 智能压缩使用说明

## 从目标选择

| 需求 | GUI 设置 | 命令行选项 |
|---|---|---|
| 要保留哈希、元数据和透明区隐藏 RGB | 无损压缩 → 文件字节无损 → 均衡，打开校验 | `--level bytes --speed balanced` |
| 小图集希望加快极限试压 | 无损压缩 → 文件字节无损 → 极限 → 跨图共享 → 自适应试压 | `--level bytes --speed max --adaptive` |
| 进一步压缩照片原件 | 文件字节无损 → 极限，勾选跨图共享、跨图纹理预测、图集整数流与像素分布、PNG 原始压缩回放，关闭自适应试压 | `--level bytes --speed max --shared-bases --texture-mode atlas --deflate-replay --threads 1` |
| 只增加离线模型 | 文件字节无损 → 极限，勾选跨图共享、跨图纹理预测、离线预训练预测、PNG 原始压缩回放，关闭自适应试压 | `--level bytes --speed max --shared-bases --texture-mode pretrained --deflate-replay --threads 1` |
| 继续使用原有纹理预测 | 文件字节无损 → 极限，勾选跨图共享、跨图纹理预测、PNG 原始压缩回放，关闭图集整数流、离线预训练预测和自适应试压 | `--level bytes --speed max --shared-bases --texture-mode auto --deflate-replay --threads 1` |
| 保留原有小波包搜索 | 文件字节无损 → 极限，勾选跨图共享、跨图系数与小波包、PNG 原始压缩回放 | `--level bytes --speed max --shared-bases --packet-mode auto --deflate-replay --threads 1` |
| 单独试压跨图子带 | 无损压缩 → 文件字节无损 → 极限 → 跨图系数与小波包 | `--level bytes --speed max --packet-mode auto` |
| 照片和高色数图标再压小一些 | 无损压缩 → 文件字节无损 → 极限 → 局部子带 | `--level bytes --speed max --local-bands` |
| JPEG 原件归档 | 文件字节无损 → 均衡、高压缩或极限 → JPEG 可逆转码 | `--level bytes --speed max --jpeg-xl` |
| 允许重新生成 PNG，要求完整 RGBA | 像素无损 → 极限 | `--level pixel --speed max` |
| 像素无损更关心解码速度 | 同上，勾选经典像素模型 | `--level pixel --speed max --classic-pixel` |
| 图标预览优先速度 | 有损压缩 → WebP → 搜索自动 | `--level lossy --quality 80 --webp-method auto` |
| 照片按感知质量择优 | 有损压缩 → 自动择优 → 最低 S2 | `--level lossy --quality 80 --lossy-codec auto --min-s2 75` |
| 给预览包设字节上限 | 有损压缩 → 按目标体积 → 按字节 | `--level lossy --target-bytes 1048576` |
| 测试两种新预测器 | 文件或像素无损 → 高压缩或极限 → 上下文混合、可逆小波 | `--level bytes --speed high --context-mix --wavelet` |

文件无损保护相对路径和文件内字节。NTFS 权限、时间戳、备用数据流等文件系统属性不属于还原范围。像素无损保存 RGBA8，包括透明区域隐藏颜色。视觉无损允许改变完全透明位置的 RGB。涉及原件时请保留原始文件，解压并核对后再做迁移。

## Windows 命令示例

在解压后的程序目录中运行。示例输入目录为当前目录下的 images。把输出放在输入目录以外。

```powershell
.\milc-cli.exe compress .\images .\backup.imgp --level bytes --speed max --adaptive --jpeg-xl
.\milc-cli.exe decompress .\backup.imgp .\restored
.\milc-cli.exe compress .\images .\pixels.imgp --level pixel --speed max
.\milc-cli.exe compress .\images .\preview.imgp --level lossy --quality 80 --lossy-codec auto --min-s2 75
.\milc-cli.exe compress .\images .\bounded.imgp --level lossy --target-bytes 1048576 --alpha-error 0
```

## 图集整数流和像素分布

在“无损压缩”选择“文件字节无损”和“极限”。勾选“跨图纹理预测”后启用“图集整数流与像素分布”。这同时开启离线模型。为追求体积，可同时开启跨图共享和 PNG 原始压缩回放，关闭自适应试压。已有默认设置保持不变。

~~~powershell
.\milc-cli.exe compress .\images .\photos.imgp --level bytes --speed max --texture-mode atlas --shared-bases --deflate-replay --threads 1
.\milc-cli.exe decompress .\photos.imgp .\restored
~~~

`--texture-mode distribution` 单独增加像素分布预测。`atlas` 保留它，继续加入跨图可逆整数预测和颜色组合模型。程序按实际码流长度选用候选。部分照片能明显缩小，小图集可能只有时间成本。文件字节无损会保留 PNG 编码决策和元数据。需要原件时请保留 `--level bytes` 和默认校验，并使用配套程序解压。旧程序不能解码选中新格式的分片。

在自己的图集上比较三种模式可执行下列命令。Python 校验脚本每次压缩后独立解包，核对相对路径、大小和 SHA-256。加 `--gpu` 会再运行一次图集模式，比较 CPU 和 GPU 生成的归档。使用固定线程数以便比较。

~~~powershell
python .\benchmarks\check_smart.py .\milc-cli.exe .\images --atlas --shared-bases --threads 1 --gpu
.\milc-entropy.exe .\images --gpu
~~~

第二条命令只测独立的 rANS 熵编码环节。按原始像素生成测试符号，输出 JSON，既不改动素材也不生成归档。`cpu_ns` 和 `gpu_ns` 各含五次热运行，另列首次 GPU 批次、建表与解码核对时间。`payload_bytes` 不含概率表和容器。硬件实验需要 Windows x64 和受支持的 NVIDIA 驱动，设备不可用会显式报错。省略 `--gpu` 可只跑 CPU。常规压缩命令的 `--gpu` 仍用于搜索和整数网络推理，归档的上下文算术编码仍由 CPU 执行。

## 离线预训练预测和 CUDA 批量推理

极限档开启“跨图纹理预测”后可勾选“离线预训练预测”。训练已经完成，使用时无需提供训练图片、Python 或网络。该选项增加一次候选试编，按最终像素码流长度与已有模式竞争。使用旧解压器时请保留原来的 `auto` 选项。早期程序无法读取选中预训练模型的分片。

~~~powershell
.\milc-cli.exe compress .\images .\photo.imgp --level bytes --speed max --threads 1 --shared-bases --texture-mode pretrained --deflate-replay
.\milc-cli.exe decompress .\photo.imgp .\restored
~~~

可在上面的压缩命令末尾加 `--gpu`，或在 Windows x64 的界面勾选“CUDA 匹配与推理”。此项仅加速部分计算。适合批处理的图像会出现“CUDA 离线推理”日志。单图超过 1,048,576 像素、内部颜色样本不足 4,096 个或 CUDA 不可用时，预训练模型走 CPU。解压一律走 CPU。小图和短任务建议先试 CPU。

用下面的命令对自己的图片比较原有纹理预测、预训练 CPU、预训练 GPU。脚本会分别解包核对内容，并要求两个预训练归档的 SHA-256 相同。`cuda_prior_calls` 是日志中的成功图像试编次数，0 表示没有观测到 GPU 预训练推理。无 NVIDIA 设备可省略 `--gpu`。

~~~powershell
python .\benchmarks\check_smart.py .\milc-cli.exe .\images --pretrained --shared-bases --gpu
~~~

## 跨图纹理预测

用于文件字节无损和像素无损的极限档。默认关闭。勾选后自动包含局部子带和小波包比较，原有两个选项会收起。需要还原文件内的每一个字节时请选文件字节无损。请保留同包解压程序，早期解码器无法读取新纹理码流。

~~~powershell
.\milc-cli.exe compress .\images .\texture.imgp --level bytes --speed max --threads 1 --shared-bases --texture-mode auto --deflate-replay
.\milc-cli.exe decompress .\texture.imgp .\restored
~~~

以体积为先时建议保留校验并关闭“自适应试压”。启用自适应试压时部分小图块只进行共享编码，因而跳过全部纹理预测。像素无损需关闭“经典像素模型”。分片至少有 4,096 个待处理像素时才会尝试这些模型，模型在分片之间独立。

命令行参数 `--texture-mode` 按顺序累加。`dictionary` 使用稀疏字典，`nonlocal` 再加非局部匹配，`deep` 再加多尺度条件网络，`auto` 还比较局部区域混合预测。`pretrained` 在保留前述所有候选的基础上，增加内置整数网络和在线校准。可省略 `--packet-mode` 或同时指定 `--packet-mode auto`。关闭纹理时省略 `--texture-mode`。开启后会增大计算开销。实际包大小还受内存预算、分块、线程、PNG 编码方式及共享基础图的影响。

可选 `--gpu` 在支持 CUDA 的 Windows x64 设备上为图片排序和跨图注意力批量搜索候选。模型更新、算术编码和解压仍由 CPU 执行。小批量可能受设备初始化影响而更慢，设备不可用时使用 CPU。可运行下列命令比较基线和四种设置。每种都会单独压缩、解包并检查相对路径、长度和 SHA-256。

~~~powershell
python .\benchmarks\check_smart.py .\milc-cli.exe .\images --textures --shared-bases
~~~

## PNG 原始压缩回放

适用于需要保留原文件哈希的静态 PNG。选择“无损压缩 → 文件字节无损 → 极限”，勾选“PNG 原始压缩回放”。它默认关闭，可单独使用。需要尽量小的独立归档时，可同时勾选“跨图共享”和“跨图系数与小波包”，关闭“自适应试压”，并行上限设为 1。保持解压校验开启。

```powershell
.\milc-cli.exe compress .\images .\exact.imgp --level bytes --speed max --shared-bases --packet-mode auto --deflate-replay --threads 1
.\milc-cli.exe decompress .\exact.imgp .\restored
```

匹配成功的图片可用少量压缩参数重放原始数据流。文件内容和 PNG 元数据保持不变。相同画面的 PNG 可能由不同编码器生成，收益会随原始编码规则变化。普通压缩参数已足够或完整候选未变小时，保留原路径。包含远距离短匹配扩展参数的归档需要本次或更新的兼容程序，请与压缩包一起保存。旧版可能报告“zlib 重压失败”。

可用 `python .\benchmarks\check_smart.py .\milc-cli.exe .\images --deflate-replay --shared-bases` 比较同一目录开关前后的归档字节数。脚本会另起进程解包，检查相对路径、字节数与 SHA-256。

## 跨图系数与小波包

在文件字节无损或像素无损的极限档，勾选“跨图系数与小波包”或使用 `--packet-mode auto`。自动包含局部子带，逐分片试压跨图系数、两层整数小波包和两者联合，保留实际更小的码流。需要分别比较时使用 `--packet-mode shared`、`--packet-mode tree`、`--packet-mode joint`。此处的 shared 指高频系数与分布的共享。原有的 `--shared-bases` 用于共享基础图层，可同时开启。

要求原文件哈希、元数据和大小完全一致时使用 `--level bytes`，并保留解压校验。像素无损允许重写文件。开关默认关闭，小分片或仅走共享模板的块可能不启用。新增码流需要配套新版解码器。局部小波包与原有的整片“可逆小波”是独立候选。

## 局部子带

在文件字节无损或像素无损的极限档开启 `--local-bands`。像素模式需关闭经典像素模型。预计至少 4,096 像素的深度预测分片才试压，分片上使用更小的候选。已有的跨图共享、上下文混合和可逆小波可继续参与各自的比较。开启自适应试压后，只走共享模板的块会跳过子带。新格式需要配套 MILC 解压，请将程序和归档一起保留。开关默认关闭。

## 选择规则与边界

1. **文件极限档**。自适应试压默认关闭。至少 64 张、九成图不超过 8192 像素且合计不超过 3,145,728 像素的普通 PNG 组走共享编码。全组为至少 16,384 像素的真彩色 PNG 且每张文件大小至少 1 B/像素时，保留深度与原流联合预测，跳过均衡复压。混合格式、16 位、隔行等情况保留完整路径。路由读取 PNG 头和文件大小，不预知各候选的最优体积，可能错过更小的结果。
2. **像素极限档**。分片累计达到 4096 像素后，默认额外比较共享参数的多尺度概率预测。保持现有像素载荷格式。经典选项关闭该额外计算。复杂照片通常解码更慢，独立噪声可能没有收益。
3. **JPEG**。先检查头、尺寸和字节上限，再用 JPEG XL 生成可重建数据，逐文件逆转并比对原件。验过才参与整段比较。计入长度、每个转码原件的 SHA-256 和其余原样文件。JXLR 仅在严格缩小时写入。上限为单个文件 32 MiB、每边 16,383、总像素 16,777,216，原件段合计最多 256 MiB。无法转换、已切片或没有收益时沿用原文件通路。大批目录按块择优，混合内容可能抵消 JPEG 收益。
4. **有损档**。默认 WebP method 6。单独使用 `--webp-method auto` 时，小于等于 65,536 像素或带透明度的图用 method 4，其余用 6。也可指定 4 或 6。自动选码对小图会比较精确 WebP，配合自动搜索还会保留精细 WebP 候选。小图占九成以上、单张最多 1,048,576 像素且总量不超过 3,145,728 像素的多图组，额外比较整组 RGBA 无损归档。按整包字节数选胜者。普通 WebP 固定质量模式在单块至少 16 张且平均面积不超过 4,096 像素时，也会在同样的总量和单图上限内比较整组 RGBA 归档。小图若触发质量保护，会先用 method 4 试探质量区间，精细模式再用 method 6 复核。详见 [有损自适应质量](lossy-adaptive-quality.md)。
5. **照片择优**。输入照片需能被 MILC 解为 8 位 PNG、BMP、TGA。已有 JPEG 文件在有损档仍走原文件通道。自动选码对较大不透明图比较 WebP、AVIF 4:4:4 和 JPEG XL。有合格的 WebP 基准时，自动选用新编码需小于 WebP，平方误差之和不超过该基准的 1.41 倍。该限制无法保证感知质量相同。指定 `--lossy-codec avif` 或 `jxl` 为优先尝试，若不可用、透明、尺寸超限或收益不足，可回退 WebP 或原件。各编码器的质量标尺不同。输出是 MILC 归档，解包的有损图像转换为 PNG。
6. **质量与体积**。`--min-s2 0..100` 使用 libjxl 的 SSIMULACRA2，按 8 位 sRGB 计算。透明图须在纯黑、纯白、深灰与浅灰四种背景上分别达标。任意一边小于 64、超过 2,097,152 像素、评分失败或要求 100 时只允许像素完全相同的结果或原件。候选不合格时允许提高 WebP 质量，仍不合格回存原件。默认 `--alpha-error 0` 逐像素保留 Alpha，显式设置 1 至 127 才允许半透明位置有界量化，0 与 255 两端保持不变。`--quality`、`--target-percent`、`--target-bytes` 三选一。按目标体积使用有限次二分试压，包含文件表、原件和分块索引。不同编码器切换时体积可能不单调，不能保证找到所有可行解。试压不达标则报错，不覆盖已有输出。
7. **实验模型**。高压缩或极限档可分别启用上下文混合、可逆小波，不能与自适应试压同开。分片上限 4,194,304 像素。两者在可逆绿色差分后，按颜色通道、邻域活动、相邻差异和绿色残差维护四组统计。小波使用三级模 256 的整数 Haar 提升、按方向子带分组、两枚固定截断隐藏单元和在线学习的读出权重。模型跨图延续，分片重置。宽高及全部 RGBA 纳入 CRC32，未省字节时丢弃候选。当前实测未优于原模型，建议仅用于研究。

## 读取兼容性

* 未触发新载荷时可沿用旧解码器，建议保留配套完整程序。
* JXLR、AV1C、JXLC 需要启用 native-codecs 的完整构建。PXLS 整组像素无损、LCMX 及 WLNN 可用本次完整或精简构建读取。旧版无法读取这些新载荷。启用选项不代表归档中一定出现对应载荷。
* 无损模式校验默认开启。字节档对照原件，像素档比对全部 RGBA。有损档校验尺寸、透明度误差及启用的 S2 门槛。原样文件按字节校验。续压会核对模式、候选开关、质量策略及输入摘要。

## 从源码构建

精简构建沿用 `build_windows.cmd`，不依赖 JPEG XL 或 AVIF。完整构建需要 Rust MSVC、VS 2022 C++ 工具链、CMake、NASM、Perl、curl.exe 和 tar.exe。使用独立的短缓存目录。普通 Windows PowerShell 运行以下命令。

```powershell
.\tools\build_native_windows.ps1 -Cache C:\milc-cache
```

脚本按 SHA-256 校验固定依赖包，构建静态库和两份程序，运行测试后输出到 `dist\windows-full`。已缓存六个源包和 Cargo 依赖时可追加 `-Offline`。已完成本地依赖构建后可用 `-ReuseLibraries`。libjxl 的 SSIMULACRA2 使用内部 C++ 接口，请保持头文件、源码、静态库和 MSVC 运行库一致。许可见 NATIVE-LICENSES.txt 和 THIRD-PARTY.md。
