# PixPack 分卷压缩实验

## 加密前跨组共享

[全量结果](../../docs/pre-encryption-sharing.md) · [分项数据](shared-results.json) · [跨组字典](shared_groups.py)

沿用下方准备步骤和工作目录。完成依赖准备并编译两个辅助程序后，在本机终端运行以下对照。密钥只在交互提示中输入。对上次已验证过的普通全量包也可运行第三条命令。两条全量命令任选其一，使用目录或全量包作为输入。

~~~powershell
python -B "$lab\test_shared.py" $gear
python -B "$lab\test_decisions.py" $worker $gear
python -B "$lab\replay_delta.py" 'D:\parts' $gear $worker --percent 100 --workers 7 --shared
python -B "$lab\replay_delta.py" 'D:\base.m22f' $gear $worker --percent 100 --workers 7 --shared
~~~

`--shared` 在现有分块去重和相似排序之后增加两种候选。每个分组可借用更早的块作为 Zstd 前缀，最多 2 MiB。每四组再试合并，最多 32 MiB。试编结果含索引，按完整帧大小选择。大窗口增加内存需求，有多个并发任务时可降低 `--workers`。不加开关时保持原实验编码。新实验的 SHARECUT 流需要配套解码代码。一次试验创建的包会随临时目录清理，不能用作备份。

下列诊断只适用于已有的本地可信 ZIP。首项回放 ZIP，其余分别统计同内容成员、非纯色图块命中和分类型训练字典。各项对照口径不同，不可加总。只打印汇总，不打印文件名和原始数据。

~~~powershell
python -B "$lab\member_delta.py" $zip $gear $worker --percent 100 --workers 7 --shared
python -B "$lab\member_profile.py" $zip
python -B "$lab\tile_profile.py" $zip
python -B "$lab\type_dictionary.py" $zip
~~~

`groups.headers` 表示联合流，含 PNG 及其他数据和 ZIP 结构。它不包含单独编码的 TGA 图带。以 `sealed` 读取最终加密包体积，以最后一行的 `verified_zip`、`verified_stream` 和 `verified_volumes` 确认回放。

[实测与论文依据](../../docs/compression-research.md) · [全量数据](results.json) · [编码决策与增量实测](../../docs/decision-research.md) · [第二组数据](decision-results.json)

本目录用于本机可信数据。实验只接受同一套 PixPack 加密分卷或普通全量包，原始载荷需要是 ZIP 或能逐字节重建的 XZ / gzip 包。最小归档依赖原密钥、配套的 PixPack、压缩库和这套解码器。生产版 MILC 图形界面和普通解包器不读取 `.milclab`。请保留原件。本实验没有做不可信输入的资源限制审计。

## 准备

从仓库根目录执行。使用 Python 3.14、Rust、NumPy、Pillow（支持 WebP）、cryptography 及配套 PixPack 源码。实测为 Windows x64，Python 3.14.0，NumPy 2.4.4，Pillow 12.1.1，libwebp 1.6.0，cryptography 46.0.5，Zstandard 1.5.7。设置可信的本机源码路径，示例中所有输入输出均为占位路径。

~~~powershell
$env:PIXPACK_SRC = 'D:\src\pixpack'
$lab = 'benchmarks\reduction'
$gear = Join-Path $env:TEMP 'milc-gear.exe'
rustc --edition 2021 -O "$lab\gear.rs" -o $gear
python -B "$lab\smoke.py" $gear
python -B "$lab\roundtrip.py" $gear
~~~

第一项测试覆盖错位重复、独立颜色与 Alpha 引用、完全透明的隐藏色、IDAT 边界、损坏回退及坏帧拒绝。第二项使用临时密钥生成三卷 PNG，验证归档，删除测试用原件，独立恢复并检查篡改拒绝与禁止覆盖。

## 测量、保存与恢复

~~~powershell
python -B "$lab\envelope.py" 'D:\parts' 'D:\base.m22f' $gear
python -B "$lab\hybrid.py" 'D:\base.m22f' $gear --workers 7
python -B "$lab\hybrid.py" 'D:\parts' $gear --workers 7 --output 'D:\test.milclab'
python -B "$lab\hybrid.py" 'D:\test.milclab' --restore
python -B "$lab\hybrid.py" 'D:\test.milclab' --restore --output 'D:\restored'
~~~

- 第一条将分卷和普通全量包按索引、文件哈希与密文摘要核对，再评估密文分块。普通包由 [PixPack 工具](../../tools/pixpack/README.md) 的全量归档生成。
- 第二条和第三条分别演示临时测量和保存。两者都会回读新密文，校验内部 ZIP、原始压缩流、认证标签、完整密文以及每个原始 PNG 的 SHA-256。只有全部通过才允许发布输出。未指定输出时，临时包随测试结束清理。
- 第四条校验已有实验包，第五条恢复原始 PNG。恢复不需要旧包或 Gear 程序。密钥只在本机终端提示时填写。所有输出必须是新路径。只对可信来源运行，别把密钥写进命令、脚本或报告。
- 实验使用映射文件、临时明文和全局索引。无输出时使用系统临时目录，有输出时在目标的父目录中暂存。本次约 10 GB 的 ZIP 在运行前预留 55 GB 临时空间，未测峰值。异常断电可能留下临时文件。使用受保护的本地磁盘，正常清理不等于安全擦除。

## 可选的独立对照

以下命令面向已合法取得的同一份可信 ZIP。第一项会创建并还原整个 ZIP，后两项只计算其中按原样存储的 PNG 成员的局部指标。后两项输出不能作为整包体积使用。

~~~powershell
python -B "$lab\fusion.py" 'D:\sample.zip' $gear --workers 4
python -B "$lab\png_overlap.py" 'D:\sample.zip' --workers 2
python -B "$lab\png_trial.py" 'D:\sample.zip' --workers 3
~~~

要对照经典 zlib，在 x64 Developer PowerShell 使用仓库构建产生的 zclassic.lib。以下命令在临时目录编译辅助 DLL，仅用于最后一项对照。只加载本机自行编译的文件。

~~~powershell
cargo build --release --locked --bin milc-cli
$library = Get-ChildItem 'target\release\build\milc-*\out\zclassic.lib' | Select-Object -First 1
$root = (Get-Location).Path
$classic = Join-Path $env:TEMP 'milc-classic.dll'
Push-Location $env:TEMP
try {
    cl.exe /nologo /O2 /MD /LD /I"$root\zlib-1.3.1" "$root\benchmarks\reduction\classic.c" $library.FullName /Fe:$classic
} finally {
    Pop-Location
}
python -B "$lab\png_trial.py" 'D:\sample.zip' --workers 6 --classic $classic
~~~

`png_trial.py` 统计单个成员不超过 64 MiB 且解压后扫描行不超过 32 MiB 的候选。超出范围、不能重放或不符合条件时跳过或保留原始字节。每组计入候选标签、长度、顺序索引及 Zstd 帧。无效 CRC、尾随数据和透明度按原字节处理。原始数据完整通过可逆检查后才统计候选成本。

## 编码决策与更新补丁

沿用上面的 Python 环境、`PIXPACK_SRC`、`$lab` 和 `$gear`。辅助程序是独立的 Rust 项目，锁定 preflate-rs 0.7.6，未加入 MILC 默认依赖。仅运行自行编译的二进制程序。分发前须核对[第三方依赖](../../THIRD-PARTY.md)。

~~~powershell
$build = Join-Path $env:TEMP 'milc-research-build'
cargo build --release --locked --manifest-path "$lab\decisions\Cargo.toml" --target-dir $build
$worker = Join-Path $build 'release\milc-decisions.exe'
python -B "$lab\test_decisions.py" $worker $gear
~~~

回归包含原始 DEFLATE 重建、嵌套 ZIP、gzip、zlib、PNG 尾随字节、TGA，以及模拟缺少 0%、10%、100% 文件的 ZIP 往返。另用临时密钥回放合成的三张分卷，分别测试模拟基础包、指定的旧 ZIP 和无旧包全量回放。全量测试要求基础 ZIP 为 22 B、旧文件引用数为零，文件数和原始字节数与输入一致。用错基础包和截断补丁应当报错。

### 可信 ZIP 的独立对照

按需替换路径。只对本地可信 ZIP 和图片集使用。PNG 分组结果不含文件名与全局索引。抽样按 ZIP 中登记的 CRC 取模，`--rate 1` 取全部符合条件的 PNG。单独测内部 ZIP 时，不做原加密分卷回放。

~~~powershell
$zip = 'D:\sample.zip'
python -B "$lab\composition.py" $zip
python -B "$lab\containers.py" $zip $worker --rate 16 --workers 6
python -B "$lab\decisions.py" $worker $zip --workers 7
python -B "$lab\decisions.py" $worker 'D:\icons' 'D:\game' --workers 4
python -B "$lab\delta_trial.py" $zip --percent 1
python -B "$lab\delta_trial.py" $zip --percent 5
python -B "$lab\member_delta.py" $zip $gear $worker --percent 5 --workers 5
python -B "$lab\member_delta.py" $zip $gear $worker --percent 100 --workers 6
~~~

`delta_trial.py` 对照通用块补丁。`member_delta.py` 复用完整文件，尝试 PNG 编码决策残差、TGA 图带编码和其他字节分块压缩。百分比是确定性的文件名哈希分桶阈值。100 时从零条文件记录的标准空 ZIP 开始，禁止引用目标数据。所有测量在临时目录内写入并还原，检查 SHA-256 后清理。需要足够的空间容纳源包、基础包、还原结果和中间数据。

### 从加密分卷做全链路复测

按目标选择一条命令，在本机交互终端输入密钥。第一条测首次分发，使用程序生成的标准空 ZIP。第二条模拟基础包缺少少量文件。第三条只读使用已存在的旧 ZIP，要求解码端持有完全一样的字节。`--base-zip` 与 `--percent` 互斥。第一项参数可换成已核对过的普通全量包。

~~~powershell
python -B "$lab\replay_delta.py" 'D:\parts' $gear $worker --percent 100 --workers 7
python -B "$lab\replay_delta.py" 'D:\parts' $gear $worker --percent 5 --workers 5
python -B "$lab\replay_delta.py" 'D:\parts' $gear $worker --base-zip 'D:\previous.zip' --workers 5
~~~

`compact` 是恢复 ZIP 所需的补丁，`sealed` 还包含分卷重建参数和新加密封装。两者均不含基础包。旧版含压缩成员时，当前算法只引用其中按原样存储的成员。以程序正常退出、`verified_zip` 和 `verified_stream` 均为真、`verified_volumes` 等于输入卷数为成功条件。所有实验只输出统计，未提供永久保存补丁或生产解包功能。不要删除原件。

全量复测还要检查 `percent = 100`、`base = 22`、`references = 0`。时间从完成本机解密与展开 ZIP 后起算。`encode` 计至写完新密文，`through_zip` 计至恢复 ZIP 并核对摘要，`recompress` 只计复现和核对原压缩流，`elapsed` 计至所有分卷回放完成。请勿把累计时间相加。
