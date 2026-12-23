# MILC · PixPack

本目录为可选集成，核心项目的 Windows 构建只生成 CLI 和 GUI。使用下列命令前请按文末“源码构建”准备配套程序，或使用包含三个可执行文件的发行包。源码方式运行时须先设置 `PIXPACK_SRC`。

直接归档原始图片用 milc-gui.exe 的文件字节无损均衡档。需要加密 PNG 时打开独立 PixPack，选择「深度压缩」。图像压缩包 通过 AES-GCM 验证后，用内置 MILC 还原原始 ZIP 并检查 SHA-256。菜单 9 和 10 仍用于未加密的原图分卷。保留本目录下三个 MILC 程序的相对位置。

增量工具可按原始压缩字节重放 图像压缩包，也能重建使用 16 MiB 字典的 XZ 负载。加密分卷是否适合增量备份仍取决于两个版本的实际共享数据量。

解压发行包，打开 milc-pixpack.exe。普通全量包和增量包用不同命令。输出必须是一个全新的文件或目录。输入 PNG 目录只放同一组完整分卷。原始 .imgp 归档继续使用 milc-gui.exe 或 milc-cli decompress。

| 菜单 | 输入 | 输出 |
|---|---|---|
| 1 全量归档 | 一组加密 PixPack PNG | 独立 .m22f，保留原始密文和分卷索引 |
| 2 还原分卷 | 普通或深度 .m22f | 原来的所有 PNG |
| 3 创建增量 | 旧 PNG 目录或普通 .m22f，加新版 PNG 目录 | 加密 .m22d，按需填写 100 MB 上限 |
| 4 应用增量 | 与创建时相同的基础版本，加 .m22d | 新版所有 PNG |
| 5 深度全量试压 | 一组加密 PNG | 选择较小且能还原的 .m22f |
| 6 原文件转无加密 PNG | 单个文件或文件夹 | 无加密 RGB 分卷目录 |
| 7 从无加密 PNG 还原 | 同一组全部分卷 | 内部文件或目录 |
| 8 加密分卷转无加密 PNG | 一组加密 PNG 或普通 .m22f，需本机输入密钥 | 无加密 RGB 分卷目录 |
| 9 图集字节无损转无加密 PNG | 原图目录 | 内含 images.imgp 的 RGB 分卷 |
| 10 从图集 PNG 还原 | 由菜单 9 生成的完整分卷 | 还原全部原图 |

**选项 6、8 和 9 生成的图片不受密钥保护，持有完整分卷即可读取所有文件。** 请将临时目录和输出放在可信磁盘上，保留加密原件。需要原始加密 PNG 的字节完全相同时使用 1 和 2。

普通全量包无需密码即可恢复外层 PNG，内部仍由原密钥保护。分卷名称、尺寸、哈希等外层索引可见。深度和增量操作会在本机终端要求输入 PixPack 密钥，输入不显示。深度包回退普通格式时，恢复无需密钥。若需取出 PNG 内的文件，请在原 PixPack 中解密。整个流程均不上传文件。

使用 Windows 命令行时请让 milc-pixpack.exe 与 milc-cli.exe 保持同目录。示例路径是占位符，输出不可位于输入目录内。

~~~powershell
.\milc-cli.exe pixpack full "D:\old" "D:\old.m22f"
.\milc-cli.exe pixpack restore "D:\old.m22f" "D:\old-restored"
.\milc-cli.exe pixpack delta "D:\old.m22f" "D:\new" "D:\update.m22d" --max-mb 100
.\milc-cli.exe pixpack apply "D:\old.m22f" "D:\update.m22d" "D:\new-restored"
.\milc-cli.exe pixpack full "D:\new" "D:\candidate.m22f" --deep
~~~

## 预测编码与兼容模式

混合目录用菜单 6，已有加密分卷用 8，取回内部文件用 7。纯图集可用菜单 9 和 10。图集模式使用 MILC 文件字节无损档，封装后自动回读并解开内层归档，比对每个文件的路径和 SHA-256。空目录或未支持的输入导致清单不符时会停止发布，此时可使用普通模式。菜单 7 读取图集包会得到 images.imgp，需要继续解压。图集入口要求 milc-cli.exe 与 milc-pixpack.exe 在同一目录。

~~~powershell
.\milc-cli.exe pixpack image-pixels "D:\icons" "D:\png" --speed balanced --threads 4
.\milc-cli.exe pixpack restore-images "D:\png" "D:\icons-out"
.\milc-cli.exe pixpack pixels "D:\mixed" "D:\rgb" --optimize-png
.\milc-cli.exe pixpack pixels "D:\mixed" "D:\compatible" --legacy
~~~

- 普通模式增加跨组相似片段查找和异或差分、PNG 连续 IDAT 与内嵌 zlib 流重建、部分程序文件的分支指令变换及高熵组复查。对候选与原分组实际编码长度择优。原序方案仍会试压，因此耗时可能增加。限制相似索引最多 60 万个采样位置。新差分仅允许向前引用同一归档中已恢复的等长片段。
- 只有完整匹配原始流才采用 zlib 重建。请保留配套发行版，不同 zlib 版本可能无法重现一致的压缩字节。最终 ZIP 摘要不符时停止解包。菜单 7 可读取基础编码和预测编码两种格式。需要兼容基础解码器时对 pixels 命令加 --legacy。图集入口和原 .imgp 模式相互独立。
- 默认图集模式使用均衡档 4 线程，也可指定 --speed high --threads 1。图集模式会暂存内层归档和完整解压结果，请预留空间。除原有加密入口外，新像素模式均无密码保护。

## 无加密像素模式

~~~powershell
.\milc-cli.exe pixpack pixels "D:\source" "D:\rgb" --workers 4
.\milc-cli.exe pixpack pixels "D:\old.m22f" "D:\converted" --from-encrypted
.\milc-cli.exe pixpack restore-pixels "D:\converted" "D:\extracted"
~~~

- 打包普通目录时，按类型和大小组织 ZIP 字节，跨文件共用重复片段。对候选数据采样，比较按字节转置、跨行差分、位平面、TGA 颜色与空间预测，按实际压缩长度取舍。自动与原 ZIP 比较。可用 --compare-xz 增加一次整包 XZ 试压。转换带 XZ 的旧包时自动比较原 XZ。择优依据是载荷字节数。加上 --optimize-png 会逐张比较原始 PNG 与 zlib 6 重编码后的总字节数，保留较小版本。
- 还原需要 MILC 的菜单 7，或本次更新过的 PixPack 源码及 pixel_archive.py。未更新的独立 PixPack 程序不能保证读取新格式。原来的加密打包仍要求密钥。
- 每张图的顺序、分卷头、数据和摘要均在像素里。可以改 PNG 文件名、重新编码压缩流或清除附加元数据。请保持 RGB 8 位数值、像素位置、尺寸和全部分卷不变。缩放、截图、调色、转 JPEG、丢卷都会破坏还原。无密钥哈希可检测损坏，无法认证来源。
- 还原保留内部普通文件的字节、相对路径和空目录。原文件系统权限、备用数据流、时间戳不在范围内。请使用静止的本机目录，新打包入口拒绝链接和目录联接。仅处理可信来源的包。
- 单组数据最多 8 MiB，压缩并发默认最多 8，--workers 1 到 8 可降低内存占用。ZIP 上限 256 GiB，最多 250 万段，索引内存随文件量增长。临时磁盘建议准备原始目录大小的 4 倍，实际取决于压缩率。程序正常结束自动删除中间文件。
- 图片集可以先用 MILC 的文件字节无损档打成 .imgp，再把这个文件交给菜单 6。恢复时先用菜单 7 取出 .imgp，然后用 milc-gui.exe 解压。需要保留 PNG 内部元数据时必须使用 bytes 档。

~~~powershell
.\milc-cli.exe compress "D:\icons" "D:\icons.imgp" --level bytes --speed balanced --threads 4
.\milc-cli.exe pixpack pixels "D:\icons.imgp" "D:\icons-rgb"
.\milc-cli.exe pixpack restore-pixels "D:\icons-rgb" "D:\restored"
.\milc-cli.exe decompress "D:\restored\icons.imgp" "D:\icons-out"
~~~

## 加密全量和增量限制

- 仅支持当前 PixPack 写出的加密统一渐变、RGB 兼容、RGBA 8 位和 16 位分卷。排除近色排序。外部修改的 PNG 编码、附加块、不同 zlib 版本或未知 XZ 设置可能使精确复现失败。创建时重放并逐卷核对 SHA-256，失败不会发布不完整输出。请保留兼容的程序版本。
- 普通全量存储原始 PXAE。还原按原始头和尺寸重建 PNG，校验完整文件。SHA-256 用来验证文件字节，不能替代来源认证。文件系统时间和权限不计入。
- 深度和增量模式先校验 AES-GCM。支持内部 ZIP、PixPack 自己生成的 gzip 或 XZ 包。在原 ZIP 字节上按成员和内容锚点切块，比较原样、Deflate、旧版引用、包内引用、相同位置异或残差或 TGA 通道差分。新配方和目标原始参数使用新的随机盐和 nonce 加密。还原先校验原 ZIP 和压缩流哈希，再重现已认证的原密文，核对标签和 SHA-256，最终核对各 PNG。
- 两个版本须使用相同密码，基础包以密文和 ZIP 的 SHA-256 绑定。内容相同但重新加密的旧版不可替换。深度格式若要作基础版，请先还原成 PNG。增量包不能单独还原。预算按 1 MB 等于 1,000,000 字节计算，超出即报错，保留原始文件。预算仅限制成品，不限制临时空间。
- 深度和增量处理中会暂存解密后的 ZIP。请在受信任、空间充足的本机磁盘上运行。正常退出或报错时清理，断电和强制结束后可能留下临时数据。建议临时盘预留数倍展开 ZIP 大小的空间。每个展开的压缩外包及目标 ZIP 上限为 256 GiB，索引最多跟踪 150 万块，超过后会减少复用。档案内容和文件数会影响时间与峰值内存。
- 当前实现按文件和内容边界做精确匹配。均匀数据平均每 32 KiB 出现一个候选锚点，最大块 128 KiB。跨版本补丁大小取决于实际变化量。不能保证任意更新都在 100 MB 内。

## 源码构建

基于 Python 3.14、PyInstaller、NumPy、Pillow、cryptography 和原仓库的 Rust 环境。在项目根执行 tools\pixpack\build_windows.cmd。环境变量 PIXPACK_SRC 指向包含 pixpack.py、pixel_archive.py 和 pixel_sort.py 的原工程目录。测试时，在 tools\pixpack 下执行 python -B -m unittest test_pixpack test_pixels test_prediction。请固定 PixPack 和 Python 压缩库版本以保持字节复现能力。
