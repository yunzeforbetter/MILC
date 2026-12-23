# 发布检查清单

## 构建与验收

- [ ] 确认发布提交、工具链、平台与 `Cargo.lock`，使用全新构建目录运行[贡献指南](../CONTRIBUTING.md)中的测试。记录未覆盖的系统或硬件。
- [ ] Windows 运行 `build_windows.cmd`，macOS 运行 `sh build_macos.sh`。分别在目标系统实际启动 GUI 与 CLI。macOS 的本地签名不能替代正式分发签名和公证。
- [ ] 在新目录测试默认归档、旧包读取、损坏包拒绝、跨块续压和大文件回退。核对相对路径、大小、SHA-256。性能说明应匹配所分发的构建及测试条件。
- [ ] 可选 PixPack 只有在依赖来源、再分发许可和配套还原测试确认后才纳入二进制包。在无外部 Python 环境的机器上复验。

## 打包与分发

- [ ] Windows 依赖备齐后运行 `python tools/windows_notices.py`。核对变动，检查包内 LICENSE、NOTICE、THIRD-PARTY.md、NATIVE-LICENSES.txt 和 WINDOWS-NOTICES.txt。

- [ ] 源码包包含 README.md、README-zh.md、LICENSE、NOTICE、THIRD-PARTY.md、Rust 源码、测试、锁文件、构建脚本、应用资源、zlib 源码和许可、文档及基准程序。排除 `.git`、构建目录、私有样本、密钥、缓存、归档与调试文件。
- [ ] 对目标平台使用 `cargo tree --locked` 核对实际依赖，结合 [第三方说明](../THIRD-PARTY.md)收集适用的版权、许可和专利声明，包含本地链接的 C 库。可选组件单独核查。
- [ ] 二进制包命名使用平台与架构，软件版本和提交标识记录在发布说明。需要代码签名时先签名后计算 SHA-256，核验解包后的程序与说明文件。
- [ ] 说明最低可用解码器和格式变动、已知限制、回退方法、支持渠道和安全报告入口。发布前复核样本授权及仓库可见性，保留可验证的旧解码器。
