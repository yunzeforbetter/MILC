# 参与 MILC

先按 [中文说明](README-zh.md) 或 [English README](README.md) 运行一次归档往返。核心为 Rust 和随仓库构建的 zlib、libwebp。MILC 原创算法代码按项目 Apache-2.0 分发。提交原创贡献时请确认有权按 Apache-2.0 提交，另有书面约定时依其约定执行。第三方代码保留原许可及署名，改动需明确标注。引入依赖时请同步更新第三方清单及适用的发布声明。WebP 原生源码核验和升级步骤见 [来源记录](third_party/libwebp/MILC.md)。常规贡献无需安装 PixPack 或 CUDA。

## 本地验证

```sh
cargo build --release --locked --bin milc-cli --bin milc-gui
cargo test --release --locked --all-targets
python -B benchmarks/report.py --check
```

Windows 上有兼容设备时另跑 `cargo test --release --locked --lib cuda_matches_cpu -- --ignored`。使用独立的 `CARGO_TARGET_DIR` 时，为基准命令传入 `--milc` 指向相应的 release 可执行文件。可选工具的依赖和测试见 [PixPack 说明](tools/pixpack/README.md)。

## 准备改动

1. 缺陷报告提供可公开的最小样本生成办法、系统、命令和实际输出。对潜在安全问题按[安全说明](SECURITY.md)处理。
2. 把改动限制在相关模块。新代码遵循邻近代码风格，避免因格式化修改无关模块。更改依赖时同步更新 `Cargo.lock` 与第三方说明。
3. 修改码流时为新模式分配可区分的标志，保留旧包测试，覆盖未知标志、截断、错误长度和不合法引用。解码端不能依赖重新搜索或编码端机器状态。
4. 为字节档提供完整目录往返检查。建议包含重复文件、Unicode 名称、空文件、附属块、透明区隐藏颜色、16 位或索引 PNG。像素和有损档另按相应契约测试。
5. 性能变更附[复测数据](docs/benchmarks.md)，至少说明输入指纹、线程数、块预算、体积、编解码时间和失败情况。对随机或不相关图片给出回退结果。
6. 提交前检查变更列表，清除生成物、私有数据和本机路径。说明第三方材料来源及使用范围。
