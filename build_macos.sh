#!/bin/sh
# 构建 macOS 通用版（Apple Silicon + Intel）并打包为 MILC.app。
# 需要：Xcode Command Line Tools（xcode-select --install）与 rustup。
set -eu
cd "$(dirname "$0")"

rustup target add aarch64-apple-darwin x86_64-apple-darwin
export MACOSX_DEPLOYMENT_TARGET=11.0
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}"
cargo build --release --locked --bin milc-cli --bin milc-gui --target aarch64-apple-darwin
cargo build --release --locked --bin milc-cli --bin milc-gui --target x86_64-apple-darwin

DIST=dist/macos
APP="$DIST/MILC.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp LICENSE NOTICE THIRD-PARTY.md docs/NATIVE-LICENSES.txt docs/local-quality.md docs/local-rate.md benchmarks/local-rate.json docs/lossy-atlas.md benchmarks/lossy-atlas.json docs/rgb-textures.md benchmarks/rgb-textures.json docs/adaptive-textures.md benchmarks/adaptive-textures.json benchmarks/local_rate.py docs/lossy-adaptive-quality.md "$DIST/"
cp LICENSE NOTICE THIRD-PARTY.md docs/NATIVE-LICENSES.txt "$APP/Contents/Resources/"
cp assets/icon.icns "$APP/Contents/Resources/icon.icns"

lipo -create -output "$APP/Contents/MacOS/milc-gui" \
  "$CARGO_TARGET_DIR/aarch64-apple-darwin/release/milc-gui" "$CARGO_TARGET_DIR/x86_64-apple-darwin/release/milc-gui"
lipo -create -output "$DIST/milc-cli" \
  "$CARGO_TARGET_DIR/aarch64-apple-darwin/release/milc-cli" "$CARGO_TARGET_DIR/x86_64-apple-darwin/release/milc-cli"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>MILC</string>
  <key>CFBundleDisplayName</key><string>MILC 多图无损压缩</string>
  <key>CFBundleIdentifier</key><string>local.milc.app</string>
  <key>CFBundleVersion</key><string>0.1.0</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleExecutable</key><string>milc-gui</string>
  <key>CFBundleIconFile</key><string>icon.icns</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

# 本地临时签名（ad-hoc），否则 Apple Silicon 上无法运行；分发给他人需开发者证书签名与公证。
codesign --force --deep -s - "$APP"
codesign --force -s - "$DIST/milc-cli"
echo "已输出到 $DIST"
