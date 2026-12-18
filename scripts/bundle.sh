#!/bin/sh
# Build the OpenFX plugin and package it as dist/FilmLook.ofx.bundle (macOS layout), then run the
# test host against the packaged binary.
#
# Install for every OpenFX host (DaVinci Resolve, Nuke, Natron...):
#   sudo cp -R dist/FilmLook.ofx.bundle /Library/OFX/Plugins/
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
cargo build --release -p filmlook-ofx
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
bundle=dist/FilmLook.ofx.bundle
rm -rf "$bundle"
mkdir -p "$bundle/Contents/MacOS"
cp target/release/libfilmlook_ofx.dylib "$bundle/Contents/MacOS/FilmLook.ofx"
cat > "$bundle/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>English</string>
  <key>CFBundleExecutable</key><string>FilmLook.ofx</string>
  <key>CFBundleIdentifier</key><string>io.github.filmlook</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>FilmLook</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
</dict>
</plist>
PLIST
# Ad-hoc signature: Apple Silicon refuses to load unsigned code.
codesign --force --sign - "$bundle/Contents/MacOS/FilmLook.ofx"
if [ -d third_party/openfx/include ]; then
  mkdir -p target/testhost
  clang -std=c11 -O1 -Wall -Wno-unused-parameter -I third_party/openfx/include tests/host/testhost.c -o target/testhost/testhost
  target/testhost/testhost "$bundle/Contents/MacOS/FilmLook.ofx"
  tests/check_ffi.sh
fi
echo "built $bundle"
