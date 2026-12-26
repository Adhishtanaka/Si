#!/bin/bash
# Builds dist/Dexter.app with the models inside. Run ./setup.sh first.
# DEX_SIGN="Apple Development: ..." signs with your certificate, so that macOS keeps the
# permissions after a new build. Without it, macOS asks again each time.
set -euo pipefail
cd "$(dirname "$0")"
kws=sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
tts=sherpa-onnx-pocket-tts-int8-2026-01-26
for file in "$kws/.done" "$tts/.done" silero_vad.onnx bill_boerst.wav; do
  [ -e "models/$file" ] || { echo "models/$file is missing. Run ./setup.sh first." >&2; exit 1; }
done

cargo build --release
app=dist/Dexter.app
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/models"
strip -x -o "$app/Contents/MacOS/dexter" target/release/dexter
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
sed "s/VERSION/$version/" app/Info.plist > "$app/Contents/Info.plist"
cp app/Dexter.icns LICENSE README.md "$app/Contents/Resources/"
for part in "$kws" "$tts" silero_vad.onnx bill_boerst.wav; do
  cp -cR "models/$part" "$app/Contents/Resources/models/" # -c: takes no extra disk space
done
# Hardened: no other program can put its code into Dexter and use its permissions.
codesign --force --options runtime --entitlements app/Dexter.entitlements --sign "${DEX_SIGN:--}" "$app"
codesign --verify --strict "$app"
echo "Ready: $app. Drag it to Applications."
