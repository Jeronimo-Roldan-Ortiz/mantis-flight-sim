#!/bin/bash
# Build MANTIS.app (native macOS, SceneKit/Metal, GameController/DualSense).
#   ./build_app.sh            build + bundle
#   ./build_app.sh --icon     also re-render the app icon from the sim
set -euo pipefail
cd "$(dirname "$0")"

swift build -c release
APP=build/MANTIS.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/MantisSim "$APP/Contents/MacOS/MantisSim"
cp Resources/mantis.bin Resources/mantis.json Resources/livery_meta.json Resources/livery_*.jpg Resources/livery_*.png "$APP/Contents/Resources/"
# real-world scenery (built by tools/world/build.sh); cloned, so it takes no extra space on APFS
[ -f Resources/world/world.json ] || { echo "scenery missing: run tools/world/build.sh first"; exit 1; }
cp -cR Resources/world "$APP/Contents/Resources/world"

if [[ "${1:-}" == "--icon" || ! -f Resources/AppIcon.icns ]]; then
  T=$(mktemp -d)
  MANTIS_RESOURCES="$PWD/Resources" MANTIS_STILL=1 .build/release/MantisSim --snapshot "$T/icon.png" --scenario air --cam 1 --yaw 0.85 --pitch 0.38 --dist 13 --seconds 1 --size 1024x1024 >/dev/null
  mkdir -p "$T/AppIcon.iconset"
  for s in 16 32 128 256 512; do
    sips -z $s $s "$T/icon.png" --out "$T/AppIcon.iconset/icon_${s}x${s}.png" >/dev/null
    sips -z $((s*2)) $((s*2)) "$T/icon.png" --out "$T/AppIcon.iconset/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns "$T/AppIcon.iconset" -o Resources/AppIcon.icns
  rm -rf "$T"
fi
cp Resources/AppIcon.icns "$APP/Contents/Resources/"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>MANTIS</string>
  <key>CFBundleDisplayName</key><string>MANTIS</string>
  <key>CFBundleIdentifier</key><string>com.jero.mantis-sim</string>
  <key>CFBundleExecutable</key><string>MantisSim</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <!-- a games category turns on macOS Game Mode in full screen: CPU/GPU priority + lower Bluetooth latency for the controller -->
  <key>LSApplicationCategoryType</key><string>public.app-category.simulation-games</string>
  <key>GCSupportsControllerUserInteraction</key><true/>
  <key>GCSupportedGameControllers</key><array>
    <dict><key>ProfileName</key><string>ExtendedGamepad</string></dict>
    <dict><key>ProfileName</key><string>DualSense</string></dict>
  </array>
</dict></plist>
PLIST

codesign --force --deep -s - "$APP" >/dev/null
echo "built $(pwd)/$APP"
