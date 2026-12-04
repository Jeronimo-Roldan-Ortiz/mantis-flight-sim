#!/bin/bash
# Build the real-world scenery (Bernese Oberland around Meiringen air base) from open geodata.
#   tools/world/build.sh            everything: download (~4 GB into worldcache/) and build (~1.6 GB into native/Resources/world/)
#   tools/world/build.sh build      rebuild from the already downloaded data
# Needs: uv (python env), git + cmake (to build the ASTC encoder), Blender 4.x/5.x on the PATH (tree impostors). ~30-40 min.
set -euo pipefail
cd "$(dirname "$0")"

command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)"; exit 1; }
[ -d .venv ] || uv venv .venv
uv pip install -q --python .venv/bin/python numpy pillow scipy tifffile imagecodecs requests pyproj shapely mapbox-earcut opencv-python-headless OpenEXR
PY=.venv/bin/python

if [ ! -x bin/astcenc ]; then          # ARM's reference ASTC encoder (Apache-2.0); Apple's own encoder cannot do 6x6 blocks
  tmp=$(mktemp -d)
  git clone -q --depth 1 https://github.com/ARM-software/astc-encoder.git "$tmp/src"
  cmake -S "$tmp/src" -B "$tmp/build" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DASTCENC_ISA_NEON=ON -DASTCENC_UNIVERSAL_BUILD=OFF >/dev/null
  make -C "$tmp/build" -j8 >/dev/null
  mkdir -p bin && cp "$tmp/build/Source/astcenc-neon" bin/astcenc
  rm -rf "$tmp"
fi

if [ "${1:-all}" != "build" ]; then
  $PY fetch.py                         # elevation, orthophotos, vegetation heights, Sentinel-2
  $PY osm.py                           # building footprints
fi
$PY build.py dem light veg ortho waves runway meta
$PY sky.py                             # photographed sky (Poly Haven HDRI)
$PY details.py                         # ground detail scans
$PY trees.py                           # tree impostor atlases (runs Blender)
$PY buildings.py
echo "world built: $(du -sh ../../native/Resources/world | cut -f1)"
