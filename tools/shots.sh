#!/bin/bash
# render a standard set of stills from the native app (headless) and tile them into one contact sheet
#   tools/shots.sh <outdir> [view ...]
set -u
cd "$(dirname "$0")/.."
OUT="$1"; shift
mkdir -p "$OUT"
export MANTIS_RESOURCES=native/Resources MANTIS_STILL=1
B=native/.build/release/MantisSim
SIZE="${SIZE:-1600x900}"
shot() { # name, args...
  local n="$1"; shift
  $B --snapshot "$OUT/$n.png" --size "$SIZE" "$@" 2>&1 | grep -E "error|rror:|failed" | head -5
}
views=("$@"); [ ${#views[@]} -eq 0 ] && views=(ground air valley lake high eiger town low close village)
for v in "${views[@]}"; do case $v in
  ground) shot ground --scenario ground --cam 0 ;;
  air)    shot air --scenario air --cam 1 --pitch 0.25 --yaw 0.5 ;;
  valley) shot valley --at 2500,300,350,276 --cam 0 ;;
  lake)   shot lake --at -9000,2200,500,250 --cam 1 --yaw 2.4 --pitch 0.22 --dist 26 ;;
  high)   shot high --at -2000,6000,2600,215 --cam 0 ;;
  eiger)  shot eiger --at -6300,12800,1300,195 --cam 0 ;;
  sun)    shot sun --at -11500,1200,380,150 --cam 0 ;;
  glacier) shot glacier --at -1500,19500,1100,200 --cam 0 ;;
  pano)   shot pano --at -4000,4000,3800,140 --cam 1 --yaw 0.2 --pitch 0.1 --dist 30 ;;
  interlaken) shot interlaken --at -17500,6600,130,255 --cam 0 ;;
  grindel) shot grindel --at -5000,12800,160,215 --cam 0 ;;
  cliff)  shot cliff --at -7000,16300,700,200 --cam 1 --yaw 0.9 --pitch 0.05 --dist 26 ;;
  far)    shot far --at 20000,-45000,600,330 --cam 0 ;;
  edge)   shot edge --at 120000,-90000,1500,40 --cam 0 ;;
  wengen) shot wengen --at -14500,16500,450,150 --cam 0 ;;
  close)  shot close --scenario air --cam 4 --yaw 0.9 --pitch 0.12 ;;
  village) shot village --at 3200,-250,110,92 --cam 0 ;;
  brienz) shot brienz --at -3500,-400,420,280 --cam 1 --yaw 0.35 --pitch 0.2 --dist 22 ;;
  town)   shot town --at 5200,-200,260,95 --cam 1 --yaw -0.6 --pitch 0.3 --dist 24 ;;
  low)    shot low --at -3000,-300,60,276 --cam 0 ;;
esac; done
tools/world/.venv/bin/python - "$OUT" "${views[@]}" <<'PY'
import sys
from PIL import Image
out, views = sys.argv[1], sys.argv[2:]
ims = [Image.open(f"{out}/{v}.png").convert("RGB") for v in views]
w, h = 800, 450
cols = 2 if len(ims) > 1 else 1
sheet = Image.new("RGB", (w * cols, h * ((len(ims) + cols - 1) // cols)))
for i, im in enumerate(ims):
    sheet.paste(im.resize((w, h), Image.LANCZOS), ((i % cols) * w, (i // cols) * h))
sheet.save(f"{out}/sheet.jpg", quality=88)
PY
