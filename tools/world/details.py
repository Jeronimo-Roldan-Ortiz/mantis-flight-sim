#!/usr/bin/env python3
"""Close-range ground detail from Poly Haven surface scans (CC0).

Each material becomes one tileable RGBA texture: R = luminance relative to the material's mean (0.5 = unchanged),
G/B = normal x/y (OpenGL convention), A = height. The aerial photo supplies the colour; these add the grain underfoot.
"""
import os

import numpy as np
import requests
from PIL import Image

import build as B
import config as C

MATERIALS = {  # name -> Poly Haven texture id
    "grass": "leafy_grass",
    "forest": "forrest_ground_01",
    "rock": "rock_face_03",
    "gravel": "asphalt_02",
    "snow": "snow_02",
}
PX = 1024


def fetch(tid, kind):
    """kind: Diffuse | nor_gl | Displacement"""
    d = os.path.join(C.CACHE, "textures", tid); os.makedirs(d, exist_ok=True)
    s = requests.Session(); s.headers["User-Agent"] = C.UA
    files = s.get(f"https://api.polyhaven.com/files/{tid}", timeout=60).json()
    f = files[kind]["2k"]
    f = f.get("jpg") or f.get("png")
    path = os.path.join(d, os.path.basename(f["url"]))
    if not os.path.exists(path):
        open(path, "wb").write(s.get(f["url"], timeout=300).content)
    return Image.open(path)


def main():
    for name, tid in MATERIALS.items():
        diff = np.asarray(fetch(tid, "Diffuse").convert("RGB").resize((PX, PX), Image.LANCZOS)).astype(np.float32) / 255
        nor = np.asarray(fetch(tid, "nor_gl").convert("RGB").resize((PX, PX), Image.LANCZOS)).astype(np.float32) / 255
        try:
            disp = np.asarray(fetch(tid, "Displacement").convert("L").resize((PX, PX), Image.LANCZOS)).astype(np.float32) / 255
        except Exception:
            disp = diff.mean(axis=2)
        lin = np.where(diff <= 0.04045, diff / 12.92, ((diff + 0.055) / 1.055) ** 2.4)
        lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        # remove the very low frequencies (uneven scan lighting) so that tiling does not show as a pattern from the air
        from scipy import ndimage
        low = ndimage.gaussian_filter(lum, PX / 6, mode="wrap")
        rel = lum / np.maximum(low, 1e-4)
        rel = np.clip(rel * 0.5, 0, 1)
        disp = disp - ndimage.gaussian_filter(disp, PX / 6, mode="wrap") + 0.5
        out = np.dstack([rel, nor[..., 0], nor[..., 1], np.clip(disp, 0, 1)])
        B.write_mtex(os.path.join(C.OUT, f"detail_{name}.mtex"), B.FMT_RGBA8, B.raw_mips((out * 255 + 0.5).astype(np.uint8), min_size=4))
        print(name, tid, "mean colour", lin.reshape(-1, 3).mean(axis=0), "rel std", float((rel * 2).std()))


if __name__ == "__main__":
    main()
