#!/usr/bin/env python3
"""Bake tree impostor atlases: runs Blender on the Poly Haven tree models (CC0), then packs the rendered views.

  tree_<id>_c.mtex   colour x occlusion + alpha   (8 azimuths x 4 elevations, sRGB ASTC)
  tree_<id>_n.mtex   tree-space normals
  trees.json         per atlas: kind, model height, frame size in metres, mean colour
"""
import json
import os
import subprocess
import sys

import numpy as np
import OpenEXR
from PIL import Image

import build as B
import config as C

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402

PX = int(os.environ.get("MANTIS_TREE_PX", "512"))
TREES = [  # id, kind, model directory, blend file, object
    ("fir_a", "conifer", "fir_tree_01", "fir_tree_01_1k.blend", "fir_tree_01_a_LOD0"),
    ("fir_b", "conifer", "fir_tree_01", "fir_tree_01_1k.blend", "fir_tree_01_b_LOD0"),
    ("fir_c", "conifer", "fir_tree_01", "fir_tree_01_1k.blend", "fir_tree_01_c_LOD0"),
    ("leaf_a", "broadleaf", "tree_small_02", "tree_small_02_1k.blend", "tree_small_02_LOD0"),
]
BLENDER = os.environ.get("BLENDER", "blender")


def fetch_model(mdir, blend):
    """download a Poly Haven model's .blend (1k) and the textures it references, unless already cached"""
    d = os.path.join(C.CACHE, "models", mdir)
    if os.path.exists(os.path.join(d, blend)):
        return
    import requests
    s = requests.Session(); s.headers["User-Agent"] = C.UA
    f = s.get(f"https://api.polyhaven.com/files/{mdir}", timeout=60).json()["blend"]["1k"]["blend"]
    items = [(blend, f["url"])] + [(rel, inc["url"]) for rel, inc in f.get("include", {}).items()]
    for rel, url in items:
        path = os.path.normpath(os.path.join(d, rel))
        if not path.startswith(os.path.normpath(d) + os.sep):
            raise ValueError(f"unexpected path in Poly Haven listing: {rel}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        r = s.get(url, timeout=600); r.raise_for_status()
        open(path, "wb").write(r.content)
    print(f"downloaded {mdir} ({len(items)} files)")


def fill(rgb, a):
    """extend colours into the transparent surroundings so filtering never pulls in black"""
    out = rgb.copy()
    w = a.copy()
    for k in (3, 7, 15, 31, 63):
        bw = cv2.GaussianBlur(w, (0, 0), k); bc = cv2.GaussianBlur(out * w[..., None], (0, 0), k)
        est = bc / np.maximum(bw[..., None], 1e-5)
        m = (w < 0.5)[..., None]
        out = np.where(m & (bw[..., None] > 1e-4), est, out)
        w = np.maximum(w, (bw > 1e-4).astype(np.float32))
    return out


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def pack(tid, kind, src):
    info = json.load(open(os.path.join(src, "info.json")))
    az, els, px = info["az"], info["els"], info["px"]
    col = np.zeros((len(els) * px, az * px, 3), np.float32); alpha = np.zeros((len(els) * px, az * px), np.float32)
    nrm = np.zeros((len(els) * px, az * px, 3), np.float32)
    for ei in range(len(els)):
        for ai in range(az):
            f = OpenEXR.File(os.path.join(src, f"v_{ei}_{ai}.exr"))
            ch = f.parts[0].channels
            comb = next(v.pixels for k, v in ch.items() if k.endswith("Combined")).astype(np.float32)
            n = np.dstack([next(v.pixels for k, v in ch.items() if k.endswith("Normal." + c)) for c in "XYZ"]).astype(np.float32)
            a = np.clip(comb[..., 3], 0, 1)
            rgb = comb[..., :3] / np.maximum(a[..., None], 1e-4)            # un-premultiply
            ln = np.linalg.norm(n, axis=2, keepdims=True)
            n = np.where(ln > 1e-4, n / np.maximum(ln, 1e-6), 0)
            # Blender (X, Y, Z up) -> engine tree space (x, y up, z = -Y)
            n = np.dstack([n[..., 0], n[..., 2], -n[..., 1]])
            ys, xs = ei * px, ai * px
            col[ys:ys + px, xs:xs + px] = fill(rgb, a); alpha[ys:ys + px, xs:xs + px] = a
            nrm[ys:ys + px, xs:xs + px] = fill(n, a)
    wsum = alpha.sum()
    avg = (col * alpha[..., None]).sum(axis=(0, 1)) / wsum
    ln = np.linalg.norm(nrm, axis=2, keepdims=True)
    nrm = np.where(ln > 1e-4, nrm / np.maximum(ln, 1e-6), np.array([0, 1, 0], np.float32))

    # colour atlas mips with alpha coverage preserved (so distant trees do not thin out)
    cov0 = float((alpha > 0.5).mean())
    c8 = (srgb(col) * 255 + 0.5).astype(np.uint8)
    mips = []
    tmp = os.path.join(B.WORK, f"tree_{tid}")
    cimg = Image.fromarray(c8, "RGB"); a_f = alpha.copy()
    level = 0
    while True:
        if level > 0:
            lo, hi = 0.2, 8.0
            for _ in range(14):                                    # scale alpha until the 0.5 cut covers as much as in level 0
                mid = (lo + hi) / 2
                if (a_f * mid > 0.5).mean() < cov0:
                    lo = mid
                else:
                    hi = mid
            a_use = np.clip(a_f * hi, 0, 1)
        else:
            a_use = a_f
        Image.merge("RGBA", cimg.split() + (Image.fromarray((a_use * 255 + 0.5).astype(np.uint8), "L"),)).save(tmp + ".tga")
        subprocess.run([C.ASTCENC, "-cs", tmp + ".tga", tmp + ".astc", "6x6", "-medium", "-silent"], check=True)
        mips.append((cimg.width, cimg.height, open(tmp + ".astc", "rb").read()[16:]))
        if cimg.height <= 64:
            break
        cimg = cimg.reduce(2)
        a_f = a_f.reshape(a_f.shape[0] // 2, 2, a_f.shape[1] // 2, 2).mean(axis=(1, 3))
        level += 1
    os.remove(tmp + ".tga"); os.remove(tmp + ".astc")
    B.write_mtex(os.path.join(C.OUT, f"tree_{tid}_c.mtex"), B.FMT_ASTC, mips, block=(6, 6), flags=1)
    n8 = Image.fromarray(((nrm * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8), "RGB")
    B.write_mtex(os.path.join(C.OUT, f"tree_{tid}_n.mtex"), B.FMT_ASTC, B.astc_mips(n8, (6, 6), False, "-medium", min_size=64), block=(6, 6))
    prev = Image.merge("RGBA", Image.fromarray(c8, "RGB").split() + (Image.fromarray((alpha * 255).astype(np.uint8), "L"),))
    bg = Image.new("RGBA", prev.size, (90, 110, 140, 255)); bg.alpha_composite(prev)
    bg.convert("RGB").resize((prev.width // 2, prev.height // 2), Image.LANCZOS).save(os.path.join(B.WORK, f"preview_tree_{tid}.jpg"), quality=88)
    return {"id": tid, "kind": kind, "height": info["height"], "diameter": info["diameter"], "centerY": info["centerY"],
            "az": az, "els": els, "avg": [float(v) for v in avg], "coverage": cov0}


def main():
    os.makedirs(B.WORK, exist_ok=True)
    only = sys.argv[1:]
    out = []
    for tid, kind, mdir, blend, obj in TREES:
        src = os.path.join(C.CACHE, "trees", tid)
        if not os.path.exists(os.path.join(src, "info.json")):
            fetch_model(mdir, blend)
            subprocess.run([BLENDER, "-b", os.path.join(C.CACHE, "models", mdir, blend), "-P", os.path.join(os.path.dirname(__file__), "bake_trees.py"),
                            "--", obj, src, str(PX)], check=True, stdout=subprocess.DEVNULL)
        if only and tid not in only:
            continue
        out.append(pack(tid, kind, src))
        print(out[-1])
    if not only:
        json.dump(out, open(os.path.join(C.OUT, "trees.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
