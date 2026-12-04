#!/usr/bin/env python3
"""Real photographed sky: a Poly Haven 'pure sky' HDRI (CC0) becomes
  sky.mtex   the sky dome (ASTC HDR, rotated so the sun sits at the scenery's sun azimuth, sun disc capped)
  env.hdr    image-based lighting environment (sun removed - it is a directional light in the app - ground below the horizon)
  sky.json   measured sun direction / irradiance, sky irradiance, horizon colour ring for the aerial perspective
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import requests

import config as C

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402

HDRI = os.environ.get("MANTIS_SKY", "kloofendal_48d_partly_cloudy_puresky")
RES = os.environ.get("MANTIS_SKY_RES", "8k")
SUN_AZ = float(os.environ.get("MANTIS_SUN_AZ", str(C.SUN_AZ)))
WORK = os.path.join(C.CACHE, "work")


def lum(a):
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def main():
    os.makedirs(os.path.join(C.CACHE, "sky"), exist_ok=True); os.makedirs(WORK, exist_ok=True); os.makedirs(C.OUT, exist_ok=True)
    src = os.path.join(C.CACHE, "sky", f"{HDRI}_{RES}.hdr")
    if not os.path.exists(src):
        sub = "16k%2B" if RES == "16k" else RES
        url = f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/{sub}/{HDRI}_{RES}.hdr"
        print("downloading", url)
        r = requests.get(url, headers={"User-Agent": C.UA}, timeout=600)
        r.raise_for_status()
        open(src, "wb").write(r.content)
    img = cv2.imread(src, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)      # RGB
    H, W = img.shape[:2]
    L = lum(img)
    el = (0.5 - (np.arange(H) + 0.5) / H) * math.pi                                # elevation of each row
    dO = (2 * math.pi / W) * (math.pi / H) * np.cos(el)                            # solid angle per pixel, per row

    # ---- the sun: centroid of the brightest pixels
    peak = L.max()
    ys, xs = np.nonzero(L > peak * 0.3)
    wts = L[ys, xs]
    sy = float((ys * wts).sum() / wts.sum()); sx = float((xs * wts).sum() / wts.sum())
    sun_el = (0.5 - (sy + 0.5) / H) * math.pi
    print(f"sun at column {sx:.0f}, row {sy:.0f}: elevation {math.degrees(sun_el):.2f} deg, peak radiance {peak:.0f}")

    # ---- rotate so the sun sits at the scenery azimuth (u = azimuth / 2pi + 0.5, north in the middle)
    target = (SUN_AZ / 360.0 + 0.5) % 1.0
    shift = int(round(target * W - (sx + 0.5)))
    img = np.roll(img, shift, axis=1); L = np.roll(L, shift, axis=1)
    sx = (sx + shift) % W
    az = ((np.arange(W) + 0.5) / W - 0.5) * 2 * math.pi

    # ---- split sun / sky
    upper = el > 0
    med = float(np.median(L[upper]))
    yy, xx = np.mgrid[0:H, 0:W]
    dx = np.minimum(np.abs(xx - sx), W - np.abs(xx - sx)) * (2 * math.pi / W) * math.cos(sun_el)
    dy = (yy - sy) * (math.pi / H)
    ang = np.hypot(dx, dy)
    cap = med * 12.0
    sun_mask = (ang < math.radians(4.0)) & (L > cap)
    excess = np.where(sun_mask[..., None], img - img * (cap / np.maximum(L, 1e-6))[..., None], 0.0)
    E_sun = (excess * dO[:, None, None]).sum(axis=(0, 1))                          # irradiance on a surface facing the sun
    sky = img - excess                                                             # sun disc clamped to the cap
    sinel = np.maximum(np.sin(el), 0)
    E_sky = (sky * (dO * sinel)[:, None, None]).sum(axis=(0, 1))                   # irradiance on the ground from the sky
    print("E_sun", E_sun, "E_sky", E_sky, "median sky radiance", med, "sun pixels", int(sun_mask.sum()))

    # ---- horizon ring for the haze colour: mean radiance 0.6..6 deg above the horizon, smoothed in azimuth
    rows = np.nonzero((el > math.radians(0.6)) & (el < math.radians(6.0)))[0]
    ring = sky[rows].mean(axis=0)                                                  # (W, 3)
    k = W // 24
    kernel = np.hanning(2 * k + 1); kernel /= kernel.sum()
    ring_s = np.stack([np.convolve(np.concatenate([ring[-k:, c], ring[:, c], ring[:k, c]]), kernel, mode="valid") for c in range(3)], axis=1)
    ring256 = ring_s.reshape(256, W // 256, 3).mean(axis=1)
    zen_rows = np.nonzero(el > math.radians(55))[0]
    zenith = np.median(sky[zen_rows].reshape(-1, 3), axis=0)

    # ---- sky dome texture: below the horizon continue with the horizon colour, slightly darker (only seen at the world's edge)
    dome = sky.copy()
    hrow = H // 2
    fade = np.clip((np.arange(H) - hrow) / (H * 0.04), 0, 1)[:, None, None]
    below = ring_s[None, :, :] * (1.0 - 0.25 * fade)
    dome = np.where((np.arange(H) >= hrow)[:, None, None], below.astype(np.float32), dome)
    # keep the real sun in the dome, but tame it: the bloom pass only needs a few stops above white
    dome_cap = med * 220.0
    Ld = lum(dome)
    dome = dome * np.minimum(1.0, dome_cap / np.maximum(Ld, 1e-6))[..., None]

    import build as B
    mips = []
    lvl = dome.astype(np.float32)
    tmp_hdr = os.path.join(WORK, "sky_mip.hdr"); tmp_astc = os.path.join(WORK, "sky_mip.astc")
    while True:
        cv2.imwrite(tmp_hdr, lvl[..., ::-1])
        subprocess.run([C.ASTCENC, "-ch", tmp_hdr, tmp_astc, "6x6", "-medium", "-silent"], check=True)
        mips.append((lvl.shape[1], lvl.shape[0], open(tmp_astc, "rb").read()[16:]))
        if lvl.shape[0] <= 32:
            break
        lvl = cv2.resize(lvl, (lvl.shape[1] // 2, lvl.shape[0] // 2), interpolation=cv2.INTER_AREA)
    os.remove(tmp_hdr); os.remove(tmp_astc)
    B.write_mtex(os.path.join(C.OUT, "sky.mtex"), B.FMT_ASTC, mips, block=(6, 6), flags=2)

    # ---- lighting environment: sun removed, lit ground below the horizon
    env = sky.copy()
    Le = lum(env)
    env = env * np.minimum(1.0, (med * 6.0) / np.maximum(Le, 1e-6))[..., None]
    albedo = np.array([0.105, 0.125, 0.07], dtype=np.float32)                      # mean of the summer landscape (meadow, forest, rock)
    ground = albedo * (E_sun * math.sin(sun_el) + E_sky) / math.pi
    env = np.where((np.arange(H) >= hrow)[:, None, None], ground[None, None, :], env).astype(np.float32)
    # soften the horizon step a little
    env_small = cv2.resize(env, (2048, 1024), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(C.OUT, "env.hdr"), env_small[..., ::-1])
    preview = np.clip((dome / (1 + dome)) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(WORK, "preview_sky.jpg"), cv2.resize(preview, (2048, 1024), interpolation=cv2.INTER_AREA)[..., ::-1])

    a, e = math.radians(SUN_AZ), sun_el
    meta = {
        "hdri": HDRI, "license": "CC0 (polyhaven.com)",
        "sunDir": [math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)],
        "sunAzimuth": SUN_AZ, "sunElevation": math.degrees(sun_el),
        "sunE": [float(v) for v in E_sun], "skyE": [float(v) for v in E_sky], "groundL": [float(v) for v in ground],
        "zenith": [float(v) for v in zenith], "median": med,
        "horizon": [[float(v) for v in row] for row in ring256],
    }
    json.dump(meta, open(os.path.join(C.OUT, "sky.json"), "w"))
    print("wrote sky.json; sun elevation %.2f (config has %.2f)" % (math.degrees(sun_el), C.SUN_EL))


if __name__ == "__main__":
    main()
