#!/usr/bin/env python3
"""Turn the downloaded geodata (fetch.py) into the assets the native app loads from native/Resources/world/.

usage: build.py [dem] [light] [veg] [ortho] [meta]      (no arguments = everything, in that order)

  dem    height grids hC/hD/hE (uint16 decimetres, 4097^2 nodes), normal maps nB/nC/nD/nE, lake masks
  light  baked terrain sun shadow + sky visibility for the fixed sun (lightC / lightD)
  veg    vegetation height maps (vegB 2 m, vegC 5 m)
  ortho  orthophoto levels oA..oE (ASTC, lake mask in alpha)
  meta   world.json
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

import config as C
import fetch as F

Image.MAX_IMAGE_PIXELS = None
T0 = time.time()
WORK = os.path.join(C.CACHE, "work")


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------
# geometry of the mesh / height levels (independent of the orthophoto extents; each level nests exactly in the next)

HC_MIN_E, HC_MAX_N, HC_SIZE = C.level_extent("C")          # 10 m nodes, 4097^2
HD_SIZE = 163840.0                                          # 40 m nodes
HD_MIN_E, HD_MAX_N = HC_MIN_E - 12 * 5120.0, HC_MAX_N + 12 * 5120.0
HE_SIZE = 524288.0                                          # 128 m nodes
HE_MIN_E, HE_MAX_N = HD_MIN_E - 11 * 16384.0, HD_MAX_N + 11 * 16384.0
NB_MIN_E, NB_MAX_N, NB_SIZE = C.level_extent("B")          # 2 m normal map over orthophoto level B


def ortho_extent(name):
    if name == "E":
        return (HE_MIN_E, HE_MAX_N, HE_SIZE)
    return C.level_extent(name)


# ---------------------------------------------------------------------------------------------------------------
# texture container: 'MTEX' | fmt | w | h | mips | blockW | blockH | flags(1 = sRGB, 2 = HDR) | per mip: w h bytes data
FMT_ASTC, FMT_RG8, FMT_R8, FMT_RGBA8, FMT_R16 = 1, 2, 3, 4, 5


def write_mtex(path, fmt, mips, block=(0, 0), flags=0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(b"MTEX" + struct.pack("<7I", fmt, mips[0][0], mips[0][1], len(mips), block[0], block[1], flags))
        for w, h, data in mips:
            f.write(struct.pack("<3I", w, h, len(data)))
            f.write(data)
    os.replace(path + ".tmp", path)
    log("wrote", os.path.basename(path), f"{os.path.getsize(path) / 1e6:.1f} MB")


def astc_mips(img, block, srgb, quality="-fast", normal=False, min_size=32, alpha=None):
    """encode a PIL image and its mip chain with astcenc; returns [(w, h, bytes)].
    `alpha` is an optional separate 'L' image: colour and alpha are box-filtered independently (PIL would premultiply an RGBA image
    and black out everything with alpha 0)."""
    mips = []
    tmp = tempfile.mkdtemp(dir=WORK)
    level = 0
    while True:
        src = os.path.join(tmp, f"m{level}.{'tga' if alpha is not None else 'bmp'}")
        dst = os.path.join(tmp, f"m{level}.astc")
        if alpha is not None:
            Image.merge("RGBA", img.split() + (alpha,)).save(src)
        else:
            img.save(src)
        cmd = [C.ASTCENC, "-cs" if srgb else "-cl", src, dst, f"{block[0]}x{block[1]}", quality, "-silent"]
        if normal:
            cmd.append("-normal")
        subprocess.run(cmd, check=True)
        data = open(dst, "rb").read()[16:]
        mips.append((img.width, img.height, data))
        os.remove(src); os.remove(dst)
        if min(img.width, img.height) <= min_size:
            break
        img = img.reduce(2)
        if alpha is not None:
            alpha = alpha.reduce(2)
        level += 1
    os.rmdir(tmp)
    return mips


def raw_mips(arr, min_size=16):
    """uint8 array (h, w) or (h, w, c) -> box-filtered mip chain"""
    mips = []
    a = arr
    while True:
        mips.append((a.shape[1], a.shape[0], np.ascontiguousarray(a).tobytes()))
        if min(a.shape[0], a.shape[1]) <= min_size:
            break
        h2, w2 = a.shape[0] // 2, a.shape[1] // 2
        b = a[:h2 * 2, :w2 * 2].astype(np.uint16)
        a = ((b[0::2, 0::2] + b[1::2, 0::2] + b[0::2, 1::2] + b[1::2, 1::2] + 2) // 4).astype(np.uint8)
    return mips


# ---------------------------------------------------------------------------------------------------------------
# sampling helpers

def bilinear(a, fx, fy):
    """a[row, col] sampled at float col fx / row fy (arrays of the same shape); clamps at the border"""
    h, w = a.shape[:2]
    fx = np.clip(fx, 0, w - 1.001); fy = np.clip(fy, 0, h - 1.001)
    x0 = fx.astype(np.int32); y0 = fy.astype(np.int32)
    tx = (fx - x0).astype(np.float32); ty = (fy - y0).astype(np.float32)
    if a.ndim == 3:
        tx = tx[..., None]; ty = ty[..., None]
    v = a[y0, x0] * (1 - tx) * (1 - ty) + a[y0, x0 + 1] * tx * (1 - ty) + a[y0 + 1, x0] * (1 - tx) * ty + a[y0 + 1, x0 + 1] * tx * ty
    return v


def grid_sample(a, a_min_e, a_max_n, a_res, min_e, max_n, res, w, h, node=True, chunk=512):
    """resample raster `a` (pixel centres at a_min_e + (i + .5) * a_res) onto a new grid; node=True: samples at min_e + i * res"""
    out = np.empty((h, w) + a.shape[2:], dtype=np.float32)
    off = 0.0 if node else 0.5
    fx = ((min_e + (np.arange(w) + off) * res) - a_min_e) / a_res - 0.5
    for r0 in range(0, h, chunk):
        r1 = min(h, r0 + chunk)
        fy = (a_max_n - (max_n - (np.arange(r0, r1) + off) * res)) / a_res - 0.5
        FX, FY = np.meshgrid(fx, fy)
        out[r0:r1] = bilinear(a, FX, FY)
    return out


def resize_f(a, w, h, method=Image.BICUBIC):
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((w, h), method))


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------------------------------------
# DEM sources

def alti_mosaic4():
    """swissALTI3D 2 m tiles -> 4 m mosaic (2x2 mean) + fraction of exactly-flat (hydro-flattened lake) cells"""
    import tifffile
    cache = os.path.join(WORK, "alti4.npz")
    tiles = F.alti_tiles()
    e0 = min(e for e, _ in tiles); e1 = max(e for e, _ in tiles) + 1
    n0 = min(n for _, n in tiles); n1 = max(n for _, n in tiles) + 1
    if os.path.exists(cache):
        d = np.load(cache)
        return d["h"], d["flat"], e0 * 1000.0, n1 * 1000.0
    W, H = (e1 - e0) * 250, (n1 - n0) * 250
    M = np.full((H, W), np.nan, dtype=np.float32)
    FL = np.zeros((H, W), dtype=np.uint8)
    missing = 0
    for k, (e, n) in enumerate(tiles):
        p = os.path.join(C.CACHE, "alti", f"{e}-{n}.tif")
        if not os.path.exists(p):
            missing += 1
            continue
        t = tifffile.imread(p).astype(np.float32)
        if t.shape != (500, 500):
            t = resize_f(t, 500, 500, Image.BILINEAR)
        bad = ~np.isfinite(t) | (t < -100) | (t > 9000)
        if bad.any():
            t[bad] = np.nan
        # exactly flat 3x3 neighbourhoods = lake surface
        dx = np.abs(np.diff(t, axis=1)) < 1e-4; dy = np.abs(np.diff(t, axis=0)) < 1e-4
        fl = np.ones((500, 500), dtype=bool)
        fl[:, 1:] &= dx; fl[:, :-1] &= dx; fl[1:, :] &= dy; fl[:-1, :] &= dy
        r = (n1 - 1 - n) * 250; c = (e - e0) * 250
        M[r:r + 250, c:c + 250] = t.reshape(250, 2, 250, 2).mean(axis=(1, 3))
        FL[r:r + 250, c:c + 250] = (fl.reshape(250, 2, 250, 2).mean(axis=(1, 3)) * 255).astype(np.uint8)
        if k % 400 == 0:
            log(f"alti tile {k}/{len(tiles)}")
    log(f"alti mosaic {W}x{H}, missing tiles {missing}, nan {np.isnan(M).mean() * 100:.2f}%")
    np.savez(cache, h=M, flat=FL)
    return M, FL, e0 * 1000.0, n1 * 1000.0


def alti_mosaic2(min_e, max_n, size):
    """full-resolution 2 m mosaic over a square extent (used for the level B normal map)"""
    import tifffile
    px = int(round(size / 2))
    M = np.full((px, px), np.nan, dtype=np.float32)
    for e in range(int(math.floor(min_e / 1000)), int(math.ceil((min_e + size) / 1000))):
        for n in range(int(math.floor((max_n - size) / 1000)), int(math.ceil(max_n / 1000))):
            p = os.path.join(C.CACHE, "alti", f"{e}-{n}.tif")
            if not os.path.exists(p):
                continue
            t = tifffile.imread(p).astype(np.float32)
            c0 = int(round((e * 1000 - min_e) / 2)); r0 = int(round((max_n - (n + 1) * 1000) / 2))
            cs0, rs0 = max(0, -c0), max(0, -r0)
            cs1, rs1 = min(500, px - c0), min(500, px - r0)
            if cs1 > cs0 and rs1 > rs0:
                M[r0 + rs0:r0 + rs1, c0 + cs0:c0 + cs1] = t[rs0:rs1, cs0:cs1]
    return M


def glo_sample(res_dir, E, N):
    """sample Copernicus DEM tiles at LV95 points (arrays E, N of the same shape) -> heights (nan where no tile, i.e. sea)"""
    import tifffile
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    lon, lat = tr.transform(E.astype(np.float64), N.astype(np.float64))
    out = np.full(E.shape, np.nan, dtype=np.float32)
    arc = 10 if res_dir == "glo30" else 30
    for la in range(int(math.floor(lat.min())), int(math.floor(lat.max())) + 1):
        for lo in range(int(math.floor(lon.min())), int(math.floor(lon.max())) + 1):
            name = f"Copernicus_DSM_COG_{arc}_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
            p = os.path.join(C.CACHE, res_dir, name + ".tif")
            # half-pixel overlap so that points between tiles still interpolate
            sel = (lat >= la - 0.001) & (lat < la + 1.001) & (lon >= lo - 0.001) & (lon < lo + 1.001) & np.isnan(out)
            if not sel.any():
                continue
            if not os.path.exists(p):
                continue
            with tifffile.TiffFile(p) as tf:
                pg = tf.pages[0]
                a = pg.asarray().astype(np.float32)
                tie = pg.tags["ModelTiepointTag"].value; sc = pg.tags["ModelPixelScaleTag"].value
            fx = (lon[sel] - tie[3]) / sc[0] - 0.5
            fy = (tie[4] - lat[sel]) / sc[1] - 0.5
            out[sel] = bilinear(a, fx, fy)
    return out


def glo_grid(res_dir, min_e, max_n, res, n, node=True, chunk=256):
    off = 0.0 if node else 0.5
    out = np.empty((n, n), dtype=np.float32)
    es = min_e + (np.arange(n) + off) * res
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        ns = max_n - (np.arange(r0, r1) + off) * res
        EE, NN = np.meshgrid(es, ns)
        out[r0:r1] = glo_sample(res_dir, EE, NN)
    return out


def normals_from_nodes(g, cell):
    """node grid (n+1)^2 -> normal map n^2 at cell centres; returns uint8 (h, w, 2): x (east) and z (south) components"""
    dx = ((g[:-1, 1:] + g[1:, 1:]) - (g[:-1, :-1] + g[1:, :-1])) / (2 * cell)
    dz = ((g[1:, :-1] + g[1:, 1:]) - (g[:-1, :-1] + g[:-1, 1:])) / (2 * cell)
    return encode_normal(dx, dz)


def encode_normal(dx, dz):
    inv = 1.0 / np.sqrt(dx * dx + dz * dz + 1.0)
    out = np.empty(dx.shape + (2,), dtype=np.uint8)
    out[..., 0] = np.clip((-dx * inv) * 127.5 + 127.5, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip((-dz * inv) * 127.5 + 127.5, 0, 255).astype(np.uint8)
    return out


def write_normal(name, n2):
    img = Image.fromarray(np.dstack([n2[..., 0], n2[..., 1], np.zeros_like(n2[..., 0])]), "RGB")
    write_mtex(os.path.join(C.OUT, name + ".mtex"), FMT_ASTC, astc_mips(img, (5, 5), False, "-fast", normal=True), block=(5, 5))


def flatten_runway(g, min_e, max_n, cell):
    """make the runway strip an exact plane (least squares along the centreline) so wheels, mesh and decal agree"""
    (e1, n1), (e2, n2) = C.RW_E, C.RW_W
    L = math.hypot(e2 - e1, n2 - n1); ux, uy = (e2 - e1) / L, (n2 - n1) / L
    pad = 260.0
    c0 = int((min(e1, e2) - pad - min_e) / cell); c1 = int((max(e1, e2) + pad - min_e) / cell) + 2
    r0 = int((max_n - max(n1, n2) - pad) / cell); r1 = int((max_n - min(n1, n2) + pad) / cell) + 2
    sub = g[r0:r1, c0:c1]
    EE, NN = np.meshgrid(min_e + np.arange(c0, c1) * cell, max_n - np.arange(r0, r1) * cell)
    s = (EE - e1) * ux + (NN - n1) * uy                  # along
    d = (EE - e1) * -uy + (NN - n1) * ux                 # across
    on = (s > 0) & (s < L) & (np.abs(d) < C.RW_WIDTH * 0.4)
    A = np.stack([s[on], np.ones(on.sum())], axis=1)
    k, b = np.linalg.lstsq(A, sub[on].astype(np.float64), rcond=None)[0]
    plane = k * s + b
    edge = np.maximum(np.maximum(-s, s - L) - 60.0, np.abs(d) - (C.RW_WIDTH / 2 + 14.0))
    w = 1 - smoothstep(0.0, 45.0, edge)
    g[r0:r1, c0:c1] = sub * (1 - w) + plane * w
    return float(b), float(k * L + b)


def build_dem():
    os.makedirs(WORK, exist_ok=True)
    M4, FL4, m_min_e, m_max_n = alti_mosaic4()
    Hm, Wm = M4.shape

    # ---- level E node grid (128 m) and level D node grid (20 m) from Copernicus
    gE_path, gD_path = os.path.join(WORK, "gE.npy"), os.path.join(WORK, "gD20.npy")
    if os.path.exists(gE_path):
        gE = np.load(gE_path)
    else:
        gE = glo_grid("glo90", HE_MIN_E, HE_MAX_N, 128.0, 4097)
        gE = np.where(np.isnan(gE), 0.0, gE).astype(np.float32)
        np.save(gE_path, gE)
    log("gE", gE.min(), gE.max())
    if os.path.exists(gD_path):
        gD = np.load(gD_path)
    else:
        gD = glo_grid("glo30", HD_MIN_E, HD_MAX_N, 20.0, 8193)
        gD = np.where(np.isnan(gD), 0.0, gD).astype(np.float32)
        np.save(gD_path, gD)
    log("gD20", gD.min(), gD.max())

    # lake / sea mask from exact flatness of the Copernicus grids (hydro-flattened water bodies)
    def flat_mask(g, tol):
        dx = np.abs(np.diff(g, axis=1)) < tol; dy = np.abs(np.diff(g, axis=0)) < tol
        fl = np.ones(g.shape, dtype=bool)
        fl[:, 1:] &= dx; fl[:, :-1] &= dx; fl[1:, :] &= dy; fl[:-1, :] &= dy
        return fl

    from scipy import ndimage

    def clean(mask, min_cells):
        lab, n = ndimage.label(mask)
        if n == 0:
            return mask
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_cells; keep[0] = False
        return keep[lab]

    # ---- level C node grid at 5 m from swissALTI3D, feathered into Copernicus along the border
    gC = grid_sample(M4, m_min_e, m_max_n, 4.0, HC_MIN_E, HC_MAX_N, 5.0, 8193, 8193)
    gD_at_C = grid_sample(gD, HD_MIN_E - 10.0, HD_MAX_N + 10.0, 20.0, HC_MIN_E, HC_MAX_N, 5.0, 8193, 8193)
    idx = np.arange(8193) * 5.0
    edge = np.minimum(idx, HC_SIZE - idx)
    wE = smoothstep(40.0, 700.0, edge)
    w = np.minimum(wE[:, None], wE[None, :]).astype(np.float32)
    nanC = np.isnan(gC)
    gC = np.where(nanC, gD_at_C, gC * w + gD_at_C * (1 - w)).astype(np.float32)
    log("gC5", gC.min(), gC.max(), "nan filled", nanC.mean())
    rw = flatten_runway(gC, HC_MIN_E, HC_MAX_N, 5.0)
    log("runway elevations east/west", rw)
    json.dump({"rwElevE": rw[0], "rwElevW": rw[1]}, open(os.path.join(WORK, "runway.json"), "w"))
    del gD_at_C

    # inset C into the D grid (C nodes at 20 m = every 4th of the 5 m grid), then feather D into E
    ci = int(round((HC_MIN_E - HD_MIN_E) / 20.0)); ri = int(round((HD_MAX_N - HC_MAX_N) / 20.0))
    gD[ri:ri + 2049, ci:ci + 2049] = gC[::4, ::4]
    gE_at_D = grid_sample(gE, HE_MIN_E - 64.0, HE_MAX_N + 64.0, 128.0, HD_MIN_E, HD_MAX_N, 20.0, 8193, 8193)
    idx = np.arange(8193) * 20.0
    edge = np.minimum(idx, HD_SIZE - idx)
    wE = smoothstep(200.0, 4000.0, edge)
    w = np.minimum(wE[:, None], wE[None, :]).astype(np.float32)
    gD = (gD * w + gE_at_D * (1 - w)).astype(np.float32)
    del gE_at_D
    # inset D into E (every 6.4th node -> resample)
    ei = (HD_MIN_E - HE_MIN_E) / 128.0; ej = (HE_MAX_N - HD_MAX_N) / 128.0
    nE = int(round(HD_SIZE / 128.0)) + 1
    sub = grid_sample(gD, HD_MIN_E - 10.0, HD_MAX_N + 10.0, 20.0, HD_MIN_E, HD_MAX_N, 128.0, nE, nE)
    gE[int(round(ej)):int(round(ej)) + nE, int(round(ei)):int(round(ei)) + nE] = sub

    # ---- heights: uint16 decimetres
    def write_h(name, g):
        a = np.clip(np.round(g * 10.0), 0, 65535).astype("<u2")
        a.tofile(os.path.join(C.OUT, name + ".r16"))
        log("wrote", name, a.shape, f"{g.min():.1f}..{g.max():.1f} m")
    os.makedirs(C.OUT, exist_ok=True)
    hC = gC[::2, ::2]; hD = gD[::2, ::2]
    write_h("hC", hC); write_h("hD", hD); write_h("hE", gE)
    np.save(os.path.join(WORK, "hC.npy"), hC); np.save(os.path.join(WORK, "hD.npy"), hD); np.save(os.path.join(WORK, "hE.npy"), gE)

    # ---- normal maps
    write_normal("nC", normals_from_nodes(gC, 5.0))
    write_normal("nD", normals_from_nodes(gD, 20.0))
    write_normal("nE", normals_from_nodes(gE, 128.0))
    M2 = alti_mosaic2(NB_MIN_E, NB_MAX_N, NB_SIZE)
    if np.isnan(M2).any():
        fill = grid_sample(gC, HC_MIN_E - 2.5, HC_MAX_N + 2.5, 5.0, NB_MIN_E, NB_MAX_N, 2.0, M2.shape[1], M2.shape[0], node=False)
        M2 = np.where(np.isnan(M2), fill, M2)
    dx = np.gradient(M2, 2.0, axis=1); dz = np.gradient(M2, 2.0, axis=0)
    write_normal("nB", encode_normal(dx, dz))
    del M2, dx, dz

    # ---- water masks (kept as float 0..1 rasters for the orthophoto alpha and the app)
    wC = clean(FL4 > 200, 600)                                        # > ~1 ha at 4 m
    wC = ndimage.binary_closing(wC, iterations=2)
    np.save(os.path.join(WORK, "waterC4.npy"), wC)
    json.dump({"min_e": m_min_e, "max_n": m_max_n, "res": 4.0, "w": Wm, "h": Hm}, open(os.path.join(WORK, "waterC4.json"), "w"))
    wD = clean(flat_mask(np.load(gD_path), 1e-3), 400)
    np.save(os.path.join(WORK, "waterD20.npy"), wD)
    wEm = clean(flat_mask(np.load(gE_path), 1e-3), 60)
    np.save(os.path.join(WORK, "waterE128.npy"), wEm)
    log("water fractions C/D/E", wC.mean(), wD.mean(), wEm.mean())


# ---------------------------------------------------------------------------------------------------------------
# light bake: soft sun shadow + sky visibility on a height grid

def sun_dir():
    az, el = math.radians(C_SUN_AZ), math.radians(C_SUN_EL)
    return (math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el))      # sim frame: x east, y up, z south


C_SUN_AZ = float(os.environ.get("MANTIS_SUN_AZ", str(C.SUN_AZ)))     # degrees clockwise from north
C_SUN_EL = float(os.environ.get("MANTIS_SUN_EL", str(C.SUN_EL)))     # degrees above the horizon


def shifted(h, dc, dr):
    """h sampled at (row + dr, col + dc) with bilinear filtering and edge clamping"""
    H, W = h.shape
    ic, ir = math.floor(dc), math.floor(dr)
    tc, tr = dc - ic, dr - ir

    def sh(a, r, c):
        rr = np.clip(np.arange(H) + r, 0, H - 1); cc = np.clip(np.arange(W) + c, 0, W - 1)
        return a[rr][:, cc]
    return (sh(h, ir, ic) * (1 - tc) * (1 - tr) + sh(h, ir, ic + 1) * tc * (1 - tr) + sh(h, ir + 1, ic) * (1 - tc) * tr + sh(h, ir + 1, ic + 1) * tc * tr)


def bake_light(h, cell, max_dist):
    """h: float32 (n, n) heights at texel centres. returns (shadow 0..1, skyvis 0..1)"""
    sx, sy, sz = sun_dir()
    hl = math.hypot(sx, sz); tan_el = sy / hl
    ux, uz = sx / hl, sz / hl
    # soft shadow: largest angular excess of the terrain above the sun ray; penumbra a few degrees wide for a soft edge
    excess = np.full(h.shape, -1.0, dtype=np.float32)
    d = cell
    while d < max_dist:
        occl = shifted(h, ux * d / cell, uz * d / cell)
        excess = np.maximum(excess, (occl - h) / d - tan_el)
        d *= 1.06
        d += cell * 0.5
    shadow = 1 - smoothstep(-0.035, 0.012, excess)
    # sky visibility: mean of cos^2 of the horizon angle over 12 azimuths
    vis = np.zeros(h.shape, dtype=np.float32)
    naz = 12
    for a in range(naz):
        ang = 2 * math.pi * a / naz
        ax, az = math.sin(ang), -math.cos(ang)
        hor = np.zeros(h.shape, dtype=np.float32)
        d = cell * 1.5
        while d < max_dist * 0.35:
            occl = shifted(h, ax * d / cell, az * d / cell)
            hor = np.maximum(hor, (occl - h) / d)
            d *= 1.45
        vis += 1.0 / (1.0 + hor * hor)          # cos^2 of the horizon elevation
    vis /= naz
    return shadow.astype(np.float32), vis


def build_light():
    hC = np.load(os.path.join(WORK, "hC.npy")); hD = np.load(os.path.join(WORK, "hD.npy"))
    for name, g, cell, dist in (("lightC", hC, 10.0, 9000.0), ("lightD", hD, 40.0, 30000.0)):
        hc = (g[:-1, :-1] + g[1:, :-1] + g[:-1, 1:] + g[1:, 1:]) * 0.25
        sh, vis = bake_light(hc, cell, dist)
        out = np.dstack([(sh * 255).astype(np.uint8), (np.clip(vis, 0, 1) * 255).astype(np.uint8)])
        write_mtex(os.path.join(C.OUT, name + ".mtex"), FMT_RG8, raw_mips(out))
        np.save(os.path.join(WORK, name + ".npy"), out)
        log(name, "shadowed", 1 - sh.mean(), "vis", vis.mean())


# ---------------------------------------------------------------------------------------------------------------
# WMTS mosaics

def wmts_mosaic(layer, zoom, col0, row0, ncols, nrows, ext, mode="RGB"):
    im = Image.new(mode, (ncols * 256, nrows * 256), (255, 255, 255) if mode == "RGB" else (0, 0, 0, 0))
    have = np.zeros((nrows, ncols), dtype=bool)
    for r in range(nrows):
        for c in range(ncols):
            p = os.path.join(C.CACHE, "wmts", layer, str(zoom), str(col0 + c), f"{row0 + r}.{ext}")
            if os.path.exists(p):
                try:
                    im.paste(Image.open(p).convert(mode), (c * 256, r * 256)); have[r, c] = True
                except Exception:
                    pass
    return im, have


VHM_CLASSES = None


def vhm_decode(rgba):
    """vegetation height legend colours -> uint8 height in 0.25 m units"""
    global VHM_CLASSES
    if VHM_CLASSES is None:
        # legend of ch.bafu.landesforstinventar-vegetationshoehenmodell_lidar: class colour -> representative height (m)
        VHM_CLASSES = (np.array([[255, 255, 255], [255, 255, 171], [255, 255, 87], [236, 252, 0], [171, 245, 0], [102, 235, 0], [0, 196, 0],
                                 [0, 168, 132], [0, 105, 92], [0, 60, 80]], dtype=np.float32),
                       np.array([0, 0.6, 1.5, 2.5, 4, 10, 17.5, 25, 35, 48], dtype=np.float32))
    cols, hts = VHM_CLASSES
    out = np.zeros(rgba.shape[:2], dtype=np.uint8)
    for r0 in range(0, rgba.shape[0], 512):
        blk = rgba[r0:r0 + 512].astype(np.float32)
        d = ((blk[:, :, None, :3] - cols[None, None]) ** 2).sum(axis=3)
        k = d.argmin(axis=2)
        hv = hts[k] * (blk[..., 3] > 100)
        out[r0:r0 + 512] = np.clip(hv * 4, 0, 255).astype(np.uint8)
    return out


def build_veg():
    for name, (zoom, col0, row0, nc, nr) in F.vhm_levels().items():
        im, have = wmts_mosaic(C.VHM_LAYER, zoom, col0, row0, nc, nr, "png", "RGBA")
        res = C.WMTS_RES[zoom]
        minE, maxN, size = C.level_extent(name)
        x0 = int(round((minE - (C.WMTS_ORIGIN[0] + col0 * 256 * res)) / res)); y0 = int(round(((C.WMTS_ORIGIN[1] - row0 * 256 * res) - maxN) / res))
        n = int(round(size / res))
        a = np.asarray(im.crop((x0, y0, x0 + n, y0 + n)))
        v = vhm_decode(a)
        log("veg", name, v.shape, "tiles", have.sum(), "/", have.size, "canopy>3m", (v > 12).mean())
        v.tofile(os.path.join(C.OUT, f"veg{name}.r8"))
        write_mtex(os.path.join(C.OUT, f"veg{name}.mtex"), FMT_ASTC, astc_mips(Image.fromarray(v, "L").convert("RGB"), (6, 6), False), block=(6, 6))


# ---------------------------------------------------------------------------------------------------------------
# orthophoto levels

def water_alpha(min_e, max_n, size, px):
    """lake mask for an extent, from the finest source that covers it; uint8 (px, px)"""
    meta = json.load(open(os.path.join(WORK, "waterC4.json")))
    wC = np.load(os.path.join(WORK, "waterC4.npy")).astype(np.float32)
    wD = np.load(os.path.join(WORK, "waterD20.npy")).astype(np.float32)
    wE = np.load(os.path.join(WORK, "waterE128.npy")).astype(np.float32)
    res = size / px

    def from_src(a, a_min_e, a_max_n, a_res):
        # affine resample (output pixel -> source pixel); outside the source there is no water
        k = res / a_res
        c0 = (min_e - a_min_e) / a_res; r0 = (a_max_n - max_n) / a_res
        im = Image.fromarray((a * 255).astype(np.uint8), "L")
        return np.asarray(im.transform((px, px), Image.AFFINE, (k, 0, c0, 0, k, r0), resample=Image.BILINEAR)).astype(np.float32) / 255
    e = from_src(wE, HE_MIN_E - 64.0, HE_MAX_N + 64.0, 128.0)
    out = e
    inside_d = min_e + size > HD_MIN_E and min_e < HD_MIN_E + HD_SIZE and max_n - size < HD_MAX_N and max_n > HD_MAX_N - HD_SIZE
    if inside_d:
        d = from_src(wD, HD_MIN_E - 10.0, HD_MAX_N + 10.0, 20.0)
        xs = min_e + (np.arange(px) + 0.5) * res; ys = max_n - (np.arange(px) + 0.5) * res
        inx = ((xs > HD_MIN_E + 100) & (xs < HD_MIN_E + HD_SIZE - 100)); iny = ((ys < HD_MAX_N - 100) & (ys > HD_MAX_N - HD_SIZE + 100))
        m = iny[:, None] & inx[None, :]
        out = np.where(m, d, out)
        c = from_src(wC, meta["min_e"], meta["max_n"], 4.0)
        inx = ((xs > HC_MIN_E + 300) & (xs < HC_MIN_E + HC_SIZE - 300)); iny = ((ys < HC_MAX_N - 300) & (ys > HC_MAX_N - HC_SIZE + 300))
        m = iny[:, None] & inx[None, :]
        out = np.where(m, c, out)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def s2_mosaic(z):
    x0, x1, y0, y1 = F.s2_tiles({v: k for k, v in F.S2_LEVELS.items()}[z], z)
    im = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            p = os.path.join(C.CACHE, "s2", str(z), str(y), f"{x}.jpg")
            if os.path.exists(p):
                im.paste(Image.open(p).convert("RGB"), ((x - x0) * 256, (y - y0) * 256))
    return np.asarray(im), x0, y0


def s2_reproject(z, min_e, max_n, size, px, chunk=512):
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    src, x0, y0 = s2_mosaic(z)
    src = src.astype(np.float32)
    out = np.empty((px, px, 3), dtype=np.uint8)
    res = size / px
    es = min_e + (np.arange(px) + 0.5) * res
    n = 2 ** z
    for r0 in range(0, px, chunk):
        r1 = min(px, r0 + chunk)
        ns = max_n - (np.arange(r0, r1) + 0.5) * res
        EE, NN = np.meshgrid(es, ns)
        lon, lat = tr.transform(EE, NN)
        fx = ((lon + 180) / 360 * n - x0) * 256 - 0.5
        fy = ((1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n - y0) * 256 - 0.5
        out[r0:r1] = np.clip(bilinear(src, fx, fy), 0, 255).astype(np.uint8)
    return out


def match_colors(src, ref, mask):
    """per-channel histogram matching of src to ref, learned where mask is set; returns three 256-entry lookup tables"""
    luts = []
    for ch in range(3):
        s = src[..., ch][mask]; r = ref[..., ch][mask]
        hs = np.cumsum(np.bincount(s, minlength=256)).astype(np.float64); hs /= hs[-1]
        hr = np.cumsum(np.bincount(r, minlength=256)).astype(np.float64); hr /= hr[-1]
        lut = np.interp(hs, hr, np.arange(256))
        luts.append(np.clip(lut, 0, 255).astype(np.uint8))
    return luts


def build_ortho(levels):
    from scipy import ndimage
    luts = None
    lut_path = os.path.join(WORK, "s2_luts.npy")
    for name in levels:
        px = C.E_PX if name == "E" else 16384
        min_e, max_n, size = ortho_extent(name)
        if name == "E":
            rgb = s2_reproject(F.S2_LEVELS["E"], min_e, max_n, size, px)
            if os.path.exists(lut_path):
                luts = np.load(lut_path)
                for ch in range(3):
                    rgb[..., ch] = luts[ch][rgb[..., ch]]
        else:
            z, n, c = C.ORTHO_LEVELS[name]
            e = C.snapped(c[0], c[1], z, n)
            im, have = wmts_mosaic(C.ORTHO_LAYER, z, e[3], e[4], n, n, "jpeg")
            rgb = np.asarray(im).copy()
            del im
            log("ortho", name, "tiles", have.sum(), "/", have.size)
            if name == "D":
                s2 = s2_reproject(F.S2_LEVELS["D"], min_e, max_n, size, 4096)
                small = np.asarray(Image.fromarray(rgb).resize((4096, 4096), Image.BOX))
                # outside Switzerland the tiles are missing or pure white
                white = (small.min(axis=2) >= 252)
                white = ndimage.binary_opening(white, iterations=6)
                miss = np.kron(~have, np.ones((64, 64), dtype=bool))
                invalid = white | miss
                valid = ndimage.binary_erosion(~invalid, iterations=8)
                luts = np.array(match_colors(s2, small, valid))
                np.save(lut_path, luts)
                for ch in range(3):
                    s2[..., ch] = luts[ch][s2[..., ch]]
                # feathered blend, at full resolution in strips
                wgt = ndimage.gaussian_filter(invalid.astype(np.float32), 3.0)
                wgt = np.clip(np.maximum(wgt * 1.6, invalid.astype(np.float32)), 0, 1)
                s2im = Image.fromarray(s2); wim = Image.fromarray((wgt * 255).astype(np.uint8), "L")
                for r0 in range(0, px, 2048):
                    box = (0, r0 / 4, 4096, (r0 + 2048) / 4)
                    s2u = np.asarray(s2im.resize((px, 2048), Image.BICUBIC, box=box)).astype(np.float32)
                    wu = (np.asarray(wim.resize((px, 2048), Image.BILINEAR, box=box)).astype(np.float32) / 255)[..., None]
                    rgb[r0:r0 + 2048] = np.clip(rgb[r0:r0 + 2048] * (1 - wu) + s2u * wu, 0, 255).astype(np.uint8)
                del s2, small
        alpha = Image.fromarray(water_alpha(min_e, max_n, size, px), "L")
        img = Image.fromarray(rgb, "RGB")
        del rgb
        block = (6, 6) if name in "ABCFG" else (8, 8)
        write_mtex(os.path.join(C.OUT, f"o{name}.mtex"), FMT_ASTC, astc_mips(img, block, True, "-fast", alpha=alpha), block=block, flags=1)
        img.resize((2048, 2048), Image.BOX).save(os.path.join(WORK, f"preview_o{name}.jpg"), quality=88)
        del img


# ---------------------------------------------------------------------------------------------------------------
# water waves: a tileable wind-wave field synthesised from a directional spectrum (slopes in RG, height in B)

def build_waves(n=512):
    rng = np.random.default_rng(7)
    kx = np.fft.fftfreq(n, 1.0 / n)[None, :]; ky = np.fft.fftfreq(n, 1.0 / n)[:, None]
    k = np.hypot(kx, ky); k[0, 0] = 1.0
    wind = np.array([0.93, 0.37])
    cosw = (kx * wind[0] + ky * wind[1]) / k
    amp = k ** -1.85 * np.exp(-(3.0 / k) ** 2) * np.exp(-(k / 110.0) ** 2) * (0.35 + 0.65 * cosw ** 2)
    amp[0, 0] = 0
    spec = amp * np.exp(2j * np.pi * rng.random((n, n)))
    h = np.real(np.fft.ifft2(spec)); h /= h.std()
    dx = np.real(np.fft.ifft2(spec * 1j * kx)); dy = np.real(np.fft.ifft2(spec * 1j * ky))
    sc = 1.0 / (3.0 * max(dx.std(), dy.std()))
    out = np.dstack([np.clip(dx * sc * 127.5 + 127.5, 0, 255), np.clip(dy * sc * 127.5 + 127.5, 0, 255), np.clip(h * 42 + 127.5, 0, 255),
                     np.full((n, n), 255.0)]).astype(np.uint8)
    write_mtex(os.path.join(C.OUT, "waves.mtex"), FMT_RGBA8, raw_mips(out, min_size=4))


# ---------------------------------------------------------------------------------------------------------------
# runway: the 0.25 m orthophoto resampled along the runway axis, paint separated from the concrete so the app can draw
# the real markings with crisp edges (RGB = pavement with the paint removed, A = paint mask)

RW_W, RW_H, RW_PAD_ALONG = 16000, 512, 40.0          # texture size (halves cleanly for the mip chain)


def build_runway():
    from scipy import ndimage
    z, n, c = C.ORTHO_LEVELS["A"]
    e = C.snapped(c[0], c[1], z, n)
    im, _ = wmts_mosaic(C.ORTHO_LAYER, z, e[3], e[4], n, n, "jpeg")
    (e1, n1), (e2, n2) = C.RW_E, C.RW_W
    L = math.hypot(e2 - e1, n2 - n1); ux, uy = (e2 - e1) / L, (n2 - n1) / L
    rx, ry = uy, -ux                                                # right of the take-off direction
    w, h = RW_W, RW_H
    RW_RES = (L + 2 * RW_PAD_ALONG) / w
    RW_HALF_ACROSS = h * RW_RES / 2
    oe = e1 - ux * RW_PAD_ALONG - rx * RW_HALF_ACROSS; on = n1 - uy * RW_PAD_ALONG - ry * RW_HALF_ACROSS
    k = RW_RES / 0.25
    coef = (ux * k, rx * k, (oe - e[0]) / 0.25, -uy * k, -ry * k, (e[1] - on) / 0.25)
    strip = np.asarray(im.transform((w, h), Image.AFFINE, coef, resample=Image.BICUBIC)).astype(np.float32) / 255
    lum = strip @ np.array([0.3, 0.59, 0.11], np.float32)
    s = (np.arange(w) + 0.5) * RW_RES - RW_PAD_ALONG; d = (np.arange(h) + 0.5) * RW_RES - RW_HALF_ACROSS
    on_rw = (np.abs(d)[:, None] < C.RW_WIDTH / 2 + 0.5) & ((s > -1) & (s < L + 1))[None, :]
    core = (np.abs(d)[:, None] < C.RW_WIDTH / 2 - 3) & ((s > 5) & (s < L - 5))[None, :]
    conc = float(np.percentile(lum[core], 40)); paint = float(np.percentile(lum[core], 99.6))
    lo = np.minimum(lum, conc + 0.25 * (paint - conc))
    bg = ndimage.gaussian_filter(lo, 18)
    mask = smoothstep(0.34, 0.62, (lum - bg) / max(paint - conc, 1e-3)) * on_rw
    # pavement colour with the paint filled in from its surroundings
    wgt = (1 - np.clip(ndimage.maximum_filter(mask, 9) * 2, 0, 1))[..., None]
    fill = ndimage.gaussian_filter(strip * wgt, (10, 10, 0)) / np.maximum(ndimage.gaussian_filter(wgt, (10, 10, 0)), 1e-3)
    pav = strip * wgt + fill * (1 - wgt)
    img = Image.fromarray((np.clip(pav, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
    alpha = Image.fromarray((np.clip(mask, 0, 1) * 255 + 0.5).astype(np.uint8), "L")
    write_mtex(os.path.join(C.OUT, "runway.mtex"), FMT_ASTC, astc_mips(img, (4, 4), True, "-medium", alpha=alpha, min_size=8), block=(4, 4), flags=1)
    Image.merge("RGB", (alpha, alpha, alpha)).crop((0, 0, 4000, h)).save(os.path.join(WORK, "preview_runway_mask.png"))
    json.dump({"res": RW_RES, "padAlong": RW_PAD_ALONG, "halfAcross": RW_HALF_ACROSS, "w": w, "h": h, "length": L}, open(os.path.join(WORK, "runway_tex.json"), "w"))
    log("runway strip", w, h, "concrete", conc, "paint", paint, "painted share", float(mask[on_rw].mean()))


def build_meta():
    rw = json.load(open(os.path.join(WORK, "runway.json")))
    rwt = json.load(open(os.path.join(WORK, "runway_tex.json"))) if os.path.exists(os.path.join(WORK, "runway_tex.json")) else None
    sx, sy, sz = sun_dir()

    def ext(min_e, max_n, size):
        x, z = C.to_sim(min_e, max_n)
        return {"x": x, "z": z, "size": size}
    meta = {
        "origin": {"E": C.E0, "N": C.N0, "crs": "EPSG:2056"},
        "runway": {"east": list(C.to_sim(*C.RW_E)) + [rw["rwElevE"]], "west": list(C.to_sim(*C.RW_W)) + [rw["rwElevW"]], "width": C.RW_WIDTH,
                   "padAlong": rwt["padAlong"] if rwt else 0, "halfAcross": rwt["halfAcross"] if rwt else 0},
        "sun": {"dir": [sx, sy, sz], "azimuth": C_SUN_AZ, "elevation": C_SUN_EL},
        "height": {"C": dict(ext(HC_MIN_E, HC_MAX_N, HC_SIZE), cell=10.0, n=4097), "D": dict(ext(HD_MIN_E, HD_MAX_N, HD_SIZE), cell=40.0, n=4097),
                   "E": dict(ext(HE_MIN_E, HE_MAX_N, HE_SIZE), cell=128.0, n=4097)},
        "ortho": {k: ext(*ortho_extent(k)) for k in "ABCDEFG"},
        "normal": {"B": ext(NB_MIN_E, NB_MAX_N, NB_SIZE), "C": ext(HC_MIN_E, HC_MAX_N, HC_SIZE), "D": ext(HD_MIN_E, HD_MAX_N, HD_SIZE), "E": ext(HE_MIN_E, HE_MAX_N, HE_SIZE)},
        "light": {"C": ext(HC_MIN_E, HC_MAX_N, HC_SIZE), "D": ext(HD_MIN_E, HD_MAX_N, HD_SIZE)},
        "veg": {"B": dict(ext(*C.level_extent("B")), cell=2.0, n=8192), "C": dict(ext(*C.level_extent("C")), cell=5.0, n=8192)},
    }
    json.dump(meta, open(os.path.join(C.OUT, "world.json"), "w"), indent=1)
    log("wrote world.json")


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True); os.makedirs(C.OUT, exist_ok=True)
    args = sys.argv[1:] or ["dem", "light", "veg", "ortho", "waves", "runway", "meta"]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "dem":
            build_dem()
        elif a == "light":
            build_light()
        elif a == "veg":
            build_veg()
        elif a == "ortho":
            lv = []
            while i + 1 < len(args) and args[i + 1] in "ABCDEFG":
                lv.append(args[i + 1]); i += 1
            build_ortho(lv or list("DABFGCE"))
        elif a == "waves":
            build_waves()
        elif a == "runway":
            build_runway()
        elif a == "meta":
            build_meta()
        i += 1
    log("done")
