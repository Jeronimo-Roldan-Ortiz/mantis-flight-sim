#!/usr/bin/env python3
"""Download the open geodata the scenery is built from, into worldcache/ (resumable; re-run to continue).

  swisstopo SWISSIMAGE orthophotos + swissALTI3D terrain, FOEN/NFI vegetation height model  (c) swisstopo / FOEN, open government data
  Copernicus DEM GLO-30 / GLO-90  (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the EU and ESA
  Sentinel-2 cloudless 2016 by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2016), CC BY 4.0

usage: fetch.py [ortho] [vhm] [alti] [glo] [s2]     (no arguments = everything)
"""
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import config as C

_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = C.UA
    return _local.s


def get(url, path, ok404=False):
    """download url -> path (atomic). returns 'hit' | 'new' | 'missing' | 'fail'"""
    if os.path.exists(path):
        return "hit"
    if ok404 and os.path.exists(path + ".404"):
        return "missing"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(5):
        try:
            r = session().get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 0:
                tmp = path + ".part%d" % threading.get_ident()
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, path)
                return "new"
            if r.status_code in (204, 404) or (r.status_code == 200 and len(r.content) == 0):
                if ok404:
                    open(path + ".404", "w").close()
                return "missing"
            time.sleep(1.5 * (attempt + 1))
        except requests.RequestException:
            time.sleep(2.0 * (attempt + 1))
    return "fail"


def run(jobs, label, workers=10):
    t0 = time.time()
    stats = {"hit": 0, "new": 0, "missing": 0, "fail": 0}
    done = 0
    lock = threading.Lock()

    def one(j):
        nonlocal done
        r = get(*j)
        with lock:
            stats[r] += 1
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"[{label}] {done}/{len(jobs)} {stats} {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))
    return stats


def wmts_jobs(layer, zoom, col0, row0, n, ext, ok404=False, rows=None):
    jobs = []
    for r in range(row0, row0 + (rows or n)):
        for c in range(col0, col0 + n):
            url = f"https://wmts.geo.admin.ch/1.0.0/{layer}/default/current/2056/{zoom}/{c}/{r}.{ext}"
            jobs.append((url, os.path.join(C.CACHE, "wmts", layer, str(zoom), str(c), f"{r}.{ext}"), ok404))
    return jobs


def fetch_ortho():
    for name, (z, n, c) in C.ORTHO_LEVELS.items():
        e = C.snapped(c[0], c[1], z, n)
        run(wmts_jobs(C.ORTHO_LAYER, z, e[3], e[4], n, "jpeg", ok404=True), f"ortho {name} z{z}")


def vhm_levels():
    # vegetation height: 2 m over level B, 5 m over level C (same extents as the orthophoto levels)
    out = {}
    for name, zoom in (("B", 23), ("C", 21)):
        minE, maxN, size = C.level_extent(name)
        t = 256 * C.WMTS_RES[zoom]
        col0 = int(math.floor((minE - C.WMTS_ORIGIN[0]) / t)); row0 = int(math.floor((C.WMTS_ORIGIN[1] - maxN) / t))
        col1 = int(math.ceil((minE + size - C.WMTS_ORIGIN[0]) / t)); row1 = int(math.ceil((C.WMTS_ORIGIN[1] - maxN + size) / t))
        out[name] = (zoom, col0, row0, col1 - col0, row1 - row0)
    return out


def fetch_vhm():
    for name, (zoom, col0, row0, nc, nr) in vhm_levels().items():
        run(wmts_jobs(C.VHM_LAYER, zoom, col0, row0, nc, "png", ok404=True, rows=nr), f"vhm {name} z{zoom}")


def alti_tiles():
    """km tiles (E_km, N_km) needed to cover level C with a 1 km margin"""
    minE, maxN, size = C.level_extent("C")
    e0 = int(math.floor(minE / 1000)) - 1; e1 = int(math.ceil((minE + size) / 1000)) + 1
    n0 = int(math.floor((maxN - size) / 1000)) - 1; n1 = int(math.ceil(maxN / 1000)) + 1
    return [(e, n) for n in range(n0, n1) for e in range(e0, e1)]


def fetch_alti():
    """swissALTI3D 2 m tiles via the STAC API (file names carry the survey year, so list them first)"""
    import json
    from pyproj import Transformer
    index_path = os.path.join(C.CACHE, "alti", "index.json")
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    need = set(alti_tiles())
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    if any(f"{e}-{n}" not in index for e, n in need):
        tr = Transformer.from_crs(2056, 4326, always_xy=True)
        es = [e for e, _ in need]; ns = [n for _, n in need]
        # query in latitude bands to keep each paged listing small
        for nb in range(min(ns), max(ns) + 1, 4):
            lo = tr.transform(min(es) * 1000 + 100, nb * 1000 + 100); hi = tr.transform((max(es) + 1) * 1000 - 100, min(nb + 4, max(ns) + 1) * 1000 - 100)
            url = (f"https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items"
                   f"?bbox={lo[0]:.5f},{lo[1]:.5f},{hi[0]:.5f},{hi[1]:.5f}&limit=100")
            while url:
                d = session().get(url, timeout=60).json()
                for f in d.get("features", []):
                    key = f["id"].split("_")[-1]                 # e.g. 2650-1176
                    year = int(f["id"].split("_")[1])
                    for a in f["assets"].values():
                        if a["href"].endswith(".tif") and abs(float(a.get("eo:gsd", 0)) - 2.0) < 0.01:
                            if key not in index or year > index[key][0]:
                                index[key] = [year, a["href"]]
                url = next((l["href"] for l in d.get("links", []) if l["rel"] == "next"), None)
            print(f"[alti] index band N{nb}: {len(index)} tiles known", flush=True)
        json.dump(index, open(index_path, "w"))
    jobs = []
    for e, n in sorted(need):
        k = f"{e}-{n}"
        if k in index:
            jobs.append((index[k][1], os.path.join(C.CACHE, "alti", f"{k}.tif"), False))
    print(f"[alti] {len(jobs)} of {len(need)} tiles available")
    run(jobs, "alti 2m", workers=8)


def glo_tiles(minE, maxN, size):
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    lons, lats = [], []
    for fe in (0, 0.5, 1):
        for fn in (0, 0.5, 1):
            lo, la = tr.transform(minE + fe * size, maxN - fn * size)
            lons.append(lo); lats.append(la)
    return [(la, lo) for la in range(int(math.floor(min(lats))), int(math.floor(max(lats))) + 1)
            for lo in range(int(math.floor(min(lons))), int(math.floor(max(lons))) + 1)]


def fetch_glo():
    jobs = []
    for res, arc, level in ((30, 10, "D"), (90, 30, "E")):
        for la, lo in glo_tiles(*C.level_extent(level)):
            name = f"Copernicus_DSM_COG_{arc}_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
            jobs.append((f"https://copernicus-dem-{res}m.s3.amazonaws.com/{name}/{name}.tif", os.path.join(C.CACHE, f"glo{res}", name + ".tif"), True))
    run(jobs, "copernicus dem", workers=6)


def merc_tile(lon, lat, z):
    n = 2 ** z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def s2_tiles(level, z):
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    minE, maxN, size = C.level_extent(level)
    xs, ys = [], []
    for fe in (0, 0.25, 0.5, 0.75, 1):
        for fn in (0, 0.25, 0.5, 0.75, 1):
            lo, la = tr.transform(minE + fe * size, maxN - fn * size)
            x, y = merc_tile(lo, la, z); xs.append(x); ys.append(y)
    return (int(min(xs)) - 1, int(max(xs)) + 1, int(min(ys)) - 1, int(max(ys)) + 1)


S2_LEVELS = {"D": 12, "E": 10}


def fetch_s2():
    for level, z in S2_LEVELS.items():
        x0, x1, y0, y1 = s2_tiles(level, z)
        jobs = [(f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg", os.path.join(C.CACHE, "s2", str(z), str(y), f"{x}.jpg"), True)
                for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        run(jobs, f"sentinel-2 {level} z{z}", workers=6)


if __name__ == "__main__":
    what = sys.argv[1:] or ["glo", "alti", "ortho", "vhm", "s2"]
    for w in what:
        {"ortho": fetch_ortho, "vhm": fetch_vhm, "alti": fetch_alti, "glo": fetch_glo, "s2": fetch_s2}[w]()
    print("fetch done")
