#!/usr/bin/env python3
"""OpenStreetMap building footprints -> 3D houses: walls on the terrain, gabled roofs (hipped for irregular outlines),
roof colours taken from the aerial photo.  Writes buildings.bin (chunked triangle meshes) for the native app.
(c) OpenStreetMap contributors, ODbL."""
import glob
import json
import math
import os
import struct

import mapbox_earcut as earcut
import numpy as np
from PIL import Image
from pyproj import Transformer
from shapely.geometry import Polygon

import build as B
import config as C

CHUNK = 1280.0
_tiles = {}


def photo_rgb(e, n):
    """aerial photo colour (sRGB 0..1) around an LV95 point, from the cached WMTS tiles (1 m level, else 2.5 m)"""
    for name in ("B", "C"):
        z, cnt, c = C.ORTHO_LEVELS[name]
        ext = C.snapped(c[0], c[1], z, cnt)
        res = C.WMTS_RES[z]
        fx = (e - C.WMTS_ORIGIN[0]) / res; fy = (C.WMTS_ORIGIN[1] - n) / res
        col, row = int(fx // 256), int(fy // 256)
        if not (ext[3] <= col < ext[3] + cnt and ext[4] <= row < ext[4] + cnt):
            continue
        key = (z, col, row)
        if key not in _tiles:
            p = os.path.join(C.CACHE, "wmts", C.ORTHO_LAYER, str(z), str(col), f"{row}.jpeg")
            if len(_tiles) > 600:
                _tiles.clear()
            _tiles[key] = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255 if os.path.exists(p) else None
        t = _tiles[key]
        if t is None:
            continue
        px, py = int(fx - col * 256), int(fy - row * 256)
        r = 1 if name == "B" else 0
        return t[max(0, py - r):py + r + 1, max(0, px - r):px + r + 1].reshape(-1, 3).mean(axis=0)
    return np.array([0.45, 0.4, 0.36], np.float32)


class Mesh:
    def __init__(self):
        self.p, self.n, self.c, self.uv, self.i = [], [], [], [], []

    def tri_fan(self, pts, color, uvs):
        """flat polygon (convex) given as a list of points"""
        a, b, c = np.array(pts[0]), np.array(pts[1]), np.array(pts[2])
        nrm = np.cross(b - a, c - a); ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            return
        nrm = nrm / ln
        base = len(self.p)
        for q, u in zip(pts, uvs):
            self.p.append(q); self.n.append(nrm); self.c.append(color); self.uv.append(u)
        for k in range(1, len(pts) - 1):
            self.i += [base, base + k, base + k + 1]

    def tris(self, pts, idx, color, uvs):
        base = len(self.p)
        P = np.array(pts)
        for t in range(0, len(idx), 3):
            a, b, c = P[idx[t]], P[idx[t + 1]], P[idx[t + 2]]
            nrm = np.cross(b - a, c - a); ln = np.linalg.norm(nrm)
            nrm = nrm / ln if ln > 1e-9 else np.array([0, 1.0, 0])
            if nrm[1] < 0:
                nrm = -nrm; idx[t + 1], idx[t + 2] = idx[t + 2], idx[t + 1]
            for k in (idx[t], idx[t + 1], idx[t + 2]):
                self.p.append(P[k]); self.n.append(nrm); self.c.append(color); self.uv.append(uvs[k])
            self.i += [base, base + 1, base + 2]; base += 3


WALLS = [  # albedo, weight for small rural buildings / larger buildings
    ((0.80, 0.78, 0.72), 3, 5), ((0.70, 0.66, 0.58), 2, 3), ((0.19, 0.12, 0.075), 5, 1), ((0.30, 0.20, 0.12), 4, 1),
    ((0.42, 0.30, 0.19), 2, 1), ((0.58, 0.58, 0.56), 1, 3),
]


def main():
    hC = np.load(os.path.join(B.WORK, "hC.npy"))
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    ways = {}
    for f in sorted(glob.glob(os.path.join(C.CACHE, "osm", "buildings_*.json"))):
        for el in json.load(open(f))["elements"]:
            if el.get("type") == "way" and "geometry" in el:
                ways[el["id"]] = el
    print(len(ways), "buildings")
    chunks = {}
    stats = {"gable": 0, "hip": 0, "flat": 0, "skipped": 0}

    def ground(x, z):
        gx = (x + C.E0 - B.HC_MIN_E) / 10.0; gz = (B.HC_MAX_N - (C.N0 - z)) / 10.0
        if gx < 0 or gz < 0 or gx >= 4095 or gz >= 4095:
            return None
        i, j = int(gx), int(gz); fx, fz = gx - i, gz - j
        return float(hC[j, i] * (1 - fx) * (1 - fz) + hC[j, i + 1] * fx * (1 - fz) + hC[j + 1, i] * (1 - fx) * fz + hC[j + 1, i + 1] * fx * fz)

    for wid, el in ways.items():
        g = el["geometry"]
        if len(g) < 4:
            continue
        lon = [p["lon"] for p in g]; lat = [p["lat"] for p in g]
        E, N = tr.transform(lon, lat)
        pts = [(e - C.E0, C.N0 - n) for e, n in zip(E, N)]            # sim x, z
        if pts[0] == pts[-1]:
            pts = pts[:-1]
        if len(pts) < 3:
            continue
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
            if poly.geom_type != "Polygon":
                stats["skipped"] += 1; continue
        area = poly.area
        if area < 14 or area > 30000:
            stats["skipped"] += 1; continue
        gh = [ground(x, z) for x, z in poly.exterior.coords[:-1]]
        if any(v is None for v in gh):
            stats["skipped"] += 1; continue
        gmin, gmax = min(gh), max(gh)
        rnd = np.random.default_rng(wid)
        tags = el.get("tags", {})
        try:
            levels = float(tags.get("building:levels", "nan"))
        except ValueError:
            levels = float("nan")
        wall = 2.9 * levels + 0.4 if levels == levels and levels > 0 else (2.6 if area < 40 else 5.2 if area < 120 else 6.4 if area < 300 else 7.4 if area < 900 else 8.8)
        wall *= rnd.uniform(0.9, 1.12)
        y0, y1 = gmin - 0.8, gmax + wall
        cx, cz = poly.centroid.x, poly.centroid.y
        roof_photo = photo_rgb(cx + C.E0, C.N0 - cz)
        wts = np.array([w[1] if area < 260 else w[2] for w in WALLS], np.float64)
        wall_col = np.array(WALLS[rnd.choice(len(WALLS), p=wts / wts.sum())][0]) * rnd.uniform(0.9, 1.08)
        key = (int(math.floor(cx / CHUNK)), int(math.floor(cz / CHUNK)))
        walls, roofs = chunks.setdefault(key, (Mesh(), Mesh()))

        obb = poly.minimum_rotated_rectangle
        rc = list(obb.exterior.coords)[:4]
        rect_ok = obb.area > 1 and area / obb.area > 0.80
        if rect_ok:
            # gabled roof over the bounding rectangle, ridge along the long side
            a, b, c, d = [np.array(p) for p in rc]
            if np.linalg.norm(b - a) < np.linalg.norm(c - b):
                a, b, c, d = b, c, d, a                               # make a->b the long side
            L = np.linalg.norm(b - a); W = np.linalg.norm(c - b)
            ul = (b - a) / L; uw = (c - b) / W
            pitch = math.radians(12 if area > 900 else rnd.uniform(21, 30))
            ridge = (W / 2) * math.tan(pitch)
            if W < 2.5:
                stats["skipped"] += 1; continue

            def P3(q, y):
                return (float(q[0]), float(y), float(q[1]))
            corners = [a, b, c, d]
            # long walls
            for q0, q1 in ((a, b), (c, d)):
                walls.tri_fan([P3(q0, y0), P3(q1, y0), P3(q1, y1), P3(q0, y1)], wall_col, [(0, 0), (L, 0), (L, y1 - y0), (0, y1 - y0)])
            # gable ends (pentagons)
            for q0, q1 in ((b, c), (d, a)):
                m = (q0 + q1) / 2
                walls.tri_fan([P3(q0, y0), P3(q1, y0), P3(q1, y1), P3(m, y1 + ridge), P3(q0, y1)], wall_col,
                              [(0, 0), (W, 0), (W, y1 - y0), (W / 2, y1 - y0 + ridge), (0, y1 - y0)])
            # roof planes with overhang
            o = 0.55 if area > 40 else 0.3
            r0, r1 = (a + d) / 2 - ul * o, (b + c) / 2 + ul * o          # ridge ends
            sl = math.hypot(W / 2 + o, ridge * (1 + o / (W / 2)))
            ye = y1 - ridge * o / (W / 2)                                 # eave drops with the overhang
            e0, e1 = a - ul * o - uw * o, b + ul * o - uw * o
            f0, f1 = d - ul * o + uw * o, c + ul * o + uw * o
            LL = L + 2 * o
            roofs.tri_fan([P3(e0, ye), P3(e1, ye), P3(r1, y1 + ridge), P3(r0, y1 + ridge)], roof_photo, [(0, 0), (LL, 0), (LL, sl), (0, sl)])
            roofs.tri_fan([P3(f1, ye), P3(f0, ye), P3(r0, y1 + ridge), P3(r1, y1 + ridge)], roof_photo, [(0, 0), (LL, 0), (LL, sl), (0, sl)])
            stats["gable"] += 1
        else:
            ring = list(poly.exterior.coords)[:-1]
            if Polygon(ring).exterior.is_ccw:
                ring = ring[::-1]
            dist = 0.0
            for k in range(len(ring)):
                q0, q1 = ring[k], ring[(k + 1) % len(ring)]
                seg = math.hypot(q1[0] - q0[0], q1[1] - q0[1])
                walls.tri_fan([(q0[0], y0, q0[1]), (q1[0], y0, q1[1]), (q1[0], y1, q1[1]), (q0[0], y1, q0[1])], wall_col,
                              [(dist, 0), (dist + seg, 0), (dist + seg, y1 - y0), (dist, y1 - y0)])
                dist += seg
            inset_d = min(3.5, math.sqrt(area) * 0.22)
            inner = poly.buffer(-inset_d, join_style=2)
            rise = inset_d * math.tan(math.radians(24 if area < 900 else 10))
            if inner.geom_type == "Polygon" and not inner.is_empty and inner.area > 4 and len(inner.interiors) == 0:
                outer = list(poly.exterior.coords)[:-1]; inn = list(inner.exterior.coords)[:-1]
                verts = np.array(outer + inn, np.float32)
                idx = list(earcut.triangulate_float32(verts, np.array([len(outer), len(outer) + len(inn)], np.uint32)))
                p3 = [(x, y1, z) for x, z in outer] + [(x, y1 + rise, z) for x, z in inn]
                roofs.tris(p3, idx, roof_photo, [(x * 1.0, z * 1.0) for x, z in outer + inn])
                idx2 = list(earcut.triangulate_float32(np.array(inn, np.float32), np.array([len(inn)], np.uint32)))
                roofs.tris([(x, y1 + rise, z) for x, z in inn], idx2, roof_photo, [(x, z) for x, z in inn])
                stats["hip"] += 1
            else:
                outer = list(poly.exterior.coords)[:-1]
                idx = list(earcut.triangulate_float32(np.array(outer, np.float32), np.array([len(outer)], np.uint32)))
                roofs.tris([(x, y1, z) for x, z in outer], idx, roof_photo, [(x, z) for x, z in outer])
                stats["flat"] += 1
    print(stats, len(chunks), "chunks")

    # ---- write: header json + raw arrays
    blobs, meta, off = [], [], 0
    for (kx, kz), (walls, roofs) in sorted(chunks.items()):
        entry = {"x": kx * CHUNK + CHUNK / 2, "z": kz * CHUNK + CHUNK / 2}
        for name, m in (("walls", walls), ("roofs", roofs)):
            if not m.i:
                continue
            P = np.array(m.p, np.float32); P[:, 0] -= entry["x"]; P[:, 2] -= entry["z"]
            arrs = [P, np.array(m.n, np.float32), np.array(m.c, np.float32), np.array(m.uv, np.float32), np.array(m.i, np.uint32)]
            e = {"verts": len(m.p), "indices": len(m.i), "offset": off, "ymin": float(P[:, 1].min()), "ymax": float(P[:, 1].max())}
            for a in arrs:
                b = a.tobytes(); blobs.append(b); off += len(b)
            entry[name] = e
        meta.append(entry)
    head = json.dumps({"chunk": CHUNK, "chunks": meta}).encode()
    with open(os.path.join(C.OUT, "buildings.bin"), "wb") as f:
        f.write(struct.pack("<I", len(head))); f.write(head)
        for b in blobs:
            f.write(b)
    print("wrote buildings.bin", (off + len(head)) / 1e6, "MB")


if __name__ == "__main__":
    main()
