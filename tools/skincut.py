#!/usr/bin/env python3
"""Shared helpers for cutting openings into the fuselage skin (weaponbay.py, gearwells.py):
exact convex-polygon clipping at axis planes, an index-preserving mesh builder, skin height lookup,
and door / liner construction."""
import json
import numpy as np


def load(src):
    txt = open(src).read()
    return json.loads(txt[txt.index('=') + 1:].rstrip().rstrip(';'))


def save(src, d):
    open(src, 'w').write('window.MANTIS_MODEL=' + json.dumps(d, separators=(',', ':')) + ';\n')


def fuselage(d):
    return next(p for p in d['parts'] if p['name'] == 'Fuselage' and p['mat'] == 'body' and 'store' not in p)


# ---------------------------------------------------------------- exact polygon clipping
def split(poly, ax, val):
    """split a convex polygon (list of 3-tuples) at plane coord[ax] = val -> (below, above)."""
    lo, hi = [], []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp, sq = p[ax] - val, q[ax] - val
        if sp <= 0: lo.append(p)
        if sp >= 0: hi.append(p)
        if (sp < 0 < sq) or (sq < 0 < sp):
            a, b = (p, q) if p < q else (q, p)                 # same point from both triangles sharing the edge
            t = (val - a[ax]) / (b[ax] - a[ax])
            r = [a[k] + (b[k] - a[k]) * t for k in range(3)]
            r[ax] = val
            r = tuple(r)
            lo.append(r); hi.append(r)
    def clean(P):
        out = []
        for v in P:
            if not out or max(abs(v[k] - out[-1][k]) for k in range(3)) > 1e-9:
                out.append(v)
        if len(out) > 1 and max(abs(out[0][k] - out[-1][k]) for k in range(3)) <= 1e-9:
            out.pop()
        return out if len(out) >= 3 else []
    return clean(lo), clean(hi)

def box_split(poly, x0, x1, z0, z1):
    """-> (inside piece or [], [outside pieces])"""
    out = []
    lo, hi = split(poly, 0, x0); out += [lo] if lo else []; cur = hi
    if cur:
        lo, hi = split(cur, 0, x1); out += [hi] if hi else []; cur = lo
    if cur:
        lo, hi = split(cur, 2, z0); out += [lo] if lo else []; cur = hi
    if cur:
        lo, hi = split(cur, 2, z1); out += [hi] if hi else []; cur = lo
    return cur, out

def area_ok(P):
    a = np.array(P); n = np.cross(a[1] - a[0], a[2] - a[0])
    for i in range(2, len(a) - 1): n = n + np.cross(a[i] - a[0], a[i + 1] - a[0])
    return np.linalg.norm(n) > 1e-12

class Builder:
    def __init__(self, V=None):
        self.v, self.key, self.f = [], {}, []
        if V is not None:                       # keep every original vertex so existing indices stay valid
            for p in V:
                p = tuple(map(float, p)); k = (round(p[0], 6), round(p[1], 6), round(p[2], 6))
                self.key.setdefault(k, len(self.v)); self.v.append(p)
    def vid(self, p):
        k = (round(p[0], 6), round(p[1], 6), round(p[2], 6))
        i = self.key.get(k)
        if i is None:
            i = len(self.v); self.key[k] = i; self.v.append(p)
        return i
    def poly(self, P):
        if len(P) < 3 or not area_ok(P): return
        ids = [self.vid(p) for p in P]
        for i in range(1, len(ids) - 1):
            if len({ids[0], ids[i], ids[i + 1]}) == 3:
                self.f.append([ids[0], ids[i], ids[i + 1]])
    def quad(self, a, b, c, e, inward):
        n = np.cross(np.subtract(b, a), np.subtract(c, a))
        P = [a, b, c, e] if np.dot(n, inward) >= 0 else [a, e, c, b]
        self.poly([tuple(map(float, p)) for p in P])
    def arrays(self):
        return np.array(self.v, float).reshape(-1, 3), np.array(self.f, int).reshape(-1, 3)


def skin_lookup(V0, F0, ycut):
    """-> skin_y(x, z): lowest crossing of the skin below ycut (None if none)"""
    belly = F0[V0[F0].max(axis=1)[:, 1] < ycut]
    BA, BB, BC = V0[belly[:, 0]], V0[belly[:, 1]], V0[belly[:, 2]]
    d1, d2 = BB - BA, BC - BA
    den = d1[:, 0] * d2[:, 2] - d1[:, 2] * d2[:, 0]
    ok = np.abs(den) > 1e-14
    dens = np.where(ok, den, 1)

    def skin_y(x, z):
        px, pz = x - BA[:, 0], z - BA[:, 2]
        u = np.where(ok, (px * d2[:, 2] - pz * d2[:, 0]) / dens, -1)
        v = np.where(ok, (d1[:, 0] * pz - d1[:, 2] * px) / dens, -1)
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        if not hit.any():
            return None
        return float((BA[hit, 1] + u[hit] * d1[hit, 1] + v[hit] * d2[hit, 1]).min())
    return skin_y


def cut_opening(V0, F0, rect, ycut, gap, doors):
    """clip the skin at rect=(x0,x1,z0,z1) (below ycut). doors: {name: (dx0, dx1)} x-ranges of door panels, which
    are clipped from the same skin inset by `gap`. -> (Vf, Ff, {name: (Vd, Fd)})"""
    x0, x1, z0, z1 = rect
    fusB = Builder(V0)
    doorB = {k: Builder() for k in doors}
    for tri in F0:
        P = V0[tri]
        if not (P[:, 1].max() < ycut and P[:, 0].min() < x1 + 0.01 and P[:, 0].max() > x0 - 0.01
                and P[:, 2].min() < z1 + 0.01 and P[:, 2].max() > z0 - 0.01):
            fusB.f.append(list(tri)); continue
        poly = [tuple(map(float, p)) for p in P]
        inside, outside = box_split(poly, x0, x1, z0, z1)
        if not inside:
            fusB.f.append(list(tri)); continue
        for o in outside: fusB.poly(o)
        for k, (a, b) in doors.items():
            din, _ = box_split(poly, a, b, z0 + gap, z1 - gap)
            if din: doorB[k].poly(din)
    Vf, Ff = fusB.arrays()
    return Vf, Ff, {k: b.arrays() for k, b in doorB.items()}


def liner(Vf, rect, ycut, ytop, B=None, nz=24):
    """walls following the cut edge (rect planes) straight up to ytop, plus a ceiling."""
    x0, x1, z0, z1 = rect
    B = B or Builder()

    def edge(ax, val, oax, l0, l1):
        m = (np.abs(Vf[:, ax] - val) < 1e-7) & (Vf[:, 1] < ycut) & (Vf[:, oax] >= l0 - 1e-7) & (Vf[:, oax] <= l1 + 1e-7)
        P = Vf[m]
        return P[np.argsort(P[:, oax])]
    for P, inward in ((edge(0, x1, 2, z0, z1), np.array([-1.0, 0, 0])), (edge(0, x0, 2, z0, z1), np.array([1.0, 0, 0])),
                      (edge(2, z0, 0, x0, x1), np.array([0, 0, 1.0])), (edge(2, z1, 0, x0, x1), np.array([0, 0, -1.0]))):
        for a, b in zip(P[:-1], P[1:]):
            B.quad(a, b, (b[0], ytop, b[2]), (a[0], ytop, a[2]), inward)
    zs = np.linspace(z0, z1, nz + 1)
    for za, zb in zip(zs[:-1], zs[1:]):
        B.quad((x0, ytop, za), (x1, ytop, za), (x1, ytop, zb), (x0, ytop, zb), np.array([0, -1.0, 0]))
    return B


def box(B, c, s):
    c, h = np.array(c, float), np.array(s, float) / 2
    for ax in range(3):
        for sg in (-1, 1):
            n = np.zeros(3); n[ax] = sg
            u, w = [k for k in range(3) if k != ax]

            def pt(a, b):
                p = c.copy(); p[ax] += sg * h[ax]; p[u] += a * h[u]; p[w] += b * h[w]; return p
            B.quad(pt(-1, -1), pt(1, -1), pt(1, 1), pt(-1, 1), n)


def door_layers(Vd, Fd, t_in):
    """inner face (offset inward by t_in, reversed) + rim joining it to the outer skin -> (V, F)"""
    Vi = Vd + [0, t_in, 0]
    inner = Builder()
    for p in Vi:
        p = tuple(map(float, p)); inner.v.append(p)
    inner.f = [[a, c, b] for a, b, c in Fd.tolist()]
    edges = {}
    for t in Fd.tolist():
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            k = (min(a, b), max(a, b)); edges[k] = edges.get(k, 0) + 1
    rim = Builder()
    cen = Vd.mean(0)
    for (a, b), n in edges.items():
        if n == 1:
            rim.quad(Vd[a], Vd[b], Vi[b], Vi[a], (Vd[a] + Vd[b]) / 2 - cen)
    Vi2, Fi2 = inner.arrays(); Vr, Fr = rim.arrays()
    if len(Fr) == 0:
        return Vi2, Fi2
    return np.vstack([Vi2, Vr]), np.vstack([Fi2, Fr + len(Vi2)])


def put(dct, Vx, Fx):
    dct['v'] = [round(float(x), 5) for x in np.asarray(Vx).reshape(-1)]
    dct['f'] = [int(x) for x in np.asarray(Fx).reshape(-1)]
    return dct
