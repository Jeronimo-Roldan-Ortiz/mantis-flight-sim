#!/usr/bin/env python3
"""Find a single-hinge stowage for each gear leg that fits entirely inside the fuselage.

Strut stays pinned at its top; we search the stowed wheel position + twist, keep only poses
where tyre + strut sample points are inside the fuselage skin, and write the hinge back into model.js.
"""
import json, math, sys
import numpy as np

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'model.js'
txt = open(MODEL).read()
d = json.loads(txt[len('window.MANTIS_MODEL='):-2])
fus = [p for p in d['parts'] if p['name'] == 'Fuselage' and p['mat'] == 'body'][0]
V = np.array(fus['v']).reshape(-1, 3); F = np.array(fus['f']).reshape(-1, 3)

# --- half-width table hw(z, y) by slicing the fuselage triangles at z planes
zs = np.arange(-4.5, 4.6, 0.04); ys = np.arange(-0.95, 0.95, 0.02)
HW = np.full((len(zs), len(ys)), -1.0)
A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
for i, z0 in enumerate(zs):
    segs = []
    for P, Q in ((A, B), (B, C), (C, A)):
        m = (P[:, 2] - z0) * (Q[:, 2] - z0) < 0
        t = (z0 - P[m, 2]) / (Q[m, 2] - P[m, 2])
        segs.append(P[m] + (Q[m] - P[m]) * t[:, None])
    pts = np.vstack(segs)
    if len(pts) == 0:
        continue
    for j, y0 in enumerate(ys):
        sel = np.abs(pts[:, 1] - y0) < 0.015
        if sel.any():
            HW[i, j] = np.abs(pts[sel, 0]).max()

for i in range(len(zs)):                        # fill gaps between valid bins
    ok = HW[i] > 0
    if ok.sum() >= 2:
        idx = np.where(ok)[0]
        fill = np.interp(np.arange(len(ys)), idx, HW[i, idx])
        HW[i, idx[0]:idx[-1] + 1] = fill[idx[0]:idx[-1] + 1]

def inside_margin(p):
    """positive = inside by that much (m), negative = sticking out."""
    zi = np.clip(np.round((p[:, 2] - zs[0]) / 0.04).astype(int), 0, len(zs) - 1)
    yi = np.round((p[:, 1] - ys[0]) / 0.02).astype(int)
    out = np.full(len(p), -1.0)
    ok = (yi >= 0) & (yi < len(ys))
    hw = np.where(ok, HW[zi, np.clip(yi, 0, len(ys) - 1)], -1)
    out = np.where(hw > 0, hw - np.abs(p[:, 0]), -0.5)
    return out

BAY = d['meta'].get('bay')                      # weapons bay box: the wheels and struts must stay out of it

def bay_clearance(p):
    """min distance (m) of the points outside the weapons bay box; negative = inside it."""
    if not BAY:
        return 9.0
    m = 0.015
    dx = np.abs(p[:, 0]) - (BAY['x'] + m)
    dz = np.maximum(BAY['z0'] - m - p[:, 2], p[:, 2] - BAY['z1'] - m)
    return np.maximum(dx, dz).min()            # full-height column: the wells may not open into the bay doors

def rot(axis, ang):
    a = axis / np.linalg.norm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

def min_rot(u0, u1):
    c = np.cross(u0, u1); s = np.linalg.norm(c)
    if s < 1e-9:
        return np.eye(3)
    return rot(c, math.atan2(s, np.dot(u0, u1)))

def axis_angle(R):
    ang = math.acos(max(-1, min(1, (np.trace(R) - 1) / 2)))
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return ax / (np.linalg.norm(ax) + 1e-12), ang

for g in d['gear']:
    Dm = np.array(g['deployed']).reshape(4, 4).T
    Rd, td = Dm[:3, :3], Dm[:3, 3]
    wc_l = np.array(g['wheel']['center']); R_, W_ = g['wheel']['radius'], g['wheel']['width']
    wc = Rd @ wc_l + td
    leg = [m for m in g['meshes'] if not m['wheel']][0]
    lv = (np.array(leg['v']).reshape(-1, 3) @ Rd.T) + td
    c0 = lv.mean(0); _, _, vt = np.linalg.svd(lv - c0); ax_l = vt[0]          # strut axis by PCA
    if np.dot(ax_l, c0 - wc) < 0: ax_l = -ax_l
    proj = (lv - c0) @ ax_l
    top = c0 + ax_l * proj.max()                                              # centre of the strut's top end
    L = np.linalg.norm(wc - top); u0 = (wc - top) / L
    axle0 = Rd @ np.array([1.0, 0, 0])
    # sample points on tyre (rim circles at +-W/2 and tread) and on the strut, in deployed world coords
    th = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    perp1 = np.cross(axle0, u0); perp1 /= np.linalg.norm(perp1); perp2 = np.cross(axle0, perp1)
    tyre = np.array([wc + R_ * (math.cos(t) * perp1 + math.sin(t) * perp2) + s * W_ / 2 * axle0 for t in th for s in (-1, 0, 1)])
    strut = np.array([top + u0 * L * k for k in np.linspace(0.05, 0.75, 8)])
    pts0 = np.vstack([tyre, strut]) - top
    side = np.sign(top[0]) if g['side'] != 'C' else 1.0
    best = None

    def consider(zz, yy, sx, twd):
        nonlocal_best = None
        dz, dy = zz, yy - top[1]
        r2 = L * L - dz * dz - dy * dy
        if r2 < 0:
            return None
        x = top[0] + sx * math.sqrt(r2)
        u1 = np.array([x, yy, top[2] + dz]) - top; u1 /= np.linalg.norm(u1)
        R = rot(u1, math.radians(twd)) @ min_rot(u0, u1)
        p = pts0 @ R.T + top
        m = inside_margin(p).min()
        if g['side'] != 'C':
            m = min(m, (p[:len(tyre), 0] * side).min() - 0.02)        # stay on own side of the centreline
        m = min(m, bay_clearance(p))
        ax, ang = axis_angle(R)
        feasible = m >= 0.012
        cost = math.degrees(ang) + 70 * abs(ax[1]) + 25 * abs(math.radians(twd))
        score = (1e3 - cost) if feasible else m * 100
        return (score, m, R, ax, ang, p[:len(tyre)].mean(0), (zz, yy, sx, twd))

    for zz in np.arange(-1.6, 1.61, 0.04):
        for yy in np.arange(-0.75, 0.6, 0.03):
            for sx in (-1, 1):
                for twd in range(-90, 91, 15):
                    c = consider(zz, yy, sx, twd)
                    if c and (best is None or c[0] > best[0]):
                        best = c
    # local refinement around the best coarse pose (finer position + twist)
    for step in ((0.012, 0.01, 4.0), (0.004, 0.004, 1.5)):
        zz0, yy0, sx, tw0 = best[6]
        for zz in zz0 + np.arange(-3, 4) * step[0]:
            for yy in yy0 + np.arange(-3, 4) * step[1]:
                for twd in tw0 + np.arange(-4, 5) * step[2]:
                    c = consider(zz, yy, sx, twd)
                    if c and c[0] > best[0]:
                        best = c
    best = best[:6]
    score, m, R, ax, ang, wcs = best
    sw = None
    print(f"{g['name']} {g['side']}: strut top {top.round(3)} L={L:.2f}  best margin {m*100:.1f} cm  angle {math.degrees(ang):.0f} deg  axis {ax.round(2)}  stowed wheel {wcs.round(2)}")
    g['hinge'] = dict(pivot=[round(x, 5) for x in top], axis=[round(x, 6) for x in ax], angle=round(ang, 6),
                      fit_margin=round(float(m), 4))
    S = np.eye(4); S[:3, :3] = R; S[:3, 3] = top - R @ top
    g['stowed'] = [round(x, 5) for x in (S @ Dm).T.reshape(-1).tolist()]
    g['bayPoints'] = [round(x, 4) for x in wcs]
open(MODEL, 'w').write('window.MANTIS_MODEL=' + json.dumps(d, separators=(',', ':')) + ';\n')
