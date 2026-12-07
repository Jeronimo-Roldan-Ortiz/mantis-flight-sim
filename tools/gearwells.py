#!/usr/bin/env python3
"""Open the main landing-gear wells of a model.js (after gearfit.py; run after weaponbay.py).

For each main gear the stowed wheel + strut footprint (plan view) becomes an opening in the lower fuselage skin,
clipped exactly at its planes. The skin inside it becomes the gear door (outer skin, primer inner face, edge
thickness), hinged on its outboard edge; the well behind it is lined up to just above the stowed wheel.
The footprint is written to each gear unit as `well` (the livery painter and the app read it).
Usage: gearwells.py model.js   (in place)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skincut import Builder, box, cut_opening, door_layers, fuselage, liner, load, put, save, skin_lookup  # noqa: E402

src = sys.argv[1]
d = load(src)
if d['meta'].get('gearwells'):
    sys.exit('gear wells already cut')
GAP, T_IN, M = 0.004, 0.012, 0.035
bay = d['meta'].get('bay')
fus = fuselage(d)


def halfwidth(V, F, z0, ys):
    """fuselage half-width at plane z=z0 for each y in ys (-1 where the section has no skin at that y)"""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    segs = []
    for P, Q in ((A, B), (B, C), (C, A)):
        m = (P[:, 2] - z0) * (Q[:, 2] - z0) < 0
        t = (z0 - P[m, 2]) / (Q[m, 2] - P[m, 2])
        segs.append(P[m] + (Q[m] - P[m]) * t[:, None])
    pts = np.vstack(segs)
    out = np.full(len(ys), -1.0)
    for i, y in enumerate(ys):
        m = np.abs(pts[:, 1] - y) < 0.035
        if m.any(): out[i] = np.abs(pts[m, 0]).max()
    ok = out > 0                                     # fill unsampled rows from their neighbours
    if ok.sum() >= 2: out = np.interp(ys, ys[ok], out[ok])
    return out


new_parts = []
for g in d['gear']:
    if g['name'].startswith('Front'):
        continue
    V0 = np.array(fus['v'], float).reshape(-1, 3)
    F0 = np.array(fus['f'], int).reshape(-1, 3)
    S = np.array(g['stowed']).reshape(4, 4).T
    P = np.vstack([np.array(m['v']).reshape(-1, 3) for m in g['meshes']])
    P = P @ S[:3, :3].T + S[:3, 3]
    x0, x1, z0, z1 = P[:, 0].min(), P[:, 0].max(), P[:, 2].min(), P[:, 2].max()
    piv = g['hinge']['pivot']
    if abs(z0 - piv[2]) < abs(z1 - piv[2]): z0 = max(z0, piv[2] + 0.11)      # the strut exit stays outside the door
    else: z1 = min(z1, piv[2] - 0.11)
    x0, x1, z0, z1 = x0 - M, x1 + M, z0 - M, z1 + M
    if bay:                                                                 # clear of the weapons bay doors
        e = bay['x'] + 0.025
        if x0 > 0: x0 = max(x0, e)
        if x1 < 0: x1 = min(x1, -e)
    # the fuselage is narrow at the belly and widest near the wing: keep the outboard edge inside the skin at every
    # station, and take the well up only as far as the skin is wide enough to enclose it
    ys = np.arange(-0.8, 0.9, 0.02)
    hws = [halfwidth(V0, F0, z, ys) for z in np.linspace(z0, z1, 7)]
    xo = min(max(abs(x0), abs(x1)), min(h.max() for h in hws) - 0.03)
    if x1 > 0: x1 = xo
    else: x0 = -xo
    outer = x1 if x1 > 0 else x0
    ytop = float(P[:, 1].max()) + 0.03
    for h in hws:
        wide = np.where((h >= xo + 0.01) & (ys > -0.3))[0]
        if len(wide): ytop = min(ytop, float(ys[wide].max()) - 0.02)
    rect = (x0, x1, z0, z1)
    skin_y = skin_lookup(V0, F0, ytop)
    Vf, Ff, doors = cut_opening(V0, F0, rect, ytop, GAP, {'door': (x0 + GAP, x1 - GAP)})
    Vd, Fd = doors['door']
    put(fus, Vf, Ff)
    # liner + two frames
    lin = liner(Vf, rect, ytop, ytop)
    fr = Builder()
    for z in (z0 + 0.25 * (z1 - z0), z0 + 0.7 * (z1 - z0)):
        box(fr, ((x0 + x1) / 2, ytop - 0.015, z), (x1 - x0, 0.03, 0.02))
    # hinge on the outboard edge at the skin
    ho = outer - np.sign(outer) * GAP
    ya, yb = skin_y(ho, z0 + GAP), skin_y(ho, z1 - GAP)
    if ya is None or yb is None:                     # outboard edge on a steep side: take the door's own outboard rim
        rim = Vd[np.abs(Vd[:, 0] - ho) < 0.01]
        ya = yb = float(rim[:, 1].mean()) if len(rim) else float(Vd[:, 1].max())
    hinge = [round(float(v), 5) for v in (ho, ya + T_IN / 2, z0 + GAP, ho, yb + T_IN / 2, z1 - GAP)]
    Vi, Fi = door_layers(Vd, Fd, T_IN)
    side = g['side']
    new_parts.append(put(dict(name=f'Gear door {side}', type='Door', mat='bodydoor', side=side, gearDoor=side, hinge=hinge), Vd, Fd))
    new_parts.append(put(dict(name=f'Gear door {side} inner', type='Door', mat='bayin', side=side, gearDoor=side, hinge=hinge), Vi, Fi))
    lv, lf = lin.arrays(); fv, ff = fr.arrays()
    new_parts.append(put(dict(name=f'Gear well {side}', type='Bay', mat='bay', side=side), np.vstack([lv, fv]), np.vstack([lf, ff + len(lv)])))
    g['well'] = dict(x0=round(float(x0), 4), x1=round(float(x1), 4), z0=round(float(z0), 4), z1=round(float(z1), 4))
    print(f'{g["name"]} {side}: well x {x0:.3f}..{x1:.3f} z {z0:.3f}..{z1:.3f} up to y {ytop:.3f}; door {len(Fd)} tris, hinge x={ho:.3f}')

d['parts'] += new_parts
d['meta']['gearwells'] = True
save(src, d)
print(f'wrote {src}')
