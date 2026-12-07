#!/usr/bin/env python3
"""Open the belly weapons bay of a model.js (after vsp2mesh.py + gearfit.py).

The bay box comes from the VSP 'Interior Storage' volume trimmed to the two internal Barracudas
(meta.bay, written by vsp2mesh.py). This script
  * cuts a clean rectangular opening in the fuselage skin (triangles clipped exactly at the bay planes),
  * turns the skin inside the opening into two doors hinged on their outboard edges, each with an inner
    primer face and edge thickness, separated from the opening by a 4 mm gap,
  * lines the bay: side / end walls following the cut edge up to the bay ceiling, frames, longerons
    and an ejector rack above each missile.
Usage: weaponbay.py model.js   (in place)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skincut import Builder, box, cut_opening, door_layers, fuselage, liner, load, put, save, skin_lookup  # noqa: E402

src = sys.argv[1]
d = load(src)
bay = d['meta'].get('bay')
if not bay:
    sys.exit('no meta.bay: run vsp2mesh.py first')
if bay.get('cut'):
    sys.exit('weapons bay already cut')
X, Z0, Z1, YTOP = bay['x'], bay['z0'], bay['z1'], bay['ytop']
GAP = 0.004                     # door-to-skin gap (m)
YCUT = YTOP                     # only skin below the bay ceiling is the belly
T_IN = 0.014                    # door thickness

fus = fuselage(d)
V0 = np.array(fus['v'], float).reshape(-1, 3)
F0 = np.array(fus['f'], int).reshape(-1, 3)
skin_y = skin_lookup(V0, F0, YCUT)
rect = (-X, X, Z0, Z1)
Vf, Ff, doors = cut_opening(V0, F0, rect, YCUT, GAP, {'R': (GAP / 2, X - GAP), 'L': (-X + GAP, -GAP / 2)})
sk = [skin_y(x, z) for x in (-X, 0, X) for z in np.linspace(Z0, Z1, 9)]
print(f'bay {2 * X:.2f} m wide, {Z1 - Z0:.2f} m long, ceiling y={YTOP:.3f}; belly skin y {min(sk):.3f} .. {max(sk):.3f}')

# ---------------------------------------------------------------- liner, frames, racks
lin = liner(Vf, rect, YCUT, YTOP)
frames = Builder()
nfr = max(3, int(round((Z1 - Z0) / 0.42)))
for z in np.linspace(Z0 + 0.06, Z1 - 0.06, nfr + 1):
    yb = max(skin_y(X - 0.02, z) or YTOP - 0.3, skin_y(-X + 0.02, z) or YTOP - 0.3) + 0.02
    box(frames, (0, YTOP - 0.016, z), (2 * X, 0.032, 0.022))                         # ceiling frame
    for s in (-1, 1):
        box(frames, (s * (X - 0.014), (yb + YTOP) / 2, z), (0.028, YTOP - yb, 0.022))  # wall frames
for s in (-1, 1):                                                                       # longerons at the wall tops
    box(frames, (s * (X - 0.03), YTOP - 0.03, (Z0 + Z1) / 2), (0.06, 0.06, Z1 - Z0 - 0.02))
box(frames, (0, YTOP - 0.022, (Z0 + Z1) / 2), (0.05, 0.044, Z1 - Z0 - 0.02))           # keel beam

for key in sorted({p['store'] for p in d['parts'] if p.get('internal')}):                # ejector racks
    pv = np.vstack([np.array(p['v']).reshape(-1, 3) for p in d['parts'] if p.get('store') == key and not p.get('deploy')])
    zmin, zmax = pv[:, 2].min(), pv[:, 2].max()
    xc = float(next(p['origin'] for p in d['parts'] if p.get('store') == key)[0])
    L = zmax - zmin
    mid = pv[(pv[:, 2] > zmin + 0.2 * L) & (pv[:, 2] < zmin + 0.6 * L) & (np.abs(pv[:, 0] - xc) < 0.03)]
    top = float(mid[:, 1].max())
    za, zb = zmin + 0.22 * L, zmin + 0.62 * L
    yb = top + 0.045
    box(frames, (xc, (yb + YTOP) / 2, (za + zb) / 2), (0.075, YTOP - yb, zb - za))      # rack body
    for z in (za + 0.12, zb - 0.12):
        box(frames, (xc, top + 0.022, z), (0.03, 0.045, 0.03))                         # ejector piston feet
        for s in (-1, 1):
            box(frames, (xc + s * 0.05, top + 0.012, z + 0.06), (0.05, 0.016, 0.022))   # sway braces
    clr = min((q[1] - (skin_y(q[0], q[2]) or -9)) for q in pv[::5])
    print(f'rack {key}: missile top y={top:.3f}; lowest point {clr * 100:.1f} cm above the closed doors')

# ---------------------------------------------------------------- doors
door_parts = []
for side, (Vd, Fd) in doors.items():
    hx = (1 if side == 'R' else -1) * (X - GAP)
    A = [hx, skin_y(hx, Z0 + GAP) + T_IN / 2, Z0 + GAP]
    B = [hx, skin_y(hx, Z1 - GAP) + T_IN / 2, Z1 - GAP]
    hinge = [round(float(x), 5) for x in A + B]
    Vi, Fi = door_layers(Vd, Fd, T_IN)
    door_parts.append(put(dict(name=f'Bay door {side}', type='Door', mat='body', side=side, bayDoor=side, hinge=hinge), Vd, Fd))
    door_parts.append(put(dict(name=f'Bay door {side} inner', type='Door', mat='bayin', side=side, bayDoor=side, hinge=hinge), Vi, Fi))
    print(f'door {side}: {len(Fd)} tris')

put(fus, Vf, Ff)
d['parts'].append(put(dict(name='Weapons bay', type='Bay', mat='bay', side='C'), *lin.arrays()))
d['parts'].append(put(dict(name='Weapons bay frames', type='Bay', mat='bayframe', side='C'), *frames.arrays()))
d['parts'] += door_parts
bay['cut'] = True
save(src, d)
print(f'wrote {src}')
