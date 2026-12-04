#!/usr/bin/env python3
"""Pack a model.js (from vsp2mesh.py + gearfit.py) into mantis.bin + mantis.json for the native app.

mantis.bin: float32 xyz positions and uint32 triangle indices, one block per mesh.
mantis.json: everything else (parts, control hinges, stores, gear hinges/frames, wheel data),
             with byte offsets into mantis.bin.
"""
import json, sys
import numpy as np

src, out_bin, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(src).read()
d = json.loads(txt[txt.index('=') + 1:].rstrip().rstrip(';'))

blob = bytearray()

def pack(v, f):
    global blob
    v = np.asarray(v, np.float32).reshape(-1, 3)
    f = np.asarray(f, np.uint32).reshape(-1)
    vo = len(blob); blob += v.tobytes()
    fo = len(blob); blob += f.tobytes()
    return dict(vOffset=vo, vCount=int(len(v)), iOffset=fo, iCount=int(len(f)))

parts = []
for p in d['parts']:
    meta = {k: p[k] for k in p if k not in ('v', 'f')}
    meta.update(pack(p['v'], p['f']))
    parts.append(meta)

gear = []
for g in d['gear']:
    meshes = []
    for m in g['meshes']:
        mm = {k: m[k] for k in m if k not in ('v', 'f')}
        mm.update(pack(m['v'], m['f']))
        meshes.append(mm)
    gear.append({**{k: g[k] for k in g if k != 'meshes'}, 'meshes': meshes})

open(out_bin, 'wb').write(bytes(blob))
json.dump(dict(meta=d['meta'], parts=parts, gear=gear), open(out_json, 'w'), separators=(',', ':'))
tris = sum(p['iCount'] for p in parts) // 3 + sum(m['iCount'] for g in gear for m in g['meshes']) // 3
print(f'wrote {out_bin} ({len(blob) / 1e6:.1f} MB), {len(parts)} parts, {len(gear)} gear units, {tris} triangles')
