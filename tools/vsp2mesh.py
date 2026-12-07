#!/usr/bin/env python3
"""
vsp2mesh.py — rebuild an OpenVSP .vsp3 model as triangle meshes (no OpenVSP install needed).

Supports the geometry types used by MT4.vsp3:
  Fuselage (Point / Circle / Ellipse / SuperEllipse / RoundedRect / EditCurve sections,
            Hermite skinning from the per-section angle/strength parameters)
  Wing     (NACA 4-series / 6-series / 16-series / file airfoils, sweep, dihedral, twist)
  Custom   (Duct, Cone and Box scripts), Pod, Ellipsoid, Gear (tyres)

Output: a JS file that sets window.MANTIS_MODEL = {parts:[...], ...} in three.js space
(meters, +X right, +Y up, -Z forward), plus a validation report against the BBoxes in the file.

usage: python3 vsp2mesh.py MT4.vsp3 ../model.js
"""
import sys, json, math
import xml.etree.ElementTree as ET
import numpy as np

FT = 0.3048
import os
DETAIL = float(os.environ.get('MANTIS_DETAIL', '1'))   # tessellation multiplier (2 = native app)
DI = lambda n: max(4, int(round(n * DETAIL / 4)) * 4)        # keep multiples of 4 (quarter-curve sampling)
DEG = math.pi / 180

# ----------------------------------------------------------------------------- xml helpers
def pv(el, tag, default=0.0):
    if el is None:
        return default
    e = el.find(tag)
    return float(e.get('Value')) if e is not None and e.get('Value') is not None else default

def pvals(el):
    return {c.tag: float(c.get('Value')) for c in el if c.get('Value') is not None} if el is not None else {}

def floats(text):
    return [float(t) for t in text.replace('\n', ' ').split(',') if t.strip()]

# ----------------------------------------------------------------------------- matrices
def rx(a):
    c, s = math.cos(a * DEG), math.sin(a * DEG)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def ry(a):
    c, s = math.cos(a * DEG), math.sin(a * DEG)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rz(a):
    c, s = math.cos(a * DEG), math.sin(a * DEG)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def geom_matrix(pc):
    """OpenVSP ComposeModelMatrix: translate, then rotateX, rotateY, rotateZ (post-multiplied)."""
    xf = pc.find('XForm')
    t = np.array([pv(xf, 'X_Location'), pv(xf, 'Y_Location'), pv(xf, 'Z_Location')])
    R = rx(pv(xf, 'X_Rotation')) @ ry(pv(xf, 'Y_Rotation')) @ rz(pv(xf, 'Z_Rotation'))
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M

def apply(M, pts):
    return pts @ M[:3, :3].T + M[:3, 3]

# ----------------------------------------------------------------------------- 2D section curves
# Every closed curve is sampled with the OpenVSP quarter convention: u=0 right (+x),
# u=.25 bottom, u=.5 left, u=.75 top, so sections line up for lofting.

def quarter_thetas(n):
    u = np.arange(n) / n
    return u, -2 * math.pi * u

def ray_sample(poly, thetas):
    """Intersect rays from the origin at the given angles with a closed star-shaped polyline."""
    out = []
    P = np.vstack([poly, poly[:1]])
    for th in thetas:
        d = np.array([math.cos(th), math.sin(th)])
        best = None
        for a, b in zip(P[:-1], P[1:]):
            e = b - a
            M = np.array([[d[0], -e[0]], [d[1], -e[1]]])
            det = np.linalg.det(M)
            if abs(det) < 1e-12:
                continue
            t, s = np.linalg.solve(M, a)
            if t >= 0 and -1e-9 <= s <= 1 + 1e-9 and (best is None or t < best):
                best = t
        out.append(d * (best or 0))
    return np.array(out)

def naca4(x, t, m=0.0, p=0.4, sharp=True):
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 -
                  (0.1036 if sharp else 0.1015) * x**4)
    if m <= 0 or p <= 0:
        return x, yt, x, -yt
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2))
    dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x))
    th = np.arctan(dyc)
    return x - yt * np.sin(th), yc + yt * np.cos(th), x + yt * np.sin(th), yc - yt * np.cos(th)

AIRFOIL_TYPES = {7, 8, 12, 13, 15, 16, 17, 18}

def airfoil_loop(ctype, p, curve_root, na):
    """Closed airfoil loop in chord units: TE -> upper -> LE -> lower -> TE (2*na-1 points)."""
    beta = np.linspace(0, math.pi, na)
    x = 0.5 * (1 - np.cos(beta))                     # LE..TE cosine spacing
    tc = p.get('ThickChord', 0.1)
    if ctype == 12:
        fa = curve_root.find('.//FileAirfoil')
        up = np.array(floats(fa.find('UpperPnts').text)).reshape(-1, 3)
        lo = np.array(floats(fa.find('LowerPnts').text)).reshape(-1, 3)
        base = p.get('BaseThickChord', tc) or tc
        k = tc / base if base > 0 else 1
        yu = np.interp(x, up[:, 0], up[:, 1]) * k
        yl = np.interp(x, lo[:, 0], lo[:, 1]) * k
        xu = xl = x
    else:
        m = p.get('Camber', 0.0) if ctype == 7 else 0.0
        pp = p.get('CamberLoc', 0.4)
        xu, yu, xl, yl = naca4(x, tc, m, pp, p.get('SharpTEFlag', 1) > 0.5)
    if p.get('Invert', 0) > 0.5:
        xu, yu, xl, yl = xl, -yl, xu, -yu
    upper = np.stack([xu, yu], 1)[::-1]              # TE -> LE
    lower = np.stack([xl, yl], 1)[1:]                # LE -> TE
    return np.vstack([upper, lower])

class Curve:
    """A sampled section curve. pts: (n,2). is_point: degenerate. kind: 'closed'|'airfoil'."""
    def __init__(self, pts, is_point=False, kind='closed', area=None):
        self.pts, self.is_point, self.kind, self.area = pts, is_point, kind, area

def section_curve(inner_xsec, n, na=28):
    """inner_xsec = the <XSec> element that holds <XSecCurve>."""
    cr = inner_xsec.find('XSecCurve')
    ctype = int(cr.find('XSecCurve/Type').text)
    pc = cr.find('ParmContainer')
    p = pvals(pc.find('XSecCurve'))
    scale = p.get('Scale', 1.0)
    u, th = quarter_thetas(n)

    if ctype in AIRFOIL_TYPES:
        chord = p.get('Chord', 1.0) * scale
        loop = airfoil_loop(ctype, p, cr, na) * chord
        return Curve(loop, chord <= 1e-9, 'airfoil')

    if ctype == 0:                                    # point
        return Curve(np.zeros((n, 2)), True, area=p.get('Area'))
    if ctype == 1:                                    # circle
        r = p.get('Circle_Diameter', 1) / 2
        pts = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    elif ctype == 2:                                  # ellipse
        a, b = p.get('Ellipse_Width', 1) / 2, p.get('Ellipse_Height', 1) / 2
        pts = np.stack([a * np.cos(th), b * np.sin(th)], 1)
    elif ctype == 3:                                  # super ellipse
        a, b = p.get('Super_Width', 1) / 2, p.get('Super_Height', 1) / 2
        m, nn = p.get('Super_M', 2), p.get('Super_N', 2)
        mb, nb = (m, nn) if p.get('Super_TopBotSym', 1) > 0.5 else (p.get('Super_M_bot', m), p.get('Super_N_bot', nn))
        c, s = np.cos(th), np.sin(th)
        M_ = np.where(s < 0, mb, m)
        N_ = np.where(s < 0, nb, nn)
        x = a * np.sign(c) * np.abs(c) ** (2 / M_)
        y = b * np.sign(s) * np.abs(s) ** (2 / N_)
        pts = np.stack([x, y], 1)
    elif ctype == 4:                                  # rounded rectangle
        w, h = p.get('RoundedRect_Width', 1) / 2, p.get('RoundedRect_Height', 1) / 2
        r = min(p.get('RoundRectXSec_Radius', p.get('RoundedRect_Radius', 0.0)), w, h)
        poly = []
        for cx, cy, a0 in [(w - r, -(h - r), -90), (-(w - r), -(h - r), -180), (-(w - r), h - r, 90), (w - r, h - r, 0)]:
            pass
        # build CCW boundary then sample by ray
        corners = [(w - r, h - r, 0), (-(w - r), h - r, 90), (-(w - r), -(h - r), 180), (w - r, -(h - r), 270)]
        for cx, cy, a0 in corners:
            for k in range(9):
                a = (a0 + k * 90 / 8) * DEG
                poly.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        pts = ray_sample(np.array(poly), th)
    elif ctype == 11:                                 # edit curve
        npts = int(cr.find('EditCurveXSec/NumPts').text)
        W, H = p.get('Width', 1), p.get('Height', 1)
        X = np.array([p[f'X_{i}'] for i in range(npts)]) * W
        Y = np.array([p[f'Y_{i}'] for i in range(npts)]) * H
        U = np.array([p[f'U_{i}'] for i in range(npts)])
        ctyp = int(p.get('CurveType', 2))
        pts = []
        if ctyp == 2:                                 # cubic bezier
            for uu in u:
                j = min(int(np.searchsorted(U[::3], uu, side='right')) - 1, (npts - 1) // 3 - 1)
                j = max(j, 0)
                u0, u1 = U[3 * j], U[3 * j + 3]
                t = (uu - u0) / (u1 - u0) if u1 > u0 else 0
                P0, P1, P2, P3 = [np.array([X[3 * j + k], Y[3 * j + k]]) for k in range(4)]
                mt = 1 - t
                pts.append(mt**3 * P0 + 3 * mt * mt * t * P1 + 3 * mt * t * t * P2 + t**3 * P3)
        else:                                         # linear (pchip approximated as linear)
            for uu in u:
                pts.append([np.interp(uu, U, X), np.interp(uu, U, Y)])
        pts = np.array(pts)
    else:
        print(f'  ! unsupported curve type {ctype}, using unit circle', file=sys.stderr)
        pts = np.stack([np.cos(th), np.sin(th)], 1) * 0.5

    pts = pts * scale
    th0 = p.get('Theta', 0.0)
    if th0:
        c, s = math.cos(th0 * DEG), math.sin(th0 * DEG)
        pts = pts @ np.array([[c, s], [-s, c]])
    return Curve(pts, False, area=p.get('Area'))

def poly_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

# ----------------------------------------------------------------------------- mesh container
class Mesh:
    def __init__(self):
        self.v, self.f = [], []

    def add_grid(self, G, wrap=True, cap0=False, cap1=False):
        """G: (rows, cols, 3). Quads between consecutive rows; cols wrap if closed."""
        rows, cols = G.shape[:2]
        base = len(self.v)
        self.v.extend(G.reshape(-1, 3).tolist())
        ncol = cols if wrap else cols - 1
        for i in range(rows - 1):
            for j in range(ncol):
                a = base + i * cols + j
                b = base + i * cols + (j + 1) % cols
                c = base + (i + 1) * cols + (j + 1) % cols
                d = base + (i + 1) * cols + j
                self.f.append((a, b, c))
                self.f.append((a, c, d))
        for cap, row in ((cap0, 0), (cap1, rows - 1)):
            if cap:
                ring = G[row]
                if np.ptp(ring, axis=0).max() < 1e-6:
                    continue
                ctr = ring.mean(0)
                ci = len(self.v)
                self.v.append(ctr.tolist())
                for j in range(cols if wrap else cols - 1):
                    self.f.append((ci, base + row * cols + j, base + row * cols + (j + 1) % cols))

    def add(self, other):
        base = len(self.v)
        self.v.extend(other.v)
        self.f.extend([(a + base, b + base, c + base) for a, b, c in other.f])

    def arr(self):
        return np.array(self.v, float), np.array(self.f, int)

def orient_outward(v, f):
    """Flip winding if the signed volume is negative (closed-ish surfaces)."""
    if len(f) == 0:
        return f
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol = np.einsum('ij,ij->i', a, np.cross(b, c)).sum()
    return f[:, ::-1] if vol < 0 else f

# ----------------------------------------------------------------------------- fuselage
SIDES = ['Right', 'Bottom', 'Left', 'Top']            # at u = 0, .25, .5, .75

def skin_side_values(d, lr):
    """Return per-side (angle, strength, angle_set, strength_set) for side L or R, honoring sym flags."""
    vals = {}
    for s in ['Top', 'Right', 'Bottom', 'Left']:
        src = s
        if d.get('AllSym', 0) > 0.5:
            src = 'Top'
        elif s == 'Bottom' and d.get('TBSym', 0) > 0.5:
            src = 'Top'
        elif s == 'Left' and d.get('RLSym', 0) > 0.5:
            src = 'Right'
        def g(q):
            side = lr
            if lr == 'R' and d.get(f'{src}LR{q}Eq', 0) > 0.5:
                side = 'L'
            return d.get(f'{src}{side}{q}', 0.0), d.get(f'{src}{side}{q}Set', 0.0) > 0.5
        a, aset = g('Angle')
        st, sset = g('Strength')
        vals[s] = (a, st, aset, sset)
    return vals

def interp_sides(vals, u, idx):
    keys = SIDES + ['Right']
    q = (u % 1.0) * 4
    k = np.floor(q).astype(int)
    t = q - k
    arr = np.array([vals[s][idx] for s in keys], float)
    return arr[k] * (1 - t) + arr[k + 1] * t

def build_fuselage(g, n):
    fg = g.find('FuselageGeom')
    pc = g.find('ParmContainer')
    L = pv(pc.find('Design'), 'Length', 1.0)
    secs = []
    for xs in fg.find('XSecSurf').findall('XSec'):
        d = pvals(xs.find('ParmContainer/XSec'))
        crv = section_curve(xs.find('XSec'), n)
        if crv.kind == 'airfoil':                      # airfoil-shaped fuselage section: centre it
            pts = crv.pts.copy()
            pts[:, 0] -= pts[:, 0].mean()
            # resample to n points
            idx = np.linspace(0, len(pts) - 1, n).astype(int)
            crv = Curve(pts[idx], crv.is_point)
        if crv.area and not crv.is_point and crv.area > 1e-6:
            a = poly_area(crv.pts)
            if abs(a - crv.area) / crv.area > 0.12:
                print(f'    area check {pc.find("Name").text}: mine {a:.3f} vsp {crv.area:.3f}', file=sys.stderr)
        c = np.array([d.get('XLocPercent', 0), d.get('YLocPercent', 0), d.get('ZLocPercent', 0)]) * L
        R = rx(d.get('XRotate', 0)) @ ry(d.get('YRotate', 0)) @ rz(d.get('ZRotate', 0))
        local = np.stack([np.zeros(n), crv.pts[:, 0], crv.pts[:, 1]], 1)
        P = local @ R.T + c
        secs.append(dict(P=P, R=R, c=c, crv=crv, L=skin_side_values(d, 'L'), Rv=skin_side_values(d, 'R'), d=d))

    u = np.arange(n) / n
    # in-plane radial direction per section (point sections borrow a neighbour's)
    for i, s in enumerate(secs):
        pts = s['crv'].pts
        if s['crv'].is_point:
            nb = secs[i + 1] if i + 1 < len(secs) and not secs[i + 1]['crv'].is_point else secs[i - 1]
            pts = nb['crv'].pts
        ctr = pts.mean(0)
        r = pts - ctr
        nr = np.linalg.norm(r, axis=1, keepdims=True)
        s['rad'] = np.where(nr > 1e-9, r / np.maximum(nr, 1e-9), 0)

    def tangent(i, side, seglen):
        s = secs[i]
        vals = s['L'] if side == 'L' else s['Rv']
        ang = interp_sides(vals, u, 0)
        st = interp_sides(vals, u, 1)
        aset = vals['Top'][2]
        if not aset:                                  # automatic (Catmull-Rom style)
            a = secs[max(i - 1, 0)]['P']
            b = secs[min(i + 1, len(secs) - 1)]['P']
            return (b - a) / (2 if 0 < i < len(secs) - 1 else 1)
        dloc = np.stack([np.cos(ang * DEG), np.sin(ang * DEG) * s['rad'][:, 0], np.sin(ang * DEG) * s['rad'][:, 1]], 1)
        return (dloc @ s['R'].T) * (st * seglen)[:, None]

    rows = []
    for i in range(len(secs) - 1):
        A, B = secs[i]['P'], secs[i + 1]['P']
        seglen = np.linalg.norm(secs[i + 1]['c'] - secs[i]['c']) or np.linalg.norm(B - A, axis=1).mean()
        m0 = tangent(i, 'R', seglen)
        m1 = tangent(i + 1, 'L', seglen)
        linear = np.abs(m0).max() < 1e-9 and np.abs(m1).max() < 1e-9
        ns = 1 if linear else DI(8)
        for k in range(ns + (1 if i == len(secs) - 2 else 0)):
            t = k / ns
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            rows.append(h00 * A + h10 * m0 + h01 * B + h11 * m1)
    G = np.array(rows)
    ec = pc.find('EndCap')
    m = Mesh()
    m.add_grid(G, True, pv(ec, 'CapUMinOption') > 0, pv(ec, 'CapUMaxOption') > 0)
    return m

# ----------------------------------------------------------------------------- wing
# Control surfaces (from the VSP sub-surfaces "Flaps", "Ailerons", "Ruddervator"), expressed as
# (section index, span fraction from, span fraction to, hinge x/c).
CONTROLS = {
    'Main Wing': [('flap', 1, 0.10, 0.52, 0.74), ('aileron', 1, 0.55, 0.96, 0.74)],
    'V Tail':    [('ruddervator', 1, 0.10, 0.94, 0.68)],
}

def wing_sections(g, na):
    xss = g.find('WingGeom/XSecSurf').findall('XSec')
    secs = []
    le = np.zeros(3)
    for i, xs in enumerate(xss):
        d = pvals(xs.find('ParmContainer/XSec'))
        cr = xs.find('XSec/XSecCurve')
        ctype = int(cr.find('XSecCurve/Type').text)
        p = pvals(cr.find('ParmContainer/XSecCurve'))
        if i > 0:
            b, c0, c1 = d['Span'], d['Root_Chord'], d['Tip_Chord']
            sl = d.get('Sweep_Location', 0)
            dx = b * math.tan(d.get('Sweep', 0) * DEG) + sl * (c0 - c1)
            dih = d.get('Dihedral', 0) * DEG
            le = le + np.array([dx, b * math.cos(dih), b * math.sin(dih)])
        if ctype not in AIRFOIL_TYPES:
            print(f'  ! non-airfoil wing section type {ctype}', file=sys.stderr)
        secs.append(dict(le=le.copy(), chord=d.get('Tip_Chord', 1.0), twist=d.get('Twist', 0.0),
                         tloc=d.get('Twist_Location', 0.25), ctype=ctype, p=p, cr=cr))
    return secs

def airfoil_xy(sec, xs):
    """upper/lower y (chord units) at chord stations xs for this section's airfoil."""
    na = 81
    loop = airfoil_loop(sec['ctype'], sec['p'], sec['cr'], na)
    up = loop[:na][::-1]          # LE->TE
    lo = loop[na - 1:]            # LE->TE
    return np.interp(xs, up[:, 0], up[:, 1]), np.interp(xs, lo[:, 0], lo[:, 1])

def wing_station(secs, s, x0, x1, nx):
    """Closed loop (TE-ish x1 -> upper -> x0 -> lower -> x1) at continuous section coordinate s."""
    i = min(int(math.floor(s)), len(secs) - 2)
    t = s - i
    A, B = secs[i], secs[i + 1]
    beta = np.linspace(0, math.pi, nx)
    xs = x0 + (x1 - x0) * 0.5 * (1 - np.cos(beta)) if x0 == 0 else np.linspace(x0, x1, nx)
    yuA, ylA = airfoil_xy(A, xs)
    yuB, ylB = airfoil_xy(B, xs)
    yu, yl = yuA * (1 - t) + yuB * t, ylA * (1 - t) + ylB * t
    chord = A['chord'] * (1 - t) + B['chord'] * t
    le = A['le'] * (1 - t) + B['le'] * t
    tw = (A['twist'] * (1 - t) + B['twist'] * t) * DEG
    tl = A['tloc'] * (1 - t) + B['tloc'] * t
    k0 = 1 if x0 == 0 else 0                        # LE point is shared; a hinge face is not
    x = np.concatenate([xs[::-1], xs[k0:]]) * chord
    z = np.concatenate([yu[::-1], yl[k0:]]) * chord
    xt = tl * chord
    xr = xt + (x - xt) * math.cos(tw) + z * math.sin(tw)
    zr = z - (x - xt) * math.sin(tw)
    return np.stack([le[0] + xr, np.full_like(xr, le[1]), le[2] + zr], 1)

def wing_patch(secs, s0, s1, x0, x1, nx, ns=2):
    G = np.array([wing_station(secs, s0 + (s1 - s0) * k / (ns - 1), x0, x1, nx) for k in range(ns)])
    m = Mesh()
    m.add_grid(G, True)
    for row in (0, ns - 1):                         # end caps: strips between upper and lower
        base = len(m.v)
        ring = G[row]
        m.v.extend(ring.tolist())
        k = len(ring)
        for j in range(k // 2):
            a2, b3 = j + 1, k - 2 - j
            if a2 >= b3:
                break
            m.f.append((base + j, base + a2, base + k - 1 - j))
            m.f.append((base + a2, base + b3, base + k - 1 - j))
    return m

def build_wing(g, na=28):
    """Returns (fixed_mesh, [ (kind, mesh, hingeA, hingeB) ... ]) in wing-local coordinates."""
    name = g.find('ParmContainer/Name').text
    secs = wing_sections(g, na)
    ctrls = CONTROLS.get(name, [])
    fixed = Mesh()
    movers = []
    for i in range(1, len(secs)):
        cs = sorted([c for c in ctrls if c[1] == i], key=lambda c: c[2])
        cuts = [0.0]
        for c in cs:
            cuts += [c[2], c[3]]
        cuts.append(1.0)
        for k in range(len(cuts) - 1):
            a, b = cuts[k], cuts[k + 1]
            if b - a < 1e-6:
                continue
            ctrl = next((c for c in cs if abs(c[2] - a) < 1e-9 and abs(c[3] - b) < 1e-9), None)
            s0, s1 = i - 1 + a, i - 1 + b
            if ctrl is None:
                fixed.add(wing_patch(secs, s0, s1, 0.0, 1.0, na))
            else:
                h = ctrl[4]
                fixed.add(wing_patch(secs, s0, s1, 0.0, h, na))
                NXC = DI(8)
                mv = wing_patch(secs, s0, s1, h, 1.0, NXC)
                # hinge line: mid-thickness point at x/c = h at both span ends.
                # station layout: upper 1..h (indices 0..7), lower h..1 (indices 8..15)
                ends = []
                for s in (s0, s1):
                    st = wing_station(secs, s, h, 1.0, NXC)
                    ends.append((st[NXC - 1] + st[NXC]) / 2)
                movers.append((ctrl[0], mv, ends[0], ends[1]))
    return fixed, movers

# ----------------------------------------------------------------------------- simple solids
def revolve(profile_x, profile_r, n=32, cap0=False, cap1=False):
    th = -2 * math.pi * np.arange(n) / n
    G = np.array([[[x, r * math.cos(t), r * math.sin(t)] for t in th] for x, r in zip(profile_x, profile_r)])
    m = Mesh()
    m.add_grid(G, True, cap0, cap1)
    return m

def build_custom(g):
    cg = g.find('CustomGeom')
    mod = cg.find('ScriptFileModule').text
    p = pvals(cg)
    if mod == 'Duct':
        r, c, tc = p['Width'] / 2, p['Chord'], p['ThickChord']
        xs = np.linspace(-c / 2, c / 2, 12)
        if tc < 0.02:                                 # thin tube (gear legs): give it a little body
            return revolve(xs, np.full_like(xs, r), DI(20), True, True)
        x = xs / c + 0.5
        yt = 5 * tc * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4) * c
        m = revolve(xs, r + yt, DI(32))
        m.add(revolve(xs[::-1], (r - yt)[::-1], DI(32)))
        return m
    if mod == 'Cone':
        h, dia = p['Height'], p['Diameter']
        return revolve(np.array([0, 0, h]), np.array([0, dia / 2, 0]), 32)
    if mod == 'Box':
        Lb, W, H = p['Length'], p['Width'] / 2, p['Height'] / 2
        v = np.array([[x, y, z] for x in (0, Lb) for y in (-W, W) for z in (-H, H)])
        m = Mesh()
        m.v = v.tolist()
        q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for a, b, c, d in q:
            m.f += [(a, b, c), (a, c, d)]
        return m
    print(f'  ! unknown custom module {mod}', file=sys.stderr)
    return Mesh()

def build_pod(g):
    d = pvals(g.find('ParmContainer/Design'))
    L, fr = d['Length'], d.get('FineRatio', 10)
    R = L / fr / 2
    t = np.linspace(0, 1, 24)
    r = R * np.sin(np.pi * t) ** 0.6
    return revolve(t * L, r, 28)

def build_ellipsoid(g):
    d = pvals(g.find('ParmContainer/Design'))
    a, b, c = d['A_Radius'], d['B_Radius'], d['C_Radius']
    t = np.linspace(0, math.pi, 16)
    m = revolve(a - a * np.cos(t), np.sin(t), 24)
    v = np.array(m.v)
    v[:, 1] *= b
    v[:, 2] *= c
    m.v = v.tolist()
    return m

def revolve_y(profile, n=40):
    """Revolve a closed (r, y) profile about the local Y axle."""
    th = 2 * math.pi * np.arange(n) / n
    G = np.array([[[r * math.cos(t), y, r * math.sin(t)] for (r, y) in profile] for t in th])
    G = np.transpose(G, (1, 0, 2))                    # rows = profile points, cols = around the axle
    m = Mesh()
    m.add_grid(G, True)
    # close the profile loop (last row -> first row)
    base = 0
    rows, cols = G.shape[:2]
    for j in range(cols):
        a_ = (rows - 1) * cols + j
        b_ = (rows - 1) * cols + (j + 1) % cols
        m.f.append((a_, b_, (j + 1) % cols))
        m.f.append((a_, (j + 1) % cols, j))
    return m

def build_tire(g):
    """Tyre (squarish super-ellipse section) + rim/hub, axle along local Y, centred at origin."""
    p = pvals(g.find('.//Tire'))
    D = p.get('DGModel', p.get('DiameterModel', 1.3))
    W = p.get('WGModel', p.get('WidthModel', 0.7))
    R = D / 2
    rr = max(p.get('DrimModel', D * 0.35) / 2, R * 0.42)
    rc, a, b = (R + rr) / 2, (R - rr) / 2, W / 2
    sec = []
    NS = DI(28)
    for k in range(NS):
        t = 2 * math.pi * k / NS
        c, s_ = math.cos(t), math.sin(t)
        sec.append((rc + a * np.sign(c) * abs(c) ** 0.55, b * np.sign(s_) * abs(s_) ** 0.45))
    tyre = revolve_y(sec, DI(44))
    wr = b * 0.78
    hub_prof = [(0.001, -wr * 0.55), (rr * 0.32, -wr * 0.62), (rr * 0.42, -wr * 0.5), (rr * 0.9, -wr * 0.55),
                (rr * 1.01, -wr), (rr * 1.01, wr), (rr * 0.9, wr * 0.55), (rr * 0.42, wr * 0.5),
                (rr * 0.32, wr * 0.62), (0.001, wr * 0.55)]
    hub = revolve_y(hub_prof, DI(32))
    return tyre, hub, p

# ----------------------------------------------------------------------------- main
MATERIAL_COLORS = {
    'Default': 'body', 'Obsidian': 'black', 'Black': 'black', 'Custom': 'yellow', 'Custom1': 'black',
    'Dark Grey': 'nozzle', 'Black Rubber': 'tyre', 'Red Rubber': 'strut', 'Aluminum': 'duct',
    'Brass': 'duct', 'Red Plastic': 'body', 'Interior Storage': 'body', 'FlameRed': 'body',
}
STORE_NAMES = {'Baracuda 3 +4', 'Baracuda 5 + 6', 'Baracuda 1', 'Baracuda 2'}
INTERNAL_STORES = {'Baracuda 1', 'Baracuda 2'}          # carried side by side in the belly weapons bay ('Interior Storage')
SKIP_NAMES = {'Interior Storage', 'Avionics Bay', 'Fuel Tank', 'Wing Fuel Tanks', 'Additional Fuel Tank',
              'AE3007', 'PropGeom', 'Nose Sensors'}
S_MIRROR = np.diag([1.0, -1.0, 1.0])
P3 = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)      # vsp (x aft, y right, z up) -> three (x right, y up, z aft)

def main(src, dst, cg_x=14.9, cg_z=2.2):
    root = ET.parse(src).getroot()
    geoms = root.find('Vehicle').findall('Geom')
    by_id = {g.find('ParmContainer/ID').text: g for g in geoms}
    cg = np.array([cg_x, 0.0, cg_z])

    def to3(v):                                     # world vsp feet -> three metres
        return ((np.asarray(v) - cg) * FT) @ P3.T

    def mat3(M):                                    # vsp 4x4 (local->world) -> three 4x4 for locals in three units
        R = P3 @ M[:3, :3] @ P3.T
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = FT * (P3 @ (M[:3, 3] - cg))
        return T

    def local3(v):                                  # local vsp feet -> local three metres
        return (np.asarray(v) * FT) @ P3.T

    def parent(g):
        pid = g.find('GeomBase/ParentID').text
        return by_id.get(pid)

    def ancestors(g):
        out, a = [], parent(g)
        while a is not None:
            out.append(a)
            a = parent(a)
        return out

    def nm(g):
        return g.find('ParmContainer/Name').text

    parts, report, gears = [], [], {}
    ntri = 0

    def emit(name, tn, mat, v3, f, side, **extra):
        nonlocal ntri
        ntri += len(f)
        parts.append(dict(name=name, type=tn, mat=mat, side=side,
                          v=[round(x, 4) for x in np.asarray(v3).reshape(-1).tolist()],
                          f=np.asarray(f).reshape(-1).tolist(), **extra))

    for g in geoms:
        pc = g.find('ParmContainer')
        gid, name = pc.find('ID').text, nm(g)
        tn = g.find('GeomBase/TypeName').text
        sl = floats(g.find('Geom/Set_List').text)
        anc = ancestors(g)
        chain = [g] + anc
        store_root = next((x for x in chain if nm(x) in STORE_NAMES), None)
        deploy_wing = store_root is not None and 'deployed main wing' in name
        if (sl[1] < 0.5 and not deploy_wing) or name in SKIP_NAMES or any(nm(a) in SKIP_NAMES for a in anc):
            continue
        # a Gear geom is stowed only by its own name; a leg is stowed if its gear parent is
        is_stowed = 'stowed' in name.lower() or (tn != 'Gear' and any('stowed' in nm(a).lower() for a in anc[:1]))
        mat = MATERIAL_COLORS.get(g.find('Material/Name').text, 'body')
        M = geom_matrix(pc)
        bb = pc.find('BBox')
        size = max(pv(bb, 'X_Len'), pv(bb, 'Y_Len'), pv(bb, 'Z_Len'))
        n = DI(64) if size > 10 else DI(40) if size > 2 else DI(24)
        movers, hub, tyre = [], None, None
        if tn == 'Fuselage':
            m = build_fuselage(g, n)
        elif tn == 'Wing':
            m, movers = build_wing(g, DI(32) if size > 8 else DI(16))
        elif tn in ('Custom', 'Box') and g.find('CustomGeom') is not None:
            m = build_custom(g)
        elif tn == 'Pod':
            m = build_pod(g)
        elif tn == 'Ellipsoid':
            m = build_ellipsoid(g)
        elif tn == 'Gear':
            m, hub, tyre = build_tire(g)
            rs = tyre.get('StaticRadiusModel', 0.53)
            for mm in (m, hub):                     # gear origin is the ground contact point
                vv = np.array(mm.v)
                vv[:, 2] += rs
                mm.v = vv.tolist()
        else:
            print(f'  skip {tn} {name}', file=sys.stderr)
            continue
        if not m.v:
            continue
        sym = int(pv(pc.find('Sym'), 'Sym_Planar_Flag'))
        sides = ['C'] if not sym & 2 else ['R', 'L']

        # ---- bbox validation (stowed gear geoms are frames only; skip them)
        v, f = m.arr()
        allv = []
        for s in sides:
            w = apply(M, v)
            for _, mv, _, _ in movers:
                w = np.vstack([w, apply(M, np.array(mv.v))])
            allv.append(w * ([1, -1, 1] if s == 'L' else 1))
        allv = np.vstack(allv)
        mine = np.concatenate([allv.min(0), allv.max(0) - allv.min(0)])
        vsp = np.array([pv(bb, k) for k in ('X_Min', 'Y_Min', 'Z_Min', 'X_Len', 'Y_Len', 'Z_Len')])
        if not (tn == 'Gear' and is_stowed):
            report.append((float(np.abs(mine - vsp).max()), name, tn, mine.round(2).tolist(), vsp.round(2).tolist()))

        # ---- gear: collect into retractable units instead of static parts
        if tn == 'Gear' or name in ('MainLeg', 'FrontLeg'):
            if is_stowed:
                continue
            gear_geom = g if tn == 'Gear' else parent(g)
            key = gear_geom.find('ParmContainer/ID').text
            u = gears.setdefault(key, dict(name=nm(gear_geom), geom=gear_geom, pieces=[]))
            u['pieces'].append((name, mat, M, v, f))
            if hub is not None:
                hv, hf = hub.arr()
                u['pieces'].append((name + ' hub', 'hub', M, hv, hf))
            continue

        for s in sides:
            S = S_MIRROR if s == 'L' else np.eye(3)
            w = apply(M, v) @ S.T
            ff = orient_outward(w, f if s != 'L' else f[:, ::-1])
            extra = {}
            if store_root is not None and name != 'Box':          # the Box is the pylon: stays on the jet
                Mr = geom_matrix(store_root.find('ParmContainer'))
                o = Mr[:3, 3] @ S.T
                extra = dict(store=f"{nm(store_root)}|{s}", origin=[round(x, 4) for x in to3(o[None])[0]])
                if nm(store_root) in INTERNAL_STORES:
                    extra['internal'] = True
                if deploy_wing:
                    piv = M[:3, 3] @ S.T
                    extra.update(deploy=True, pivot=[round(x, 4) for x in to3(piv[None])[0]])
                elif 'folded wing' in name:
                    extra.update(folded=True)
            emit(name, tn, mat, to3(w), ff, s, **extra)
            for kind, mv, ha, hb in movers:
                mvv, mvf = mv.arr()
                w = apply(M, mvv) @ S.T
                ff = orient_outward(w, mvf if s != 'L' else mvf[:, ::-1])
                A = to3(apply(M, ha[None]) @ S.T)[0]
                B = to3(apply(M, hb[None]) @ S.T)[0]
                emit(f'{name} {kind}', tn, mat, to3(w), ff, s, control=kind,
                     hinge=[round(x, 4) for x in list(A) + list(B)])

    # ---- gear units: local meshes in the deployed gear frame + deployed/stowed frames
    gear_out = []
    for key, u in gears.items():
        G = u['geom']
        Md = geom_matrix(G.find('ParmContainer'))
        st = parent(G)
        Ms = geom_matrix(st.find('ParmContainer')) if st is not None and 'stowed' in nm(st).lower() else Md
        sym = int(pv(G.find('ParmContainer/Sym'), 'Sym_Planar_Flag'))
        Minv = np.linalg.inv(Md)
        for s in (['R', 'L'] if sym & 2 else ['C']):
            S4 = np.diag([1.0, -1.0, 1.0, 1.0]) if s == 'L' else np.eye(4)
            meshes = []
            for pname, mat, M, v, f in u['pieces']:
                loc = apply(Minv @ M, v)                    # in deployed-gear frame (vsp ft)
                if s == 'L':
                    loc = loc * [1, -1, 1]
                    f = f[:, ::-1]
                ntri += len(f)
                meshes.append(dict(name=pname, mat=mat, wheel=(pname != u['name'] + '' and pname.endswith('hub')) or pname == u['name'], v=[round(x, 4) for x in local3(loc).reshape(-1).tolist()],
                                   f=np.asarray(f).reshape(-1).tolist()))
            Dd, Ds = S4 @ Md @ S4, S4 @ Ms @ S4
            contact = to3((Dd[:3, 3])[None])[0]
            # hinge: the deployed->stowed motion is a pure rotation about a fixed axis
            D3, S3 = mat3(Dd), mat3(Ds)
            Mr = S3 @ np.linalg.inv(D3)
            R, t = Mr[:3, :3], Mr[:3, 3]
            ang = math.acos(max(-1, min(1, (np.trace(R) - 1) / 2)))
            w_, vv_ = np.linalg.eig(R)
            ax = np.real(vv_[:, np.argmin(abs(w_ - 1))]); ax /= np.linalg.norm(ax)
            skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            if skew @ ax < 0:
                ax = -ax
            piv = np.linalg.lstsq(np.eye(3) - R, t - (t @ ax) * ax, rcond=None)[0]
            rs = float(pvals(G.find('.//Tire')).get('StaticRadiusModel', 0.53))
            tp = pvals(G.find('.//Tire'))
            gear_out.append(dict(name=u['name'], side=s, meshes=meshes,
                                 deployed=[round(x, 5) for x in mat3(Dd).T.reshape(-1).tolist()],
                                 stowed=[round(x, 5) for x in mat3(Ds).T.reshape(-1).tolist()],
                                 contact=[round(x, 4) for x in contact],
                                 hinge=dict(pivot=[round(x, 5) for x in piv], axis=[round(x, 6) for x in ax], angle=round(ang, 6)),
                                 wheel=dict(center=[0, round(rs * FT, 4), 0], radius=round(tp.get('DGModel', 1.3) / 2 * FT, 4),
                                            width=round(tp.get('WGModel', 0.7) * FT, 4))))

    report.sort(reverse=True)
    print('\nBBox check (largest abs error first, feet):', file=sys.stderr)
    for err, name, tn, mine, vsp in report:
        flag = '  <-- check' if err > 0.25 else ''
        print(f'  {err:6.3f}  {tn:9s} {name[:28]:28s} mine={mine} vsp={vsp}{flag}', file=sys.stderr)

    # weapons bay: the 'Interior Storage' volume, trimmed to the two internal missiles (+ ejector clearance)
    meta_bay = None
    st_geoms = [g for g in geoms if nm(g) in INTERNAL_STORES]
    ist = next((g for g in geoms if nm(g) == 'Interior Storage'), None)
    if st_geoms and ist is not None:
        bbs = []
        for g in st_geoms:
            for k in [g] + [c for c in geoms if g in ancestors(c)]:
                b = k.find('ParmContainer/BBox')
                bbs.append([pv(b, 'X_Min'), pv(b, 'X_Min') + pv(b, 'X_Len'), pv(b, 'Z_Min'), pv(b, 'Z_Min') + pv(b, 'Z_Len')])
        bbs = np.array(bbs)
        ib = ist.find('ParmContainer/BBox')
        x0, x1 = bbs[:, 0].min() - 0.25, bbs[:, 1].max() + 0.3            # vsp ft
        hw = pv(ib, 'Y_Len') / 2
        ztop = min(pv(ib, 'Z_Min') + pv(ib, 'Z_Len'), bbs[:, 3].max() + 0.3)
        a, b = to3(np.array([[x0, hw, ztop], [x1, -hw, ztop]]))
        meta_bay = dict(x=round(float(abs(a[0])), 4), z0=round(float(a[2]), 4), z1=round(float(b[2]), 4), ytop=round(float(a[1]), 4))
    meta = dict(source='MT4.vsp3', units='m', frame='x right, y up, -z forward', cg_vsp_ft=cg.tolist(),
                triangles=ntri, bay=meta_bay)
    with open(dst, 'w') as fh:
        fh.write('window.MANTIS_MODEL=')
        json.dump(dict(meta=meta, parts=parts, gear=gear_out), fh, separators=(',', ':'))
        fh.write(';\n')
    print(f'\nwrote {dst}: {len(parts)} parts, {len(gear_out)} gear units, {ntri} triangles', file=sys.stderr)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
