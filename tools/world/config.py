"""Shared constants for the real-world scenery pipeline (Meiringen air base, Bernese Oberland).

Sim frame:  x = E - E0   (east),   z = N0 - N   (south),   y = metres above sea level.
All rasters are north-up LV95 (EPSG:2056): row 0 is the northern edge, so (u, v) = ((x - x0) / size, (z - z0) / size).
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE = os.environ.get("MANTIS_WORLDCACHE", os.path.join(ROOT, "worldcache"))
OUT = os.environ.get("MANTIS_WORLD_OUT", os.path.join(ROOT, "native", "Resources", "world"))
ASTCENC = os.environ.get("ASTCENC", os.path.join(os.path.dirname(__file__), "bin", "astcenc"))
UA = "mantis-flight-sim-worldbuilder/1.0 (open-source flight sim scenery; one-off build)"

# runway 10/28 of Meiringen air base (LSMM), thresholds from OpenStreetMap, converted to LV95
RW_E = (2652218.93, 1176906.83)   # east end  (aircraft starts here, takes off towards the lake = runway 28)
RW_W = (2650227.15, 1177118.72)   # west end
RW_WIDTH = 40.0
E0, N0 = 2651223.0, 1177013.0     # sim origin = runway midpoint

# swisstopo WMTS, LV95 tile matrix set: zoom -> metres per pixel; tiles are 256 px, origin top-left
WMTS_ORIGIN = (2420000.0, 1350000.0)
WMTS_RES = {17: 100.0, 18: 50.0, 19: 20.0, 20: 10.0, 21: 5.0, 22: 2.5, 23: 2.0, 24: 1.5, 25: 1.0, 26: 0.5, 27: 0.25, 28: 0.1}
ORTHO_LAYER = "ch.swisstopo.swissimage"
VHM_LAYER = "ch.bafu.landesforstinventar-vegetationshoehenmodell_lidar"


def snapped(center_e, center_n, zoom, tiles):
    """extent (minE, maxN, size_m, col0, row0) of a square of `tiles` x `tiles` WMTS tiles around a centre"""
    t = 256 * WMTS_RES[zoom]
    col0 = round((center_e - WMTS_ORIGIN[0]) / t - tiles / 2)
    row0 = round((WMTS_ORIGIN[1] - center_n) / t - tiles / 2)
    return (WMTS_ORIGIN[0] + col0 * t, WMTS_ORIGIN[1] - row0 * t, tiles * t, col0, row0)


C_CENTER = (2648500.0, 1170500.0)       # centre of the 41 km high-detail region (base .. Jungfrau .. Grimsel .. Brünig)
# nested square levels, finest first.  name: (zoom, tiles per side, centre)
ORTHO_LEVELS = {
    "A": (27, 64, (E0, N0)),                  # 0.25 m  x 16384 = 4.1 km   air base
    "B": (25, 64, (E0 - 1000.0, N0)),         # 1 m     x 16384 = 16.4 km  Haslital, east end of Lake Brienz
    "F": (25, 64, (2641500.0, 1159500.0)),    # 1 m     x 16384 = 16.4 km  Grindelwald, Eiger, Jungfrau, Lauterbrunnen
    "G": (25, 64, (2634500.0, 1172500.0)),    # 1 m     x 16384 = 16.4 km  Interlaken, western Lake Brienz
    "C": (22, 64, C_CENTER),                  # 2.5 m   x 16384 = 41 km    Bernese Oberland
    "D": (20, 64, C_CENTER),                  # 10 m    x 16384 = 164 km   central Switzerland
}
E_SIZE = 524288.0                             # level E: 128 m x 4096 = 524 km (Sentinel-2 cloudless)
E_PX = 4096


def level_extent(name):
    if name == "E":
        cx, cy = C_CENTER
        return (cx - E_SIZE / 2, cy + E_SIZE / 2, E_SIZE)
    z, n, c = ORTHO_LEVELS[name]
    e = snapped(c[0], c[1], z, n)
    return (e[0], e[1], e[2])


def to_sim(e, n):
    return (e - E0, N0 - n)

# fixed sun of the scenery: the azimuth matches the shadows in the orthophotos (flown around solar noon in summer),
# the elevation is that of the photographed sky (tools/world/sky.py)
SUN_AZ = 160.0
SUN_EL = 48.0
