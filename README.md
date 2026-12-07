# MANTIS — flight sim from an OpenVSP model

A third-person flight simulator of the **MANTIS MT-4**, a V-tail jet UAV, built directly from its
[OpenVSP](https://openvsp.org) model. It comes in two versions:

- a **native macOS app** (Swift, SceneKit/Metal, MetalFX) that flies over the **real Bernese Oberland** — Meiringen air
  base, Lake Brienz, Eiger, Mönch and Jungfrau — built from Swiss federal lidar terrain and aerial photography, under a
  photographed sky, with full **PS4 DualShock 4** and **PS5 DualSense** support (light bar, rumble, touchpad; adaptive triggers on the DualSense);
- a **browser version** (three.js) that runs anywhere (still on the original procedural island).

No OpenVSP install is needed: a small Python converter rebuilds the aircraft from the `.vsp3` file itself.

![Over Lake Brienz](docs/real_lake.jpg)

| | |
|---|---|
| ![Runway 28 at Meiringen](docs/real_runway.jpg) | ![Brienz and the Brienzer Rothorn](docs/real_town.jpg) |
| ![Glaciers above Grindelwald](docs/real_glacier.jpg) | ![Eiger north face](docs/real_eiger.jpg) |
| ![Jungfrau above the Lauterbrunnen valley](docs/real_jungfrau.jpg) | ![The Bernese Alps from 3,000 m](docs/real_alps.jpg) |

All of these are unretouched frames from the app (`tools/shots.sh`).

---

## Native macOS app

**Requirements:** macOS 14+, Apple Silicon with 16 GB of memory (the scenery takes about 4 GB while running), Swift toolchain
(Xcode *or* just the Command Line Tools).
To build the scenery once: [uv](https://docs.astral.sh/uv/), git, cmake and Blender on the `PATH`, ~6 GB of disk, 30–40 minutes.

```bash
tools/world/build.sh      # once: downloads the open geodata and builds native/Resources/world (~1.6 GB)
cd native
./build_app.sh            # builds native/build/MANTIS.app
open build/MANTIS.app
```

### What's in it
- **Aircraft:** 611k-triangle mesh rebuilt from the VSP file, 8K tri-planar livery with engraved panel lines and
  rivets, weathered procedurally in the shader (satin-paint grain, panel tone variation, flow streaks heavier underneath,
  exhaust soot, leading-edge erosion with bare-metal chips), a titanium heat-tinted nozzle, hinged control surfaces.
- **Weapons:** six Barracudas — four on wing pylons and two side by side in the **internal weapons bay** (the VSP
  *Interior Storage* volume). The bay is cut cleanly into the belly skin, lined, framed and fitted with ejector racks; its
  doors swing open on outboard hinges, the missile is kicked clear, and the doors close again.
- **Landing gear:** oleo-pneumatic struts that compress with the load (chrome pistons, torque links, forged axle carriers,
  brake discs and calipers), nose-wheel steering on the ground, tyres that flatten under load with tread grooves, wheel
  spin-up smoke and chirp on touchdown, gear and door clunks, a strut rebound at the down-lock. The gear folds on real
  hinges into wells beside the weapons bay, behind sequenced doors.
- **World:** 524 km of real terrain around the real runway 10/28 of Meiringen air base (LSMM).
  - *Terrain:* swissALTI3D lidar over the 41 km core (10 m mesh, 2 m and 5 m normal maps), Copernicus DEM beyond; the
    mesh is displaced on the GPU and sinks behind the horizon with the earth's curvature.
  - *Imagery:* SWISSIMAGE aerial photos — 0.25 m at the base, 1 m within 8 km, 2.5 m over the Oberland, 10 m over central
    Switzerland (plus 1 m around Grindelwald–Jungfrau and Interlaken) — and Sentinel-2 beyond. Their baked shading is divided out again so the scene's own light models the relief.
  - *Nature:* trees stand where the national lidar vegetation-height model says they do (species by altitude), drawn as
    lit impostors baked in Blender from scanned trees; lakes mirror the sky and the mountains (ray-marched over the height
    grid) with wind waves and calm slicks; scanned grass, forest floor, rock, snow and asphalt detail near the camera,
    tri-planar rock on cliffs.
  - *Built:* 46,000 buildings from OpenStreetMap footprints with gabled roofs coloured from the aerial photo, procedural
    windows and shutters; the runway's real markings redrawn crisp from the 0.25 m photo.
- **Rendering:** a photographed HDR sky as sky dome and image-based light, sun and sky strength measured from it;
  two-layer aerial perspective (Rayleigh + valley haze) that fades terrain into the photographed horizon; terrain shadows
  and sky visibility baked for the fixed sun; cloud shadows; PBR, cascaded shadows, HDR bloom, SSAO, motion blur, film grade,
  depth of field on cinematic cameras. The 3D view renders at 60 % internal resolution and is upscaled with **MetalFX**
  (`MANTIS_RENDER_SCALE=0.8` for more sharpness, lower for more speed). About 70 fps on an M1 Pro at 3024×1898.

### Controls

| Action | DualShock 4 / DualSense | Keyboard |
|---|---|---|
| Pitch / roll | Left stick | W/S, A/D (or arrows) |
| Rudder | L1 / R1 | Q / E |
| Throttle up / down | R2 / L2 (L2 also brakes) | Shift / X |
| Release payload (pylons first, then the bay) | ✕ | K or Return |
| Landing gear | ◯ | G |
| Flaps | ▢ | F |
| Camera mode | △ | C |
| Look around | Right stick (R3 re-centres) | Mouse drag, wheel to zoom |
| Pitch trim | D-pad ↑/↓ | [ ] |
| Flight assist on/off | L3 | V |
| Menu (pauses a flight) | Options (PS too, when macOS hands it over) | Esc |
| Reset | Share / Create | R |
| Pause | — (the Options menu pauses) | P |
| HUD | Touchpad click | U |

Pair the controller in **System Settings → Bluetooth**: hold PS + Share (DualShock 4) or PS + Create (DualSense) until the
light bar flashes. On a DualShock 4 the sticks get a wider dead zone, the triggers ignore their resting slack and the rumble is
re-tuned for its two motors. The light bar shows gear state (green down, amber moving, white up, red stall / crash) and
glows blue in the menu. macOS reserves the PS button for Launchpad / Game Center; the app asks for it, but **Options** is the
menu button that always works. If PS still opens Launchpad, set **System Settings → Game Controllers → DUALSHOCK 4 → Home
button** to off.
The app declares the games category, so macOS Game Mode lowers Bluetooth latency in full screen.

The app opens on a **home menu** over the jet flying behind it: **Fly** puts you on the runway; **Display mode** hands it to
the autopilot for as long as the app runs — rolling take-off, gear up, along the valley floor over Lake Brienz and back, aileron
rolls, a pylon salvo and a weapons-bay salvo, cinematic camera cuts — then it fades out and starts again re-armed every few
minutes (and after any mishap). Esc / Options returns to the menu; in a flight it pauses behind the menu (Resume,
Restart, Display mode, Quit; Options or ◯ again resumes). `MANTIS_START=display` launches straight into display
mode (for a screen on a wall); `MantisSim --display-test 20` soak-tests it headless for 20 simulated minutes.

You start on runway 28 facing the lake. The valley is narrow and the walls are 2,000 m high — climb straight ahead over the water.

### Flight dynamics
Six-degree-of-freedom rigid body (Euler's equations with gyroscopic coupling) flying the numbers of the Mantis CCA
design report (all in `MantisData`, `FlightModel.swift`):

- **Weights**: 10,405 lb take-off weight with 2,128 lb of fuel and six 500 lb Barracudas. Fuel burns at the AE3007's
  TSFC (0.70 lb/lbf/h at cruise, shown on the HUD), and every release makes the jet lighter and more agile.
- **Lift**: 176.4 ft² reference wing, aspect ratio 6, 34° sweep. The full-aircraft lift slope (4.05 /rad at Mach 0.80)
  varies with Mach (DATCOM swept-wing Prandtl-Glauert). Cruise is trimmed at α −0.33°. The stall is gentle (CAST 10-2):
  C<sub>L,max</sub> is 1.48 clean and 2.10 with landing flaps, at about 22° near the ground and 17° at Mach 0.80.
- **Drag**: the Class I polar C<sub>D</sub> = 0.01362 + 0.0624 C<sub>L</sub>², plus gear, flaps and open bay doors.
  Above the Korn drag-divergence Mach number of the 34° wing (κ 0.95, t/c 0.122), Lock wave drag adds on.
- **Thrust**: one AE3007 at T/W 0.512 (23.7 kN static). It lapses with altitude and Mach so that the report's binding
  constraints (3 g sustained turn at 30,000 ft, 50,000 ft ceiling) land on its sizing point. The engine spools up in
  about 5 s.
- **Atmosphere**: ISA, with Mach from the local speed of sound.
- **Not from the report** (estimates): inertia from Roskam radii of gyration, the V tail's side force, and the control
  derivatives.

Also modelled: ground effect, landing-gear contact with brakes and nose-wheel steering, and oleo-pneumatic struts (a
progressive air spring and orifice damping that is firmer on rebound than on compression).

`MantisSim --perf-test` flies the model against the report:

| Check | Sim | Report |
|---|---|---|
| Cruise, M 0.80 at 45,000 ft: C<sub>L</sub> / α / L/D | 0.396 / −0.33° / 16.9 | 0.396 / −0.33° / 16.9 |
| Sustained load factor, M 0.80 at 30,000 ft | 3.0 g | 3 g |
| Drag-divergence Mach at dash C<sub>L</sub> | 0.927 | 0.927 |
| Max level Mach at 40,000 ft | 0.947 | ≥ 0.90 |
| Service ceiling | 50,000 ft | 50,000 ft |
| Take-off to 50 ft | 2,860 ft | ≤ 3,000 ft |
| Approach 130 kt / landing-flap stall speed | 1.48 V<sub>s</sub> / 88 kt | 130 kt |
| Hands-off cruise for 90 s | ±0 ft, M 0.800 | |

The physics uses the report's reference geometry. The 3D model is the earlier MT-4 OpenVSP file, whose span is 11.7 m
against the report's 9.9 m.

The stability derivatives (forward CG, static margin 0.087) are:

| Derivative | Value | Derivative | Value |
|---|---|---|---|
| C<sub>Lα</sub> | 4.05 | C<sub>lr</sub> | 0.125 |
| C<sub>mα</sub> | −0.354 | C<sub>nβ</sub> | 0.049 |
| C<sub>mq</sub> | −6.562 | C<sub>nr</sub> | −0.568 |
| C<sub>lβ</sub> | −0.159 | C<sub>np</sub> | 0.011 |
| C<sub>lp</sub> | −0.574 | | |

(per radian; rates non-dimensionalised as p·b/2V, q·c/2V, r·b/2V)

A **flight control augmentation** layer (on by default) makes it easy to fly: pitch-rate command with auto-trim
(hands-off holds attitude), roll-rate command, yaw damper with turn coordination, G-limit (+7 / −2.5) and an AoA
limiter. Toggle it off to fly the raw airframe.

`native/.build/release/MantisSim --fdmtest [--direct]` prints step responses for checking the handling;
`--perf-test` prints the comparison with the report above.

---

## Browser version

```bash
python3 tools/serve.py 8765
```
then open <http://localhost:8765>. Needs internet for three.js from a CDN. Same keyboard controls; the Gamepad
API works with most controllers. `__sim.recordCinematic()` in the console renders a 50 s MP4 with music into
`renders/`. The browser version still flies over the procedural island, not the real scenery.

---

## Scenery pipeline

```
swisstopo / FOEN / Copernicus / Sentinel-2 / OpenStreetMap / Poly Haven
        │  tools/world/fetch.py, osm.py            (raw downloads → worldcache/, ~4 GB)
        ▼
tools/world/build.py   heights (hC/hD/hE), normal maps, baked sun shadow + sky visibility, lake masks,
                       vegetation heights, orthophoto pyramid oA…oE (ASTC), wave field, runway paint mask
tools/world/sky.py     sky dome (ASTC HDR), lighting environment, measured sun / sky / horizon colours
tools/world/trees.py   Blender renders 8 × 4 views of each tree (bake_trees.py) → colour + normal atlases
tools/world/details.py ground detail scans          tools/world/buildings.py  houses from footprints
        ▼
native/Resources/world/   (~1.6 GB, not in the repository)
```

The sim frame is the Swiss LV95 grid moved to the runway midpoint (x east, z south, y metres above sea level), so headings
on the HUD are true headings. The sun is fixed at azimuth 160°, elevation 48°: the elevation of the photographed sky and
close to the sun in the aerial photos, so the shadows already in the photos agree with the scene's light.

Useful switches: `MANTIS_TREE_RADIUS` (metres, default 3400), `MANTIS_HAZE` (ground extinction per metre, default 2.6e-5),
`MANTIS_EV`, `MANTIS_NO_TREES`, `MANTIS_NO_BUILDINGS`, `MANTIS_NO_GRADE`, `MANTIS_VOLCLOUDS=1` (the older ray-marched cloud slab).

Headless stills, the standard test views and a frame-time benchmark:

```bash
MANTIS_RESOURCES=native/Resources native/.build/release/MantisSim --snapshot out.png --at -9000,2200,500,250 --cam 1
tools/shots.sh /tmp/shots                # ground, air, valley, lake, high, eiger, town, low, close, village → contact sheet
MANTIS_RESOURCES=native/Resources native/.build/release/MantisSim --bench
MANTIS_RESOURCES=native/Resources native/.build/release/MantisSim --film out.mp4 --audio music.wav   # 30 s scripted showcase film
```

(`--at` is x, z, height above ground and true heading; the Eiger is at about −7800, 18500.)

## Aircraft pipeline

```
data/MT4.vsp3 ──vsp2mesh.py──▶ model.js ──gearfit.py──▶ (+ gear hinges) ──weaponbay.py──▶ model.js (+ weapons bay)
                                              │
                                              ├──▶ index.html (web)
                                              └──export_native.py──▶ native/Resources/mantis.bin + mantis.json
```

- `tools/vsp2mesh.py` rebuilds every visible component from the VSP parameters (fuselage cross-sections with
  Hermite skinning, wing sections and airfoils, custom ducts/cones/boxes, gear, control surfaces, stores) and checks
  each part against the bounding boxes stored in the file. `MANTIS_DETAIL=2` doubles the tessellation.
- `tools/gearfit.py` finds single-hinge gear folds that stow the wheels fully inside the fuselage and clear of the
  weapons bay.
- `tools/weaponbay.py` clips the belly skin exactly at the bay outline, turns the cut-out into two hinged doors (outer
  skin, primer inner face, edge thickness, 4 mm gap) and builds the bay liner, frames and ejector racks.
- `tools/export_native.py` packs the mesh for the native app.

Regenerate everything:

```bash
python3 tools/vsp2mesh.py data/MT4.vsp3 model.js && python3 tools/gearfit.py model.js && python3 tools/weaponbay.py model.js
MANTIS_DETAIL=2 python3 tools/vsp2mesh.py data/MT4.vsp3 /tmp/hd.js && python3 tools/gearfit.py /tmp/hd.js \
  && python3 tools/weaponbay.py /tmp/hd.js \
  && python3 tools/export_native.py /tmp/hd.js native/Resources/mantis.bin native/Resources/mantis.json
```

The livery textures come from the painter in `index.html` (`__sim.exportLivery(2)` in the browser console, served by
`tools/serve.py`, then convert the colour PNGs to JPEG).

## Data and credits

The scenery is built on your machine from open data; none of it is redistributed in this repository.

- Terrain and aerial photos: **swissALTI3D** and **SWISSIMAGE**, © Federal Office of Topography swisstopo (open government data).
- Vegetation height model: Swiss National Forest Inventory (NFI) / Federal Office for the Environment FOEN.
- Terrain beyond the core: **Copernicus DEM** GLO-30 / GLO-90, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH
  2014–2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
- Far imagery: **Sentinel-2 cloudless** 2016 by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2016), CC BY 4.0.
- Buildings: © **OpenStreetMap** contributors, ODbL.
- Sky, trees and surface scans: [Poly Haven](https://polyhaven.com), CC0 — `kloofendal_48d_partly_cloudy_puresky`,
  `fir_tree_01`, `tree_small_02`, `leafy_grass`, `forrest_ground_01`, `rock_face_03`, `asphalt_02`, `snow_02`.
- Texture compression: ARM `astcenc` (Apache-2.0), built by `tools/world/build.sh`.

## License

[MIT](LICENSE) for the code in this repository. The data sources above keep their own terms.
