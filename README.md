# MANTIS — flight sim from an OpenVSP model

A third-person flight simulator of the **MANTIS MT-4**, a V-tail jet UAV, built directly from its
[OpenVSP](https://openvsp.org) model. It comes in two versions:

- a **native macOS app** (Swift, SceneKit/Metal, MetalFX) with volumetric clouds, atmospheric scattering,
  a procedurally generated island and full **PS5 DualSense** support (adaptive triggers, haptics, light bar);
- a **browser version** (three.js) that runs anywhere.

No OpenVSP install is needed: a small Python converter rebuilds the aircraft from the `.vsp3` file itself.

![Backlit volumetric clouds, sun haze and lens flare](docs/aaa_sun.jpg)

| | |
|---|---|
| ![Farmland valley](docs/native_valley.jpg) | ![Town](docs/native_town.jpg) |

---

## Native macOS app

**Requirements:** macOS 14+, Apple Silicon, Swift toolchain (Xcode *or* just the Command Line Tools).

```bash
cd native
./build_app.sh            # builds native/build/MANTIS.app
open build/MANTIS.app
```

### What's in it
- **Aircraft:** 458k-triangle mesh rebuilt from the VSP file, 8K tri-planar livery with engraved panel lines and
  rivets, hinged control surfaces, landing gear that folds on real hinges into bays with sequenced doors,
  four releasable stores (drop → wings unfold → motor lights → smoke trail).
- **World:** 44 km island with LOD terrain and per-pixel detail (farmland with furrows and hedgerows, forest canopy,
  rock strata, snow, beaches), 120k trees with wind sway, towns with streets and roads, moving cars and boats,
  coastal water with depth colour and shoreline foam, an airfield with props.
- **Rendering:** raymarched volumetric cumulus (self-shadowing, silver lining, ground shadows that match),
  per-pixel atmospheric scattering (height fog, blue aerial perspective, warm sun haze), PBR + image-based
  lighting, cascaded shadows, HDR bloom, SSAO, motion blur, lens flare, depth of field on cinematic cameras.
  The 3D view renders at 60 % internal resolution and is upscaled with **MetalFX** (`MANTIS_RENDER_SCALE=0.8`
  for more sharpness, lower for more speed).

### Controls

| Action | DualSense | Keyboard |
|---|---|---|
| Pitch / roll | Left stick | W/S, A/D (or arrows) |
| Rudder | L1 / R1 | Q / E |
| Throttle up / down | R2 / L2 (L2 also brakes) | Shift / X |
| Release payload | ✕ | K or Return |
| Landing gear | ◯ | G |
| Flaps | ▢ | F |
| Camera mode | △ | C |
| Look around | Right stick (R3 re-centres) | Mouse drag, wheel to zoom |
| Pitch trim | D-pad ↑/↓ | [ ] |
| Flight assist on/off | L3 | V |
| Pause / reset | Options / Create | P / R |
| HUD | Touchpad click | U |

Pair the DualSense in **System Settings → Bluetooth** (hold PS + Create until the light bar flashes).
The app declares the games category, so macOS Game Mode lowers Bluetooth latency in full screen.

### Flight dynamics
Six-degree-of-freedom rigid body (Euler's equations with gyroscopic coupling), lift/drag with stall and
post-stall, ground effect, compressibility drag, landing-gear contact with brakes and nose-wheel steering.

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

`native/.build/release/MantisSim --fdmtest [--direct]` prints step responses for checking the handling.

---

## Browser version

```bash
python3 tools/serve.py 8765
```
then open <http://localhost:8765>. Needs internet for three.js from a CDN. Same keyboard controls; the Gamepad
API works with most controllers. `__sim.recordCinematic()` in the console renders a 50 s MP4 with music into
`renders/`.

---

## Asset pipeline

```
data/MT4.vsp3 ──vsp2mesh.py──▶ model.js ──gearfit.py──▶ model.js (+ gear hinges)
                                              │
                                              ├──▶ index.html (web)
                                              └──export_native.py──▶ native/Resources/mantis.bin + mantis.json
```

- `tools/vsp2mesh.py` rebuilds every visible component from the VSP parameters (fuselage cross-sections with
  Hermite skinning, wing sections and airfoils, custom ducts/cones/boxes, gear, control surfaces, stores) and checks
  each part against the bounding boxes stored in the file. `MANTIS_DETAIL=2` doubles the tessellation.
- `tools/gearfit.py` finds single-hinge gear folds that stow the wheels fully inside the fuselage.
- `tools/export_native.py` packs the mesh for the native app.

Regenerate everything:

```bash
python3 tools/vsp2mesh.py data/MT4.vsp3 model.js && python3 tools/gearfit.py model.js
MANTIS_DETAIL=2 python3 tools/vsp2mesh.py data/MT4.vsp3 /tmp/hd.js && python3 tools/gearfit.py /tmp/hd.js \
  && python3 tools/export_native.py /tmp/hd.js native/Resources/mantis.bin native/Resources/mantis.json
```

The livery textures come from the painter in `index.html` (`__sim.exportLivery(2)` in the browser console, served by
`tools/serve.py`, then convert the colour PNGs to JPEG).

Headless stills from the native app:

```bash
MANTIS_RESOURCES=native/Resources native/.build/release/MantisSim --snapshot out.png --at 2000,1500,260,200 --cam 1
```

## License

[MIT](LICENSE)
