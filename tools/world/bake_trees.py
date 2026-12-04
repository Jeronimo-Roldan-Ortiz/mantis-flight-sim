"""Blender (headless) script: render impostor views of one tree object from a Poly Haven .blend.

  blender -b tree.blend -P bake_trees.py -- <object name> <out dir> [frame px]

Every view is an orthographic render looking at the centre of the tree's bounding sphere (same scale for all views), lit only by a
uniform white world, so 'Combined' is albedo x sky occlusion. Views: 8 azimuths x 4 elevations, saved as multilayer EXR
(Combined RGBA + Normal) for tools/world/trees.py to pack into atlases.
"""
import json
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
obj_name, out_dir = argv[0], argv[1]
px = int(argv[2]) if len(argv) > 2 else 512
AZ, ELS = 8, [8.0, 32.0, 56.0, 80.0]
os.makedirs(out_dir, exist_ok=True)

scene = bpy.context.scene
obj = bpy.data.objects[obj_name]
# only the tree is rendered
for o in bpy.data.objects:
    o.hide_render = o is not obj
for c in bpy.data.collections:
    c.hide_render = False


def unhide(layer_coll):
    layer_coll.exclude = False
    for ch in layer_coll.children:
        unhide(ch)


unhide(bpy.context.view_layer.layer_collection)
obj.location = (0, 0, 0)
bpy.context.view_layer.update()

# no specular sheen from the white world: the result should read as surface colour
for m in bpy.data.materials:
    if not m.node_tree:
        continue
    for n in m.node_tree.nodes:
        if n.bl_idname == "ShaderNodeBsdfPrincipled":
            for key in ("Specular IOR Level", "Specular", "Coat Weight", "Sheen Weight"):
                if key in n.inputs and not n.inputs[key].is_linked:
                    n.inputs[key].default_value = 0.0

mw = obj.matrix_world
nv = len(obj.data.vertices)
step = max(1, nv // 200000)
pts = [mw @ obj.data.vertices[i].co for i in range(0, nv, step)]
zmin = min(p.z for p in pts); zmax = max(p.z for p in pts)
height = zmax - zmin
center = Vector((0.0, 0.0, zmin + height * 0.5))
radius = max((p - center).length for p in pts)
diameter = radius * 2 * 1.03
print("TREE", obj_name, "height", height, "diameter", diameter, "zmin", zmin)

world = bpy.data.worlds.new("flat")
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 1.0
scene.world = world

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 48
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 3
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 0
scene.cycles.transparent_max_bounces = 24
scene.cycles.use_adaptive_sampling = False
scene.render.film_transparent = True
scene.render.resolution_x = px; scene.render.resolution_y = px; scene.render.resolution_percentage = 100
if hasattr(scene.render.image_settings, "media_type"):          # Blender 5: multilayer EXR is its own media type
    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
scene.render.image_settings.color_depth = "16"
vl = bpy.context.view_layer
vl.use_pass_normal = True
vl.use_pass_diffuse_color = True

cam_data = bpy.data.cameras.new("impostor")
cam_data.type = "ORTHO"
cam_data.ortho_scale = diameter
cam_data.clip_start = 0.01; cam_data.clip_end = radius * 6
cam = bpy.data.objects.new("impostor", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

for ei, el in enumerate(ELS):
    for ai in range(AZ):
        az = 2 * math.pi * ai / AZ
        e = math.radians(el)
        # engine frame (x, y up, z) = Blender (X, Z, -Y); camera sits towards azimuth az as seen from the tree: (sin az, ., cos az) in engine x/z
        d = Vector((math.sin(az) * math.cos(e), -math.cos(az) * math.cos(e), math.sin(e)))
        cam.location = center + d * radius * 3
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        # keep the image's up direction = world up (for the top-ish views too)
        scene.render.filepath = os.path.join(out_dir, f"v_{ei}_{ai}.exr")
        bpy.ops.render.render(write_still=True)

json.dump({"object": obj_name, "height": height, "diameter": diameter, "az": AZ, "els": ELS, "px": px, "centerY": float(center.z - zmin)},
          open(os.path.join(out_dir, "info.json"), "w"))
print("BAKED", obj_name)
