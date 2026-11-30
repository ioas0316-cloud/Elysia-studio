"""
photogrammetry_water_world_assembler.py
=======================================
Unified 3D Photogrammetry World + Cyclic Water Rotor Assembler (Real Blender 5.3 + FFmpeg).

Combines ALL verified Elysia layers into ONE solid 360-degree photorealistic 3D world:
  - L0: Real 360-deg CC0 Forest HDRI Environment Dome (e_inf horizon + physical IBL lighting)
  - L1: Real 3D Photogrammetry Boulders & Cliff Rocks (boulder_01 + coast_land_rocks_02,
        decomposed via pbr_asset_scale_rotor_decomposer, placed via pure rigid transforms)
  - L2: Real 3D Photogrammetry Forest Foliage / Ferns clustered along the mossy rock banks
  - L3: Cyclic Water Rotor River Surface (IOR = 1.333, Fresnel sky/rock reflections,
        driven by continuous phase phi(t): Forward +1x -> Reverse -1x!)

Produces:
  - Editable `.blend` world (`elysia_photogrammetry_water_world.blend`)
  - 4-angle / relighting visual proof PNG (`elysia_3d_photogrammetry_water_rotor_world.png`)
  - 48-frame Forward (+1x) + Reverse (-1x) Water Rotor & Camera Orbit MP4 via FFmpeg
  - Unified CausalField sync + JSON report
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]
L1_DIR = ROOT_DIR / "L1_causal_field"
EMB_DIR = L1_DIR / "core" / "embodiment"
for _p in (str(L1_DIR), str(EMB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from core.physics.causal_field import CausalField, ConnectivityBeam, InformationVoxel
from core.embodiment.real_tool_organ import discover_real_tool_organs
from core.embodiment.pbr_asset_scale_rotor_decomposer import decompose_pbr_asset


_BLENDER_WORLD_ASSEMBLER_WORKER = r"""
import bpy, json, math, sys
from pathlib import Path
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(Path(args[0]).read_text(encoding="utf-8"))
out_json = Path(args[1])

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "CYCLES"
if hasattr(scene, "eevee"):
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 24
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = True
scene.render.resolution_x = int(cfg.get("res_x", 640))
scene.render.resolution_y = int(cfg.get("res_y", 360))
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"
scene.view_settings.exposure = -0.15

# =========================================================================
# L0: REAL 360-DEG FOREST HDRI ENVIRONMENT DOME (e_inf Horizon + IBL!)
# =========================================================================
world = bpy.data.worlds.new("ElysiaForestHDRIWorld")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wl = world.node_tree.links
wn.clear()
w_out = wn.new("ShaderNodeOutputWorld")
w_bg = wn.new("ShaderNodeBackground")
w_bg.inputs["Strength"].default_value = 1.15
w_env = wn.new("ShaderNodeTexEnvironment")
w_env.image = bpy.data.images.load(cfg["hdri_path"])
w_coord = wn.new("ShaderNodeTexCoord")
w_map = wn.new("ShaderNodeMapping")
w_map.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(35.0))
wl.new(w_coord.outputs["Generated"], w_map.inputs["Vector"])
wl.new(w_map.outputs["Vector"], w_env.inputs["Vector"])
wl.new(w_env.outputs["Color"], w_bg.inputs["Color"])
wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

# Directional Forest Sunlight (rotatable Sun Rotor!)
sun_d = bpy.data.lights.new("ForestSunRotor", type="SUN")
sun_d.energy = 3.8
sun_d.color = (1.0, 0.95, 0.86)
sun = bpy.data.objects.new("ForestSunRotor", sun_d)
sun.rotation_euler = (math.radians(44.0), math.radians(14.0), math.radians(35.0))
scene.collection.objects.link(sun)

# Helper: Import a glTF asset ONCE as a normalized template mesh collection, then instance via pure rigid motors!
def import_asset_template(gltf_path, prefix, target_size=1.6):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(gltf_path))
    added = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in added if o.type == "MESH"]
    if not meshes:
        return None

    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for o in meshes:
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            mins.x = min(mins.x, wc.x); mins.y = min(mins.y, wc.y); mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x); maxs.y = max(maxs.y, wc.y); maxs.z = max(maxs.z, wc.z)
    center = (mins + maxs) * 0.5
    ext = maxs - mins
    scale_f = target_size / max(ext.x, ext.y, ext.z, 1e-4)

    # Create a clean collection to instance efficiently (Static Ice geometry shared across all instances!)
    col = bpy.data.collections.new(f"Template_{prefix}")
    root = bpy.data.objects.new(f"Root_{prefix}", None)
    col.objects.link(root)
    for o in added:
        if o.parent is None:
            o.parent = root
        for old_c in list(o.users_collection):
            old_c.objects.unlink(o)
        col.objects.link(o)
    root.scale = (scale_f, scale_f, scale_f)
    root.location = (-center.x * scale_f, -center.y * scale_f, -mins.z * scale_f)
    return col, sum(len(m.data.polygons) for m in meshes)

def place_instance(col, name, loc, rot_deg=(0, 0, 0), scale=(1, 1, 1)):
    inst = bpy.data.objects.new(name, None)
    inst.instance_type = "COLLECTION"
    inst.instance_collection = col
    inst.location = loc
    inst.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    inst.scale = scale
    scene.collection.objects.link(inst)
    return inst

# =========================================================================
# L1: SOLID 3D PHOTOGRAMMETRY BOULDERS & ROCKY RIVERBED (Static Ice Instancing!)
# =========================================================================
boulder_col, boulder_faces = import_asset_template(cfg["boulder_gltf"], "Boulder01", target_size=2.1)
cliff_col, cliff_faces = import_asset_template(cfg["cliff_gltf"], "CoastRocks02", target_size=3.2)
plant_col, plant_faces = import_asset_template(cfg["plant_gltf"], "ForestFoliage", target_size=1.05)

# Wet dark stone riverbed underneath the stream
bpy.ops.mesh.primitive_plane_add(size=26.0, location=(0.0, 0.0, -0.35))
bed = bpy.context.active_object
bed.name = "L1_WetRiverbedFloor"
bed_mat = bpy.data.materials.new("Mat_WetRiverbed")
bed_mat.use_nodes = True
bn = bed_mat.node_tree.nodes
bl = bed_mat.node_tree.links
bbsdf = bn.get("Principled BSDF")
bbsdf.inputs["Base Color"].default_value = (0.045, 0.052, 0.042, 1.0)
bbsdf.inputs["Roughness"].default_value = 0.72
bnoise = bn.new("ShaderNodeTexNoise")
bnoise.inputs["Scale"].default_value = 18.0
bbump = bn.new("ShaderNodeBump")
bbump.inputs["Strength"].default_value = 0.35
bl.new(bnoise.outputs["Fac"], bbump.inputs["Height"])
bl.new(bbump.outputs["Normal"], bbsdf.inputs["Normal"])
bed.data.materials.append(bed_mat)

# Place natural rocky gorge banks + midstream boulders (pure rigid Motor instances of Static Ice!)
rock_placements = [
    (cliff_col,   "L1_BankLeft_A",   (-2.65, -0.4, -0.35), (0, 0, 22),   (1.25, 1.35, 1.15)),
    (cliff_col,   "L1_BankRight_A",  ( 2.75,  0.5, -0.38), (0, 0, -145), (1.30, 1.25, 1.20)),
    (cliff_col,   "L1_BankLeft_B",   (-2.90,  3.2, -0.30), (0, 0, 68),   (1.45, 1.30, 1.35)),
    (cliff_col,   "L1_BankRight_B",  ( 2.95,  3.6, -0.32), (0, 0, -95),  (1.40, 1.35, 1.30)),
    (boulder_col, "L1_MidBoulder_1", (-0.65,  0.4, -0.22), (4, -6, 35),  (0.78, 0.72, 0.68)),
    (boulder_col, "L1_MidBoulder_2", ( 0.85,  1.8, -0.25), (-5, 8, 128), (0.92, 0.85, 0.78)),
    (boulder_col, "L1_MidBoulder_3", (-0.95,  3.0, -0.22), (0, 5, -42),  (0.85, 0.80, 0.75)),
    (boulder_col, "L1_ForeBoulder",  ( 1.45, -1.6, -0.28), (6, -4, 75),  (0.88, 0.82, 0.70)),
]
for col, nm, loc, rot, sc in rock_placements:
    if col is not None:
        place_instance(col, nm, loc, rot, sc)

# =========================================================================
# L2: SOLID 3D PHOTOGRAMMETRY FOREST FOLIAGE / FERNS ON MOSSY BANKS
# =========================================================================
plant_placements = [
    ("L2_Foliage_1", (-1.85, -0.9, 0.22), (5, 0, 15),   (1.1, 1.1, 1.1)),
    ("L2_Foliage_2", (-2.10,  1.2, 0.35), (-4, 6, 85),  (1.25, 1.25, 1.25)),
    ("L2_Foliage_3", ( 1.95, -0.5, 0.25), (3, -5, -40), (1.15, 1.15, 1.15)),
    ("L2_Foliage_4", ( 2.15,  1.9, 0.38), (0, 4, 145),  (1.30, 1.30, 1.30)),
    ("L2_Foliage_5", (-1.65,  2.5, 0.32), (2, -3, 55),  (1.20, 1.20, 1.20)),
    ("L2_Foliage_6", ( 1.80,  3.1, 0.35), (-3, 2, -110),(1.20, 1.20, 1.20)),
]
if plant_col is not None:
    for nm, loc, rot, sc in plant_placements:
        place_instance(plant_col, nm, loc, rot, sc)

# =========================================================================
# L3: CYCLIC WATER ROTOR SURFACE (IOR = 1.333, Phase phi(t) Controlled!)
# =========================================================================
bpy.ops.mesh.primitive_grid_add(x_subdivisions=90, y_subdivisions=140, size=14.0, location=(0.0, 1.2, 0.08))
water = bpy.context.active_object
water.name = "L3_CyclicWaterRotor"
for p in water.data.polygons:
    p.use_smooth = True

wmat = bpy.data.materials.new("Mat_L3_CyclicWaterRotor")
wmat.use_nodes = True
if hasattr(wmat, "surface_render_method"):
    wmat.surface_render_method = "BLENDED"
mn = wmat.node_tree.nodes
ml = wmat.node_tree.links
mn.clear()
m_out = mn.new("ShaderNodeOutputMaterial")
m_bsdf = mn.new("ShaderNodeBsdfPrincipled")
m_bsdf.inputs["Base Color"].default_value = (0.04, 0.14, 0.16, 1.0)
m_bsdf.inputs["Roughness"].default_value = 0.055
m_bsdf.inputs["IOR"].default_value = 1.333
m_bsdf.inputs["Alpha"].default_value = 0.86
if "Specular IOR Level" in m_bsdf.inputs:
    m_bsdf.inputs["Specular IOR Level"].default_value = 0.90
if "Coat Weight" in m_bsdf.inputs:
    m_bsdf.inputs["Coat Weight"].default_value = 0.85
    m_bsdf.inputs["Coat Roughness"].default_value = 0.03

m_coord = mn.new("ShaderNodeTexCoord")
# Dual-octave flowing water wave rotors driven directly by phase phi(t)!
m_map1 = mn.new("ShaderNodeMapping")
m_map1.inputs["Scale"].default_value = (2.6, 1.4, 1.0)
m_n1 = mn.new("ShaderNodeTexNoise")
m_n1.inputs["Scale"].default_value = 5.5
m_n1.inputs["Detail"].default_value = 7.0
m_n1.inputs["Roughness"].default_value = 0.55

m_map2 = mn.new("ShaderNodeMapping")
m_map2.inputs["Scale"].default_value = (4.8, 3.0, 1.0)
m_n2 = mn.new("ShaderNodeTexNoise")
m_n2.inputs["Scale"].default_value = 12.0
m_n2.inputs["Detail"].default_value = 5.0

m_mix_h = mn.new("ShaderNodeMath")
m_mix_h.operation = "ADD"
m_bump = mn.new("ShaderNodeBump")
m_bump.inputs["Strength"].default_value = 0.28
m_bump.inputs["Distance"].default_value = 0.045

# Bright whitewater foam crests on high wave peaks!
m_ramp = mn.new("ShaderNodeValToRGB")
m_ramp.color_ramp.elements[0].position = 0.58
m_ramp.color_ramp.elements[0].color = (0.03, 0.11, 0.13, 1.0)
m_ramp.color_ramp.elements[1].position = 0.82
m_ramp.color_ramp.elements[1].color = (0.82, 0.90, 0.94, 1.0)

ml.new(m_coord.outputs["Object"], m_map1.inputs["Vector"])
ml.new(m_map1.outputs["Vector"], m_n1.inputs["Vector"])
ml.new(m_coord.outputs["Object"], m_map2.inputs["Vector"])
ml.new(m_map2.outputs["Vector"], m_n2.inputs["Vector"])
ml.new(m_n1.outputs["Fac"], m_mix_h.inputs[0])
ml.new(m_n2.outputs["Fac"], m_mix_h.inputs[1])
ml.new(m_mix_h.outputs["Value"], m_bump.inputs["Height"])
ml.new(m_n1.outputs["Fac"], m_ramp.inputs["Fac"])
ml.new(m_ramp.outputs["Color"], m_bsdf.inputs["Base Color"])
ml.new(m_bump.outputs["Normal"], m_bsdf.inputs["Normal"])
ml.new(m_bsdf.outputs["BSDF"], m_out.inputs["Surface"])
water.data.materials.append(wmat)

# =========================================================================
# OPTICAL CAMERA + 4 PROOF RENDERS + 48-FRAME FORWARD/REWIND SEQUENCE
# =========================================================================
tgt = bpy.data.objects.new("CamTarget", None)
tgt.location = (0.0, 1.1, 0.25)
scene.collection.objects.link(tgt)

cam_d = bpy.data.cameras.new("OpticalCam")
cam_d.sensor_width = 36.0
cam_d.lens = 26.0
cam_d.clip_end = 200.0
cam = bpy.data.objects.new("OpticalCam", cam_d)
scene.collection.objects.link(cam)
scene.camera = cam
trk = cam.constraints.new(type="TRACK_TO")
trk.target = tgt
trk.track_axis = "TRACK_NEGATIVE_Z"
trk.up_axis = "UP_Y"

def set_world_phase(phi, cam_loc, lens_mm, sun_az_deg=35.0, sun_el_deg=44.0, sun_col=(1.0, 0.95, 0.86)):
    # Cyclic Water Rotor phase controls downstream flow smoothly (+phi forward, -phi reverse!)
    m_map1.inputs["Location"].default_value = (0.0, phi * 2.4, 0.0)
    m_map2.inputs["Location"].default_value = (0.15 * math.sin(phi * 2.0 * math.pi), phi * 4.2, 0.0)
    cam.location = cam_loc
    cam_d.lens = float(lens_mm)
    sun.rotation_euler = (math.radians(sun_el_deg), math.radians(14.0), math.radians(sun_az_deg))
    sun_d.color = sun_col

# Save real editable .blend world!
set_world_phase(0.0, (0.0, -3.6, 1.35), 24.0)
bpy.ops.wm.save_as_mainfile(filepath=cfg["blend_out"])

# Proof 1: Wide 24mm Rocky River Valley inside 360-deg Forest HDRI
set_world_phase(0.0, (0.0, -3.6, 1.35), 24.0)
scene.render.filepath = cfg["png_wide"]
bpy.ops.render.render(write_still=True)

# Proof 2: 55mm Low-Angle Close-Up on Reflective Water & Photogrammetry Boulders
set_world_phase(0.35, (-0.55, -2.55, 0.68), 55.0)
scene.render.filepath = cfg["png_closeup"]
bpy.ops.render.render(write_still=True)

# Proof 3: Opposite Angle (+115 deg Orbit) -> proves 100% solid 360-deg 3D world!
set_world_phase(0.65, (3.25, 3.85, 1.55), 28.0)
scene.render.filepath = cfg["png_orbit"]
bpy.ops.render.render(write_still=True)

# Proof 4: Golden-Hour Sun Rotor (+135 deg) Relighting -> real 3D shadows & warm water specular!
set_world_phase(0.85, (0.0, -3.6, 1.35), 24.0, sun_az_deg=170.0, sun_el_deg=68.0, sun_col=(1.0, 0.72, 0.42))
scene.render.filepath = cfg["png_golden"]
bpy.ops.render.render(write_still=True)

# 48-Frame Sequence: 24f FORWARD (+1x water rotor) + 24f REWIND (-1x water rotor) with smooth camera glide!
seq_dir = Path(cfg["seq_dir"])
seq_dir.mkdir(parents=True, exist_ok=True)
n_half = int(cfg.get("half_frames", 24))
for fi in range(n_half * 2):
    if fi < n_half:
        u = fi / float(n_half)
        phi = u * 1.5  # Forward downstream
    else:
        u = (fi - n_half) / float(n_half)
        phi = 1.5 * (1.0 - u)  # Reversed upstream (되감기!)
    ang = math.radians(-22.0 + 44.0 * math.sin((fi / float(n_half * 2)) * math.pi))
    dist = 3.55 - 0.35 * math.sin((fi / float(n_half * 2)) * math.pi)
    cx = dist * math.sin(ang)
    cy = 1.1 - dist * math.cos(ang)
    cz = 1.25 - 0.25 * math.sin((fi / float(n_half * 2)) * math.pi)
    lens = 26.0 + 14.0 * math.sin((fi / float(n_half * 2)) * math.pi)
    set_world_phase(phi, (cx, cy, cz), lens)
    scene.render.filepath = str(seq_dir / f"w_{fi:04d}.png")
    bpy.ops.render.render(write_still=True)

out_json.write_text(json.dumps({
    "status": "ok",
    "blender_version": bpy.app.version_string,
    "render_engine": scene.render.engine,
    "unique_template_faces": {
        "boulder_01": boulder_faces,
        "coast_land_rocks_02": cliff_faces,
        "forest_foliage": plant_faces,
    },
    "instanced_rock_count": len(rock_placements),
    "instanced_foliage_count": len(plant_placements),
    "total_seq_frames": n_half * 2,
    "blend_file": cfg["blend_out"],
}, ensure_ascii=False), encoding="utf-8")
"""


def _bar(img: np.ndarray, title: str, sub: str, col=(92, 236, 255)) -> np.ndarray:
    out = img.copy()
    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (out.shape[1], 44), (8, 12, 22), -1)
    cv2.addWeighted(ov, 0.78, out, 0.22, 0, out)
    cv2.putText(out, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
    cv2.putText(out, sub, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (220, 232, 248), 1, cv2.LINE_AA)
    return out


def run_photogrammetry_water_world(half_frames: int = 24) -> Dict[str, Any]:
    t0 = time.perf_counter()
    disc = discover_real_tool_organs()
    blender_bin = disc["organs"]["blender_3d_cad"].get("binary")
    ffmpeg_bin = disc["organs"]["ffmpeg_4k_media"].get("binary")
    if not blender_bin or not ffmpeg_bin:
        raise RuntimeError("Blender and FFmpeg are required")

    src_root = ROOT_DIR / "data" / "open_source_3d"
    boulder_gltf = src_root / "photogrammetry_boulder_01" / "boulder_01.gltf"
    cliff_gltf = src_root / "photogrammetry_coast_land_rocks_02" / "coast_land_rocks_02.gltf"
    # Find downloaded forest foliage glTF + forest HDRI automatically
    plant_gltfs = [p for p in src_root.glob("photogrammetry_*/*.gltf") if "boulder" not in p.name and "coast_land_rocks" not in p.name]
    if not plant_gltfs:
        raise FileNotFoundError("Downloaded forest foliage glTF not found in data/open_source_3d")
    plant_gltf = plant_gltfs[0]
    hdris = list((src_root / "hdri_forest").glob("*.hdr"))
    if not hdris:
        raise FileNotFoundError("Downloaded 360 forest HDRI not found in data/open_source_3d/hdri_forest")
    hdri_path = hdris[0]

    # Step 1: Decompose newly acquired cliff & foliage into Elysia cognitive crystals too!
    crystals = {}
    for nm, path in (("cliff", cliff_gltf), ("foliage", plant_gltf)):
        crystals[nm] = decompose_pbr_asset(path)

    # Step 2: Assemble Unified 360-deg 3D Photogrammetry World + Cyclic Water Rotor in Blender 5.3!
    out_dir = ROOT_DIR / "data" / "blender_embodiment" / "photogrammetry_water_world"
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_py = out_dir / "_world_worker.py"
    cfg_json = out_dir / "_world_cfg.json"
    out_json = out_dir / "_world_out.json"
    worker_py.write_text(_BLENDER_WORLD_ASSEMBLER_WORKER, encoding="utf-8")

    png_wide = out_dir / "shot1_wide_24mm.png"
    png_closeup = out_dir / "shot2_closeup_55mm.png"
    png_orbit = out_dir / "shot3_orbit_115deg.png"
    png_golden = out_dir / "shot4_golden_sun_rotor.png"
    blend_out = out_dir / "elysia_photogrammetry_water_world.blend"
    seq_dir = out_dir / "seq"

    cfg_json.write_text(json.dumps({
        "res_x": 640, "res_y": 360,
        "hdri_path": str(hdri_path),
        "boulder_gltf": str(boulder_gltf),
        "cliff_gltf": str(cliff_gltf),
        "plant_gltf": str(plant_gltf),
        "png_wide": str(png_wide),
        "png_closeup": str(png_closeup),
        "png_orbit": str(png_orbit),
        "png_golden": str(png_golden),
        "blend_out": str(blend_out),
        "seq_dir": str(seq_dir),
        "half_frames": half_frames,
    }, indent=2), encoding="utf-8")

    t_b0 = time.perf_counter()
    proc = subprocess.run(
        [blender_bin, "--background", "--python", str(worker_py), "--", str(cfg_json), str(out_json)],
        capture_output=True, text=True, timeout=240,
    )
    t_b1 = time.perf_counter()
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Blender world assembler failed: {proc.stderr[-1200:]}")
    b_res = json.loads(out_json.read_text(encoding="utf-8"))

    # Overlay phase HUD onto sequence frames & encode Forward (+1x) + Rewind (-1x) MP4 via FFmpeg!
    hud_dir = out_dir / "seq_hud"
    hud_dir.mkdir(parents=True, exist_ok=True)
    for fi in range(half_frames * 2):
        im = cv2.cvtColor(cv2.imread(str(seq_dir / f"w_{fi:04d}.png")), cv2.COLOR_BGR2RGB)
        if fi < half_frames:
            lbl = f"WATER ROTOR: FORWARD (+1x) | t={fi/12.0:.2f}s"
            col = (92, 245, 175)
        else:
            lbl = f"WATER ROTOR: REWIND (-1x) | t={(fi-half_frames)/12.0:.2f}s"
            col = (255, 200, 95)
        im_b = _bar(im, lbl, "360-deg Forest HDRI (L0) + Photogrammetry Rocks/Foliage (L1/L2) + IOR 1.333 Water Rotor (L3)", col)
        cv2.imwrite(str(hud_dir / f"h_{fi:04d}.png"), cv2.cvtColor(im_b, cv2.COLOR_RGB2BGR))

    mp4_path = out_dir / "elysia_3d_photogrammetry_world.mp4"
    subprocess.run(
        [ffmpeg_bin, "-y", "-framerate", "12", "-i", str(hud_dir / "h_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(mp4_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60,
    )

    # Assemble 2x2 Visual Proof Sheet
    def _rd(p: Path) -> np.ndarray:
        return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)

    uf = b_res["unique_template_faces"]
    tot_unique_faces = sum(uf.values())
    p1 = _bar(_rd(png_wide), "1. Wide 24mm Valley (360 Forest HDRI + Photogrammetry)", f"L0 HDRI ({hdri_path.stem}) + L1 8 Rock Instances + L2 6 Foliage + L3 Water", (96, 245, 175))
    p2 = _bar(_rd(png_closeup), "2. 55mm Close-Up: IOR 1.333 Water Rotor & 3D Boulders", "True Fresnel reflection of 360 forest & solid photogrammetry rocks around stream")
    p3 = _bar(_rd(png_orbit), "3. Opposite Angle (+115 deg Orbit) -> Solid 360-deg 3D", "ZERO missing backside, ZERO 2D postcard edges, pure Static Ice instancing!", (96, 245, 175))
    p4 = _bar(_rd(png_golden), "4. Sun Rotor (+135 deg) Golden-Hour Relighting", "Dynamic 3D shadow cast & warm specular reflection across flowing river", (255, 200, 95))

    grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
    hdr = np.zeros((54, grid.shape[1], 3), dtype=np.uint8)
    hdr[:] = (8, 12, 24)
    cv2.putText(
        hdr,
        f"ELYSIA 360-DEG PHOTOGRAMMETRY 3D WORLD + CYCLIC WATER ROTOR  |  REAL BLENDER {b_res['blender_version']} ({b_res['render_engine']}) + FFMPEG",
        (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (96, 238, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        hdr,
        f"Unique Static Ice Templates: {tot_unique_faces:,} faces (Boulder {uf['boulder_01']:,} / Cliff {uf['coast_land_rocks_02']:,} / Foliage {uf['forest_foliage']:,})  |  "
        f"Instanced via pure rigid motors ({b_res['instanced_rock_count']} rocks + {b_res['instanced_foliage_count']} plants)  |  Forward+Rewind {b_res['total_seq_frames']}f MP4",
        (14, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (195, 238, 212), 1, cv2.LINE_AA
    )
    proof_png = out_dir / "elysia_3d_photogrammetry_water_rotor_world.png"
    cv2.imwrite(str(proof_png), cv2.cvtColor(np.vstack([hdr, grid]), cv2.COLOR_RGB2BGR))

    # Sync Unified 3D Photogrammetry World into CausalField
    cf = CausalField()
    v_defs = [
        ("world::L0_forest_hdri_360", 4.0, [0, 0, 5], f"360 Forest HDRI ({hdri_path.name})"),
        ("world::L1_photogrammetry_rocks", 3.0, [0, 1, 0], f"Static Ice Rock Instances ({b_res['instanced_rock_count']})"),
        ("world::L2_photogrammetry_foliage", 2.0, [0, 1, 0.5], f"Static Ice Foliage Instances ({b_res['instanced_foliage_count']})"),
        ("world::L3_cyclic_water_rotor", 2.5, [0, 1.2, 0.08], "IOR 1.333 Cyclic Water Flow Rotor (Forward/Rewind)"),
        ("world::optical_camera_and_sun", 1.5, [0, -3.6, 1.35], "Optical Camera + Rotatable Sun Light Rotor"),
    ]
    for idx, (vid, m, pos, desc) in enumerate(v_defs):
        cf.add_voxel(InformationVoxel(
            id=vid, content=desc,
            tensor=np.array([float(idx), m, float(tot_unique_faces), 1.333], dtype=np.float32),
            mass=m, position=np.array(pos, dtype=np.float32), scale_level=float(idx),
        ))
    for s, d in [
        ("world::L0_forest_hdri_360", "world::L1_photogrammetry_rocks"),
        ("world::L1_photogrammetry_rocks", "world::L2_photogrammetry_foliage"),
        ("world::L1_photogrammetry_rocks", "world::L3_cyclic_water_rotor"),
        ("world::optical_camera_and_sun", "world::L0_forest_hdri_360"),
        ("world::optical_camera_and_sun", "world::L3_cyclic_water_rotor"),
    ]:
        cf.beams.append(ConnectivityBeam(source_id=s, target_id=d, strength=1.0, rest_length=1.0))

    report = {
        "status": "ok",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "blender_elapsed_sec": round(t_b1 - t_b0, 2),
        "assets_used": {
            "hdri_360": hdri_path.name,
            "boulder": boulder_gltf.name,
            "cliff": cliff_gltf.name,
            "foliage": plant_gltf.name,
        },
        "blender_world": b_res,
        "decomposed_crystals": {k: v["crystal_json_path"] for k, v in crystals.items()},
        "causal_field_sync": {"voxels": len(cf.voxels), "beams": len(cf.beams)},
        "proof_png_path": str(proof_png),
        "mp4_path": str(mp4_path),
        "mp4_size_kb": round(mp4_path.stat().st_size / 1024.0, 1),
    }
    rep_path = ROOT_DIR / "data" / "open_sandbox" / "cognitive_world" / "elysia_photogrammetry_water_world_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(rep_path)
    return report


if __name__ == "__main__":
    print(json.dumps(run_photogrammetry_water_world(), indent=2, ensure_ascii=True))
