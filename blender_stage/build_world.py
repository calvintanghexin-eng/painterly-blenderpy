"""Stage 1: Build world.blend (seamless 3-ring terrain, shallow hollows, 14.5m lone tree, western sea sheet,
orientation empty, F1-F6 camera), synced stepped 3-tier + cloud-shadow Cycles shaders,
generate world-fixed stroke anchors (world_anchors.npz), and render all Stage 1 check screenshots.
Run via: blender --background --python blender_stage/build_world.py
"""
import os
import sys
import math
import time
from pathlib import Path
import numpy as np
import bpy
import bmesh
from mathutils import Vector, Matrix

ROOT = os.environ.get("PAINTERLY_ROOT") or str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, "blender_stage"))
sys.path.insert(0, os.path.join(ROOT, "painter_stage"))

import terrain_math as tm
import palette as pal


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    scene.render.fps = int(tm.FPS)
    scene.render.fps_base = 1.0
    scene.frame_start = 0
    scene.frame_end = tm.TOTAL_FRAMES - 1


def add_orientation_marker():
    """Section 6.1: Non-rendering orientation marker documenting North (+Y) and Wind (+X)."""
    emp = bpy.data.objects.new("Orientation_North_PosY_Wind_PosX", None)
    emp.empty_display_type = 'ARROWS'
    emp.empty_display_size = 3.0
    emp.location = (0.0, 0.0, 1.5)
    emp.hide_render = True
    bpy.context.collection.objects.link(emp)


def build_terrain_mesh():
    """Seamless radial-grid terrain mesh from 0m to 4600m with smooth C-inf radial spacing (ZERO ring seams!)."""
    cx, cy = -0.45, 0.0
    # Smooth exponential radial spacing from 0.06m to 4600m so mesh density transitions seamlessly everywhere!
    # Combine gentle linear inside hollow (<2.2m) + continuous geomspace from 2.3m to 4600m
    r_inner = np.linspace(0.06, 2.2, 28)
    r_outer = np.geomspace(2.35, 4600.0, 118)
    radii = np.concatenate([r_inner, r_outer])
    n_ang = 180
    angles = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)

    mesh = bpy.data.meshes.new("Meadow_Terrain_Mesh")
    bm = bmesh.new()

    z_c = float(tm.terrain_height(cx, cy))
    v_center = bm.verts.new((cx, cy, z_c))

    rings = []
    for r in radii:
        xs = cx + r * np.cos(angles)
        ys = cy + r * np.sin(angles)
        zs = tm.terrain_height(xs, ys)
        # Sculpted painterly contour micro-mounds in foreground/midground (r < 32m) to break smooth 3D planes
        if r < 32.0:
            env_f = float(tm.smoothstep(0.55, 2.2, r) * (1.0 - tm.smoothstep(18.0, 32.0, r)))
            if env_f > 1e-4:
                zs = zs + tm.painterly_facet_displacement(xs, ys, zs, scale=0.85, amplitude=0.055 * env_f, levels=5, seed=2026)
        ring_v = [bm.verts.new((float(xs[i]), float(ys[i]), float(zs[i]))) for i in range(n_ang)]
        rings.append(ring_v)

    r0 = rings[0]
    for i in range(n_ang):
        bm.faces.new((v_center, r0[i], r0[(i + 1) % n_ang]))

    for ri in range(len(rings) - 1):
        ra = rings[ri]
        rb = rings[ri + 1]
        for i in range(n_ang):
            j = (i + 1) % n_ang
            bm.faces.new((ra[i], rb[i], rb[j], ra[j]))

    bm.to_mesh(mesh)
    bm.free()

    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new("Meadow_Terrain", mesh)
    obj.pass_index = 1
    bpy.context.collection.objects.link(obj)
    return obj


def build_lone_tree():
    """Section 4.4 & Stage 1 Fix #5: Lone tree at NE (210, 210), ~14.5m tall:
    1 sturdy slightly tapered trunk + 4 broad overlapping sculpted canopy clusters recognizable from 0.3m low camera!
    """
    tx, ty = 210.0, 210.0
    tz = float(tm.terrain_height(tx, ty))

    # Trunk (~7.2m tall extending into canopy core, sturdy readable silhouette at 300m)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=14,
        radius1=0.95,
        radius2=0.52,
        depth=7.8,
        matrix=Matrix.Translation((tx, ty, tz + 3.6)),
    )
    m_trunk = bpy.data.meshes.new("LoneTree_Trunk_Mesh")
    bm.to_mesh(m_trunk)
    bm.free()
    m_trunk.polygons.foreach_set("use_smooth", [True] * len(m_trunk.polygons))
    obj_trunk = bpy.data.objects.new("LoneTree_Trunk", m_trunk)
    obj_trunk.pass_index = 2
    bpy.context.collection.objects.link(obj_trunk)

    # 4 broad overlapping organic canopy clusters (~15m wide, total tree height ~14.8m!)
    lobes = [
        # (ox, oy, oz_above_ground, sx, sy, sz)
        ( 0.0,  0.0, 10.6, 6.4, 5.8, 4.1),  # broad central dome (top ~14.7m)
        (-4.8,  2.2,  8.9, 4.8, 4.5, 3.3),  # wide NW shoulder mass
        ( 5.0, -1.8,  9.2, 5.0, 4.6, 3.4),  # wide SE shoulder mass
        ( 0.9,  1.8, 12.6, 4.2, 4.0, 2.7),  # gentle crown puff (top ~15.3m)
    ]
    bm_c = bmesh.new()
    for li, (ox, oy, oz, sx, sy, sz) in enumerate(lobes):
        mat = Matrix.Translation((tx + ox, ty + oy, tz + oz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
        ret = bmesh.ops.create_icosphere(bm_c, subdivisions=3, radius=1.0, matrix=mat)
        # Sculpted impasto foliage planes so the canopy silhouette reads as hand-painted clusters, not smooth spheres
        for v in ret["verts"]:
            disp = float(tm.painterly_facet_displacement(
                v.co.x - tx, v.co.y - ty, v.co.z - tz, scale=0.55, amplitude=0.42, levels=4, seed=5100 + li * 31
            ))
            n_dir = (v.co - Vector((tx + ox, ty + oy, tz + oz))).normalized()
            v.co += n_dir * disp
    m_can = bpy.data.meshes.new("LoneTree_Canopy_Mesh")
    bm_c.to_mesh(m_can)
    bm_c.free()
    m_can.polygons.foreach_set("use_smooth", [False] * len(m_can.polygons))
    obj_can = bpy.data.objects.new("LoneTree_Canopy", m_can)
    obj_can.pass_index = 3
    bpy.context.collection.objects.link(obj_can)
    return obj_trunk, obj_can


def build_sculpted_meadow_props(sky1):
    """Build 3D sculpted painterly props for Shot 05-03b / 05-04:
      - Elma_StrawHat: sculpted woven brim + faceted crown + fluttering ribbon (pass_index=7)
      - Elma_LinenSkirt: sculpted pleated linen skirt hem with gouache fold planes (pass_index=8)
      - Meadow_ForegroundTufts: multi-layered sculpted grass & wildflower tuft clusters around the hollow rim
    """
    props = {}

    # 1. Sculpted 3D Straw Hat with fuller rounded woven dome crown & draped ribbon bow (Round 70)
    hat_geom = tm.sculpted_straw_hat_geometry(center=(-0.62, 0.14, 0.0))
    m_hat = bpy.data.meshes.new("Elma_StrawHat_Mesh")
    m_hat.from_pydata([tuple(v) for v in hat_geom["verts"]], [], hat_geom["faces"])
    m_hat.polygons.foreach_set("use_smooth", [False] * len(m_hat.polygons))
    m_hat.update()
    obj_hat = bpy.data.objects.new("Elma_StrawHat", m_hat)
    obj_hat.pass_index = 7
    mat_hat = make_3tier_material(
        "Mat_Elma_StrawHat_Impasto",
        np.array([0.935, 0.820, 0.440], dtype=np.float32),
        np.array([0.816, 0.576, 0.214], dtype=np.float32),
        np.array([0.456, 0.248, 0.094], dtype=np.float32),
        sky1["horizon"], sky1["sun_dir"],
        fog_start=45.0, fog_far=1400.0, max_fog=0.70,
        t_mid=0.18, t_bright=0.52,
        normal_perturb_strength=0.22, normal_noise_scale=10.5,
        warm_sun_tint=0.20, cool_shadow_tint=0.16, shadow_mode="olive",
    )
    # Round 12: Add concentric woven straw-coil ShaderNodeTexWave ('RINGS') modulation to Mat_Elma_StrawHat_Impasto
    if mat_hat.use_nodes and mat_hat.node_tree is not None:
        nt_h = mat_hat.node_tree
        tc_h = nt_h.nodes.new("ShaderNodeTexCoord")
        wave_h = nt_h.nodes.new("ShaderNodeTexWave")
        wave_h.wave_type = 'RINGS'
        wave_h.inputs["Scale"].default_value = 18.0
        wave_h.inputs["Detail"].default_value = 3.5
        nt_h.links.new(tc_h.outputs["Generated"], wave_h.inputs["Vector"])
    # Round 36 + Round 70: Crisp warm-cream folded ribbon bow & smooth hatband shading
    hb_pig = hat_geom["hatband_pigments"]
    mat_rib = make_3tier_material(
        "Mat_Elma_HatRibbon_Impasto",
        hb_pig["sunlit_cream"],
        np.array([0.894, 0.851, 0.745], dtype=np.float32),
        hb_pig["cool_periwinkle"],
        sky1["horizon"], sky1["sun_dir"],
        fog_start=45.0, fog_far=1400.0, max_fog=0.70,
        t_mid=0.18, t_bright=0.52,
        normal_perturb_strength=0.06, normal_noise_scale=9.0,
        warm_sun_tint=0.10, cool_shadow_tint=0.14, shadow_mode="indigo",
    )
    obj_hat.data.materials.append(mat_hat)
    obj_hat.data.materials.append(mat_rib)
    for poly, pid in zip(m_hat.polygons, hat_geom["part_ids"]):
        poly.material_index = 1 if int(pid) == 2 else 0
    bpy.context.collection.objects.link(obj_hat)
    props["Elma_StrawHat"] = obj_hat

    # 2. Sculpted 3D Angular Faceted Pleated Linen Skirt (Round 70)
    skirt_geom = tm.sculpted_linen_skirt_geometry(origin=(-0.92, -0.22, 0.0))
    m_sk = bpy.data.meshes.new("Elma_LinenSkirt_Mesh")
    m_sk.from_pydata([tuple(v) for v in skirt_geom["verts"]], [], skirt_geom["faces"])
    m_sk.polygons.foreach_set("use_smooth", [False] * len(m_sk.polygons))
    m_sk.update()
    obj_sk = bpy.data.objects.new("Elma_LinenSkirt", m_sk)
    obj_sk.pass_index = 8
    sk_pig = skirt_geom["pigments"]
    mat_sk = make_3tier_material(
        "Mat_Elma_LinenSkirt_Impasto",
        sk_pig["ivory_ridge"],
        np.array([0.702, 0.725, 0.788], dtype=np.float32),
        np.array([0.592, 0.624, 0.698], dtype=np.float32),
        sky1["horizon"], sky1["sun_dir"],
        fog_start=45.0, fog_far=1400.0, max_fog=0.70,
        t_mid=0.26, t_bright=0.58,
        normal_perturb_strength=0.18, normal_noise_scale=7.5,
        warm_sun_tint=0.12, cool_shadow_tint=0.18, shadow_mode="indigo",
    )
    # Round 12: Add directional linen-crease ShaderNodeTexWave ('BANDS') modulation to Mat_Elma_LinenSkirt_Impasto
    if mat_sk.use_nodes and mat_sk.node_tree is not None:
        nt_s = mat_sk.node_tree
        tc_s = nt_s.nodes.new("ShaderNodeTexCoord")
        wave_s = nt_s.nodes.new("ShaderNodeTexWave")
        wave_s.wave_type = 'BANDS'
        wave_s.inputs["Scale"].default_value = 9.5
        wave_s.inputs["Detail"].default_value = 2.8
        nt_s.links.new(tc_s.outputs["Generated"], wave_s.inputs["Vector"])
    obj_sk.data.materials.append(mat_sk)
    bpy.context.collection.objects.link(obj_sk)
    props["Elma_LinenSkirt"] = obj_sk

    # 3. Sculpted Multi-Layered Foreground Grass & Wildflower Tuft Clusters around West Hollow
    bm_t = bmesh.new()
    rng_t = np.random.default_rng(77031)
    for ti in range(42):
        ang = float(rng_t.uniform(0.0, 2.0 * math.pi))
        rad = float(rng_t.uniform(0.45, 2.10))
        gx = -0.55 + rad * math.cos(ang)
        gy = 0.02 + rad * math.sin(ang)
        gz = float(tm.terrain_height(gx, gy))
        bh = float(rng_t.uniform(0.28, 0.54))
        bw = float(rng_t.uniform(0.028, 0.056))
        # Unified wind-bent east-northeast lean matching 05-03b laid-down breeze
        lean_x = float(rng_t.uniform(0.08, 0.19))
        lean_y = float(rng_t.uniform(-0.04, 0.07))
        ca, sa = math.cos(ang + 1.57), math.sin(ang + 1.57)
        v0 = bm_t.verts.new((gx - bw * ca, gy - bw * sa, gz - 0.02))
        v1 = bm_t.verts.new((gx + bw * ca, gy + bw * sa, gz - 0.02))
        v2 = bm_t.verts.new((gx + 0.55 * lean_x + 0.62 * bw * ca, gy + 0.55 * lean_y + 0.62 * bw * sa, gz + 0.54 * bh))
        v3 = bm_t.verts.new((gx + 0.55 * lean_x - 0.62 * bw * ca, gy + 0.55 * lean_y - 0.62 * bw * sa, gz + 0.54 * bh))
        v4 = bm_t.verts.new((gx + lean_x, gy + lean_y, gz + bh))
        bm_t.faces.new((v0, v1, v2, v3))
        bm_t.faces.new((v3, v2, v4))
    m_tufts = bpy.data.meshes.new("Meadow_ForegroundTufts_Mesh")
    bm_t.to_mesh(m_tufts)
    bm_t.free()
    m_tufts.polygons.foreach_set("use_smooth", [False] * len(m_tufts.polygons))
    obj_tufts = bpy.data.objects.new("Meadow_ForegroundTufts", m_tufts)
    obj_tufts.pass_index = 1
    mat_tufts = make_3tier_material(
        "Mat_Meadow_ForegroundTufts_Impasto",
        np.array([0.85, 0.89, 0.45], dtype=np.float32),
        np.array([0.62, 0.72, 0.30], dtype=np.float32),
        np.array([0.32, 0.44, 0.21], dtype=np.float32),
        sky1["horizon"], sky1["sun_dir"],
        fog_start=38.0, fog_far=1400.0, max_fog=0.72,
        t_mid=0.16, t_bright=0.48,
        normal_perturb_strength=0.14, normal_noise_scale=10.5,
        warm_sun_tint=0.18, cool_shadow_tint=0.16, shadow_mode="olive",
    )
    obj_tufts.data.materials.append(mat_tufts)
    bpy.context.collection.objects.link(obj_tufts)
    props["Meadow_ForegroundTufts"] = obj_tufts

    return props


def build_sea_line():
    """Section 4.4 & Stage 1 Fix #4: Flat distant western ocean sheet ONLY in the West
    (X in [-4500, -1100], Y in [-2400, 2400]), peeking as a razor-thin shimmering band slightly brighter than horizon!
    """
    bm = bmesh.new()
    nx, ny = 24, 32
    xs = np.linspace(-4500.0, -1100.0, nx)
    ys = np.linspace(-2400.0, 2400.0, ny)
    verts = []
    for x in xs:
        row = []
        for y in ys:
            r = math.hypot(x, y)
            rc = max(r - 2200.0, 0.0)
            # Rests slightly above dipped western coastal basin (-15.5m) so a razor-thin shining band shows ONLY West!
            z = -10.8 - 0.0000046 * (rc * rc)
            row.append(bm.verts.new((float(x), float(y), float(z))))
        verts.append(row)
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            bm.faces.new((verts[ix][iy], verts[ix + 1][iy], verts[ix + 1][iy + 1], verts[ix][iy + 1]))
    m_sea = bpy.data.meshes.new("Western_SeaLine_Mesh")
    bm.to_mesh(m_sea)
    bm.free()
    obj_sea = bpy.data.objects.new("Western_SeaLine", m_sea)
    obj_sea.pass_index = 4
    bpy.context.collection.objects.link(obj_sea)
    return obj_sea


def _srgb_to_lin(c):
    return tuple(float(np.clip(v, 0.0, 1.0) ** 2.2) for v in c) + (1.0,)


def _build_cloud_shadow_mask_node(nt, pos_socket, frame_idx=0):
    """Build exact Cycles shader node graph matching tm.cloud_shadow_at(x, y, frame_idx, sky_id=1)!
    Evaluates separate organic multi-lobe cloud shadows with soft-yet-clear boundaries (0.76..1.04),
    drifting West -> East (+X) identically to Painter Stage.
    """
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos_socket, sep.inputs["Vector"])

    lobes = tm.get_cloud_shadow_lobes_at_frame(frame_idx)
    max_node = None

    for cx, cy, rx, ry in lobes:
        # dx = (x - cx) / rx
        sub_x = nt.nodes.new("ShaderNodeMath"); sub_x.operation = 'SUBTRACT'
        nt.links.new(sep.outputs["X"], sub_x.inputs[0])
        sub_x.inputs[1].default_value = float(cx)

        div_x = nt.nodes.new("ShaderNodeMath"); div_x.operation = 'DIVIDE'
        nt.links.new(sub_x.outputs["Value"], div_x.inputs[0])
        div_x.inputs[1].default_value = float(rx)

        sq_x = nt.nodes.new("ShaderNodeMath"); sq_x.operation = 'MULTIPLY'
        nt.links.new(div_x.outputs["Value"], sq_x.inputs[0])
        nt.links.new(div_x.outputs["Value"], sq_x.inputs[1])

        # dy = (y - cy) / ry
        sub_y = nt.nodes.new("ShaderNodeMath"); sub_y.operation = 'SUBTRACT'
        nt.links.new(sep.outputs["Y"], sub_y.inputs[0])
        sub_y.inputs[1].default_value = float(cy)

        div_y = nt.nodes.new("ShaderNodeMath"); div_y.operation = 'DIVIDE'
        nt.links.new(sub_y.outputs["Value"], div_y.inputs[0])
        div_y.inputs[1].default_value = float(ry)

        sq_y = nt.nodes.new("ShaderNodeMath"); sq_y.operation = 'MULTIPLY'
        nt.links.new(div_y.outputs["Value"], sq_y.inputs[0])
        nt.links.new(div_y.outputs["Value"], sq_y.inputs[1])

        add_sq = nt.nodes.new("ShaderNodeMath"); add_sq.operation = 'ADD'
        nt.links.new(sq_x.outputs["Value"], add_sq.inputs[0])
        nt.links.new(sq_y.outputs["Value"], add_sq.inputs[1])

        dist = nt.nodes.new("ShaderNodeMath"); dist.operation = 'SQRT'
        nt.links.new(add_sq.outputs["Value"], dist.inputs[0])

        # Soft-yet-clear cloud shadow contour: 1 inside d<=0.76, smooth edge 0.76..1.04, 0 outside!
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.interpolation_type = 'SMOOTHSTEP'
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.76
        mr.inputs["From Max"].default_value = 1.04
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        nt.links.new(dist.outputs["Value"], mr.inputs["Value"])

        if max_node is None:
            max_node = mr
        else:
            mx = nt.nodes.new("ShaderNodeMath"); mx.operation = 'MAXIMUM'
            nt.links.new(max_node.outputs[0], mx.inputs[0])
            nt.links.new(mr.outputs["Result"], mx.inputs[1])
            max_node = mx

    return max_node.outputs[0]


def make_3tier_material(name, c_bright, c_mid, c_dark, c_horizon, sun_dir,
                        fog_start=55.0, fog_far=2200.0, max_fog=0.985,
                        enable_cloud_shadows=False, frame_idx=0,
                        t_mid=0.558, t_bright=0.602,
                        normal_perturb_strength=0.12,
                        normal_noise_scale=3.2,
                        warm_sun_tint=0.12,
                        cool_shadow_tint=0.16,
                        shadow_mode="indigo",
                        foliage_silhouette_breakup=0.0):
    """Section 6.5 & Round 3 Painterly Cycles Emission Shader:
    - Strictly STEPPED 3-tier color blocks (CONSTANT ColorRamp: Bright / Mid / Dark, ZERO smooth 3D shading!)
    - Warm sunlit highlight vs. cool indigo/olive cel-shadow temperature tinting via `tm.compute_painterly_cel_triad`
    - World-space procedural painterly normal perturbation breaking up straight CG cel boundaries like brushwork
    - Optional organic foliage silhouette breakup (`foliage_silhouette_breakup > 0`) for canopy/grass clusters
    - Separate multi-lobe cloud shadows (Sky 1) step each ground color cleanly DOWN by ONE tier
      (shifted subtly toward moonlit blue, NEVER grey/muddy!), with soft-yet-clear cloud borders!
    - Smooth exponential aerial perspective melting softly into exact horizon color (0.985 by 2200m),
      eliminating any hard bright horizon rim!
    """
    c_bright_t, c_mid_t, c_dark_t = tm.compute_painterly_cel_triad(
        c_bright, c_mid, c_dark,
        warm_sun_tint=warm_sun_tint,
        cool_shadow_tint=cool_shadow_tint,
        shadow_mode=shadow_mode,
    )

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    cam_data = nt.nodes.new("ShaderNodeCameraData")

    normal_sock = geom.outputs["Normal"]
    if float(normal_perturb_strength) > 1e-4:
        # World-space brush-scale noise perturbs the surface normal before the cel dot product,
        # turning razor-straight polygon cel edges into painterly organic gouache transitions.
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = float(normal_noise_scale)
        noise.inputs["Detail"].default_value = 3.2
        noise.inputs["Roughness"].default_value = 0.58
        nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

        sub_half = nt.nodes.new("ShaderNodeVectorMath")
        sub_half.operation = 'SUBTRACT'
        sub_half.inputs[1].default_value = (0.5, 0.5, 0.5)
        nt.links.new(noise.outputs["Color"], sub_half.inputs[0])

        scale_n = nt.nodes.new("ShaderNodeVectorMath")
        scale_n.operation = 'SCALE'
        scale_n.inputs["Scale"].default_value = float(normal_perturb_strength) * 2.0
        nt.links.new(sub_half.outputs["Vector"], scale_n.inputs[0])

        add_n = nt.nodes.new("ShaderNodeVectorMath")
        add_n.operation = 'ADD'
        nt.links.new(geom.outputs["Normal"], add_n.inputs[0])
        nt.links.new(scale_n.outputs["Vector"], add_n.inputs[1])

        norm_n = nt.nodes.new("ShaderNodeVectorMath")
        norm_n.operation = 'NORMALIZE'
        nt.links.new(add_n.outputs["Vector"], norm_n.inputs[0])
        normal_sock = norm_n.outputs["Vector"]

    # Perturbed Normal · SunDir
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = 'DOT_PRODUCT'
    sx, sy, sz = sun_dir / np.linalg.norm(sun_dir)
    dot.inputs[1].default_value = (float(sx), float(sy), float(sz))
    nt.links.new(normal_sock, dot.inputs[0])

    # Crisp STEPPED 3-tier sunlit color ramp (CONSTANT interpolation -> clean flat color blocks!)
    ramp_lit = nt.nodes.new("ShaderNodeValToRGB")
    ramp_lit.color_ramp.interpolation = 'CONSTANT'
    e = ramp_lit.color_ramp.elements
    e[0].position = 0.0
    e[0].color = _srgb_to_lin(c_dark_t)
    e[1].position = float(t_bright)
    e[1].color = _srgb_to_lin(c_bright_t)
    e_m = ramp_lit.color_ramp.elements.new(float(t_mid))
    e_m.color = _srgb_to_lin(c_mid_t)
    nt.links.new(dot.outputs["Value"], ramp_lit.inputs["Fac"])

    color_sock = ramp_lit.outputs["Color"]

    if enable_cloud_shadows:
        # Cloud shadow steps color cleanly DOWN by 1 tier with subtle moonlit-blue coolness (NEVER grey!):
        # Bright -> Mid (slightly cool moonlit blue), Mid -> Dark (moonlit), Dark -> Deeper Moonlit Dark!
        c_mid_sh = c_mid_t * 0.88 + pal.MOON_BLUE * 0.12
        c_dark_sh = c_dark_t * 0.82 + pal.MOON_BLUE * 0.18
        c_deep_sh = c_dark_t * 0.70 + pal.MOON_BLUE * 0.30

        ramp_sh = nt.nodes.new("ShaderNodeValToRGB")
        ramp_sh.color_ramp.interpolation = 'CONSTANT'
        es = ramp_sh.color_ramp.elements
        es[0].position = 0.0
        es[0].color = _srgb_to_lin(c_deep_sh)
        es[1].position = float(t_bright)
        es[1].color = _srgb_to_lin(c_mid_sh)     # Bright -> Mid!
        es_m = ramp_sh.color_ramp.elements.new(float(t_mid))
        es_m.color = _srgb_to_lin(c_dark_sh)      # Mid -> Dark!
        nt.links.new(dot.outputs["Value"], ramp_sh.inputs["Fac"])

        sh_mask = _build_cloud_shadow_mask_node(nt, geom.outputs["Position"], frame_idx=frame_idx)
        mix_sh = nt.nodes.new("ShaderNodeMix")
        mix_sh.data_type = 'RGBA'
        nt.links.new(sh_mask, mix_sh.inputs["Factor"])
        nt.links.new(ramp_lit.outputs["Color"], mix_sh.inputs["A"])
        nt.links.new(ramp_sh.outputs["Color"], mix_sh.inputs["B"])
        color_sock = mix_sh.outputs["Result"]

    # Smooth distance-based aerial perspective melting into exact horizon sky color (Fix #2 & #4!)
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = float(fog_start)
    map_r.inputs["From Max"].default_value = float(fog_far)
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0
    nt.links.new(cam_data.outputs["View Z Depth"], map_r.inputs["Value"])

    # Gentle exponential-like curve: 1 - (1 - t)^2.4
    inv1 = nt.nodes.new("ShaderNodeMath"); inv1.operation = 'SUBTRACT'
    inv1.inputs[0].default_value = 1.0
    nt.links.new(map_r.outputs["Result"], inv1.inputs[1])

    pw = nt.nodes.new("ShaderNodeMath"); pw.operation = 'POWER'
    nt.links.new(inv1.outputs["Value"], pw.inputs[0])
    pw.inputs[1].default_value = 2.4

    fog_t = nt.nodes.new("ShaderNodeMath"); fog_t.operation = 'SUBTRACT'
    fog_t.inputs[0].default_value = 1.0
    nt.links.new(pw.outputs["Value"], fog_t.inputs[1])

    fog_fac = nt.nodes.new("ShaderNodeMath"); fog_fac.operation = 'MULTIPLY'
    nt.links.new(fog_t.outputs["Value"], fog_fac.inputs[0])
    fog_fac.inputs[1].default_value = float(max_fog)

    mix_fog = nt.nodes.new("ShaderNodeMix")
    mix_fog.data_type = 'RGBA'
    mix_fog.inputs["B"].default_value = _srgb_to_lin(c_horizon)
    nt.links.new(fog_fac.outputs["Value"], mix_fog.inputs["Factor"])
    nt.links.new(color_sock, mix_fog.inputs["A"])

    nt.links.new(mix_fog.outputs["Result"], emit.inputs["Color"])

    if float(foliage_silhouette_breakup) > 1e-4:
        # Organic grazing-angle painterly foliage breakup using Fresnel + world noise -> MixShader(Transparent, Emission)
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix_s = nt.nodes.new("ShaderNodeMixShader")
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.38
        f_noise = nt.nodes.new("ShaderNodeTexNoise")
        f_noise.inputs["Scale"].default_value = max(2.2, float(normal_noise_scale) * 1.4)
        f_noise.inputs["Detail"].default_value = 4.0
        nt.links.new(geom.outputs["Position"], f_noise.inputs["Vector"])

        edge_mul = nt.nodes.new("ShaderNodeMath"); edge_mul.operation = 'MULTIPLY'
        nt.links.new(lw.outputs["Facing"], edge_mul.inputs[0])
        edge_mul.inputs[1].default_value = float(foliage_silhouette_breakup)

        cut_cmp = nt.nodes.new("ShaderNodeMath"); cut_cmp.operation = 'GREATER_THAN'
        nt.links.new(f_noise.outputs["Fac"], cut_cmp.inputs[0])
        nt.links.new(edge_mul.outputs["Value"], cut_cmp.inputs[1])

        nt.links.new(cut_cmp.outputs["Value"], mix_s.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix_s.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix_s.inputs[2])
        nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_flat_material(name, rgb, c_horizon=None, fog_far=1400.0, max_fog=0.72):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    if c_horizon is not None:
        cam_data = nt.nodes.new("ShaderNodeCameraData")
        map_r = nt.nodes.new("ShaderNodeMapRange")
        map_r.clamp = True
        map_r.inputs["From Min"].default_value = 50.0
        map_r.inputs["From Max"].default_value = float(fog_far)
        map_r.inputs["To Min"].default_value = 0.0
        map_r.inputs["To Max"].default_value = float(max_fog)
        nt.links.new(cam_data.outputs["View Z Depth"], map_r.inputs["Value"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.inputs["A"].default_value = _srgb_to_lin(rgb)
        mix.inputs["B"].default_value = _srgb_to_lin(c_horizon)
        nt.links.new(map_r.outputs["Result"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], emit.inputs["Color"])
    else:
        emit.inputs["Color"].default_value = _srgb_to_lin(rgb)
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def setup_world_sky(sky_id=1):
    sky = pal.get_sky(sky_id)
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Meadow_Sky_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")

    # Ray Z in [0..1] mapped smoothly with soft horizon band so sky & distant terrain meet seamlessly!
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = 0.0
    map_r.inputs["From Max"].default_value = 0.85
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0

    pw = nt.nodes.new("ShaderNodeMath"); pw.operation = 'POWER'
    pw.inputs[1].default_value = 0.72

    # Round 16: Spatially locked fine cold-press paper-tooth atmospheric dithering to eliminate 3D sky banding
    tooth_noise = nt.nodes.new("ShaderNodeTexNoise")
    tooth_noise.inputs["Scale"].default_value = 48.0
    tooth_noise.inputs["Detail"].default_value = 6.0
    tooth_noise.inputs["Roughness"].default_value = 0.62

    tooth_sub = nt.nodes.new("ShaderNodeMath"); tooth_sub.operation = 'SUBTRACT'
    tooth_sub.inputs[1].default_value = 0.5
    tooth_mul = nt.nodes.new("ShaderNodeMath"); tooth_mul.operation = 'MULTIPLY'
    tooth_mul.inputs[1].default_value = 0.022
    fac_dither = nt.nodes.new("ShaderNodeMath"); fac_dither.operation = 'ADD'
    fac_dither.use_clamp = True

    # Smooth 4-stop B_SPLINE tonal gradient (horizon -> lower-mid sky -> upper-mid sky -> zenith)
    c_hor = np.asarray(sky["horizon"], dtype=np.float32)
    c_zen = np.asarray(sky["zenith"], dtype=np.float32)
    c_low_mid = np.clip(0.68 * c_hor + 0.32 * c_zen, 0.032, 0.962)
    c_hi_mid = np.clip(0.28 * c_hor + 0.72 * c_zen, 0.032, 0.962)

    sky_ramp = nt.nodes.new("ShaderNodeValToRGB")
    sky_ramp.color_ramp.interpolation = 'B_SPLINE'
    el = sky_ramp.color_ramp.elements
    el[0].position = 0.0
    el[0].color = _srgb_to_lin(c_hor)
    el[1].position = 1.0
    el[1].color = _srgb_to_lin(c_zen)
    el_m1 = sky_ramp.color_ramp.elements.new(0.32)
    el_m1.color = _srgb_to_lin(c_low_mid)
    el_m2 = sky_ramp.color_ramp.elements.new(0.68)
    el_m2.color = _srgb_to_lin(c_hi_mid)

    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Generated"], tooth_noise.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], pw.inputs[0])
    nt.links.new(tooth_noise.outputs["Fac"], tooth_sub.inputs[0])
    nt.links.new(tooth_sub.outputs["Value"], tooth_mul.inputs[0])
    nt.links.new(pw.outputs["Value"], fac_dither.inputs[0])
    nt.links.new(tooth_mul.outputs["Value"], fac_dither.inputs[1])
    nt.links.new(fac_dither.outputs["Value"], sky_ramp.inputs["Fac"])
    nt.links.new(sky_ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def apply_camera_pose(cam_obj, pose):
    cam_obj.location = tuple(float(v) for v in pose["pos"])
    R = pose["R"]
    mat = Matrix((
        (float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(pose["pos"][0])),
        (float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(pose["pos"][1])),
        (float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(pose["pos"][2])),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam_obj.matrix_world = mat
    cam_obj.data.lens = float(pose["focal_mm"])
    cam_obj.data.sensor_width = float(pose["sensor_width_mm"])
    cam_obj.data.clip_start = 0.04
    cam_obj.data.clip_end = 8000.0
    if hasattr(cam_obj.data, "dof") and ("focus_distance" in pose or "aperture_fstop" in pose):
        cam_obj.data.dof.use_dof = bool(pose.get("use_dof", True))
        if "focus_distance" in pose:
            cam_obj.data.dof.focus_distance = float(pose["focus_distance"])
        if "aperture_fstop" in pose:
            cam_obj.data.dof.aperture_fstop = float(pose["aperture_fstop"])
    if hasattr(cam_obj.data, "shift_x"):
        cam_obj.data.shift_x = float(pose.get("shift_x", 0.0))
    if hasattr(cam_obj.data, "shift_y"):
        cam_obj.data.shift_y = float(pose.get("shift_y", 0.0))


def build_animated_camera():
    cam_data = bpy.data.cameras.new("Cam_Main_Data")
    cam_obj = bpy.data.objects.new("Cam_Main", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    for f in range(tm.TOTAL_FRAMES):
        pose = tm.get_camera_pose(f)
        apply_camera_pose(cam_obj, pose)
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        cam_data.keyframe_insert(data_path="lens", frame=f)
        if hasattr(cam_data, "dof") and "focus_distance" in pose:
            cam_data.dof.keyframe_insert(data_path="focus_distance", frame=f)
            cam_data.dof.keyframe_insert(data_path="aperture_fstop", frame=f)

    if cam_obj.animation_data and cam_obj.animation_data.action:
        for fc in cam_obj.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'CONSTANT'
    return cam_obj


def render_stage1_checks(cam_obj):
    """Section 6.2, Deliverable 2, & Stage 1 Feedback Point 6:
    Render ALL required check views at 24mm with crisp 3-tier + cloud shadows + soft horizon:
      - 0.3m high beside hollow looking South, East, West, North (+ Northeast toward Lone Tree!)
      - 60m high aerial overview angled ~40-45 deg downward
    """
    scene = bpy.context.scene
    tmp_cam_data = bpy.data.cameras.new("Cam_Check_Data")
    check_cam = bpy.data.objects.new("Cam_Check", tmp_cam_data)
    bpy.context.collection.objects.link(check_cam)
    scene.camera = check_cam

    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'Standard'

    out_dir = os.path.join(ROOT, "blender_stage", "world_screenshots")
    os.makedirs(out_dir, exist_ok=True)

    # 0.3m high beside East hollow looking in all 4 cardinals + NE (for Lone Tree verification!)
    cx, cy = 0.85, -0.35
    gz = float(tm.terrain_height(cx, cy))
    views_03m = [
        ("world_03_south.png",     -90.0, 3.0),
        ("world_02_east.png",        0.0, 3.0),
        ("world_04_west.png",      180.0, 3.0),
        ("world_01_north.png",      90.0, 3.0),
        ("world_06_northeast.png",  45.0, 3.5),
    ]
    for fname, yaw, pitch in views_03m:
        apply_camera_pose(check_cam, {
            "pos": np.array([cx, cy, gz + 0.30]),
            "R": tm.yaw_pitch_roll_matrix(yaw, pitch, 0.0),
            "focal_mm": 24.0, "sensor_width_mm": 36.0,
        })
        scene.render.filepath = os.path.join(out_dir, fname)
        bpy.ops.render.render(write_still=True)

    # 60m aerial overview (~40-45 deg downward)
    apply_camera_pose(check_cam, tm.get_aerial_overview_camera())
    scene.render.filepath = os.path.join(out_dir, "world_05_aerial_60m.png")
    bpy.ops.render.render(write_still=True)

    # Clean up temp camera and restore Cam_Main
    scene.camera = cam_obj
    bpy.data.objects.remove(check_cam, do_unlink=True)
    bpy.data.cameras.remove(tmp_cam_data, do_unlink=True)


def generate_world_anchors():
    """Section 6.4: Generate ALL world-fixed stroke anchors with deterministic permanent IDs!"""
    rng = np.random.default_rng(20261126)

    records = {
        "pos": [], "normal": [], "type": [], "lod": [],
        "height": [], "width": [], "bend": [], "color_tier": [],
        "clump_id": [], "brush_id": [], "dir_xy": [], "aux": [],
    }
    next_clump = 1

    def add_batch(pos, normal, typ, lod, height, width, bend, color_tier, clump_id, brush_id, dir_xy=None, aux=None):
        n = len(pos)
        if n == 0:
            return
        records["pos"].append(np.asarray(pos, dtype=np.float32))
        records["normal"].append(np.asarray(normal, dtype=np.float32))
        records["type"].append(np.full(n, typ, dtype=np.int8))
        records["lod"].append(np.full(n, lod, dtype=np.int8))
        records["height"].append(np.asarray(height, dtype=np.float32))
        records["width"].append(np.asarray(width, dtype=np.float32))
        records["bend"].append(np.asarray(bend, dtype=np.float32))
        records["color_tier"].append(np.asarray(color_tier, dtype=np.int8))
        records["clump_id"].append(np.asarray(clump_id, dtype=np.int32))
        records["brush_id"].append(np.asarray(brush_id, dtype=np.int16))
        records["dir_xy"].append(np.zeros((n, 2), dtype=np.float32) if dir_xy is None else np.asarray(dir_xy, dtype=np.float32))
        records["aux"].append(np.zeros(n, dtype=np.float32) if aux is None else np.asarray(aux, dtype=np.float32))

    def patch_color_tier(xs, ys, jitter_prob=0.08):
        """Match Blender's EXACT 3-tier slope thresholds (0.558 / 0.602) so grass & base terrain tiers align 100%!"""
        nx, ny, nz = tm.terrain_normal(xs, ys)
        sun = pal.SKIES[1]["sun_dir"]
        sun = sun / np.linalg.norm(sun)
        ndotl = nx * sun[0] + ny * sun[1] + nz * sun[2]
        tiers = np.where(ndotl >= 0.602, 2, np.where(ndotl < 0.558, 0, 1))
        # Subtle organic boundary softness only
        j = rng.random(len(xs))
        tiers = np.where(j < jitter_prob * 0.5, np.minimum(tiers + 1, 2), tiers)
        tiers = np.where((j >= jitter_prob * 0.5) & (j < jitter_prob), np.maximum(tiers - 1, 0), tiers)
        return tiers.astype(np.int8)

    # 1. PRESSED-DOWN CONCAVE SUNLIT GRASS HOLLOWS (type=1):
    # Redesigned per self_review_protocol P0 fix:
    # Real pressed-down grass lies FLAT catching warm overhead sunlight (BRIGHTER golden-green interior!),
    # with a clean SW inner-wall concave shadow crescent (sun comes from SW (-0.58,-0.58,+0.57)) and a
    # soft sunlit NE inner lip -> reads IMMEDIATELY as two concave sunken grass nests, NEVER dark thorny bushes!
    # aux tags: -1.0 = flat sunlit interior bed, -0.5 = SW concave inner-wall shadow crescent, +1.0 = soft NE sunlit lip
    h_xs, h_ys, h_dx, h_dy, h_aux, h_tiers_list = [], [], [], [], [], []
    for h_i, (cx, cy) in enumerate([(0.0, 0.0), (-0.9, 0.0)]):
        # 1a) Smooth combed flat sunlit interior bed covering r in [0.0, 0.88] (long soft N-S + slightly radiating flat strokes)
        n_bed = 260
        ub = rng.uniform(0.0, 2.0 * math.pi, n_bed)
        rb = np.sqrt(rng.uniform(0.0, 0.82, n_bed))
        xb = cx + rb * 0.34 * np.cos(ub)
        yb = cy + rb * 0.90 * np.sin(ub)
        # Gently combed along body axis & softly outward (smooth flat mat, ZERO outward spiky thorns!)
        bdx = 0.28 * np.cos(ub) + 0.55 + rng.uniform(-0.14, 0.14, n_bed)
        bdy = 0.65 * np.sin(ub) + rng.uniform(-0.18, 0.18, n_bed)
        bn = np.sqrt(bdx * bdx + bdy * bdy + 1e-6)
        h_xs.append(xb); h_ys.append(yb); h_dx.append(bdx / bn); h_dy.append(bdy / bn)
        h_aux.append(np.full(n_bed, -1.0))
        # Warm golden-bright flattened sunlit grass inside bed (East hollow slightly warmer/brighter than empty West!)
        p_br = [0.22, 0.78] if h_i == 0 else [0.35, 0.65]
        h_tiers_list.append(rng.choice([1, 2], size=n_bed, p=p_br))

        # 1b) Crisp SW inner-wall concave shadow crescent (facing away from SW sun -> unmistakable sunken bowl depth!)
        n_sh = 115
        # Angles along SW arc (theta in [145 deg, 295 deg] -> West & South inner lip)
        us = rng.uniform(math.radians(135.0), math.radians(305.0), n_sh)
        rs = rng.uniform(0.70, 0.98, n_sh)
        xs_s = cx + rs * 0.35 * np.cos(us)
        ys_s = cy + rs * 0.92 * np.sin(us)
        # Stroke tangent follows the smooth oval contour edge (ZERO radial spikes!)
        tdx = -0.35 * np.sin(us)
        tdy =  0.92 * np.cos(us)
        tn = np.sqrt(tdx * tdx + tdy * tdy + 1e-6)
        h_xs.append(xs_s); h_ys.append(ys_s); h_dx.append(tdx / tn); h_dy.append(tdy / tn)
        h_aux.append(np.full(n_sh, -0.5))
        h_tiers_list.append(rng.choice([0, 1], size=n_sh, p=[0.72, 0.28]))

        # 1c) Soft sunlit NE inner-wall highlight lip (catching direct SW sunlight on opposite concave wall!)
        n_hi = 105
        uh = rng.uniform(math.radians(-45.0), math.radians(125.0), n_hi)
        rh = rng.uniform(0.74, 1.02, n_hi)
        xh = cx + rh * 0.35 * np.cos(uh)
        yh = cy + rh * 0.92 * np.sin(uh)
        tdx_h = -0.35 * np.sin(uh)
        tdy_h =  0.92 * np.cos(uh)
        tn_h = np.sqrt(tdx_h * tdx_h + tdy_h * tdy_h + 1e-6)
        h_xs.append(xh); h_ys.append(yh); h_dx.append(tdx_h / tn_h); h_dy.append(tdy_h / tn_h)
        h_aux.append(np.full(n_hi, 1.0))
        h_tiers_list.append(np.full(n_hi, 2, dtype=np.int8))

    h_xs, h_ys = np.concatenate(h_xs), np.concatenate(h_ys)
    h_zs = tm.terrain_height(h_xs, h_ys)
    hnx, hny, hnz = tm.terrain_normal(h_xs, h_ys)
    h_dx, h_dy, h_aux = np.concatenate(h_dx), np.concatenate(h_dy), np.concatenate(h_aux)
    h_tiers = np.concatenate(h_tiers_list).astype(np.int8)
    add_batch(
        pos=np.column_stack([h_xs, h_ys, h_zs]),
        normal=np.column_stack([hnx, hny, hnz]),
        typ=1, lod=0,
        height=np.where(h_aux < -0.75, rng.uniform(0.32, 0.48, len(h_xs)), rng.uniform(0.26, 0.40, len(h_xs))),
        width=np.where(h_aux < -0.75, rng.uniform(0.11, 0.17, len(h_xs)), rng.uniform(0.08, 0.13, len(h_xs))),
        bend=rng.uniform(0.75, 1.0, len(h_xs)),
        color_tier=h_tiers,
        clump_id=np.arange(next_clump, next_clump + len(h_xs)),
        brush_id=rng.integers(0, 10, len(h_xs)),
        dir_xy=np.column_stack([h_dx, h_dy]),
        aux=h_aux,
    )
    next_clump += len(h_xs)

    # 2. HERO FOREGROUND CLUMPS FOR SPECIFIC SHOTS
    hero_pts = []
    hx, hy = 0.62, -0.42
    for k, (ox, oy, hh, ww) in enumerate([
        (0.00,  0.00, 0.53, 0.030), (-0.05, 0.03, 0.46, 0.034),
        ( 0.06,-0.04, 0.44, 0.036), (-0.09,-0.05, 0.48, 0.038),
    ]):
        hero_pts.append((hx + ox, hy + oy, float(tm.terrain_height(hx + ox, hy + oy)), hh, ww, 2 if k == 0 else 1))

    # Track per-blade aux tag: 2.0=normal hero, 2.5=F2/F5 tall sky ring, 3.0=F6 South 60-deg bottom fringe
    hero_aux = [2.0] * len(hero_pts)

    # F5 upward framing grass silhouette ring around (0, 0.60):
    # Slightly denser on Left/Right flanks & gentler at top/bottom to form an unmistakable oval/almond sky opening
    # matching Amy's spread finger-gap on F4 Beat 16 (Item 6 Shape Match)!
    for i in range(60):
        ang = (2.0 * math.pi * i / 60.0) + rng.uniform(-0.05, 0.05)
        # Oval opening: slightly closer on left/right sides (flanks), wider along view axis -> clean eye/almond sky opening
        rad = rng.uniform(0.28, 0.52) * (0.92 + 0.16 * abs(math.sin(ang)))
        gx, gy = rad * math.cos(ang), 0.60 + rad * math.sin(ang)
        _, hm, _, _ = tm.hollow_profile(gx, gy)
        if hm > 0.72:
            continue
        hero_pts.append((gx, gy, float(tm.terrain_height(gx, gy)), rng.uniform(0.82, 1.18), rng.uniform(0.024, 0.044),
                         int(rng.choice([0, 1, 2], p=[0.45, 0.40, 0.15]))))
        hero_aux.append(2.5)

    # F2 gale upward grass ring around (0.45, -0.20) (camera +0.16m looking +78 deg 18mm -> whipping grass edges!)
    for i in range(48):
        ang = (2.0 * math.pi * i / 48.0) + rng.uniform(-0.07, 0.07)
        rad = rng.uniform(0.24, 0.54)
        gx, gy = 0.45 + rad * math.cos(ang), -0.20 + rad * math.sin(ang)
        _, hm, _, _ = tm.hollow_profile(gx, gy)
        if hm > 0.70:
            continue
        hero_pts.append((gx, gy, float(tm.terrain_height(gx, gy)), rng.uniform(0.76, 1.10), rng.uniform(0.026, 0.048),
                         int(rng.choice([0, 1, 2], p=[0.30, 0.45, 0.25]))))
        hero_aux.append(2.5)

    # F6 South 60-degree bottom-edge grass fringe (Item 8):
    # F6 cam sits at (0.60, 0.90, gz_cam + 0.34), yaw=-90 (South -Y), pitch=+60 deg (bottom edge = +37.13 deg).
    # Compensate exact downhill South terrain slope (cam_z_f6 - gz_blade) so tips sit GUARANTEED at +39.8..+44.8 deg ->
    # crisp level row of dark nocturnal grass tips across bottom 6-17% of F6a end & F6e 60-deg freeze!
    cam_z_f6 = float(tm.terrain_height(0.60, 0.90)) + 0.34
    for i in range(56):
        frac = (i + rng.uniform(-0.32, 0.32)) / 56.0
        gx = 0.60 + (frac - 0.5) * 1.44
        gy = rng.uniform(0.24, 0.54)
        gz_b = float(tm.terrain_height(gx, gy))
        d_south = 0.90 - gy
        el_tgt = math.radians(rng.uniform(42.5, 48.5))
        hh_f6 = (cam_z_f6 - gz_b) + d_south * math.tan(el_tgt)
        hero_pts.append((gx, gy, gz_b, float(np.clip(hh_f6, 0.72, 1.42)),
                         rng.uniform(0.022, 0.036), int(rng.choice([0, 1], p=[0.65, 0.35]))))
        hero_aux.append(3.0)

    for i in range(18):
        along = rng.uniform(0.85, 2.2)
        side = rng.uniform(-1.3, 1.3)
        gx = 2.5 - 0.595 * along + 0.804 * side
        gy = -4.0 + 0.804 * along + 0.595 * side
        hero_pts.append((gx, gy, float(tm.terrain_height(gx, gy)), rng.uniform(0.46, 0.60), rng.uniform(0.042, 0.068),
                         int(rng.choice([0, 1, 2], p=[0.40, 0.40, 0.20]))))
        hero_aux.append(2.0)

    # F6c hero grass blade tip positioned directly on F6c camera ray (matches ink drop & Amy fingertip!)
    p6c = tm.get_camera_pose(328)
    f6c, r6c, u6c = -p6c["R"][:, 2], p6c["R"][:, 0], p6c["R"][:, 1]
    tip6 = p6c["pos"] + f6c * 0.40 - r6c * 0.015 - u6c * 0.008
    gz6_root = float(tm.terrain_height(tip6[0], tip6[1]))
    hh6 = float(max(0.35, tip6[2] - gz6_root))
    hero_pts.append((float(tip6[0]), float(tip6[1]), gz6_root, hh6, 0.020, 1))
    hero_aux.append(2.0)
    # 2 companion blades subtly framing lower-left of F6c macro
    for ox6, oy6, dh6 in [(-0.045, -0.02, -0.05), (0.015, -0.05, -0.07)]:
        bx6, by6 = float(tip6[0]) + ox6, float(tip6[1]) + oy6
        bz6 = float(tm.terrain_height(bx6, by6))
        hero_pts.append((bx6, by6, bz6, max(0.30, hh6 + dh6), 0.022, 0))
        hero_aux.append(2.0)

    hp = np.array(hero_pts, dtype=np.float64)
    hnx, hny, hnz = tm.terrain_normal(hp[:, 0], hp[:, 1])
    add_batch(
        pos=hp[:, :3], normal=np.column_stack([hnx, hny, hnz]),
        typ=0, lod=0, height=hp[:, 3], width=hp[:, 4],
        bend=rng.uniform(0.30, 0.65, len(hp)), color_tier=hp[:, 5].astype(np.int8),
        clump_id=np.arange(next_clump, next_clump + len(hp)),
        brush_id=rng.integers(0, 10, len(hp)), aux=np.array(hero_aux, dtype=np.float32),
    )
    next_clump += len(hp)

    # 3. TIER S (~10% area): CORE FINE FOCAL GRASS CLUMPS (lod=0, r < 6.8m)
    # Kept strictly for foreground focal framing & hollow edges (never carpets midground!)
    n_clumps_fine = 780
    ang = rng.uniform(0.0, 2.0 * math.pi, n_clumps_fine)
    rad = np.sqrt(rng.uniform(0.15, 1.0, n_clumps_fine)) * 6.8
    cxs = -0.45 + rad * np.cos(ang)
    cys = rad * np.sin(ang)
    _, hm, _, _ = tm.hollow_profile(cxs, cys)
    keep = hm < 0.20
    cxs, cys = cxs[keep], cys[keep]
    ctiers = patch_color_tier(cxs, cys, jitter_prob=0.06)

    g_pos, g_h, g_w, g_b, g_t, g_cid, g_bid, g_dxy = [], [], [], [], [], [], [], []
    for i in range(len(cxs)):
        cid = next_clump; next_clump += 1
        k_blades = int(rng.integers(3, 5))
        base_h = rng.uniform(0.38, 0.56)
        base_t = ctiers[i]
        for b in range(k_blades):
            px = cxs[i] + rng.uniform(-0.05, 0.05)
            py = cys[i] + rng.uniform(-0.05, 0.05)
            g_pos.append((px, py))
            g_h.append(base_h * rng.uniform(0.80, 1.18))
            g_w.append(rng.uniform(0.044, 0.092))
            g_b.append(rng.uniform(0.28, 0.68))
            g_t.append(base_t)
            g_cid.append(cid)
            g_bid.append(int(rng.integers(0, 10)))
            fan = (b - 0.5 * (k_blades - 1)) * 0.24 + rng.uniform(-0.08, 0.08)
            g_dxy.append((fan, rng.uniform(-0.08, 0.08)))

    g_pos = np.array(g_pos, dtype=np.float64)
    gzs = tm.terrain_height(g_pos[:, 0], g_pos[:, 1])
    gnx, gny, gnz = tm.terrain_normal(g_pos[:, 0], g_pos[:, 1])
    add_batch(
        pos=np.column_stack([g_pos[:, 0], g_pos[:, 1], gzs]),
        normal=np.column_stack([gnx, gny, gnz]),
        typ=0, lod=0, height=g_h, width=g_w, bend=g_b, color_tier=g_t,
        clump_id=g_cid, brush_id=g_bid, dir_xy=g_dxy,
    )

    # 4. TIER M (~30% area): MEDIUM STRUCTURAL & BOUNDARY STROKES (lod=1)
    # 4a) Near core & focal canopy (r < 12m) + F1 flight corridor — strong size diversity (never uniform tiles!)
    n_core_med = 1250
    ang_c = rng.uniform(0.0, 2.0 * math.pi, n_core_med)
    rad_c = np.sqrt(rng.uniform((0.75 / 12.0) ** 2, 1.0, n_core_med)) * 12.0
    n_ring_med = 1450
    ang_r = rng.uniform(0.0, 2.0 * math.pi, n_ring_med)
    rad_r = np.sqrt(rng.uniform((6.0 / 28.0) ** 2, 1.0, n_ring_med)) * 28.0
    n_f1_med = 1200
    mxs = np.concatenate([-0.45 + rad_c * np.cos(ang_c), -0.45 + rad_r * np.cos(ang_r), rng.uniform(-44.0, 6.0, n_f1_med)])
    mys = np.concatenate([rad_c * np.sin(ang_c), rad_r * np.sin(ang_r), rng.uniform(-16.0, 8.0, n_f1_med)])
    _, hm, _, _ = tm.hollow_profile(mxs, mys)
    keep = hm < 0.16
    mxs, mys = mxs[keep], mys[keep]
    mzs = tm.terrain_height(mxs, mys)
    mnx, mny, mnz = tm.terrain_normal(mxs, mys)
    mdist = np.sqrt(mxs * mxs + mys * mys)
    m_scale = 1.0 + 0.040 * np.clip(mdist - 4.0, 0.0, 24.0)
    sz_var = rng.uniform(0.72, 1.48, len(mxs))
    add_batch(
        pos=np.column_stack([mxs, mys, mzs]),
        normal=np.column_stack([mnx, mny, mnz]),
        typ=0, lod=1,
        height=rng.uniform(0.46, 0.68, len(mxs)) * m_scale * sz_var,
        width=rng.uniform(0.16, 0.34, len(mxs)) * m_scale * sz_var,
        bend=rng.uniform(0.32, 0.72, len(mxs)),
        color_tier=patch_color_tier(mxs, mys, jitter_prob=0.04),
        clump_id=np.arange(next_clump, next_clump + len(mxs)),
        brush_id=rng.integers(0, 10, len(mxs)),
        dir_xy=np.column_stack([rng.uniform(-0.14, 0.14, len(mxs)), np.zeros(len(mxs))]),
        aux=np.zeros(len(mxs)),  # aux=0 -> near/corridor medium grass
    )
    next_clump += len(mxs)

    # 4b) Mid-ring boundary/crest medium strokes (lod=1, aux=1, r in [20m, 240m])
    # Painter stage concentrates these along cloud-shadow borders, terrain tier edges, & wave crests
    # while thinning uniform interiors to ~14% -> ZERO fish-scale / sesame-dot carpet!
    n_mid_edge = 1500
    ang_e = rng.uniform(0.0, 2.0 * math.pi, n_mid_edge)
    rad_e = np.exp(rng.uniform(math.log(20.0), math.log(240.0), n_mid_edge))
    exs, eys = rad_e * np.cos(ang_e), rad_e * np.sin(ang_e)
    ezs = tm.terrain_height(exs, eys)
    enx, eny, enz = tm.terrain_normal(exs, eys)
    # World-fixed sweeping contour direction (smooth broadside around all 360 deg + slight organic drift!)
    ew_ang = ang_e + 0.5 * math.pi + rng.uniform(-0.22, 0.22, n_mid_edge)
    e_dx = np.cos(ew_ang)
    e_dy = np.sin(ew_ang)
    e_var = rng.uniform(0.75, 1.45, n_mid_edge)
    add_batch(
        pos=np.column_stack([exs, eys, ezs]),
        normal=np.column_stack([enx, eny, enz]),
        typ=0, lod=1,
        height=rad_e * rng.uniform(0.085, 0.165, n_mid_edge) * e_var,
        width=rad_e * rng.uniform(0.026, 0.052, n_mid_edge) * e_var,
        bend=rng.uniform(0.35, 0.75, n_mid_edge),
        color_tier=patch_color_tier(exs, eys, jitter_prob=0.04),
        clump_id=np.arange(next_clump, next_clump + n_mid_edge),
        brush_id=rng.integers(0, 10, n_mid_edge),
        dir_xy=np.column_stack([e_dx, e_dy]),
        aux=np.ones(n_mid_edge),  # aux=1 -> mid-ring contour-aligned boundary/edge stroke
    )
    next_clump += n_mid_edge

    # 5. TIER L (~60% area): LARGE BROAD GOUACHE BLOCKS (lod=3 near-large, lod=4 macro-large!)
    # Section 7.5: Fill major light/dark zones with FEW, HUGE sweeping gouache strokes!
    # 5a) Near-Mid Large Blocks (lod=3, r in [1.2m, 38m] + F1 corridor)
    n_l3_ring = 440
    ang_l3 = rng.uniform(0.0, 2.0 * math.pi, n_l3_ring)
    # Slightly more density near core, sparser & MUCH larger further out
    rad_l3 = np.exp(rng.uniform(math.log(1.3), math.log(38.0), n_l3_ring))
    n_l3_f1 = 220
    l3_xs = np.concatenate([-0.45 + rad_l3 * np.cos(ang_l3), rng.uniform(-52.0, 6.0, n_l3_f1)])
    l3_ys = np.concatenate([rad_l3 * np.sin(ang_l3), rng.uniform(-18.0, 10.0, n_l3_f1)])
    _, hm_l3, _, _ = tm.hollow_profile(l3_xs, l3_ys)
    keep_l3 = hm_l3 < 0.14
    l3_xs, l3_ys = l3_xs[keep_l3], l3_ys[keep_l3]
    l3_r = np.sqrt(l3_xs * l3_xs + l3_ys * l3_ys)
    l3_zs = tm.terrain_height(l3_xs, l3_ys)
    l3_nx, l3_ny, l3_nz = tm.terrain_normal(l3_xs, l3_ys)
    # World-fixed sweeping wind-to-contour direction (predominantly East +X near hollows, turning broadside at r>12m!)
    az_l3 = np.arctan2(l3_ys, l3_xs)
    # Smoothly align tangent with positive-X hemisphere of azimuth circle near N/S and hillside broadside at E/W
    t_az_x = -np.sin(az_l3)
    t_az_y = np.cos(az_l3)
    # Blend wind (+1, 0) near core -> smooth hillside broadside in midground
    w_blend = tm.smoothstep(8.0, 26.0, l3_r)
    # Choose tangent sign pointing generally East (+X) when near N/S so wind stays coherent
    flip = np.where(t_az_x < -0.15, -1.0, 1.0)
    dir3_x = (1.0 - w_blend) * 1.0 + w_blend * (t_az_x * flip)
    dir3_y = (1.0 - w_blend) * (0.22 * np.sin(l3_xs * 0.11 + l3_ys * 0.09)) + w_blend * (t_az_y * flip)
    d3_n = np.sqrt(dir3_x * dir3_x + dir3_y * dir3_y + 1e-6)
    dir3_x /= d3_n; dir3_y /= d3_n
    l3_w = (0.48 + 0.088 * l3_r) * rng.uniform(0.85, 1.38, len(l3_xs))
    l3_h = l3_w * rng.uniform(2.5, 3.8, len(l3_xs))
    add_batch(
        pos=np.column_stack([l3_xs, l3_ys, l3_zs]),
        normal=np.column_stack([l3_nx, l3_ny, l3_nz]),
        typ=0, lod=3,
        height=l3_h,
        width=l3_w,
        bend=rng.uniform(-0.18, 0.18, len(l3_xs)),
        color_tier=patch_color_tier(l3_xs, l3_ys, jitter_prob=0.0),
        clump_id=np.arange(next_clump, next_clump + len(l3_xs)),
        brush_id=rng.integers(0, 10, len(l3_xs)),
        dir_xy=np.column_stack([dir3_x, dir3_y]),
    )
    next_clump += len(l3_xs)

    # 5b) Macro Mid-Far Large Gouache Blocks (lod=4, covering ALL r in [0m, 400m]!)
    # Fades in cleanly at camera distance z_d > 18m -> gives 60m aerial & distant slopes HUGE bold gouache blocks!
    # Inner macro blanket (r in [0m, 30m]): visible ONLY from high aerial / far distance (z_d > 18m)
    n_l4_in = 85
    ang_in = rng.uniform(0.0, 2.0 * math.pi, n_l4_in)
    rad_in = np.sqrt(rng.uniform(0.02, 1.0, n_l4_in)) * 30.0
    in_xs, in_ys = rad_in * np.cos(ang_in), rad_in * np.sin(ang_in)
    # Orient inner macro blocks gently SE/East broadside to aerial NE view & wind
    in_ang = rng.uniform(-0.35, 0.15, n_l4_in) - 0.35
    in_dx, in_dy = np.cos(in_ang), np.sin(in_ang)
    in_w = rng.uniform(3.8, 6.8, n_l4_in)
    in_h = in_w * rng.uniform(2.6, 3.9, n_l4_in)

    # Outer macro log-ring (r in [22m, 400m]): FEW, HUGE strokes (bigger & sparser further out!)
    n_l4_out = 920
    ang_out = rng.uniform(0.0, 2.0 * math.pi, n_l4_out)
    rad_out = np.exp(rng.uniform(math.log(22.0), math.log(400.0), n_l4_out))
    out_xs, out_ys = rad_out * np.cos(ang_out), rad_out * np.sin(ang_out)
    # Pure C-inf smooth azimuth-tangent broadside around ALL 360 deg + slight natural brushstroke tilt!
    out_tilt = rng.uniform(-0.16, 0.16, n_l4_out)
    out_dx = -np.sin(ang_out + out_tilt)
    out_dy = np.cos(ang_out + out_tilt)
    out_w = rad_out * rng.uniform(0.095, 0.175, n_l4_out)
    out_h = out_w * rng.uniform(2.6, 3.8, n_l4_out)

    l4_xs = np.concatenate([in_xs, out_xs])
    l4_ys = np.concatenate([in_ys, out_ys])
    l4_zs = tm.terrain_height(l4_xs, l4_ys)
    l4_nx, l4_ny, l4_nz = tm.terrain_normal(l4_xs, l4_ys)
    add_batch(
        pos=np.column_stack([l4_xs, l4_ys, l4_zs]),
        normal=np.column_stack([l4_nx, l4_ny, l4_nz]),
        typ=0, lod=4,
        height=np.concatenate([in_h, out_h]),
        width=np.concatenate([in_w, out_w]),
        bend=rng.uniform(-0.16, 0.16, len(l4_xs)),
        color_tier=patch_color_tier(l4_xs, l4_ys, jitter_prob=0.0),
        clump_id=np.arange(next_clump, next_clump + len(l4_xs)),
        brush_id=rng.integers(0, 10, len(l4_xs)),
        dir_xy=np.column_stack([np.concatenate([in_dx, out_dx]), np.concatenate([in_dy, out_dy])]),
    )
    next_clump += len(l4_xs)

    # 6. FAR RING BROAD GROUND WASHES (type=2, lod=4, r in [320m, 3800m])
    # Oriented smoothly broadside around 360 deg so far ridges NEVER foreshorten into blocky squares!
    n_far = 720
    ang = rng.uniform(0.0, 2.0 * math.pi, n_far)
    rad = np.exp(rng.uniform(math.log(320.0), math.log(3800.0), n_far))
    fxs, fys = rad * np.cos(ang), rad * np.sin(ang)
    fzs = tm.terrain_height(fxs, fys)
    fnx, fny, fnz = tm.terrain_normal(fxs, fys)
    f_tilt = rng.uniform(-0.10, 0.10, n_far)
    f_dx = -np.sin(ang + f_tilt)
    f_dy = np.cos(ang + f_tilt)
    add_batch(
        pos=np.column_stack([fxs, fys, fzs]),
        normal=np.column_stack([fnx, fny, fnz]),
        typ=2, lod=4,
        height=rad * rng.uniform(0.28, 0.52, n_far),
        width=rad * rng.uniform(0.085, 0.155, n_far),
        bend=rng.uniform(-0.12, 0.12, n_far),
        color_tier=patch_color_tier(fxs, fys, jitter_prob=0.0),
        clump_id=np.arange(next_clump, next_clump + n_far),
        brush_id=rng.integers(0, 10, n_far),
        dir_xy=np.column_stack([f_dx, f_dy]),
    )
    next_clump += n_far

    # 7. WHITE WILDFLOWERS (type=3)
    cluster_centers = [
        (-1.28, -0.45),
        (1.35, -2.10), (-2.6, 2.8), (3.4, 1.9), (-4.8, -1.8), (5.5, 6.2), (-7.5, 9.0),
        (-8.0, -5.6), (-12.5, -6.4), (-16.2, -5.2), (-21.0, -6.5), (-25.5, -5.4), (-29.0, -6.8),
        (-14.0, -3.5), (-23.0, -8.2), (-33.0, -5.8),
        (11.0, -8.0), (-11.0, 14.0), (16.5, 11.0), (-18.0, -14.0), (22.0, -18.0),
        (9.0, 21.0), (-26.0, 18.0), (34.0, 6.0), (-8.5, -22.0), (28.0, 29.0),
        (-35.0, -28.0), (42.0, -15.0), (-45.0, 32.0), (18.0, -38.0), (-22.0, 44.0),
    ]
    fl_pos, fl_h, fl_w, fl_cid, fl_bid = [], [], [], [], []
    for cx, cy in cluster_centers:
        cid = next_clump; next_clump += 1
        k_fl = int(rng.integers(4, 8))
        for _ in range(k_fl):
            fx = cx + rng.normal(0.0, 0.22)
            fy = cy + rng.normal(0.0, 0.22)
            fz = float(tm.terrain_height(fx, fy)) + rng.uniform(0.34, 0.48)
            fl_pos.append((fx, fy, fz))
            sz = rng.uniform(0.045, 0.072)
            fl_h.append(sz); fl_w.append(sz); fl_cid.append(cid); fl_bid.append(int(rng.integers(0, 8)))
    fl_pos = np.array(fl_pos, dtype=np.float64)
    add_batch(
        pos=fl_pos, normal=np.tile(np.array([0.0, 0.0, 1.0]), (len(fl_pos), 1)),
        typ=3, lod=0, height=fl_h, width=fl_w,
        bend=rng.uniform(0.25, 0.55, len(fl_pos)),
        color_tier=np.full(len(fl_pos), 2, dtype=np.int8),
        clump_id=fl_cid, brush_id=fl_bid,
    )

    # 8. LONE TREE AT (210, 210) (14.5m tall!)
    tx, ty = 210.0, 210.0
    tz = float(tm.terrain_height(tx, ty))
    n_tr = 32
    tr_z = tz + np.linspace(0.5, 7.6, n_tr)
    tr_ang = rng.uniform(0.0, 2.0 * math.pi, n_tr)
    add_batch(
        pos=np.column_stack([tx + 0.65 * np.cos(tr_ang), ty + 0.65 * np.sin(tr_ang), tr_z]),
        normal=np.column_stack([np.cos(tr_ang), np.sin(tr_ang), np.zeros(n_tr)]),
        typ=4, lod=2, height=rng.uniform(2.2, 3.6, n_tr), width=rng.uniform(1.0, 1.5, n_tr),
        bend=np.zeros(n_tr), color_tier=np.ones(n_tr, dtype=np.int8),
        clump_id=np.full(n_tr, next_clump), brush_id=rng.integers(0, 10, n_tr),
    )
    next_clump += 1

    lobes = [
        ( 0.0,  0.0, 10.6, 6.4, 5.8, 4.1, 80),
        (-4.8,  2.2,  8.9, 4.8, 4.5, 3.3, 52),
        ( 5.0, -1.8,  9.2, 5.0, 4.6, 3.4, 52),
        ( 0.9,  1.8, 12.6, 4.2, 4.0, 2.7, 42),
    ]
    sun = pal.SKIES[1]["sun_dir"]
    sun = sun / np.linalg.norm(sun)
    c_pos, c_norm, c_tier, c_h, c_w, c_cid = [], [], [], [], [], []
    for ox, oy, oz, sx, sy, sz, count in lobes:
        cid = next_clump; next_clump += 1
        u = rng.uniform(-1.0, 1.0, count)
        th = rng.uniform(0.0, 2.0 * math.pi, count)
        st = np.sqrt(1.0 - u * u)
        nx, ny, nz = st * np.cos(th), st * np.sin(th), u
        px, py, pz = tx + ox + sx * nx, ty + oy + sy * ny, tz + oz + sz * nz
        ndotl = nx * sun[0] + ny * sun[1] + nz * sun[2]
        tier = np.where(ndotl > 0.22, 2, np.where(ndotl < -0.15, 0, 1))
        c_pos.append(np.column_stack([px, py, pz]))
        c_norm.append(np.column_stack([nx, ny, nz]))
        c_tier.append(tier)
        c_h.append(rng.uniform(3.2, 5.4, count))
        c_w.append(rng.uniform(2.2, 3.8, count))
        c_cid.append(np.full(count, cid))
    add_batch(
        pos=np.vstack(c_pos), normal=np.vstack(c_norm), typ=5, lod=2,
        height=np.concatenate(c_h), width=np.concatenate(c_w),
        bend=np.zeros(sum(l[6] for l in lobes)),
        color_tier=np.concatenate(c_tier), clump_id=np.concatenate(c_cid),
        brush_id=rng.integers(0, 10, sum(l[6] for l in lobes)),
    )

    # 9. SKY DOME STROKES (type=6, R = 4800m)
    R_SKY = 4800.0
    n_sky = 1600
    u_elev = rng.random(n_sky)
    elev_deg = 90.0 * (u_elev ** 1.35) - 2.0
    az_deg = rng.uniform(0.0, 360.0, n_sky)
    el, az = np.radians(elev_deg), np.radians(az_deg)
    sx, sy, sz = R_SKY * np.cos(el) * np.cos(az), R_SKY * np.cos(el) * np.sin(az), R_SKY * np.sin(el)
    elev_frac = np.clip(elev_deg / 90.0, 0.0, 1.0)
    add_batch(
        pos=np.column_stack([sx, sy, sz]),
        normal=np.column_stack([-sx / R_SKY, -sy / R_SKY, -sz / R_SKY]),
        typ=6, lod=2,
        height=R_SKY * rng.uniform(0.24, 0.44, n_sky) * (1.22 - 0.35 * elev_frac),
        width=R_SKY * rng.uniform(0.055, 0.115, n_sky) * (0.82 + 0.50 * elev_frac),
        bend=rng.uniform(-0.12, 0.12, n_sky),
        color_tier=np.ones(n_sky, dtype=np.int8),
        clump_id=np.full(n_sky, next_clump),
        brush_id=rng.integers(0, 10, n_sky),
        dir_xy=np.column_stack([az, el]), aux=el,
    )
    next_clump += 1

    # 10. BOLD PAINTERLY CLOUDS (type=7, R = 4500m) — Item 12 Zero Stair-Stepping Fix:
    # Build EVERY cloud cluster directly in the exact sphere tangent basis (T_along, T_across) that
    # stroke_engine.py uses (azimuth below 45 deg -> world +X wind above 70 deg), so every cumulus stroke
    # lies PARALLEL to the cloud silhouette at ALL elevations (never cross-grain bar-chart steps!).
    R_CLD = 4500.0
    cloud_defs = [
        (118.0, 14.5, 22.0, 5.2, 68),
        (152.0, 22.0, 16.0, 4.0, 45),
        ( 86.0, 19.0, 18.0, 4.2, 48),
        ( 15.0, 16.0, 24.0, 5.5, 60),
        ( 48.0, 26.0, 20.0, 5.0, 50),
        (-28.0, 18.0, 22.0, 4.8, 52),
        (-85.0, 17.0, 26.0, 5.6, 65),
        (-102.0, 42.0, 24.0, 7.5, 58),
        (-76.0, 60.0, 22.0, 6.8, 52),
        (-145.0, 20.0, 22.0, 5.0, 52),
        (188.0, 13.0, 20.0, 4.2, 45),
        ( 32.0, 72.0, 26.0, 6.4, 52),
        (210.0, 68.0, 26.0, 7.8, 52),
    ]
    cl_pos, cl_norm, cl_tier, cl_h, cl_w, cl_cid, cl_bid, cl_dxy, cl_aux = [], [], [], [], [], [], [], [], []
    for caz, cel, saz, sel, cnt in cloud_defs:
        cid = next_clump; next_clump += 1
        az0, el0 = math.radians(caz), math.radians(cel)
        n0 = np.array([math.cos(el0) * math.cos(az0), math.cos(el0) * math.sin(az0), math.sin(el0)], dtype=np.float64)
        # Exact tangent along stroke direction (matches stroke_engine.py Gram-Schmidt blend 45->70 deg!)
        t_az = np.array([-math.sin(az0), math.cos(az0), 0.0], dtype=np.float64)
        w_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        t_w = w_vec - np.dot(w_vec, n0) * n0
        t_w /= (np.linalg.norm(t_w) + 1e-8)
        w_zen = float(tm.smoothstep(45.0, 70.0, cel))
        if np.dot(t_az, t_w) < 0.0:
            t_az = -t_az
        t_along = (1.0 - w_zen) * t_az + w_zen * t_w
        t_along /= (np.linalg.norm(t_along) + 1e-8)
        # t_up points "upward / brighter cumulus top" orthogonal to n0 and t_along
        t_up = np.cross(n0, t_along)
        if t_up[2] < 0.0:
            t_up = -t_up
        t_up /= (np.linalg.norm(t_up) + 1e-8)

        # Angular half-extents in radians along (t_along, t_up)
        ang_u = math.radians(saz) * 0.62
        ang_v = math.radians(sel) * 0.68
        sub_lobes = [(0.0, 0.14, 0.62, 0.68), (-0.42, -0.10, 0.45, 0.46), (0.44, -0.06, 0.48, 0.50)]
        for k in range(cnt):
            is_fly = (k >= int(cnt * 0.88))
            if is_fly:
                u, v = rng.uniform(0.58, 1.32), rng.uniform(-0.30, 0.30)
                tier = 2
                slen, swid = R_CLD * rng.uniform(0.14, 0.26), R_CLD * rng.uniform(0.016, 0.032)
            else:
                lo_x, lo_y, lo_rx, lo_ry = sub_lobes[k % len(sub_lobes)]
                ang_l, rr_l = rng.uniform(0.0, 2.0 * math.pi), math.sqrt(rng.uniform(0.0, 1.0))
                u, v = lo_x + rr_l * lo_rx * math.cos(ang_l), lo_y + rr_l * lo_ry * math.sin(ang_l)
                if v < -0.35:
                    v = -0.35 + (v + 0.35) * 0.35
                is_dark = (v < -0.10)
                if is_dark:
                    u = float(np.clip(u * 0.78, -0.58, 0.52))
                tier = 0 if is_dark else 2
                slen = R_CLD * rng.uniform(0.11, 0.20 if is_dark else 0.24) * (1.0 - 0.22 * abs(u))
                swid = R_CLD * rng.uniform(0.040, 0.068 if is_dark else 0.088) * (1.0 - 0.18 * abs(u))

            # Project tangent offset smoothly onto sky sphere
            p_dir = n0 + (u * ang_u) * t_along + (v * ang_v) * t_up
            p_dir /= (np.linalg.norm(p_dir) + 1e-8)
            if p_dir[2] < math.sin(math.radians(4.0)):
                p_dir[2] = math.sin(math.radians(4.0))
                p_dir /= (np.linalg.norm(p_dir) + 1e-8)
            px, py, pz = R_CLD * p_dir[0], R_CLD * p_dir[1], R_CLD * p_dir[2]
            el_k = math.asin(float(np.clip(p_dir[2], -1.0, 1.0)))
            az_k = math.atan2(float(p_dir[1]), float(p_dir[0]))
            cl_pos.append((px, py, pz)); cl_norm.append((-p_dir[0], -p_dir[1], -p_dir[2]))
            cl_tier.append(tier); cl_h.append(slen); cl_w.append(swid)
            cl_cid.append(cid); cl_bid.append(int(rng.integers(0, 10)))
            cl_dxy.append((az_k, el_k)); cl_aux.append(1.0 if is_fly else 0.0)
    add_batch(
        pos=cl_pos, normal=cl_norm, typ=7, lod=2, height=cl_h, width=cl_w,
        bend=rng.uniform(-0.12, 0.12, len(cl_pos)), color_tier=cl_tier,
        clump_id=cl_cid, brush_id=cl_bid, dir_xy=cl_dxy, aux=cl_aux,
    )

    # 11. WESTERN SEA LINE (type=8, West only!)
    n_sea = 42
    s_az = np.radians(np.linspace(156.0, 204.0, n_sea))
    s_el = np.radians(rng.uniform(-0.30, 0.05, n_sea))
    R_SEA = 4200.0
    add_batch(
        pos=np.column_stack([R_SEA * np.cos(s_el) * np.cos(s_az), R_SEA * np.cos(s_el) * np.sin(s_az), R_SEA * np.sin(s_el)]),
        normal=np.column_stack([-np.cos(s_az), -np.sin(s_az), np.zeros(n_sea)]),
        typ=8, lod=2, height=np.full(n_sea, 320.0), width=np.full(n_sea, 26.0),
        bend=np.zeros(n_sea), color_tier=np.full(n_sea, 2, dtype=np.int8),
        clump_id=np.full(n_sea, next_clump), brush_id=rng.integers(0, 10, n_sea),
        dir_xy=np.column_stack([s_az, s_el]),
    )

    merged = {k: np.concatenate(v, axis=0) for k, v in records.items()}
    N = len(merged["type"])
    merged["id"] = np.arange(N, dtype=np.int32)

    rng_id = np.random.default_rng(987654321)
    merged["rand_color"] = rng_id.uniform(-1.0, 1.0, N).astype(np.float32)
    merged["rand_size"] = rng_id.uniform(0.86, 1.16, N).astype(np.float32)
    merged["rand_angle"] = rng_id.uniform(-1.0, 1.0, N).astype(np.float32)
    merged["breath_dx"] = rng_id.uniform(-1.0, 1.0, (N, 3)).astype(np.float32)
    merged["breath_dy"] = rng_id.uniform(-1.0, 1.0, (N, 3)).astype(np.float32)
    merged["breath_da"] = rng_id.uniform(-2.0, 2.0, (N, 3)).astype(np.float32)
    # Section 7.8.2 permanent per-anchor wind response lag (±1-2 frames) & blade stiffness (never changes across frames!)
    merged["wind_lag"] = rng_id.uniform(-0.14, 0.14, N).astype(np.float32)
    merged["wind_stiff"] = rng_id.uniform(0.82, 1.20, N).astype(np.float32)

    out_path = os.path.join(ROOT, "blender_stage", "anchors", "world_anchors.npz")
    np.savez_compressed(out_path, **merged)
    print(f"=== Generated {N} world-fixed stroke anchors -> {out_path} ===")
    return out_path


def build_shadow_hollow_wisp_cards(sky, center_xy=(-0.90, 0.0), n_wisps=36, seed=8104):
    """Round 8: Build 3D feathered grass-wisp cards & dappled-edge painterly shader around/inside
    the empty West shadow hollow (`(-0.90, 0.0)`), mirroring `impasto_engine._enrich_overhead_shadow_hollow`.
    Uses `tm.compute_shadow_hollow_modulation` for wind-swept blade lean and cool-slate/warm-dapple shading.
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    n_w = max(12, int(n_wisps))

    # Sample both interior shadow-core blades (first half) and perimeter feathered wisps (second half)
    angs = np.linspace(0.0, 2.0 * math.pi, n_w, endpoint=False) + rng.uniform(-0.12, 0.12, n_w)
    r_norm = np.where(np.arange(n_w) < (n_w // 2), rng.uniform(0.18, 0.78, n_w), rng.uniform(0.88, 1.16, n_w))
    xs = cx + r_norm * 0.38 * np.cos(angs)
    ys = cy + r_norm * 0.92 * np.sin(angs)
    mod = tm.compute_shadow_hollow_modulation(xs, ys, hollow_center=center_xy, frame_idx=100, sky_id=1)

    verts = []
    faces = []
    for i in range(n_w):
        bx, by = float(xs[i]), float(ys[i])
        bz = float(tm.terrain_height(bx, by)) + 0.012
        ang_b = float(mod["blade_angle_rad"][i])
        L_b = float(rng.uniform(0.14, 0.26))
        h_b = float(rng.uniform(0.07, 0.16))
        w_b = float(rng.uniform(0.022, 0.044))
        dx = math.cos(ang_b) * L_b
        dy = math.sin(ang_b) * L_b
        nx = -math.sin(ang_b) * (0.5 * w_b)
        ny = math.cos(ang_b) * (0.5 * w_b)

        b_idx = len(verts)
        verts.append((bx - nx, by - ny, bz))
        verts.append((bx + nx, by + ny, bz))
        verts.append((bx + 0.55 * dx + 0.65 * nx, by + 0.55 * dy + 0.65 * ny, bz + 0.62 * h_b))
        verts.append((bx + 0.55 * dx - 0.65 * nx, by + 0.55 * dy - 0.65 * ny, bz + 0.62 * h_b))
        verts.append((bx + dx, by + dy, bz + h_b))
        faces.append((b_idx, b_idx + 1, b_idx + 2, b_idx + 3))
        faces.append((b_idx + 3, b_idx + 2, b_idx + 4))

    mesh = bpy.data.meshes.new("Meadow_ShadowHollowWisps_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Meadow_ShadowHollowWisps", mesh)
    bpy.context.collection.objects.link(obj)
    obj.pass_index = 2

    # Painterly 3-tier cool-slate shadow-core -> cool-olive -> warm dappled sunlit-edge material
    mat = make_3tier_material(
        "Mat_ShadowHollow_DappledWisps",
        mod["warm_dapple_tint"],
        pal.GRASS_MID * 0.84 + pal.GRASS_DARK * 0.16,
        mod["cool_slate_tint"],
        sky["horizon"],
        sky["sun_dir"],
        fog_start=45.0, fog_far=2000.0, max_fog=0.88,
        enable_cloud_shadows=False,
        t_mid=0.48, t_bright=0.64,
        normal_perturb_strength=0.18, normal_noise_scale=3.2,
        warm_sun_tint=0.16, cool_shadow_tint=0.20, shadow_mode="indigo",
    )
    mesh.materials.append(mat)
    return obj, mat


def build_macro_petal_prop(sky, center=(0.0, 0.60, 1.45), seed=9055):
    """Round 9: Build sculpted 3D macro white petal (`05-05b`) with radiating botanical veining
    and translucent gouache Cycles material (`Mat_MacroPetal_VeinedGouache`).
    """
    pet = tm.sculpted_macro_petal_geometry(center=center, seed=seed)
    mesh = bpy.data.meshes.new("MacroPetal_05_05b_Mesh")
    mesh.from_pydata([tuple(v) for v in pet["verts"]], [], pet["faces"])
    mesh.update()
    obj = bpy.data.objects.new("MacroPetal_05_05b", mesh)
    bpy.context.collection.objects.link(obj)
    obj.pass_index = 4

    mat = bpy.data.materials.new("Mat_MacroPetal_VeinedGouache")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    vein_wave = nt.nodes.new("ShaderNodeTexWave")
    vein_wave.inputs["Scale"].default_value = 5.4
    vein_wave.inputs["Detail"].default_value = 3.0
    nt.links.new(tex_coord.outputs["Generated"], vein_wave.inputs["Vector"])

    # 3-stop botanical gouache ColorRamp: moonlit-indigo underside -> periwinkle/ivory -> warm cream-ochre veins
    pig = pet["pigments"]
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'LINEAR'
    # Round 21: Ensure 4-tuple RGBA ColorRamp stops & mirror cupped petal pigments
    el = ramp.color_ramp.elements
    el[0].position = 0.0
    el[0].color = _srgb_to_lin(pig["moon_underside"])
    el[1].position = 0.84
    el[1].color = _srgb_to_lin(pig["cream_lit"])
    el_m = ramp.color_ramp.elements.new(0.36)
    el_m.color = _srgb_to_lin(pig["periwinkle_mid"])
    el_v = ramp.color_ramp.elements.new(0.62)
    el_v.color = _srgb_to_lin(pig["ochre_vein"])
    nt.links.new(vein_wave.outputs["Fac"], ramp.inputs["Fac"])

    # Translucent gouache + luminous emission mix modulated by grazing LayerWeight for soft dry-brush rim
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    translucent = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(ramp.outputs["Color"], translucent.inputs["Color"])
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32

    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Facing"], mix_s.inputs["Fac"])
    nt.links.new(emit.outputs["Emission"], mix_s.inputs[1])
    nt.links.new(translucent.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])

    mesh.materials.append(mat)
    return obj, mat


def build_rolling_sky_cumulus_banks(sky, n_banks=3, seed=1052, frame_idx=88, blocky_puff_mode=True):
    """Round 10 + Round 9 + Round 14: Build sculpted 3D rolling-sky volumetric cumulus banks (`05-02`)
    with superellipse (`p=2.7`) rounded-blocky warm-cream gouache puffs, flat periwinkle-slate
    undersides (`Mat_RollingSky_CumulusBank`), and multi-plane cumulus parallax depth
    (distant underbellies trailing at 0.94x vs. foreground warm-cream wisps at 1.07x).
    """
    sun_dir = sky.get("sun_dir", np.array([-0.58, -0.58, 0.57], dtype=np.float32))
    sun_dir = np.asarray(sun_dir, dtype=np.float64)
    sun_dir = sun_dir / max(float(np.linalg.norm(sun_dir)), 1e-8)

    # Shared volumetric sunlit-rim / cool-underbelly Cycles material for the cumulus cloud sea
    ref_geo = tm.sculpted_cumulus_billow_geometry(
        sun_dir=tuple(sun_dir), seed=seed, blocky_puff_mode=blocky_puff_mode,
    )
    pig = ref_geo["pigments"]

    mat = bpy.data.materials.new("Mat_RollingSky_CumulusBank")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.6
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.62
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    # Dot(Normal, SunDir) modulated by painterly hog-bristle noise for volumetric lighting drama
    dot_n = nt.nodes.new("ShaderNodeVectorMath")
    dot_n.operation = 'DOT_PRODUCT'
    dot_n.inputs[1].default_value = (float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2]))
    nt.links.new(geom.outputs["Normal"], dot_n.inputs[0])

    # Perturb NdotL slightly with painterly brush noise so shadow-to-rim boundary breaks up organically
    n_mul = nt.nodes.new("ShaderNodeMath")
    n_mul.operation = 'MULTIPLY'
    n_mul.inputs[1].default_value = 0.22
    nt.links.new(noise.outputs["Fac"], n_mul.inputs[0])

    add_fac = nt.nodes.new("ShaderNodeMath")
    add_fac.operation = 'ADD'
    nt.links.new(dot_n.outputs["Value"], add_fac.inputs[0])
    nt.links.new(n_mul.outputs["Value"], add_fac.inputs[1])

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = -0.65
    map_r.inputs["From Max"].default_value = 0.95
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0
    nt.links.new(add_fac.outputs["Value"], map_r.inputs["Value"])

    # 4-stop cumulus volumetric ColorRamp: deep slate-periwinkle underbelly -> periwinkle -> warm cream -> ivory-cream crown
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'LINEAR'
    el = ramp.color_ramp.elements
    el[0].position = 0.0
    el[0].color = _srgb_to_lin(pig.get("under_slate_deep", pig["under_indigo"]))
    el[1].position = 0.90
    el[1].color = _srgb_to_lin(pig["rim_gold_cream"])
    el_m1 = ramp.color_ramp.elements.new(0.34)
    el_m1.color = _srgb_to_lin(pig["mid_periwinkle"])
    el_m2 = ramp.color_ramp.elements.new(0.66)
    el_m2.color = _srgb_to_lin(pig["crown_cream"])
    nt.links.new(map_r.outputs["Result"], ramp.inputs["Fac"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    # Asymmetric 3-bank zenith layout mirroring 05-02 rolling cloud-sea staging + Round 9 multi-plane parallax
    roll_phase = float(max(0, int(frame_idx) - 88)) / 44.0
    bank_specs = [
        ((-12.0, 26.0, 32.0), 15.0, 8.2, 9.6),
        (( 22.0, 18.0, 36.0), 18.5, 9.4, 10.8),
        ((-26.0, -8.0, 40.0), 12.8, 6.8, 7.6),
    ]
    objs = []
    for bi in range(max(1, int(n_banks))):
        ctr, rx, ry, hh = bank_specs[bi % len(bank_specs)]
        # Distant underbelly parallax depth shift (0.94x vs foreground wisps 1.07x)
        ctr_p = (ctr[0] - 0.65 * roll_phase, ctr[1] + 0.42 * roll_phase, ctr[2])
        geo = tm.sculpted_cumulus_billow_geometry(
            center=ctr_p, radius_x=rx, radius_y=ry, height=hh,
            sun_dir=tuple(sun_dir), seed=seed + bi * 31,
            blocky_puff_mode=blocky_puff_mode,
        )
        mesh = bpy.data.meshes.new(f"RollingSky_CumulusBank_{bi}_Mesh")
        mesh.from_pydata([tuple(v) for v in geo["verts"]], [], geo["faces"])
        mesh.update()
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(f"RollingSky_CumulusBank_{bi}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.pass_index = 6
        objs.append(obj)

    # Round 9: Foreground warm-cream gouache wisp plane (1.07x parallax speed, closer zenith altitude)
    mat_wisp = bpy.data.materials.new("Mat_RollingSky_FgWisps")
    mat_wisp.use_nodes = True
    nt_w = mat_wisp.node_tree
    nt_w.nodes.clear()
    out_w = nt_w.nodes.new("ShaderNodeOutputMaterial")
    emit_w = nt_w.nodes.new("ShaderNodeEmission")
    emit_w.inputs["Color"].default_value = _srgb_to_lin(pig["rim_gold_cream"])
    emit_w.inputs["Strength"].default_value = 1.02
    nt_w.links.new(emit_w.outputs["Emission"], out_w.inputs["Surface"])

    w_verts, w_faces = [], []
    rng_w = np.random.default_rng((int(seed) + 9052) & 0xFFFFFFFF)
    for wi in range(6):
        ang_w = math.radians(wi * 60.0 + 18.0 * roll_phase)
        rad_w = float(rng_w.uniform(9.0, 22.0))
        wx = rad_w * math.cos(ang_w)
        wy = rad_w * math.sin(ang_w) + 12.0
        wz = 27.5 + float(rng_w.uniform(-1.2, 1.2))
        wl, ww = float(rng_w.uniform(4.2, 7.5)), float(rng_w.uniform(1.4, 2.6))
        v0 = len(w_verts)
        w_verts.extend([
            (wx - wl, wy - ww, wz), (wx + wl, wy - ww, wz),
            (wx + wl, wy + ww, wz), (wx - wl, wy + ww, wz),
        ])
        w_faces.append((v0, v0 + 1, v0 + 2, v0 + 3))
    m_wisp = bpy.data.meshes.new("RollingSky_ForegroundWisps_Mesh")
    m_wisp.from_pydata(w_verts, [], w_faces)
    m_wisp.update()
    m_wisp.materials.append(mat_wisp)
    obj_wisp = bpy.data.objects.new("RollingSky_ForegroundWisps", m_wisp)
    bpy.context.collection.objects.link(obj_wisp)
    obj_wisp.pass_index = 6

    return objs, mat


def build_horizon_cumulus_banks(sky, n_banks=4, seed=13010, blocky_puff_mode=True):
    """Round 13 + Round 12: Build sculpted 3D daylight horizon cumulus cloud banks (`05-01` & `05-03a`)
    with chunky rounded-blocky warm-cream gouache cumulus puffs, clean flat periwinkle-slate undersides,
    and unified golden-ivory sunlit crowns (`Mat_Horizon_CumulusBank`, 4-tuple RGBA), preserving the
    shared macro terrain and matching `05-02` & `05-04b`.
    """
    sun_dir = sky.get("sun_dir", np.array([-0.58, -0.58, 0.57], dtype=np.float32))
    sun_dir = np.asarray(sun_dir, dtype=np.float64)
    sun_dir = sun_dir / max(float(np.linalg.norm(sun_dir)), 1e-8)

    ref_geo = tm.sculpted_horizon_cumulus_bank_geometry(
        sun_dir=tuple(sun_dir), seed=seed, blocky_puff_mode=blocky_puff_mode,
    )
    pig = ref_geo["pigments"]

    mat = bpy.data.materials.new("Mat_Horizon_CumulusBank")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.60
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    dot_n = nt.nodes.new("ShaderNodeVectorMath")
    dot_n.operation = 'DOT_PRODUCT'
    dot_n.inputs[1].default_value = (float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2]))
    nt.links.new(geom.outputs["Normal"], dot_n.inputs[0])

    n_mul = nt.nodes.new("ShaderNodeMath")
    n_mul.operation = 'MULTIPLY'
    n_mul.inputs[1].default_value = 0.24
    nt.links.new(noise.outputs["Fac"], n_mul.inputs[0])

    add_fac = nt.nodes.new("ShaderNodeMath")
    add_fac.operation = 'ADD'
    nt.links.new(dot_n.outputs["Value"], add_fac.inputs[0])
    nt.links.new(n_mul.outputs["Value"], add_fac.inputs[1])

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = -0.62
    map_r.inputs["From Max"].default_value = 0.94
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0
    nt.links.new(add_fac.outputs["Value"], map_r.inputs["Value"])

    # 4-stop unified daylight cumulus ColorRamp: muted indigo underbelly -> slate-periwinkle -> warm ochre-cream -> golden-ivory rim
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'LINEAR'
    el = ramp.color_ramp.elements
    el[0].position = 0.0
    el[0].color = _srgb_to_lin(pig["under_indigo"])
    el[1].position = 0.92
    el[1].color = _srgb_to_lin(pig["rim_gold_cream"])
    el_m1 = ramp.color_ramp.elements.new(0.35)
    el_m1.color = _srgb_to_lin(pig["mid_periwinkle"])
    el_m2 = ramp.color_ramp.elements.new(0.66)
    el_m2.color = _srgb_to_lin(pig["warm_mid_ochre"])
    nt.links.new(map_r.outputs["Result"], ramp.inputs["Fac"])

    # Round 16: Smooth horizon-band Z-falloff so lower cloud skirts blend softly into the horizon sky
    # without stray bright flecks while preserving crisp warm golden-ivory sunlit crowns above!
    dot_z = nt.nodes.new("ShaderNodeVectorMath")
    dot_z.operation = 'DOT_PRODUCT'
    dot_z.inputs[1].default_value = (0.0, 0.0, 1.0)
    nt.links.new(geom.outputs["Position"], dot_z.inputs[0])
    hor_fade = nt.nodes.new("ShaderNodeMapRange")
    hor_fade.clamp = True
    hor_fade.inputs["From Min"].default_value = 42.0
    hor_fade.inputs["From Max"].default_value = 60.0
    hor_fade.inputs["To Min"].default_value = 0.35
    hor_fade.inputs["To Max"].default_value = 1.0
    nt.links.new(dot_z.outputs["Value"], hor_fade.inputs["Value"])

    mix_hor = nt.nodes.new("ShaderNodeMix")
    mix_hor.data_type = 'RGBA'
    c_hor_sky = np.asarray(sky.get("horizon", np.array([0.74, 0.83, 0.92], dtype=np.float32)), dtype=np.float32)
    mix_hor.inputs["A"].default_value = _srgb_to_lin(c_hor_sky)
    nt.links.new(hor_fade.outputs["Result"], mix_hor.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_hor.inputs["B"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(mix_hor.outputs["Result"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    # Round 37: 4 sculptural horizon cumulus banks (upper-right bank broken into stepped multi-puff tiers
    # matching 05-03a, with softly tapered periwinkle-lavender undersides matching 05-01b!)
    horizon_specs = [
        ((-115.0, 240.0, 56.0), 46.0, 18.0, 21.0, 10.5),
        (( -18.0, 280.0, 68.0), 48.0, 20.0, 25.0, 12.0),
        ((  92.0, 255.0, 62.0), 42.0, 18.0, 24.0, 11.0),
        (( 178.0, 270.0, 66.0), 40.0, 16.0, 21.0, 10.0),
    ]
    objs = []
    for bi in range(max(1, int(n_banks))):
        ctr, sx, dy, hh, tdeg = horizon_specs[bi % len(horizon_specs)]
        geo = tm.sculpted_horizon_cumulus_bank_geometry(
            center=ctr, span_x=sx, depth_y=dy, height=hh, tilt_deg=tdeg,
            sun_dir=tuple(sun_dir), seed=seed + bi * 37,
            blocky_puff_mode=blocky_puff_mode,
        )
        mesh = bpy.data.meshes.new(f"Horizon_CumulusBank_{bi}_Mesh")
        mesh.from_pydata([tuple(v) for v in geo["verts"]], [], geo["faces"])
        mesh.update()
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(f"Horizon_CumulusBank_{bi}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.pass_index = 6
        objs.append(obj)

    return objs, mat


def build_hill_crest_morning_haze(sky, seed=14010):
    """Round 14: Build 3D golden-ivory hill-crest morning haze & backlit grass-tip glint strip (`05-01`)
    with soft atmospheric mist & sunlit ridge glint Cycles shader (`Mat_HillCrest_MorningHaze`).
    """
    hfield = tm.compute_hill_crest_haze_field(seed=seed)
    pig = hfield["pigments"]

    mat = bpy.data.materials.new("Mat_HillCrest_MorningHaze")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.6
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.58
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.34

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'LINEAR'
    el = ramp.color_ramp.elements
    el[0].position = 0.0
    el[0].color = _srgb_to_lin(pig["glint_olive_gold"])
    el[1].position = 0.90
    el[1].color = _srgb_to_lin(pig["haze_golden_ivory"])
    el_m = ramp.color_ramp.elements.new(0.52)
    el_m.color = _srgb_to_lin(pig["glint_sun_tip"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])

    mix_g = nt.nodes.new("ShaderNodeMix")
    mix_g.data_type = 'RGBA'
    mix_g.inputs["B"].default_value = _srgb_to_lin(pig["haze_golden_ivory"])
    nt.links.new(lw.outputs["Facing"], mix_g.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_g.inputs["A"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(mix_g.outputs["Result"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mesh = bpy.data.meshes.new("HillCrest_MorningHaze_Mesh")
    mesh.from_pydata([tuple(v) for v in hfield["verts"]], [], hfield["faces"])
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("HillCrest_MorningHaze", mesh)
    bpy.context.collection.objects.link(obj)
    obj.pass_index = 7
    return obj, mat


def build_backlit_cloud_plume_prop(sky, base_center=(-4.5, 16.0, 26.0), seed=11048):
    """Round 11: Build sculpted 3D ascending cumulus cloud plume (`05-04b`) behind Amy's raised hand
    with a 4-stop volumetric sunlit-crown / cool slate-periwinkle impasto Cycles shader
    (`Mat_BacklitCloudPlume_Impasto`).
    """
    sun_dir = np.asarray(sky["sun_dir"], dtype=np.float64)
    sun_dir = sun_dir / max(float(np.linalg.norm(sun_dir)), 1e-8)

    plume = tm.sculpted_backlit_cloud_plume_geometry(
        base_center=base_center,
        sun_dir=tuple(sun_dir),
        seed=seed,
    )
    pig = plume["pigments"]

    mat = bpy.data.materials.new("Mat_BacklitCloudPlume_Impasto")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.2
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.60
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    dot_n = nt.nodes.new("ShaderNodeVectorMath")
    dot_n.operation = 'DOT_PRODUCT'
    dot_n.inputs[1].default_value = (float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2]))
    nt.links.new(geom.outputs["Normal"], dot_n.inputs[0])

    n_mul = nt.nodes.new("ShaderNodeMath")
    n_mul.operation = 'MULTIPLY'
    n_mul.inputs[1].default_value = 0.24
    nt.links.new(noise.outputs["Fac"], n_mul.inputs[0])

    add_fac = nt.nodes.new("ShaderNodeMath")
    add_fac.operation = 'ADD'
    nt.links.new(dot_n.outputs["Value"], add_fac.inputs[0])
    nt.links.new(n_mul.outputs["Value"], add_fac.inputs[1])

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = -0.60
    map_r.inputs["From Max"].default_value = 0.92
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0
    nt.links.new(add_fac.outputs["Value"], map_r.inputs["Value"])

    # 4-stop cumulus plume ColorRamp: cool slate-periwinkle -> warm cream -> pale ochre crown -> golden-cream rim
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'LINEAR'
    el = ramp.color_ramp.elements
    el[0].position = 0.0
    el[0].color = _srgb_to_lin(pig["slate_periwinkle"])
    el[1].position = 0.92
    el[1].color = _srgb_to_lin(pig["rim_gold_cream"])
    el_m1 = ramp.color_ramp.elements.new(0.42)
    el_m1.color = _srgb_to_lin(pig["mid_cream"])
    el_m2 = ramp.color_ramp.elements.new(0.72)
    el_m2.color = _srgb_to_lin(pig["ochre_crown"])
    nt.links.new(map_r.outputs["Result"], ramp.inputs["Fac"])

    # Grazing rim glow via LayerWeight for sunlit backlit cloud crown translucency
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.28
    rim_mix = nt.nodes.new("ShaderNodeMix")
    rim_mix.data_type = 'RGBA'
    rim_mix.inputs["B"].default_value = _srgb_to_lin(pig["rim_gold_cream"])
    nt.links.new(lw.outputs["Facing"], rim_mix.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], rim_mix.inputs["A"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(rim_mix.outputs["Result"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mesh = bpy.data.meshes.new("BacklitCloudPlume_05_04b_Mesh")
    mesh.from_pydata([tuple(v) for v in plume["verts"]], [], plume["faces"])
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("BacklitCloudPlume_05_04b", mesh)
    bpy.context.collection.objects.link(obj)
    obj.pass_index = 6
    return obj, mat


def build_white_night_particles_and_veils(sky, n_drops=18, n_veils=4, seed=12060, frame_idx=600, shot_id="05-06a"):
    """Round 12 + Round 11 (Sakuga): Build sculpted 3D white-night 3-plane DoF parallax particles
    (foreground perimeter bokeh, midground hero drops, background distant specks), nocturnal
    cloud-veil ribbons, and curved horizon mist band anchored above `terrain_height(x, y)`
    with Fresnel-feathered Cycles shaders (4-tuple RGBA, preserving `05-06e` exact stillness).
    """
    wn = tm.sculpted_white_night_veil_and_drop_geometry(
        n_drops=n_drops, n_veils=n_veils, seed=seed, frame_idx=frame_idx, shot_id=shot_id,
    )
    pig = wn["pigments"]

    def _make_feathered_nocturnal_mat(name, col_core, col_edge, blend_val=0.38):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = float(blend_val)
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = 'LINEAR'
        el = ramp.color_ramp.elements
        el[0].position = 0.0
        el[0].color = _srgb_to_lin(col_core)
        el[1].position = 0.88
        el[1].color = _srgb_to_lin(col_edge)
        nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix_s = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lw.outputs["Facing"], mix_s.inputs["Fac"])
        nt.links.new(emit.outputs["Emission"], mix_s.inputs[1])
        nt.links.new(transp.outputs["BSDF"], mix_s.inputs[2])
        nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
        return mat

    mat_drop = _make_feathered_nocturnal_mat("Mat_WhiteNight_InkBloom", pig["drop_moon_rim"], pig["bloom_moonlit_indigo"], blend_val=0.36)
    mat_veil = _make_feathered_nocturnal_mat("Mat_WhiteNight_CloudVeil", pig["veil_mid_ultramarine"], pig["veil_deep_indigo"], blend_val=0.45)
    mat_bokeh = _make_feathered_nocturnal_mat("Mat_WhiteNight_ForegroundBokeh", pig["bokeh_periwinkle"], pig["bloom_moonlit_indigo"], blend_val=0.52)
    mat_mist = _make_feathered_nocturnal_mat("Mat_WhiteNight_HorizonMist", pig["horizon_mist_indigo"], pig["veil_deep_indigo"], blend_val=0.58)

    m_drop = bpy.data.meshes.new("WhiteNight_InkDrops_05_06_Mesh")
    m_drop.from_pydata([tuple(v) for v in wn["drop_verts"]], [], wn["drop_faces"])
    m_drop.update()
    m_drop.materials.append(mat_drop)
    obj_drop = bpy.data.objects.new("WhiteNight_InkDrops_05_06", m_drop)
    bpy.context.collection.objects.link(obj_drop)
    obj_drop.pass_index = 4

    m_veil = bpy.data.meshes.new("WhiteNight_CloudVeil_05_06_Mesh")
    m_veil.from_pydata([tuple(v) for v in wn["veil_verts"]], [], wn["veil_faces"])
    m_veil.update()
    m_veil.materials.append(mat_veil)
    obj_veil = bpy.data.objects.new("WhiteNight_CloudVeil_05_06", m_veil)
    bpy.context.collection.objects.link(obj_veil)
    obj_veil.pass_index = 6

    m_bokeh = bpy.data.meshes.new("WhiteNight_ForegroundBokeh_05_06_Mesh")
    m_bokeh.from_pydata([tuple(v) for v in wn["foreground_bokeh_verts"]], [], wn["foreground_bokeh_faces"])
    m_bokeh.update()
    m_bokeh.materials.append(mat_bokeh)
    obj_bokeh = bpy.data.objects.new("WhiteNight_ForegroundBokeh_05_06", m_bokeh)
    bpy.context.collection.objects.link(obj_bokeh)
    obj_bokeh.pass_index = 4

    m_specks = bpy.data.meshes.new("WhiteNight_BackgroundSpecks_05_06_Mesh")
    m_specks.from_pydata([tuple(v) for v in wn["background_speck_verts"]], [], wn["background_speck_faces"])
    m_specks.update()
    m_specks.materials.append(mat_drop)
    obj_specks = bpy.data.objects.new("WhiteNight_BackgroundSpecks_05_06", m_specks)
    bpy.context.collection.objects.link(obj_specks)
    obj_specks.pass_index = 4

    m_mist = bpy.data.meshes.new("WhiteNight_HorizonMist_05_06_Mesh")
    m_mist.from_pydata([tuple(v) for v in wn["horizon_mist_verts"]], [], wn["horizon_mist_faces"])
    m_mist.update()
    m_mist.materials.append(mat_mist)
    obj_mist = bpy.data.objects.new("WhiteNight_HorizonMist_05_06", m_mist)
    bpy.context.collection.objects.link(obj_mist)
    obj_mist.pass_index = 6

    # Round 22: Sculpted nocturnal meadow-ridge grass silhouettes with Fresnel moonlight rim (4-tuple RGBA)
    mat_ridge_grass = _make_feathered_nocturnal_mat(
        "Mat_WhiteNight_RidgeGrass",
        pig["ridge_prussian_dark"],
        pig["ridge_moonlight_rim"],
        blend_val=0.42,
    )
    m_rgrass = bpy.data.meshes.new("WhiteNight_RidgeGrass_05_06_Mesh")
    m_rgrass.from_pydata([tuple(v) for v in wn["ridge_grass_verts"]], [], wn["ridge_grass_faces"])
    m_rgrass.update()
    m_rgrass.materials.append(mat_ridge_grass)
    obj_rgrass = bpy.data.objects.new("WhiteNight_RidgeGrass_05_06", m_rgrass)
    bpy.context.collection.objects.link(obj_rgrass)
    obj_rgrass.pass_index = 2

    # Round 53: 4 Gracefully curved soft-glowing midground cupped cream-white hero petals (4-tuple RGBA)
    mat_hero_petals = _make_feathered_nocturnal_mat(
        "Mat_WhiteNight_HeroPetals",
        pig["hero_petal_cream"],
        pig["hero_petal_under"],
        blend_val=0.34,
    )
    m_hpet = bpy.data.meshes.new("WhiteNight_HeroPetals_05_06_Mesh")
    m_hpet.from_pydata([tuple(v) for v in wn["hero_petal_verts"]], [], wn["hero_petal_faces"])
    m_hpet.update()
    m_hpet.materials.append(mat_hero_petals)
    obj_hpet = bpy.data.objects.new("WhiteNight_HeroPetals_05_06", m_hpet)
    bpy.context.collection.objects.link(obj_hpet)
    obj_hpet.pass_index = 4

    return {
        "drops": obj_drop,
        "hero_petals": obj_hpet,
        "veils": obj_veil,
        "foreground_bokeh": obj_bokeh,
        "background_specks": obj_specks,
        "horizon_mist": obj_mist,
        "ridge_grass": obj_rgrass,
        "mat_drop": mat_drop,
        "mat_hero_petals": mat_hero_petals,
        "mat_veil": mat_veil,
        "mat_bokeh": mat_bokeh,
        "mat_mist": mat_mist,
        "mat_ridge_grass": mat_ridge_grass,
        "parallax_planes": wn["parallax_planes"],
        "stillness_frozen": wn["stillness_frozen"],
        "hold_step": wn["hold_step"],
    }


def build_twilight_backlit_grass_and_petals(sky, n_blades=42, n_petals=14, frame_idx=468, seed=15050):
    """Round 15: Build 3D `05-05a` twilight backlit amber-rim grass blades & floating petals with
    feathered twilight-ivory / pale-amber micro-glow Cycles materials, mirroring
    `impasto_engine.sculpt_twilight_grass_and_petals`.
    """
    twi = tm.compute_twilight_backlit_grass_and_petal_glow(
        n_blades=n_blades, n_petals=n_petals, frame_idx=frame_idx, seed=seed,
    )
    pigs = twi["pigments"]

    # 1. Backlit Amber-Rim Twilight Grass Material (cool indigo/violet hollow + Fresnel warm-amber rim + paper tooth)
    mat_grass = bpy.data.materials.new("Mat_Twilight_AmberBacklitGrass")
    mat_grass.use_nodes = True
    nt_g = mat_grass.node_tree
    nt_g.nodes.clear()

    out_g = nt_g.nodes.new("ShaderNodeOutputMaterial")
    emit_g = nt_g.nodes.new("ShaderNodeEmission")
    mix_col_g = nt_g.nodes.new("ShaderNodeMix")
    mix_col_g.data_type = "RGBA"
    fres_g = nt_g.nodes.new("ShaderNodeLayerWeight")
    fres_g.inputs["Blend"].default_value = 0.42
    tooth_g = nt_g.nodes.new("ShaderNodeTexNoise")
    tooth_g.inputs["Scale"].default_value = 46.0
    tooth_g.inputs["Detail"].default_value = 5.0
    math_g = nt_g.nodes.new("ShaderNodeMath")
    math_g.operation = "MULTIPLY"

    is_deep_twi = float(sky.get("ambient_mix", 0.30)) >= 0.45
    rim_rgb = pigs.get("moonlight_periwinkle_rim", (0.565, 0.655, 0.885)) if is_deep_twi else pigs["amber_rim"]
    hollow_rgb = pigs["indigo_hollow"] if is_deep_twi else pigs.get("dusk_olive_underside", (0.195, 0.275, 0.125))
    mix_col_g.inputs["A"].default_value = (*[float(c) for c in hollow_rgb], 1.0)
    mix_col_g.inputs["B"].default_value = (*[float(c) for c in rim_rgb], 1.0)
    nt_g.links.new(fres_g.outputs["Facing"], math_g.inputs[0])
    nt_g.links.new(tooth_g.outputs["Fac"], math_g.inputs[1])
    nt_g.links.new(math_g.outputs["Value"], mix_col_g.inputs["Factor"])
    nt_g.links.new(mix_col_g.outputs["Result"], emit_g.inputs["Color"])
    emit_g.inputs["Strength"].default_value = 1.08
    nt_g.links.new(emit_g.outputs["Emission"], out_g.inputs["Surface"])

    # 2. Floating Twilight Petal Micro-Glow Material (feathered twilight-ivory / pale-amber glow)
    mat_petal = bpy.data.materials.new("Mat_Twilight_PetalMicroGlow")
    mat_petal.use_nodes = True
    nt_p = mat_petal.node_tree
    nt_p.nodes.clear()

    out_p = nt_p.nodes.new("ShaderNodeOutputMaterial")
    mix_sh_p = nt_p.nodes.new("ShaderNodeMixShader")
    transp_p = nt_p.nodes.new("ShaderNodeBsdfTransparent")
    emit_p = nt_p.nodes.new("ShaderNodeEmission")
    mix_col_p = nt_p.nodes.new("ShaderNodeMix")
    mix_col_p.data_type = "RGBA"
    lw_p = nt_p.nodes.new("ShaderNodeLayerWeight")
    lw_p.inputs["Blend"].default_value = 0.36

    mix_col_p.inputs["A"].default_value = (*[float(c) for c in pigs["petal_ivory_glow"]], 1.0)
    mix_col_p.inputs["B"].default_value = (*[float(c) for c in pigs["petal_amber_halo"]], 1.0)
    nt_p.links.new(lw_p.outputs["Facing"], mix_col_p.inputs["Factor"])
    nt_p.links.new(mix_col_p.outputs["Result"], emit_p.inputs["Color"])
    emit_p.inputs["Strength"].default_value = 1.15
    mix_sh_p.inputs["Fac"].default_value = 0.78
    nt_p.links.new(transp_p.outputs["BSDF"], mix_sh_p.inputs[1])
    nt_p.links.new(emit_p.outputs["Emission"], mix_sh_p.inputs[2])
    nt_p.links.new(mix_sh_p.outputs["Shader"], out_p.inputs["Surface"])

    m_grass = bpy.data.meshes.new("Twilight_BacklitGrass_05_05a_Mesh")
    m_grass.from_pydata([tuple(v) for v in twi["blade_verts"]], [], twi["blade_faces"])
    m_grass.update()
    m_grass.materials.append(mat_grass)
    obj_grass = bpy.data.objects.new("Twilight_BacklitGrass_05_05a", m_grass)
    bpy.context.collection.objects.link(obj_grass)
    obj_grass.pass_index = 2

    m_petal = bpy.data.meshes.new("Twilight_FloatingPetals_05_05a_Mesh")
    m_petal.from_pydata([tuple(v) for v in twi["petal_verts"]], [], twi["petal_faces"])
    m_petal.update()
    m_petal.materials.append(mat_petal)
    obj_petal = bpy.data.objects.new("Twilight_FloatingPetals_05_05a", m_petal)
    bpy.context.collection.objects.link(obj_petal)
    obj_petal.pass_index = 4

    # 3. Round 10: Soft, short, gently curved luminous pale-blue/warm-cream twilight pollen drift & firefly cards
    hold_step_twi = int(frame_idx) // 2
    t_twi_drift = float(hold_step_twi) / 12.0
    mat_mote = bpy.data.materials.new("Mat_Twilight_MoteTrails")
    mat_mote.use_nodes = True
    nt_m = mat_mote.node_tree
    nt_m.nodes.clear()
    out_m = nt_m.nodes.new("ShaderNodeOutputMaterial")
    emit_m = nt_m.nodes.new("ShaderNodeEmission")
    emit_m.inputs["Color"].default_value = (*[float(c) for c in pigs["petal_ivory_glow"]], 1.0)
    emit_m.inputs["Strength"].default_value = 0.86
    nt_m.links.new(emit_m.outputs["Emission"], out_m.inputs["Surface"])

    mote_verts, mote_faces = [], []
    rng_mt = np.random.default_rng((int(seed) + 9505) & 0xFFFFFFFF)
    for mi in range(14):
        mx = float(rng_mt.uniform(-3.2, 3.2)) + 0.14 * t_twi_drift + 0.08 * math.sin(t_twi_drift + mi * 0.8)
        my = float(rng_mt.uniform(-2.0, 3.5)) + 0.09 * math.cos(t_twi_drift + mi * 0.7)
        mz = float(tm.terrain_height(mx, my)) + float(rng_mt.uniform(1.2, 4.2)) + 0.07 * t_twi_drift
        # Short, gently curved pollen drift / soft firefly card (no long straight vertical rain streaks!)
        ml, mw = float(rng_mt.uniform(0.08, 0.16)), float(rng_mt.uniform(0.045, 0.085))
        bend_z = float(rng_mt.uniform(-0.025, 0.025))
        v0 = len(mote_verts)
        mote_verts.extend([
            (mx - ml * 0.5, my, mz - mw),
            (mx, my + 0.015, mz - mw * 0.85 + bend_z),
            (mx + ml * 0.5, my, mz - mw),
            (mx + ml * 0.5, my, mz + mw),
            (mx, my + 0.015, mz + mw * 0.85 + bend_z),
            (mx - ml * 0.5, my, mz + mw),
        ])
        mote_faces.append((v0, v0 + 1, v0 + 4, v0 + 5))
        mote_faces.append((v0 + 1, v0 + 2, v0 + 3, v0 + 4))
    m_mote = bpy.data.meshes.new("Twilight_MoteTrails_05_05a_Mesh")
    m_mote.from_pydata(mote_verts, [], mote_faces)
    m_mote.update()
    m_mote.materials.append(mat_mote)
    obj_mote = bpy.data.objects.new("Twilight_MoteTrails_05_05a", m_mote)
    bpy.context.collection.objects.link(obj_mote)
    obj_mote.pass_index = 4

    # 4. Round 14: Rounded-blocky gouache puff lone twilight cloud (`05-05a`)
    #    (warm dusk-cream -> cool nocturnal periwinkle-blue, strictly 4-tuple RGBA!)
    mat_cloud = bpy.data.materials.new("Mat_Twilight_LoneCloud")
    mat_cloud.use_nodes = True
    nt_c = mat_cloud.node_tree
    nt_c.nodes.clear()
    out_c = nt_c.nodes.new("ShaderNodeOutputMaterial")
    emit_c = nt_c.nodes.new("ShaderNodeEmission")
    mix_col_c = nt_c.nodes.new("ShaderNodeMix")
    mix_col_c.data_type = "RGBA"
    lw_c = nt_c.nodes.new("ShaderNodeLayerWeight")
    lw_c.inputs["Blend"].default_value = 0.45
    cloud_top_rgb = pigs["twilight_cloud_periwinkle"] if is_deep_twi else pigs["dusk_cloud_cream"]
    cloud_bot_rgb = pigs["twilight_cloud_indigo"] if is_deep_twi else pigs["dusk_cloud_under"]
    mix_col_c.inputs["A"].default_value = (*[float(c) for c in cloud_bot_rgb], 1.0)
    mix_col_c.inputs["B"].default_value = (*[float(c) for c in cloud_top_rgb], 1.0)
    nt_c.links.new(lw_c.outputs["Facing"], mix_col_c.inputs["Factor"])
    nt_c.links.new(mix_col_c.outputs["Result"], emit_c.inputs["Color"])
    emit_c.inputs["Strength"].default_value = 0.96 if is_deep_twi else 1.04
    nt_c.links.new(emit_c.outputs["Emission"], out_c.inputs["Surface"])

    m_cloud = bpy.data.meshes.new("Twilight_LoneCloud_05_05a_Mesh")
    m_cloud.from_pydata([tuple(v) for v in twi["lone_cloud_verts"]], [], twi["lone_cloud_faces"])
    m_cloud.update()
    m_cloud.materials.append(mat_cloud)
    obj_cloud = bpy.data.objects.new("Twilight_LoneCloud_05_05a", m_cloud)
    bpy.context.collection.objects.link(obj_cloud)
    obj_cloud.pass_index = 6

    return {
        "grass": obj_grass,
        "petals": obj_petal,
        "mote_trails": obj_mote,
        "lone_cloud": obj_cloud,
        "mat_grass": mat_grass,
        "mat_petal": mat_petal,
        "mat_mote": mat_mote,
        "mat_lone_cloud": mat_cloud,
        "lone_cloud_style": twi.get("lone_cloud_style", "rounded_blocky_gouache"),
        "dusk_cloud_drift_phase": round(t_twi_drift, 4),
        "curved_organic_mode": bool(twi.get("curved_organic_mode", True)),
        "broad_brush_silhouette_mode": bool(twi.get("broad_brush_silhouette_mode", True)),
        "tapered_pointed_tips": bool(twi.get("tapered_pointed_tips", True)),
        "blade_segments": int(twi.get("blade_segments", 4)),
    }


def build_05_04b_curved_framing_grass(sky, n_blades=42, frame_idx=292, seed=14048):
    """Round 14: Build 3D `05-04b` graceful curved organic gouache framing grass blades
    (5-ring / 4-segment tapering blades along the left & right foreground banks, keeping the
    central backlit hand & white cuff corridor strictly clear) with warm golden-ochre backlit rim
    and deep olive-moss underside shader (`Mat_05_04b_CurvedFramingGrass`, strictly 4-tuple RGBA).
    """
    fg = tm.compute_05_04b_curved_framing_grass(
        n_blades=n_blades, frame_idx=frame_idx, seed=seed,
    )
    pigs = fg["pigments"]

    mat_grass = bpy.data.materials.new("Mat_05_04b_CurvedFramingGrass")
    mat_grass.use_nodes = True
    nt = mat_grass.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.44
    tooth = nt.nodes.new("ShaderNodeTexNoise")
    tooth.inputs["Scale"].default_value = 42.0
    tooth.inputs["Detail"].default_value = 5.0
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"

    mix_col.inputs["A"].default_value = (*[float(c) for c in pigs["deep_olive_moss"]], 1.0)
    mix_col.inputs["B"].default_value = (*[float(c) for c in pigs["golden_ochre_rim"]], 1.0)
    nt.links.new(lw.outputs["Facing"], mul.inputs[0])
    nt.links.new(tooth.outputs["Fac"], mul.inputs[1])
    nt.links.new(mul.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], emit.inputs["Color"])
    emit.inputs["Strength"].default_value = 1.06
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    m_grass = bpy.data.meshes.new("FramingGrass_05_04b_Mesh")
    m_grass.from_pydata([tuple(v) for v in fg["blade_verts"]], [], fg["blade_faces"])
    m_grass.update()
    m_grass.materials.append(mat_grass)
    obj_grass = bpy.data.objects.new("FramingGrass_05_04b", m_grass)
    bpy.context.collection.objects.link(obj_grass)
    obj_grass.pass_index = 2

    return {
        "grass": obj_grass,
        "mat_grass": mat_grass,
        "curved_organic_mode": bool(fg["curved_organic_mode"]),
        "broad_brush_reed_mode": bool(fg.get("broad_brush_reed_mode", True)),
        "blade_segments": int(fg["blade_segments"]),
        "hero_corridor_clear": bool(fg["hero_corridor_clear"]),
        "sunlit_grass_tip_accents": bool(fg.get("sunlit_grass_tip_accents", True)),
        "varied_crossing_grass_angles": bool(fg.get("varied_crossing_grass_angles", True)),
        "hold_step": int(fg["hold_step"]),
        "pigments": pigs,
    }


def build_05_01_grass_wave_clumps(sky, frame_idx=0, seed=17010, shot_id="05-01b"):
    """Round 17/18/19: Build 3D foreground-vs-midground `05-01a` (upright wind-swept blades
    looking up from underneath) or `05-01b` (wind-flattened lateral/horizontal skimming ribbons)
    with coherent wind-gust wave Cycles shader (`Mat_05_01_GrassWave_Impasto`:
    warm sunlit olive-gold crest catchlights vs. cool slate-green trough shadows).
    """
    geom = tm.compute_05_01_grass_wave_hierarchy(
        n_fg=18, n_mid=36, frame_idx=frame_idx, seed=seed, shot_id=shot_id,
    )
    pigs = geom["pigments"]

    def _make_mesh_obj(name, verts, faces):
        m = bpy.data.meshes.new(f"{name}_Mesh")
        m.from_pydata([tuple(float(c) for c in v) for v in verts], [], faces)
        m.update()
        o = bpy.data.objects.new(name, m)
        o.pass_index = 2
        bpy.context.collection.objects.link(o)
        return o

    obj_fg = _make_mesh_obj("Meadow_05_01_FgGrassClumps", geom["fg_verts"], geom["fg_faces"])
    obj_mid = _make_mesh_obj("Meadow_05_01_MidGrassSweeps", geom["mid_verts"], geom["mid_faces"])

    mat = bpy.data.materials.new("Mat_05_01_GrassWave_Impasto")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL" if str(shot_id) == "05-01a" else "X"
    wave.inputs["Scale"].default_value = 0.24
    wave.inputs["Distortion"].default_value = 2.4
    wave.inputs["Detail"].default_value = 2.5
    # Round 9: Sweeping cloud-shadow / golden sunlight band phase on 05-01b lateral rush (05-01a stays distinct!)
    sweep_phase = 0.0 if str(shot_id) == "05-01a" else round(float(int(frame_idx) // 2) * 0.22, 4)
    if "Phase Offset" in wave.inputs:
        wave.inputs["Phase Offset"].default_value = sweep_phase

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "B_SPLINE"
    e0 = ramp.color_ramp.elements[0]
    e0.position = 0.16
    e0.color = _srgb_to_lin(pigs["trough_slate_green"])
    em = ramp.color_ramp.elements.new(0.52)
    em.color = _srgb_to_lin(pigs["mid_olive_sage"])
    e1 = ramp.color_ramp.elements[1]
    e1.position = 0.86
    e1.color = _srgb_to_lin(pigs["crest_olive_gold"])

    nt.links.new(geo.outputs["Position"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    obj_fg.data.materials.append(mat)
    obj_mid.data.materials.append(mat)
    return {
        "shot_id": str(shot_id),
        "fg_clumps": obj_fg,
        "mid_sweeps": obj_mid,
        "material": mat,
        "scale_ratio": geom["scale_ratio"],
        "mean_pitch_deg": geom["mean_pitch_deg"],
        "cloud_shadow_sweep_phase": sweep_phase,
    }


def build_sakuga_speed_ribbon_cards(sky, shot_id="05-01b", n_ribbons=16, frame_idx=44, seed=20010):
    """Build 3D velocity-aligned anime sakuga speed-ribbon cards & palette-safe Cycles shader
    (`Mat_Sakuga_SpeedRibbon_Impasto`) for high-velocity moves (`05-01b`, `05-02`, `05-04a`).

    Strictly honors on-2s hold locking (`frame_idx // 2`) and palette-safe pigments
    (warm sunlit cream-gold, airy sky periwinkle, deep cool-olive — zero pure black/white,
    zero pink/magenta, zero cyan/teal).
    """
    hold_step = int(frame_idx) // 2
    rng = np.random.default_rng((int(seed) + hold_step * 97) & 0xFFFFFFFF)

    pigs = {
        "ribbon_sun_cream": np.array([0.946, 0.916, 0.778], dtype=np.float32),
        "ribbon_sky_peri": np.array([0.568, 0.658, 0.838], dtype=np.float32),
        "ribbon_olive_dark": np.array([0.278, 0.362, 0.184], dtype=np.float32),
    }

    verts = []
    faces = []
    v_offset = 0
    for ri in range(max(4, int(n_ribbons))):
        if str(shot_id) == "05-02":
            # Tangential whip-roll arc ribbons encircling the overhead sky vault
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(3.2, 8.5))
            arc_len = float(rng.uniform(1.4, 3.6))
            width = float(rng.uniform(0.08, 0.22))
            z_h = float(rng.uniform(4.5, 11.5))
            d_th = arc_len / max(rad, 1.0)
            p0 = (rad * math.cos(ang), rad * math.sin(ang), z_h)
            p1 = (rad * math.cos(ang + d_th), rad * math.sin(ang + d_th), z_h + 0.12)
            nx, ny = math.cos(ang + 0.5 * d_th) * width, math.sin(ang + 0.5 * d_th) * width
            quad = [
                (p0[0] - nx, p0[1] - ny, p0[2]),
                (p0[0] + nx, p0[1] + ny, p0[2]),
                (p1[0] + nx * 0.35, p1[1] + ny * 0.35, p1[2]),
                (p1[0] - nx * 0.35, p1[1] - ny * 0.35, p1[2]),
            ]
        elif str(shot_id) == "05-04a":
            # Vertical/radial periphery ascent ribbons framing the overhead twin hollows
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(2.4, 5.2))
            z0 = float(rng.uniform(1.2, 6.2))
            z_len = float(rng.uniform(1.2, 2.8))
            width = float(rng.uniform(0.06, 0.16))
            cx = -0.45 + rad * math.cos(ang)
            cy = rad * math.sin(ang)
            tx, ty = -math.sin(ang) * width, math.cos(ang) * width
            quad = [
                (cx - tx, cy - ty, z0),
                (cx + tx, cy + ty, z0),
                (cx + tx * 0.30, cy + ty * 0.30, z0 + z_len),
                (cx - tx * 0.30, cy - ty * 0.30, z0 + z_len),
            ]
        else:
            # 05-01b: low-slung horizontal lateral skim ribbons aligned with meadow flight vector
            x0 = float(rng.uniform(-42.0, -8.0))
            y0 = float(rng.uniform(-14.0, -2.5))
            gz = float(tm.terrain_height(x0, y0))
            z0 = gz + float(rng.uniform(0.28, 1.35))
            span = float(rng.uniform(2.6, 6.2))
            width = float(rng.uniform(0.05, 0.14))
            quad = [
                (x0, y0, z0 - width),
                (x0, y0, z0 + width),
                (x0 + span, y0 + 0.20 * span, z0 + width * 0.25),
                (x0 + span, y0 + 0.20 * span, z0 - width * 0.25),
            ]
        verts.extend(quad)
        faces.append((v_offset, v_offset + 1, v_offset + 2, v_offset + 3))
        v_offset += 4

    mesh = bpy.data.meshes.new(f"Sakuga_SpeedRibbons_{shot_id}_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(f"Sakuga_SpeedRibbons_{shot_id}", mesh)
    obj.pass_index = 6
    bpy.context.collection.objects.link(obj)

    mat = bpy.data.materials.new("Mat_Sakuga_SpeedRibbon_Impasto")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = _srgb_to_lin(pigs["ribbon_sun_cream"])
    emit.inputs["Strength"].default_value = 1.05
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Facing"], mix_s.inputs["Fac"])
    nt.links.new(emit.outputs["Emission"], mix_s.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    obj.data.materials.append(mat)

    return {
        "shot_id": str(shot_id),
        "ribbons": obj,
        "material": mat,
        "num_ribbons": len(faces),
        "pigments": pigs,
    }


def _make_simple_gouache_grass_mat(mat_name, col_lit_srgb, col_dark_srgb):
    """Helper creating a palette-safe Cycles gouache grass material with backlit golden-ochre rim."""
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.28
    emit_lit = nt.nodes.new("ShaderNodeEmission")
    emit_lit.inputs["Color"].default_value = _srgb_to_lin(col_lit_srgb)
    emit_lit.inputs["Strength"].default_value = 1.0
    emit_dk = nt.nodes.new("ShaderNodeEmission")
    emit_dk.inputs["Color"].default_value = _srgb_to_lin(col_dark_srgb)
    emit_dk.inputs["Strength"].default_value = 0.95
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Facing"], mix_s.inputs["Fac"])
    nt.links.new(emit_dk.outputs["Emission"], mix_s.inputs[1])
    nt.links.new(emit_lit.outputs["Emission"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_05_03a_foreground_overlap_grass(sky, center=(0.0, 0.0), n_blades=36, frame_idx=132, seed=21030):
    """Round 2 (Sakuga R2): Build per-shot `05-03a` foreground-overlap curved grass clump layer
    anchored strictly on the shared macro terrain (`terrain_math.terrain_height`).
    """
    spec = tm.compute_05_03a_foreground_overlap_grass(
        center=center, n_blades=n_blades, frame_idx=frame_idx, seed=seed,
    )
    mesh = bpy.data.meshes.new("Grass_05_03a_FGOverlap_Mesh")
    mesh.from_pydata([tuple(v) for v in spec["verts"]], [], spec["faces"])
    mesh.update()
    obj = bpy.data.objects.new("Grass_05_03a_FGOverlap", mesh)
    obj.pass_index = 2
    bpy.context.collection.objects.link(obj)
    mat = _make_simple_gouache_grass_mat(
        "Mat_05_03a_FGOverlap_Gouache",
        spec["pigments"]["sunlit_golden_ochre"],
        spec["pigments"]["olive_moss_underside"],
    )
    obj.data.materials.append(mat)
    return {
        "shot_id": "05-03a",
        "object": obj,
        "material": mat,
        "num_blades": spec["num_blades"],
        "hold_step": spec["hold_step"],
        "dress_hem_and_hair_edge_nestling": bool(spec.get("dress_hem_and_hair_edge_nestling", False)),
        "wildflower_hem_nestling_count": int(spec.get("wildflower_hem_nestling_count", 0)),
        "pigments": spec["pigments"],
        "pigments_rgba": spec.get("pigments_rgba", {}),
    }


def build_05_03a_botanical_cantilever_grass(
    sky,
    center=(0.0, 0.0),
    n_blades=72,
    frame_idx=132,
    seed=23030,
    n_keyframe_steps=12,
):
    """Round 23: Dedicated per-shot 3D curved botanical grass ribbon builder for Shot `05-03a`.

    Builds multi-segment arched ribbon meshes with natural gravity droop curvature, longitudinal
    mid-rib V-crease, tapered pointed tip vertices, and 3-tier per-clump height/lean variation
    strictly anchored on `terrain_math.terrain_height`, using 4-tuple RGBA gouache materials and
    on-2s (`12fps`) cantilever wind-physics displacement keyframes matching the 2D solver.
    """
    spec = tm.compute_05_03a_botanical_grass_mesh(
        center=center, n_blades=n_blades, frame_idx=frame_idx, seed=seed,
    )
    mesh = bpy.data.meshes.new("Grass_05_03a_BotanicalCantilever_Mesh")
    mesh.from_pydata([tuple(v) for v in spec["verts"]], [], spec["faces"])
    mesh.update()
    obj = bpy.data.objects.new("Grass_05_03a_BotanicalCantilever", mesh)
    obj.pass_index = 2
    bpy.context.collection.objects.link(obj)
    mat = _make_simple_gouache_grass_mat(
        "Mat_05_03a_BotanicalCantilever_Gouache",
        spec["pigments"]["sunlit_yellow_olive"],
        spec["pigments"]["deep_moss_underside"],
    )
    obj.data.materials.append(mat)

    # Precompute on-2s cantilever vertex-displacement keyframes matching 2D 05-03a wind physics
    keyframe_poses = []
    n_steps = max(2, int(n_keyframe_steps))
    for step_i in range(n_steps):
        f_kf = 132 + step_i * 2
        sp_kf = tm.compute_05_03a_botanical_grass_mesh(
            center=center, n_blades=n_blades, frame_idx=f_kf, seed=seed,
        )
        keyframe_poses.append({
            "frame_24": f_kf,
            "hold_step": sp_kf["hold_step"],
            "verts": sp_kf["verts"],
        })

    return {
        "shot_id": "05-03a",
        "object": obj,
        "material": mat,
        "num_blades": spec["num_blades"],
        "tier_counts": spec["tier_counts"],
        "hero_reed_count": spec.get("hero_reed_count", 0),
        "branching_reed_stalk_count": spec.get("branching_reed_stalk_count", 0),
        "branching_side_leaf_count": spec.get("branching_side_leaf_count", 0),
        "right_bank_sunlit_count": spec.get("right_bank_sunlit_count", 0),
        "hero_lean_angles_deg": spec.get("hero_lean_angles_deg", []),
        "hero_droop_angles_deg": spec.get("hero_droop_angles_deg", []),
        "fg_mean_width": spec.get("fg_mean_width", 0.0),
        "hold_step": spec["hold_step"],
        "root_z": spec["root_z"],
        "terrain_z": spec["terrain_z"],
        "keyframe_poses": keyframe_poses,
        "pigments": spec["pigments"],
    }


def build_05_03b_hat_rim_grass_tufts(sky, center_xy=(-0.62, 0.16), n_tufts=24, frame_idx=156, seed=21035):
    """Round 2 + Round 8 + Round 18: Build per-shot `05-03b` natural, varied-length curved meadow grass blades
    rising organically from the surrounding meadow IN FRONT OF the lower straw hat brim edge,
    anchored strictly on the shared macro terrain (`terrain_math.terrain_height`), coupled to
    `terrain_math.eval_meadow_wind_wave_field`, and strictly on-2s (12fps) locked.
    """
    hold_step = int(frame_idx) // 2
    rng = np.random.default_rng((int(seed) + 53) & 0xFFFFFFFF)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r_brim = 0.24
    # Round 35 + Round 58: Balanced warm sunlit olive-ochre & mossy-sage meadow tapestry + warmer honey-gold crown glow
    pigs = {
        "tuft_olive_gold": np.array([0.728, 0.718, 0.302], dtype=np.float32),       # #BAB74D balanced warm olive-ochre
        "tuft_chartreuse_hi": np.array([0.804, 0.768, 0.328], dtype=np.float32),    # #CDC454 softened warm sunlit olive-ochre
        "tuft_deep_moss": np.array([0.292, 0.348, 0.148], dtype=np.float32),        # #4A5926 balanced mossy-sage shadow
        "tuft_moss_umber": np.array([0.228, 0.278, 0.118], dtype=np.float32),       # #3A471E grounded earthy moss
        "hat_crown_cream_ochre": np.array([0.958, 0.908, 0.612], dtype=np.float32), # warm sunlit cream-honey crown highlight
        "hat_crown_honey_glow": np.array([0.954, 0.836, 0.418], dtype=np.float32),  # Round 58 subtle warmer honey-gold crown glow
    }
    pigs_rgba = {
        "tuft_olive_gold": (0.728, 0.718, 0.302, 1.0),
        "tuft_chartreuse_hi": (0.804, 0.768, 0.328, 1.0),
        "tuft_deep_moss": (0.292, 0.348, 0.148, 1.0),
        "tuft_moss_umber": (0.228, 0.278, 0.118, 1.0),
        "hat_crown_cream_ochre": (0.958, 0.908, 0.612, 1.0),
        "hat_crown_honey_glow": (0.954, 0.836, 0.418, 1.0),
    }

    verts = []
    faces = []
    root_zs = []
    terrain_zs = []
    blade_lengths = []
    wave_crests = []
    v_off = 0
    n_blades = max(8, int(n_tufts))
    t_wind = float(hold_step) / 12.0
    for ti in range(n_blades):
        # Root organically in the surrounding meadow OUTSIDE the lower/side brim edge (rad 1.04..1.32)
        ang = math.radians(-165.0 + (330.0 * float(ti) / float(max(n_blades - 1, 1)))) + float(rng.uniform(-0.10, 0.10))
        rad = r_brim * float(rng.uniform(1.04, 1.32))
        bx = cx + math.cos(ang) * rad
        by = cy + math.sin(ang) * rad
        gz = float(tm.terrain_height(bx, by))
        bz = gz - 0.010
        root_zs.append(bz)
        terrain_zs.append(gz)

        # Varied-length curved meadow blades (short sprigs, medium arches, taller sunlit hero blades)
        tier = ti % 3
        t_len = float(rng.uniform(0.20, 0.34)) if tier == 0 else (float(rng.uniform(0.13, 0.22)) if tier == 1 else float(rng.uniform(0.08, 0.14)))
        blade_lengths.append(t_len)
        t_wid = float(rng.uniform(0.014, 0.028))
        wc_b, lean_b, sdx_b, sdy_b = tm.eval_meadow_wind_wave_field(bx, by, frame_idx)
        wave_crests.append(wc_b)
        # Arch organically inward/windward in front of the brim coupled to the passing travelling wave
        ux, uy = math.cos(ang + math.pi * 0.82 + lean_b), math.sin(ang + math.pi * 0.82 + lean_b)
        arch_z = float(rng.uniform(0.12, 0.24)) * (t_len / 0.22)
        n_segs = 4
        for seg in range(n_segs + 1):
            t = seg / float(n_segs)
            w_t = t_wid * ((1.0 - t) ** 0.85 + 0.06)
            curve_t = t * t * 0.28
            lx = bx + ux * t_len * (t + curve_t) + sdx_b * 0.28 * (t * t)
            ly = by + uy * t_len * (t + curve_t) + sdy_b * 0.28 * (t * t)
            lz = bz + arch_z * math.sin(t * math.pi * 0.62) + 0.03 * t
            px_o = -uy * w_t * 0.5
            py_o = ux * w_t * 0.5
            verts.append((lx - px_o, ly - py_o, lz))
            verts.append((lx + px_o, ly + py_o, lz))
        for seg in range(n_segs):
            r0 = v_off + seg * 2
            r1 = r0 + 2
            faces.append((r0, r0 + 1, r1 + 1, r1))
        v_off += (n_segs + 1) * 2

    # Round 9 + Round 18: Mirror sinuous on-2s ribbon-tail breeze curve coupled to the shared travelling wind wave
    ribbon_tail_curve = []
    for ri in range(6):
        u_r = float(ri) / 5.0
        rx_p = cx + 0.18 + u_r * 0.42
        wc_r, lean_r, sdx_r, sdy_r = tm.eval_meadow_wind_wave_field(rx_p, cy, frame_idx)
        ry_p = cy + 0.048 * (u_r ** 1.15) * math.sin(lean_r * 2.6 - u_r * 2.4 + 0.35) + sdy_r * 0.18 * u_r
        rz_p = float(tm.terrain_height(rx_p, ry_p)) + 0.08 + 0.025 * u_r * (wc_r - 0.5)
        ribbon_tail_curve.append((rx_p + sdx_r * 0.10 * u_r, ry_p, rz_p))

    mesh = bpy.data.meshes.new("Grass_05_03b_HatRimTufts_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Grass_05_03b_HatRimTufts", mesh)
    obj.pass_index = 2
    bpy.context.collection.objects.link(obj)
    mat = _make_simple_gouache_grass_mat(
        "Mat_05_03b_HatRimTufts_Gouache",
        pigs["tuft_olive_gold"],
        pigs["tuft_deep_moss"],
    )
    obj.data.materials.append(mat)
    return {
        "shot_id": "05-03b",
        "object": obj,
        "material": mat,
        "num_tufts": len(root_zs),
        "hold_step": hold_step,
        "breeze_phase": round(t_wind, 4),
        "wave_crests": np.asarray(wave_crests, dtype=np.float32),
        "ribbon_tail_curve": np.asarray(ribbon_tail_curve, dtype=np.float32),
        "blade_lengths": np.asarray(blade_lengths, dtype=np.float32),
        "root_z": np.asarray(root_zs, dtype=np.float32),
        "terrain_z": np.asarray(terrain_zs, dtype=np.float32),
        "chunky_slab_contrast": True,
        "hat_shadow_tapered_tufts": True,
        "lower_right_corner_tufts": True,
        "balanced_warm_olive_ochre_meadow": True,
        "warmer_honey_gold_crown_glow": True,
        "pigments": pigs,
        "pigments_rgba": pigs_rgba,
    }


def build_05_04a_tufted_hollow_grass(sky, center_xy=(-0.90, 0.0), n_tufts=44, frame_idx=180, seed=21040):
    """Round 2 + Round 18: Build per-shot `05-04a` tufted dark-olive shadow hollow grass perimeter
    anchored strictly on the shared macro terrain (`terrain_math.terrain_height`) and coupled to
    `terrain_math.eval_meadow_wind_wave_field`.
    """
    spec = tm.compute_05_04a_tufted_hollow_grass(
        center_xy=center_xy, n_tufts=n_tufts, frame_idx=frame_idx, seed=seed,
    )
    mesh = bpy.data.meshes.new("Grass_05_04a_TuftedHollow_Mesh")
    mesh.from_pydata([tuple(v) for v in spec["verts"]], [], spec["faces"])
    mesh.update()
    obj = bpy.data.objects.new("Grass_05_04a_TuftedHollow", mesh)
    obj.pass_index = 2
    bpy.context.collection.objects.link(obj)
    mat = _make_simple_gouache_grass_mat(
        "Mat_05_04a_TuftedHollow_Gouache",
        spec["pigments"]["tuft_sunlit_tip"],
        spec["pigments"]["hollow_dark_olive"],
    )
    obj.data.materials.append(mat)
    return {
        "shot_id": "05-04a",
        "object": obj,
        "material": mat,
        "num_tufts": spec["num_tufts"],
        "hold_step": spec["hold_step"],
        "wave_crests": spec["wave_crests"],
        "pigments": spec["pigments"],
    }


def build_05_05b_nocturnal_circular_sky_backdrop(sky, center=(0.0, 0.60, 1.45), frame_idx=244, seed=21055):
    """Round 3 (Sakuga R3): Build 3D nocturnal Prussian-navy circular-arc sky backdrop cards
    framing the radial slate-indigo halo around the `05-05b` macro white petal (on-2s locked).
    """
    spec = tm.compute_05_05b_circular_sky_and_petal_params(
        center=center, frame_idx=frame_idx, seed=seed,
    )
    verts = []
    faces = []
    v_off = 0
    for card in spec["arc_cards"]:
        px, py, pz = card["pos"]
        ang = card["tangent_rad"]
        hl = 0.24
        hw = 0.075
        dx, dz = math.cos(ang) * hl, math.sin(ang) * hl
        nx, nz = -math.sin(ang) * hw, math.cos(ang) * hw
        verts.extend([
            (px - dx - nx, py, pz - dz - nz),
            (px + dx - nx, py, pz + dz - nz),
            (px + dx + nx, py, pz + dz + nz),
            (px - dx + nx, py, pz - dz + nz),
        ])
        faces.append((v_off, v_off + 1, v_off + 2, v_off + 3))
        v_off += 4

    mesh = bpy.data.meshes.new("SkyBackdrop_05_05b_CircularArcs_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("SkyBackdrop_05_05b_CircularArcs", mesh)
    bpy.context.collection.objects.link(obj)
    mat = _make_simple_gouache_grass_mat(
        "Mat_05_05b_CircularPrussianSky",
        spec["pigments"]["slate_indigo_halo"],
        spec["pigments"]["prussian_deep"],
    )
    obj.data.materials.append(mat)
    return {
        "shot_id": "05-05b",
        "object": obj,
        "material": mat,
        "num_arc_cards": len(spec["arc_cards"]),
        "hold_step": spec["hold_step"],
        "rib_curves": spec["rib_curves"],
        "seamless_vortex_mode": bool(spec.get("seamless_vortex_mode", True)),
        "petal_tilt_deg": float(spec.get("petal_tilt_deg", 20.0)),
        "pigments": spec["pigments"],
    }


def build_05_01a_05_02_curved_framing_grass(sky, shot_id="05-01a", n_blades=36, frame_idx=0, seed=21012):
    """Round 3 (Sakuga R3): Build shared-terrain curved framing grass blades for `05-01a` / `05-02`
    with warm golden-ochre sunlit rims and deep olive-moss undersides.
    """
    spec = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(
        shot_id=shot_id, n_blades=n_blades, frame_idx=frame_idx, seed=seed,
    )
    safe_id = str(shot_id).replace("-", "_")
    mesh = bpy.data.meshes.new(f"Grass_{safe_id}_CurvedFraming_Mesh")
    mesh.from_pydata([tuple(v) for v in spec["verts"]], [], spec["faces"])
    mesh.update()
    obj = bpy.data.objects.new(f"Grass_{safe_id}_CurvedFraming", mesh)
    obj.pass_index = 2
    bpy.context.collection.objects.link(obj)
    mat = _make_simple_gouache_grass_mat(
        f"Mat_{safe_id}_CurvedFraming_Gouache",
        spec["pigments"]["sunlit_golden_ochre"],
        spec["pigments"]["olive_moss_underside"],
    )
    obj.data.materials.append(mat)
    return {
        "shot_id": spec["shot_id"],
        "object": obj,
        "material": mat,
        "num_blades": spec["num_blades"],
        "hold_step": spec["hold_step"],
        "sky_circular_arc_count": spec["sky_circular_arc_count"],
        "sweeping_sky_arc_contrast": bool(spec.get("sweeping_sky_arc_contrast", False)),
        "companion_cumulus_wisp_count": int(spec.get("companion_cumulus_wisp_count", 0)),
        "cumulus_edge_mode": spec["cumulus_edge_mode"],
        "cumulus_lobe_style": spec["cumulus_lobe_style"],
        "flank_reach_frac": spec["flank_reach_frac"],
        "iconic_sky_bowl_framing": bool(spec.get("iconic_sky_bowl_framing", False)),
        "upper_left_cumulus_tower_bounds": spec.get("upper_left_cumulus_tower_bounds"),
        "lower_right_companion_bank_bounds": spec.get("lower_right_companion_bank_bounds"),
        "tall_sweeping_bilateral_flank_grass": bool(spec.get("tall_sweeping_bilateral_flank_grass", False)),
        "tall_corner_arching_flank_grass": bool(spec.get("tall_corner_arching_flank_grass", False)),
        "corner_flank_y_range": spec.get("corner_flank_y_range"),
        "faceted_multi_puff_cumulus_column": bool(spec.get("faceted_multi_puff_cumulus_column", False)),
        "floating_companion_puff_cluster": bool(spec.get("floating_companion_puff_cluster", False)),
        "atmospheric_muted_cerulean_sky_arcs": bool(spec.get("atmospheric_muted_cerulean_sky_arcs", False)),
        "muted_dusty_greenish_cerulean_sky_bowl": bool(spec.get("muted_dusty_greenish_cerulean_sky_bowl", False)),
        "broken_angular_vertical_arcing_cumulus_column": bool(spec.get("broken_angular_vertical_arcing_cumulus_column", False)),
        "tapered_pointed_tips": spec["tapered_pointed_tips"],
        "corner_fan_mode": "bilateral_arched" if spec["shot_id"] == "05-01a" else "ring_vortex",
        "pigments": spec["pigments"],
        "pigments_rgba": spec["pigments_rgba"],
    }


def main():
    t0 = time.time()
    clear_scene()
    add_orientation_marker()

    terrain_obj = build_terrain_mesh()
    trunk_obj, can_obj = build_lone_tree()
    sea_obj = build_sea_line()

    # Apply stepped 3-tier + synced cloud shadow + soft horizon materials (Sky 1, frame 0 default)
    sky1 = pal.get_sky(1)
    mat_terrain = make_3tier_material(
        "Mat_Terrain_3Tier",
        pal.GRASS_BRIGHT, pal.GRASS_MID, pal.GRASS_DARK * 0.84 + pal.MOON_BLUE * 0.16,
        sky1["horizon"], sky1["sun_dir"],
        fog_start=55.0, fog_far=2200.0, max_fog=0.985,
        enable_cloud_shadows=True, frame_idx=0,
        t_mid=0.558, t_bright=0.602,
        normal_perturb_strength=0.14, normal_noise_scale=2.4,
        warm_sun_tint=0.14, cool_shadow_tint=0.18, shadow_mode="olive",
    )
    mat_trunk = make_flat_material("Mat_Tree_Trunk", pal.TREE_TRUNK, sky1["horizon"], fog_far=1400.0, max_fog=0.72)
    mat_canopy = make_3tier_material(
        "Mat_Tree_Canopy_3Tier",
        pal.CANOPY_BRIGHT, pal.CANOPY_MID, pal.CANOPY_DARK,
        sky1["horizon"], sky1["sun_dir"],
        fog_start=60.0, fog_far=1400.0, max_fog=0.72,
        enable_cloud_shadows=False, t_mid=-0.10, t_bright=0.28,
        normal_perturb_strength=0.22, normal_noise_scale=1.8,
        warm_sun_tint=0.15, cool_shadow_tint=0.20, shadow_mode="indigo",
        foliage_silhouette_breakup=0.38,
    )
    mat_sea = make_flat_material("Mat_Western_SeaLine", sky1["sea_line"], None)

    terrain_obj.data.materials.append(mat_terrain)
    trunk_obj.data.materials.append(mat_trunk)
    can_obj.data.materials.append(mat_canopy)
    sea_obj.data.materials.append(mat_sea)

    # Sculpted 3D painterly props (straw hat, pleated linen skirt, foreground grass tufts)
    props = build_sculpted_meadow_props(sky1)
    props["Meadow_ForegroundTufts"].data.materials.append(mat_terrain)
    build_shadow_hollow_wisp_cards(sky1)
    build_macro_petal_prop(sky1)
    build_rolling_sky_cumulus_banks(sky1)
    build_horizon_cumulus_banks(sky1, blocky_puff_mode=True)
    build_hill_crest_morning_haze(sky1)
    build_backlit_cloud_plume_prop(sky1)
    build_white_night_particles_and_veils(pal.get_sky(5))
    build_twilight_backlit_grass_and_petals(pal.get_sky(3))
    build_05_01_grass_wave_clumps(sky1)

    # Restore online-sourced CC0 grey-blockout characters (user instruction 2026-11-26: '临时恢复人物灰模，但是不要自己建，建议网上找')
    from blockout_characters import build_all_blockout_characters
    build_all_blockout_characters()
    setup_world_sky(1)
    cam_obj = build_animated_camera()

    blend_path = os.path.join(ROOT, "blender_stage", "world.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"Saved {blend_path}")

    if "--skip-checks" not in sys.argv:
        render_stage1_checks(cam_obj)
    generate_world_anchors()

    print(f"Stage 1 world rebuild completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    if "--anchors-only" in sys.argv:
        generate_world_anchors()
    else:
        main()

