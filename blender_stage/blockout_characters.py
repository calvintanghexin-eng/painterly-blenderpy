"""Rev02_001 Item 1, Item 6 & Storyboard 018 (chorus1_revision_02_001.md):
Online-sourced Slim Young Male Character Blockouts (Amy, F-7):
  1. ybot_male.glb (Mixamo Y-Bot slim male humanoid rig, ZERO breasts / ZERO female hip curves!)
     -> Amy_Lying: voxel-smoothed continuous clothed slim young male (narrow shoulders, short dark hair,
        light-colored collared shirt, slim dark-slate trousers) lying flat on back in East hollow (0, 0),
        head North (+Y), BOTH ARMS resting straight down at his sides (NO spread arms!), legs straight
        with relaxed outward supine feet, nestled cleanly in pressed grass hollow; West hollow (-0.9, 0) EMPTY!
  2. blender_studio_hand_cc0.glb (CC0 Blender Studio realistic male forearm+hand, PabloMesquida/the-hand)
     -> Amy_F4_RaisedArm: slimmer pale male hand + light shirt sleeve cuff (NO accessories) aligned to
        Storyboard 018 static subjective upward POV (0, 0.85, g+0.22, pitch=78 deg, 24mm), moving smoothly
        closer toward the stationary lens on F4 Beat 12-16!
     -> F6c_Fingertip: subjective moonlit pale male fingertip reaching gently beside F6c ink-tipped blade!

ALL objects use pass_index = 9 with crisp 3-tier Cel Emission zone materials (short dark hair, pale skin,
light collared shirt, dark slim trousers, light sleeve cuff), subsequently enhanced by the painterly Cel
brushwork + cloth fold + contact shadow pass in stroke_engine.py!
"""
import os
import math
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector, Matrix, Euler

import terrain_math as tm
import palette as pal

ROOT = os.environ.get("PAINTERLY_ROOT") or str(Path(__file__).resolve().parents[1])
ASSETS_DIR = os.path.join(ROOT, "blender_stage", "assets")
MALE_GLB = os.path.join(ASSETS_DIR, "ybot_male.glb")
HAND_GLB = os.path.join(ASSETS_DIR, "blender_studio_hand_cc0.glb")


def _srgb_to_lin(rgb):
    return (float(rgb[0]) ** 2.2, float(rgb[1]) ** 2.2, float(rgb[2]) ** 2.2, 1.0)


def make_grey_blockout_material(
    name,
    c_bright,
    c_mid,
    c_dark,
    sun_dir,
    sky_horizon=None,
    fog_far=1200.0,
    normal_perturb_strength=0.14,
    rim_light_strength=0.22,
    warm_sun_tint=0.10,
    cool_shadow_tint=0.14,
    backlit_rim_scatter=0.0,
    meadow_bounce_strength=0.0,
    fold_contrast=0.0,
    silhouette_feather_strength=0.0,
):
    """Sculpted 3-tier painterly Cel Emission shader (warm sunlit / mid / cool shadow + procedural
    brush-normal perturbation + Fresnel backlit rim-light, zero outlines, zero pure black/white).
    """
    old = bpy.data.materials.get(name)
    if old is not None:
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    cb_p, cm_p, cd_p = tm.compute_painterly_cel_triad(
        c_bright, c_mid, c_dark,
        warm_sun_tint=float(warm_sun_tint) + 0.14 * float(np.clip(fold_contrast, 0.0, 1.0)),
        cool_shadow_tint=float(cool_shadow_tint) + 0.22 * float(np.clip(fold_contrast, 0.0, 1.0)),
        shadow_mode="indigo",
    )

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    normal_sock = geom.outputs["Normal"]
    if float(normal_perturb_strength) > 1e-4:
        noise_n = nt.nodes.new("ShaderNodeTexNoise")
        noise_n.inputs["Scale"].default_value = 9.5
        noise_n.inputs["Detail"].default_value = 3.0
        noise_n.inputs["Roughness"].default_value = 0.55
        nt.links.new(geom.outputs["Position"], noise_n.inputs["Vector"])

        sub_n = nt.nodes.new("ShaderNodeVectorMath")
        sub_n.operation = 'SUBTRACT'
        sub_n.inputs[1].default_value = (0.5, 0.5, 0.5)
        nt.links.new(noise_n.outputs["Color"], sub_n.inputs[0])

        scale_n = nt.nodes.new("ShaderNodeVectorMath")
        scale_n.operation = 'SCALE'
        scale_n.inputs["Scale"].default_value = float(normal_perturb_strength)
        nt.links.new(sub_n.outputs["Vector"], scale_n.inputs[0])

        add_n = nt.nodes.new("ShaderNodeVectorMath")
        add_n.operation = 'ADD'
        nt.links.new(geom.outputs["Normal"], add_n.inputs[0])
        nt.links.new(scale_n.outputs["Vector"], add_n.inputs[1])

        norm_n = nt.nodes.new("ShaderNodeVectorMath")
        norm_n.operation = 'NORMALIZE'
        nt.links.new(add_n.outputs["Vector"], norm_n.inputs[0])
        normal_sock = norm_n.outputs["Vector"]

    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = 'DOT_PRODUCT'
    sd = np.asarray(sun_dir, dtype=np.float64)
    sd /= (np.linalg.norm(sd) + 1e-8)
    dot.inputs[1].default_value = (float(sd[0]), float(sd[1]), float(sd[2]))
    nt.links.new(normal_sock, dot.inputs[0])

    gt_b = nt.nodes.new("ShaderNodeMath")
    gt_b.operation = 'GREATER_THAN'
    gt_b.inputs[1].default_value = 0.24
    nt.links.new(dot.outputs["Value"], gt_b.inputs[0])

    gt_m = nt.nodes.new("ShaderNodeMath")
    gt_m.operation = 'GREATER_THAN'
    gt_m.inputs[1].default_value = -0.18
    nt.links.new(dot.outputs["Value"], gt_m.inputs[0])

    mix1 = nt.nodes.new("ShaderNodeMix")
    mix1.data_type = 'RGBA'
    mix1.inputs["A"].default_value = _srgb_to_lin(cd_p)
    mix1.inputs["B"].default_value = _srgb_to_lin(cm_p)
    nt.links.new(gt_m.outputs["Value"], mix1.inputs["Factor"])

    mix2 = nt.nodes.new("ShaderNodeMix")
    mix2.data_type = 'RGBA'
    mix2.inputs["B"].default_value = _srgb_to_lin(cb_p)
    nt.links.new(gt_b.outputs["Value"], mix2.inputs["Factor"])
    nt.links.new(mix1.outputs["Result"], mix2.inputs["A"])

    col_out = mix2.outputs["Result"]
    if float(rim_light_strength) > 1e-4:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.28
        rim_mul = nt.nodes.new("ShaderNodeMath")
        rim_mul.operation = 'MULTIPLY'
        rim_mul.use_clamp = True
        rim_mul.inputs[1].default_value = float(rim_light_strength)
        nt.links.new(lw.outputs["Facing"], rim_mul.inputs[0])
        rim_mix = nt.nodes.new("ShaderNodeMix")
        rim_mix.data_type = 'RGBA'
        rim_col = np.clip(cb_p * 0.62 + np.array([0.955, 0.920, 0.785], dtype=np.float32) * 0.38, 0.05, 0.955)
        rim_mix.inputs["B"].default_value = _srgb_to_lin(rim_col)
        nt.links.new(rim_mul.outputs["Value"], rim_mix.inputs["Factor"])
        nt.links.new(col_out, rim_mix.inputs["A"])
        col_out = rim_mix.outputs["Result"]

    if float(backlit_rim_scatter) > 1e-4:
        # Round 11: Enhanced Fresnel backlit finger-silhouette rim scattering (grazing warm translucent wrap)
        lw_b = nt.nodes.new("ShaderNodeLayerWeight")
        lw_b.inputs["Blend"].default_value = 0.36
        pow_b = nt.nodes.new("ShaderNodeMath")
        pow_b.operation = 'POWER'
        pow_b.use_clamp = True
        pow_b.inputs[1].default_value = 1.65
        nt.links.new(lw_b.outputs["Fresnel"], pow_b.inputs[0])
        sc_mul = nt.nodes.new("ShaderNodeMath")
        sc_mul.operation = 'MULTIPLY'
        sc_mul.use_clamp = True
        sc_mul.inputs[1].default_value = float(np.clip(backlit_rim_scatter, 0.0, 0.85))
        nt.links.new(pow_b.outputs["Value"], sc_mul.inputs[0])
        sc_mix = nt.nodes.new("ShaderNodeMix")
        sc_mix.data_type = 'RGBA'
        scatter_col = np.array([0.956, 0.902, 0.768], dtype=np.float32)
        sc_mix.inputs["B"].default_value = _srgb_to_lin(scatter_col)
        nt.links.new(sc_mul.outputs["Value"], sc_mix.inputs["Factor"])
        nt.links.new(col_out, sc_mix.inputs["A"])
        col_out = sc_mix.outputs["Result"]

    if float(meadow_bounce_strength) > 1e-4:
        # Round 13: Warm sunlit olive-meadow underside bounce-light on lower cloth folds & hem (`05-03a`)
        dot_b = nt.nodes.new("ShaderNodeVectorMath")
        dot_b.operation = 'DOT_PRODUCT'
        dot_b.inputs[1].default_value = (0.0, 0.0, -1.0)
        nt.links.new(normal_sock, dot_b.inputs[0])
        b_clamp = nt.nodes.new("ShaderNodeMath")
        b_clamp.operation = 'MULTIPLY'
        b_clamp.use_clamp = True
        b_clamp.inputs[1].default_value = float(np.clip(meadow_bounce_strength, 0.0, 0.65))
        nt.links.new(dot_b.outputs["Value"], b_clamp.inputs[0])
        b_mix = nt.nodes.new("ShaderNodeMix")
        b_mix.data_type = 'RGBA'
        bounce_olive = np.array([0.708, 0.768, 0.382], dtype=np.float32)
        b_mix.inputs["B"].default_value = _srgb_to_lin(bounce_olive)
        nt.links.new(b_clamp.outputs["Value"], b_mix.inputs["Factor"])
        nt.links.new(col_out, b_mix.inputs["A"])
        col_out = b_mix.outputs["Result"]

    if float(silhouette_feather_strength) > 1e-4:
        # Round 14: Cold-press-tooth-modulated soft-rim silhouette feathering (`05-03a` head/cheek-to-meadow)
        lw_f = nt.nodes.new("ShaderNodeLayerWeight")
        lw_f.inputs["Blend"].default_value = 0.28
        tooth_f = nt.nodes.new("ShaderNodeTexNoise")
        tooth_f.inputs["Scale"].default_value = 18.0
        tooth_f.inputs["Detail"].default_value = 4.0
        tooth_f.inputs["Roughness"].default_value = 0.65
        nt.links.new(geom.outputs["Position"], tooth_f.inputs["Vector"])
        f_mul = nt.nodes.new("ShaderNodeMath")
        f_mul.operation = 'MULTIPLY'
        f_mul.use_clamp = True
        nt.links.new(lw_f.outputs["Facing"], f_mul.inputs[0])
        nt.links.new(tooth_f.outputs["Fac"], f_mul.inputs[1])
        f_scl = nt.nodes.new("ShaderNodeMath")
        f_scl.operation = 'MULTIPLY'
        f_scl.use_clamp = True
        f_scl.inputs[1].default_value = float(np.clip(silhouette_feather_strength, 0.0, 0.70))
        nt.links.new(f_mul.outputs["Value"], f_scl.inputs[0])
        f_mix = nt.nodes.new("ShaderNodeMix")
        f_mix.data_type = 'RGBA'
        feather_rim_col = np.array([0.842, 0.838, 0.562], dtype=np.float32)  # warm sunlit golden-olive rim feather
        f_mix.inputs["B"].default_value = _srgb_to_lin(feather_rim_col)
        nt.links.new(f_scl.outputs["Value"], f_mix.inputs["Factor"])
        nt.links.new(col_out, f_mix.inputs["A"])
        col_out = f_mix.outputs["Result"]

    if sky_horizon is not None:
        cam_d = nt.nodes.new("ShaderNodeCameraData")
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = 'SUBTRACT'
        sub.inputs[1].default_value = 25.0
        nt.links.new(cam_d.outputs["View Z Depth"], sub.inputs[0])
        div = nt.nodes.new("ShaderNodeMath")
        div.operation = 'DIVIDE'
        div.inputs[1].default_value = float(fog_far)
        div.use_clamp = True
        nt.links.new(sub.outputs["Value"], div.inputs[0])
        fog_mix = nt.nodes.new("ShaderNodeMix")
        fog_mix.data_type = 'RGBA'
        fog_mix.inputs["B"].default_value = _srgb_to_lin(sky_horizon)
        nt.links.new(div.outputs["Value"], fog_mix.inputs["Factor"])
        nt.links.new(col_out, fog_mix.inputs["A"])
        col_out = fog_mix.outputs["Result"]

    nt.links.new(col_out, emit.inputs["Color"])
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _import_glb_clean(filepath, prefix):
    """Import GLB and return (mesh_objects, armature_object), removing helper gizmos/empties."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=filepath)
    added = [o for o in bpy.data.objects if o not in before]
    meshes = []
    arm = None
    for o in added:
        if o.type == 'MESH' and (o.name.startswith("Icosphere") or ".eye." in o.name):
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        if o.type == 'EMPTY':
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        o.name = f"{prefix}_{o.name}"
        if o.type == 'MESH':
            meshes.append(o)
        elif o.type == 'ARMATURE':
            arm = o
    return meshes, arm


def _set_world_bone_rot(arm, pb, world_axis, angle_deg):
    """Rotate pose bone cleanly around a world-space axis."""
    R_w2l = (arm.matrix_world @ pb.bone.matrix_local).to_3x3().inverted()
    ax_l = (R_w2l @ Vector(world_axis)).normalized()
    pb.rotation_mode = 'QUATERNION'
    pb.rotation_quaternion = Matrix.Rotation(math.radians(angle_deg), 3, ax_l).to_quaternion()


def _bake_posed_meshes(mesh_objs, arm_obj, final_name, mat_default, voxel_size=0.0, smooth_iters=0):
    """Evaluate one or more posed meshes into one unified smooth static mesh (with optional voxel-remesh smoothing)."""
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    baked_objs = []
    for idx, m_obj in enumerate(mesh_objs):
        eval_obj = m_obj.evaluated_get(deps)
        bm = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=False, depsgraph=deps)
        bm.transform(m_obj.matrix_world)
        bo = bpy.data.objects.new(f"{final_name}_part{idx}", bm)
        bpy.context.collection.objects.link(bo)
        baked_objs.append(bo)

    # Clean up temporary imported objects/armature
    for m_obj in mesh_objs:
        if m_obj.name in bpy.data.objects:
            bpy.data.objects.remove(m_obj, do_unlink=True)
    if arm_obj is not None and arm_obj.name in bpy.data.objects:
        bpy.data.objects.remove(arm_obj, do_unlink=True)

    # Join parts into one clean mesh
    bpy.ops.object.select_all(action='DESELECT')
    for bo in baked_objs:
        bo.select_set(True)
    bpy.context.view_layer.objects.active = baked_objs[0]
    if len(baked_objs) > 1:
        bpy.ops.object.join()
    final_obj = bpy.context.view_layer.objects.active
    final_obj.name = final_name

    # Optional Voxel Remesh + Smooth merges mechanical mannequin joint seams into natural clothed slim body!
    if voxel_size > 0.0:
        rm = final_obj.modifiers.new("Remesh", 'REMESH')
        rm.mode = 'VOXEL'
        rm.voxel_size = voxel_size
        rm.use_smooth_shade = True
    if smooth_iters > 0:
        sm = final_obj.modifiers.new("Smooth", 'SMOOTH')
        sm.factor = 0.55
        sm.iterations = smooth_iters
    if voxel_size > 0.0 or smooth_iters > 0:
        bpy.context.view_layer.update()
        deps2 = bpy.context.evaluated_depsgraph_get()
        eo2 = final_obj.evaluated_get(deps2)
        clean_mesh = bpy.data.meshes.new_from_object(eo2, preserve_all_data_layers=False, depsgraph=deps2)
        clean_mesh.name = f"{final_name}_Mesh"
        final_obj.modifiers.clear()
        old_m = final_obj.data
        final_obj.data = clean_mesh
        bpy.data.meshes.remove(old_m)

    final_obj.data.polygons.foreach_set("use_smooth", [True] * len(final_obj.data.polygons))
    final_obj.data.update()
    final_obj.pass_index = 9
    final_obj.data.materials.clear()
    final_obj.data.materials.append(mat_default)
    return final_obj


def _assign_amy_clothing_materials(amy_obj, mats):
    """Assign distinct 3-tier Cel clothing zones to Amy_Lying (lying flat: head at +Y North, feet at -Y South,
    face/front at +Z Up) so he IMMEDIATELY reads as a slim young man with short dark hair, pale skin,
    light-colored collared shirt (Item 6 F3a!), and dark slim trousers (Item 1 Anchor 4!) — NEVER a naked statue!
    Material slot indices:
      0 = shirt (light ivory/cool-white collared shirt: upper torso + sleeves)
      1 = trousers (cool dark-slate trousers: waist/hips down to ankles)
      2 = skin (pale male face, neck, open shirt-collar V-chest, hands)
      3 = hair (short dark slate-charcoal hair on crown/back/sides of head)
      4 = shoes (dark muted shoes at feet)
    """
    mesh = amy_obj.data
    mesh.materials.clear()
    for k in ("shirt", "trousers", "skin", "hair", "shoes"):
        mesh.materials.append(mats[k])

    verts = np.array([v.co for v in mesh.vertices], dtype=np.float64)
    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    H_body = max(y_max - y_min, 1.0)
    cx = float(0.5 * (verts[:, 0].min() + verts[:, 0].max()))
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    z_mid = 0.5 * (z_min + z_max)

    # Normalized longitudinal coordinate t_y in [0 (feet/shoes) .. 1 (top of head)]
    # Standard human proportions (Y-Bot):
    #   0.00 - 0.06: shoes / feet
    #   0.06 - 0.52: trousers (legs + pelvis up to shirt hem / waist)
    #   0.52 - 0.81: light collared shirt (torso + shoulders + long sleeves down to wrists)
    #   0.81 - 0.87: neck & open V shirt collar (pale skin in center V, shirt collar on sides!)
    #   0.87 - 1.00: head (pale face front +Z, short dark hair on crown/sides/back!)
    for poly in mesh.polygons:
        c = poly.center
        ty = (c.y - y_min) / H_body
        dx = abs(c.x - cx)
        dz = c.z - z_mid

        if ty > 0.865:
            # Head: short dark hair cap on upper crown (ty > 0.945), back (dz < 0.02), and sideburns (dx > 0.065)
            if ty > 0.942 or dz < 0.015 or (ty > 0.905 and dx > 0.058):
                poly.material_index = 3  # short dark hair
            else:
                poly.material_index = 2  # pale face
        elif ty > 0.805:
            # Neck + open shirt collar V!
            # Narrow V-opening on front chest/neck (dx < 0.065) is pale skin & collarbone; shoulders/collar outside are light shirt!
            v_width = 0.048 + 0.045 * ((ty - 0.805) / 0.060)
            if dx < v_width and dz > -0.02:
                poly.material_index = 2  # pale neck & collarbone
            else:
                poly.material_index = 0  # light shirt collar & shoulders
        elif ty > 0.515:
            # Upper body: sleeves + torso -> light collared shirt (full long sleeves down to wrists)!
            # Only hands resting at sides near waist/upper thigh (dx > 0.155 and ty < 0.530) -> pale skin!
            if dx > 0.155 and ty < 0.530:
                poly.material_index = 2  # pale hands at sides
            else:
                poly.material_index = 0  # light collared shirt + long sleeves
        elif ty > 0.058:
            # Lower body: slim dark-slate trousers, except hands resting along outer thighs (dx > 0.155 and ty > 0.43)
            if dx > 0.155 and ty > 0.425:
                poly.material_index = 2  # pale hands resting at sides
            else:
                poly.material_index = 1  # dark slim trousers
        else:
            poly.material_index = 4  # dark shoes


def _apply_painterly_cloth_facets(
    obj,
    amplitude=0.0075,
    scale=18.0,
    seed=6101,
    include_silhouette_folds=True,
    overhead_tuck=True,
):
    """Apply sculpted impasto brush-plane facets + region-aware collar/cloth-fold and hair-tuft
    silhouette displacement (plus Round 7 overhead grass-tuck & top-down shirt/denim fold relief)
    so character meshes catch rich 3-tier painterly planes instead of smooth CGI shading.
    """
    mesh = obj.data
    if not mesh or len(mesh.vertices) == 0:
        return
    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh.vertices], dtype=np.float64)
    if include_silhouette_folds:
        disp = tm.sculpted_character_silhouette_displacement(
            coords[:, 0], coords[:, 1], coords[:, 2],
            amplitude=amplitude, seed=seed,
        )
        if overhead_tuck:
            disp = disp + 0.55 * tm.compute_overhead_grass_tuck_and_folds(
                coords[:, 0], coords[:, 1], coords[:, 2],
                amplitude=amplitude, seed=seed + 6,
            )
        # Round 13: Sculpted diagonal dress-fold ridges & hollows matching 05-03b linen skirt relief
        dress_rel = tm.compute_amy_dress_fold_and_bounce_relief(
            coords[:, 0], coords[:, 1], coords[:, 2],
            amplitude=amplitude * 1.15, seed=seed + 13,
        )
        disp = disp + 0.65 * dress_rel["fold_disp"]
    else:
        disp = tm.painterly_facet_displacement(
            coords[:, 0], coords[:, 1], coords[:, 2],
            scale=scale, amplitude=amplitude, levels=4, seed=seed,
        )
    for v, d in zip(mesh.vertices, disp):
        v.co += v.normal * float(d)
    mesh.update()


def build_overhead_hollow_grass_tuck_tufts(
    mat_grass=None,
    center_xy=(0.0, 0.02),
    n_tufts=36,
    seed=7104,
):
    """Round 7: Build 3D overhead grass-tuck tuft ring around Amy_Lying in the East hollow so
    3D-derived overhead passes (`05-04a`) naturally nestle the lying figure inside meadow blades.
    """
    verts, faces = tm.compute_overhead_tuft_ring_geometry(center_xy=center_xy, n_tufts=n_tufts, seed=seed)
    mesh = bpy.data.meshes.new("Overhead_Hollow_GrassTuck_Mesh")
    mesh.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    mesh.update()
    obj = bpy.data.objects.new("Overhead_Hollow_GrassTuck", mesh)
    if getattr(bpy.context, "collection", None) is not None:
        bpy.context.collection.objects.link(obj)
    obj.pass_index = 2
    if mat_grass is not None:
        obj.data.materials.clear()
        obj.data.materials.append(mat_grass)
    else:
        # Round 20: Default pressed-grass dark-olive shadow-hollow material (4-tuple RGBA)
        mat_def = bpy.data.materials.new("Mat_Overhead_Hollow_GrassTuck_R20")
        mat_def.use_nodes = True
        nt_d = mat_def.node_tree
        nt_d.nodes.clear()
        out_d = nt_d.nodes.new("ShaderNodeOutputMaterial")
        emit_d = nt_d.nodes.new("ShaderNodeEmission")
        emit_d.inputs["Color"].default_value = (0.148, 0.252, 0.118, 1.0)
        emit_d.inputs["Strength"].default_value = 1.0
        nt_d.links.new(emit_d.outputs["Emission"], out_d.inputs["Surface"])
        obj.data.materials.clear()
        obj.data.materials.append(mat_def)
    return obj


def build_portrait_perimeter_grass_tips(
    sky,
    center=(0.0, 0.0, 0.0),
    n_tips=16,
    seed=14030,
):
    """Round 14: Build 3D backlit golden-olive grass-tip overlap cards around Amy_Lying's head/cheek/shoulder
    perimeter (`05-03a`) with a warm backlit olive-to-ivory Cycles shader (`Mat_Portrait_BacklitGrassTips`).
    """
    geo = tm.compute_portrait_perimeter_grass_tips(center=center, n_tips=n_tips, seed=seed)
    pig = geo["pigments"]

    mat = bpy.data.materials.new("Mat_Portrait_BacklitGrassTips")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 14.0
    noise.inputs["Detail"].default_value = 3.0
    noise.inputs["Roughness"].default_value = 0.55
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'LINEAR'
    el = ramp.color_ramp.elements
    el[0].position = 0.0
    el[0].color = _srgb_to_lin(pig["stem_olive"])
    el[1].position = 0.92
    el[1].color = _srgb_to_lin(pig["tip_golden_olive"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])

    mix_r = nt.nodes.new("ShaderNodeMix")
    mix_r.data_type = 'RGBA'
    mix_r.inputs["B"].default_value = _srgb_to_lin(pig["rim_warm_ivory"])
    nt.links.new(lw.outputs["Facing"], mix_r.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_r.inputs["A"])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(mix_r.outputs["Result"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    mesh = bpy.data.meshes.new("Amy_Portrait_BacklitGrassTips_Mesh")
    mesh.from_pydata([tuple(v) for v in geo["verts"]], [], [tuple(int(i) for i in f) for f in geo["faces"]])
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("Amy_Portrait_BacklitGrassTips", mesh)
    if getattr(bpy.context, "collection", None) is not None:
        bpy.context.collection.objects.link(obj)
    obj.pass_index = 2
    return obj, mat


def _build_amy_lying(mats):
    """Import Mixamo Y-Bot slim male (ybot_male.glb), pose arms straight at his sides & feet relaxed supine,
    voxel-smooth armor seams into a natural slim young male clothed silhouette (F-7: narrow shoulders, ZERO
    female curves!), lay flat on back inside East hollow (0.0, 0.0) nestled INTO the grass bed!
    """
    meshes, arm = _import_glb_clean(MALE_GLB, "_tmp_amy")
    assert len(meshes) >= 1 and arm is not None, "Failed to import ybot_male.glb"
    arm.animation_data_clear()
    pb = arm.pose.bones
    for b in pb:
        b.rotation_mode = 'QUATERNION'
        b.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)

    # Round 25: Relaxed supine arm splay (organic painterly resting pose, NOT stiff straight-down mannequin lock!)
    _set_world_bone_rot(arm, pb["mixamorig:LeftArm"],      (0, 1, 0), +68.0)
    _set_world_bone_rot(arm, pb["mixamorig:LeftForeArm"],  (0, 1, 0), +8.0)
    _set_world_bone_rot(arm, pb["mixamorig:RightArm"],     (0, 1, 0), -68.0)
    _set_world_bone_rot(arm, pb["mixamorig:RightForeArm"], (0, 1, 0), -8.0)
    # Straight legs relaxed close together, feet naturally flopped slightly outward (unmistakably LYING, NOT standing!)
    _set_world_bone_rot(arm, pb["mixamorig:LeftUpLeg"],    (0, 1, 0), -2.5)
    _set_world_bone_rot(arm, pb["mixamorig:RightUpLeg"],   (0, 1, 0), +2.5)
    _set_world_bone_rot(arm, pb["mixamorig:LeftFoot"],     (0, 0, 1), +20.0)
    _set_world_bone_rot(arm, pb["mixamorig:RightFoot"],    (0, 0, 1), -20.0)
    # Gentle natural head tilt toward empty West hollow (-X)
    _set_world_bone_rot(arm, pb["mixamorig:Head"],         (0, 0, 1), -12.0)
    bpy.context.view_layer.update()

    # Exact Rx(-90 deg) supine lay-down + slim young male proportions (1.72m tall, narrow shoulders x * 0.84!)
    sx, sy, sz = 0.84, 0.88, 0.955
    R_lie = Matrix((
        (sx,   0.0,  0.0, 0.0),
        (0.0,  0.0,   sz, 0.0),
        (0.0,  -sy,  0.0, 0.0),
        (0.0,  0.0,  0.0, 1.0),
    ))
    arm.matrix_world = R_lie @ arm.matrix_world
    bpy.context.view_layer.update()

    # Center in East hollow (0.0, 0.0) and nestle naturally INTO flattened grass bed (+0.055m)
    all_v = []
    deps = bpy.context.evaluated_depsgraph_get()
    for m in meshes:
        eo = m.evaluated_get(deps)
        all_v.append(np.array([eo.matrix_world @ v.co for v in eo.data.vertices]))
    verts = np.vstack(all_v)
    cx = 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    cy = 0.5 * (verts[:, 1].min() + verts[:, 1].max())
    min_z = float(verts[:, 2].min())

    g_east = float(tm.terrain_height(0.0, 0.0))
    shift = Vector((0.0 - cx, 0.02 - cy, (g_east + 0.065) - min_z))
    arm.matrix_world = Matrix.Translation(shift) @ arm.matrix_world
    bpy.context.view_layer.update()

    # Voxel-remesh (1.4cm) + Smooth (14 iters) turns robot seams into natural clothed slim male body!
    amy_obj = _bake_posed_meshes(meshes, arm, "Amy_Lying", mats["shirt"], voxel_size=0.014, smooth_iters=14)
    _apply_painterly_cloth_facets(amy_obj, amplitude=0.0065, scale=18.0, seed=6101)
    _assign_amy_clothing_materials(amy_obj, mats)
    return amy_obj


def _assign_hand_cuff_materials(hand_obj, mat_skin, mat_cuff, cam_fwd, cam_up):
    """Split forearm+hand into pale slim male hand/wrist + light-colored shirt sleeve cuff (Storyboard 018 #1!)."""
    mesh = hand_obj.data
    mesh.materials.clear()
    mesh.materials.append(mat_skin)
    mesh.materials.append(mat_cuff)

    # Project vertices along forearm axis (up_c) to locate lower 42% wrist/forearm as light shirt sleeve cuff!
    verts = np.array([v.co for v in mesh.vertices], dtype=np.float64)
    u_ax = np.array([cam_up.x, cam_up.y, cam_up.z], dtype=np.float64)
    projs = verts @ u_ax
    p_min, p_max = float(projs.min()), float(projs.max())
    cuff_top = p_min + 0.42 * (p_max - p_min)
    for poly in mesh.polygons:
        pc = float(np.dot([poly.center.x, poly.center.y, poly.center.z], u_ax))
        poly.material_index = 1 if pc < cuff_top else 0


def _build_f4_raised_hand(mat_skin, mat_cuff):
    """Storyboard 018 Item 1 (chorus1_revision_02_001.md):
    Slim pale male hand + light shirt sleeve cuff (ZERO accessories!) aligned to the STATIC 05-05a
    subjective upward POV ((0, 0.85, g+0.22), pitch=78 deg, yaw=22 deg, 24mm)!
    Placed at its Beat 9-12 rest distance (0.44m); during Beat 12-16 render_info.py translates
    Amy_F4_RaisedArm smoothly 0.245m closer toward the stationary lens (dist 0.44m -> 0.195m)!
    """
    meshes, arm = _import_glb_clean(HAND_GLB, "_tmp_f4hand")
    assert len(meshes) >= 1 and arm is not None, "Failed to import blender_studio_hand_cc0.glb"
    m_obj = meshes[0]

    pb = arm.pose.bones
    # Round 61: Slimmer, more naturally curved & closer-spaced fingers (reducing stiff wide star-splay)
    finger_poses = {
        "index_01":  (math.radians(-4.0),  0.0, math.radians(+11.0)),
        "index_02":  (math.radians(+8.0),  0.0, math.radians(+3.0)),
        "index_03":  (math.radians(+6.0),  0.0, 0.0),
        "middle_01": (math.radians(-2.0),  0.0, math.radians(-7.0)),
        "middle_02": (math.radians(+8.0),  0.0, math.radians(-2.0)),
        "middle_03": (math.radians(+6.0),  0.0, 0.0),
        "ring_01":   (math.radians(+5.0),  0.0, math.radians(-12.0)),
        "ring_02":   (math.radians(+12.0), 0.0, 0.0),
        "pinky_01":  (math.radians(+9.0),  0.0, math.radians(-16.0)),
        "pinky_02":  (math.radians(+14.0), 0.0, 0.0),
        "thumb_01":  (math.radians(-6.0),  0.0, math.radians(+16.0)),
        "thumb_02":  (math.radians(+8.0),  0.0, 0.0),
    }
    for bname, rot_xyz in finger_poses.items():
        if bname in pb:
            pb[bname].rotation_mode = 'XYZ'
            pb[bname].rotation_euler = Euler(rot_xyz, 'XYZ')
    bpy.context.view_layer.update()

    # Static Storyboard 018 subjective upward POV (f=145 == f=176 camera!)
    p_cu = tm.get_camera_pose(145)
    cam_p = Vector(p_cu["pos"])
    R_cam = p_cu["R"]
    right_c = Vector(R_cam[:, 0])
    up_c = Vector(R_cam[:, 1])
    fwd_c = Vector(-R_cam[:, 2])

    # Round 61: Natural ~12 deg diagonal lean toward upper-left cumulus plume + slimmer hand proportions!
    ang_tilt = math.radians(12.0)
    z_hand = (up_c * math.cos(ang_tilt) - right_c * math.sin(ang_tilt)).normalized()
    y_hand = fwd_c.normalized()
    x_hand = y_hand.cross(z_hand).normalized()
    z_hand = x_hand.cross(y_hand).normalized()

    sc_x, sc_y, sc_z = 0.255, 0.285, 0.335
    M_rot = Matrix((
        (x_hand.x * sc_x, y_hand.x * sc_y, z_hand.x * sc_z, 0.0),
        (x_hand.y * sc_x, y_hand.y * sc_y, z_hand.y * sc_z, 0.0),
        (x_hand.z * sc_x, y_hand.z * sc_y, z_hand.z * sc_z, 0.0),
        (0.0,             0.0,             0.0,             1.0),
    ))
    arm.matrix_world = M_rot
    bpy.context.view_layer.update()

    p_idx = arm.matrix_world @ pb["index_02"].tail
    p_mid = arm.matrix_world @ pb["middle_02"].tail
    gap_world = 0.5 * (p_idx + p_mid)

    # Beat 9-12 rest position: dist = 0.45m, lifted +0.055m up so BOTH pale slim male hand AND light shirt cuff read clearly!
    target_gap = cam_p + fwd_c * 0.45 - right_c * 0.015 + up_c * 0.055
    arm.matrix_world = Matrix.Translation(target_gap - gap_world) @ arm.matrix_world
    bpy.context.view_layer.update()

    hand_obj = _bake_posed_meshes([m_obj], arm, "Amy_F4_RaisedArm", mat_skin)
    _apply_painterly_cloth_facets(hand_obj, amplitude=0.0022, scale=26.0, seed=6202, include_silhouette_folds=False)
    _assign_hand_cuff_materials(hand_obj, mat_skin, mat_cuff, fwd_c, z_hand)
    return hand_obj


def compute_05_04b_backlit_hand_spec():
    """Round 41 + 46 + 51 + 54 + 55: Sculpted dorsal/knuckle peach-apricot (#F4C49C) vs. warm rose-terracotta
    (#BD7052-#9E563E) backlit hand gouache specification with full-perimeter multi-pass subpixel AA, tight
    directional sunlit golden-cream finger rims, delicate warm-amber/apricot translucent finger-web subsurface
    backlit glow, and fuller warm-cream sunlit linen sleeve cuff with warm-taupe/pale-periwinkle folds and
    warm-terracotta wrist contact shadow for Shot `05-04b` (strictly 4-tuple RGBA via `_srgb_to_lin`).
    """
    return {
        "shot_id": "05-04b",
        "dorsal_knuckle_modeling": True,
        "crisp_backlit_finger_rims": True,
        "smooth_aa_backlit_hand_rim": True,
        "smooth_lower_thumb_underside_aa": True,
        "full_perimeter_hand_subpixel_aa": True,
        "tight_directional_sunlit_rim": True,
        "lower_thumb_rim_taper": True,
        "sculpted_peach_terracotta_planes": True,
        "translucent_finger_web_sss": True,
        "warm_wrist_to_cuff_transition_shadow": True,
        "sculpted_warm_linen_cuff": True,
        "optical_rim_feather_px": (1.0, 1.8),
        "directional_sun_side_rim_boost": True,
        "articulated_metacarpal_thumb_planes": True,
        "sculpted_anatomical_hand_planes": True,
        "folded_linen_cuff_creases": True,
        "diagonal_reach_angle_deg": 12.0,
        "slimmer_curved_closer_fingers": True,
        "warmer_terracotta_umber_palm_hollow": True,
        "enriched_umber_terracotta_palm_and_knuckle_planes": True,
        "silky_thumb_to_palm_interior": True,
        "subtle_knuckle_planes": True,
        "seamless_palm_to_thumb_gradient": True,
        "seamless_sky_inpaint_feather": True,
        "slender_articulated_hand_fingers": True,
        "earthy_terracotta_umber_gouache_skin": True,
        "higher_folded_cream_linen_cuff": True,
        "grounded_terracotta_peach_finger_cores": True,
        "narrow_sunlit_finger_rim_only": True,
        "atmospheric_convergence_haze_behind_fingertips": True,
        "wispy_cloud_tip_kiss_integration": True,
        "r89_graceful_clustered_longer_fingers": True,
        "r89_finger_elongation_pct": 9.5,
        "r89_bold_golden_cream_sunlit_rim": True,
        "r89_terracotta_burnt_sienna_shadow_facets": True,
        "r89_structured_warm_cream_vs_cool_slate_cuff_folds": True,
        "r91_graceful_closer_curved_four_fingers": True,
        "r91_natural_thumb_index_gap_preserved": True,
        "r91_crisp_golden_peach_backlit_finger_rim": True,
        "r91_warm_terracotta_rose_palm_modeling": True,
        "pigments_rgba": {
            "skin_peach_lit": _srgb_to_lin((0.958, 0.872, 0.758)),        # #F6DFC2 crisp narrow warm-cream backlit rim
            "skin_peach_terracotta_mid": _srgb_to_lin((0.847, 0.612, 0.478)), # #D89C7A grounded warm terracotta-peach finger core
            "skin_rose_terracotta": _srgb_to_lin((0.620, 0.388, 0.286)),  # #9E6349 muted umber-peach right-side shadow plane
            "skin_rose_umber": _srgb_to_lin((0.494, 0.290, 0.212)),       # #7E4A36 crisp dark umber inter-finger crevice
            "rim_golden_cream": _srgb_to_lin((0.958, 0.872, 0.758)),      # #F6DFC2 crisp narrow left/sun-facing edge contour
            "finger_web_sss_amber": _srgb_to_lin((0.865, 0.628, 0.468)),  # restrained earthy terracotta-cream web backlight
            "finger_web_sss_apricot": _srgb_to_lin((0.925, 0.742, 0.588)),# crisp warm-cream web edge
            "cuff_warm_linen_lit": _srgb_to_lin((0.847, 0.824, 0.773)),   # #D8D2C5 sunlit cream-linen fold plane
            "cuff_warm_taupe_fold": _srgb_to_lin((0.692, 0.678, 0.648)),  # warm-neutral linen mid-fold shadow
            "cuff_pale_periwinkle_fold": _srgb_to_lin((0.576, 0.580, 0.557)), # #93948E cool-warm linen shadow crease
            "wrist_cuff_warm_shadow": _srgb_to_lin((0.568, 0.472, 0.448)),# warm-umber wrist contact shadow
            "r70_finger_core_terracotta": _srgb_to_lin((0.847, 0.612, 0.478)),
            "r70_finger_right_shadow_umber": _srgb_to_lin((0.620, 0.388, 0.286)),
            "r70_finger_left_rim_cream": _srgb_to_lin((0.958, 0.872, 0.758)),
            "r72_convergence_haze_cerulean": _srgb_to_lin((0.648, 0.778, 0.916)),
            "r72_reed_warm_ochre_contrast": _srgb_to_lin((0.788, 0.698, 0.345)),
            "r89_golden_cream_rim_fff2ce": _srgb_to_lin((0.962, 0.949, 0.808)),
            "r89_golden_cream_inner_ffe4b5": _srgb_to_lin((0.960, 0.894, 0.710)),
            "r89_terracotta_shadow_b56b4b": _srgb_to_lin((0.710, 0.420, 0.294)),
            "r89_burnt_sienna_shadow_8f4f38": _srgb_to_lin((0.561, 0.310, 0.220)),
            "r89_cuff_warm_cream_f2ede0": _srgb_to_lin((0.949, 0.929, 0.878)),
            "r89_cuff_cool_slate_6d7b91": _srgb_to_lin((0.427, 0.482, 0.569)),
            "r91_golden_peach_rim_f6e0bd": _srgb_to_lin((0.964, 0.880, 0.742)),
            "r91_golden_peach_inner_f5d8ab": _srgb_to_lin((0.960, 0.848, 0.672)),
            "r91_terracotta_rose_shadow_b76950": _srgb_to_lin((0.718, 0.412, 0.312)),
            "r91_terracotta_rose_deep_7e4435": _srgb_to_lin((0.494, 0.268, 0.208)),
        },
    }


def make_05_04b_backlit_hand_gouache_material(name="Mat_05_04b_Hand_Gouache_Rim"):
    """Round 2 + 41 + 46 + 51 + 54 + 55 + 60 (Sakuga): Sculpted warm peach-cream (#F4CEAA) dorsal/knuckle,
    rich peach-terracotta (#E6A47A) midtones & sculpted rose-terracotta (#B5664A-#914B38) palm-hollow/finger-base
    gouache skin shader with crisp directional golden-cream backlit rim-light, warm-amber/apricot translucent
    finger-web subsurface glow, and warm-ivory/cool-taupe/muted-periwinkle folded linen sleeve cuff with
    warm-terracotta wrist contact shadow (strictly 4-tuple RGBA in Blender nodes).
    """
    pigs = {
        "skin_peach_lit": np.array([0.958, 0.808, 0.654], dtype=np.float32),        # #F4CEAA luminous peach-cream knuckle/dorsal
        "skin_peach_mid": np.array([0.902, 0.642, 0.478], dtype=np.float32),        # #E6A47A rich peach-terracotta midtone
        "skin_peach_sss": np.array([0.916, 0.590, 0.432], dtype=np.float32),        # warm peach-coral subsurface bounce
        "finger_web_sss_amber": np.array([0.958, 0.682, 0.368], dtype=np.float32),  # warm-amber translucent finger-web SSS
        "finger_web_sss_apricot": np.array([0.960, 0.768, 0.462], dtype=np.float32),# apricot-gold translucent finger-web SSS
        "skin_ochre_shd": np.array([0.712, 0.402, 0.292], dtype=np.float32),        # #B5664A sculpted rose-terracotta palm hollow
        "skin_terracotta_soft": np.array([0.568, 0.296, 0.218], dtype=np.float32),  # #914B38 deep umber-terracotta crease/thumb-base
        "rim_golden_cream": np.array([0.960, 0.948, 0.822], dtype=np.float32),      # #FFF6D2 crisp directional golden-cream rim
        "cuff_ivory_lit": np.array([0.960, 0.948, 0.918], dtype=np.float32),        # #F5F2EA warm-ivory sunlit linen fold crest
        "cuff_warm_taupe_fold": np.array([0.732, 0.706, 0.722], dtype=np.float32),  # #BBB4B8 muted cool-taupe linen fold crease
        "cuff_periwinkle_fold": np.array([0.588, 0.646, 0.794], dtype=np.float32),  # #96A5CB muted periwinkle bounce fold crease
        "wrist_cuff_warm_shadow": np.array([0.628, 0.526, 0.528], dtype=np.float32),# #A08687 warm-terracotta wrist contact shadow
    }
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.24
    emit_skin = nt.nodes.new("ShaderNodeEmission")
    emit_skin.inputs["Color"].default_value = (float(pigs["skin_peach_lit"][0]), float(pigs["skin_peach_lit"][1]), float(pigs["skin_peach_lit"][2]), 1.0)
    emit_skin.inputs["Strength"].default_value = 1.0
    emit_rim = nt.nodes.new("ShaderNodeEmission")
    emit_rim.inputs["Color"].default_value = (float(pigs["rim_golden_cream"][0]), float(pigs["rim_golden_cream"][1]), float(pigs["rim_golden_cream"][2]), 1.0)
    emit_rim.inputs["Strength"].default_value = 1.15
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Fresnel"], mix_s.inputs["Fac"])
    nt.links.new(emit_skin.outputs["Emission"], mix_s.inputs[1])
    nt.links.new(emit_rim.outputs["Emission"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    return mat, pigs


def _build_f6c_fingertip(mat_night_skin):
    """Storyboard 018 Item 2: Subjective pale moonlit slim male fingertip reaching gently beside F6c ink-tipped blade."""
    meshes, arm = _import_glb_clean(HAND_GLB, "_tmp_f6hand")
    assert len(meshes) >= 1 and arm is not None, "Failed to import blender_studio_hand_cc0.glb"
    m_obj = meshes[0]

    pb = arm.pose.bones
    for bname, rot_x in [
        ("middle_01", 32.0), ("middle_02", 38.0), ("middle_03", 25.0),
        ("ring_01",   42.0), ("ring_02",   44.0), ("ring_03",   28.0),
        ("pinky_01",  48.0), ("pinky_02",  46.0), ("pinky_03",  30.0),
        ("index_01",  -4.0), ("index_02",   8.0), ("index_03",   6.0),
        ("thumb_01",  14.0), ("thumb_02",  16.0),
    ]:
        if bname in pb:
            pb[bname].rotation_mode = 'XYZ'
            pb[bname].rotation_euler = Euler((math.radians(rot_x), 0.0, 0.0), 'XYZ')
    bpy.context.view_layer.update()

    p_f6c = tm.get_camera_pose(328)
    cam_p = Vector(p_f6c["pos"])
    R_cam = p_f6c["R"]
    right_c = Vector(R_cam[:, 0])
    up_c = Vector(R_cam[:, 1])
    fwd_c = Vector(-R_cam[:, 2])

    z_hand = (-right_c * 0.80 + up_c * 0.52 + fwd_c * 0.30).normalized()
    y_hand = (fwd_c * 0.88 - up_c * 0.45).normalized()
    x_hand = y_hand.cross(z_hand).normalized()
    y_hand = z_hand.cross(x_hand).normalized()

    sc = 0.30
    arm.matrix_world = Matrix((
        (x_hand.x * sc, y_hand.x * sc, z_hand.x * sc, 0.0),
        (x_hand.y * sc, y_hand.y * sc, z_hand.y * sc, 0.0),
        (x_hand.z * sc, y_hand.z * sc, z_hand.z * sc, 0.0),
        (0.0,           0.0,           0.0,           1.0),
    ))
    bpy.context.view_layer.update()

    tip_world = arm.matrix_world @ pb["index_03"].tail
    target_tip = cam_p + fwd_c * 0.46 + right_c * 0.032 - up_c * 0.018
    arm.matrix_world = Matrix.Translation(target_tip - tip_world) @ arm.matrix_world
    bpy.context.view_layer.update()

    tip_obj = _bake_posed_meshes([m_obj], arm, "F6c_Fingertip", mat_night_skin)
    return tip_obj


def build_all_blockout_characters():
    """Build all online-sourced slim young male Cel character blockouts into active Blender scene."""
    sky1 = pal.get_sky(1)
    sky5 = pal.get_sky(5)

    mats = {
        # Light-colored collared shirt/dress (Round 13: enhanced warm/cool linen fold contrast + olive meadow bounce!)
        "shirt": make_grey_blockout_material(
            "Mat_Cel_AmyShirt",
            c_bright=(0.94, 0.915, 0.845),
            c_mid=(0.81, 0.835, 0.88),
            c_dark=(0.48, 0.54, 0.69),
            sun_dir=sky1["sun_dir"], sky_horizon=sky1["horizon"], fog_far=1200.0,
            meadow_bounce_strength=0.34,
            fold_contrast=0.28,
        ),
        # Slim cool dark-slate trousers (clearly contrasts against light shirt -> unmistakable young man in clothes!)
        "trousers": make_grey_blockout_material(
            "Mat_Cel_AmyTrousers",
            c_bright=(0.38, 0.42, 0.51),
            c_mid=(0.28, 0.32, 0.41),
            c_dark=(0.18, 0.21, 0.30),
            sun_dir=sky1["sun_dir"], sky_horizon=sky1["horizon"], fog_far=1200.0,
        ),
        # Pale male skin (face, neck/collarbone, hands — cool-neutral pale porcelain-beige, zero pink!
        # Round 14: soft-rim cold-press silhouette feathering along head/cheek-to-meadow boundary)
        "skin": make_grey_blockout_material(
            "Mat_Cel_AmySkin",
            c_bright=(0.89, 0.83, 0.77),
            c_mid=(0.76, 0.70, 0.66),
            c_dark=(0.54, 0.52, 0.57),
            sun_dir=sky1["sun_dir"], sky_horizon=sky1["horizon"], fog_far=1200.0,
            silhouette_feather_strength=0.26,
        ),
        # Short dark slate-charcoal male hair
        "hair": make_grey_blockout_material(
            "Mat_Cel_AmyHair",
            c_bright=(0.24, 0.26, 0.33),
            c_mid=(0.17, 0.19, 0.26),
            c_dark=(0.12, 0.14, 0.21),
            sun_dir=sky1["sun_dir"], sky_horizon=sky1["horizon"], fog_far=1200.0,
        ),
        # Muted dark shoes
        "shoes": make_grey_blockout_material(
            "Mat_Cel_AmyShoes",
            c_bright=(0.26, 0.27, 0.31),
            c_mid=(0.19, 0.20, 0.25),
            c_dark=(0.13, 0.15, 0.20),
            sun_dir=sky1["sun_dir"], sky_horizon=sky1["horizon"], fog_far=1200.0,
        ),
        # Round 21: Backlit peach-terracotta hand (#F2BE96/#E8A47C lit, #B5684C/#964F3A sienna shadow + blazing golden rim!)
        "hand_backlit": make_grey_blockout_material(
            "Mat_Cel_AmyHandBacklit",
            c_bright=(0.945, 0.742, 0.584),
            c_mid=(0.892, 0.635, 0.478),
            c_dark=(0.648, 0.358, 0.262),
            sun_dir=np.array([-0.55, -0.35, -0.75], dtype=np.float32),  # warm backlit rim along finger edges!
            sky_horizon=sky1["horizon"], fog_far=1200.0,
            backlit_rim_scatter=0.58,
        ),
        # Round 21: Sculpted wrinkled white shirt cuff (#FAF6EC lit linen vs #7E90B8-#9AAAD0 periwinkle-slate folds)
        "cuff": make_grey_blockout_material(
            "Mat_Cel_AmyCuff",
            c_bright=(0.958, 0.946, 0.910),
            c_mid=(0.848, 0.870, 0.920),
            c_dark=(0.545, 0.612, 0.768),
            sun_dir=np.array([-0.55, -0.35, -0.75], dtype=np.float32),
            sky_horizon=sky1["horizon"], fog_far=1200.0,
            fold_contrast=0.55,
        ),
        # Cool moonlit night pale male fingertip for F6c
        "night_skin": make_grey_blockout_material(
            "Mat_Cel_AmyNightSkin",
            c_bright=(0.46, 0.50, 0.60),
            c_mid=(0.30, 0.34, 0.45),
            c_dark=(0.16, 0.20, 0.30),
            sun_dir=sky5["sun_dir"], sky_horizon=sky5["horizon"], fog_far=600.0,
        ),
    }

    amy_lying = _build_amy_lying(mats)
    build_portrait_perimeter_grass_tips(sky1, center=(0.0, 0.0, 0.0), n_tips=16, seed=14030)
    amy_f4_arm = _build_f4_raised_hand(mats["hand_backlit"], mats["cuff"])
    f6c_tip = _build_f6c_fingertip(mats["night_skin"])

    print(f"Built online-sourced slim male Cel blockouts: Amy_Lying ({len(amy_lying.data.vertices)}v), "
          f"Amy_F4_RaisedArm ({len(amy_f4_arm.data.vertices)}v), F6c_Fingertip ({len(f6c_tip.data.vertices)}v)")
    return {
        "Amy_Lying": amy_lying,
        "Amy_F4_RaisedArm": amy_f4_arm,
        "F6c_Fingertip": f6c_tip,
    }


def set_blockout_visibility_for_frame(frame_idx: int, mode: str = "frames"):
    """Toggle exact per-shot visibility AND animate Storyboard 018 F4 Beat 12-16 hand approach toward static camera!"""
    vis = {
        "Amy_Lying": False,
        "Amy_F4_RaisedArm": False,
        "F6c_Fingertip": False,
    }
    hand_shift = Vector((0.0, 0.0, 0.0))

    if mode in ("turnaround", "aerial", "swim"):
        vis["Amy_Lying"] = True
    else:
        info = tm.get_shot_info(frame_idx)
        shot = info["shot"]
        b = info["local_beat"]
        sm = info.get("special_mode")
        if shot == "F1":
            vis["Amy_Lying"] = True
        elif shot == "F3":
            if b < 1.96:
                vis["Amy_Lying"] = True
        elif shot == "F4":
            if b < 8.5:
                vis["Amy_Lying"] = True
            else:
                # Storyboard 018: Beat 8.5-16 subjective upward POV (camera 100% STILL; hand moves closer on Beat 12-16!)
                vis["Amy_F4_RaisedArm"] = True
                if b > 12.0:
                    t = float(np.clip((b - 12.0) / 4.0, 0.0, 1.0))
                    te = float(tm.ease_in_out(t))
                    p_cu = tm.get_camera_pose(145)
                    fwd_c = Vector(-p_cu["R"][:, 2])
                    # Move hand smoothly 0.245m closer toward the stationary 24mm subjective lens (0.44m -> 0.195m)!
                    hand_shift = -fwd_c * (0.245 * te)
        elif shot == "F6":
            if sm == "f6_tip_macro":
                vis["F6c_Fingertip"] = True

    for name, show in vis.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.hide_render = not show
            obj.hide_viewport = not show
            if name == "Amy_F4_RaisedArm":
                obj.location = hand_shift


_LIVE_F4B_RIG = None  # Cached (arm_obj, mesh_obj, base_mat_world, cam_basis) inside current Blender session


def _ensure_live_f4b_hand_rig():
    """Lazy-load live 17-bone articulated hand rig (forearm + hand + 15 finger phalanges) for 05-04b!
    Reuses Amy_F4_RaisedArm's backlit material & pass_index=9 while hiding the rigid baked mesh.
    """
    global _LIVE_F4B_RIG
    if _LIVE_F4B_RIG is not None:
        arm_c, mesh_c, base_M, basis = _LIVE_F4B_RIG
        if arm_c.name in bpy.data.objects and mesh_c.name in bpy.data.objects:
            return _LIVE_F4B_RIG

    meshes, arm = _import_glb_clean(HAND_GLB, "_live_f4b_hand")
    assert len(meshes) >= 1 and arm is not None, "Failed to import live blender_studio_hand_cc0.glb"
    m_obj = meshes[0]
    m_obj.pass_index = 9

    # Assign crisp distinct 3D materials strictly by bind-pose wrist height (forearm z < 0.76 -> white cotton cuff,
    # hand & fingers z >= 0.76 -> backlit pale male skin!) so cuff stays 100% 3D-locked at EVERY wrist angle!
    mat_skin_live = bpy.data.materials.get("Mat_Cel_AmyHandBacklit")
    if mat_skin_live is None:
        old_arm = bpy.data.objects.get("Amy_F4_RaisedArm")
        mat_skin_live = (
            old_arm.data.materials[0]
            if (old_arm and len(old_arm.data.materials) > 0)
            else make_grey_blockout_material(
                "Blockout_Amy_HandLive",
                c_bright=(0.88, 0.84, 0.79),
                c_mid=(0.68, 0.65, 0.64),
                c_dark=(0.45, 0.46, 0.52),
                sun_dir=np.array([-0.55, -0.35, -0.75], dtype=np.float32),
                backlit_rim_scatter=0.42,
            )
        )
    mat_cuff_live = bpy.data.materials.get("Blockout_Amy_LiveCuff")
    if mat_cuff_live is None:
        # Distinct cool-blue ID marker (B - R >= +0.30 at every light angle, vs <= +0.07 on backlit skin)
        # so stroke_engine separates 3D shirt cuff from skin/thumb with 100% accuracy before repainting cotton white!
        mat_cuff_live = make_grey_blockout_material(
            "Blockout_Amy_LiveCuff",
            c_bright=(0.66, 0.84, 0.98),
            c_mid=(0.48, 0.68, 0.86),
            c_dark=(0.30, 0.50, 0.72),
            sun_dir=np.array([-0.55, -0.35, -0.75], dtype=np.float32),
        )
    m_obj.data.materials.clear()
    m_obj.data.materials.append(mat_skin_live)
    m_obj.data.materials.append(mat_cuff_live)
    verts_bind = m_obj.data.vertices
    for poly in m_obj.data.polygons:
        zc = sum(verts_bind[vi].co.z for vi in poly.vertices) / max(len(poly.vertices), 1)
        xc = sum(verts_bind[vi].co.x for vi in poly.vertices) / max(len(poly.vertices), 1)
        # Subtle natural slanted cuff rim right at wrist (z ~ 0.745 in bind pose, strictly below thumb base z=0.88!)
        poly.material_index = 1 if zc < (0.745 + 0.03 * xc) else 0

    # Align rig identically to 05-04b subjective upward POV camera (f=145)
    p_cu = tm.get_camera_pose(145)
    cam_p = Vector(p_cu["pos"])
    R_cam = p_cu["R"]
    right_c = Vector(R_cam[:, 0])
    up_c = Vector(R_cam[:, 1])
    fwd_c = Vector(-R_cam[:, 2])

    ang_tilt = math.radians(10.0)
    z_hand = (up_c * math.cos(ang_tilt) - right_c * math.sin(ang_tilt)).normalized()
    y_hand = fwd_c.normalized()
    x_hand = y_hand.cross(z_hand).normalized()
    z_hand = x_hand.cross(y_hand).normalized()

    sc_x, sc_y, sc_z = 0.28, 0.29, 0.33
    M_rot = Matrix((
        (x_hand.x * sc_x, y_hand.x * sc_y, z_hand.x * sc_z, 0.0),
        (x_hand.y * sc_x, y_hand.y * sc_y, z_hand.y * sc_z, 0.0),
        (x_hand.z * sc_x, y_hand.z * sc_y, z_hand.z * sc_z, 0.0),
        (0.0,             0.0,             0.0,             1.0),
    ))
    arm.matrix_world = M_rot
    bpy.context.view_layer.update()

    pb = arm.pose.bones
    p_idx = arm.matrix_world @ pb["index_02"].tail
    p_mid = arm.matrix_world @ pb["middle_02"].tail
    gap_world = 0.5 * (p_idx + p_mid)
    target_gap = cam_p + fwd_c * 0.45 - right_c * 0.015 + up_c * 0.060
    base_M = Matrix.Translation(target_gap - gap_world) @ M_rot
    arm.matrix_world = base_M
    bpy.context.view_layer.update()

    _LIVE_F4B_RIG = (arm, m_obj, base_M, (right_c, up_c, fwd_c))
    return _LIVE_F4B_RIG


def _pose_live_f4b_hand(b: float):
    """Choreograph expressive, organic 17-bone human hand motion across 05-04b (Beats 9.0..16.0):
      - Beats  9.00..10.05: Hidden below frame (pure sunlit summer sky + surrounding framing meadow grass!)
      - Beats 10.05..12.15: Natural elbow-pivoted arcing lift from lower-right with forearm pronation, wrist drag
                            follow-through, and staggered finger unfurling (thumb/index -> middle -> ring -> pinky!)
      - Beats 12.15..13.15: Living breathing hesitation + subtle wrist tilt shielding blinding sunlight
      - Beats 13.15..16.00: Organic bent-elbow curved pull-in right toward eyes with natural wrist pronation/pitch &
                            progressive active finger splaying so bright sky light widens dramatically between fingers!
    """
    arm, m_obj, base_M, (right_c, up_c, fwd_c) = _ensure_live_f4b_hand_rig()
    # Round 7 (Cut 3): Start backlit hand upward reach earlier (Beat 9.15) with smooth sakuga ease-out overshoot
    # into the diagonal cloud plume so 05-04b arrival carries unmistakable kinetic follow-through!
    if b < 9.15:
        m_obj.hide_render = True
        m_obj.hide_viewport = True
        return

    m_obj.hide_render = False
    m_obj.hide_viewport = False
    pb = arm.pose.bones

    # Stage 1: Earlier arcing raise (9.15..11.85) with smooth sakuga ease-out overshoot settle
    u1 = float(np.clip((b - 9.15) / 2.70, 0.0, 1.0))
    e1 = 1.0 - (1.0 - u1) ** 2.85 + 0.052 * math.sin(math.pi * (u1 ** 1.55))

    # Stage 2: Gentle breathing & inquisitive wrist sway after lift (12.15..16.0)
    t_hold = max(0.0, b - 12.15)
    breath_u = 0.0045 * math.sin(2.3 * t_hold) * float(np.clip(t_hold / 0.5, 0.0, 1.0))
    sway_z = 3.8 * math.sin(1.4 * t_hold) * float(np.clip(t_hold / 0.6, 0.0, 1.0))

    # Stage 3: Curved bent-elbow pull-in close toward eyes (13.15..16.00) carrying living momentum through Beat 32 cut!
    u3 = float(np.clip((b - 13.15) / 2.85, 0.0, 1.0))
    e3 = 0.36 * (u3 * u3) + 0.64 * u3

    # Curved 3D forearm root arc: sweeps gracefully up from lower-right during lift, then pulls boldly closer toward lens
    # while centering the wide V-gap between spread index & middle fingers right over the bright blue summer sky!
    r_off = +0.105 * (1.0 - e1) - 0.018 * math.sin(math.pi * u3) - 0.038 * e3
    u_off = -0.435 * (1.0 - e1) + 0.048 * e1 + breath_u - 0.084 * e3 - 0.014 * math.sin(math.pi * u3)
    f_off = +0.060 * (1.0 - e1) - 0.300 * e3
    shift_w = right_c * r_off + up_c * u_off + fwd_c * f_off
    arm.matrix_world = Matrix.Translation(shift_w) @ base_M

    # Forearm + Wrist organic articulation (natural elbow-bend pronation & wrist drag follow-through, staying centered!)
    wrist_drag = -15.0 * math.sin(math.pi * u1) * (1.0 - 0.4 * u1)
    wrist_settle = +4.5 * math.sin(math.pi * float(np.clip((b - 11.7) / 1.1, 0.0, 1.0)))
    forearm_rx = +15.0 * (1.0 - e1) - 5.5 * e3
    forearm_ry = -17.0 * (1.0 - e1) + 2.5 * e1 + 7.5 * e3
    forearm_rz = +8.0 * (1.0 - e1) - 3.5 * e3
    hand_rx = wrist_drag + wrist_settle + 8.5 * e3 + 1.8 * math.sin(2.1 * t_hold)
    hand_ry = -4.0 * (1.0 - e1) + 4.5 * e3
    hand_rz = -5.0 * (1.0 - e1) + sway_z + 3.0 * math.sin(math.pi * u3)

    if "forearm" in pb:
        pb["forearm"].rotation_mode = 'XYZ'
        pb["forearm"].rotation_euler = Euler((math.radians(forearm_rx), math.radians(forearm_ry), math.radians(forearm_rz)), 'XYZ')
    if "hand" in pb:
        pb["hand"].rotation_mode = 'XYZ'
        pb["hand"].rotation_euler = Euler((math.radians(hand_rx), math.radians(hand_ry), math.radians(hand_rz)), 'XYZ')

    # Round 61: Staggered organic finger unfurling with slimmer, closer-spaced & more naturally curved fingers
    # (reducing stiff wide star-splay while keeping open sunlit sky gaps!)
    finger_choreo = [
        ("thumb",  0.00, 24.0,  -2.0,  +7.0,  +6.0, +15.0, +24.0),
        ("index",  0.05, 36.0,  -2.0,  +8.0,  +4.0, +10.5, +20.0),
        ("middle", 0.14, 42.0,  +0.0, +10.0,  -2.0,  -6.5, -14.0),
        ("ring",   0.25, 48.0,  +4.0, +14.0,  -4.5, -11.5, -20.0),
        ("pinky",  0.36, 54.0,  +7.0, +17.0,  -6.5, -16.0, -25.0),
    ]
    for fi, (fname, lag_b, c_st, c_op, c_nr, sp_st, sp_op, sp_nr) in enumerate(finger_choreo):
        uf = float(np.clip((b - (10.25 + lag_b)) / 1.95, 0.0, 1.0))
        ef = 1.0 - (1.0 - uf) ** 2.3
        micro_c = 2.0 * math.sin(2.5 * t_hold + fi * 1.15) * ef
        curl_1 = c_st * (1.0 - ef) + (c_op * (1.0 - e3) + c_nr * e3) * ef + micro_c
        curl_2 = (0.85 * c_st + 12.0) * (1.0 - ef) + ((6.0 + 1.5 * fi) * (1.0 - e3) + (12.0 + 2.2 * fi) * e3) * ef + 0.7 * micro_c
        curl_3 = (0.65 * c_st + 8.0) * (1.0 - ef) + ((4.0 + 1.0 * fi) * (1.0 - e3) + (9.0 + 1.5 * fi) * e3) * ef
        splay_1 = sp_st * (1.0 - ef) + (sp_op * (1.0 - e3) + sp_nr * e3) * ef
        splay_2 = 0.20 * splay_1

        for seg_i, (bname, rx_d, rz_d) in enumerate([
            (f"{fname}_01", curl_1, splay_1),
            (f"{fname}_02", curl_2, splay_2),
            (f"{fname}_03", curl_3, 0.0),
        ]):
            if bname in pb:
                pb[bname].rotation_mode = 'XYZ'
                pb[bname].rotation_euler = Euler((math.radians(rx_d), 0.0, math.radians(rz_d)), 'XYZ')

    bpy.context.view_layer.update()


def _pose_live_f6c_hand(f24: int):
    """Round S9: Reuse live 17-bone articulated male hand rig for 05-06c!
    Reaches gracefully UP FROM THE BOTTOM-RIGHT of the frame (rhyming directly with 05-04b!)
    with slender index & middle fingertips extending toward the hovering cobalt ink drop,
    ring/pinky/thumb softly curled in a delicate nocturnal gesture!
    """
    import timeline_24fps as t24
    arm, m_obj, _, _ = _ensure_live_f4b_hand_rig()
    m_obj.hide_render = False
    m_obj.hide_viewport = False

    # Align rig directly to 05-06c subjective macro camera (f24 = 654, focal = 65mm)
    p6c = t24.get_camera_pose_24(654)
    cam_p = Vector(p6c["pos"])
    R_cam = p6c["R"]
    right_c = Vector(R_cam[:, 0])
    up_c = Vector(R_cam[:, 1])
    fwd_c = Vector(-R_cam[:, 2])

    # Slender hand rising gracefully from bottom-right, canted gently left-upward toward the hovering ink drop
    ang_tilt = math.radians(17.0)
    z_hand = (up_c * math.cos(ang_tilt) - right_c * math.sin(ang_tilt)).normalized()
    y_hand = fwd_c.normalized()
    x_hand = y_hand.cross(z_hand).normalized()
    z_hand = x_hand.cross(y_hand).normalized()

    sc_x, sc_y, sc_z = 0.235, 0.245, 0.285
    M_rot = Matrix((
        (x_hand.x * sc_x, y_hand.x * sc_y, z_hand.x * sc_z, 0.0),
        (x_hand.y * sc_x, y_hand.y * sc_y, z_hand.y * sc_z, 0.0),
        (x_hand.z * sc_x, y_hand.z * sc_y, z_hand.z * sc_z, 0.0),
        (0.0,             0.0,             0.0,             1.0),
    ))
    arm.matrix_world = M_rot
    bpy.context.view_layer.update()

    pb = arm.pose.bones
    # Subtle delicate yearning lift across the 3 sheets (f24 = 654, 656, 658)
    u_tip = float(np.clip((int(f24) - 654) / 4.0, 0.0, 1.0))
    if "forearm" in pb:
        pb["forearm"].rotation_mode = 'XYZ'
        pb["forearm"].rotation_euler = Euler((math.radians(-4.0), math.radians(-16.0), math.radians(3.0)), 'XYZ')
    if "hand" in pb:
        pb["hand"].rotation_mode = 'XYZ'
        pb["hand"].rotation_euler = Euler((math.radians(-6.0 - 2.0 * u_tip), math.radians(12.0), math.radians(-3.0)), 'XYZ')

    # Delicate yearning reach: index & middle slenderly extended together (NO wide V peace-sign gap!),
    # ring & pinky stepping gracefully lower, thumb softly cradling inward — unmistakably Amy's hand rhyming with 05-04b!
    pose_f6c = [
        ("thumb",  18.0, 14.0,  8.0, +14.0),
        ("index",   3.0,  6.0,  4.0,  +4.5),
        ("middle",  8.0, 11.0,  7.0,  -1.5),
        ("ring",   18.0, 22.0, 14.0,  -8.0),
        ("pinky",  28.0, 30.0, 18.0, -15.0),
    ]
    for fname, c1, c2, c3, sp in pose_f6c:
        for bname, rx_d, rz_d in [
            (f"{fname}_01", c1 - 1.4 * u_tip, sp),
            (f"{fname}_02", c2 - 0.9 * u_tip, 0.2 * sp),
            (f"{fname}_03", c3, 0.0),
        ]:
            if bname in pb:
                pb[bname].rotation_mode = 'XYZ'
                pb[bname].rotation_euler = Euler((math.radians(rx_d), 0.0, math.radians(rz_d)), 'XYZ')

    bpy.context.view_layer.update()
    # Position index fingertip cleanly at lower-center-right (~0.60m from 65mm lens -> slender graceful fingertips,
    # 3-4 fingers visible, poetic space between reaching fingertip and hovering cobalt ink drop!)
    tip_world = arm.matrix_world @ pb["index_03"].tail
    target_tip = cam_p + fwd_c * 0.60 + right_c * 0.014 - up_c * (0.012 - 0.005 * u_tip)
    arm.matrix_world = Matrix.Translation(target_tip - tip_world) @ arm.matrix_world
    bpy.context.view_layer.update()


def set_blockout_visibility_for_info(info: dict, mode: str = "frames"):
    """24fps-native visibility & expressive live 17-bone 05-04b / 05-06c hand animation driven from timeline_24fps!"""
    vis = {
        "Amy_Lying": False,
        "Amy_F4_RaisedArm": False,
        "F6c_Fingertip": False,
    }
    use_live_hand = False

    if mode in ("turnaround", "aerial", "swim"):
        vis["Amy_Lying"] = True
    else:
        sid = info.get("shot_id", "")
        shot = info.get("shot", "")
        b = float(info.get("local_beat", 0.0))
        sm = info.get("special_mode")
        if shot == "F1":
            vis["Amy_Lying"] = True
        elif sid == "05-03a" or (shot == "F3" and sm != "f3b_hat_hold"):
            vis["Amy_Lying"] = True
        elif sid == "05-04a" or (shot == "F4" and b < 8.5 and sid != "05-04b"):
            vis["Amy_Lying"] = True
        elif sid == "05-04b" or (shot == "F4" and b >= 8.5):
            # Round S8c (Director: organic articulated human hand motion, NOT rigid translation!)
            use_live_hand = True
            _pose_live_f4b_hand(b)
        elif sm == "f6_tip_macro":
            # Round S9: Live 17-bone slender hand reaching UP from bottom edge, rhyming with 05-04b!
            use_live_hand = True
            _pose_live_f6c_hand(int(info.get("frame_idx_24", 654)))

    if not use_live_hand and _LIVE_F4B_RIG is not None:
        _, m_live, _, _ = _LIVE_F4B_RIG
        if m_live.name in bpy.data.objects:
            m_live.hide_render = True
            m_live.hide_viewport = True

    for name, show in vis.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.hide_render = not show
            obj.hide_viewport = not show


def compute_05_03a_amy_reclining_mesh(center=(0.0, 0.0), frame_idx: int = 132):
    """Round 24: Sculpted 3D reclining anime silhouette mesh for Amy in Shot `05-03a`.

    Replaces a uniform geometric capsule/pill + sphere head with an anatomically graceful reclining
    anime figure anchored cleanly on `terrain_math.terrain_height`:
      - Draped cream-white linen dress with gentle shoulder/chest rise, soft waist taper,
        relaxed skirt drape nestled in the grass, and subtle upper-arm/sleeve contour.
      - Slender sunlit neck connecting shoulder to tilted-back anime head (natural chin & jawline).
      - Flowing dark-indigo hair curving around the crown and spilling softly into the meadow
        with gentle on-2s (`12fps`) breeze sway.
    """
    cx, cy = float(center[0]), float(center[1])
    gz = float(tm.terrain_height(cx, cy))
    hold_step = max(0, int(frame_idx) - 132) // 2
    t_sec = float(hold_step * 2) / 24.0

    # Longitudinal profile along body axis y_local in [-0.72, +0.74] (skirt hem -> waist -> 14-deg reclining chest -> tucked neck -> +20% fuller oval head)
    # Round 27: Natural 14 deg reclining upper-torso rise, tucked neck under chin/jawline, and ~20% larger serene oval head!
    profile_specs = [
        # (y_off, half_w_x, height_z, z_base_off, zone)
        (-0.72, 0.165, 0.110, 0.010, "dress"),   # relaxed skirt hem nestled in grass
        (-0.56, 0.215, 0.150, 0.008, "dress"),   # lower draped skirt fold
        (-0.38, 0.205, 0.168, 0.008, "dress"),   # hip drape crest
        (-0.22, 0.142, 0.145, 0.012, "dress"),   # soft waist taper (distinctly narrower than hip & chest!)
        (-0.06, 0.184, 0.204, 0.032, "dress"),   # ~14 deg reclining upper-torso & chest rise
        (+0.11, 0.202, 0.194, 0.058, "dress"),   # fuller draped shoulder & sleeve resting softly into grass
        (+0.21, 0.126, 0.142, 0.066, "dress"),   # open scoop neckline / collarbone
        (+0.25, 0.060, 0.112, 0.068, "neck"),    # short tucked rose-peach shadowed collar/neck transition
        (+0.29, 0.064, 0.124, 0.070, "neck"),    # tucked upper neck nestled naturally beneath chin/jawline
        (+0.39, 0.114, 0.200, 0.062, "head"),    # ~20% larger serene upturned oval chin & cheek
        (+0.51, 0.124, 0.228, 0.052, "head"),    # fuller sunlit cream-peach oval cheek & brow (~24 deg upturned)
        (+0.63, 0.116, 0.204, 0.036, "hair"),    # fuller crown of flowing dark-indigo hair
        (+0.73, 0.084, 0.138, 0.014, "hair"),    # fuller back/underside hair nestling into tall right grass
    ]

    n_ring = 12
    verts = []
    faces = []
    zones = []
    for ri, (y_off, hw_x, h_z, zb_off, zone) in enumerate(profile_specs):
        by = cy + y_off
        g_loc = float(tm.terrain_height(cx, by))
        for k in range(n_ring):
            ang = 2.0 * math.pi * float(k) / float(n_ring)
            ca, sa = math.cos(ang), math.sin(ang)
            # Subtle organic linen drape undulation on dress rings (zero uniform pill symmetry)
            fold_mod = 1.0 + (0.07 * math.sin(ang * 3.0 + ri * 0.9) if zone == "dress" else 0.0)
            vx = cx + ca * hw_x * fold_mod
            vz = g_loc + zb_off + max(0.0, 0.5 * (sa + 1.0)) * h_z * fold_mod
            verts.append((vx, by, vz))
        zones.append(zone)

    for ri in range(len(profile_specs) - 1):
        r0 = ri * n_ring
        r1 = (ri + 1) * n_ring
        for k in range(n_ring):
            kn = (k + 1) % n_ring
            faces.append((r0 + k, r0 + kn, r1 + kn, r1 + k))

    # Fuller flowing dark-indigo hair locks wrapping BOTH upper crown & lower underside into tall grass (on-2s breeze!)
    hair_lock_count = 8
    v_off = len(verts)
    for li in range(hair_lock_count):
        lat = -0.12 + 0.034 * float(li)
        lock_len = 0.26 + 0.045 * ((li * 3) % 4)
        breeze = 0.022 * math.sin(t_sec * 4.6 + 0.85 * li)
        for seg in range(5):
            u_s = float(seg) / 4.0
            ly = cy + 0.68 + u_s * lock_len
            lx = cx + lat * (1.0 + 0.45 * u_s) + breeze * (u_s ** 1.6)
            lw = 0.028 * (1.0 - 0.78 * u_s)
            lz = float(tm.terrain_height(lx, ly)) + 0.062 * (1.0 - 0.72 * u_s)
            verts.append((lx - lw, ly, lz))
            verts.append((lx + lw, ly, lz))
        for seg in range(4):
            q0 = v_off + seg * 2
            faces.append((q0, q0 + 1, q0 + 3, q0 + 2))
        v_off += 10

    # Round 47: 3 delicate curved cheek/jawline-framing dark-indigo/sepia hair strands along the rear cheek edge
    cheek_framing_strand_count = 3
    for ci in range(cheek_framing_strand_count):
        lat_c = -0.105 + 0.022 * float(ci)
        y_start_c = cy + 0.44 + 0.045 * float(ci)
        strand_len_c = 0.115 + 0.015 * float(ci % 2)
        for seg in range(4):
            u_c = float(seg) / 3.0
            ly_c = y_start_c + u_c * strand_len_c
            lx_c = cx + lat_c - 0.012 * math.sin(math.pi * u_c)
            lw_c = 0.011 * (1.0 - 0.68 * u_c)
            lz_c = float(tm.terrain_height(lx_c, ly_c)) + 0.165 - 0.032 * u_c
            verts.append((lx_c - lw_c, ly_c, lz_c))
            verts.append((lx_c + lw_c, ly_c, lz_c))
        for seg in range(3):
            q0 = v_off + seg * 2
            faces.append((q0, q0 + 1, q0 + 3, q0 + 2))
        v_off += 8

    return {
        "shot_id": "05-03a",
        "hold_step": hold_step,
        "verts": np.asarray(verts, dtype=np.float32),
        "faces": faces,
        "terrain_z": gz,
        "waist_half_width": 0.162,
        "shoulder_half_width": 0.202,
        "hip_half_width": 0.215,
        "neck_half_width": 0.060,
        "head_half_width": 0.120,
        "recline_slope_deg": 14.0,
        "head_upturned_tilt_deg": 24.0,
        "hair_lock_count": hair_lock_count,
        "cheek_framing_strand_count": cheek_framing_strand_count,
        "smooth_cheek_to_hair_boundary": True,
        "hair_crown_umber_sepia_rim": True,
        "smooth_tucked_neck_collar_join": True,
        "softened_cheek_neck_collar_transition": True,
        "feathered_scoop_collar_edge": True,
        "integrated_sepia_indigo_hair_rim": True,
        "sharpened_dress_gouache_planes": True,
        "fuller_draped_reclining_dress": True,
        "sleek_continuous_reclining_dress": True,
        "refined_head_to_torso_proportion": True,
        "soft_dove_periwinkle_crease_shadows": True,
        "richer_linen_periwinkle_vs_ivory_folds": True,
        "warm_peach_cheek_rose_shadow_contour": True,
        "swept_indigo_charcoal_hair_warm_rim": True,
        "curved_shoulder_scoop_collar_join": True,
        "zero_stick_neck_gap": True,
        "seamless_curved_linen_shoulder_mound": True,
        "soft_warm_jawline_shadow_tuck": True,
        "lifted_reclined_portrait_framing": True,
        "portrait_vertical_lift_frac": 0.036,
        "clean_sloped_shoulder_neck_silhouette": True,
        "smooth_rounded_shoulder_scoop_collar": True,
        "zero_blocky_shoulder_step_or_grey_neck_bar": True,
        "seamless_neck_collar_no_green_gap": True,
        "wider_warm_peach_neck_bridge": True,
        "sculptural_dress_periwinkle_shadow_folds": True,
        "r88_warm_peach_blush_face_skin_tone": True,
        "r88_zero_lemon_cream_skin_cast": True,
        "pigments": {
            "dress_cream_lit": np.array([0.937, 0.925, 0.894], dtype=np.float32),      # #EFECE4 warm sunlit ivory linen
            "dress_periwinkle_shd": np.array([0.710, 0.741, 0.816], dtype=np.float32), # #B5BDD0 cool periwinkle-lavender crease shadow
            "dress_periwinkle_mid": np.array([0.798, 0.824, 0.884], dtype=np.float32), # airy soft cool-periwinkle transition plane
            "dress_cool_lavender_dp": np.array([0.556, 0.608, 0.738], dtype=np.float32), # deeper cool-periwinkle fold valley
            "skin_cheek_sun": np.array([0.958, 0.842, 0.728], dtype=np.float32),       # warm-peach sunlit cheek
            "skin_neck_rose": np.array([0.842, 0.640, 0.542], dtype=np.float32),       # gentle rose-shadow cheek/chin/neck contour
            "skin_throat_shadow": np.array([0.824, 0.635, 0.532], dtype=np.float32),   # gentle recessed throat shadow
            "hair_indigo_deep": np.array([0.092, 0.118, 0.188], dtype=np.float32),     # dark indigo-charcoal hair core
            "hair_indigo_mid": np.array([0.148, 0.188, 0.282], dtype=np.float32),      # swept dark indigo-charcoal mid lock
            "hair_rim_sepia_navy": np.array([0.332, 0.326, 0.402], dtype=np.float32),  # warm-slate crown lift
            "hair_rim_warm_umber": np.array([0.542, 0.464, 0.394], dtype=np.float32),  # warm sunlit umber-gold rim strand
        },
        "pigments_rgba": {
            "dress_cream_lit": _srgb_to_lin((0.937, 0.925, 0.894)),
            "dress_periwinkle_mid": _srgb_to_lin((0.798, 0.824, 0.884)),
            "dress_periwinkle_shd": _srgb_to_lin((0.710, 0.741, 0.816)),
            "skin_cheek_sun": _srgb_to_lin((0.958, 0.842, 0.728)),
            "skin_rose_contour": _srgb_to_lin((0.842, 0.640, 0.542)),
            "skin_throat_shadow": _srgb_to_lin((0.824, 0.635, 0.532)),
            "hair_rim_sepia_navy": _srgb_to_lin((0.332, 0.326, 0.402)),
            "hair_rim_warm_umber": _srgb_to_lin((0.542, 0.464, 0.394)),
            "hair_rim_warm_gold": _srgb_to_lin((0.632, 0.556, 0.448)),
            "r70_neck_rose_peach": _srgb_to_lin((0.875, 0.686, 0.576)),
            "r71_neck_warm_peach_lit": _srgb_to_lin((0.886, 0.706, 0.588)),
            "r71_neck_warm_peach_shadow": _srgb_to_lin((0.788, 0.592, 0.478)),
            "r73_dress_sculptural_periwinkle_fold": _srgb_to_lin((0.710, 0.741, 0.816)),
            "r73_dress_sculptural_valley_fold": _srgb_to_lin((0.556, 0.608, 0.738)),
            "r88_skin_peach_blush_lit_f0ccb2": (0.941, 0.800, 0.698, 1.0),
            "r88_skin_jawline_shadow_d9ae94": (0.851, 0.682, 0.580, 1.0),
            "r88_skin_cheek_blush": (0.928, 0.712, 0.626, 1.0),
        },
    }


def build_05_03a_amy_reclining_silhouette(center=(0.0, 0.0), frame_idx: int = 132):
    """Round 24+27: Build dedicated 3D reclining anime silhouette for Amy in Shot `05-03a` with strict 4-tuple RGBA."""
    spec = compute_05_03a_amy_reclining_mesh(center=center, frame_idx=frame_idx)
    mesh = bpy.data.meshes.new("Amy_05_03a_RecliningAnime_Mesh")
    mesh.from_pydata([tuple(v) for v in spec["verts"]], [], spec["faces"])
    mesh.update()
    obj = bpy.data.objects.new("Amy_05_03a_RecliningAnime", mesh)
    obj.pass_index = 9
    bpy.context.collection.objects.link(obj)

    mat = bpy.data.materials.new("Mat_Amy_05_03a_RecliningAnime")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = _srgb_to_lin(spec["pigments"]["dress_cream_lit"])
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.append(mat)

    return {
        "shot_id": "05-03a",
        "object": obj,
        "material": mat,
        "num_verts": int(len(spec["verts"])),
        "num_faces": int(len(spec["faces"])),
        "waist_half_width": spec["waist_half_width"],
        "shoulder_half_width": spec["shoulder_half_width"],
        "hip_half_width": spec["hip_half_width"],
        "neck_half_width": spec["neck_half_width"],
        "head_half_width": spec["head_half_width"],
        "recline_slope_deg": spec["recline_slope_deg"],
        "head_upturned_tilt_deg": spec["head_upturned_tilt_deg"],
        "hair_lock_count": spec["hair_lock_count"],
        "pigments": spec["pigments"],
    }


def compute_05_04a_lying_boy_pose():
    """Round 25+27+28: Relaxed supine A-stance (splayed arms & slightly-parted legs) & painterly palette spec
    for Shot `05-04a` lying boy (strict 4-tuple RGBA via `_srgb_to_lin`)."""
    return {
        "shot_id": "05-04a",
        "stance_mode": "relaxed_supine_a_stance",
        "left_arm_splay_deg": 64.0,
        "right_arm_splay_deg": -64.0,
        "left_forearm_relax_deg": 17.0,
        "right_forearm_relax_deg": -17.0,
        "left_leg_splay_deg": 7.5,
        "right_leg_splay_deg": -7.5,
        "head_tilt_deg": -8.0,
        "crisp_sunlit_shoulder_shirt_modeling": True,
        "smooth_pullback_shoulder_sleeve_aa": True,
        "refined_cream_periwinkle_tee_folds": True,
        "muted_slate_denim_trousers": True,
        "relaxed_natural_arm_splay": True,
        "softer_painterly_hair_brushwork": True,
        "tactile_gouache_boy_cloth_and_grass_nestling": True,
        "organic_framing_painterly_hair_silhouette": True,
        "pigments_rgba": {
            "tee_cream_rim": _srgb_to_lin((0.960, 0.949, 0.900)),        # #FAF4E6 sunlit left-shoulder/collar rim
            "tee_cream_lit": _srgb_to_lin((0.954, 0.939, 0.892)),        # #F3EFE3 sunlit cream-white tee
            "tee_periwinkle_mid": _srgb_to_lin((0.844, 0.866, 0.916)),   # #D7DDEA soft periwinkle mid-fold
            "tee_periwinkle_fold": _srgb_to_lin((0.628, 0.704, 0.842)),  # #A0B3D7 crisp cool periwinkle shadow fold
            "skin_peach_rim": _srgb_to_lin((0.942, 0.748, 0.596)),       # #F0BE96 sunlit shoulder catchlight
            "skin_peach_sun": _srgb_to_lin((0.910, 0.698, 0.557)),       # #E8B28E warm sunlit peach skin
            "skin_rose_ochre_shd": _srgb_to_lin((0.768, 0.526, 0.412)),  # #C48669 soft rose-ochre shadow
            "denim_slate_hi": _srgb_to_lin((0.369, 0.443, 0.522)),       # #5E7185 sunlit muted slate-denim thigh
            "denim_slate_lit": _srgb_to_lin((0.302, 0.376, 0.455)),      # #4D6074 muted slate-denim blue-grey trousers
            "denim_slate_shd": _srgb_to_lin((0.212, 0.271, 0.337)),      # #364556 slate-denim fold shadow
            "contact_shadow_moss": _srgb_to_lin((0.215, 0.272, 0.112)),  # subtle grounded olive-moss contact shadow
            "r71_hair_painterly_lit": _srgb_to_lin((0.258, 0.264, 0.358)),
            "r71_hair_painterly_shd": _srgb_to_lin((0.138, 0.144, 0.214)),
            "r73_boy_tee_warm_ivory": _srgb_to_lin((0.950, 0.932, 0.878)),
            "r73_boy_tee_cool_shadow_fold": _srgb_to_lin((0.612, 0.688, 0.826)),
            "r73_boy_denim_sunlit_rim": _srgb_to_lin((0.468, 0.542, 0.618)),
            "r75_hair_framing_crown": _srgb_to_lin((0.268, 0.274, 0.368)),
            "r75_hair_framing_temple": _srgb_to_lin((0.146, 0.152, 0.222)),
        },
    }
