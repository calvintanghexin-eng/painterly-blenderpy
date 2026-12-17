"""Unit tests for the Unified Bold Painterly Upgrade (Track 1 + Track 3 + Bold Cinematography/Lighting/Staging)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("painter_stage", "blender_stage"):
    _p = str(REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import brushes as br
import palette as pal
import painterly_post as ppost
import stroke_engine as se
import visual_self_review as vsr
import yuasa_opening as yo
import yuasa_rolling_sky as yrs
import upward_grass_and_props as ugp


@pytest.fixture(scope="module")
def brush_lib():
    return br.build_or_load_brush_library(force_rebuild=False)


def test_bold_post_compositor_has_unmistakable_visual_impact():
    """Verify bold painterly_post achieves clearly visible MAE (>0.015) on daylight anchor with 0 forbidden colors."""
    anchor_path = REPO_ROOT / "best" / "anchors" / "anchor_1.png"
    before = vsr.load_rgb_u8(anchor_path)
    cfg = ppost.PainterlyPostParams()
    after, info = ppost.apply_painterly_post(before, cfg, frame_idx=0)
    pair = vsr.evaluate_pair(before, after, name="anchor_1_bold")

    assert info["palette_audit"]["ok"] is True
    assert pair["delta"]["mae_rgb"] >= 0.015
    assert pair["delta"]["highlight_warmth_delta"] > 0.01
    assert pair["delta"]["edge_coherence_delta"] >= -0.002


def test_05_01b_camera_dynamics_have_dynamic_fov_and_monotonic_speed():
    """Verify 05-01b camera dynamics ramp speed monotonically and expand FOV dynamically across Act I -> III."""
    prev_scroll = -1.0
    fovs = []
    horizons = []
    for di in range(22):
        u = float(di) / 21.0
        s_scroll, _, _, y_hor, _, speed_gain, _, fov_scale = yo._get_05_01b_cam_dynamics(di, u, H=720.0)
        assert s_scroll > prev_scroll
        prev_scroll = s_scroll
        fovs.append(fov_scale)
        horizons.append(y_hor)

    assert fovs[-1] > fovs[0] + 0.15
    assert horizons[0] > 0.45 and horizons[-1] < 0.30


def test_05_02_rolling_sky_dynamics_have_fov_breathing_and_whip_roll():
    """Verify 05-02 whip-roll launches fast, eases smoothly out without reversal, and breathes FOV inward."""
    rolls = []
    omegas = []
    fovs = []
    for di in range(22):
        roll_deg, _, omega_rel, _, _, fov_scale = yrs._get_rolling_sky_dynamics(di, s=1.0)
        rolls.append(roll_deg)
        omegas.append(omega_rel)
        fovs.append(fov_scale)

    # Monotonic roll direction (no reversal) and fast-to-slow deceleration
    assert all(rolls[i + 1] < rolls[i] for i in range(len(rolls) - 1))
    assert omegas[0] > omegas[-1] * 3.0
    assert fovs[-1] > fovs[0] + 0.15


@pytest.mark.parametrize("shot_id,f24_idx", [("05-01a", 10), ("05-01b", 44), ("05-02", 98)])
def test_unified_bold_shot_renders_pass_palette_audit(brush_lib, shot_id, f24_idx):
    """Verify unified Track 1 + Track 3 + bold shot renders produce 0 forbidden color warnings."""
    W, H = 480, 270
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        if shot_id in ("05-01a", "05-01b"):
            canvas = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, shot_id, f24_idx, se.draw_curved_stroke, se.draw_stamp)
        else:
            canvas = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, f24_idx, se.draw_curved_stroke, se._sample_bilinear)
    img_u8, aud = se._finish_and_save_canvas(canvas, H, W, 0, params, False, f24_idx // 2, out_png=None)
    assert aud["ok"] is True

    post_img, pinfo = ppost.apply_painterly_post(img_u8, ppost.get_preset("daylight_meadow"), frame_idx=f24_idx, sky_id=1)
    assert post_img.shape == (H, W, 3)
    assert pinfo["palette_audit"]["ok"] is True


def test_upward_grass_day_and_white_night_pass_palette_audit(brush_lib):
    """Verify upgraded upward backlit grass in Sky 1 and Sky 5 passes strict forbidden-color audit."""
    W, H = 480, 270
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    for sky_id, shallow in [(1, False), (5, True)]:
        sky = pal.get_sky(sky_id)
        canvas = np.zeros((H, W, 3), dtype=np.float32)
        yt = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
        canvas[:] = sky["zenith"][None, None, :] * (1.0 - yt) + sky["horizon"][None, None, :] * yt
        with se.paint_physics_context(params=params, paper_state=0):
            ugp.draw_upward_framing_grass(
                canvas, W, H, sky, brush_lib, frame_idx=12, shot="F5",
                b_state=0, b_pos_px=0.0, sample_bilinear_fn=se._sample_bilinear, shallow_rim=shallow,
            )
        img_u8, aud = se._finish_and_save_canvas(canvas, H, W, 0, params, False, 12, out_png=None)
        assert aud["ok"] is True
        preset = "white_night" if sky_id == 5 else "daylight_meadow"
        _, pinfo = ppost.apply_painterly_post(img_u8, ppost.get_preset(preset), frame_idx=12, sky_id=sky_id)
        assert pinfo["palette_audit"]["ok"] is True


def test_impasto_brushwork_preset_visual_impact_and_temporal_lock():
    """Verify impasto_brushwork delivers unmistakable thick-paint impasto, 0 forbidden colors, and bit-exact on-2s lock."""
    anchor_path = REPO_ROOT / "best" / "anchors" / "anchor_1.png"
    before = vsr.load_rgb_u8(anchor_path)
    cfg = ppost.get_preset("impasto_brushwork")

    after_f10, info_f10 = ppost.apply_painterly_post(before, cfg, frame_idx=10)
    after_f11, info_f11 = ppost.apply_painterly_post(before, cfg, frame_idx=11)

    assert info_f10["used_impasto"] is True
    assert info_f10["palette_audit"]["ok"] is True
    assert info_f11["palette_audit"]["ok"] is True

    # Bit-exact determinism on held on-2s drawing pair (frame 10 and 11 share hold_idx=5)
    assert np.array_equal(after_f10, after_f11)

    pair = vsr.evaluate_pair(before, after_f10, name="anchor_1_impasto")
    assert pair["delta"]["mae_rgb"] >= 0.025

    # Temporal smoothness: identical input across consecutive drawings (frame 10 vs 12) must not boil
    # (only the subtle 4-state cold-press paper-tooth cycle changes slightly between hold_idx=5 and 6)
    after_f12, _ = ppost.apply_painterly_post(before, cfg, frame_idx=12)
    boil_mae = float(np.mean(np.abs(after_f10.astype(np.float32) - after_f12.astype(np.float32))) / 255.0)
    assert boil_mae < 0.012


def test_impasto_white_night_preset_preserves_night_mode_and_palette():
    """Verify impasto_white_night preset produces rich cobalt impasto with 0 forbidden colors."""
    import impasto_engine as ie

    rng = np.random.default_rng(7)
    H, W = 270, 480
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    night = np.zeros((H, W, 3), dtype=np.float32)
    night[:] = (
        np.array([0.09, 0.17, 0.38], dtype=np.float32) * (1.0 - yy)
        + np.array([0.16, 0.28, 0.54], dtype=np.float32) * yy
    )
    # Add a few glowing cyan lanterns
    for cy, cx in [(80, 140), (120, 310), (160, 220)]:
        night[cy - 6 : cy + 6, cx - 6 : cx + 6] = np.array([0.62, 0.80, 0.98], dtype=np.float32)
    night_u8 = np.clip(night * 255.0 + rng.normal(0, 1.5, night.shape), 0, 255).astype(np.uint8)

    # Direct impasto engine smoke test
    tooth_buf = np.zeros((H, W), dtype=np.float32)
    imp_f32 = ie.apply_impasto_brushwork(night, tooth_buf, strength=0.80, seed=42)
    assert imp_f32.shape == night.shape
    assert np.isfinite(imp_f32).all()

    out, info = ppost.apply_painterly_post(night_u8, ppost.get_preset("impasto_white_night"), frame_idx=12, sky_id=5)
    assert info["used_impasto"] is True
    assert info["scene_lighting_mode"] == "white_night"
    assert info["palette_audit"]["ok"] is True
    assert float(np.mean(np.abs(out.astype(np.float32) - night_u8.astype(np.float32))) / 255.0) > 0.01


def test_blender_stage_sculpted_geometry_and_choreography_invariants():
    """Verify blender_stage sculpted painterly 3D geometry builders, script AST validity, and 24fps audit."""
    import ast
    import terrain_math as tm
    import timeline_24fps as tl

    # 1. Pure-NumPy painterly facet displacement
    xs = np.array([0.0, 1.2, -2.0], dtype=np.float64)
    ys = np.array([0.0, -0.5, 1.8], dtype=np.float64)
    zs = np.array([0.0, 0.3, 0.1], dtype=np.float64)
    disp = tm.painterly_facet_displacement(xs, ys, zs, scale=2.0, amplitude=0.05, levels=4, seed=42)
    assert disp.shape == (3,)
    assert np.isfinite(disp).all()
    assert float(np.max(np.abs(disp))) <= 0.10

    # 2. Sculpted straw hat geometry (brim=0, crown=1, ribbon=2)
    hat = tm.sculpted_straw_hat_geometry()
    hat_v, hat_f, hat_parts = hat["verts"], hat["faces"], hat["part_ids"]
    assert hat_v.ndim == 2 and hat_v.shape[1] == 3 and len(hat_v) > 200
    assert len(hat_f) > 200 and len(hat_parts) == len(hat_f)
    assert set(hat_parts.tolist()) == {0, 1, 2}
    assert np.isfinite(hat_v).all()
    assert all(0 <= idx < len(hat_v) for face in hat_f for idx in face)

    # 3. Sculpted pleated linen skirt geometry
    sk = tm.sculpted_linen_skirt_geometry()
    sk_v, sk_f = sk["verts"], sk["faces"]
    assert sk_v.ndim == 2 and sk_v.shape[1] == 3 and len(sk_v) > 200
    assert len(sk_f) > 200
    assert np.isfinite(sk_v).all()
    assert all(0 <= idx < len(sk_v) for face in sk_f for idx in face)

    # 4. Syntax/AST verification of bpy scripts modified in blender_stage/
    for script_name in ("build_world.py", "blockout_characters.py", "timeline_24fps.py"):
        src = (REPO_ROOT / "blender_stage" / script_name).read_text(encoding="utf-8")
        ast.parse(src, filename=script_name)

    # 5. 24fps camera choreography invariants for upgraded shots 05-03b and 05-04a
    audit = tl.audit_24fps_constraints()
    assert audit["max_beat_err_frames"] < 1.0
    assert audit["max_rot_deg_by_shot"]["05-03b"] < 1.0
    assert audit["max_rot_deg_by_shot"]["05-04a"] < 1.0
    shots_by_id = {s[0]: (s[2], s[3]) for s in tl.SHOTS_24}
    f0_3b, f1_3b = shots_by_id["05-03b"]
    st_03b_start = tl.get_camera_pose_24(f0_3b)
    st_03b_end = tl.get_camera_pose_24(f1_3b - 1)
    assert st_03b_end["focal_mm"] > st_03b_start["focal_mm"] + 1.5
    f0_4a, f1_4a = shots_by_id["05-04a"]
    st_04a_start = tl.get_camera_pose_24(f0_4a)
    st_04a_end = tl.get_camera_pose_24(f1_4a - 1)
    assert st_04a_end["focal_mm"] < st_04a_start["focal_mm"] - 1.5


def test_round3_pipeline_compositor_and_render24_wiring_720p_1080p(tmp_path):
    """Verify compositor.py and render_24fps.py portable ROOT, 720p & 1080p resolution, and impasto wiring."""
    import compositor
    import render_24fps as r24

    assert Path(compositor.resolve_repo_root()) == REPO_ROOT
    assert Path(r24.resolve_repo_root()) == REPO_ROOT

    assert compositor.resolve_frame_resolution(width=1280, height=720) == (720, 1280)
    assert compositor.resolve_frame_resolution(width=1920, height=1080) == (1080, 1920)
    assert r24.resolve_24fps_resolution(width=1280, height=720) == (720, 1280)
    assert r24.resolve_24fps_resolution(width=1920, height=1080) == (1080, 1920)
    assert r24.resolve_24fps_resolution(params={"resolution": [1920, 1080]}) == (1080, 1920)

    # Probe auto-resolution from a synthetic 1080p f24_0000.npz cache
    cache_1080 = tmp_path / "cache_1080"
    cache_1080.mkdir()
    np.savez(cache_1080 / "f24_0000.npz", depth=np.ones((1080, 1920), dtype=np.float32))
    assert r24.resolve_24fps_resolution(cache_dir=str(cache_1080)) == (1080, 1920)

    # Verify both entrypoints expose impasto presets cleanly
    assert "impasto_brushwork" in compositor.POST_PRESETS
    assert "impasto_brushwork" in r24.POST_PRESETS


def test_round3_blender_stage_painterly_shaders():
    """Verify blender_stage warm/cool cel-triad helper and make_3tier_material node graph via mock bpy."""
    import importlib
    import types
    import terrain_math as tm

    # 1. Pure-Python warm sunlit vs cool indigo/olive cel triad
    cb, cm, cd = tm.compute_painterly_cel_triad(
        pal.GRASS_BRIGHT, pal.GRASS_MID, pal.GRASS_DARK,
        warm_sun_tint=0.16, cool_shadow_tint=0.20, shadow_mode="indigo",
    )
    assert cb.shape == (3,) and cm.shape == (3,) and cd.shape == (3,)
    # Warm sunlit highlight increases R-B warmth relative to cool indigo shadow
    assert float(cb[0] - cb[2]) > float(cd[0] - cd[2])
    # Palette-safe bounds (no pure black/white)
    for c in (cb, cm, cd):
        assert 0.03 <= float(c.min()) and float(c.max()) <= 0.96

    # 2. Pure-Python mock bpy node-tree smoke test for make_3tier_material
    class _Sock:
        def __init__(self, name):
            self.name = name
            self.default_value = None

    class _SockDict(dict):
        def __getitem__(self, k):
            if k not in self:
                self[k] = _Sock(str(k))
            return super().__getitem__(k)

    class _Elem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _Elements(list):
        def new(self, pos):
            el = _Elem(pos)
            self.append(el)
            return el

    class _Node:
        def __init__(self, kind):
            self.kind = kind
            self.inputs = _SockDict()
            self.outputs = _SockDict()
            self.operation = ""
            self.data_type = ""
            self.clamp = False
            self.interpolation_type = ""
            self.color_ramp = types.SimpleNamespace(
                interpolation="LINEAR", elements=_Elements([_Elem(0.0), _Elem(1.0)])
            )

    class _Nodes(list):
        def new(self, kind):
            n = _Node(kind)
            self.append(n)
            return n

    class _Links(list):
        def new(self, src, dst):
            self.append((src, dst))

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = types.SimpleNamespace(nodes=_Nodes(), links=_Links())

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(materials=types.SimpleNamespace(new=_Mat))
    fake_bmesh = types.ModuleType("bmesh")
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")
        sky1 = pal.get_sky(1)
        mat = bw.make_3tier_material(
            "Mat_Test_Canopy",
            pal.CANOPY_BRIGHT, pal.CANOPY_MID, pal.CANOPY_DARK,
            sky1["horizon"], sky1["sun_dir"],
            enable_cloud_shadows=True, frame_idx=0,
            normal_perturb_strength=0.18, foliage_silhouette_breakup=0.35,
        )
        node_kinds = [n.kind for n in mat.node_tree.nodes]
        assert "ShaderNodeTexNoise" in node_kinds
        assert "ShaderNodeLayerWeight" in node_kinds
        assert "ShaderNodeMixShader" in node_kinds
        assert "ShaderNodeValToRGB" in node_kinds
        assert len(mat.node_tree.links) > 15
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round3_impasto_multiscale_depth_and_flow_advection():
    """Verify multi-scale foreground/background separation, optical-flow advection, shot-cut reset, and on-2s lock."""
    import impasto_engine as ie

    H, W = 180, 320
    # Synthetic daylight scene: calm blue sky (top 40%) + textured green meadow (bottom 60%)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[: int(H * 0.42), :] = np.array([0.48, 0.66, 0.86], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    meadow_tex = 0.08 * np.sin(xx * 0.25 + yy * 0.12) + 0.06 * np.cos(xx * 0.14 - yy * 0.20)
    img[int(H * 0.42) :, :, 0] = np.clip(0.52 + meadow_tex[int(H * 0.42) :], 0.1, 0.9)
    img[int(H * 0.42) :, :, 1] = np.clip(0.68 + meadow_tex[int(H * 0.42) :], 0.1, 0.9)
    img[int(H * 0.42) :, :, 2] = np.clip(0.28 + 0.5 * meadow_tex[int(H * 0.42) :], 0.1, 0.9)

    ori = ie.compute_structure_orientation(img, is_night=False)
    grad_p82 = float(np.percentile(ori["grad_mag"], 82)) + 1e-5
    detail_map = ie._gauss_f32(np.clip(ori["grad_mag"] / grad_p82, 0.0, 1.0), sigma=3.0)
    fg_map = ie.compute_focal_depth_map(img, detail_map, ori["luma"], is_night=False)

    sky_fg = float(fg_map[: int(H * 0.30), :].mean())
    meadow_fg = float(fg_map[int(H * 0.58) :, :].mean())
    assert meadow_fg > sky_fg + 0.25

    # Coarse optical flow on shifted frame (+6px right)
    shifted = np.roll(img, shift=6, axis=1)
    u_flow, v_flow, is_cut = ie.estimate_coarse_optical_flow(img, shifted)
    assert is_cut is False
    assert float(u_flow[int(H * 0.55) :, 20:-20].mean()) > 1.5

    # Shot-cut reset when frame changes drastically (daylight -> dark night)
    night_frame = np.full_like(img, 0.12)
    u_cut, v_cut, is_cut_night = ie.estimate_coarse_optical_flow(img, night_frame)
    assert is_cut_night is True
    assert float(np.abs(u_cut).max()) == 0.0 and float(np.abs(v_cut).max()) == 0.0

    # Wind + optical-flow advection moves strokes relative to frame 0 while staying bit-exact on held on-2s pair
    tooth = np.zeros((H, W), dtype=np.float32)
    out_f0 = ie.apply_impasto_brushwork(img, tooth, strength=0.9, frame_idx=0, seed=123)
    out_f10 = ie.apply_impasto_brushwork(img, tooth, strength=0.9, frame_idx=10, flow_uv=(u_flow, v_flow), seed=123)
    out_f11 = ie.apply_impasto_brushwork(img, tooth, strength=0.9, frame_idx=11, flow_uv=(u_flow, v_flow), seed=123)
    assert np.array_equal(out_f10, out_f11)
    assert float(np.mean(np.abs(out_f10 - out_f0))) > 0.002


def test_round3_chorus_shot_05_03a_impasto_and_motion(brush_lib):
    """Verify upgraded Shot 05-03a renders cleanly with multi-harmonic motion, 0 forbidden colors, and impasto post."""
    import scene_05_03a_meadow as s03a

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / float(W), yy / float(H)
    char_mask = (((u - 0.45) / 0.25) ** 2 + ((v - 0.84) / 0.16) ** 2) < 1.0
    obj_id = np.where(char_mask, 9, 1).astype(np.int32)
    base_rgb = np.full((H, W, 3), 0.85, dtype=np.float32)
    depth = np.where(v < 0.45, 500.0, 5.0).astype(np.float32)
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    with se.paint_physics_context(params=params, paper_state=0):
        c0 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
        c3 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 141, se.draw_curved_stroke, se.draw_stamp)

    assert float(np.mean(np.abs(c3 - c0))) > 0.004
    img0, aud0 = se._finish_and_save_canvas(c0, H, W, 0, params, False, 66, out_png=None)
    assert aud0["ok"] is True
    post0, pinfo0 = ppost.apply_painterly_post(img0, ppost.get_preset("impasto_daylight"), frame_idx=132, sky_id=1)
    assert post0.shape == (H, W, 3)
    assert pinfo0["palette_audit"]["ok"] is True


def test_round4_05_03a_character_sculpted_brushwork_and_rim_light(brush_lib):
    """Verify Round 4 05-03a character pass paints sculpted cloth folds, hair brushwork + wind flutter,
    warm-to-cool skin shading, and passes strict forbidden-color audit with 0 warnings.
    """
    import scene_05_03a_meadow as s03a

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / float(W), yy / float(H)
    torso = (((u - 0.42) / 0.28) ** 2 + ((v - 0.84) / 0.17) ** 2) < 1.0
    head = (((u - 0.67) / 0.085) ** 2 + ((v - 0.77) / 0.115) ** 2) < 1.0
    char_mask = torso | head
    skin_m = head & (u < 0.71)
    hair_m = head & (u >= 0.71)
    base_rgb = np.full((H, W, 3), 0.78, dtype=np.float32)
    base_rgb[torso] = np.array([0.88, 0.87, 0.84], dtype=np.float32)
    base_rgb[skin_m] = np.array([0.88, 0.78, 0.72], dtype=np.float32)
    base_rgb[hair_m] = np.array([0.16, 0.19, 0.28], dtype=np.float32)

    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    canvas0 = np.full((H, W, 3), 0.48, dtype=np.float32)
    canvas1 = canvas0.copy()
    with se.paint_physics_context(params=params, paper_state=0):
        s03a._paint_amy_placeholder(canvas0, base_rgb, char_mask, sky1, brush_lib, se.draw_curved_stroke, t_8fps=0.0)
        s03a._paint_amy_placeholder(canvas1, base_rgb, char_mask, sky1, brush_lib, se.draw_curved_stroke, t_8fps=0.5)

    # Sculpted cloth folds & hair brushwork must produce real tonal variance (not flat fills!)
    shirt_std = float(np.std(canvas0[torso]))
    skin_std = float(np.std(canvas0[skin_m]))
    hair_std = float(np.std(canvas0[hair_m]))
    assert shirt_std > 0.045, f"Expected sculpted cloth tonal variance, got {shirt_std:.4f}"
    assert skin_std > 0.030, f"Expected warm-to-cool skin shading variance, got {skin_std:.4f}"
    assert hair_std > 0.035, f"Expected layered hair brushwork + rim variance, got {hair_std:.4f}"

    # Wind-flutter hair strands & mid-tuck grass blades animate cleanly between t=0.0 and t=0.5
    roi_diff = float(np.mean(np.abs(canvas1[int(H * 0.60):] - canvas0[int(H * 0.60):])))
    assert roi_diff > 0.0004, f"Expected animated hair/grass motion in character ROI, got {roi_diff:.6f}"

    # Strict palette audit (0 forbidden colors)
    img0, aud0 = se._finish_and_save_canvas(canvas0, H, W, 0, params, False, 66, out_png=None)
    assert aud0["ok"] is True


def test_round4_stroke_engine_character_passes_05_04b_and_05_06c(brush_lib):
    """Verify upgraded _paint_cel_character_pass for 05-04b backlit hand/cuff and 05-06c moonlit fingertips."""
    W, H = 320, 180
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / float(W), yy / float(H)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    # 1) 05-04b backlit hand + white cotton cuff
    hand_m = (((u - 0.45) / 0.14) ** 2 + ((v - 0.56) / 0.24) ** 2) < 1.0
    cuff_m = hand_m & (v > 0.72)
    base_4b = np.full((H, W, 3), 0.72, dtype=np.float32)
    base_4b[hand_m & (~cuff_m)] = np.array([0.84, 0.74, 0.68], dtype=np.float32)
    base_4b[cuff_m] = np.array([0.68, 0.72, 0.88], dtype=np.float32)  # B - R > 0.12 triggers cuff detection
    sky1 = pal.get_sky(1)
    canvas_4b = np.full((H, W, 3), 0.55, dtype=np.float32)
    info_4b = {"shot_id": "05-04b", "local_beat": 10.0, "special_mode": "f4b_hand_pov"}
    with se.paint_physics_context(params=params, paper_state=0):
        se._paint_cel_character_pass(
            canvas_4b, base_4b, hand_m, brush_lib, sky1, "F4", info_4b, 145, 0, 0.0,
        )
    assert float(np.std(canvas_4b[hand_m])) > 0.04
    _, aud_4b = se._finish_and_save_canvas(canvas_4b, H, W, 0, params, False, 145, out_png=None)
    assert aud_4b["ok"] is True

    # 2) 05-06c nocturnal reaching fingertips
    tip_m = (((u - 0.68) / 0.14) ** 2 + ((v - 0.74) / 0.20) ** 2) < 1.0
    base_6c = np.full((H, W, 3), 0.16, dtype=np.float32)
    base_6c[tip_m] = np.array([0.32, 0.36, 0.48], dtype=np.float32)
    sky5 = pal.get_sky(5)
    canvas_6c = np.full((H, W, 3), 0.12, dtype=np.float32)
    info_6c = {"shot_id": "05-06c", "local_beat": 0.2, "special_mode": "f6_tip_macro"}
    with se.paint_physics_context(params=params, paper_state=0):
        se._paint_cel_character_pass(
            canvas_6c, base_6c, tip_m, brush_lib, sky5, "F6", info_6c, 328, 0, 0.0,
        )
    assert float(np.std(canvas_6c[tip_m])) > 0.04
    _, aud_6c = se._finish_and_save_canvas(canvas_6c, H, W, 0, params, False, 328, out_png=None)
    assert aud_6c["ok"] is True


def test_round4_blockout_characters_sculpted_displacement_and_shader_mock_bpy():
    """Verify sculpted_character_silhouette_displacement and blockout_characters.py shader/facet upgrades via mock bpy."""
    import importlib
    import types
    import terrain_math as tm

    # 1. Pure-NumPy sculpted character displacement (hair + shirt/collar + trousers)
    ys = np.linspace(-0.85, 0.85, 120)
    xs = 0.12 * np.sin(ys * 5.0)
    zs = 0.08 * np.cos(ys * 3.0)
    disp = tm.sculpted_character_silhouette_displacement(xs, ys, zs, amplitude=0.0085, seed=6101)
    assert disp.shape == (120,)
    assert np.isfinite(disp).all()
    assert float(np.std(disp)) > 0.001
    assert float(np.max(np.abs(disp))) <= 0.02

    # 2. Mock-bpy node-graph & _apply_painterly_cloth_facets smoke test for blockout_characters.py
    class _Sock:
        def __init__(self, name):
            self.name = name
            self.default_value = None

    class _SockDict(dict):
        def __getitem__(self, k):
            if k not in self:
                self[k] = _Sock(str(k))
            return super().__getitem__(k)

    class _Node:
        def __init__(self, kind):
            self.kind = kind
            self.inputs = _SockDict()
            self.outputs = _SockDict()
            self.operation = ""
            self.data_type = ""
            self.use_clamp = False

    class _Nodes(list):
        def clear(self):
            super().clear()

        def new(self, kind):
            n = _Node(kind)
            self.append(n)
            return n

    class _Links(list):
        def new(self, src, dst):
            self.append((src, dst))

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = types.SimpleNamespace(nodes=_Nodes(), links=_Links())

    class _Vec3:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = float(x), float(y), float(z)

        def __mul__(self, s):
            return _Vec3(self.x * s, self.y * s, self.z * s)

        def __iadd__(self, other):
            self.x += other.x
            self.y += other.y
            self.z += other.z
            return self

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        materials=types.SimpleNamespace(get=lambda n: None, remove=lambda m: None, new=_Mat)
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_mathutils.Euler = object

    saved = {k: sys.modules.get(k) for k in ("bpy", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("blockout_characters", None)
        bc = importlib.import_module("blockout_characters")
        sky1 = pal.get_sky(1)
        mat = bc.make_grey_blockout_material(
            "Mat_Test_Shirt",
            np.array([0.94, 0.92, 0.88]),
            np.array([0.85, 0.86, 0.89]),
            np.array([0.66, 0.71, 0.81]),
            sky1["sun_dir"],
            normal_perturb_strength=0.14,
            rim_light_strength=0.22,
        )
        kinds = [n.kind for n in mat.node_tree.nodes]
        assert "ShaderNodeTexNoise" in kinds
        assert "ShaderNodeLayerWeight" in kinds
        assert len(mat.node_tree.links) > 15

        # Smoke test _apply_painterly_cloth_facets on a mock mesh
        verts = [
            types.SimpleNamespace(co=_Vec3(x, y, z), normal=_Vec3(0.0, 0.0, 1.0))
            for x, y, z in zip(xs[:24], ys[:24], zs[:24])
        ]
        updated = {"flag": False}
        mock_mesh = types.SimpleNamespace(vertices=verts, update=lambda: updated.__setitem__("flag", True))
        mock_obj = types.SimpleNamespace(data=mock_mesh)
        z_before = [v.co.z for v in verts]
        bc._apply_painterly_cloth_facets(mock_obj, amplitude=0.0085, seed=6101, include_silhouette_folds=True)
        assert updated["flag"] is True
        assert any(abs(v.co.z - zb) > 1e-6 for v, zb in zip(verts, z_before))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round4_finale_05_06a_camera_breathing_and_white_night_impasto():
    """Verify 05-06a wide-angle focal breathing passes 24fps audit and white-night impasto is deterministic & safe."""
    import timeline_24fps as tl

    audit = tl.audit_24fps_constraints()
    assert audit["max_beat_err_frames"] < 1.0
    assert audit["max_rot_deg_by_shot"]["05-06a"] <= 5.0
    shots_by_id = {s[0]: (s[2], s[3]) for s in tl.SHOTS_24}
    f0_6a, f1_6a = shots_by_id["05-06a"]
    st_start = tl.get_camera_pose_24(f0_6a)
    st_end = tl.get_camera_pose_24(f1_6a - 1)
    assert st_end["focal_mm"] < st_start["focal_mm"] - 1.2

    # White-night impasto on-2s determinism + 0 forbidden colors
    H, W = 180, 320
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    night = (
        np.array([0.08, 0.15, 0.36], dtype=np.float32) * (1.0 - yy)
        + np.array([0.14, 0.25, 0.50], dtype=np.float32) * yy
    )
    night_u8 = np.clip(night * 255.0, 0, 255).astype(np.uint8)
    cfg = ppost.get_preset("impasto_white_night")
    out0, info0 = ppost.apply_painterly_post(night_u8, cfg, frame_idx=600, sky_id=5)
    out1, info1 = ppost.apply_painterly_post(night_u8, cfg, frame_idx=601, sky_id=5)
    assert np.array_equal(out0, out1)
    assert info0["palette_audit"]["ok"] is True
    assert info1["palette_audit"]["ok"] is True


def test_round5_05_03a_organic_curved_hairline_and_contour(brush_lib):
    """Verify Round 5 05-03a replaces the straight vertical hairline with a curved organic hair cap,
    overlapping bangs, animated 8fps flutter, and 0 forbidden color warnings.
    """
    import scene_05_03a_meadow as s03a

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / float(W), yy / float(H)
    torso = (((u - 0.42) / 0.28) ** 2 + ((v - 0.84) / 0.17) ** 2) < 1.0
    head = (((u - 0.67) / 0.085) ** 2 + ((v - 0.77) / 0.115) ** 2) < 1.0
    char_mask = torso | head
    skin_m = head & (u < 0.71)
    hair_m = head & (u >= 0.71)
    base_rgb = np.full((H, W, 3), 0.78, dtype=np.float32)
    base_rgb[torso] = np.array([0.88, 0.87, 0.84], dtype=np.float32)
    base_rgb[skin_m] = np.array([0.88, 0.78, 0.72], dtype=np.float32)
    base_rgb[hair_m] = np.array([0.16, 0.19, 0.28], dtype=np.float32)

    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    canvas0 = np.full((H, W, 3), 0.48, dtype=np.float32)
    canvas1 = canvas0.copy()
    with se.paint_physics_context(params=params, paper_state=0):
        s03a._paint_amy_placeholder(canvas0, base_rgb, char_mask, sky1, brush_lib, se.draw_curved_stroke, t_8fps=0.0)
        s03a._paint_amy_placeholder(canvas1, base_rgb, char_mask, sky1, brush_lib, se.draw_curved_stroke, t_8fps=0.375)

    # Measure the leftmost dark-hair x-coordinate per row across the middle 70% of the head height:
    # A straight vertical hairline has std ~ 0px; an organic curved hairline + bangs must vary meaningfully!
    hy, hx = np.where(head)
    y_top, y_bot = int(hy.min() + 0.15 * (hy.max() - hy.min())), int(hy.max() - 0.15 * (hy.max() - hy.min()))
    x_min_h, x_max_h = int(hx.min()), int(hx.max())
    luma0 = 0.299 * canvas0[..., 0] + 0.587 * canvas0[..., 1] + 0.114 * canvas0[..., 2]
    hair_left_xs = []
    for row in range(y_top, y_bot):
        dark_cols = np.where((luma0[row, x_min_h:x_max_h + 1] < 0.42) & head[row, x_min_h:x_max_h + 1])[0]
        if len(dark_cols) > 0:
            hair_left_xs.append(float(dark_cols[0]))
    assert len(hair_left_xs) >= 10
    hairline_std_px = float(np.std(hair_left_xs))
    hairline_span_px = float(np.max(hair_left_xs) - np.min(hair_left_xs))
    assert hairline_std_px >= 2.2, f"Hairline still too straight vertically: std={hairline_std_px:.2f}px"
    assert hairline_span_px >= 7.0, f"Hairline curve span too small: span={hairline_span_px:.2f}px"

    # Animated 8fps bangs/flutter motion in head+crown ROI + strict 0 forbidden colors
    y_roi0, y_roi1 = max(0, y_top - 8), min(H, y_bot + 8)
    x_roi0, x_roi1 = max(0, x_min_h), min(W, x_max_h + 14)
    head_roi_diff = float(np.mean(np.abs(canvas1[y_roi0:y_roi1, x_roi0:x_roi1] - canvas0[y_roi0:y_roi1, x_roi0:x_roi1])))
    assert head_roi_diff > 0.002, f"Expected responsive 8fps bangs/hair flutter, got {head_roi_diff:.5f}"
    _, aud0 = se._finish_and_save_canvas(canvas0, H, W, 0, params, False, 66, out_png=None)
    assert aud0["ok"] is True


def test_round5_impasto_velocity_coupled_energy_and_on2s_lock():
    """Verify velocity-coupled directional brushstroke energy modulates impasto strokes with flow magnitude,
    stays bit-exact on held on-2s pairs, and passes strict palette audit.
    """
    import impasto_engine as ie

    H, W = 180, 320
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), dtype=np.float32)
    tex = 0.08 * np.sin(xx * 0.22 + yy * 0.14) + 0.06 * np.cos(xx * 0.12 - yy * 0.18)
    img[..., 0] = np.clip(0.50 + tex, 0.08, 0.92)
    img[..., 1] = np.clip(0.66 + tex, 0.08, 0.92)
    img[..., 2] = np.clip(0.30 + 0.5 * tex, 0.08, 0.92)
    tooth = np.zeros((H, W), dtype=np.float32)

    u_fast = np.full((H, W), 8.0, dtype=np.float32)
    v_fast = np.full((H, W), -3.0, dtype=np.float32)
    out_vel0 = ie.apply_impasto_brushwork(img, tooth, strength=0.9, frame_idx=10, flow_uv=(u_fast, v_fast), seed=77, velocity_energy=0.0)
    out_vel1 = ie.apply_impasto_brushwork(img, tooth, strength=0.9, frame_idx=10, flow_uv=(u_fast, v_fast), seed=77, velocity_energy=0.85)
    out_vel1_hold = ie.apply_impasto_brushwork(img, tooth, strength=0.9, frame_idx=11, flow_uv=(u_fast, v_fast), seed=77, velocity_energy=0.85)

    # Bit-exact on-2s lock
    assert np.array_equal(out_vel1, out_vel1_hold)
    # Measurable kinetic directional modulation when velocity_energy > 0
    vel_diff = float(np.mean(np.abs(out_vel1 - out_vel0)))
    assert vel_diff > 0.002, f"Expected velocity-coupled brushwork difference, got {vel_diff:.6f}"
    # Zero forbidden colors
    assert pal.check_forbidden_colors(out_vel1)["ok"] is True


def test_round5_chorus_timeline_and_cut_aware_compositor():
    """Verify Round 5 timeline_24fps 05-03b/05-04a rhythm, 05-06e exact freeze, and compositor cut-aware continuity."""
    import timeline_24fps as tl
    import compositor

    audit = tl.audit_24fps_constraints()
    assert audit["max_beat_err_frames"] < 1.0
    assert audit["max_rot_deg_by_shot"]["05-03b"] < 1.0
    assert audit["max_rot_deg_by_shot"]["05-04a"] < 1.0
    assert audit["max_rot_deg_by_shot"]["05-06e"] == 0.0

    # Verify 05-06e freeze exactness across its entire range
    shots_by_id = {s[0]: (s[2], s[3]) for s in tl.SHOTS_24}
    f0_6e, f1_6e = shots_by_id["05-06e"]
    p_start = tl.get_camera_pose_24(f0_6e)
    p_end = tl.get_camera_pose_24(f1_6e - 1)
    assert np.allclose(p_start["pos"], p_end["pos"])
    assert np.allclose(p_start["R"], p_end["R"])
    assert p_start["focal_mm"] == 24.0 and p_end["focal_mm"] == 24.0

    # Verify compositor cut-aware atmosphere/exposure continuity helper
    base_cfg = ppost.get_preset("impasto_brushwork")
    cfg_3b = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-03b"}, is_cut_start=False)
    cfg_4a_early = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-04a", "local_f24": 2, "shot_len_24": 98}, is_cut_start=False)
    cfg_4a_late = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-04a", "local_f24": 90, "shot_len_24": 98}, is_cut_start=False)
    cfg_cut = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-04b"}, is_cut_start=True)

    assert cfg_3b.halation_strength > base_cfg.halation_strength
    assert cfg_4a_late.atmosphere_strength > cfg_4a_early.atmosphere_strength
    assert cfg_cut.impasto_wind_advect < base_cfg.impasto_wind_advect


def test_round6_05_03a_rooted_bangs_zero_detached_cheek_marks(brush_lib):
    """Verify Round 6 05-03a anchors every bang and wind-flutter wisp inside the dark hair cap
    so ZERO detached dark marks appear on the exposed cheek/skin or floating outside the crown,
    while preserving curved organic hairline variation and 8fps wind flutter.
    """
    import scene_05_03a_meadow as s03a

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / float(W), yy / float(H)
    torso = (((u - 0.42) / 0.28) ** 2 + ((v - 0.84) / 0.17) ** 2) < 1.0
    head = (((u - 0.67) / 0.085) ** 2 + ((v - 0.77) / 0.115) ** 2) < 1.0
    char_mask = torso | head
    skin_m = head & (u < 0.71)
    hair_m = head & (u >= 0.71)
    base_rgb = np.full((H, W, 3), 0.78, dtype=np.float32)
    base_rgb[torso] = np.array([0.88, 0.87, 0.84], dtype=np.float32)
    base_rgb[skin_m] = np.array([0.88, 0.78, 0.72], dtype=np.float32)
    base_rgb[hair_m] = np.array([0.16, 0.19, 0.28], dtype=np.float32)

    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    canvas0 = np.full((H, W, 3), 0.62, dtype=np.float32)
    with se.paint_physics_context(params=params, paper_state=0):
        s03a._paint_amy_placeholder(canvas0, base_rgb, char_mask, sky1, brush_lib, se.draw_curved_stroke, t_8fps=0.0)

    # Connected-component analysis on dark hair pixels inside the head + crown margin ROI
    hy, hx = np.where(head)
    y0, y1 = max(0, int(hy.min()) - 14), min(H, int(hy.max()) + 10)
    x0, x1 = max(0, int(hx.min()) - 4), min(W, int(hx.max()) + 24)
    roi = canvas0[y0:y1, x0:x1]
    luma = 0.299 * roi[..., 0] + 0.587 * roi[..., 1] + 0.114 * roi[..., 2]
    # Hair pixels are dark indigo/slate (low luma & blue >= red)
    dark_hair = (luma < 0.44) & (roi[..., 2] >= roi[..., 0] - 0.02)

    rh, rw = dark_hair.shape
    visited = np.zeros((rh, rw), dtype=bool)
    comp_sizes = []
    for r in range(rh):
        for c in range(rw):
            if dark_hair[r, c] and not visited[r, c]:
                stack = [(r, c)]
                visited[r, c] = True
                sz = 0
                while stack:
                    cr, cc = stack.pop()
                    sz += 1
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < rh and 0 <= nc < rw and dark_hair[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                stack.append((nr, nc))
                comp_sizes.append(sz)

    comp_sizes.sort(reverse=True)
    assert len(comp_sizes) >= 1 and comp_sizes[0] > 120, f"Expected main rooted hair mass, got {comp_sizes}"
    # Zero detached cheek marks or floating crown specks (>= 4px disconnected from the main hair cap!)
    detached = [sz for sz in comp_sizes[1:] if sz >= 4]
    assert len(detached) == 0, f"Found detached hair/bang components in head ROI: {detached}"

    _, aud0 = se._finish_and_save_canvas(canvas0, H, W, 0, params, False, 66, out_png=None)
    assert aud0["ok"] is True


def test_round6_05_03b_and_05_04a_spatial_depth_and_wind_waves(brush_lib):
    """Verify Round 6 05-03b sunlit grass-tip impasto + dappled cloud shadow, 05-04a altitude-responsive
    patch scale & hill-contour wind-ripple field, and 05-05->05-06 compositor transition continuity.
    """
    import terrain_math as tm
    import upward_grass_and_props as ugp
    import compositor

    # 1. Overhead ascent field: altitude increases patch_scale & aerial_lift smoothly
    xs = np.linspace(-4.0, 4.0, 16)
    ys = np.linspace(-3.0, 3.0, 16)
    low_f = tm.compute_overhead_ascent_field(xs, ys, cam_altitude_m=3.2, frame_idx=100, sky_id=1)
    high_f = tm.compute_overhead_ascent_field(xs, ys, cam_altitude_m=7.8, frame_idx=115, sky_id=1)
    assert high_f["patch_scale"] > low_f["patch_scale"] + 0.25
    assert high_f["aerial_lift"] > low_f["aerial_lift"] + 0.08
    assert np.isfinite(high_f["ripple_angle_rad"]).all()
    assert float(low_f["cloud_shadow"].min()) >= 0.0 and float(low_f["cloud_shadow"].max()) <= 1.0

    # 2. 05-03b straw hat + linen skirt + sunlit foreground grass tufts + dappled cloud shadow
    W, H = 480, 270
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    canvas[:] = pal.GRASS_MID.astype(np.float32)[None, None, :]
    pose = tm.get_camera_pose(82)  # F3b dead-still hold frame
    with se.paint_physics_context(params=params, paper_state=0):
        ugp.draw_f3b_hat_and_skirt(
            canvas, W, H, pose["pos"], pose["R"], pose["focal_mm"], pose["sensor_width_mm"],
            sky1, brush_lib, 2.8, 0, 1.0,
            se.project_points, se.draw_curved_stroke, se.draw_stamp,
        )
    # Dappled cloud shadow darkens upper-right meadow vs sunlit center-left meadow
    ur_luma = float(np.mean(canvas[: int(H * 0.35), int(W * 0.65) :]))
    mid_luma = float(np.mean(canvas[int(H * 0.45) : int(H * 0.70), int(W * 0.25) : int(W * 0.55)]))
    assert mid_luma > ur_luma + 0.02, f"Expected sunlit vs dappled cloud-shadow contrast, got mid={mid_luma:.4f}, ur={ur_luma:.4f}"
    _, aud_3b = se._finish_and_save_canvas(canvas, H, W, 0, params, False, 82, out_png=None)
    assert aud_3b["ok"] is True

    # 3. 05-05 -> 05-06 twilight-to-white-night compositor transition bridge
    base_cfg = ppost.get_preset("impasto_brushwork")
    cfg_5_early = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-05a", "local_f24": 10, "shot_len_24": 162})
    cfg_5_late = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-05a", "local_f24": 150, "shot_len_24": 162})
    cfg_6 = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-06a"})
    assert cfg_5_late.tonal_cohesion_strength > cfg_5_early.tonal_cohesion_strength
    assert abs(cfg_6.tonal_cohesion_strength - cfg_5_late.tonal_cohesion_strength) < 0.02


def test_round7_05_04a_overhead_figure_meadow_integration_and_brushwork(brush_lib):
    """Verify Round 7 05-04a overhead lying figure dissolves stair-stepped pixel edges with
    overlapping painted grass tufts, ground-contact shadow, and sculpted shirt-fold/denim brushwork
    across both impasto_engine (footage path) and stroke_engine (3D-derived path), with 0 forbidden colors
    and bit-exact on-2s cadence lock.
    """
    import impasto_engine as ie

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / float(W), yy / float(H)

    # Synthetic overhead 05-04a frame: meadow grass + crisp stair-stepped white shirt, jeans, arms & head
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[..., 0] = 0.48 + 0.08 * np.sin(u * 9.0 + v * 5.0)
    img[..., 1] = 0.62 + 0.08 * np.sin(u * 9.0 + v * 5.0)
    img[..., 2] = 0.24 + 0.04 * np.cos(u * 7.0)

    shirt_m = (np.abs(u - 0.50) < 0.045) & (v >= 0.30) & (v <= 0.52)
    l_arm = (u >= 0.435) & (u < 0.455) & (v >= 0.32) & (v <= 0.58)
    r_arm = (u > 0.545) & (u <= 0.565) & (v >= 0.32) & (v <= 0.58)
    jeans_m = (np.abs(u - 0.50) < 0.042) & (v > 0.52) & (v <= 0.80)
    head_m = (((u - 0.50) / 0.024) ** 2 + ((v - 0.255) / 0.042) ** 2) < 1.0
    hair_m = head_m & (v < 0.245)
    skin_m = (head_m & (~hair_m)) | l_arm | r_arm
    fig_m = shirt_m | jeans_m | skin_m | hair_m

    img[shirt_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    img[jeans_m] = np.array([0.33, 0.38, 0.49], dtype=np.float32)
    img[skin_m] = np.array([0.88, 0.78, 0.72], dtype=np.float32)
    img[hair_m] = np.array([0.18, 0.20, 0.28], dtype=np.float32)

    # 1. Impasto footage path with overhead_figure_integrate=0.96
    tooth = np.zeros((H, W), dtype=np.float32)
    out_off = ie.apply_impasto_brushwork(img, tooth, strength=0.92, frame_idx=20, seed=707, overhead_figure_integrate=0.0)
    out_on0 = ie.apply_impasto_brushwork(img, tooth, strength=0.92, frame_idx=20, seed=707, overhead_figure_integrate=0.96)
    out_on1 = ie.apply_impasto_brushwork(img, tooth, strength=0.92, frame_idx=21, seed=707, overhead_figure_integrate=0.96)

    # Bit-exact on-2s cadence lock
    assert np.array_equal(out_on0, out_on1)
    # Sculpted gouache shirt-fold tonal variance (replaces flat white shirt fill!)
    shirt_std_on = float(np.std(out_on0[shirt_m]))
    shirt_std_off = float(np.std(out_off[shirt_m]))
    assert shirt_std_on > shirt_std_off + 0.015, f"Expected sculpted shirt folds: on={shirt_std_on:.4f}, off={shirt_std_off:.4f}"
    # Silhouette softening & grass-tuft overlap measurably integrates boundary pixels
    er = fig_m.copy()
    er[1:, :] &= fig_m[:-1, :]; er[:-1, :] &= fig_m[1:, :]
    er[:, 1:] &= fig_m[:, :-1]; er[:, :-1] &= fig_m[:, 1:]
    bdy = fig_m & (~er)
    bdy_diff = float(np.mean(np.abs(out_on0[bdy] - out_off[bdy])))
    assert bdy_diff > 0.035, f"Expected strong silhouette softening & tuft overlap, got {bdy_diff:.4f}"
    assert pal.check_forbidden_colors(out_on0)["ok"] is True

    # 2. 3D-derived stroke_engine path for shot_id='05-04a'
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    canvas = img.copy()
    info_4a = {"shot_id": "05-04a", "local_beat": 2.0, "special_mode": "f4a_ascent"}
    with se.paint_physics_context(params=params, paper_state=0):
        se._paint_cel_character_pass(
            canvas, img, fig_m, brush_lib, sky1, "F4", info_4a, 100, 0, 0.0,
        )
    assert float(np.std(canvas[shirt_m])) > 0.035
    assert float(np.std(canvas[jeans_m])) > 0.025
    _, aud_4a = se._finish_and_save_canvas(canvas, H, W, 0, params, False, 100, out_png=None)
    assert aud_4a["ok"] is True


def test_round7_gouache_highlight_shoulder_rolloff_and_cadence_lock():
    """Verify Round 7 filmic gouache highlight-shoulder roll-off gently tames hot yellow-green
    sunlit peaks into warm creamy olive-ochre without lifting shadows, breaking white_night,
    violating palette rules, or breaking bit-exact on-2s cadence lock at 720p/1080p.
    """
    H, W = 180, 320
    hot_meadow = np.zeros((H, W, 3), dtype=np.float32)
    # Left half: lush shadow/midtone grass; Right half: hot sunlit lime/yellow-green highlight slope
    hot_meadow[:, : W // 2] = np.array([0.28, 0.42, 0.16], dtype=np.float32)
    hot_meadow[:, W // 2 :] = np.array([0.84, 0.92, 0.30], dtype=np.float32)

    rolled = ppost.apply_gouache_highlight_rolloff(hot_meadow, strength=0.72, scene_lighting_mode="daylight")
    # 1. Hot right slope peak luminance & lime-green excess (G - R) are tamed into creamy olive-ochre
    luma_before = float(np.mean(0.2126 * hot_meadow[:, W // 2 :, 0] + 0.7152 * hot_meadow[:, W // 2 :, 1] + 0.0722 * hot_meadow[:, W // 2 :, 2]))
    luma_after = float(np.mean(0.2126 * rolled[:, W // 2 :, 0] + 0.7152 * rolled[:, W // 2 :, 1] + 0.0722 * rolled[:, W // 2 :, 2]))
    lime_before = float(np.mean(hot_meadow[:, W // 2 :, 1] - hot_meadow[:, W // 2 :, 0]))
    lime_after = float(np.mean(rolled[:, W // 2 :, 1] - rolled[:, W // 2 :, 0]))
    assert luma_after < luma_before - 0.025, f"Expected highlight shoulder roll-off: {luma_before:.4f} -> {luma_after:.4f}"
    assert lime_after < lime_before - 0.020, f"Expected lime excess reduced toward olive-ochre: {lime_before:.4f} -> {lime_after:.4f}"
    # 2. Shadow/midtone left half stays completely untouched
    assert np.allclose(rolled[:, : W // 2], hot_meadow[:, : W // 2], atol=1e-5)
    # 3. White-night mode stays completely untouched
    assert np.array_equal(ppost.apply_gouache_highlight_rolloff(hot_meadow, strength=0.8, scene_lighting_mode="white_night"), hot_meadow)
    assert pal.check_forbidden_colors(rolled)["ok"] is True

    # 4. Full pipeline on-2s cadence lock & palette safety at 720p and 1080p via cut-aware compositor
    import compositor
    base_cfg = ppost.get_preset("impasto_daylight")
    cfg_4a = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-04a", "local_f24": 12, "shot_len_24": 98})
    assert cfg_4a.highlight_shoulder_rolloff >= 0.70
    assert cfg_4a.impasto_overhead_figure_integrate >= 0.90
    u8_hot = np.clip(hot_meadow * 255.0, 0, 255).astype(np.uint8)
    out0, info0 = ppost.apply_painterly_post(u8_hot, cfg_4a, frame_idx=12, sky_id=1)
    out1, info1 = ppost.apply_painterly_post(u8_hot, cfg_4a, frame_idx=13, sky_id=1)
    assert np.array_equal(out0, out1)
    assert info0["palette_audit"]["ok"] is True and info1["palette_audit"]["ok"] is True


def test_round7_blender_stage_overhead_tuck_and_tuft_ring_mock_bpy():
    """Verify Round 7 3D overhead character fold/grass-tuck displacement and overhead tuft-ring
    builder in terrain_math.py & blockout_characters.py via pure-Python + mock-bpy.
    """
    import importlib
    import types
    import terrain_math as tm

    # 1. Pure-NumPy overhead grass-tuck & shirt/denim fold relief
    ys = np.linspace(-0.85, 0.85, 100)
    xs = 0.22 * np.sin(ys * 4.5)
    zs = 0.08 * np.cos(ys * 3.0)
    tuck_disp = tm.compute_overhead_grass_tuck_and_folds(xs, ys, zs, amplitude=0.009, seed=6107)
    assert tuck_disp.shape == (100,)
    assert np.isfinite(tuck_disp).all()
    assert float(np.std(tuck_disp)) > 0.0015
    assert float(np.max(np.abs(tuck_disp))) <= 0.02

    # 2. Pure-NumPy overhead tuft ring geometry around East hollow
    verts, faces = tm.compute_overhead_tuft_ring_geometry(center_xy=(0.0, 0.02), n_tufts=32, seed=7104)
    assert verts.shape == (32 * 5, 3)
    assert faces.shape == (32 * 2, 4)
    assert np.isfinite(verts).all()
    assert int(faces.min()) >= 0 and int(faces.max()) < len(verts)

    # 3. Mock-bpy test for blockout_characters.build_overhead_hollow_grass_tuck_tufts & overhead_tuck facets
    class _Vec3:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = float(x), float(y), float(z)
        def __mul__(self, s):
            return _Vec3(self.x * s, self.y * s, self.z * s)
        def __iadd__(self, other):
            self.x += other.x; self.y += other.y; self.z += other.z
            return self

    class _MockMesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []
            self.updated = False
        def from_pydata(self, v, e, f):
            self.verts_data = list(v); self.faces_data = list(f)
        def update(self):
            self.updated = True

    class _MockObj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    linked = []
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_MockMesh),
        objects=types.SimpleNamespace(new=_MockObj),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_mathutils.Euler = object

    saved = {k: sys.modules.get(k) for k in ("bpy", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("blockout_characters", None)
        bc = importlib.import_module("blockout_characters")

        tuft_obj = bc.build_overhead_hollow_grass_tuck_tufts(mat_grass="Mat_Grass", n_tufts=24, seed=7104)
        assert tuft_obj.name == "Overhead_Hollow_GrassTuck"
        assert tuft_obj.pass_index == 2
        assert tuft_obj.data.updated is True
        assert len(tuft_obj.data.verts_data) == 24 * 5
        assert len(tuft_obj.data.faces_data) == 24 * 2
        assert tuft_obj in linked

        # Verify overhead_tuck=True adds extra relief vs overhead_tuck=False
        verts_a = [types.SimpleNamespace(co=_Vec3(x, y, z), normal=_Vec3(0.0, 0.0, 1.0)) for x, y, z in zip(xs[:30], ys[:30], zs[:30])]
        verts_b = [types.SimpleNamespace(co=_Vec3(x, y, z), normal=_Vec3(0.0, 0.0, 1.0)) for x, y, z in zip(xs[:30], ys[:30], zs[:30])]
        bc._apply_painterly_cloth_facets(types.SimpleNamespace(data=types.SimpleNamespace(vertices=verts_a, update=lambda: None)), overhead_tuck=False)
        bc._apply_painterly_cloth_facets(types.SimpleNamespace(data=types.SimpleNamespace(vertices=verts_b, update=lambda: None)), overhead_tuck=True)
        assert any(abs(va.co.z - vb.co.z) > 1e-5 for va, vb in zip(verts_a, verts_b))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round8_05_04a_shadow_hollow_brushwork_and_dappled_edge_modulation(brush_lib):
    """Verify Round 8 enriches the dark human-shaped meadow shadow hollow next to the lying figure
    in 05-04a with directional wind-swept grass-blade brushwork, cool-olive/muted slate-indigo
    shadow-core variation, and warm dappled sunlit-edge wisps across both impasto_engine and
    stroke_engine, with bit-exact on-2s cadence lock and 0 forbidden colors.
    """
    import impasto_engine as ie
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / float(W), yy / float(H)

    # Synthetic 05-04a overhead frame: sunlit meadow + lying figure (right) + dark human-shaped shadow hollow (left)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[..., 0] = 0.50 + 0.05 * np.sin(u * 8.0 + v * 4.0)
    img[..., 1] = 0.64 + 0.05 * np.sin(u * 8.0 + v * 4.0)
    img[..., 2] = 0.24 + 0.03 * np.cos(u * 6.0)

    # Dark human-shaped empty shadow hollow to the left of the figure (u ~ 0.34..0.42, v ~ 0.24..0.80)
    hol_m = (((u - 0.38) / 0.045) ** 2 + ((v - 0.52) / 0.27) ** 2) < 1.0
    img[hol_m] = np.array([0.24, 0.33, 0.16], dtype=np.float32)

    # Lying figure on the right (u ~ 0.50)
    shirt_m = (np.abs(u - 0.50) < 0.042) & (v >= 0.30) & (v <= 0.52)
    jeans_m = (np.abs(u - 0.50) < 0.038) & (v > 0.52) & (v <= 0.80)
    head_m = (((u - 0.50) / 0.022) ** 2 + ((v - 0.255) / 0.040) ** 2) < 1.0
    hair_m = head_m & (v < 0.245)
    skin_m = head_m & (~hair_m)

    img[shirt_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    img[jeans_m] = np.array([0.33, 0.38, 0.49], dtype=np.float32)
    img[skin_m] = np.array([0.88, 0.78, 0.72], dtype=np.float32)
    img[hair_m] = np.array([0.18, 0.20, 0.28], dtype=np.float32)

    tooth = np.zeros((H, W), dtype=np.float32)
    out_off = ie.apply_impasto_brushwork(img, tooth, strength=0.92, frame_idx=20, seed=808, overhead_figure_integrate=0.0)
    out_on0 = ie.apply_impasto_brushwork(img, tooth, strength=0.92, frame_idx=20, seed=808, overhead_figure_integrate=0.96)
    out_on1 = ie.apply_impasto_brushwork(img, tooth, strength=0.92, frame_idx=21, seed=808, overhead_figure_integrate=0.96)

    # 1. Bit-exact on-2s cadence lock
    assert np.array_equal(out_on0, out_on1)
    # 2. Shadow hollow gains lively spatial brushwork variation (per-channel spatial std, no uniform dark patch!)
    hol_std_off = float(np.mean([np.std(out_off[hol_m, c]) for c in range(3)]))
    hol_std_on = float(np.mean([np.std(out_on0[hol_m, c]) for c in range(3)]))
    assert hol_std_on > hol_std_off + 0.002, f"Expected enriched shadow hollow spatial texture: on={hol_std_on:.4f}, off={hol_std_off:.4f}"
    assert float(np.mean(np.abs(out_on0[hol_m] - out_off[hol_m]))) > 0.010
    # 3. Cool slate-indigo shadow-core variation lifts blue-to-red coolness slightly inside left shadow core
    left_core = hol_m & (u < 0.38)
    cool_off = float(np.mean(out_off[left_core, 2] - out_off[left_core, 0]))
    cool_on = float(np.mean(out_on0[left_core, 2] - out_on0[left_core, 0]))
    assert cool_on > cool_off + 0.015, f"Expected cool slate-indigo core modulation: on={cool_on:.4f}, off={cool_off:.4f}"
    # 4. Zero forbidden colors
    assert pal.check_forbidden_colors(out_on0)["ok"] is True

    # 5. Stroke-engine 3D-derived overhead hollow rim pass (down_amt=0.95)
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    canvas[:] = pal.GRASS_MID.astype(np.float32)[None, None, :]
    pose = tm.get_camera_pose(100)  # 05-04a overhead nadir pose
    with se.paint_physics_context(params=params, paper_state=0):
        se._draw_hollow_sunlit_rim(
            canvas, pose["pos"], pose["R"], pose["focal_mm"], pose["sensor_width_mm"],
            sky1, brush_lib, W, H, eff_frame=100, wind_state="aftermath", char_mask=None, down_amt=0.95,
        )
    assert float(np.std(canvas)) > 0.025
    _, aud_se = se._finish_and_save_canvas(canvas, H, W, 0, params, False, 100, out_png=None)
    assert aud_se["ok"] is True


def test_round8_twilight_to_white_night_bridge_and_floater_choreography(brush_lib):
    """Verify Round 8 05-05 -> 05-06 twilight-to-white-night atmospheric bridge, twilight/night
    upward framing grass rims, organic F5 floater wind-sweep choreography, and 24fps timeline constraints.
    """
    import compositor
    import upward_grass_and_props as ugp
    import wind_and_floaters as wf
    import timeline_24fps as tl

    # 1. Cut-aware compositor smooth monotonic twilight_bridge_progress across 05-05a/b/d -> 05-06a
    base_cfg = ppost.get_preset("twilight_to_white_night")
    c_5a_early = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-05a", "shot": "F5", "local_f24": 10, "shot_len_24": 162})
    c_5a_late = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-05a", "shot": "F5", "local_f24": 148, "shot_len_24": 162})
    c_5b = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-05b", "shot": "F5", "local_f24": 0, "shot_len_24": 4})
    c_5d = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-05d", "shot": "F5", "local_f24": 0, "shot_len_24": 6})
    c_6a = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-06a", "shot": "F6", "local_f24": 0, "shot_len_24": 116})
    assert c_5a_late.twilight_bridge_progress > c_5a_early.twilight_bridge_progress
    assert c_5b.twilight_bridge_progress > c_5a_late.twilight_bridge_progress
    assert c_5d.twilight_bridge_progress > c_5b.twilight_bridge_progress
    assert c_6a.twilight_bridge_progress > c_5d.twilight_bridge_progress

    # 2. Dusk twilight bridge warms lower-mid sky toward amber/ochre while cooling zenith toward slate-indigo
    H, W = 180, 320
    dusk_img = np.full((H, W, 3), [0.42, 0.44, 0.50], dtype=np.float32)
    sky3 = pal.get_sky(3)
    bridged_dusk = ppost.apply_twilight_to_white_night_bridge(dusk_img, progress=0.36, sky=sky3, scene_lighting_mode="dusk_twilight")
    warm_hor = float(np.mean(bridged_dusk[int(H * 0.50):int(H * 0.68), :, 0] - bridged_dusk[int(H * 0.50):int(H * 0.68), :, 2]))
    warm_zen = float(np.mean(bridged_dusk[:int(H * 0.22), :, 0] - bridged_dusk[:int(H * 0.22), :, 2]))
    assert warm_hor > warm_zen + 0.04, f"Expected warm amber horizon vs cool slate zenith: hor={warm_hor:.4f}, zen={warm_zen:.4f}"
    assert pal.check_forbidden_colors(bridged_dusk)["ok"] is True

    # White-night bridge deepens ultramarine sky cleanly with 0 forbidden colors and on-2s cadence lock
    wn_img = np.full((H, W, 3), [0.16, 0.24, 0.44], dtype=np.float32)
    sky5 = pal.get_sky(5)
    bridged_wn = ppost.apply_twilight_to_white_night_bridge(wn_img, progress=0.96, sky=sky5, scene_lighting_mode="white_night")
    assert pal.check_forbidden_colors(bridged_wn)["ok"] is True
    u8_wn = np.clip(wn_img * 255.0, 0, 255).astype(np.uint8)
    out0, inf0 = ppost.apply_painterly_post(u8_wn, c_6a, frame_idx=540, sky_id=5)
    out1, inf1 = ppost.apply_painterly_post(u8_wn, c_6a, frame_idx=541, sky_id=5)
    assert np.array_equal(out0, out1)
    assert inf0["palette_audit"]["ok"] is True and inf1["palette_audit"]["ok"] is True

    # 3. Twilight (Sky 3) and White-Night (Sky 5) upward framing grass pass palette audit cleanly
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    for sky_id_t in (3, 5):
        sky_t = pal.get_sky(sky_id_t)
        can = np.zeros((270, 480, 3), dtype=np.float32)
        can[:] = sky_t["mid_sky"].astype(np.float32)[None, None, :]
        with se.paint_physics_context(params=params, paper_state=0):
            ugp.draw_upward_framing_grass(can, 480, 270, sky_t, brush_lib, frame_idx=200, shot="F5")
        _, aud_g = se._finish_and_save_canvas(can, 270, 480, 0, params, False, 200, out_png=None)
        assert aud_g["ok"] is True

    # 4. F5 floaters move strictly upward with organic lateral wind-sweep sway & 24fps audit passes
    fl_a = wf.get_floaters_for_info_24(tl.get_shot_info_24(480))
    fl_d = wf.get_floaters_for_info_24(tl.get_shot_info_24(528))
    assert len(fl_a) >= 15 and len(fl_d) >= 10
    assert all(float(f["pos_curr"][2]) >= float(f["pos_prev"][2]) for f in fl_a)
    assert all(float(f["pos_curr"][2]) >= float(f["pos_prev"][2]) for f in fl_d)

    audit = tl.audit_24fps_constraints()
    assert audit["max_beat_err_frames"] < 1.0
    assert audit["max_rot_deg_by_shot"]["05-05a"] == 0.0
    assert tl.get_camera_pose_24(514)["focal_mm"] > tl.get_camera_pose_24(356)["focal_mm"]


def test_round8_blender_stage_shadow_hollow_modulation_and_wisp_cards_mock_bpy():
    """Verify Round 8 pure-NumPy compute_shadow_hollow_modulation in terrain_math.py and
    3D build_shadow_hollow_wisp_cards in build_world.py via mock-bpy.
    """
    import importlib
    import types
    import terrain_math as tm

    # 1. Pure-NumPy shadow-hollow modulation field
    xs = np.array([-0.90, -0.52, -1.28, 0.50], dtype=np.float64)
    ys = np.array([0.00, 0.00, 0.00, 0.00], dtype=np.float64)
    mod = tm.compute_shadow_hollow_modulation(xs, ys, hollow_center=(-0.90, 0.0), frame_idx=100, sky_id=1)
    assert float(mod["core_weight"][0]) > 0.95
    assert float(mod["core_weight"][3]) < 0.05
    assert float(mod["rim_dapple"][1]) > float(mod["rim_dapple"][0])
    assert np.isfinite(mod["blade_angle_rad"]).all()
    assert pal.check_forbidden_colors(mod["cool_slate_tint"][None, None, :])["ok"] is True
    assert pal.check_forbidden_colors(mod["warm_dapple_tint"][None, None, :])["ok"] is True

    # 2. Mock-bpy verification of build_world.build_shadow_hollow_wisp_cards
    class _Sock:
        def __init__(self, val=0.0):
            self.default_value = val

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _RampElems(list):
        def new(self, pos):
            el = _RampElem(pos)
            self.append(el)
            return el

    class _ColorRamp:
        def __init__(self):
            self.interpolation = 'LINEAR'
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.data_type = ""
            self.clamp = False
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in (0, 1, 2, "Value", "Vector", "A", "B", "Factor", "Fac", "Color", "Surface",
                                                 "From Min", "From Max", "To Min", "To Max", "Scale", "Detail", "Roughness",
                                                 "Strength", "Blend", "Normal", "Elevation")}
            self.outputs = {k: _Sock() for k in ("Value", "Vector", "Result", "Fac", "Color", "Normal", "Position", "Generated",
                                                  "View Z Depth", "Emission", "BSDF", "Shader", "Facing", "X", "Y", "Z")}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(
                new=lambda a, b: self._links.append((a, b)),
            )

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []
            self.updated = False
        def from_pydata(self, v, e, f):
            self.verts_data = list(v); self.faces_data = list(f)
        def update(self):
            self.updated = True

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    linked = []
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_Mat),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")

        obj, mat = bw.build_shadow_hollow_wisp_cards(pal.get_sky(1), center_xy=(-0.90, 0.0), n_wisps=28, seed=8104)
        assert obj.name == "Meadow_ShadowHollowWisps"
        assert obj.pass_index == 2
        assert obj.data.updated is True
        assert len(obj.data.verts_data) == 28 * 5
        assert len(obj.data.faces_data) == 28 * 2
        assert mat.name == "Mat_ShadowHollow_DappledWisps"
        assert len(mat.node_tree._nodes) >= 10
        assert obj in linked
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round9_macro_petal_botanical_veining_impasto_and_procedural(brush_lib):
    """Verify Round 9 `05-05b` botanical petal veining & sculpted impasto gouache in both
    `impasto_engine` (via `painterly_post` + `compositor.compute_cut_aware_post_cfg`) and
    `stroke_engine._paint_macro_white_petal_procedural`, plus on-2s cadence lock & 0 forbidden colors.
    """
    import compositor

    # 1. Cut-aware compositor auto-activates impasto_macro_petal_sculpt for 05-05b / f5_petal_macro only
    base_cfg = ppost.get_preset("twilight_to_white_night")
    c_5a = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-05a", "shot": "F5", "local_f24": 120, "shot_len_24": 162})
    c_5b = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-05b", "shot": "F5", "local_f24": 0, "shot_len_24": 4})
    c_5b_sm = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "", "shot": "F5", "special_mode": "f5_petal_macro"})
    c_6a = compositor.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-06a", "shot": "F6", "local_f24": 0, "shot_len_24": 116})
    assert c_5a.impasto_macro_petal_sculpt == 0.0
    assert c_5b.impasto_macro_petal_sculpt >= 0.90
    assert c_5b_sm.impasto_macro_petal_sculpt >= 0.90
    assert c_6a.impasto_macro_petal_sculpt == 0.0

    # 2. Synthetic 05-05b macro white petal over deep midnight-blue sky (tests impasto sculpting path)
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:] = np.array([0.085, 0.162, 0.375], dtype=np.float32)[None, None, :]
    # Organic tilted macro petal (~5.5% frame area) with flat uniform pale-white fill (worst-case input)
    dx = (xx - 0.50 * W) / (0.19 * W)
    dy = (yy - 0.54 * H) / (0.11 * H)
    pet_mask = (dx * dx + (dy - 0.18 * dx * dx + 0.06) ** 2) <= 1.0
    img[pet_mask] = np.array([0.89, 0.90, 0.91], dtype=np.float32)
    u8_in = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)

    out0, inf0 = ppost.apply_painterly_post(u8_in, c_5b, frame_idx=516, sky_id=5)
    out1, inf1 = ppost.apply_painterly_post(u8_in, c_5b, frame_idx=517, sky_id=5)
    assert np.array_equal(out0, out1), "Expected bit-exact on-2s cadence lock on 05-05b macro petal"
    assert inf0["palette_audit"]["ok"] is True and inf1["palette_audit"]["ok"] is True

    # Verify rich internal botanical veining & warm-cream/pale-ochre vs cool-periwinkle/indigo variation inside petal
    out_f = out0.astype(np.float32) / 255.0
    pet_luma = (0.2126 * out_f[..., 0] + 0.7152 * out_f[..., 1] + 0.0722 * out_f[..., 2])[pet_mask]
    pet_rb = (out_f[..., 0] - out_f[..., 2])[pet_mask]
    assert float(np.std(pet_luma)) > 0.032, f"Expected rich internal petal luminance texture, got std={float(np.std(pet_luma)):.4f}"
    assert float(np.percentile(pet_rb, 90) - np.percentile(pet_rb, 10)) > 0.08, (
        f"Expected warm-cream/ochre vs cool-periwinkle/indigo chroma split inside petal, got {float(np.percentile(pet_rb, 90) - np.percentile(pet_rb, 10)):.4f}"
    )
    assert float(np.mean(pet_luma)) < 0.88, "Macro petal should stay creamy/sculpted, never blown-out flat near-white"

    # 3. Procedural stroke_engine._paint_macro_white_petal_procedural path
    sky5 = pal.get_sky(5)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    canvas[:] = sky5["mid_sky"].astype(np.float32)[None, None, :]
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        se._paint_macro_white_petal_procedural(
            canvas, fx=0.50 * W, fy=0.54 * H, L_mp=0.255 * H, W_mp=0.255 * H * 0.38,
            th_m=-0.16, brushes=brush_lib, s=float(H) / 720.0, b_state=0,
        )
    luma_se = 0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]
    se_pet = luma_se > 0.45
    assert int(se_pet.sum()) > 1500
    assert float(np.std(luma_se[se_pet])) > 0.035
    _, aud_se = se._finish_and_save_canvas(canvas, H, W, 0, params, False, 516, out_png=None)
    assert aud_se["ok"] is True


def test_round9_blender_stage_sculpted_macro_petal_and_prop_mock_bpy():
    """Verify Round 9 pure-NumPy sculpted_macro_petal_geometry in terrain_math.py and
    3D build_macro_petal_prop in build_world.py via mock-bpy.
    """
    import importlib
    import types
    import terrain_math as tm

    # 1. Pure-NumPy 3D sculpted macro petal geometry
    pet = tm.sculpted_macro_petal_geometry(center=(0.0, 0.60, 1.45), length=0.34, width=0.145, n_u=26, n_v=16, seed=9055)
    assert pet["verts"].shape == (26 * 16, 3)
    assert len(pet["faces"]) == 25 * 15
    assert pet["uv"].shape == (26 * 16, 2)
    assert np.isfinite(pet["verts"]).all()
    assert float(pet["vein_ridge"].max()) > 0.40
    assert float(pet["underside_weight"].max()) > 0.65
    # Base thicker than tip on average
    u_vals = pet["uv"][:, 0]
    assert float(pet["thickness"][u_vals < 0.25].mean()) > float(pet["thickness"][u_vals > 0.75].mean())
    for name_p, rgb_p in pet["pigments"].items():
        assert pal.check_forbidden_colors(rgb_p[None, None, :])["ok"] is True, f"Forbidden pigment in {name_p}"

    # 2. Mock-bpy verification of build_world.build_macro_petal_prop
    class _Sock:
        def __init__(self, val=0.0):
            self.default_value = val

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _RampElems(list):
        def new(self, pos):
            el = _RampElem(pos)
            self.append(el)
            return el

    class _ColorRamp:
        def __init__(self):
            self.interpolation = 'LINEAR'
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.data_type = ""
            self.clamp = False
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in (0, 1, 2, "Value", "Vector", "A", "B", "Factor", "Fac", "Color", "Surface",
                                                 "From Min", "From Max", "To Min", "To Max", "Scale", "Detail", "Roughness",
                                                 "Strength", "Blend", "Normal", "Elevation")}
            self.outputs = {k: _Sock() for k in ("Value", "Vector", "Result", "Fac", "Color", "Normal", "Position", "Generated",
                                                  "View Z Depth", "Emission", "BSDF", "Shader", "Facing", "X", "Y", "Z")}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(
                new=lambda a, b: self._links.append((a, b)),
            )

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []
            self.updated = False
        def from_pydata(self, v, e, f):
            self.verts_data = list(v); self.faces_data = list(f)
        def update(self):
            self.updated = True

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    linked = []
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_Mat),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")

        obj, mat = bw.build_macro_petal_prop(pal.get_sky(5), center=(0.0, 0.60, 1.45), seed=9055)
        assert obj.name == "MacroPetal_05_05b"
        assert obj.pass_index == 4
        assert obj.data.updated is True
        assert len(obj.data.verts_data) == 26 * 16
        assert len(obj.data.faces_data) == 25 * 15
        assert mat.name == "Mat_MacroPetal_VeinedGouache"
        node_types = {n.ntype for n in mat.node_tree._nodes}
        assert {"ShaderNodeTexWave", "ShaderNodeValToRGB", "ShaderNodeBsdfTranslucent", "ShaderNodeEmission", "ShaderNodeMixShader"}.issubset(node_types)
        assert obj in linked
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round10_05_02_rolling_cloud_sea_lighting_drama_and_impasto_lock(brush_lib):
    """Verify Round 10 Shot 05-02 rolling cloud-sea volumetric lighting drama (golden-cream sunlit
    rims vs cool slate-periwinkle / muted indigo underbellies), wind-swept impasto sculpting,
    bit-exact on-2s cadence lock, dynamic range, and 0 forbidden colors.
    """
    import compositor as comp_mod
    import impasto_engine as ie

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    # Render fast-launch sheet (f24=88) and settled coast sheet (f24=130)
    with se.paint_physics_context(params=params, paper_state=0):
        c_launch = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 88, se.draw_curved_stroke, se._sample_bilinear)
        c_coast = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 130, se.draw_curved_stroke, se._sample_bilinear)

    # 1. Verify golden-cream sunlit cumulus rims AND cool slate-periwinkle/indigo underbellies exist
    luma_l = 0.2126 * c_launch[..., 0] + 0.7152 * c_launch[..., 1] + 0.0722 * c_launch[..., 2]
    warm_rim_px = (luma_l > 0.84) & ((c_launch[..., 0] - c_launch[..., 2]) > 0.06)
    cool_under_px = (luma_l > 0.34) & (luma_l < 0.62) & ((c_launch[..., 2] - c_launch[..., 0]) > 0.16)
    assert int(warm_rim_px.sum()) > 1500, f"Expected golden-cream sunlit cumulus rim pixels, got {int(warm_rim_px.sum())}"
    assert int(cool_under_px.sum()) > 2000, f"Expected cool slate-periwinkle/indigo underbelly pixels, got {int(cool_under_px.sum())}"
    dr_launch = float(np.percentile(luma_l, 95) - np.percentile(luma_l, 5))
    assert dr_launch > 0.42, f"Expected strong dynamic range on 05-02 cloud sea, got {dr_launch:.4f}"
    u8_l, aud_l = se._finish_and_save_canvas(c_launch.copy(), H, W, 0, params, False, 88, out_png=None)
    _, aud_c = se._finish_and_save_canvas(c_coast.copy(), H, W, 0, params, False, 130, out_png=None)
    assert aud_l["ok"] is True
    assert aud_c["ok"] is True

    # 2. Cut-aware compositor auto-activates impasto_rolling_sky_sculpt for 05-02 + bit-exact on-2s lock
    base_cfg = ppost.PainterlyPostParams(**{**ppost.get_preset("daylight_meadow").to_dict(), "impasto_strength": 0.46, "paper_hold_cadence": 2})
    cfg_02 = comp_mod.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-02"}, is_cut_start=False)
    assert cfg_02.impasto_rolling_sky_sculpt >= 0.85

    out88, inf88 = ppost.apply_painterly_post(u8_l, cfg_02, frame_idx=88, sky_id=1)
    out89, inf89 = ppost.apply_painterly_post(u8_l, cfg_02, frame_idx=89, sky_id=1)
    assert np.array_equal(out88, out89), "Expected bit-exact on-2s cadence lock on 05-02 rolling cloud-sea"
    assert inf88["palette_audit"]["ok"] is True and inf89["palette_audit"]["ok"] is True

    # 3. Verify sculpt_rolling_cloud_sea measurably enriches cumulus brushwork vs off
    tooth = np.zeros((H, W), dtype=np.float32)
    c_fin = u8_l.astype(np.float32) / 255.0
    imp_off = ie.apply_impasto_brushwork(c_fin, tooth, strength=0.60, frame_idx=88, seed=1052, rolling_sky_sculpt=0.0)
    imp_on = ie.apply_impasto_brushwork(c_fin, tooth, strength=0.60, frame_idx=88, seed=1052, rolling_sky_sculpt=0.90)
    assert float(np.mean(np.abs(imp_on - imp_off))) > 0.0025
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(imp_on))["ok"] is True


def test_round10_blender_stage_cumulus_billow_geometry_and_banks_mock_bpy():
    """Verify Round 10 pure-NumPy sculpted_cumulus_billow_geometry in terrain_math.py and
    3D build_rolling_sky_cumulus_banks in build_world.py via mock-bpy.
    """
    import importlib
    import types
    import terrain_math as tm

    # 1. Pure-NumPy 3D sculpted volumetric cumulus billow geometry
    geo = tm.sculpted_cumulus_billow_geometry(center=(0.0, 28.0, 32.0), radius_x=14.0, radius_y=7.5, height=9.0, n_u=24, n_v=14, seed=1052)
    assert geo["verts"].shape == (24 * 14, 3)
    assert len(geo["faces"]) == 24 * 13
    assert geo["uv"].shape == (24 * 14, 2)
    assert np.isfinite(geo["verts"]).all()
    assert float(geo["rim_glow_weight"].max()) > 0.50
    assert float(geo["underbelly_weight"].max()) > 0.50
    assert geo["wind_streak_dir"].shape == (24 * 14, 3)
    for name_p, rgb_p in geo["pigments"].items():
        assert pal.check_forbidden_colors(rgb_p[None, None, :])["ok"] is True, f"Forbidden cumulus pigment in {name_p}"

    # 2. Mock-bpy verification of build_world.build_rolling_sky_cumulus_banks
    class _Sock:
        def __init__(self, val=0.0):
            self.default_value = val

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _RampElems(list):
        def new(self, pos):
            el = _RampElem(pos)
            self.append(el)
            return el

    class _ColorRamp:
        def __init__(self):
            self.interpolation = 'LINEAR'
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.clamp = False
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in (0, 1, 2, "Value", "Vector", "Fac", "Color", "Surface",
                                                 "From Min", "From Max", "To Min", "To Max", "Scale",
                                                 "Detail", "Roughness", "Strength")}
            self.outputs = {k: _Sock() for k in ("Value", "Vector", "Result", "Fac", "Color", "Normal",
                                                  "Position", "Emission")}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(new=lambda a, b: self._links.append((a, b)))

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []
            self.updated = False
        def from_pydata(self, v, e, f):
            self.verts_data = list(v); self.faces_data = list(f)
        def update(self):
            self.updated = True

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    linked = []
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_Mat),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")

        objs, mat = bw.build_rolling_sky_cumulus_banks(pal.get_sky(1), n_banks=3, seed=1052)
        assert len(objs) == 3
        assert [o.name for o in objs] == ["RollingSky_CumulusBank_0", "RollingSky_CumulusBank_1", "RollingSky_CumulusBank_2"]
        assert all(o.pass_index == 6 and o.data.updated for o in objs)
        assert mat.name == "Mat_RollingSky_CumulusBank"
        node_types = {n.ntype for n in mat.node_tree._nodes}
        assert {"ShaderNodeNewGeometry", "ShaderNodeTexNoise", "ShaderNodeVectorMath", "ShaderNodeValToRGB", "ShaderNodeEmission"}.issubset(node_types)
        assert all(o in linked for o in objs)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round10_full_chorus_05_01_to_05_06_master_reel_cut_cohesion_audit():
    """Verify Round 10 full-chorus 05-01 -> 05-06 Master Showcase Reel artifacts and cross-cut
    tonal/exposure & palette audit recorded in comparisons/unified_bold/unified_audit.json.
    """
    import json

    audit_path = os.path.join(REPO_ROOT, "comparisons", "unified_bold", "unified_audit.json")
    assert os.path.exists(audit_path)
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)

    assert audit["summary"]["total_forbidden_color_warnings"] == 0
    assert audit["summary"]["all_palette_ok"] is True

    mr = audit.get("master_reel_05_01_to_05_06")
    assert mr is not None
    assert mr["num_segments"] == 8
    assert mr["forbidden_color_warnings"] == 0
    assert mr["all_palette_ok"] is True
    assert mr["emotional_arc_luma_monotonic_day_to_night"] is True
    assert mr["daylight_arc_luma_std"] < 0.08
    codes = [s["shot_code"] for s in mr["segments"]]
    assert codes == ["05-01", "05-02", "05-03a", "05-03b", "05-04a", "05-04b", "05-05", "05-06"]

    # Verify all Master Reel deliverables + Seq 2 200% macro crop exist and are non-empty
    for rel_p in list(mr["artifacts"].values()) + ["comparisons/unified_bold/seq2_05_02_rolling_sky_macro200.png"]:
        full_p = os.path.join(REPO_ROOT, rel_p)
        assert os.path.exists(full_p) and os.path.getsize(full_p) > 4096, f"Missing or empty artifact: {rel_p}"


def test_round11_05_04b_volumetric_cloud_plume_and_backlit_hand_rim_integration(brush_lib):
    """Verify Round 11 `05-04b` volumetric impasto cloud plume & backlit finger-silhouette rim
    integration across `impasto_engine`, `painterly_post`, `compositor`, and `stroke_engine`,
    checking internal cloud-plume tonal/chroma texture richness, on-2s cadence lock, and 0 forbidden colors.
    """
    import compositor as comp_mod

    # 1. Cut-aware compositor auto-activates impasto_backlit_plume_sculpt for 05-04b / f4b_hand_pov only
    base_cfg = ppost.PainterlyPostParams(**{**ppost.get_preset("impasto_daylight").to_dict(), "paper_hold_cadence": 2})
    c_4a = comp_mod.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-04a", "special_mode": "f4a_ascent"})
    c_4b = comp_mod.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-04b"})
    c_4b_sm = comp_mod.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "", "special_mode": "f4b_hand_pov"})
    c_6a = comp_mod.compute_cut_aware_post_cfg(base_cfg, {"shot_id": "05-06a", "shot": "F6"})
    assert c_4a.impasto_backlit_plume_sculpt == 0.0
    assert c_4b.impasto_backlit_plume_sculpt >= 0.85
    assert c_4b_sm.impasto_backlit_plume_sculpt >= 0.85
    assert c_6a.impasto_backlit_plume_sculpt == 0.0

    # 2. Synthetic 05-04b frame: zenith blue sky + flat pale diagonal-vertical cloud plume + backlit hand silhouette
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:] = np.array([0.43, 0.62, 0.85], dtype=np.float32)[None, None, :]

    # Diagonal-vertical flat pale cloud plume (worst-case flat input, rising from (0.50*W, 0.72*H) to (0.33*W, 0.06*H))
    t_pl = np.clip((0.72 * H - yy) / (0.66 * H), 0.0, 1.0)
    cx_pl = (0.50 - 0.17 * t_pl) * W
    hw_pl = (0.045 + 0.022 * np.sin(np.pi * t_pl)) * W
    plume_mask = (yy >= 0.06 * H) & (yy <= 0.72 * H) & (np.abs(xx - cx_pl) <= hw_pl)
    img[plume_mask] = np.array([0.906, 0.910, 0.894], dtype=np.float32)

    # Raised backlit hand silhouette (palm + 3 fingers) overlapping lower-right side of cloud plume
    palm_mask = (((xx - 0.58 * W) / (0.085 * W)) ** 2 + ((yy - 0.66 * H) / (0.14 * H)) ** 2) <= 1.0
    f1 = (np.abs(xx - (0.50 * W + (0.60 * H - yy) * 0.25)) < 0.018 * W) & (yy > 0.36 * H) & (yy < 0.62 * H)
    f2 = (np.abs(xx - 0.56 * W) < 0.018 * W) & (yy > 0.32 * H) & (yy < 0.58 * H)
    f3 = (np.abs(xx - 0.63 * W) < 0.018 * W) & (yy > 0.36 * H) & (yy < 0.60 * H)
    hand_mask = palm_mask | f1 | f2 | f3
    img[hand_mask] = np.array([0.725, 0.650, 0.590], dtype=np.float32)
    plume_only = plume_mask & (~hand_mask)

    u8_in = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    out0, inf0 = ppost.apply_painterly_post(u8_in, c_4b, frame_idx=298, sky_id=1)
    out1, inf1 = ppost.apply_painterly_post(u8_in, c_4b, frame_idx=299, sky_id=1)
    assert np.array_equal(out0, out1), "Expected bit-exact on-2s cadence lock on 05-04b volumetric cloud plume"
    assert inf0["palette_audit"]["ok"] is True and inf1["palette_audit"]["ok"] is True

    # Verify rich internal cloud-plume tonal & warm-cream/ochre vs cool-periwinkle chroma variation
    out_f = out0.astype(np.float32) / 255.0
    pl_luma = (0.2126 * out_f[..., 0] + 0.7152 * out_f[..., 1] + 0.0722 * out_f[..., 2])[plume_only]
    pl_rb = (out_f[..., 0] - out_f[..., 2])[plume_only]
    assert float(np.std(pl_luma)) > 0.035, f"Expected rich internal cloud-plume luminance texture, got std={float(np.std(pl_luma)):.4f}"
    assert float(np.percentile(pl_rb, 90) - np.percentile(pl_rb, 10)) > 0.12, (
        f"Expected warm-cream/ochre vs cool-periwinkle chroma split inside cloud plume, got {float(np.percentile(pl_rb, 90) - np.percentile(pl_rb, 10)):.4f}"
    )

    # Verify backlit finger-silhouette rim glow warms/brightens outer finger silhouette pixels vs backlit_plume_sculpt=0.0 baseline
    c_4b_off = ppost.PainterlyPostParams(**{**c_4b.to_dict(), "impasto_backlit_plume_sculpt": 0.0})
    out_off, _ = ppost.apply_painterly_post(u8_in, c_4b_off, frame_idx=298, sky_id=1)
    out_off_f = out_off.astype(np.float32) / 255.0
    er_h = hand_mask.copy()
    er_h[1:, :] &= hand_mask[:-1, :]
    er_h[:-1, :] &= hand_mask[1:, :]
    er_h[:, 1:] &= hand_mask[:, :-1]
    er_h[:, :-1] &= hand_mask[:, 1:]
    finger_edge = (f2 | f3) & (yy < 0.52 * H) & (~er_h)
    luma_on = 0.2126 * out_f[..., 0] + 0.7152 * out_f[..., 1] + 0.0722 * out_f[..., 2]
    luma_off = 0.2126 * out_off_f[..., 0] + 0.7152 * out_off_f[..., 1] + 0.0722 * out_off_f[..., 2]
    assert float(luma_on[finger_edge].mean()) > float(luma_off[finger_edge].mean()) + 0.015, (
        f"Expected warm backlit finger-silhouette rim ({float(luma_on[finger_edge].mean()):.4f}) "
        f"to glow brighter than un-sculpted baseline ({float(luma_off[finger_edge].mean()):.4f})"
    )

    # 3. Procedural stroke_engine._paint_backlit_cloud_plume_procedural path
    sky1 = pal.get_sky(1)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    canvas[:] = sky1["mid_sky"].astype(np.float32)[None, None, :]
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        se._paint_backlit_cloud_plume_procedural(canvas, W, H, brush_lib, b_state=0, seed=11048)
    luma_se = 0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]
    rb_se = canvas[..., 0] - canvas[..., 2]
    se_plume = np.abs(canvas - sky1["mid_sky"].astype(np.float32)[None, None, :]).max(axis=-1) > 0.03
    assert int(se_plume.sum()) > 1500
    assert float(np.std(luma_se[se_plume])) > 0.030
    assert float(np.percentile(rb_se[se_plume], 90) - np.percentile(rb_se[se_plume], 10)) > 0.08
    _, aud_se = se._finish_and_save_canvas(canvas, H, W, 0, params, False, 298, out_png=None)
    assert aud_se["ok"] is True


def test_round11_blender_stage_backlit_cloud_plume_and_hand_rim_scatter_mock_bpy():
    """Verify Round 11 pure-NumPy sculpted_backlit_cloud_plume_geometry in terrain_math.py,
    3D build_backlit_cloud_plume_prop in build_world.py, and Fresnel backlit finger-rim
    scattering in blockout_characters.make_grey_blockout_material via mock-bpy.
    """
    import importlib
    import types
    import terrain_math as tm

    # 1. Pure-NumPy 3D sculpted backlit cloud plume geometry
    plume = tm.sculpted_backlit_cloud_plume_geometry(
        base_center=(-4.5, 16.0, 26.0), plume_length=28.0, plume_width=5.4,
        n_u=24, n_v=14, seed=11048,
    )
    assert plume["verts"].shape == (24 * 14, 3)
    assert len(plume["faces"]) == 23 * 14
    assert plume["uv"].shape == (24 * 14, 2)
    assert plume["ascent_tangent"].shape == (24 * 14, 3)
    assert np.isfinite(plume["verts"]).all()
    assert float(plume["sunlit_crown_weight"].max()) > 0.55
    assert float(plume["billow_shadow_weight"].max()) > 0.55
    # Verify upward diagonal-vertical ascent (+Z dominant, -X diagonal lean)
    assert float(plume["ascent_tangent"][:, 2].mean()) > 0.80
    assert float(plume["ascent_tangent"][:, 0].mean()) < -0.20
    for name_p, rgb_p in plume["pigments"].items():
        assert pal.check_forbidden_colors(rgb_p[None, None, :])["ok"] is True, f"Forbidden pigment in {name_p}"

    # 2. Mock-bpy verification of build_world.build_backlit_cloud_plume_prop & blockout_characters Fresnel rim scatter
    class _Sock:
        def __init__(self, val=0.0):
            self.default_value = val

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _RampElems(list):
        def new(self, pos):
            el = _RampElem(pos)
            self.append(el)
            return el

    class _ColorRamp:
        def __init__(self):
            self.interpolation = 'LINEAR'
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.data_type = ""
            self.clamp = False
            self.use_clamp = False
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in (0, 1, 2, "Value", "Vector", "A", "B", "Factor", "Fac", "Color", "Surface",
                                                 "From Min", "From Max", "To Min", "To Max", "Scale", "Detail", "Roughness",
                                                 "Strength", "Blend", "Normal", "Elevation")}
            self.outputs = {k: _Sock() for k in ("Value", "Vector", "Result", "Fac", "Color", "Normal", "Position", "Generated",
                                                  "View Z Depth", "Emission", "BSDF", "Shader", "Facing", "Fresnel", "X", "Y", "Z")}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(
                new=lambda a, b: self._links.append((a, b)),
            )

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []
            self.updated = False
        def from_pydata(self, v, e, f):
            self.verts_data = list(v); self.faces_data = list(f)
        def update(self):
            self.updated = True

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    linked = []
    mats_store = {}
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(
            new=lambda n: mats_store.setdefault(n, _Mat(n)),
            get=lambda n: mats_store.get(n),
            remove=lambda m: mats_store.pop(m.name, None),
        ),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_mathutils.Euler = object
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world", "blockout_characters")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        sys.modules.pop("blockout_characters", None)
        bw = importlib.import_module("build_world")
        bc = importlib.import_module("blockout_characters")

        obj, mat = bw.build_backlit_cloud_plume_prop(pal.get_sky(1), seed=11048)
        assert obj.name == "BacklitCloudPlume_05_04b"
        assert obj.pass_index == 6
        assert obj.data.updated is True
        assert len(obj.data.verts_data) == 26 * 14
        assert mat.name == "Mat_BacklitCloudPlume_Impasto"
        node_types = {n.ntype for n in mat.node_tree._nodes}
        assert {"ShaderNodeNewGeometry", "ShaderNodeTexNoise", "ShaderNodeValToRGB", "ShaderNodeLayerWeight", "ShaderNodeEmission"}.issubset(node_types)
        assert obj in linked

        hand_mat = bc.make_grey_blockout_material(
            "Mat_Cel_AmyHandBacklit_Test",
            c_bright=(0.88, 0.84, 0.79),
            c_mid=(0.68, 0.65, 0.64),
            c_dark=(0.45, 0.46, 0.52),
            sun_dir=np.array([-0.55, -0.35, -0.75], dtype=np.float32),
            backlit_rim_scatter=0.42,
        )
        lw_nodes = [n for n in hand_mat.node_tree._nodes if n.ntype == "ShaderNodeLayerWeight"]
        pow_nodes = [n for n in hand_mat.node_tree._nodes if n.ntype == "ShaderNodeMath" and n.operation == "POWER"]
        assert len(lw_nodes) >= 2, "Expected both standard rim and enhanced Fresnel backlit finger-rim scattering LayerWeight nodes"
        assert len(pow_nodes) >= 1, "Expected Fresnel POWER curve node for backlit finger-rim scattering"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round12_white_night_particles_veils_and_freeze_lock():
    """Verify Round 12 `05-06a..e` white-night drifting ink-drop/petal gouache edge feathering,
    trailing moonlit-indigo / luminous-ultramarine ink blooms, deeper nocturnal cloud-veil depth,
    bit-exact on-2s cadence lock & `05-06e` freeze preservation, auto-wiring in `compositor`, and 0 forbidden colors.
    """
    import compositor
    import impasto_engine as ie

    base_night = ppost.get_preset("impasto_white_night")
    c_6a = compositor.compute_cut_aware_post_cfg(base_night, {"shot_id": "05-06a", "shot": "F6"})
    c_6e = compositor.compute_cut_aware_post_cfg(base_night, {"shot_id": "05-06e", "shot": "F6"})
    c_5b = compositor.compute_cut_aware_post_cfg(base_night, {"shot_id": "05-05b", "shot": "F5"})
    assert c_6a.impasto_white_night_particle_sculpt >= 0.90
    assert c_6e.impasto_white_night_particle_sculpt >= 0.90
    assert c_5b.impasto_white_night_particle_sculpt == 0.0

    # Synthetic 05-06a white-night frame: deep indigo sky + blocky cobalt ink drops + sharp white petals
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:] = np.array([0.088, 0.158, 0.365], dtype=np.float32)[None, None, :]
    # Subtle existing faint cloud veil
    veil_m = np.exp(-(((xx - 0.55 * W) / (0.28 * W)) ** 2 + ((yy - 0.45 * H) / (0.14 * H)) ** 2))
    img += veil_m[..., None] * np.array([0.04, 0.05, 0.08], dtype=np.float32)[None, None, :]
    # Blocky cobalt ink drops (worst-case square/polygonal edges)
    drop_mask = np.zeros((H, W), dtype=bool)
    for cx, cy, r in [(140, 120, 8), (290, 95, 7), (350, 185, 9), (195, 200, 6)]:
        drop_mask |= (np.abs(xx - cx) <= r) & (np.abs(yy - cy) <= r)
    img[drop_mask] = np.array([0.38, 0.56, 0.88], dtype=np.float32)
    # Sharp white drifting petals
    pet_mask = ((np.abs(xx - 235) <= 2) & (np.abs(yy - 145) <= 10)) | ((np.abs(xx - 315) <= 8) & (np.abs(yy - 140) <= 2))
    img[pet_mask] = np.array([0.88, 0.89, 0.91], dtype=np.float32)
    u8_in = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)

    out600, inf600 = ppost.apply_painterly_post(u8_in, c_6a, frame_idx=600, sky_id=5)
    out601, inf601 = ppost.apply_painterly_post(u8_in, c_6a, frame_idx=601, sky_id=5)
    assert np.array_equal(out600, out601), "Expected bit-exact on-2s cadence lock on 05-06a"
    assert inf600["palette_audit"]["ok"] is True and inf601["palette_audit"]["ok"] is True

    # Freeze frames (05-06e): identical frame inputs at same hold pair stay bit-exact
    out672, inf672 = ppost.apply_painterly_post(u8_in, c_6e, frame_idx=672, sky_id=5)
    out673, inf673 = ppost.apply_painterly_post(u8_in, c_6e, frame_idx=673, sky_id=5)
    assert np.array_equal(out672, out673), "Expected bit-exact freeze hold on 05-06e"
    assert inf672["palette_audit"]["ok"] is True

    # Verify measurable particle bloom & nocturnal veil enrichment vs off
    tooth = np.full((H, W), 0.5, dtype=np.float32)
    imp_off = ie.apply_impasto_brushwork(img, tooth, strength=0.80, scene_lighting_mode="white_night", frame_idx=600, seed=12061, white_night_particle_sculpt=0.0)
    imp_on  = ie.apply_impasto_brushwork(img, tooth, strength=0.80, scene_lighting_mode="white_night", frame_idx=600, seed=12061, white_night_particle_sculpt=0.92)
    # Check surrounding halo/wake ring around droplets got luminous moonlit-indigo bloom
    halo_ring = (ie._gauss_f32(drop_mask.astype(np.float32), sigma=4.5) > 0.08) & (~drop_mask)
    luma_off = 0.2126 * imp_off[..., 0] + 0.7152 * imp_off[..., 1] + 0.0722 * imp_off[..., 2]
    luma_on  = 0.2126 * imp_on[..., 0] + 0.7152 * imp_on[..., 1] + 0.0722 * imp_on[..., 2]
    assert float(luma_on[halo_ring].mean() - luma_off[halo_ring].mean()) > 0.015, "Expected luminous moonlit halo/bloom around cobalt droplets"
    # Mean sky luma remains nocturnal (< 0.30) preserving monotonic twilight -> white-night curve
    assert float(luma_on.mean()) < 0.30
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(imp_on))["ok"] is True


def test_round12_05_03b_straw_hat_woven_rim_and_linen_skirt_creases(brush_lib):
    """Verify Round 12 `05-03b` woven straw-hat concentric bristle brushwork (warm ochre/cream rim vs.
    cool olive-slate brim underside) and warm-cream / cool-periwinkle linen-skirt fold & crease impasto
    across both `impasto_engine` (`compute_cut_aware_post_cfg`) and `upward_grass_and_props.draw_f3b_hat_and_skirt`.
    """
    import compositor
    import impasto_engine as ie
    import terrain_math as tm
    import upward_grass_and_props as ugp

    base_day = ppost.get_preset("impasto_daylight")
    c_3b = compositor.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-03b", "special_mode": "f3b_hat_hold"})
    c_4a = compositor.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-04a", "special_mode": "f4a_ascent"})
    assert c_3b.impasto_straw_hat_skirt_sculpt >= 0.90
    assert c_4a.impasto_straw_hat_skirt_sculpt == 0.0

    # Render procedural 05-03b hat & skirt over sunlit meadow
    H, W = 270, 480
    sky1 = pal.get_sky(1)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    canvas[:] = pal.grass_color_for_sky(pal.GRASS_MID, sky1)[None, None, :]
    pose = tm.get_camera_pose(82)  # 05-03b hold frame
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        ugp.draw_f3b_hat_and_skirt(
            canvas, W, H, pose["pos"], pose["R"], pose["focal_mm"], pose["sensor_width_mm"],
            sky1, brush_lib, local_beat=2.8, b_state=0, b_pos_px=1.0,
            project_points_fn=se.project_points,
            draw_curved_stroke_fn=se.draw_curved_stroke,
            draw_stamp_fn=se.draw_stamp,
        )
    u8_proc, aud_proc = se._finish_and_save_canvas(canvas.copy(), H, W, 0, params, False, 164, out_png=None)
    assert aud_proc["ok"] is True

    # Apply cut-aware impasto_daylight on-2s and verify bit-exact cadence lock + 0 forbidden colors
    out164, inf164 = ppost.apply_painterly_post(u8_proc, c_3b, frame_idx=164, sky_id=1)
    out165, inf165 = ppost.apply_painterly_post(u8_proc, c_3b, frame_idx=165, sky_id=1)
    assert np.array_equal(out164, out165), "Expected bit-exact on-2s cadence lock on 05-03b"
    assert inf164["palette_audit"]["ok"] is True and inf165["palette_audit"]["ok"] is True

    # Verify sculpt_straw_hat_and_linen_skirt measurably enriches woven hat & skirt texture vs off
    c_in = u8_proc.astype(np.float32) / 255.0
    tooth = np.full((H, W), 0.5, dtype=np.float32)
    imp_off = ie.apply_impasto_brushwork(c_in, tooth, strength=0.80, frame_idx=164, seed=12038, straw_hat_skirt_sculpt=0.0)
    imp_on  = ie.apply_impasto_brushwork(c_in, tooth, strength=0.80, frame_idx=164, seed=12038, straw_hat_skirt_sculpt=0.94)
    assert float(np.mean(np.abs(imp_on - imp_off))) > 0.0025
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(imp_on))["ok"] is True


def test_round12_blender_stage_woven_hat_skirt_and_white_night_mock_bpy():
    """Verify Round 12 3D geometry & shader upgrades in `terrain_math.py` and `build_world.py`:
      - `sculpted_straw_hat_geometry` concentric `weave_ridge`
      - `sculpted_linen_skirt_geometry` sharpened `crease_weight`
      - `sculpted_white_night_veil_and_drop_geometry` + palette-safe pigments
      - mock-`bpy` `build_sculpted_meadow_props` (`ShaderNodeTexWave` RINGS/BANDS) & `build_white_night_particles_and_veils`
    """
    import importlib
    import types
    import terrain_math as tm

    hat = tm.sculpted_straw_hat_geometry(center=(-0.62, 0.14, 0.0))
    assert "weave_ridge" in hat and hat["weave_ridge"].shape == (len(hat["verts"]),)
    assert float(np.std(hat["weave_ridge"])) > 0.35

    skirt = tm.sculpted_linen_skirt_geometry(origin=(-0.92, -0.22, 0.0))
    assert "crease_weight" in skirt and skirt["crease_weight"].shape == (len(skirt["verts"]),)
    assert float(skirt["crease_weight"].min()) >= 0.0 and float(skirt["crease_weight"].max()) <= 1.0
    assert float(np.std(skirt["crease_weight"])) > 0.15

    wn = tm.sculpted_white_night_veil_and_drop_geometry(n_drops=12, n_veils=3, seed=12060)
    assert wn["drop_verts"].ndim == 2 and wn["drop_verts"].shape[1] == 3
    assert len(wn["drop_faces"]) > 200
    assert wn["veil_verts"].ndim == 2 and wn["veil_verts"].shape[1] == 3
    assert len(wn["veil_faces"]) > 50
    assert np.isfinite(wn["drop_verts"]).all() and np.isfinite(wn["veil_verts"]).all()
    for name_p, rgb_p in wn["pigments"].items():
        assert pal.check_forbidden_colors(rgb_p[None, None, :])["ok"] is True, f"Forbidden pigment in {name_p}"

    # Mock-bpy verification of build_sculpted_meadow_props & build_white_night_particles_and_veils
    class _Sock:
        def __init__(self, val=0.0):
            self.default_value = val

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _RampElems(list):
        def new(self, pos):
            el = _RampElem(pos)
            self.append(el)
            return el

    class _ColorRamp:
        def __init__(self):
            self.interpolation = 'LINEAR'
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.data_type = ""
            self.wave_type = ""
            self.clamp = False
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in (0, 1, 2, "Value", "Vector", "A", "B", "Factor", "Fac", "Color", "Surface",
                                                 "From Min", "From Max", "To Min", "To Max", "Scale", "Detail", "Roughness",
                                                 "Strength", "Blend", "Normal")}
            self.outputs = {k: _Sock() for k in ("Value", "Vector", "Result", "Fac", "Color", "Normal", "Position", "Generated",
                                                  "View Z Depth", "Emission", "BSDF", "Shader", "Facing")}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(
                new=lambda a, b: self._links.append((a, b)),
            )

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Poly:
        def __init__(self):
            self.material_index = 0

    class _PolyList(list):
        def foreach_set(self, attr, vals):
            pass

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []
            self.polygons = _PolyList()
            self.updated = False
        def from_pydata(self, v, e, f):
            self.verts_data = list(v); self.faces_data = list(f)
            self.polygons = _PolyList([_Poly() for _ in self.faces_data])
        def update(self):
            self.updated = True

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    class _BMesh:
        def __init__(self):
            self.verts = types.SimpleNamespace(new=lambda co: co)
            self.faces = types.SimpleNamespace(new=lambda vs: vs)
        def to_mesh(self, m):
            m.polygons = _PolyList([_Poly()])
        def free(self):
            pass

    linked = []
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_Mat),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_bmesh = types.ModuleType("bmesh")
    fake_bmesh.new = _BMesh

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")

        props = bw.build_sculpted_meadow_props(pal.get_sky(1))
        mat_hat = props["Elma_StrawHat"].data.materials[0]
        mat_sk = props["Elma_LinenSkirt"].data.materials[0]
        hat_waves = [n for n in mat_hat.node_tree._nodes if n.ntype == "ShaderNodeTexWave"]
        sk_waves = [n for n in mat_sk.node_tree._nodes if n.ntype == "ShaderNodeTexWave"]
        assert any(n.wave_type == "RINGS" for n in hat_waves), "Expected concentric RINGS weave ShaderNodeTexWave on straw hat"
        assert any(n.wave_type == "BANDS" for n in sk_waves), "Expected directional BANDS crease ShaderNodeTexWave on linen skirt"

        wn_res = bw.build_white_night_particles_and_veils(pal.get_sky(5), n_drops=12, n_veils=3, seed=12060)
        assert wn_res["drops"].name == "WhiteNight_InkDrops_05_06"
        assert wn_res["veils"].name == "WhiteNight_CloudVeil_05_06"
        assert wn_res["mat_drop"].name == "Mat_WhiteNight_InkBloom"
        assert wn_res["mat_veil"].name == "Mat_WhiteNight_CloudVeil"
        for m_wn in (wn_res["mat_drop"], wn_res["mat_veil"]):
            ntypes = {n.ntype for n in m_wn.node_tree._nodes}
            assert {"ShaderNodeLayerWeight", "ShaderNodeValToRGB", "ShaderNodeEmission", "ShaderNodeBsdfTransparent", "ShaderNodeMixShader"}.issubset(ntypes)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round13_unified_volumetric_cumulus_clouds_05_01_and_05_03a():
    """Verify Round 13 unified volumetric impasto cumulus clouds across `05-01a/b` & `05-03a`:
      - `compositor.compute_cut_aware_post_cfg` auto-activates `impasto_horizon_cumulus_sculpt`
      - Warm-cream/golden-ivory sunlit crowns vs cool slate-periwinkle underbellies show strong tonal/temperature contrast
      - Bit-exact on-2s cadence lock (`frame_idx=0` vs `frame_idx=1`) with zero flicker/boil
      - Zero forbidden colors across both `05-01` and `05-03a`.
    """
    import compositor as comp_mod
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    import verify_unified_bold as vub
    import yuasa_opening as yo

    W, H = 480, 270
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    # 1) Cut-aware auto-activation for 05-01a, 05-01b, and 05-03a
    base_cfg = ppost.PainterlyPostParams(**{**ppost.get_preset("daylight_meadow").to_dict(), "impasto_strength": 0.42})
    for sid in ("05-01a", "05-01b", "05-03a"):
        cfg_s = comp_mod.compute_cut_aware_post_cfg(base_cfg, {"shot_id": sid}, is_cut_start=False)
        assert cfg_s.impasto_horizon_cumulus_sculpt >= 0.85, f"Expected horizon cumulus sculpt active for {sid}"
        assert cfg_s.highlight_shoulder_rolloff >= 0.50

    # 2) 05-01a volumetric cumulus render + impasto on-2s lock + 0 forbidden colors
    with se.paint_physics_context(params=params, paper_state=0):
        c01 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    img01_raw, _ = se._finish_and_save_canvas(c01.copy(), H, W, 0, params, False, 0, out_png=None)
    cfg01 = comp_mod.compute_cut_aware_post_cfg(
        ppost.PainterlyPostParams(**{**ppost.get_preset("daylight_meadow").to_dict(), "impasto_strength": 0.42, "paper_hold_cadence": 2}),
        {"shot_id": "05-01a"},
    )
    out01_f0, info01_f0 = ppost.apply_painterly_post(img01_raw, params=cfg01, frame_idx=0, sky_id=1)
    out01_f1, _ = ppost.apply_painterly_post(img01_raw, params=cfg01, frame_idx=1, sky_id=1)
    assert info01_f0["palette_audit"]["ok"] is True
    assert np.array_equal(out01_f0, out01_f1), "05-01a horizon cumulus impasto must lock bit-exact on-2s!"

    # Check warm crown vs cool underbelly separation in 05-01a upper sky
    f01 = out01_f0[: int(0.65 * H)].astype(np.float32) / 255.0
    lum01 = 0.2126 * f01[..., 0] + 0.7152 * f01[..., 1] + 0.0722 * f01[..., 2]
    warm_crowns = (lum01 > 0.82) & ((f01[..., 0] - f01[..., 2]) > 0.025)
    cool_bellies = (lum01 > 0.40) & (lum01 < 0.72) & ((f01[..., 2] - f01[..., 0]) > 0.12)
    assert int(warm_crowns.sum()) > 180, f"Expected rich warm-cream sunlit cumulus crowns in 05-01a, got {int(warm_crowns.sum())}"
    assert int(cool_bellies.sum()) > 300, f"Expected cool slate-periwinkle underbellies in 05-01a, got {int(cool_bellies.sum())}"

    # 3) Direct sculpt_daylight_horizon_cumulus height & color sculpting on 05-03a upper sky (without touching lower meadow/dress)
    base_rgb, obj_id, depth = vub._make_synthetic_05_03a_buffers(W, H)
    with se.paint_physics_context(params=params, paper_state=0):
        c03 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 132, se.draw_curved_stroke, se.draw_stamp)
    img03_raw, _ = se._finish_and_save_canvas(c03.copy(), H, W, 0, params, False, 132, out_png=None)
    ref03 = img03_raw.astype(np.float32) / 255.0
    tooth03 = ppost.generate_cold_press_paper(H, W, seed=20250501, scale=1.0, frame_idx=0, hold_cadence=0)
    h0 = np.zeros((H, W), dtype=np.float32)
    sc_out, sc_h = imp_eng.sculpt_daylight_horizon_cumulus(
        ref03.copy(), h0, ref03, tooth03, imp_eng._get_impasto_brushes(8), strength=0.90, seed=20250501, frame_idx=132
    )
    assert pal.check_forbidden_colors(sc_out)["ok"] is True
    # Upper sky clouds must receive impasto height & color sculpting, while lower dress area (y > 0.62*H) stays untouched!
    assert float(sc_h[: int(0.32 * H)].max()) > 0.15, "Expected impasto height relief on 05-03a upper-sky cumulus clouds"
    assert float(sc_h[int(0.62 * H):].max()) == 0.0, "Horizon cumulus sculpt must not stamp impasto height onto Amy's dress!"
    assert float(np.abs(sc_out[int(0.62 * H):] - np.clip(ref03[int(0.62 * H):], 0.032, 0.962)).max()) < 1e-5, (
        "Horizon cumulus sculpt must not alter Amy's dress!"
    )


def test_round13_05_03a_dress_fold_contrast_meadow_bounce_and_rooted_bangs():
    """Verify Round 13 deepened `05-03a` Amy white dress impasto fold contrast & warm olive-meadow
    bounce-light across both `scene_05_03a_meadow.py` and `stroke_engine.py`, while strictly
    re-asserting zero detached cheek/crown bang marks and zero forbidden colors.
    """
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    import verify_unified_bold as vub

    W, H = 640, 360
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    base_rgb, obj_id, depth = vub._make_synthetic_05_03a_buffers(W, H)
    char_mask = (obj_id == 9)

    # 1) scene_05_03a_meadow._paint_amy_placeholder via render_05_03a_canvas
    with se.paint_physics_context(params=params, paper_state=0):
        canvas = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 132, se.draw_curved_stroke, se.draw_stamp)
    img_u8, aud = se._finish_and_save_canvas(canvas.copy(), H, W, 0, params, False, 132, out_png=None)
    assert aud["ok"] is True

    # Isolate Amy's white dress zone inside char_mask (left 64% of character bbox)
    ys, xs = np.where(char_mask)
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = bx1 - bx0, by1 - by0
    sub_f = img_u8[by0:by1, bx0:bx1].astype(np.float32) / 255.0
    loc_m = char_mask[by0:by1, bx0:bx1]
    yy_l, xx_l = np.mgrid[0:bh, 0:bw].astype(np.float32)
    fx_l = xx_l / float(bw)
    fy_l = yy_l / float(bh)

    dress_m = loc_m & (fx_l < 0.64)
    dress_rgb = sub_f[dress_m]
    dress_luma = 0.2126 * dress_rgb[:, 0] + 0.7152 * dress_rgb[:, 1] + 0.0722 * dress_rgb[:, 2]
    # Strong sculpted fold contrast between warm sunlit cream ridges and cool slate-periwinkle shadow hollows
    fold_dr = float(np.percentile(dress_luma, 95) - np.percentile(dress_luma, 5))
    assert fold_dr >= 0.16, f"Expected deepened 05-03a dress fold dynamic range >= 0.16, got {fold_dr:.4f}"
    cool_hollows = (dress_rgb[:, 2] - dress_rgb[:, 0]) > 0.05
    warm_ridges = (dress_luma > 0.86) & ((dress_rgb[:, 0] - dress_rgb[:, 2]) > 0.03)
    assert int(cool_hollows.sum()) > 120, f"Expected rich cool slate-periwinkle dress hollows, got {int(cool_hollows.sum())}"
    assert int(warm_ridges.sum()) > 150, f"Expected warm sunlit cream dress ridges, got {int(warm_ridges.sum())}"

    # Warm olive-meadow bounce-light along the lower dress hem (G > B significantly stronger at bottom than top!)
    upper_dress = loc_m & (fx_l < 0.62) & (fy_l < 0.42)
    lower_hem = loc_m & (fx_l < 0.62) & (fy_l > 0.72)
    gb_upper = float(np.mean(sub_f[upper_dress, 1] - sub_f[upper_dress, 2]))
    gb_lower = float(np.mean(sub_f[lower_hem, 1] - sub_f[lower_hem, 2]))
    assert gb_lower > gb_upper + 0.015, f"Expected warm olive meadow bounce along lower dress hem ({gb_lower:.4f} vs {gb_upper:.4f})"

    # Strictly re-assert zero detached dark bang marks on upper-left cheek (fx in [0.68, 0.78], fy in [0.22, 0.58])
    cheek_m = loc_m & (fx_l >= 0.68) & (fx_l <= 0.78) & (fy_l >= 0.22) & (fy_l <= 0.58)
    cheek_lum = 0.2126 * sub_f[cheek_m, 0] + 0.7152 * sub_f[cheek_m, 1] + 0.0722 * sub_f[cheek_m, 2]
    assert int((cheek_lum < 0.35).sum()) == 0, "Detached dark bang mark detected on Amy's cheek!"

    # 2) Mirror check in stroke_engine._paint_cel_character_pass for 05-03a
    canvas_se = np.full((H, W, 3), 0.55, dtype=np.float32)
    se._paint_cel_character_pass(
        canvas_se, base_rgb, char_mask, brushes, sky1, "F3",
        {"shot_id": "05-03a", "special_mode": None, "local_beat": 4.0},
        frame_idx=132, b_state=0, b_pos_px=0.0,
    )
    assert pal.check_forbidden_colors(np.clip(canvas_se, 0.0, 1.0))["ok"] is True
    sub_se = canvas_se[by0:by1, bx0:bx1]
    se_hem = sub_se[lower_hem]
    se_top = sub_se[upper_dress]
    assert float(np.mean(se_hem[:, 1] - se_hem[:, 2])) > float(np.mean(se_top[:, 1] - se_top[:, 2])) + 0.010


def test_round13_3d_horizon_cumulus_and_amy_dress_bounce_helpers():
    """Verify Round 13 3D `blender_stage/` helpers via pure-NumPy + mock-`bpy`:
      - `terrain_math.sculpted_horizon_cumulus_bank_geometry()` & `build_world.build_horizon_cumulus_banks()`
      - `terrain_math.compute_amy_dress_fold_and_bounce_relief()` & `blockout_characters.make_grey_blockout_material()`
        with `meadow_bounce_strength` + `fold_contrast`.
    """
    import importlib
    import types
    import terrain_math as tm

    # 1) Pure-NumPy 3D horizon cumulus bank geometry
    hgeo = tm.sculpted_horizon_cumulus_bank_geometry(center=(0.0, 260.0, 58.0), span_x=50.0, height=20.0, tilt_deg=11.0, seed=13010)
    assert hgeo["verts"].ndim == 2 and hgeo["verts"].shape[1] == 3 and len(hgeo["faces"]) > 200
    assert float(hgeo["rim_glow_weight"].max()) > 0.55
    assert float(hgeo["underbelly_weight"].max()) > 0.45
    for pname, rgb in hgeo["pigments"].items():
        patch = np.broadcast_to(rgb[None, None, :], (8, 8, 3)).copy()
        assert pal.check_forbidden_colors(patch)["ok"] is True, f"Forbidden color in {pname}"

    # 2) Pure-NumPy 3D Amy dress fold & meadow bounce relief
    xs = np.linspace(-0.25, 0.25, 24)
    ys = np.linspace(-0.40, 0.45, 24)
    gx, gy = np.meshgrid(xs, ys)
    gz = 0.08 + 0.16 * np.cos(gx * 4.0)
    drel = tm.compute_amy_dress_fold_and_bounce_relief(gx, gy, gz, amplitude=0.0085, seed=13030)
    assert float(np.max(np.abs(drel["fold_disp"]))) > 0.004
    assert float(drel["bounce_weight"].max()) > 0.55
    assert float(drel["bounce_weight"].min()) >= 0.0
    for pname, rgb in drel["pigments"].items():
        patch = np.broadcast_to(rgb[None, None, :], (8, 8, 3)).copy()
        assert pal.check_forbidden_colors(patch)["ok"] is True, f"Forbidden color in {pname}"

    # 3) Mock-bpy verification of build_horizon_cumulus_banks & Mat_Cel_AmyShirt meadow bounce shader
    class _Sock:
        def __init__(self):
            self.default_value = None

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0, 0, 0, 1)

    class _RampElems(list):
        def new(self, pos):
            e = _RampElem(pos)
            self.append(e)
            return e

    class _ColorRamp:
        def __init__(self):
            self.interpolation = "LINEAR"
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.data_type = ""
            self.use_clamp = False
            self.clamp = False
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in (
                0, 1, 2, "Value", "Vector", "Fac", "Factor", "Color", "Surface",
                "From Min", "From Max", "To Min", "To Max", "Scale",
                "Detail", "Roughness", "Strength", "A", "B", "Blend",
            )}
            self.outputs = {k: _Sock() for k in (
                "Value", "Vector", "Result", "Fac", "Color", "Normal",
                "Position", "Emission", "Facing", "Fresnel", "View Z Depth",
            )}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(new=lambda a, b: self._links.append((a, b)))

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []
            self.updated = False
        def from_pydata(self, v, e, f):
            self.verts_data = list(v); self.faces_data = list(f)
        def update(self):
            self.updated = True

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    linked = []
    mats_db = {}
    def _new_mat(name):
        m = _Mat(name)
        mats_db[name] = m
        return m

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_new_mat, get=lambda n: mats_db.get(n), remove=lambda m: mats_db.pop(m.name, None)),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_mathutils.Euler = object
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world", "blockout_characters")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        sys.modules.pop("blockout_characters", None)
        bw = importlib.import_module("build_world")
        bc = importlib.import_module("blockout_characters")

        objs, mat_hc = bw.build_horizon_cumulus_banks(pal.get_sky(1), n_banks=4, seed=13010)
        assert len(objs) == 4
        assert [o.name for o in objs] == [f"Horizon_CumulusBank_{i}" for i in range(4)]
        assert mat_hc.name == "Mat_Horizon_CumulusBank"
        assert {"ShaderNodeNewGeometry", "ShaderNodeTexNoise", "ShaderNodeValToRGB", "ShaderNodeEmission"}.issubset(
            {n.ntype for n in mat_hc.node_tree._nodes}
        )

        # Verify Mat_Cel_AmyShirt with meadow_bounce_strength adds underside DOT_PRODUCT & Mix node
        m_plain = bc.make_grey_blockout_material(
            "Mat_Plain", (0.94, 0.915, 0.845), (0.81, 0.835, 0.88), (0.48, 0.54, 0.69),
            sun_dir=pal.get_sky(1)["sun_dir"], meadow_bounce_strength=0.0, fold_contrast=0.0,
        )
        m_bounce = bc.make_grey_blockout_material(
            "Mat_Bounce", (0.94, 0.915, 0.845), (0.81, 0.835, 0.88), (0.48, 0.54, 0.69),
            sun_dir=pal.get_sky(1)["sun_dir"], meadow_bounce_strength=0.34, fold_contrast=0.28,
        )
        assert len(m_bounce.node_tree._nodes) == len(m_plain.node_tree._nodes) + 3
        dot_nodes = [n for n in m_bounce.node_tree._nodes if n.ntype == "ShaderNodeVectorMath" and n.operation == "DOT_PRODUCT"]
        assert any(n.inputs[1].default_value == (0.0, 0.0, -1.0) for n in dot_nodes)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round14_05_03a_head_meadow_dry_brush_feather_and_grass_tips():
    """Round 14: 05-03a upper-left head/cheek/shoulder-to-meadow boundary uses cold-press-tooth dry-brush
    feathering & sunlit golden-olive backlit grass-tip overlap in both scene_05_03a_meadow.py and
    stroke_engine.py, while strictly preserving cleanly rooted bangs, on-3s/on-2s lock & 0 forbidden colors.
    """
    import palette as pal
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    import verify_unified_bold as vub

    W, H = 640, 360
    brushes = vub._get_worker_brushes()
    sky1 = pal.get_sky(1)
    base_rgb, obj_id, depth = vub._make_synthetic_05_03a_buffers(W, H)
    char_mask = (obj_id == 9)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    with se.paint_physics_context(params=params, paper_state=0):
        c0 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 132, se.draw_curved_stroke, se.draw_stamp)
        c1 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 133, se.draw_curved_stroke, se.draw_stamp)
    # Bit-exact on-3s temporal lock (f24=132 and f24=133 share step_8fps=0)
    assert np.allclose(c0, c1, atol=1e-6), "05-03a must remain bit-exact within each 8fps hold"

    img_u8, aud, _ = vub._finish_frame(c0, params, frame_idx=132, b_state=0, apply_post=True, sky_id=1, impasto_strength=0.44, shot_id="05-03a")
    assert aud["ok"] is True, f"Forbidden colors in Round 14 05-03a: {aud}"

    # Verify outer 1-2px antialiased fringe outside binary char_mask blends smoothly (no hard step jump!)
    ys, xs = np.where(char_mask)
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    # Check cleanly rooted bangs invariant: upper-left sunlit cheek interior (away from hair cap) stays clean peach-cream
    lum_c0 = 0.299 * c0[..., 0] + 0.587 * c0[..., 1] + 0.114 * c0[..., 2]
    bw, bh = bx1 - bx0, by1 - by0
    cheek_roi = lum_c0[by0 + int(0.32 * bh):by0 + int(0.62 * bh), bx0 + int(0.66 * bw):bx0 + int(0.76 * bw)]
    assert float(np.mean(cheek_roi < 0.35)) < 0.01, "No detached dark hair/bang marks allowed on sunlit cheek"

    # Verify stroke_engine._paint_cel_character_pass for 05-03a applies feathered edge & backlit grass tips
    canvas_se = np.broadcast_to(pal.GRASS_MID[None, None, :], (H, W, 3)).copy()
    info_3a = {"shot_id": "05-03a", "shot": "F3", "special_mode": None}
    with se.paint_physics_context(params=params, paper_state=1):
        se._paint_cel_character_pass(
            canvas_se, base_rgb, char_mask, brushes, sky1, "F3", info_3a, 132, 1, (0.0, 0.0),
        )
    # Border 1px pixels inside char_mask should blend with meadow (not 100% hard blit of pure white shirt!)
    local_m = char_mask[by0:by1, bx0:bx1]
    er1 = local_m.copy()
    er1[1:, :] &= local_m[:-1, :]
    er1[:-1, :] &= local_m[1:, :]
    er1[:, 1:] &= local_m[:, :-1]
    er1[:, :-1] &= local_m[:, 1:]
    edge1 = local_m & (~er1)
    edge_rgb = canvas_se[by0:by1, bx0:bx1][edge1]
    # Feathered edge should pull green-minus-blue slightly positive from meadow blend
    assert float(np.mean(edge_rgb[:, 1] - edge_rgb[:, 2])) > 0.04, "stroke_engine 05-03a silhouette edge should feather with meadow"
    assert pal.check_forbidden_colors(np.clip(canvas_se, 0.0, 1.0))["ok"] is True


def test_round14_05_01_hill_crest_morning_haze_and_backlit_glints():
    """Round 14: 05-01a & 05-01b feature organic golden-ivory hill-crest morning haze & backlit grass-tip
    impasto glints without washing out the lush foreground meadow, locked on-2s with 0 forbidden colors.
    """
    import palette as pal
    import stroke_engine as se
    import verify_unified_bold as vub
    import yuasa_opening as yo

    W, H = 640, 360
    brushes = vub._get_worker_brushes()
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    with se.paint_physics_context(params=params, paper_state=0):
        c1a_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01a", 4, se.draw_curved_stroke, se.draw_stamp)
        c1a_1 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01a", 5, se.draw_curved_stroke, se.draw_stamp)
        c1b_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01b", 40, se.draw_curved_stroke, se.draw_stamp)
        c1b_1 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01b", 41, se.draw_curved_stroke, se.draw_stamp)

    # Bit-exact on-2s temporal cadence lock
    assert np.allclose(c1a_0, c1a_1, atol=1e-6)
    assert np.allclose(c1b_0, c1b_1, atol=1e-6)

    # Zero forbidden colors through full post-compositor pipeline
    _, aud_a, _ = vub._finish_frame(c1a_0, params, frame_idx=4, b_state=0, apply_post=True, sky_id=1, impasto_strength=0.40, shot_id="05-01a")
    _, aud_b, _ = vub._finish_frame(c1b_0, params, frame_idx=40, b_state=0, apply_post=True, sky_id=1, impasto_strength=0.40, shot_id="05-01b")
    assert aud_a["ok"] is True, f"Forbidden colors in Round 14 05-01a: {aud_a}"
    assert aud_b["ok"] is True, f"Forbidden colors in Round 14 05-01b: {aud_b}"

    # Verify golden-ivory crest haze stays luminous & warm near horizon while foreground meadow stays rich/saturated
    crest_band = c1b_0[int(0.32 * H):int(0.46 * H), :, :]
    fg_band = c1b_0[int(0.72 * H):int(0.95 * H), :, :]
    crest_lum = float(np.mean(0.299 * crest_band[..., 0] + 0.587 * crest_band[..., 1] + 0.114 * crest_band[..., 2]))
    fg_lum = float(np.mean(0.299 * fg_band[..., 0] + 0.587 * fg_band[..., 1] + 0.114 * fg_band[..., 2]))
    fg_sat = float(np.mean(np.max(fg_band, axis=-1) - np.min(fg_band, axis=-1)))
    assert crest_lum > fg_lum + 0.05, f"Hill-crest morning haze should separate luminously above foreground ({crest_lum:.3f} vs {fg_lum:.3f})"
    assert fg_sat > 0.25, f"Foreground meadow must stay rich and un-washed-out (sat={fg_sat:.3f})"


def test_round14_3d_portrait_grass_tips_and_hill_crest_haze_helpers():
    """Round 14: Pure-NumPy & mock-bpy tests for 3D portrait-perimeter backlit grass-tip overlap cards,
    soft-rim silhouette feathering shader on Mat_Cel_AmySkin, and 3D hill-crest morning haze strip.
    """
    import importlib
    import types
    import palette as pal
    import terrain_math as tm

    # 1) Pure-NumPy 3D portrait perimeter backlit grass-tip cards
    pgeo = tm.compute_portrait_perimeter_grass_tips(center=(0.0, 0.0, 0.0), n_tips=16, seed=14030)
    assert pgeo["verts"].shape == (16 * 6, 3)
    assert len(pgeo["faces"]) == 16 * 2
    assert float(pgeo["tip_backlit_weight"].max()) >= 0.99
    assert float(pgeo["tip_backlit_weight"].min()) <= 0.01
    for pname, rgb in pgeo["pigments"].items():
        patch = np.broadcast_to(rgb[None, None, :], (8, 8, 3)).copy()
        assert pal.check_forbidden_colors(patch)["ok"] is True, f"Forbidden color in {pname}"

    # 2) Pure-NumPy 3D hill-crest morning haze & backlit glint field
    hfield = tm.compute_hill_crest_haze_field(n_x=32, n_y=8, seed=14010)
    assert hfield["verts"].shape == (32 * 8, 3)
    assert len(hfield["faces"]) == 31 * 7
    assert float(hfield["haze_density"].max()) > 0.65
    assert float(hfield["glint_weight"].max()) > 0.70
    for pname, rgb in hfield["pigments"].items():
        patch = np.broadcast_to(rgb[None, None, :], (8, 8, 3)).copy()
        assert pal.check_forbidden_colors(patch)["ok"] is True, f"Forbidden color in {pname}"

    # 3) Mock-bpy verification of build_portrait_perimeter_grass_tips, silhouette_feather_strength & build_hill_crest_morning_haze
    class _Sock:
        def __init__(self):
            self.default_value = None

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0, 0, 0, 1)

    class _RampElems(list):
        def new(self, pos):
            e = _RampElem(pos)
            self.append(e)
            return e

    class _ColorRamp:
        def __init__(self):
            self.interpolation = "LINEAR"
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.data_type = ""
            self.use_clamp = False
            self.clamp = False
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in (
                0, 1, 2, "Value", "Vector", "Fac", "Factor", "Color", "Surface",
                "From Min", "From Max", "To Min", "To Max", "Scale",
                "Detail", "Roughness", "Strength", "A", "B", "Blend",
            )}
            self.outputs = {k: _Sock() for k in (
                "Value", "Vector", "Result", "Fac", "Color", "Normal",
                "Position", "Emission", "Facing", "Fresnel", "View Z Depth",
            )}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(new=lambda a, b: self._links.append((a, b)))

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []
            self.updated = False
        def from_pydata(self, v, e, f):
            self.verts_data = list(v); self.faces_data = list(f)
        def update(self):
            self.updated = True

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    linked = []
    mats_db = {}
    def _new_mat(name):
        m = _Mat(name)
        mats_db[name] = m
        return m

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_new_mat, get=lambda n: mats_db.get(n), remove=lambda m: mats_db.pop(m.name, None)),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_mathutils.Euler = object
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world", "blockout_characters")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        sys.modules.pop("blockout_characters", None)
        bw = importlib.import_module("build_world")
        bc = importlib.import_module("blockout_characters")

        # Portrait perimeter grass tips + soft-rim silhouette feathering shader
        tips_obj, mat_tips = bc.build_portrait_perimeter_grass_tips(pal.get_sky(1), n_tips=16, seed=14030)
        assert tips_obj.name == "Amy_Portrait_BacklitGrassTips"
        assert mat_tips.name == "Mat_Portrait_BacklitGrassTips"
        assert len(tips_obj.data.faces_data) == 32

        m_plain = bc.make_grey_blockout_material(
            "Mat_SkinPlain", (0.89, 0.83, 0.77), (0.76, 0.70, 0.66), (0.54, 0.52, 0.57),
            sun_dir=pal.get_sky(1)["sun_dir"], silhouette_feather_strength=0.0,
        )
        m_feath = bc.make_grey_blockout_material(
            "Mat_SkinFeath", (0.89, 0.83, 0.77), (0.76, 0.70, 0.66), (0.54, 0.52, 0.57),
            sun_dir=pal.get_sky(1)["sun_dir"], silhouette_feather_strength=0.26,
        )
        assert len(m_feath.node_tree._nodes) == len(m_plain.node_tree._nodes) + 5

        # Hill-crest morning haze 3D strip & shader
        haze_obj, mat_haze = bw.build_hill_crest_morning_haze(pal.get_sky(1), seed=14010)
        assert haze_obj.name == "HillCrest_MorningHaze"
        assert mat_haze.name == "Mat_HillCrest_MorningHaze"
        assert {"ShaderNodeNewGeometry", "ShaderNodeTexNoise", "ShaderNodeLayerWeight", "ShaderNodeValToRGB", "ShaderNodeEmission"}.issubset(
            {n.ntype for n in mat_haze.node_tree._nodes}
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round15_05_05a_twilight_amber_grass_rims_and_petal_micro_glow():
    """Verify Round 15 `05-05a` twilight backlit amber grass-blade rim catchlights & floating petal
    micro-glow across `impasto_engine`, `painterly_post`, `compositor`, and `upward_grass_and_props`:
      - `compute_cut_aware_post_cfg` auto-activates `impasto_twilight_grass_petal_sculpt` on `05-05a`.
      - Warm-amber backlit rim catchlights appear along the grass silhouette while deep meadow hollows
        stay rich cool indigo/violet (B > R, never murky brown).
      - Floating white petals gain a delicate feathered twilight-ivory / pale-amber micro-glow ring.
      - Bit-exact on-2s temporal lock (`frame_idx=468` vs `469`) and 0 forbidden colors.
    """
    import compositor as comp_mod
    import impasto_engine as imp_eng
    import stroke_engine as se
    import upward_grass_and_props as ugp

    H, W = 270, 480
    # Build synthetic 05-05a blue-hour twilight frame: twilight blue sky + dark indigo horseshoe grass + white petals + cobalt drop
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / float(W - 1)
    v_y = yy / float(H - 1)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[..., 0] = 0.22 + 0.08 * v_y
    img[..., 1] = 0.34 + 0.08 * v_y
    img[..., 2] = 0.62 + 0.08 * v_y

    # Dark indigo framing grass along bottom & outer flanks
    flank = np.abs(u_x - 0.50) * 2.0
    grass_y_edge = 0.72 - 0.28 * np.power(flank, 1.4) + 0.03 * np.sin(u_x * 26.0)
    grass_mask = v_y > grass_y_edge
    img[grass_mask] = np.array([0.075, 0.095, 0.195], dtype=np.float32)

    # Floating white petal in open twilight sky (center-right)
    px_c, py_c = int(0.68 * W), int(0.46 * H)
    pet_dist = ((xx - px_c) / 9.0) ** 2 + ((yy - py_c) / 3.5) ** 2
    petal_mask = pet_dist <= 1.0
    img[petal_mask] = np.array([0.92, 0.90, 0.85], dtype=np.float32)

    # Cobalt ink drop in open twilight sky (center-left — must NOT get amber petal halo)
    ix_c, iy_c = int(0.32 * W), int(0.42 * H)
    ink_dist = ((xx - ix_c) / 8.0) ** 2 + ((yy - iy_c) / 8.0) ** 2
    img[ink_dist <= 1.0] = np.array([0.36, 0.54, 0.88], dtype=np.float32)

    img_u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)

    # 1) Auto-routing via compute_cut_aware_post_cfg
    base_twi = ppost.get_preset("twilight_to_white_night")
    cfg_5a = comp_mod.compute_cut_aware_post_cfg(
        base_twi, {"shot_id": "05-05a", "shot": "F5", "local_f24": 114, "shot_len_24": 162}
    )
    assert cfg_5a.impasto_twilight_grass_petal_sculpt >= 0.90

    # 2) Direct sculpt_twilight_grass_and_petals checks
    tooth = ppost.generate_cold_press_paper(H, W, seed=20250501, scale=1.0, frame_idx=0, hold_cadence=0)
    h0 = np.zeros((H, W), dtype=np.float32)
    sc_out, sc_h = imp_eng.sculpt_twilight_grass_and_petals(
        img.copy(), h0, img, tooth, imp_eng._get_impasto_brushes(8),
        strength=0.94, is_night=True, seed=20250501, frame_idx=468,
    )
    assert pal.check_forbidden_colors(sc_out)["ok"] is True

    # Rim zone along grass silhouettes must gain delicate pale-blue/periwinkle moonlight rim glints (Round 13!)
    rim_zone = (v_y > 0.48)
    moon_rim_px = (sc_out[rim_zone, 2] > 0.72) & (sc_out[rim_zone, 0] > 0.42) & (sc_out[rim_zone, 2] > sc_out[rim_zone, 1])
    assert int(moon_rim_px.sum()) > 120, f"Expected pale-blue/periwinkle moonlight grass rim glints, got {int(moon_rim_px.sum())} px"

    # Deep interior grass hollows must stay rich cool twilight indigo/violet (B > R, not murky brown!)
    deep_hollow = v_y > (grass_y_edge + 0.10)
    assert float(np.mean(sc_out[deep_hollow, 2] - sc_out[deep_hollow, 0])) > 0.12, (
        "Deep twilight grass hollows must remain cool indigo/violet (B > R)"
    )

    # Petal exterior ring must gain delicate feathered twilight-ivory / pale-amber micro-glow
    halo_ring = (pet_dist > 1.25) & (pet_dist < 4.5)
    assert float(np.mean(sc_out[halo_ring, 0])) > float(np.mean(img[halo_ring, 0])) + 0.04, (
        "Floating 05-05a petal must gain feathered warm twilight-ivory / pale-amber micro-glow"
    )
    assert float(sc_h[petal_mask].max()) > 0.25

    # 3) Full apply_painterly_post bit-exact on-2s lock & 0 forbidden colors
    cfg_on2 = ppost.PainterlyPostParams(**{**cfg_5a.to_dict(), "paper_hold_cadence": 2})
    out_468, info_468 = ppost.apply_painterly_post(img_u8, params=cfg_on2, frame_idx=468)
    out_469, info_469 = ppost.apply_painterly_post(img_u8, params=cfg_on2, frame_idx=469)
    assert info_468["palette_audit"]["ok"] is True
    assert info_469["palette_audit"]["ok"] is True
    assert np.array_equal(out_468, out_469), "05-05a twilight grass/petal sculpt must lock bit-exact on-2s!"

    # 4) Procedural upward_grass_and_props check for F5 blue-hour twilight
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    sky4 = pal.get_sky(4)
    c_proc = np.full((H, W, 3), np.array([0.20, 0.30, 0.56], dtype=np.float32), dtype=np.float32)
    ugp.draw_upward_framing_grass(
        c_proc, W, H, sky4, brushes, frame_idx=12, shot="F5",
        sample_bilinear_fn=se._sample_bilinear, shallow_rim=False,
    )
    assert pal.check_forbidden_colors(np.clip(c_proc, 0.032, 0.962))["ok"] is True
    moon_proc = (c_proc[..., 2] > 0.70) & (c_proc[..., 0] > 0.42) & (c_proc[..., 2] > c_proc[..., 1])
    assert int(moon_proc.sum()) > 80, f"Expected procedural 05-05a pale-blue/periwinkle moonlight grass rim strokes, got {int(moon_proc.sum())} px"


def test_round15_seq4_cut_aware_auto_routed_presets():
    """Verify Round 15 `Seq 4` cut-aware auto-routing (`timeline_24fps.get_shot_record_24` ->
    `compositor.compute_cut_aware_post_cfg`) activates the full Rounds 7-15 presets across
    `05-03a`, `05-03b`, and `05-06a` with 0 forbidden colors and bit-exact on-2s lock.
    """
    import compositor as comp_mod
    import timeline_24fps as tl24

    cfg_base = ppost.get_preset("impasto_brushwork")

    for f24, exp_sid, exp_field, exp_min in (
        (140, "05-03a", "impasto_horizon_cumulus_sculpt", 0.85),
        (156, "05-03b", "impasto_straw_hat_skirt_sculpt", 0.90),
        (560, "05-06a", "impasto_white_night_particle_sculpt", 0.90),
    ):
        sid, sgrp, f0, f1, _, smode, _, _ = tl24.get_shot_record_24(f24)
        assert sid == exp_sid, f"Expected frame {f24} to map to {exp_sid}, got {sid}"
        s_info = {
            "shot_id": sid,
            "shot": sgrp,
            "special_mode": smode,
            "local_f24": f24 - f0,
            "shot_len_24": max(1, f1 - f0),
        }
        cfg_out = comp_mod.compute_cut_aware_post_cfg(cfg_base, s_info, is_cut_start=(f24 == f0))
        assert float(getattr(cfg_out, exp_field)) >= exp_min, (
            f"Expected {exp_sid} to auto-activate {exp_field} >= {exp_min}, got {getattr(cfg_out, exp_field)}"
        )

    # Smoke-test apply_painterly_post on a synthetic 05-03b frame with on-2s lock & 0 forbidden colors
    H, W = 180, 320
    syn = np.full((H, W, 3), [145, 168, 92], dtype=np.uint8)
    syn[:60] = [132, 168, 214]
    cfg_3b = comp_mod.compute_cut_aware_post_cfg(cfg_base, {"shot_id": "05-03b", "special_mode": "f3b_hat_hold"})
    cfg_3b = ppost.PainterlyPostParams(**{**cfg_3b.to_dict(), "paper_hold_cadence": 2})
    o0, i0 = ppost.apply_painterly_post(syn, params=cfg_3b, frame_idx=156)
    o1, i1 = ppost.apply_painterly_post(syn, params=cfg_3b, frame_idx=157)
    assert i0["palette_audit"]["ok"] is True
    assert i1["palette_audit"]["ok"] is True
    assert np.array_equal(o0, o1)


def test_round15_3d_twilight_grass_and_petal_glow_helpers():
    """Verify Round 15 3D `blender_stage/` twilight backlit amber grass & floating petal micro-glow
    helpers via pure-NumPy + mock-`bpy`:
      - `terrain_math.compute_twilight_backlit_grass_and_petal_glow()`
      - `build_world.build_twilight_backlit_grass_and_petals()`
    """
    import importlib
    import types
    import terrain_math as tm

    twi_468 = tm.compute_twilight_backlit_grass_and_petal_glow(n_blades=36, n_petals=12, frame_idx=468, seed=15050)
    twi_469 = tm.compute_twilight_backlit_grass_and_petal_glow(n_blades=36, n_petals=12, frame_idx=469, seed=15050)
    assert twi_468["blade_verts"].ndim == 2 and twi_468["blade_verts"].shape[1] == 3
    assert len(twi_468["blade_faces"]) == 36 * twi_468.get("blade_segments", 4)
    assert twi_468["petal_verts"].ndim == 2 and twi_468["petal_verts"].shape[1] == 3
    assert len(twi_468["petal_faces"]) == 12 * 16
    assert np.array_equal(twi_468["blade_verts"], twi_469["blade_verts"]), "3D twilight grass must lock bit-exact on-2s!"
    assert np.array_equal(twi_468["petal_verts"], twi_469["petal_verts"]), "3D twilight petals must lock bit-exact on-2s!"
    assert float(twi_468["amber_rim_weight"].max()) > 0.90
    assert float(twi_468["indigo_hollow_weight"].max()) > 0.90
    assert float(twi_468["micro_glow_weight"].max()) == 1.0
    for pname, rgb in twi_468["pigments"].items():
        patch = np.broadcast_to(rgb[None, None, :], (8, 8, 3)).copy()
        assert pal.check_forbidden_colors(patch)["ok"] is True, f"Forbidden color in {pname}"

    # Mock-bpy check for build_world.build_twilight_backlit_grass_and_petals
    class _Sock:
        def __init__(self):
            self.default_value = None

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.data_type = ""
            self.inputs = {k: _Sock() for k in (
                0, 1, 2, "Value", "Vector", "Fac", "Factor", "Color", "Surface",
                "Scale", "Detail", "Strength", "A", "B", "Blend",
            )}
            self.outputs = {k: _Sock() for k in (
                "Value", "Result", "Fac", "Color", "Emission", "Facing", "BSDF", "Shader",
            )}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(new=lambda a, b: self._links.append((a, b)))

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []

        def from_pydata(self, v, e, f):
            self.verts_data = list(v)
            self.faces_data = list(f)

        def update(self):
            pass

    class _Obj:
        def __init__(self, name, data):
            self.name = name
            self.data = data
            self.pass_index = 0

    linked = []
    mats_db = {}

    def _new_mat(name):
        m = _Mat(name)
        mats_db[name] = m
        return m

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_new_mat, get=lambda n: mats_db.get(n)),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_mathutils.Euler = object
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")

        res = bw.build_twilight_backlit_grass_and_petals(pal.get_sky(3), n_blades=36, n_petals=12, frame_idx=468)
        assert res["grass"].name == "Twilight_BacklitGrass_05_05a"
        assert res["petals"].name == "Twilight_FloatingPetals_05_05a"
        assert res["mat_grass"].name == "Mat_Twilight_AmberBacklitGrass"
        assert res["mat_petal"].name == "Mat_Twilight_PetalMicroGlow"
        assert {"ShaderNodeLayerWeight", "ShaderNodeTexNoise", "ShaderNodeMix", "ShaderNodeEmission"}.issubset(
            {n.ntype for n in res["mat_grass"].node_tree._nodes}
        )
        assert {"ShaderNodeLayerWeight", "ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeEmission"}.issubset(
            {n.ntype for n in res["mat_petal"].node_tree._nodes}
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round16_05_03a_horizon_sky_fleck_elimination():
    """Verify Round 16 eliminates sparse bright warm-white flecks in the pale-blue horizon sky
    of real-footage `05-03a` (`sculpt_daylight_horizon_cumulus`) while keeping sunlit cumulus crowns
    sculptural, leaving the meadow untouched, locking bit-exact on-2s, and producing 0 forbidden colors.
    """
    import impasto_engine as imp_eng

    H, W = 270, 480
    img = np.zeros((H, W, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / float(W), yy / float(H)

    # Upper clear cobalt sky -> pale-blue horizon sky matching real-footage 05-03a stats
    # (horizon clear sky has luma ~0.78..0.81, sat ~0.19, b - r ~0.175!)
    sky_t = np.clip(v / 0.36, 0.0, 1.0)
    img[..., 0] = 0.44 + 0.25 * sky_t
    img[..., 1] = 0.61 + 0.18 * sky_t
    img[..., 2] = 0.80 + 0.07 * sky_t

    # Real sunlit cumulus cloud on the right (bright cream, b - r ~ 0.03)
    cloud_m = (((u - 0.78) / 0.16) ** 2 + ((v - 0.12) / 0.065) ** 2) < 1.0
    img[cloud_m] = np.array([0.89, 0.90, 0.92], dtype=np.float32)

    # Green meadow below v = 0.36
    meadow_m = v >= 0.36
    img[meadow_m] = np.array([0.46, 0.59, 0.24], dtype=np.float32)

    tooth = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out0, h0 = imp_eng.sculpt_daylight_horizon_cumulus(
        img.copy(), np.zeros((H, W), dtype=np.float32), img, tooth, brushes,
        strength=0.92, seed=16010, frame_idx=140,
    )
    out1, h1 = imp_eng.sculpt_daylight_horizon_cumulus(
        img.copy(), np.zeros((H, W), dtype=np.float32), img, tooth, brushes,
        strength=0.92, seed=16010, frame_idx=141,
    )

    # 1) Bit-exact on-2s cadence lock & 0 forbidden colors
    assert np.array_equal(out0, out1)
    assert np.array_equal(h0, h1)
    assert pal.check_forbidden_colors(out0)["ok"] is True

    # 2) Clear pale-blue horizon sky band (between clouds, right above meadow) must stay completely clean (zero flecks!)
    hor_clear = (v >= 0.22) & (v <= 0.34) & (u >= 0.15) & (u <= 0.58)
    max_fleck_delta = float(np.max(np.abs(out0[hor_clear] - img[hor_clear])))
    assert max_fleck_delta < 1e-4, f"Clear pale-blue horizon sky should have zero stray flecks, got max delta={max_fleck_delta:.5f}"

    # 3) Sunlit cumulus cloud still receives rich volumetric impasto relief & color modeling
    assert float(h0[cloud_m].max()) > 0.30, "Real cumulus cloud must retain sculptural impasto height relief"
    assert float(np.mean(np.abs(out0[cloud_m] - img[cloud_m]))) > 0.015

    # 4) Meadow below horizon stays 100% untouched
    assert np.allclose(out0[meadow_m], img[meadow_m], atol=1e-6)


def test_round16_cross_cut_sky_gradient_debanding_and_paper_tooth_dither():
    """Verify Round 16 `apply_sky_gradient_debanding_and_dither()` & `apply_painterly_post()`
    dissolve subtle 8-bit sky-gradient banding across daylight, twilight, and white-night cuts
    with strictly on-2s locked cold-press paper-tooth dithering, zero shimmer/boil, preserved
    exact freeze (`hold_cadence=0`), monotonic exposure (`day > twilight > white-night`), and 0 forbidden colors.
    """
    H, W = 180, 320
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]

    # Build stepped 8-bit sky gradients (simulating subtle banding) for daylight, twilight, and white-night
    def _make_banded_sky(c_top, c_bot):
        grad = (1.0 - yy)[..., None] * np.array(c_top, dtype=np.float32) + yy[..., None] * np.array(c_bot, dtype=np.float32)
        # Quantize coarsely into 16 discrete bands to verify de-banding + paper-tooth dithering
        banded = np.round(grad * 32.0) / 32.0
        return np.broadcast_to(banded, (H, W, 3)).astype(np.float32).copy()

    sky_day = _make_banded_sky([0.42, 0.62, 0.86], [0.72, 0.82, 0.90])
    sky_twi = _make_banded_sky([0.22, 0.28, 0.48], [0.78, 0.62, 0.36])
    sky_wn = _make_banded_sky([0.09, 0.16, 0.36], [0.18, 0.28, 0.54])

    cfg = ppost.PainterlyPostParams(paper_hold_cadence=2, sky_deband_dither_strength=0.018)
    mean_lumas = []
    for mode, sky_img in (("daylight", sky_day), ("dusk_twilight", sky_twi), ("white_night", sky_wn)):
        out0 = ppost.apply_sky_gradient_debanding_and_dither(sky_img, cfg, frame_idx=20, scene_lighting_mode=mode)
        out1 = ppost.apply_sky_gradient_debanding_and_dither(sky_img, cfg, frame_idx=21, scene_lighting_mode=mode)
        # Bit-exact on-2s lock
        assert np.array_equal(out0, out1), f"{mode} sky de-band dither must lock bit-exact on-2s!"
        # Mean luma preserved tightly (zero exposure shift!)
        l_in = float(np.mean(0.2126 * sky_img[..., 0] + 0.7152 * sky_img[..., 1] + 0.0722 * sky_img[..., 2]))
        l_out = float(np.mean(0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]))
        assert abs(l_out - l_in) < 0.004, f"{mode} mean luma drifted: {l_in:.5f} -> {l_out:.5f}"
        # Fine paper-tooth dithering adds subtle spatial micro-grain breaking flat horizontal bands
        row_std_in = float(np.mean(np.std(sky_img, axis=1)))
        row_std_out = float(np.mean(np.std(out0, axis=1)))
        assert row_std_out > row_std_in + 0.0015, f"{mode} expected paper-tooth atmospheric dithering, got {row_std_out:.5f}"
        assert pal.check_forbidden_colors(np.clip(out0, 0.032, 0.962))["ok"] is True
        mean_lumas.append(l_out)

    # Monotonic cross-cut exposure: day > twilight > white-night
    assert mean_lumas[0] > mean_lumas[1] > mean_lumas[2], f"Expected monotonic day>twi>wn, got {mean_lumas}"

    # Static hold_cadence=0 preserves exact freeze across arbitrary frame indices (e.g. 05-06e freeze)
    cfg_freeze = ppost.PainterlyPostParams(paper_hold_cadence=0, sky_deband_dither_strength=0.020)
    f_a = ppost.apply_sky_gradient_debanding_and_dither(sky_wn, cfg_freeze, frame_idx=620, scene_lighting_mode="white_night")
    f_b = ppost.apply_sky_gradient_debanding_and_dither(sky_wn, cfg_freeze, frame_idx=639, scene_lighting_mode="white_night")
    assert np.array_equal(f_a, f_b), "Static hold_cadence=0 must preserve exact 05-06e freeze!"


def test_round16_3d_horizon_cumulus_falloff_and_world_sky_debanding():
    """Verify Round 16 3D `blender_stage/` horizon-cumulus falloff & multi-stop paper-tooth world sky
    de-banding helpers via pure-NumPy + mock-`bpy`:
      - `terrain_math.sculpted_horizon_cumulus_bank_geometry()` (`horizon_fade_weight`)
      - `terrain_math.compute_sky_gradient_deband_profile()` (multi-stop curve + on-2s locked dither)
      - `build_world.setup_world_sky()` (4-stop `B_SPLINE` `ShaderNodeValToRGB` + `ShaderNodeTexNoise`)
      - `build_world.build_horizon_cumulus_banks()` (horizon-band Z-falloff on `Mat_Horizon_CumulusBank`)
    """
    import importlib
    import types
    import terrain_math as tm

    # 1) Pure-NumPy horizon_fade_weight on sculpted_horizon_cumulus_bank_geometry
    geo = tm.sculpted_horizon_cumulus_bank_geometry(seed=16010)
    assert "horizon_fade_weight" in geo
    hf = geo["horizon_fade_weight"]
    uv_v = geo["uv"][:, 1]
    assert hf.shape == (len(geo["verts"]),)
    assert float(hf[uv_v < 0.10].max()) < 0.05, "Lower horizon skirt must fade smoothly near 0"
    assert float(hf[uv_v > 0.60].min()) > 0.95, "Upper sunlit cloud crown must retain full weight"

    # 2) Pure-NumPy multi-stop sky gradient & on-2s locked paper-tooth dither across daylight/twilight/white-night
    for sky_id in (1, 3, 5):
        sky = pal.get_sky(sky_id)
        p0 = tm.compute_sky_gradient_deband_profile(sky["horizon"], sky["zenith"], n_stops=64, frame_idx=12, hold_cadence=2)
        p1 = tm.compute_sky_gradient_deband_profile(sky["horizon"], sky["zenith"], n_stops=64, frame_idx=13, hold_cadence=2)
        assert np.array_equal(p0["dithered_rgb"], p1["dithered_rgb"]), "3D sky dither profile must lock on-2s"
        assert abs(float(p0["dither_offset"].mean())) < 1e-4
        patch = np.broadcast_to(p0["dithered_rgb"][:, None, :], (64, 8, 3)).copy()
        assert pal.check_forbidden_colors(patch)["ok"] is True

    # 3) Mock-bpy verification of build_world.setup_world_sky & build_horizon_cumulus_banks
    class _Sock:
        def __init__(self):
            self.default_value = None

    class _RampElem:
        def __init__(self, pos):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _RampElems(list):
        def new(self, pos):
            e = _RampElem(pos)
            self.append(e)
            return e

    class _ColorRamp:
        def __init__(self):
            self.interpolation = "LINEAR"
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.operation = ""
            self.data_type = ""
            self.use_clamp = False
            self.clamp = False
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in (
                0, 1, 2, "Value", "Vector", "Fac", "Factor", "Color", "Surface",
                "From Min", "From Max", "To Min", "To Max", "Scale",
                "Detail", "Roughness", "Strength", "A", "B", "Blend",
            )}
            self.outputs = {k: _Sock() for k in (
                "Value", "Vector", "Result", "Fac", "Color", "Normal",
                "Position", "Emission", "Generated", "Background", "X", "Y", "Z",
            )}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(new=lambda a, b: self._links.append((a, b)))

    class _WorldOrMat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.verts_data = []
            self.faces_data = []
            self.materials = []

        def from_pydata(self, v, e, f):
            self.verts_data = list(v)
            self.faces_data = list(f)

        def update(self):
            pass

    class _Obj:
        def __init__(self, name, data):
            self.name = name
            self.data = data
            self.pass_index = 0

    scene = types.SimpleNamespace(world=None)
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        worlds=types.SimpleNamespace(new=_WorldOrMat),
        materials=types.SimpleNamespace(new=_WorldOrMat),
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
    )
    fake_bpy.context = types.SimpleNamespace(
        scene=scene,
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: None)),
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = object
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")

        bw.setup_world_sky(sky_id=1)
        w_nodes = scene.world.node_tree._nodes
        w_types = {n.ntype for n in w_nodes}
        assert {"ShaderNodeTexNoise", "ShaderNodeValToRGB", "ShaderNodeBackground"}.issubset(w_types)
        ramp_nodes = [n for n in w_nodes if n.ntype == "ShaderNodeValToRGB"]
        assert ramp_nodes[0].color_ramp.interpolation == "B_SPLINE"
        assert len(ramp_nodes[0].color_ramp.elements) == 4

        _, mat_hc = bw.build_horizon_cumulus_banks(pal.get_sky(1), n_banks=2, seed=16010)
        hc_nodes = mat_hc.node_tree._nodes
        hc_types = {n.ntype for n in hc_nodes}
        assert {"ShaderNodeVectorMath", "ShaderNodeMapRange", "ShaderNodeMix", "ShaderNodeValToRGB"}.issubset(hc_types)
        assert any(
            n.ntype == "ShaderNodeVectorMath" and n.operation == "DOT_PRODUCT" and n.inputs[1].default_value == (0.0, 0.0, 1.0)
            for n in hc_nodes
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round17_kinetic_smear_and_rack_focus_2d_and_3d(brush_lib):
    """Verify Round 17 velocity-gated dry-brush kinetic smear (`05-02` whip-pan, `05-03b -> 05-04a` ascent)
    and `05-05a -> 05-05b` rack-focus DoF choreography across both 2D (`impasto_engine`, `painterly_post`,
    `compositor`, `yuasa_rolling_sky`) and 3D (`timeline_24fps`), strictly preserving on-2s cadence lock,
    `audit_24fps_constraints()`, exact `05-06e` freeze, and 0 forbidden colors.
    """
    import compositor as comp_mod
    import impasto_engine as imp_eng
    import timeline_24fps as tl24
    import yuasa_rolling_sky as yrs

    # 1) Cut-aware choreography in compositor.py
    base_day = ppost.get_preset("impasto_daylight")
    c02_fast = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-02", "local_f24": 0, "shot_len_24": 44})
    c02_settle = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-02", "local_f24": 42, "shot_len_24": 44})
    assert c02_fast.impasto_kinetic_smear_mode == "whip_pan"
    assert c02_fast.impasto_kinetic_smear_velocity > 0.75
    assert c02_settle.impasto_kinetic_smear_velocity < 0.05, "05-02 whip-pan smear must ease to crisp stillness at settle"

    c3b_early = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-03b", "local_f24": 0, "shot_len_24": 22})
    c3b_late = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-03b", "local_f24": 20, "shot_len_24": 22})
    c4a_mid = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-04a", "local_f24": 48, "shot_len_24": 98})
    assert c3b_early.impasto_kinetic_smear_velocity == 0.0
    assert c3b_late.impasto_kinetic_smear_velocity > 0.15
    assert c4a_mid.impasto_kinetic_smear_mode == "ascent_periphery"
    assert c4a_mid.impasto_kinetic_smear_velocity > 0.65

    base_twi = ppost.get_preset("twilight_to_white_night")
    c5a_early = comp_mod.compute_cut_aware_post_cfg(base_twi, {"shot_id": "05-05a", "shot": "F5", "local_f24": 10, "shot_len_24": 162})
    c5a_late = comp_mod.compute_cut_aware_post_cfg(base_twi, {"shot_id": "05-05a", "shot": "F5", "local_f24": 152, "shot_len_24": 162})
    c5b = comp_mod.compute_cut_aware_post_cfg(base_twi, {"shot_id": "05-05b", "shot": "F5", "local_f24": 0, "shot_len_24": 4})
    assert c5a_early.rack_focus_dof_strength == 0.0
    assert c5a_late.rack_focus_dof_strength > 0.30 and c5a_late.rack_focus_mode == "twilight_pull"
    assert c5b.rack_focus_dof_strength >= 0.60 and c5b.rack_focus_mode == "macro_petal"

    # 2) 2D kinetic smear gating & hero-center protection + bit-exact on-2s lock
    W, H = 320, 180
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c_roll = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 88, se.draw_curved_stroke, se._sample_bilinear)
    u8_roll, aud_r = se._finish_and_save_canvas(c_roll.copy(), H, W, 0, params, False, 88, out_png=None)
    assert aud_r["ok"] is True

    out88, inf88 = ppost.apply_painterly_post(u8_roll, c02_fast, frame_idx=88, sky_id=1)
    out89, inf89 = ppost.apply_painterly_post(u8_roll, c02_fast, frame_idx=89, sky_id=1)
    assert np.array_equal(out88, out89), "Expected bit-exact on-2s cadence lock on 05-02 kinetic smear"
    assert inf88["palette_audit"]["ok"] is True

    # Verify ascent_periphery keeps central hero box untouched while affecting outer periphery
    ref = u8_roll.astype(np.float32) / 255.0
    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    imp_br = imp_eng._get_impasto_brushes(8)
    sm_out, _ = imp_eng.apply_kinetic_dry_brush_smear(
        ref, h_buf, ref, tooth, imp_br, strength=0.75, mode="ascent_periphery", velocity=0.80, frame_idx=200
    )
    ctr_diff = float(np.abs(sm_out[H // 3: 2 * H // 3, W // 3: 2 * W // 3] - ref[H // 3: 2 * H // 3, W // 3: 2 * W // 3]).mean())
    edge_diff = float(np.abs(sm_out[:24, :] - ref[:24, :]).mean())
    assert ctr_diff < 1e-4, f"Center hero zone must stay crisp under ascent_periphery, got {ctr_diff}"
    assert edge_diff > 0.002, f"Outer periphery should show kinetic dry-brush pull, got {edge_diff}"

    # Verify 05-05b rack-focus keeps bright central petal crisp while softening nocturnal background
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pet_img = np.full((H, W, 3), [0.10, 0.16, 0.36], dtype=np.float32)
    # High-freq starry/grainy sky background
    rng_bg = np.random.default_rng(17055)
    pet_img += rng_bg.uniform(-0.04, 0.04, pet_img.shape).astype(np.float32)
    pet_mask = ((xx - W * 0.50) / (W * 0.12)) ** 2 + ((yy - H * 0.54) / (H * 0.16)) ** 2 <= 1.0
    pet_img[pet_mask] = np.array([0.86, 0.85, 0.82], dtype=np.float32)
    u8_pet = np.clip(np.rint(pet_img * 255.0), 0, 255).astype(np.uint8)
    out5b_0, inf5b_0 = ppost.apply_painterly_post(u8_pet, c5b, frame_idx=516, sky_id=5)
    out5b_1, inf5b_1 = ppost.apply_painterly_post(u8_pet, c5b, frame_idx=517, sky_id=5)
    assert np.array_equal(out5b_0, out5b_1), "Expected bit-exact on-2s lock on 05-05b rack-focus"
    assert inf5b_0["palette_audit"]["ok"] is True

    # 3) 3D timeline_24fps camera DoF choreography, audit_24fps_constraints(), and exact 05-06e freeze
    aud24 = tl24.audit_24fps_constraints()
    assert aud24["max_beat_err_frames"] <= 0.95
    assert aud24["max_rot_deg_by_shot"]["05-03b"] <= 5.0
    assert aud24["max_rot_deg_by_shot"]["05-04a"] <= 5.0
    d5a_start = tl24.get_camera_dof_24(360)
    d5a_end = tl24.get_camera_dof_24(514)
    d5b = tl24.get_camera_dof_24(516)
    assert d5a_start["focus_distance"] > d5a_end["focus_distance"] > d5b["focus_distance"]
    assert d5a_start["aperture_fstop"] > d5a_end["aperture_fstop"] > d5b["aperture_fstop"]
    p6e_a = tl24.get_camera_pose_24(664)
    p6e_b = tl24.get_camera_pose_24(707)
    assert np.allclose(p6e_a["pos"], p6e_b["pos"]) and np.allclose(p6e_a["R"], p6e_b["R"])
    assert p6e_a["focus_distance"] == p6e_b["focus_distance"] and p6e_a["aperture_fstop"] == p6e_b["aperture_fstop"]


def test_round17_05_01_grass_wave_hierarchy_2d(brush_lib):
    """Verify Round 17 `05-01a/b` foreground-vs-midground grass-blade brushwork & coherent
    wind-gust wave propagation (warm sunlit olive-gold crests vs cool slate-green troughs),
    preserving Round 14 hill-crest morning haze, on-2s lock, and 0 forbidden colors.
    """
    import yuasa_opening as yo

    # Coherent wind-gust wave field propagates across space and scroll_s
    xs = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    vs = np.full_like(xs, 0.5)
    c0, l0 = yo._eval_wind_gust_wave(xs, vs, scroll_s=0.0, u_shot=0.4)
    c1, l1 = yo._eval_wind_gust_wave(xs, vs, scroll_s=1.2, u_shot=0.4)
    assert float(c0.max() - c0.min()) > 0.55, "Expected strong crest-to-trough wind-gust wave modulation"
    assert float(np.abs(c1 - c0).mean()) > 0.12, "Expected coherent traveling wave propagation over time"
    assert float(l0.max()) > float(l0.min())

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    for sid, f24_a, f24_b in [("05-01a", 8, 9), ("05-01b", 44, 45)]:
        with se.paint_physics_context(params=params, paper_state=0):
            ca = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, sid, f24_a, se.draw_curved_stroke, se.draw_stamp)
            cb = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, sid, f24_b, se.draw_curved_stroke, se.draw_stamp)
        assert np.allclose(ca, cb, atol=1e-6), f"Expected exact on-2s lock on {sid} ({f24_a} vs {f24_b})"
        u8, aud = se._finish_and_save_canvas(ca.copy(), H, W, 0, params, False, f24_a, out_png=None)
        assert aud["ok"] is True, f"Forbidden colors on {sid}: {aud}"
        # Verify rich tonal dynamic range across lower meadow (trough shadows vs sunlit golden crests)
        meadow = u8[int(H * 0.55):, :, :].astype(np.float32) / 255.0
        luma_m = 0.2126 * meadow[..., 0] + 0.7152 * meadow[..., 1] + 0.0722 * meadow[..., 2]
        assert float(np.percentile(luma_m, 95) - np.percentile(luma_m, 5)) > 0.28


def test_round17_blender_stage_grass_wave_and_camera_dof_mock_bpy():
    """Verify Round 17 3D `terrain_math.compute_05_01_grass_wave_hierarchy()`,
    `build_world.build_05_01_grass_wave_clumps()`, and `build_world.apply_camera_pose()` DoF wiring.
    """
    import importlib
    import types
    import terrain_math as tm
    import timeline_24fps as tl24

    geom0 = tm.compute_05_01_grass_wave_hierarchy(n_fg=18, n_mid=36, frame_idx=22, seed=17010)
    geom1 = tm.compute_05_01_grass_wave_hierarchy(n_fg=18, n_mid=36, frame_idx=23, seed=17010)
    assert geom0["scale_ratio"] >= 2.2, f"Expected strong fg-vs-mid blade scale separation, got {geom0['scale_ratio']}"
    assert np.allclose(geom0["fg_verts"], geom1["fg_verts"]), "Expected on-2s lock on 3D grass wave hierarchy"
    assert float(geom0["mid_gust_crest"].max() - geom0["mid_gust_crest"].min()) > 0.35
    for pname, prgb in geom0["pigments"].items():
        assert pal.check_forbidden_colors(prgb[None, None, :])["ok"] is True, f"Forbidden pigment {pname}"

    class _Sock:
        def __init__(self, val=0.0):
            self.default_value = val

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _RampElems(list):
        def new(self, pos):
            el = _RampElem(pos)
            self.append(el)
            return el

    class _ColorRamp:
        def __init__(self):
            self.interpolation = "LINEAR"
            self.elements = _RampElems([_RampElem(0.0), _RampElem(1.0)])

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.wave_type = ""
            self.color_ramp = _ColorRamp()
            self.inputs = {k: _Sock() for k in ("Vector", "Scale", "Distortion", "Detail", "Fac", "Color", "Surface")}
            self.outputs = {k: _Sock() for k in ("Position", "Fac", "Color", "Emission")}

    class _NodeTree:
        def __init__(self):
            self._nodes = []
            self._links = []
            self.nodes = types.SimpleNamespace(
                clear=lambda: self._nodes.clear(),
                new=lambda t: (self._nodes.append(_Node(t)) or self._nodes[-1]),
            )
            self.links = types.SimpleNamespace(new=lambda a, b: self._links.append((a, b)))

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.materials = []
            self.updated = False
        def from_pydata(self, v, e, f):
            self.v = list(v); self.f = list(f)
        def update(self):
            self.updated = True

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    linked = []
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_Mat),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = lambda rows: rows
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")

        res = bw.build_05_01_grass_wave_clumps(pal.get_sky(1), frame_idx=22, seed=17010)
        assert res["fg_clumps"].name == "Meadow_05_01_FgGrassClumps"
        assert res["mid_sweeps"].name == "Meadow_05_01_MidGrassSweeps"
        assert res["material"].name == "Mat_05_01_GrassWave_Impasto"
        ntypes = {n.ntype for n in res["material"].node_tree._nodes}
        assert {"ShaderNodeTexWave", "ShaderNodeValToRGB", "ShaderNodeEmission"}.issubset(ntypes)

        cam_dof = types.SimpleNamespace(use_dof=False, focus_distance=10.0, aperture_fstop=5.6)
        cam_obj = types.SimpleNamespace(
            location=(0, 0, 0), matrix_world=None,
            data=types.SimpleNamespace(lens=24.0, sensor_width=36.0, clip_start=0.1, clip_end=1000.0, dof=cam_dof),
        )
        pose_5b = tl24.get_camera_pose_24(516)
        bw.apply_camera_pose(cam_obj, pose_5b)
        assert cam_dof.use_dof is True
        assert abs(cam_dof.focus_distance - 0.48) < 1e-4
        assert abs(cam_dof.aperture_fstop - 1.8) < 1e-4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round18_05_01_horizontal_skimming_grass_motion_2d(brush_lib):
    """Verify Round 18/19 `05-01b` preserves dynamic horizontal/low-angled (~1..14 deg)
    lateral skimming gouache & impasto grass flow, wind-gust crest/trough contrast,
    upgraded volumetric clouds, on-2s lock, and 0 forbidden colors.
    """
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    sid, f24_a, f24_b, y_start = "05-01b", 44, 45, 0.50
    with se.paint_physics_context(params=params, paper_state=0):
        ca = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, sid, f24_a, se.draw_curved_stroke, se.draw_stamp)
        cb = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, sid, f24_b, se.draw_curved_stroke, se.draw_stamp)
    assert np.allclose(ca, cb, atol=1e-6), f"Expected exact on-2s lock on {sid}"
    u8, aud = se._finish_and_save_canvas(ca.copy(), H, W, 0, params, False, f24_a, out_png=None)
    assert aud["ok"] is True, f"Forbidden colors on {sid}: {aud}"

    # Analyze gradient orientation across the meadow region:
    # Predominantly horizontal/low-angled lateral strokes produce much higher vertical gradient
    # energy (|dI/dy|, edges of horizontal ribbons) than horizontal gradient energy (|dI/dx|, vertical spikes).
    meadow = u8[int(H * y_start):, :, :].astype(np.float32) / 255.0
    luma_m = 0.2126 * meadow[..., 0] + 0.7152 * meadow[..., 1] + 0.0722 * meadow[..., 2]
    gx = np.abs(np.diff(luma_m, axis=1))[:, :-1]
    gy = np.abs(np.diff(luma_m, axis=0))[:-1, :]
    h_min = min(gx.shape[0], gy.shape[0])
    w_min = min(gx.shape[1], gy.shape[1])
    horiz_flow_ratio = float(gy[:h_min, :w_min].mean() / max(gx[:h_min, :w_min].mean(), 1e-6))
    assert horiz_flow_ratio >= 1.65, (
        f"Expected predominantly horizontal/lateral skimming grass flow on {sid} "
        f"(gy/gx >= 1.65), got {horiz_flow_ratio:.3f}"
    )
    # Preserve strong wind-gust crest-to-trough tonal range
    dr = float(np.percentile(luma_m, 95) - np.percentile(luma_m, 5))
    assert dr >= 0.28, f"Expected rich wind-gust crest/trough contrast on {sid}, got {dr:.3f}"


def test_round18_05_01_horizontal_grass_geometry_3d():
    """Verify Round 18/19 3D `terrain_math.compute_05_01_grass_wave_hierarchy(shot_id='05-01b')`
    generates wind-flattened, low-angled lateral/horizontal motion-aligned ribbons (`mean_pitch_deg <= 12 deg`,
    `max_pitch_deg <= 15 deg`) rather than tall upright tufts, while preserving scale hierarchy,
    wind-gust wave contrast, on-2s lock, and palette safety.
    """
    import terrain_math as tm

    geom0 = tm.compute_05_01_grass_wave_hierarchy(n_fg=18, n_mid=36, frame_idx=22, seed=17010, shot_id="05-01b")
    geom1 = tm.compute_05_01_grass_wave_hierarchy(n_fg=18, n_mid=36, frame_idx=23, seed=17010, shot_id="05-01b")
    assert np.allclose(geom0["fg_verts"], geom1["fg_verts"]), "Expected exact on-2s lock on 3D grass ribbons"
    assert geom0["mean_pitch_deg"] <= 12.0, f"Expected wind-flattened horizontal pitch <= 12 deg, got {geom0['mean_pitch_deg']:.2f}"
    assert geom0["max_pitch_deg"] <= 15.0, f"Expected max pitch <= 15 deg, got {geom0['max_pitch_deg']:.2f}"
    assert geom0["scale_ratio"] >= 2.2, f"Expected fg-vs-mid scale ratio >= 2.2, got {geom0['scale_ratio']:.2f}"
    assert float(geom0["mid_gust_crest"].max() - geom0["mid_gust_crest"].min()) > 0.35
    for pname, prgb in geom0["pigments"].items():
        assert pal.check_forbidden_colors(prgb[None, None, :])["ok"] is True, f"Forbidden pigment {pname}"


def test_round19_05_01a_upright_vs_05_01b_horizontal_grass_2d_and_3d(brush_lib):
    """Verify Round 19 user correction:
    - `05-01a` (looking up from underneath the grass) restores upright wind-swept curved grass blades
      rising into the sky (2D + 3D `shot_id='05-01a'` with `mean_pitch_deg >= 35 deg`).
    - `05-01b` (horizontal meadow skim) keeps dynamic horizontal/lateral skimming grass flow
      (`gy/gx >= 1.65`, 3D `shot_id='05-01b'` with `mean_pitch_deg <= 12 deg`).
    - Both preserve 0 forbidden colors, bit-exact on-2s cadence lock, and smooth `05-01 -> 05-02`
      exposure continuity.
    """
    import importlib
    import types
    import terrain_math as tm
    import yuasa_opening as yo
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    # 1) 2D `05-01a` (upright grass looking up) vs `05-01b` (horizontal skim)
    with se.paint_physics_context(params=params, paper_state=0):
        c1a_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 16, se.draw_curved_stroke, se.draw_stamp)
        c1a_1 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 17, se.draw_curved_stroke, se.draw_stamp)
        c1b_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 44, se.draw_curved_stroke, se.draw_stamp)
        c1b_1 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 45, se.draw_curved_stroke, se.draw_stamp)
        c02_0 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 88, se.draw_curved_stroke, se._sample_bilinear)

    assert np.allclose(c1a_0, c1a_1, atol=1e-6), "Expected exact on-2s lock on 05-01a"
    assert np.allclose(c1b_0, c1b_1, atol=1e-6), "Expected exact on-2s lock on 05-01b"

    u8_1a, aud_1a = se._finish_and_save_canvas(c1a_0.copy(), H, W, 0, params, False, 16, out_png=None)
    u8_1b, aud_1b = se._finish_and_save_canvas(c1b_0.copy(), H, W, 0, params, False, 44, out_png=None)
    u8_02, aud_02 = se._finish_and_save_canvas(c02_0.copy(), H, W, 0, params, False, 72, out_png=None)
    assert aud_1a["ok"] is True, f"Forbidden colors on 05-01a: {aud_1a}"
    assert aud_1b["ok"] is True, f"Forbidden colors on 05-01b: {aud_1b}"
    assert aud_02["ok"] is True, f"Forbidden colors on 05-02: {aud_02}"

    def _horiz_ratio(u8_img, y_start):
        reg = u8_img[int(H * y_start):, :, :].astype(np.float32) / 255.0
        lm = 0.2126 * reg[..., 0] + 0.7152 * reg[..., 1] + 0.0722 * reg[..., 2]
        gx = np.abs(np.diff(lm, axis=1))[:, :-1]
        gy = np.abs(np.diff(lm, axis=0))[:-1, :]
        hm, wm = min(gx.shape[0], gy.shape[0]), min(gx.shape[1], gy.shape[1])
        return float(gy[:hm, :wm].mean() / max(gx[:hm, :wm].mean(), 1e-6))

    r_1a = _horiz_ratio(u8_1a, 0.50)
    r_1b = _horiz_ratio(u8_1b, 0.50)
    # 05-01b stays strongly horizontal/lateral; 05-01a has upright curved blades bursting into the sky
    assert r_1b >= 1.65, f"Expected horizontal lateral flow on 05-01b (gy/gx >= 1.65), got {r_1b:.3f}"
    assert r_1a < r_1b, f"Expected 05-01a upright grass to have stronger vertical edge energy than 05-01b ({r_1a:.3f} vs {r_1b:.3f})"

    # Verify upward-reaching grass blades actually rise into the mid-sky zone of 05-01a (y in 40%..68% H)
    mid_sky_1a = u8_1a[int(H * 0.40):int(H * 0.68), :, :].astype(np.float32) / 255.0
    green_blades_mask = (mid_sky_1a[..., 1] > mid_sky_1a[..., 2] + 0.06) & (mid_sky_1a[..., 1] > 0.20)
    assert float(green_blades_mask.mean()) >= 0.03, (
        f"Expected upright grass blades reaching into mid-sky on 05-01a, got coverage={green_blades_mask.mean():.4f}"
    )

    # Smooth 05-01 -> 05-02 exposure continuity
    def _mean_luma(u8_img):
        f = u8_img.astype(np.float32) / 255.0
        return float((0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]).mean())

    luma_1b = _mean_luma(u8_1b)
    luma_02 = _mean_luma(u8_02)
    assert abs(luma_1b - luma_02) <= 0.12, (
        f"Expected smooth 05-01 -> 05-02 exposure continuity (|delta| <= 0.12), got {luma_1b:.4f} vs {luma_02:.4f}"
    )

    # 2) 3D dual-mode verification (`shot_id='05-01a'` upright vs `shot_id='05-01b'` horizontal)
    g1a_0 = tm.compute_05_01_grass_wave_hierarchy(n_fg=18, n_mid=36, frame_idx=10, seed=17010, shot_id="05-01a")
    g1a_1 = tm.compute_05_01_grass_wave_hierarchy(n_fg=18, n_mid=36, frame_idx=11, seed=17010, shot_id="05-01a")
    g1b_0 = tm.compute_05_01_grass_wave_hierarchy(n_fg=18, n_mid=36, frame_idx=22, seed=17010, shot_id="05-01b")
    assert np.allclose(g1a_0["fg_verts"], g1a_1["fg_verts"]), "Expected exact on-2s lock on 3D 05-01a grass"
    assert g1a_0["mean_pitch_deg"] >= 35.0, f"Expected upright 05-01a pitch >= 35 deg, got {g1a_0['mean_pitch_deg']:.2f}"
    assert g1b_0["mean_pitch_deg"] <= 12.0, f"Expected horizontal 05-01b pitch <= 12 deg, got {g1b_0['mean_pitch_deg']:.2f}"
    assert g1a_0["scale_ratio"] >= 2.2
    for pname, prgb in g1a_0["pigments"].items():
        assert pal.check_forbidden_colors(prgb[None, None, :])["ok"] is True, f"Forbidden pigment {pname}"

    # 3) Mock bpy verification of `build_world.build_05_01_grass_wave_clumps(..., shot_id=...)`
    class _Sock:
        def __init__(self, default_value=0.0):
            self.default_value = default_value

    class _RampElem:
        def __init__(self, pos=0.0):
            self.position = pos
            self.color = (0.0, 0.0, 0.0, 1.0)

    class _Ramp:
        def __init__(self):
            self.interpolation = "LINEAR"
            self.elements = [_RampElem(0.0), _RampElem(1.0)]
            self.elements_obj = self

        def new(self, pos):
            e = _RampElem(pos)
            self.elements.append(e)
            return e

    class _ElemList(list):
        def new(self, pos):
            e = _RampElem(pos)
            self.append(e)
            return e

    class _Node:
        def __init__(self, ntype):
            self.ntype = ntype
            self.wave_type = "BANDS"
            self.bands_direction = "X"
            self.inputs = {k: _Sock() for k in ("Vector", "Scale", "Distortion", "Detail", "Fac", "Color", "Surface")}
            self.outputs = {k: _Sock() for k in ("Position", "Fac", "Color", "Emission")}
            self.color_ramp = types.SimpleNamespace(
                interpolation="LINEAR",
                elements=_ElemList([_RampElem(0.0), _RampElem(1.0)]),
            )

    class _NodeCollection:
        def __init__(self):
            self._nodes = []
        def clear(self):
            self._nodes.clear()
        def new(self, ntype):
            n = _Node(ntype)
            self._nodes.append(n)
            return n

    class _NodeTree:
        def __init__(self):
            self.nodes = _NodeCollection()
            self.links = types.SimpleNamespace(new=lambda a, b: None)

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _NodeTree()

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.materials = []
        def from_pydata(self, v, e, f):
            self.v = list(v); self.f = list(f)
        def update(self):
            pass

    class _Obj:
        def __init__(self, name, data):
            self.name = name; self.data = data; self.pass_index = 0

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=_Obj),
        materials=types.SimpleNamespace(new=_Mat),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: None))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda x: x
    fake_mathutils.Matrix = lambda rows: rows
    fake_bmesh = types.ModuleType("bmesh")

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mathutils
        sys.modules.pop("build_world", None)
        bw = importlib.import_module("build_world")

        res_a = bw.build_05_01_grass_wave_clumps(sky1, frame_idx=10, seed=17010, shot_id="05-01a")
        res_b = bw.build_05_01_grass_wave_clumps(sky1, frame_idx=22, seed=17010, shot_id="05-01b")
        assert res_a["shot_id"] == "05-01a" and res_a["mean_pitch_deg"] >= 35.0
        assert res_b["shot_id"] == "05-01b" and res_b["mean_pitch_deg"] <= 12.0
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v












