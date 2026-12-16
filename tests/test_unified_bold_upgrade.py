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


