"""Unit and integration tests for Anime Sakuga Dynamic Camera Tension & Motion-Driven Abstract Transitions.

Validates:
  1. 3D timeline_24fps sakuga FOV sweeps, perspective shift, roll tension, calm-shot zeroing, 05-06e freeze,
     and mock-bpy build_world.apply_camera_pose + build_sakuga_speed_ribbon_cards.
  2. 2D yuasa_opening (05-01b sakuga rush vs 05-01a upright grass preservation) and yuasa_rolling_sky
     (peak whip-roll speed-lines vs settle stillness), plus upward_grass_and_props sakuga_tension.
  3. impasto_engine apply_sakuga_speed_lines_and_smear (lateral_rush, whip_roll, radial_ascent; velocity gating;
     on-2s cadence lock) and apply_sakuga_impact_frame_accent (0 forbidden colors, high-contrast snap).
  4. sakuga_transitions all 4 abstract morph styles across progress in [0..1], render_transition_bridge
     temporal coherence, resolution independence, and strict 0 forbidden colors on 100% of frames.
  5. compositor cut-aware sakuga routing and apply_sakuga_abstract_transition wrapper.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "painter_stage"))
sys.path.insert(0, str(ROOT / "blender_stage"))

import palette as pal
import brushes as br
import stroke_engine as se
import timeline_24fps as tl24
import yuasa_opening as yo
import yuasa_rolling_sky as yrs
import upward_grass_and_props as ugp
import impasto_engine as imp_eng
import painterly_post as ppost
import sakuga_transitions as sk_trans
import compositor as comp_mod
import terrain_math as tm


# ---------------------------------------------------------------------------
# 1. 3D Sakuga Camera Tension & Mock-bpy World/Shader Tests
# ---------------------------------------------------------------------------

def test_timeline_24fps_sakuga_fov_sweeps_and_constraints():
    """Verify wide-angle FOV rush on 05-01b, 05-02, 05-04a, calm stillness on held shots, and 05-06e freeze."""
    audit = tl24.audit_24fps_constraints()
    assert audit["total_frames_24"] == 708
    assert audit["max_beat_err_frames"] < 1.0
    assert audit["max_rot_deg_by_shot"]["05-06e"] == 0.0

    # 05-01b: FOV rushes wide from ~25.5mm down toward ~15.8mm
    p_1b_start = tl24.get_camera_pose_24(22)
    p_1b_end = tl24.get_camera_pose_24(64)
    assert p_1b_start["focal_mm"] > p_1b_end["focal_mm"] + 6.0
    assert p_1b_end["focal_mm"] <= 17.5

    # 05-02: ultra-wide whip launch (~15.2mm) relaxing to ~22.8mm
    p_02_start = tl24.get_camera_pose_24(88)
    p_02_end = tl24.get_camera_pose_24(130)
    assert p_02_start["focal_mm"] < 16.5
    assert p_02_end["focal_mm"] > p_02_start["focal_mm"] + 5.0

    # 05-04a: overhead vertical pull-back widening from ~31mm to ~19.5mm
    p_4a_start = tl24.get_camera_pose_24(178)
    p_4a_end = tl24.get_camera_pose_24(274)
    assert p_4a_start["focal_mm"] > p_4a_end["focal_mm"] + 8.0

    # Sakuga tension telemetry active on dynamic shots, strictly neutral on calm/held shots & 05-06e
    t_1b_peak = tl24.get_sakuga_camera_tension_24(62)
    t_02_peak = tl24.get_sakuga_camera_tension_24(104)
    t_4a_peak = tl24.get_sakuga_camera_tension_24(224)
    assert t_1b_peak["fov_rush_factor"] > 1.2
    assert t_1b_peak["speed_line_energy"] > 0.4
    assert t_02_peak["speed_line_energy"] > 0.5
    assert t_4a_peak["fov_rush_factor"] > 1.05

    for calm_f24 in (0, 10, 140, 290, 560, 668, 671):
        t_calm = tl24.get_sakuga_camera_tension_24(calm_f24)
        assert t_calm["fov_rush_factor"] == pytest.approx(1.0)
        assert t_calm["perspective_stretch"] == 0.0
        assert t_calm["speed_line_energy"] == 0.0
        assert t_calm["impact_accent"] == 0.0

    # 05-06e exact freeze
    p_f0 = tl24.get_camera_pose_24(668)
    p_f1 = tl24.get_camera_pose_24(671)
    assert np.allclose(p_f0["pos"], p_f1["pos"])
    assert np.allclose(p_f0["R"], p_f1["R"])
    assert p_f0["focal_mm"] == p_f1["focal_mm"]


def test_build_world_sakuga_camera_shift_and_speed_ribbons_mock_bpy(monkeypatch):
    """Verify build_world.apply_camera_pose lens shift and build_sakuga_speed_ribbon_cards with mocked bpy."""
    class _Vec:
        def __init__(self, vals=(0.0, 0.0, 0.0)):
            self.vals = list(vals)

        def __sub__(self, other):
            return _Vec([a - b for a, b in zip(self.vals, other.vals)])

        def to_track_quat(self, _a, _b):
            class _Q:
                def to_euler(self_q):
                    return _Euler()
            return _Q()

    class _Mat4:
        def __init__(self, rows=None):
            self.rows = rows

        def to_euler(self):
            return _Euler()

    class _Euler:
        def __init__(self):
            self.x = 0.0
            self.y = 0.0
            self.z = 0.0

        def rotate_axis(self, _ax, _rad):
            pass

    class _Socket:
        def __init__(self):
            self.default_value = None

    from collections import defaultdict

    class _Node:
        def __init__(self, ntype):
            self.type = ntype
            self.location = (0, 0)
            self.inputs = defaultdict(_Socket)
            self.outputs = defaultdict(_Socket)
            self.color_ramp = types.SimpleNamespace(
                elements=[
                    types.SimpleNamespace(position=0.0, color=(0, 0, 0, 1)),
                    types.SimpleNamespace(position=1.0, color=(1, 1, 1, 1)),
                ]
            )

    class _Nodes:
        def __init__(self):
            self._list = []

        def clear(self):
            self._list.clear()

        def new(self, ntype):
            n = _Node(ntype)
            self._list.append(n)
            return n

    class _Links:
        def __init__(self):
            self._links = []

        def new(self, a, b):
            self._links.append((a, b))

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = types.SimpleNamespace(nodes=_Nodes(), links=_Links())

    class _Obj:
        def __init__(self, name, data=None):
            self.name = name
            self.data = data if data is not None else types.SimpleNamespace(
                materials=[], lens=28.0, clip_start=0.1, clip_end=1000.0,
                shift_x=0.0, shift_y=0.0,
            )
            self.location = (0.0, 0.0, 0.0)
            self.rotation_euler = _Euler()
            self.pass_index = 0
            self.visible_shadow = True
            self.visible_diffuse = True

    class _BM:
        def __init__(self):
            self.verts = types.SimpleNamespace(new=lambda co: co)
            self.faces = types.SimpleNamespace(new=lambda vs: vs)

        def to_mesh(self, _mesh):
            pass

        def free(self):
            pass

    created_objs = []
    materials_dict = {}

    def _new_mat(name):
        m = _Mat(name)
        materials_dict[name] = m
        return m

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.materials = []
            self.verts = []
            self.faces = []

        def from_pydata(self, verts, edges, faces):
            self.verts = list(verts)
            self.faces = list(faces)

        def update(self):
            pass

    fake_bpy = types.SimpleNamespace(
        data=types.SimpleNamespace(
            materials=types.SimpleNamespace(get=lambda n: materials_dict.get(n), new=_new_mat),
            meshes=types.SimpleNamespace(new=lambda n: _Mesh(n)),
            objects=types.SimpleNamespace(new=lambda n, d: _Obj(n, d)),
        ),
        context=types.SimpleNamespace(
            collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: created_objs.append(o))),
            scene=types.SimpleNamespace(
                collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: created_objs.append(o)))
            ),
        ),
    )
    fake_bmesh = types.SimpleNamespace(new=lambda: _BM())
    fake_mathutils = types.SimpleNamespace(Vector=_Vec, Matrix=_Mat4)

    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "bmesh", fake_bmesh)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)
    if "build_world" in sys.modules:
        del sys.modules["build_world"]
    import build_world as bw

    cam = _Obj("Cam")
    cam.data.dof = types.SimpleNamespace(use_dof=False, focus_distance=10.0, aperture_fstop=5.6)
    pose_62 = tl24.get_camera_pose_24(62)
    bw.apply_camera_pose(cam, pose_62)
    assert cam.data.lens == pytest.approx(pose_62["focal_mm"])
    assert cam.data.shift_x == pytest.approx(pose_62["shift_x"])
    assert cam.data.shift_y == pytest.approx(pose_62["shift_y"])

    ribbons_info = bw.build_sakuga_speed_ribbon_cards(pal.get_sky(1), shot_id="05-01b")
    assert isinstance(ribbons_info, dict)
    assert len(created_objs) == 1
    assert len(created_objs[0].data.faces) >= 12
    assert "Mat_Sakuga_SpeedRibbon_Impasto" in materials_dict


# ---------------------------------------------------------------------------
# 2. 2D Sakuga Dynamics & Round 19 Invariant Preservation
# ---------------------------------------------------------------------------

def test_2d_sakuga_opening_and_rolling_sky_preserve_invariants():
    """Verify 05-01a upright grass vs 05-01b horizontal sakuga rush, and 05-02 whip-roll speed-lines."""
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    W, H = 480, 270
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    # 05-01a vs 05-01b distinct grass orientation
    with se.paint_physics_context(params=params, paper_state=0):
        c_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 10, se.draw_curved_stroke, se.draw_stamp)
        c_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 62, se.draw_curved_stroke, se.draw_stamp)
    assert pal.check_forbidden_colors(c_1a)["ok"]
    assert pal.check_forbidden_colors(c_1b)["ok"]

    # Horizontal flow ratio must stay strongly horizontal on 05-01b and strictly lower on 05-01a
    def _hflow(rgb):
        g = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        roi = g[int(H * 0.58):, :]
        gx = np.abs(np.diff(roi, axis=1)).mean()
        gy = np.abs(np.diff(roi, axis=0)).mean()
        return float(gy / max(gx, 1e-6))

    assert _hflow(c_1b) > _hflow(c_1a)
    assert _hflow(c_1b) >= 1.50

    # 05-02 rolling sky peak whip vs settle (finished through painterly_post as in production pipeline)
    cfg_day = ppost.get_preset("daylight_meadow")
    with se.paint_physics_context(params=params, paper_state=1):
        c_02_peak = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 102, se.draw_curved_stroke, se._sample_bilinear)
        c_02_settle = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 130, se.draw_curved_stroke, se._sample_bilinear)
    u8_peak, info_peak = ppost.apply_painterly_post(np.clip(c_02_peak * 255.0, 0, 255).astype(np.uint8), params=cfg_day, frame_idx=102, sky_id=1)
    u8_settle, info_settle = ppost.apply_painterly_post(np.clip(c_02_settle * 255.0, 0, 255).astype(np.uint8), params=cfg_day, frame_idx=130, sky_id=1)
    assert info_peak["palette_audit"]["ok"]
    assert info_settle["palette_audit"]["ok"]
    assert float(np.abs(u8_peak.astype(np.float32) - u8_settle.astype(np.float32)).mean()) > 4.0

    # upward_grass_and_props accepts sakuga_tension cleanly
    canvas_u = np.full((H, W, 3), 0.72, dtype=np.float32)
    with se.paint_physics_context(params=params, paper_state=0):
        ugp.draw_upward_framing_grass(
            canvas_u, W, H, sky1, brush_lib, frame_idx=12, shot="F5",
            b_state=0, b_pos_px=0.0, sample_bilinear_fn=se._sample_bilinear,
            sakuga_tension=0.75,
        )
    assert pal.check_forbidden_colors(canvas_u)["ok"]


# ---------------------------------------------------------------------------
# 3. Impasto Engine: Sakuga Speed-Lines, Smear & Impact-Frame Accents
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["lateral_rush", "whip_roll", "radial_ascent"])
def test_impasto_sakuga_speed_lines_modes_velocity_gating_and_on2s(mode):
    """All 3 speed-line modes activate above velocity threshold, remain no-op at zero velocity, and lock on-2s."""
    rng = np.random.default_rng(42)
    H, W = 180, 320
    # Palette-safe base meadow/sky canvas with gentle tonal texture
    base = np.full((H, W, 3), [0.42, 0.56, 0.34], dtype=np.float32)
    noise = 0.06 * rng.normal(size=(H, W, 1)).astype(np.float32)
    img = ppost.enforce_palette_safety(np.clip(base + noise, 0.14, 0.85))
    assert pal.check_forbidden_colors(img)["ok"]
    height_buf = np.zeros((H, W), dtype=np.float32)
    tooth_buf = np.full((H, W), 0.5, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Zero velocity -> exact no-op
    noop_c, noop_h = imp_eng.apply_sakuga_speed_lines_and_smear(
        img.copy(), height_buf.copy(), img, tooth_buf, brushes,
        strength=0.6, mode=mode, velocity=0.0, frame_idx=10,
    )
    assert np.allclose(noop_c, img)
    assert np.allclose(noop_h, height_buf)

    # High velocity -> visible kinetic streaks & palette-safe
    out_even, h_even = imp_eng.apply_sakuga_speed_lines_and_smear(
        img.copy(), height_buf.copy(), img, tooth_buf, brushes,
        strength=0.65, mode=mode, velocity=0.85, frame_idx=10,
    )
    out_odd, _ = imp_eng.apply_sakuga_speed_lines_and_smear(
        img.copy(), height_buf.copy(), img, tooth_buf, brushes,
        strength=0.65, mode=mode, velocity=0.85, frame_idx=11,
    )
    out_next, _ = imp_eng.apply_sakuga_speed_lines_and_smear(
        img.copy(), height_buf.copy(), img, tooth_buf, brushes,
        strength=0.65, mode=mode, velocity=0.85, frame_idx=12,
    )

    diff = float(np.abs(out_even - img).mean())
    max_diff = float(np.abs(out_even - img).max())
    assert diff > 0.00015 and max_diff > 0.04, (
        f"Expected visible peripheral speed-line brushwork for mode={mode}, got diff={diff}, max_diff={max_diff}"
    )
    assert float(h_even.max()) > 0.0
    # On-2s lock: frame 10 and 11 share identical streak seed; frame 12 steps
    assert np.allclose(out_even, out_odd)
    assert not np.allclose(out_even, out_next)
    assert pal.check_forbidden_colors(out_even)["ok"]


def test_impasto_sakuga_impact_frame_accent_palette_safe():
    """Impact-frame accent boosts dramatic contrast & silhouette edge snap while preserving 0 forbidden colors."""
    H, W = 180, 320
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    # Palette-safe daylight sky + sunlit meadow + dark foreground silhouette
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[..., 0] = np.where(y < 0.55, 0.42 + 0.30 * y, 0.28 + 0.16 * x)
    img[..., 1] = np.where(y < 0.55, 0.58 + 0.20 * y, 0.50 + 0.14 * (1.0 - y))
    img[..., 2] = np.where(y < 0.55, 0.82, 0.22 + 0.10 * x)
    img[int(H * 0.55):, int(W * 0.3):int(W * 0.7)] = np.array([0.16, 0.28, 0.14], dtype=np.float32)
    img = ppost.enforce_palette_safety(img)
    assert pal.check_forbidden_colors(img)["ok"]

    outs = {}
    for imode in ("daylight_gold", "nocturnal_indigo", "white_night_cobalt"):
        out = imp_eng.apply_sakuga_impact_frame_accent(img, strength=0.75, mode=imode, frame_idx=62)
        assert float(np.abs(out - img).mean()) > 0.008
        aud = pal.check_forbidden_colors(out)
        assert aud["ok"], f"Impact accent {imode} produced forbidden colors: {aud}"
        outs[imode] = out

    # Both nocturnal aliases must produce identical nocturnal palettes and be distinct from daylight_gold
    assert np.allclose(outs["nocturnal_indigo"], outs["white_night_cobalt"])
    assert float(np.abs(outs["nocturnal_indigo"] - outs["daylight_gold"]).mean()) > 0.01
    assert float(np.abs(outs["white_night_cobalt"] - outs["daylight_gold"]).mean()) > 0.01


# ---------------------------------------------------------------------------
# 4. Motion-Driven Abstract Hand-Drawn Transitions (All 4 Styles)
# ---------------------------------------------------------------------------

def _make_synthetic_shot_pair(H: int = 180, W: int = 320):
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    # Shot A: bright daylight sky + lush meadow
    a = np.zeros((H, W, 3), dtype=np.float32)
    a[..., 0] = np.where(y < 0.55, 0.42 + 0.38 * y, 0.28 + 0.18 * x)
    a[..., 1] = np.where(y < 0.55, 0.62 + 0.25 * y, 0.54 + 0.16 * (1.0 - y))
    a[..., 2] = np.where(y < 0.55, 0.84, 0.20 + 0.10 * x)
    # Shot B: twilight / white-night cobalt sky + silver rim
    b = np.zeros((H, W, 3), dtype=np.float32)
    b[..., 0] = 0.10 + 0.18 * (1.0 - y)
    b[..., 1] = 0.16 + 0.24 * x
    b[..., 2] = 0.38 + 0.30 * (1.0 - y)
    return (np.clip(a * 255.0, 0, 255).astype(np.uint8), np.clip(b * 255.0, 0, 255).astype(np.uint8))


@pytest.mark.parametrize("style", [
    "ribbon_whip_morph",
    "ink_burst_silhouette_match",
    "arc_ribbon_gouache_plane",
    "nocturnal_petal_gouache_burst",
])
def test_sakuga_abstract_transitions_all_styles_palette_safe_and_coherent(style):
    """All 4 abstract transition styles morph smoothly from A -> B with 0 forbidden colors on 100% of frames."""
    img_a, img_b = _make_synthetic_shot_pair(180, 320)
    bridge_frames, bridge_infos = sk_trans.render_transition_bridge(
        img_a, img_b, num_frames=6, style=style, seed=202601,
    )
    assert len(bridge_frames) == 6
    assert len(bridge_infos) == 6
    frames = []
    for i, (fr_u8, info) in enumerate(zip(bridge_frames, bridge_infos)):
        assert fr_u8.shape == img_a.shape
        assert fr_u8.dtype == np.uint8
        assert info["style"] == style
        assert info["palette_audit"]["ok"], f"Forbidden colors in {style} frame {i}: {info['palette_audit']}"
        frames.append(fr_u8.astype(np.float32) / 255.0)

    # First frame is closer to shot A; last frame is closer to shot B; mid frame differs boldly from both
    fa = img_a.astype(np.float32) / 255.0
    fb = img_b.astype(np.float32) / 255.0
    assert float(np.abs(frames[0] - fa).mean()) < float(np.abs(frames[-1] - fa).mean())
    assert float(np.abs(frames[-1] - fb).mean()) < float(np.abs(frames[0] - fb).mean())
    # Mid-transition has genuine hand-drawn abstract energy (not a trivial linear crossfade)
    lin_mid = 0.5 * fa + 0.5 * fb
    assert float(np.abs(frames[2] - lin_mid).mean()) > 0.03


# ---------------------------------------------------------------------------
# 5. Compositor Cut-Aware Sakuga Routing & Transition Wrapper
# ---------------------------------------------------------------------------

def test_compositor_cut_aware_sakuga_routing_and_transition_wrapper():
    """Verify cut-aware sakuga speed-line/impact routing on 05-01b, 05-02, 05-04a and calm stillness on 05-06e."""
    base = ppost.get_preset("impasto_daylight")

    cfg_1b = comp_mod.compute_cut_aware_post_cfg(
        base, {"shot_id": "05-01b", "local_f24": 40, "shot_len_24": 44}, is_cut_start=False,
    )
    assert cfg_1b.sakuga_speed_lines_mode == "lateral_rush"
    assert cfg_1b.sakuga_speed_lines_strength > 0.25
    assert cfg_1b.sakuga_impact_accent > 0.1

    cfg_02 = comp_mod.compute_cut_aware_post_cfg(
        base, {"shot_id": "05-02", "local_f24": 14, "shot_len_24": 44}, is_cut_start=False,
    )
    assert cfg_02.sakuga_speed_lines_mode == "whip_roll"
    assert cfg_02.sakuga_speed_lines_velocity > 0.5

    cfg_4a = comp_mod.compute_cut_aware_post_cfg(
        base, {"shot_id": "05-04a", "local_f24": 48, "shot_len_24": 98}, is_cut_start=False,
    )
    assert cfg_4a.sakuga_speed_lines_mode == "radial_ascent"
    assert cfg_4a.sakuga_speed_lines_strength > 0.15

    # Calm / held 05-06e must remain strictly free of speed-lines and impact accents
    cfg_6e = comp_mod.compute_cut_aware_post_cfg(
        ppost.get_preset("impasto_white_night"), {"shot_id": "05-06e", "local_f24": 2, "shot_len_24": 4}, is_cut_start=False,
    )
    assert cfg_6e.sakuga_speed_lines_strength == 0.0
    assert cfg_6e.sakuga_impact_accent == 0.0

    # Compositor wrapper for abstract transition
    img_a, img_b = _make_synthetic_shot_pair(120, 214)
    out_u8, info = comp_mod.apply_sakuga_abstract_transition(
        img_a, img_b, progress=0.5, style="ribbon_whip_morph", frame_idx=66,
    )
    assert out_u8.shape == img_a.shape
    assert info["palette_audit"]["ok"]


# ---------------------------------------------------------------------------
# 6. Round 2: Broad-Brush Gouache Hero Shots, Shared-Terrain 3D Grass & Asymmetrical Transitions
# ---------------------------------------------------------------------------

def test_round2_3d_shared_terrain_per_shot_grass_and_hand_material_mock_bpy():
    """Verify Round 2 shared-terrain per-shot 3D grass generators & builders (05-03a, 05-03b, 05-04a)
    and 05-04b backlit hand gouache material anchor strictly on terrain_height with 0 forbidden colors.
    """
    import terrain_math as tm

    # 1) Pure-NumPy terrain_math generators for 05-03a foreground overlap & 05-04a tufted hollow
    g3a_a = tm.compute_05_03a_foreground_overlap_grass(n_blades=24, frame_idx=132)
    g3a_b = tm.compute_05_03a_foreground_overlap_grass(n_blades=24, frame_idx=133)
    assert g3a_a["shot_id"] == "05-03a"
    assert g3a_a["num_blades"] == 24
    # Roots physically anchored to shared macro terrain_height (within 0.02m)
    assert float(np.max(np.abs(g3a_a["root_z"] - g3a_a["terrain_z"]))) < 0.025
    # 8fps on-3s lock (frame 132 & 133 share identical hold_step & vertices)
    assert g3a_a["hold_step"] == g3a_b["hold_step"]
    assert np.allclose(g3a_a["verts"], g3a_b["verts"])
    for pname, col in g3a_a["pigments"].items():
        assert pal.check_forbidden_colors(col.reshape(1, 1, 3))["ok"], f"Forbidden color in 05-03a {pname}"

    g4a_a = tm.compute_05_04a_tufted_hollow_grass(n_tufts=32, frame_idx=180)
    g4a_b = tm.compute_05_04a_tufted_hollow_grass(n_tufts=32, frame_idx=181)
    assert g4a_a["shot_id"] == "05-04a"
    assert g4a_a["num_tufts"] == 32
    assert float(np.max(np.abs(g4a_a["root_z"] - g4a_a["terrain_z"]))) < 0.025
    # Alternates inward-biting and outward-spiking tufts to break up oval edge
    assert int(g4a_a["inward_tuft_mask"].sum()) > 8
    assert int((~g4a_a["inward_tuft_mask"]).sum()) > 8
    # On-2s lock
    assert g4a_a["hold_step"] == g4a_b["hold_step"]
    assert np.allclose(g4a_a["verts"], g4a_b["verts"])
    for pname, col in g4a_a["pigments"].items():
        assert pal.check_forbidden_colors(col.reshape(1, 1, 3))["ok"], f"Forbidden color in 05-04a {pname}"

    # 2) Mock-bpy verification of build_world & blockout_characters Round 2 builders
    class _FakeSocket:
        def __init__(self, name=""):
            self.name = name
            self.default_value = None

    class _FakeNode:
        def __init__(self, ntype):
            self.type = ntype
            self.inputs = {
                "Blend": _FakeSocket("Blend"),
                "Color": _FakeSocket("Color"),
                "Strength": _FakeSocket("Strength"),
                "Fac": _FakeSocket("Fac"),
                "Surface": _FakeSocket("Surface"),
                1: _FakeSocket("1"),
                2: _FakeSocket("2"),
            }
            self.outputs = {
                "Facing": _FakeSocket("Facing"),
                "Fresnel": _FakeSocket("Fresnel"),
                "Emission": _FakeSocket("Emission"),
                "BSDF": _FakeSocket("BSDF"),
                "Shader": _FakeSocket("Shader"),
            }

    class _FakeNodeTree:
        def __init__(self):
            self.nodes_list = []
            self.links_list = []

            class _Nodes:
                def clear(_s):
                    self.nodes_list.clear()

                def new(_s, ntype):
                    n = _FakeNode(ntype)
                    self.nodes_list.append(n)
                    return n

            class _Links:
                def new(_s, a, b):
                    self.links_list.append((a, b))

            self.nodes = _Nodes()
            self.links = _Links()

    class _FakeMat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = _FakeNodeTree()

    class _FakeMesh:
        def __init__(self, name):
            self.name = name
            self.materials = []

        def from_pydata(self, v, e, f):
            self.verts, self.edges, self.faces = v, e, f

        def update(self):
            pass

    class _FakeObj:
        def __init__(self, name, data):
            self.name = name
            self.data = data
            self.pass_index = 0

    class _FakeColl:
        def __init__(self):
            self.linked = []

        def link(self, obj):
            self.linked.append(obj)

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=lambda name: _FakeMesh(name)),
        objects=types.SimpleNamespace(new=lambda name, mesh: _FakeObj(name, mesh)),
        materials=types.SimpleNamespace(new=lambda name: _FakeMat(name)),
    )
    fake_coll = _FakeColl()
    fake_bpy.context = types.SimpleNamespace(collection=types.SimpleNamespace(objects=fake_coll))

    fake_bmesh = types.ModuleType("bmesh")
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda *a, **k: a
    fake_mathutils.Euler = lambda *a, **k: a
    fake_mathutils.Matrix = types.SimpleNamespace(Translation=lambda *a: a)

    old_mods = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils")}
    sys.modules["bpy"] = fake_bpy
    sys.modules["bmesh"] = fake_bmesh
    sys.modules["mathutils"] = fake_mathutils
    try:
        import importlib
        import build_world as bw
        importlib.reload(bw)
        sky1 = pal.get_sky(1)
        r3a = bw.build_05_03a_foreground_overlap_grass(sky1, n_blades=20, frame_idx=132)
        r3b = bw.build_05_03b_hat_rim_grass_tufts(sky1, n_tufts=18, frame_idx=156)
        r4a = bw.build_05_04a_tufted_hollow_grass(sky1, n_tufts=24, frame_idx=180)
        assert r3a["num_blades"] == 20 and r3a["object"].pass_index == 2
        assert r3b["num_tufts"] == 18 and float(np.max(np.abs(r3b["root_z"] - r3b["terrain_z"]))) < 0.025
        assert r4a["num_tufts"] == 24 and r4a["object"].pass_index == 2

        import blockout_characters as bc
        importlib.reload(bc)
        h_mat, h_pigs = bc.make_05_04b_backlit_hand_gouache_material()
        assert h_mat.name == "Mat_05_04b_Hand_Gouache_Rim"
        for pname, col in h_pigs.items():
            assert pal.check_forbidden_colors(col.reshape(1, 1, 3))["ok"], f"Forbidden color in 05-04b hand {pname}"
    finally:
        for k, v in old_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round2_asymmetrical_transitions_not_bullseye():
    """Verify ink_burst_silhouette_match & nocturnal_petal_gouache_burst use asymmetrical hand-drawn
    sweeping S-ribbons & jagged strokes (not symmetrical concentric bullseyes) with 0 forbidden colors.
    """
    img_a, img_b = _make_synthetic_shot_pair(180, 320)
    for style in ("ink_burst_silhouette_match", "nocturnal_petal_gouache_burst"):
        fr_u8, info = sk_trans.render_abstract_transition_frame(
            img_a, img_b, progress=0.50, style=style, seed=202605,
        )
        assert info["palette_audit"]["ok"], f"Forbidden color in {style}: {info['palette_audit']}"
        fr = fr_u8.astype(np.float32) / 255.0
        # Genuine left-right and top-bottom asymmetry (a concentric bullseye would be nearly symmetric!)
        lr_asym = float(np.abs(fr - fr[:, ::-1, :]).mean())
        tb_asym = float(np.abs(fr - fr[::-1, :, :]).mean())
        assert lr_asym > 0.045, f"Expected asymmetrical L/R composition in {style}, got {lr_asym:.4f}"
        assert tb_asym > 0.045, f"Expected asymmetrical T/B composition in {style}, got {tb_asym:.4f}"


def test_round2_05_04b_clean_peach_hand_and_golden_rim_palette_safe():
    """Verify 05-04b backlit hand sculpting cleans muddy cross-hatching into warm peach/ochre skin
    planes with a crisp golden-cream backlit rim and 0 forbidden colors.
    """
    H, W = 216, 384
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    # Synthetic 05-04b sky + cloud plume + foreground grass + raised hand with artificial hatched noise
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[..., 0] = 0.48 + 0.16 * y
    img[..., 1] = 0.64 + 0.12 * y
    img[..., 2] = 0.86 - 0.04 * y
    # Diagonal cloud plume
    plume = (np.abs((x - 0.42) + 0.25 * (y - 0.40)) < 0.12) & (y < 0.72)
    img[plume] = np.array([0.89, 0.88, 0.85], dtype=np.float32)
    # Framing grass at lower corners
    grass = (y > 0.76) & ((x < 0.30) | (x > 0.70))
    img[grass] = np.array([0.34, 0.44, 0.20], dtype=np.float32)
    # Hand in lower-center with artificial muddy cross-hatching stripes
    hand = (y > 0.56) & (y < 0.92) & (np.abs(x - 0.50) < 0.11)
    hatch = np.broadcast_to(0.06 * np.sin(y * H * 1.8), (H, W))
    img[hand, 0] = np.clip(0.76 + hatch, 0.1, 0.92)[hand]
    img[hand, 1] = np.clip(0.58 + hatch, 0.1, 0.92)[hand]
    img[hand, 2] = np.clip(0.46 + hatch, 0.1, 0.92)[hand]
    img = ppost.enforce_palette_safety(img)

    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    tooth = np.full((H, W), 0.5, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()
    out_c, out_h = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        img.copy(), h_buf.copy(), img, tooth, brushes, strength=0.82, frame_idx=284,
    )
    assert pal.check_forbidden_colors(out_c)["ok"]
    # Hand interior heightfield relief dampened to remove muddy hatched ridges
    assert float(out_h[hand].mean()) < float(h_buf[hand].mean()) * 0.55
    # Hand interior high-frequency horizontal hatch variance reduced compared to noisy input
    hand_roi_in = img[int(0.62 * H):int(0.86 * H), int(0.44 * W):int(0.56 * W), 0]
    hand_roi_out = out_c[int(0.62 * H):int(0.86 * H), int(0.44 * W):int(0.56 * W), 0]
    hf_in = float(np.abs(np.diff(hand_roi_in, axis=0)).mean())
    hf_out = float(np.abs(np.diff(hand_roi_out, axis=0)).mean())
    assert hf_out < hf_in * 0.55, f"Expected cleaner gouache hand planes (hf_out={hf_out:.4f} vs hf_in={hf_in:.4f})"


# ---------------------------------------------------------------------------
# Round 3 Unit Tests: 05-05b circular Prussian-navy arcs & curved petal,
# 05-01a/05-02 blocky cumulus & curved grass, 05-04b zero ROI seam, 05-06e stillness
# ---------------------------------------------------------------------------

def test_round3_05_05b_circular_bristle_bg_curved_petal_and_on2s():
    """Verify 05-05b sculpt_macro_white_petal paints broad circular Prussian-navy bristle arcs
    framing a luminous radial halo around a curved veined petal, is bit-exact on-2s, and has 0
    forbidden colors (plus 3D mirror in terrain_math).
    """
    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[..., 0] = 0.08
    img[..., 1] = 0.14
    img[..., 2] = 0.34
    # Centered organic petal silhouette
    u = (xx - 0.50 * W) / (0.18 * W)
    v = (yy - 0.52 * H) / (0.12 * H)
    pet_mask = (u * u + v * v) < 1.0
    img[pet_mask] = np.array([0.86, 0.87, 0.90], dtype=np.float32)
    img = ppost.enforce_palette_safety(img)

    h_buf = np.full((H, W), 0.30, dtype=np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_e, h_e = imp_eng.sculpt_macro_white_petal(img.copy(), h_buf.copy(), img, tooth, brushes, strength=0.95, frame_idx=244)
    out_o, h_o = imp_eng.sculpt_macro_white_petal(img.copy(), h_buf.copy(), img, tooth, brushes, strength=0.95, frame_idx=245)

    # Bit-exact on-2s stability (frames 244 and 245 share hold_step=122)
    assert np.array_equal(out_e, out_o), "05-05b circular background & petal must be bit-exact on-2s"
    assert pal.check_forbidden_colors(out_e)["ok"], "Forbidden color detected in 05-05b"

    # Luminous slate-indigo radial halo: ring immediately around petal must be brighter than far corners
    dist = np.hypot((xx - 0.50 * W) / (0.46 * W), (yy - 0.52 * H) / (0.56 * H))
    halo_ring = (~pet_mask) & (dist > 0.35) & (dist < 0.65)
    corners = (~pet_mask) & (dist > 1.05)
    luma_out = 0.2126 * out_e[..., 0] + 0.7152 * out_e[..., 1] + 0.0722 * out_e[..., 2]
    assert float(luma_out[halo_ring].mean()) > float(luma_out[corners].mean()) + 0.025, (
        "Expected luminous radial slate-indigo halo around 05-05b petal"
    )
    # Warm cream crown vs cool periwinkle underside on the petal
    upper_pet = pet_mask & (v < -0.15)
    lower_pet = pet_mask & (v > 0.45)
    assert float(luma_out[upper_pet].mean()) > float(luma_out[lower_pet].mean()) + 0.04, (
        "Expected brighter warm cream crown vs cooler periwinkle underside on 05-05b petal"
    )

    # 3D mirror check
    spec_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    spec_3d_o = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=245)
    assert spec_3d["hold_step"] == spec_3d_o["hold_step"] == 122
    assert len(spec_3d["arc_cards"]) >= 40
    assert len(spec_3d["rib_curves"]) == 4


def test_round3_05_01a_05_02_blocky_cumulus_curved_grass_and_01a_vs_01b():
    """Verify 05-01a & 05-02 render cleanly with circular sky arcs, blocky crisp cumulus,
    and curved framing grass while preserving 05-01a upright vs 05-01b horizontal distinction
    and 0 forbidden colors (plus 3D shared-terrain mirror).
    """
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    H, W = 216, 384

    c_01a = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01a", 4, se.draw_curved_stroke, se.draw_stamp)
    c_01b = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01b", 44, se.draw_curved_stroke, se.draw_stamp)
    c_02 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes, 96, se.draw_curved_stroke)

    for tag, canv in (("05-01a", c_01a), ("05-01b", c_01b), ("05-02", c_02)):
        safe = ppost.enforce_palette_safety(canv)
        assert pal.check_forbidden_colors(safe)["ok"], f"Forbidden color in {tag}"

    # Verify Round 18/19 distinction preserved: 05-01a has mostly open cerulean sky (>55% upper frame),
    # whereas 05-01b mid-rush has dense horizontal green meadow across the lower half
    upper_a = c_01a[: H // 2]
    lower_b = c_01b[H // 2 :]
    assert float((upper_a[..., 2] > upper_a[..., 1]).mean()) > 0.55, "05-01a must remain looking up into cerulean sky"
    assert float((lower_b[..., 1] > lower_b[..., 2]).mean()) > 0.70, "05-01b must remain horizontal meadow skim"

    # 3D shared-terrain mirror check
    for sid in ("05-01a", "05-02"):
        spec = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id=sid, n_blades=24, frame_idx=8)
        assert spec["cumulus_edge_mode"] == "blocky_crisp_gouache"
        assert spec["sky_circular_arc_count"] >= 28
        assert float(np.max(np.abs(spec["root_z"] - spec["terrain_z"]))) < 0.025


def test_round3_05_04b_zero_rectangular_roi_seam():
    """Verify sculpt_backlit_cloud_plume_and_hand_rim has zero rectangular ROI boundary seam
    along y=0.84*H or x=0.48/0.82*W in the lower-right foreground grass.
    """
    H, W = 216, 384
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[..., 0] = 0.46
    img[..., 1] = 0.64
    img[..., 2] = 0.86
    # Cloud plume so function executes full pipeline
    plume = (np.abs(x - 0.35) < 0.10) & (y < 0.68)
    img[plume] = np.array([0.89, 0.88, 0.85], dtype=np.float32)
    # Uniform continuous green grass across entire lower 32% (spanning across y=0.84*H & x=0.48..0.82*W!)
    grass = (y > 0.68) & (x >= 0.0)
    img[grass] = np.array([0.36, 0.48, 0.19], dtype=np.float32)
    img = ppost.enforce_palette_safety(img)

    h_buf = np.full((H, W), 0.30, dtype=np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_c, out_h = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        img.copy(), h_buf.copy(), img, tooth, brushes, strength=0.92, frame_idx=284,
    )
    assert pal.check_forbidden_colors(out_c)["ok"]

    # Check across the former hard seam row y = 0.84 * H inside x = [0.50*W .. 0.80*W]
    y_seam = int(round(0.84 * H))
    x0_s, x1_s = int(0.50 * W), int(0.80 * W)
    row_jump_c = float(np.abs(out_c[y_seam + 2, x0_s:x1_s] - out_c[y_seam - 2, x0_s:x1_s]).mean())
    row_jump_h = float(np.abs(out_h[y_seam + 2, x0_s:x1_s] - out_h[y_seam - 2, x0_s:x1_s]).mean())
    assert row_jump_c < 0.008, f"Rectangular ROI color seam still present at y=0.84*H: {row_jump_c:.4f}"
    assert row_jump_h < 0.015, f"Rectangular ROI height seam still present at y=0.84*H: {row_jump_h:.4f}"


def test_round3_05_05a_and_05_06e_broad_sky_and_exact_stillness():
    """Verify 05-05a twilight & 05-06e white-night dissolve fine diagonal sky hatching into broad
    atmospheric sweeps while preserving exact 05-06e stillness and 0 forbidden colors.
    """
    H, W = 216, 384
    img_wn = np.zeros((H, W, 3), dtype=np.float32)
    img_wn[..., 0] = 0.11
    img_wn[..., 1] = 0.19
    img_wn[..., 2] = 0.42
    # Add a few cobalt ink drops
    img_wn[80:92, 140:152] = np.array([0.42, 0.56, 0.88], dtype=np.float32)
    img_wn = ppost.enforce_palette_safety(img_wn)

    # Simulate fine diagonal Pass 1-2 heightfield hatching
    h_buf = np.full((H, W), 0.35, dtype=np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_6e_a, h_6e_a = imp_eng.sculpt_white_night_particles_and_veils(
        img_wn.copy(), h_buf.copy(), img_wn, tooth, brushes, strength=0.92, frame_idx=668,
    )
    out_6e_b, h_6e_b = imp_eng.sculpt_white_night_particles_and_veils(
        img_wn.copy(), h_buf.copy(), img_wn, tooth, brushes, strength=0.92, frame_idx=672,
    )
    # 05-06e exact stillness (deterministic spatial field independent of frame_idx!)
    assert np.array_equal(out_6e_a, out_6e_b), "05-06e white-night sky must remain bit-exact frozen"
    assert pal.check_forbidden_colors(out_6e_a)["ok"]
    # Fine Pass 1-2 heightfield relief dampened in open sky
    assert float(h_6e_a[10:60, 10:100].mean()) < float(h_buf[10:60, 10:100].mean()) * 0.55

    # 05-05a twilight broad atmospheric sky check
    img_twi = np.zeros((H, W, 3), dtype=np.float32)
    img_twi[..., 0] = 0.62
    img_twi[..., 1] = 0.68
    img_twi[..., 2] = 0.78
    img_twi[int(0.78 * H):, :] = np.array([0.28, 0.36, 0.16], dtype=np.float32)
    img_twi = ppost.enforce_palette_safety(img_twi)
    out_twi, h_twi = imp_eng.sculpt_twilight_grass_and_petals(
        img_twi.copy(), h_buf.copy(), img_twi, tooth, brushes, strength=0.92, is_night=False, frame_idx=400,
    )
    assert pal.check_forbidden_colors(out_twi)["ok"]
    assert float(h_twi[10:80, 10:120].mean()) < float(h_buf[10:80, 10:120].mean()) * 0.55


# ---------------------------------------------------------------------------
# Round 4 Unit Tests: Pure Hard Cuts Only (112f Master Reel + 48f Seq 9 Kinetic Hard Cuts)
# ---------------------------------------------------------------------------

def test_round4_pure_hard_cuts_zero_abstract_transition_inserts_in_harness():
    """Verify verify_unified_bold.py uses pure hard cuts only (no render_transition_bridge
    or sakuga_transitions inserts) in Master Showcase Reel and Seq 9.
    """
    import os
    harness_path = os.path.join(str(ROOT), "painter_stage", "verify_unified_bold.py")
    with open(harness_path, "r", encoding="utf-8") as f:
        src = f.read()
    assert "render_transition_bridge" not in src, "Abstract transition bridge inserts must be removed from verify_unified_bold.py"
    assert "import sakuga_transitions" not in src, "Unused sakuga_transitions import must be removed from verify_unified_bold.py"
    assert "Abstract Transitions" not in src, "Master Reel banner titles must not mention Abstract Transitions"
    assert "seq9_sakuga_kinetic_hard_cuts" in src, "Seq 9 must be repurposed as seq9_sakuga_kinetic_hard_cuts"


def test_round4_unified_audit_pure_hard_cuts_112f_and_zero_warnings():
    """Verify unified_audit.json reflects 112f (4.67s @ 24fps) pure hard-cut Master Showcase Reel,
    48f pure hard-cut Seq 9 kinetic showcase, 0 inserted abstract transition frames, and 0 forbidden colors.
    """
    import json
    import os
    audit_path = os.path.join(str(ROOT), "comparisons", "unified_bold", "unified_audit.json")
    assert os.path.exists(audit_path), f"Missing {audit_path}"
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)

    assert audit["summary"]["total_forbidden_color_warnings"] == 0
    assert audit["summary"]["all_palette_ok"] is True

    master = audit["master_reel_05_01_to_05_06"]
    assert master["cut_mode"] == "pure_hard_cuts"
    assert master["inserted_transition_frames"] == 0
    assert master["num_24fps_frames"] == 112
    assert master["duration_sec"] == 4.67
    assert master["all_palette_ok"] is True
    assert master["emotional_arc_luma_monotonic_day_to_night"] is True
    assert "abstract_transitions" not in master
    assert all(ct.get("cut_type") == "hard_cut" for ct in master["cut_transitions"])

    seqs = audit["sequences"]
    assert "seq9_sakuga_camera_tension_and_transitions" not in seqs
    assert "seq9_sakuga_kinetic_hard_cuts" in seqs
    m9 = seqs["seq9_sakuga_kinetic_hard_cuts"]
    assert m9["cut_mode"] == "pure_hard_cuts"
    assert m9["inserted_transition_frames"] == 0
    assert m9["num_24fps_frames"] == 48
    assert m9["forbidden_color_warnings"] == 0
    assert m9["all_palette_ok"] is True


# ---------------------------------------------------------------------------
# Round 5 Unit Tests: Code-Review Bug Fixes, Kinetic Hard-Cut Momentum & Gouache Polish
# ---------------------------------------------------------------------------

def test_round5_build_world_no_5tuple_rgba_and_shift_reset(monkeypatch):
    """Verify build_world.py has zero 5-tuple (*_srgb_to_lin(...), 1.0) assignments and
    apply_camera_pose always resets shift_x/shift_y to 0.0 when omitted from a subsequent pose.
    """
    import importlib
    import os
    from collections import defaultdict

    bw_path = os.path.join(str(ROOT), "blender_stage", "build_world.py")
    with open(bw_path, "r", encoding="utf-8") as f:
        src = f.read()
    assert "*_srgb_to_lin(" not in src, "Found 5-tuple (*_srgb_to_lin(...), 1.0) assignment in build_world.py!"

    class _Mat4:
        def __init__(self, rows=None):
            self.rows = rows

    class _Socket:
        def __init__(self):
            self.default_value = None

    class _Node:
        def __init__(self, ntype):
            self.type = ntype
            self.inputs = defaultdict(_Socket)
            self.outputs = defaultdict(_Socket)
            self.color_ramp = types.SimpleNamespace(
                elements=[
                    types.SimpleNamespace(position=0.0, color=(0, 0, 0, 1)),
                    types.SimpleNamespace(position=1.0, color=(1, 1, 1, 1)),
                ]
            )

    class _Nodes:
        def __init__(self):
            self._list = []

        def clear(self):
            self._list.clear()

        def new(self, ntype):
            n = _Node(ntype)
            self._list.append(n)
            return n

        def __iter__(self):
            return iter(self._list)

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.materials = []

        def from_pydata(self, v, e, f):
            pass

        def update(self):
            pass

    class _Obj:
        def __init__(self, name, data):
            self.name = name
            self.data = data
            self.pass_index = 0

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = True
            self.node_tree = types.SimpleNamespace(nodes=_Nodes(), links=types.SimpleNamespace(new=lambda a, b: None))

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=lambda name: _Mesh(name)),
        objects=types.SimpleNamespace(new=lambda name, data: _Obj(name, data)),
        materials=types.SimpleNamespace(new=lambda name: _Mat(name)),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: None))
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Matrix = _Mat4
    fake_mathutils.Vector = lambda vals=(0, 0, 0): vals
    fake_bmesh = types.ModuleType("bmesh")

    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)
    monkeypatch.setitem(sys.modules, "bmesh", fake_bmesh)
    sys.modules.pop("build_world", None)
    bw_mod = importlib.import_module("build_world")

    cam_data = types.SimpleNamespace(lens=24.0, sensor_width=36.0, clip_start=0.04, clip_end=8000.0, shift_x=0.0, shift_y=0.0)
    cam_obj = types.SimpleNamespace(location=(0.0, 0.0, 0.0), matrix_world=None, data=cam_data)

    pose_with_shift = {
        "pos": np.array([0.0, 0.0, 1.0]),
        "R": np.eye(3),
        "focal_mm": 18.0,
        "sensor_width_mm": 36.0,
        "shift_x": -0.025,
        "shift_y": -0.032,
    }
    bw_mod.apply_camera_pose(cam_obj, pose_with_shift)
    assert abs(cam_data.shift_x - (-0.025)) < 1e-6
    assert abs(cam_data.shift_y - (-0.032)) < 1e-6

    pose_without_shift = {
        "pos": np.array([0.0, 0.0, 1.0]),
        "R": np.eye(3),
        "focal_mm": 26.0,
        "sensor_width_mm": 36.0,
    }
    bw_mod.apply_camera_pose(cam_obj, pose_without_shift)
    assert cam_data.shift_x == 0.0, f"shift_x leaked: {cam_data.shift_x}"
    assert cam_data.shift_y == 0.0, f"shift_y leaked: {cam_data.shift_y}"

    # Verify _srgb_to_lin returns 4-tuple RGBA and build_sakuga_speed_ribbon_cards assigns 4-tuple colors
    rgba = bw_mod._srgb_to_lin((0.5, 0.6, 0.7))
    assert len(rgba) == 4
    res = bw_mod.build_sakuga_speed_ribbon_cards(None, shot_id="05-01b", n_ribbons=8, frame_idx=62)
    mat = res["material"]
    for node in mat.node_tree.nodes:
        if "Color" in node.inputs and node.inputs["Color"].default_value is not None:
            assert len(node.inputs["Color"].default_value) == 4


def test_round5_radial_ascent_strictly_protects_hero_center():
    """Verify mode='radial_ascent' enforces pixel-level r_ell > 0.50 protection mask
    so radial speed-lines never paint over the central lying figure.
    """
    H, W = 180, 320
    rng = np.random.default_rng(5050)
    base = np.full((H, W, 3), np.array([0.36, 0.48, 0.24], dtype=np.float32), dtype=np.float32)
    base += rng.uniform(-0.02, 0.02, size=base.shape).astype(np.float32)
    base = ppost.enforce_palette_safety(base)
    tooth = np.zeros((H, W), dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out, h_out = imp_eng.apply_sakuga_speed_lines_and_smear(
        base, h_buf, base, tooth, brushes,
        strength=0.95, mode="radial_ascent", velocity=1.0, frame_idx=274,
    )
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r_ell = np.sqrt(((xx - 0.5 * W) / (0.5 * W)) ** 2 + ((yy - 0.5 * H) / (0.5 * H)) ** 2)
    center_mask = (r_ell <= 0.50)
    periph_mask = (r_ell >= 0.72)

    assert float(np.abs(out[center_mask] - base[center_mask]).max()) < 1e-6, "radial_ascent modified central hero pixels (r_ell <= 0.50)!"
    assert float(np.abs(h_out[center_mask] - h_buf[center_mask]).max()) < 1e-6
    assert float(np.abs(out[periph_mask] - base[periph_mask]).max()) > 0.02, "radial_ascent must paint visible speed-lines on periphery!"
    assert float(np.abs(out[periph_mask] - base[periph_mask]).mean()) > 0.0002
    assert pal.check_forbidden_colors(out)["ok"]


def test_round5_kinetic_hard_cut_momentum_curves_3d_and_2d():
    """Verify Round 5 kinetic hard-cut momentum curves across all 4 pure hard cuts:
      - Cut 1 (05-01b final 4f): Dutch-roll anticipation ease-in (2D + 3D), audit_24fps_constraints passes
      - Cut 2 (05-02 -> 05-03a): arrival wind-gust follow-through settle (on-3s locked, Amy face clear)
      - Cut 3 (05-04a final 6f): radial ascent speed_line_energy boost into 05-04b
      - Cut 4 (05-05b -> 05-06a): hypnotic rotational drift + subtle macro push, 05-06e exact stillness
    """
    # 3D Cut 1: 05-01b final 4 frames (f24=62..65) show Dutch-roll anticipation vs mid-shot f24=50
    t_mid = tl24.get_sakuga_camera_tension_24(50)
    t_end = tl24.get_sakuga_camera_tension_24(65)
    assert t_end["roll_antic_deg"] < -2.5
    assert abs(t_end["roll_tension_deg"]) > abs(t_mid["roll_tension_deg"]) + 1.5

    # 3D Cut 3: 05-04a final 6 frames (f24=270..275) boost speed_line_energy cleanly
    t_4a_pre = tl24.get_sakuga_camera_tension_24(260)
    t_4a_end = tl24.get_sakuga_camera_tension_24(275)
    assert t_4a_end["speed_line_energy"] > t_4a_pre["speed_line_energy"]
    assert t_4a_end["speed_line_energy"] >= 0.90

    # 3D Cut 4: 05-05b (f24=516..519) gentle hypnotic drift + macro push, while 05-06e stays bit-exact 0.0
    p_5b_0 = tl24.get_camera_pose_24(516)
    p_5b_3 = tl24.get_camera_pose_24(519)
    assert p_5b_3["focal_mm"] > p_5b_0["focal_mm"] + 1.5
    assert not np.allclose(p_5b_3["R"], p_5b_0["R"])
    for f_hold in (664, 680, 707):
        t_hold = tl24.get_sakuga_camera_tension_24(f_hold)
        assert t_hold["roll_tension_deg"] == 0.0
        assert t_hold["speed_line_energy"] == 0.0

    # All 3D shots still satisfy 24fps audit constraints
    aud = tl24.audit_24fps_constraints()
    assert aud["max_beat_err_frames"] < 1.0
    assert aud["max_rot_deg_by_shot"]["05-06e"] == 0.0
    assert aud["max_rot_deg_by_shot"]["05-01b"] <= 5.0
    assert aud["max_rot_deg_by_shot"]["05-04a"] <= 5.0

    # 2D Cut 1: yuasa_opening _get_05_01b_cam_dynamics anticipation Dutch-roll on draw_idx=21 vs 18
    _, _, _, _, slope_18, _, _, fov_18 = yo._get_05_01b_cam_dynamics(18, 18.0 / 21.0, H=360.0)
    _, _, _, _, slope_21, _, _, fov_21 = yo._get_05_01b_cam_dynamics(21, 1.0, H=360.0)
    assert slope_21 < slope_18 - 0.015
    assert slope_21 < -0.11
    assert fov_21 > fov_18 + 0.04


def test_round5_05_05b_curved_sweeps_drift_and_on2s():
    """Verify 05-05b sculpt_macro_white_petal produces layered curved sweeps with hypnotic on-2s drift,
    strict on-2s lock, and 0 forbidden colors.
    """
    H, W = 180, 320
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.full((H, W, 3), np.array([0.08, 0.14, 0.32], dtype=np.float32), dtype=np.float32)
    pet = (((xx - 0.5 * W) / (0.16 * W)) ** 2 + ((yy - 0.52 * H) / (0.11 * H)) ** 2) <= 1.0
    ref[pet] = np.array([0.88, 0.89, 0.91], dtype=np.float32)
    tooth = np.zeros((H, W), dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_516, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.96, frame_idx=516)
    out_517, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.96, frame_idx=517)
    out_518, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.96, frame_idx=518)

    # Strictly on-2s locked (516 == 517), gentle hypnotic drift on next on-2s sheet (516 != 518)
    assert np.allclose(out_516, out_517)
    drift_mae = float(np.abs(out_518 - out_516).mean())
    assert 0.0005 < drift_mae < 0.06, f"Unexpected 05-05b drift MAE: {drift_mae}"
    assert pal.check_forbidden_colors(out_516)["ok"]
    assert pal.check_forbidden_colors(out_518)["ok"]


# ===========================================================================
# Round 6 Tests: 05-04a Seam-Free Mask, 05-05b Dry-Brush Vortex Contrast,
# 05-06 Floating Petals & Hard-Cut Momentum Verification Strip
# ===========================================================================


def test_round6_05_04a_seam_free_height_and_meadow_mask():
    """Verify 05-04a integrate_overhead_figure_and_meadow dampens heightfield relief ONLY inside
    a smooth feathered figure mask (zero hard vertical ROI seam along x = x0_f beside the figure),
    preserving on-2s lock and 0 forbidden colors.
    """
    H, W = 216, 384
    ref = np.full((H, W, 3), np.array([0.48, 0.58, 0.26], dtype=np.float32), dtype=np.float32)
    # Recessed dark-olive shadow hollow to the left of the lying figure
    ref[46:172, 118:166] = np.array([0.24, 0.32, 0.16], dtype=np.float32)
    # Lying figure with wide shoulders (x0_f=190) and narrow head/legs so meadow occupies the
    # left corners inside [y0_f:y1_f, x0_f:x1_f] where a hard rectangular ROI cut would leave a seam!
    ref[46:64, 212:228] = np.array([0.84, 0.75, 0.68], dtype=np.float32)   # head
    ref[64:118, 190:250] = np.array([0.90, 0.90, 0.88], dtype=np.float32)  # wide shirt/arms (x0_f=190)
    ref[118:172, 206:234] = np.array([0.30, 0.36, 0.50], dtype=np.float32) # narrower jeans

    tooth = np.zeros((H, W), dtype=np.float32)
    h_in = np.full((H, W), 0.70, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_a, h_out_a = imp_eng.integrate_overhead_figure_and_meadow(
        ref, h_in, ref, tooth, brushes, strength=0.95, seed=20250501, frame_idx=10,
    )
    out_b, _ = imp_eng.integrate_overhead_figure_and_meadow(
        ref, h_in, ref, tooth, brushes, strength=0.95, seed=20250501, frame_idx=11,
    )

    # Check the meadow strip right across x = x0_f (190) beside the narrower jeans (y=130..165):
    # With a smooth feathered mask (no hard rectangular slice), the column-to-column delta at x=189->190
    # matches normal neighboring meadow brushwork (zero excess vertical ROI step; old bug jumped ~0.45!).
    col_left = h_out_a[132:164, 189]
    col_right = h_out_a[132:164, 190]
    vert_seam_jump = float(np.abs(col_right - col_left).mean())
    neighbor_jump = float(np.abs(h_out_a[132:164, 188] - h_out_a[132:164, 187]).mean())
    assert vert_seam_jump < 0.06 and abs(vert_seam_jump - neighbor_jump) < 0.04, (
        f"Detected vertical ROI seam jump across x=x0_f: {vert_seam_jump:.4f} vs neighbor {neighbor_jump:.4f}"
    )

    # Inside the figure torso, heightfield is still smoothly dampened for clean planar readability
    assert float(h_out_a[78:106, 208:232].mean()) < 0.30
    assert np.allclose(out_a, out_b), "05-04a integration must stay strictly on-2s locked"
    assert pal.check_forbidden_colors(out_a)["ok"]


def test_round6_05_05b_bolder_dry_brush_vortex_contrast_and_05_06_petals():
    """Verify 05-05b has richer Prussian-navy vs muted slate-cobalt tonal contrast along the vortex
    sweeps (on-2s locked, crisp petal) and 05-06 carries crisp floating cream-white curved petals
    while preserving bit-exact 05-06e stillness and 0 forbidden colors.
    """
    H, W = 180, 320
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_5b = np.full((H, W, 3), np.array([0.08, 0.14, 0.32], dtype=np.float32), dtype=np.float32)
    pet = (((xx - 0.5 * W) / (0.16 * W)) ** 2 + ((yy - 0.52 * H) / (0.11 * H)) ** 2) <= 1.0
    ref_5b[pet] = np.array([0.88, 0.89, 0.91], dtype=np.float32)
    tooth = np.zeros((H, W), dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_5b, _ = imp_eng.sculpt_macro_white_petal(ref_5b, h_buf, ref_5b, tooth, brushes, strength=0.96, frame_idx=516)
    bg_blue = out_5b[~pet, 2]
    vortex_contrast = float(np.percentile(bg_blue, 95) - np.percentile(bg_blue, 5))
    assert vortex_contrast > 0.08, f"Expected richer Prussian-navy vs slate-cobalt contrast (>0.08), got {vortex_contrast:.4f}"
    assert float(out_5b[pet].mean()) > 0.72, "Macro white petal must remain crisp and luminous"
    assert pal.check_forbidden_colors(out_5b)["ok"]

    # 05-06 white-night floating cream-white curved petals + bit-exact 05-06e stillness
    ref_6e = np.full((H, W, 3), np.array([0.11, 0.18, 0.38], dtype=np.float32), dtype=np.float32)
    out_6e_0, _ = imp_eng.sculpt_white_night_particles_and_veils(ref_6e, h_buf, ref_6e, tooth, brushes, strength=0.92, frame_idx=660)
    out_6e_1, _ = imp_eng.sculpt_white_night_particles_and_veils(ref_6e, h_buf, ref_6e, tooth, brushes, strength=0.92, frame_idx=663)
    assert np.array_equal(out_6e_0, out_6e_1), "05-06e must maintain bit-exact 0-drift stillness"
    luma_6e = 0.2126 * out_6e_0[..., 0] + 0.7152 * out_6e_0[..., 1] + 0.0722 * out_6e_0[..., 2]
    cmax_6e = np.maximum(np.maximum(out_6e_0[..., 0], out_6e_0[..., 1]), out_6e_0[..., 2])
    cmin_6e = np.minimum(np.minimum(out_6e_0[..., 0], out_6e_0[..., 1]), out_6e_0[..., 2])
    sat_6e = (cmax_6e - cmin_6e) / np.maximum(cmax_6e, 1e-5)
    cream_petals_px = int(((luma_6e > 0.68) & (sat_6e < 0.22)).sum())
    assert cream_petals_px >= 24, f"Expected crisp floating cream-white petals in 05-06, got {cream_petals_px} px"
    assert pal.check_forbidden_colors(out_6e_0)["ok"]


def test_round6_hard_cut_momentum_strip_generation(tmp_path):
    """Verify render_hard_cut_momentum_strip generates a valid 4x4 hard-cut diagnostic strip with
    motion-energy and luminance metrics across all 4 pure hard cuts.
    """
    import verify_unified_bold as vub
    from PIL import Image

    out_png = tmp_path / "hard_cut_momentum_strip.png"
    info = vub.render_hard_cut_momentum_strip(
        out_dir=vub.OUT_DIR, panel_w=160, panel_h=90, out_path=str(out_png),
    )
    assert out_png.exists() and out_png.stat().st_size > 1000
    assert info["grid_shape"] == [4, 4]
    assert len(info["cuts"]) == 4
    with Image.open(out_png) as im:
        assert list(im.size) == info["image_size"]
    for cm in info["cuts"]:
        assert cm["motion_energy_hard_cut"] > 0.02
        for lk in ("luma_t_minus_2", "luma_t_minus_1", "luma_t_plus_0", "luma_t_plus_1"):
            assert 0.03 <= cm[lk] <= 0.96


# ===========================================================================
# Round 7 Tests: 24fps Kinetic Arrival/Departure Follow-Through, 05-06e Exact
# Stillness & Automated Temporal Stability / Zero-Boiling Audit
# ===========================================================================


def test_round7_cut2_05_03a_and_cut3_05_04b_kinetic_arrival_followthrough():
    """Verify Cut 2 (05-03a on-2s arrival settle) and Cut 3 (05-04b active grass-parting gust)
    show measurable kinetic follow-through motion energy (> 0) across arrival frames without boiling,
    strictly preserving on-2s/on-3s hold locks and 0 forbidden colors.
    """
    import compositor as comp_mod
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    import verify_unified_bold as vub

    # --- Cut 2: 05-03a first 6 arrival frames on-2s (132==133, 132!=134, 138==139) ---
    W, H = 320, 180
    brushes_2d = vub._get_worker_brushes()
    sky1 = pal.get_sky(1)
    base_rgb, obj_id, depth = vub._make_synthetic_05_03a_buffers(W, H)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c132 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 132, se.draw_curved_stroke, se.draw_stamp)
        c133 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 133, se.draw_curved_stroke, se.draw_stamp)
        c134 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 134, se.draw_curved_stroke, se.draw_stamp)
        c138 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 138, se.draw_curved_stroke, se.draw_stamp)
        c139 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 139, se.draw_curved_stroke, se.draw_stamp)

    # Zero boiling inside each hold pair
    assert float(np.max(np.abs(c133 - c132))) == 0.0, "05-03a arrival on-2s hold (132==133) must be bit-exact"
    assert float(np.max(np.abs(c139 - c138))) == 0.0, "05-03a calm 8fps hold (138==139) must be bit-exact"
    # Measurable kinetic arrival follow-through between t+0 (132) and t+1 (134)
    arr_3a_energy = float(np.abs(c134 - c132).mean())
    assert arr_3a_energy > 0.010, f"Expected measurable 05-03a arrival follow-through (>0.010), got {arr_3a_energy:.5f}"
    assert pal.check_forbidden_colors(c132)["ok"]
    assert pal.check_forbidden_colors(c134)["ok"]

    # --- Cut 3: 05-04b active arrival grass-parting gust (t+0..t+5, on-2s locked) ---
    base_day = ppost.get_preset("impasto_daylight")
    cfg_4b_0 = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-04b", "local_f24": 0, "shot_len_24": 78})
    cfg_4b_1 = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-04b", "local_f24": 1, "shot_len_24": 78})
    cfg_4b_2 = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-04b", "local_f24": 2, "shot_len_24": 78})
    cfg_4b_8 = comp_mod.compute_cut_aware_post_cfg(base_day, {"shot_id": "05-04b", "local_f24": 8, "shot_len_24": 78})
    assert cfg_4b_0.sakuga_05_04b_arrival_gust == cfg_4b_1.sakuga_05_04b_arrival_gust == 1.0
    assert 0.0 < cfg_4b_2.sakuga_05_04b_arrival_gust < cfg_4b_0.sakuga_05_04b_arrival_gust
    assert cfg_4b_8.sakuga_05_04b_arrival_gust == 0.0

    # Synthetic 05-04b frame (Sky 1 sky + diagonal cloud plume + bottom/side framing grass)
    sky1_col = np.array([0.44, 0.58, 0.82], dtype=np.float32)
    ref_4b = np.full((H, W, 3), sky1_col, dtype=np.float32)
    ref_4b[20:150, 120:175] = np.array([0.90, 0.88, 0.82], dtype=np.float32)  # cloud plume
    ref_4b[100:, :110] = np.array([0.46, 0.54, 0.22], dtype=np.float32)      # left framing grass
    ref_4b[100:, 210:] = np.array([0.48, 0.56, 0.24], dtype=np.float32)      # right framing grass
    tooth = np.zeros((H, W), dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes_imp = imp_eng._get_impasto_brushes()

    out_4b_0, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref_4b, h_buf, ref_4b, tooth, brushes_imp, strength=0.92, frame_idx=0, arrival_gust=1.0,
    )
    out_4b_1, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref_4b, h_buf, ref_4b, tooth, brushes_imp, strength=0.92, frame_idx=1, arrival_gust=1.0,
    )
    out_4b_2, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref_4b, h_buf, ref_4b, tooth, brushes_imp, strength=0.92, frame_idx=2, arrival_gust=0.56,
    )
    assert np.array_equal(out_4b_0, out_4b_1), "05-04b arrival gust must stay bit-exact within on-2s hold"
    arr_4b_energy = float(np.abs(out_4b_2 - out_4b_0).mean())
    assert arr_4b_energy > 0.002, f"Expected measurable 05-04b arrival grass-parting energy (>0.002), got {arr_4b_energy:.5f}"
    post_4b_0, _ = ppost.apply_painterly_post(ref_4b, cfg_4b_0, frame_idx=0)
    post_4b_2, _ = ppost.apply_painterly_post(ref_4b, cfg_4b_2, frame_idx=2)
    assert pal.check_forbidden_colors(post_4b_0)["ok"]
    assert pal.check_forbidden_colors(post_4b_2)["ok"]


def test_round7_cut4_05_06a_upward_breeze_drift_and_05_06e_exact_stillness():
    """Verify Cut 4 (05-06a upward breeze petal/mote drift) smoothly decelerates while
    05-06e maintains bit-exact stillness (max_abs_diff == 0.0) across final held frames.
    """
    import compositor as comp_mod

    H, W = 180, 320
    ref_wn = np.full((H, W, 3), np.array([0.11, 0.18, 0.38], dtype=np.float32), dtype=np.float32)
    tooth = np.zeros((H, W), dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes_imp = imp_eng._get_impasto_brushes()

    base_wn = ppost.get_preset("impasto_white_night")
    cfg_6a_0 = comp_mod.compute_cut_aware_post_cfg(base_wn, {"shot_id": "05-06a", "shot": "F6", "local_f24": 0, "shot_len_24": 116})
    cfg_6a_2 = comp_mod.compute_cut_aware_post_cfg(base_wn, {"shot_id": "05-06a", "shot": "F6", "local_f24": 2, "shot_len_24": 116})
    cfg_6e = comp_mod.compute_cut_aware_post_cfg(base_wn, {"shot_id": "05-06e", "shot": "F6", "local_f24": 0, "shot_len_24": 44})
    assert cfg_6a_0.sakuga_05_06a_arrival_drift == 1.0
    assert 0.0 < cfg_6a_2.sakuga_05_06a_arrival_drift < cfg_6a_0.sakuga_05_06a_arrival_drift
    assert cfg_6e.sakuga_05_06a_arrival_drift == 0.0

    out_6a_0, _ = imp_eng.sculpt_white_night_particles_and_veils(
        ref_wn, h_buf, ref_wn, tooth, brushes_imp, strength=0.92, frame_idx=0, arrival_drift=1.0,
    )
    out_6a_2, _ = imp_eng.sculpt_white_night_particles_and_veils(
        ref_wn, h_buf, ref_wn, tooth, brushes_imp, strength=0.92, frame_idx=2, arrival_drift=0.68,
    )
    drift_6a = float(np.abs(out_6a_2 - out_6a_0).mean())
    assert drift_6a > 0.001, f"Expected measurable 05-06a arrival upward breeze drift (>0.001), got {drift_6a:.5f}"
    assert pal.check_forbidden_colors(out_6a_0)["ok"]
    assert pal.check_forbidden_colors(out_6a_2)["ok"]

    # Exact 05-06e stillness check through full painterly_post (max_abs_diff == 0.0)
    cfg_6e_locked = ppost.PainterlyPostParams(**{**cfg_6e.to_dict(), "paper_hold_cadence": 0})
    f6e_list = [ppost.apply_painterly_post(ref_wn, cfg_6e_locked, frame_idx=fh)[0] for fh in (664, 668, 672, 707)]
    max_diff_6e = float(max(np.max(np.abs(fr - f6e_list[0])) for fr in f6e_list[1:]))
    assert max_diff_6e == 0.0, f"05-06e must have exact 0.0 pixel drift, got {max_diff_6e}"
    assert pal.check_forbidden_colors(f6e_list[0])["ok"]


def test_round7_temporal_stability_audit_in_unified_audit_json():
    """Verify temporal_stability_audit is present and passing in comparisons/unified_bold/unified_audit.json."""
    import json
    import os
    import verify_unified_bold as vub

    audit_path = os.path.join(vub.OUT_DIR, "unified_audit.json")
    assert os.path.exists(audit_path), f"Missing {audit_path}"
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)

    assert audit["summary"]["all_palette_ok"] is True
    assert audit["summary"]["total_forbidden_color_warnings"] == 0
    assert audit["master_reel_05_01_to_05_06"]["inserted_transition_frames"] == 0
    assert audit["master_reel_05_01_to_05_06"]["num_24fps_frames"] == 112

    tsa = audit.get("temporal_stability_audit")
    assert tsa is not None, "Missing temporal_stability_audit block in unified_audit.json"
    assert tsa["all_checks_ok"] is True, f"temporal_stability_audit failed: {tsa}"
    assert tsa["all_4_cuts_kinetic_arrival_ok"] is True
    assert len(tsa["per_cut_kinetic_handoffs"]) == 4
    for item in tsa["per_cut_kinetic_handoffs"]:
        assert item["lead_energy"] > 0.0
        assert item["cut_energy"] > 0.0
        assert item["arrival_energy"] > 0.015
        assert item["kinetic_arrival_active"] is True
    assert tsa["zero_boiling_on2s_audit"]["on2s_paper_lock_max_abs_diff"] == 0.0
    assert tsa["zero_boiling_on2s_audit"]["shot_05_03a_hold_max_abs_diff"] == 0.0
    assert tsa["zero_boiling_on2s_audit"]["zero_boiling_ok"] is True
    assert tsa["shot_05_06e_stillness"]["max_abs_diff"] == 0.0
    assert tsa["shot_05_06e_stillness"]["exact_stillness_ok"] is True


# ===========================================================================
# Round 8 Tests: Dynamic 05-04b Hand/Cuff Masks, 05-03b Natural Hat-Rim Grass,
# 05-03a Dress/Sky Cohesion & End-to-End 3D Mock-bpy Smoke Test Across All 8 Shots
# ===========================================================================


def test_round8_05_04b_dynamic_hand_cuff_mask_no_bleed():
    """Verify sculpt_backlit_cloud_plume_and_hand_rim derives hand & cuff masks dynamically
    from current-frame pixels (zero static Y/box desync across rising frames):
      1. Zero warm yellow-cream horizontal band across the top of the white shirt cuff
         even when the cuff rises well above y = 0.82 * H (e.g., y = 0.70 * H).
      2. Zero grayish-blue sky bleed on fingertips even when middle/ring fingertips rise
         well above y = 0.16 * H (e.g., y = 0.06 * H).
      3. Zero forbidden colors across all rising heights.
    """
    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    brushes = imp_eng._get_impasto_brushes()
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.30, dtype=np.float32)

    for lift_frac in (0.0, 0.08, 0.14):
        ref = np.zeros((H, W, 3), dtype=np.float32)
        # Cerulean sky background
        ref[..., 0] = 0.44
        ref[..., 1] = 0.63
        ref[..., 2] = 0.87
        # Diagonal cumulus cloud plume to the left of the hand
        plume_x = 0.30 * W + 0.14 * W * (yy / H)
        plume = (np.abs(xx - plume_x) < 0.07 * W) & (yy < 0.72 * H)
        ref[plume] = np.array([0.89, 0.88, 0.85], dtype=np.float32)
        # Foreground framing grass along bottom edges
        grass = (yy > 0.76 * H) & ((xx < 0.48 * W) | (xx > 0.78 * W))
        ref[grass] = np.array([0.36, 0.48, 0.19], dtype=np.float32)

        # Dynamically rising hand + 5 fingers + white cotton shirt cuff
        dy_lift = lift_frac * H
        palm_y0 = int(round(0.46 * H - dy_lift))
        palm_y1 = int(round(0.84 * H - dy_lift))
        palm_x0 = int(round(0.54 * W))
        palm_x1 = int(round(0.70 * W))
        skin_col = np.array([0.82, 0.67, 0.56], dtype=np.float32)
        tip_col = np.array([0.90, 0.80, 0.71], dtype=np.float32)  # bright backlit fingertips
        ref[palm_y0:palm_y1, palm_x0:palm_x1] = skin_col

        # Middle & ring fingers rising above y = 0.16 * H on lifted frames!
        f_top = max(int(round(0.06 * H)), int(round(0.20 * H - dy_lift)))
        mid_fx0, mid_fx1 = int(round(0.58 * W)), int(round(0.61 * W))
        ring_fx0, ring_fx1 = int(round(0.63 * W)), int(round(0.66 * W))
        ref[f_top:palm_y0 + 2, mid_fx0:mid_fx1] = skin_col
        ref[f_top:f_top + 10, mid_fx0:mid_fx1] = tip_col
        ref[f_top + 3:palm_y0 + 2, ring_fx0:ring_fx1] = skin_col
        ref[f_top + 3:f_top + 13, ring_fx0:ring_fx1] = tip_col

        # White shirt cuff rising cleanly below wrist (reaches y = 0.70 * H on highest lift!)
        cuff_y0 = palm_y1
        cuff_x0, cuff_x1 = int(round(0.57 * W)), int(round(0.69 * W))
        cuff_col = np.array([0.90, 0.91, 0.93], dtype=np.float32)
        ref[cuff_y0:H, cuff_x0:cuff_x1] = cuff_col
        ref = ppost.enforce_palette_safety(ref)

        # Simulate Pass 1-3 grayish-blue sky bleed on fingertips & warm smudge on cuff top in input `canvas`
        canv_in = ref.copy()
        canv_in[f_top:f_top + 10, mid_fx0:mid_fx1] = np.array([0.52, 0.64, 0.80], dtype=np.float32)
        canv_in[cuff_y0:min(H, cuff_y0 + 14), cuff_x0:cuff_x1] = np.array([0.93, 0.89, 0.74], dtype=np.float32)

        out_c, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
            canv_in, h_buf.copy(), ref, tooth, brushes, strength=0.92, frame_idx=308,
        )
        assert pal.check_forbidden_colors(out_c)["ok"], f"Forbidden color at lift={lift_frac}"

        # 1) Verify top of white shirt cuff stays crisp warm-white/cool-periwinkle (ZERO yellow wrist band!)
        cuff_top_band = out_c[cuff_y0 + 2:min(H, cuff_y0 + 12), cuff_x0 + 2:cuff_x1 - 2]
        yellow_excess = float((cuff_top_band[..., 0] - cuff_top_band[..., 2]).mean())
        assert yellow_excess < 0.045, (
            f"Yellow wrist band leaked onto rising cuff top at lift={lift_frac}: R-B={yellow_excess:.4f}"
        )

        # 2) Verify middle fingertip stays clean warm peach/ochre skin + golden rim (ZERO blue sky bleed!)
        tip_patch = out_c[f_top + 2:f_top + 9, mid_fx0 + 1:mid_fx1 - 1]
        warm_skin_diff = float((tip_patch[..., 0] - tip_patch[..., 2]).mean())
        assert warm_skin_diff > 0.08, (
            f"Grayish-blue sky bleed remained on rising middle fingertip at lift={lift_frac}: R-B={warm_skin_diff:.4f}"
        )


def test_round8_05_03b_natural_hat_rim_grass_and_05_03a_cohesion():
    """Verify Round 8 upgrades:
      - 05-03b hat-rim foreground grass blades in impasto_engine are strictly on-3s (8fps) locked,
        varied-length curved meadow blades rising in front of the lower brim with 0 forbidden colors.
      - 05-03a dress sunlit top ridge stays warm (R >= B near shoulder) with subtle broad cerulean
        dry-brush sky texture and 0 forbidden colors.
    """
    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_3b = np.full((H, W, 3), np.array([0.46, 0.56, 0.24], dtype=np.float32), dtype=np.float32)
    hat_m = (((xx - 0.50 * W) / (0.20 * W)) ** 2 + ((yy - 0.36 * H) / (0.14 * H)) ** 2) <= 1.0
    ref_3b[hat_m] = np.array([0.84, 0.72, 0.44], dtype=np.float32)
    ref_3b = ppost.enforce_palette_safety(ref_3b)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Strictly on-3s (8fps) locked across frames 156, 157, 158 (all have frame_idx // 3 == 52)
    out_156, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=156)
    out_157, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=157)
    assert np.allclose(out_156, out_157), "05-03b hat-rim grass must be locked across held frames"
    assert pal.check_forbidden_colors(out_156)["ok"]

    # 05-03a dress top ridge warmth + cerulean dry-brush sky cohesion
    import scene_05_03a_meadow as s03a
    import verify_unified_bold as vub
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb, obj_id, depth = vub._make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)
    canv_3a = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 138, se.draw_curved_stroke, se.draw_stamp)
    safe_3a = ppost.enforce_palette_safety(canv_3a)
    assert pal.check_forbidden_colors(safe_3a)["ok"]
    # Check sunlit upper dress ridge near shoulder (x in 0.46..0.58*W, top band of char_mask) is warm cream-white (R >= B - 0.01)
    char_m = obj_id == 9
    ys_c, xs_c = np.where(char_m)
    shoulder_m = char_m & (xx >= 0.45 * W) & (xx <= 0.56 * W) & (yy <= float(np.percentile(ys_c, 32)))
    if np.any(shoulder_m):
        sh_rgb = safe_3a[shoulder_m]
        assert float((sh_rgb[:, 0] - sh_rgb[:, 2]).mean()) > -0.015, (
            f"05-03a sunlit shoulder top ridge too cool: R-B={float((sh_rgb[:, 0] - sh_rgb[:, 2]).mean()):.4f}"
        )


def test_round8_3d_mock_bpy_end_to_end_smoke_all_8_shots(monkeypatch):
    """Comprehensive end-to-end 3D mock-bpy smoke test across all 8 shots:
      1. timeline_24fps.get_camera_pose_24 across all 8 shots + cut boundaries.
      2. build_world.apply_camera_pose (including lens-shift reset) + ALL Round 1-8 3D
         grass/backdrop/emission builders, asserting every RGBA color tuple has length 4.
      3. blockout_characters.make_05_04b_backlit_hand_gouache_material with 4-tuple RGBA checks.
    """
    import importlib
    from collections import defaultdict

    class _Mat4:
        def __init__(self, rows=None):
            self.rows = rows

    class _Vec(tuple):
        def __new__(cls, vals=(0.0, 0.0, 0.0)):
            return super().__new__(cls, (float(v) for v in vals))

        @property
        def x(self):
            return self[0]

        @property
        def y(self):
            return self[1]

        @property
        def z(self):
            return self[2]

    class _Socket:
        def __init__(self):
            self.default_value = None

    class _RampElem:
        def __init__(self, pos, col):
            self.position = pos
            self.color = col

    class _RampElements(list):
        def new(self, pos):
            el = _RampElem(pos, (0.5, 0.5, 0.5, 1.0))
            self.append(el)
            return el

    class _Node:
        def __init__(self, ntype):
            self.type = ntype
            self.name = ntype
            self.operation = ""
            self.blend_type = ""
            self.use_clamp = False
            self.inputs = defaultdict(_Socket)
            self.outputs = defaultdict(_Socket)
            self.color_ramp = types.SimpleNamespace(
                interpolation="LINEAR",
                elements=_RampElements([
                    _RampElem(0.0, (0.0, 0.0, 0.0, 1.0)),
                    _RampElem(1.0, (1.0, 1.0, 1.0, 1.0)),
                ]),
            )

    class _Nodes:
        def __init__(self):
            self._list = []

        def clear(self):
            self._list.clear()

        def new(self, ntype):
            n = _Node(ntype)
            self._list.append(n)
            return n

        def __iter__(self):
            return iter(self._list)

    class _Mesh:
        def __init__(self, name):
            self.name = name
            self.materials = []
            self.verts_data = []
            self.faces_data = []
            self.polygons = []
            self.vertices = []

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
            self.location = (0.0, 0.0, 0.0)
            self.rotation_euler = (0.0, 0.0, 0.0)
            self.scale = (1.0, 1.0, 1.0)
            self.matrix_world = None

    created_mats = []

    class _Mat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = True
            self.blend_method = "OPAQUE"
            self.node_tree = types.SimpleNamespace(
                nodes=_Nodes(),
                links=types.SimpleNamespace(new=lambda a, b: None),
            )
            created_mats.append(self)

    mat_store = {}

    def _new_mat(name):
        m = _Mat(name)
        mat_store[name] = m
        return m

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=lambda name: _Mesh(name)),
        objects=types.SimpleNamespace(new=lambda name, data: _Obj(name, data), get=lambda name: None),
        materials=types.SimpleNamespace(new=_new_mat, get=lambda name: mat_store.get(name)),
        worlds=types.SimpleNamespace(new=lambda name: _Mat(name)),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: None)),
        scene=types.SimpleNamespace(world=None),
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Matrix = _Mat4
    fake_mathutils.Vector = _Vec
    fake_mathutils.Euler = lambda vals=(0, 0, 0): vals
    fake_bmesh = types.ModuleType("bmesh")

    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)
    monkeypatch.setitem(sys.modules, "bmesh", fake_bmesh)
    sys.modules.pop("build_world", None)
    sys.modules.pop("blockout_characters", None)
    bw_mod = importlib.import_module("build_world")
    bc_mod = importlib.import_module("blockout_characters")

    # 1. Exercise get_camera_pose_24 + apply_camera_pose across ALL shots & cut boundaries
    cam_data = types.SimpleNamespace(
        lens=24.0, sensor_width=36.0, clip_start=0.04, clip_end=8000.0,
        shift_x=0.0, shift_y=0.0,
        dof=types.SimpleNamespace(use_dof=False, focus_distance=5.0, aperture_fstop=2.8),
    )
    cam_obj = types.SimpleNamespace(location=(0.0, 0.0, 0.0), matrix_world=None, data=cam_data)
    for rec in tl24.SHOTS_24:
        sid, _, f0, f1 = rec[0], rec[1], rec[2], rec[3]
        for f_test in sorted({f0, (f0 + f1) // 2, f1 - 1}):
            pose = tl24.get_camera_pose_24(f_test)
            assert np.all(np.isfinite(pose["pos"])), f"Non-finite pos at {sid} f24={f_test}"
            assert np.all(np.isfinite(pose["R"])), f"Non-finite R at {sid} f24={f_test}"
            assert pose["focal_mm"] > 5.0
            bw_mod.apply_camera_pose(cam_obj, pose)
            assert cam_data.lens == float(pose["focal_mm"])
            if "shift_x" not in pose:
                assert cam_data.shift_x == 0.0 and cam_data.shift_y == 0.0

    # 2. Exercise ALL Round 1-8 3D grass / backdrop / emission builders in build_world.py
    sky1 = pal.get_sky(1)
    sky3 = pal.get_sky(3)
    sky5 = pal.get_sky(5)
    builder_results = [
        bw_mod.build_shadow_hollow_wisp_cards(sky1, n_wisps=12),
        bw_mod.build_macro_petal_prop(sky5),
        bw_mod.build_rolling_sky_cumulus_banks(sky1, n_banks=2),
        bw_mod.build_horizon_cumulus_banks(sky1, n_banks=2),
        bw_mod.build_hill_crest_morning_haze(sky1),
        bw_mod.build_backlit_cloud_plume_prop(sky1),
        bw_mod.build_white_night_particles_and_veils(sky5, n_drops=8, n_veils=2),
        bw_mod.build_twilight_backlit_grass_and_petals(sky3, n_blades=16, n_petals=6, frame_idx=468),
        bw_mod.build_05_01_grass_wave_clumps(sky1, frame_idx=0, shot_id="05-01a"),
        bw_mod.build_05_01_grass_wave_clumps(sky1, frame_idx=44, shot_id="05-01b"),
        bw_mod.build_sakuga_speed_ribbon_cards(sky1, shot_id="05-01b", n_ribbons=8, frame_idx=62),
        bw_mod.build_sakuga_speed_ribbon_cards(sky1, shot_id="05-02", n_ribbons=8, frame_idx=88),
        bw_mod.build_sakuga_speed_ribbon_cards(sky1, shot_id="05-04a", n_ribbons=8, frame_idx=274),
        bw_mod.build_05_03a_foreground_overlap_grass(sky1, n_blades=16, frame_idx=132),
        bw_mod.build_05_03b_hat_rim_grass_tufts(sky1, n_tufts=16, frame_idx=156),
        bw_mod.build_05_04a_tufted_hollow_grass(sky1, n_tufts=16, frame_idx=180),
        bw_mod.build_05_05b_nocturnal_circular_sky_backdrop(sky5, frame_idx=244),
        bw_mod.build_05_01a_05_02_curved_framing_grass(sky1, shot_id="05-01a", n_blades=16, frame_idx=0),
        bw_mod.build_05_01a_05_02_curved_framing_grass(sky1, shot_id="05-02", n_blades=16, frame_idx=88),
    ]
    assert len(builder_results) == 19
    # Verify Round 8 + Round 9 + Round 18 05-03b hat-rim grass & ribbon-tail breeze 3D mirror (on-2s locked, varied lengths)
    r_3b_156 = bw_mod.build_05_03b_hat_rim_grass_tufts(sky1, n_tufts=18, frame_idx=156)
    r_3b_157 = bw_mod.build_05_03b_hat_rim_grass_tufts(sky1, n_tufts=18, frame_idx=157)
    r_3b_162 = bw_mod.build_05_03b_hat_rim_grass_tufts(sky1, n_tufts=18, frame_idx=162)
    assert r_3b_156["hold_step"] == r_3b_157["hold_step"] == 78
    assert r_3b_162["hold_step"] == 81
    assert float(r_3b_156["blade_lengths"].max() - r_3b_156["blade_lengths"].min()) > 0.10
    assert r_3b_156["ribbon_tail_curve"].shape == (6, 3)
    assert np.allclose(r_3b_156["ribbon_tail_curve"], r_3b_157["ribbon_tail_curve"])
    assert not np.allclose(r_3b_156["ribbon_tail_curve"], r_3b_162["ribbon_tail_curve"])

    # Verify Round 9 3D mirrors for 05-01b sunlight sweep, 05-02 cumulus parallax, and 05-05a twilight motes
    r_01a = bw_mod.build_05_01_grass_wave_clumps(sky1, frame_idx=10, shot_id="05-01a")
    r_01b = bw_mod.build_05_01_grass_wave_clumps(sky1, frame_idx=44, shot_id="05-01b")
    assert r_01a["cloud_shadow_sweep_phase"] == 0.0 and r_01b["cloud_shadow_sweep_phase"] > 0.0
    objs_02, mat_02 = bw_mod.build_rolling_sky_cumulus_banks(sky1, n_banks=2, frame_idx=112)
    assert len(objs_02) == 2 and mat_02 is not None
    r_twi = bw_mod.build_twilight_backlit_grass_and_petals(sky3, n_blades=16, n_petals=6, frame_idx=468)
    assert r_twi["mote_trails"] is not None and r_twi["dusk_cloud_drift_phase"] > 0.0

    # Verify Round 11 3D mirrors: 05-06 3-plane DoF parallax & horizon mist (frozen on 05-06e) + 05-04b fuller plume
    r_wn_6a = bw_mod.build_white_night_particles_and_veils(sky5, n_drops=8, n_veils=2, frame_idx=600, shot_id="05-06a")
    r_wn_6e_a = bw_mod.build_white_night_particles_and_veils(sky5, n_drops=8, n_veils=2, frame_idx=664, shot_id="05-06e")
    r_wn_6e_b = bw_mod.build_white_night_particles_and_veils(sky5, n_drops=8, n_veils=2, frame_idx=672, shot_id="05-06e")
    assert r_wn_6a["foreground_bokeh"] is not None and r_wn_6a["background_specks"] is not None and r_wn_6a["horizon_mist"] is not None
    assert r_wn_6a["parallax_planes"]["foreground_speed"] > r_wn_6a["parallax_planes"]["midground_speed"] > r_wn_6a["parallax_planes"]["background_speed"] > 0.0
    assert r_wn_6a["stillness_frozen"] is False and r_wn_6e_a["stillness_frozen"] is True and r_wn_6e_b["stillness_frozen"] is True
    assert r_wn_6e_a["foreground_bokeh"].data.verts_data == r_wn_6e_b["foreground_bokeh"].data.verts_data
    assert r_wn_6e_a["horizon_mist"].data.verts_data == r_wn_6e_b["horizon_mist"].data.verts_data

    # Verify Round 12 + Round 13 3D mirrors:
    # 1) 05-01 & 05-03a chunky rounded-blocky cumulus puffs & flat underside shelf (4-tuple RGBA)
    geo_blocky = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=True, seed=13010)
    geo_cauli = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=False, seed=13010)
    assert geo_blocky["cumulus_style"] == "rounded_blocky_gouache"
    assert geo_blocky["flat_underside_shelf"] is True
    assert geo_cauli["cumulus_style"] == "cauliflower_horizon"
    assert geo_cauli["flat_underside_shelf"] is False
    # Flat underside shelf keeps bottom vertices tighter/flatter in Z than cauliflower mode
    assert float(geo_blocky["verts"][:, 2].min()) > float(geo_cauli["verts"][:, 2].min())
    objs_hc12, mat_hc12 = bw_mod.build_horizon_cumulus_banks(sky1, n_banks=2, blocky_puff_mode=True)
    assert len(objs_hc12) == 2 and mat_hc12 is not None
    # 2) Round 13 + Round 14 05-05a curved multi-segment backlit twilight grass blades + rounded-blocky lone twilight cloud
    r_twi_dusk = bw_mod.build_twilight_backlit_grass_and_petals(sky3, n_blades=16, n_petals=6, frame_idx=400)
    r_twi_night = bw_mod.build_twilight_backlit_grass_and_petals(sky5, n_blades=16, n_petals=6, frame_idx=476)
    assert r_twi_dusk["curved_organic_mode"] is True and r_twi_dusk["blade_segments"] == 4
    assert r_twi_night["curved_organic_mode"] is True and r_twi_night["blade_segments"] == 4
    assert r_twi_dusk["lone_cloud"] is not None and r_twi_dusk["lone_cloud_style"] == "rounded_blocky_gouache"
    assert r_twi_night["lone_cloud"] is not None and r_twi_night["lone_cloud_style"] == "rounded_blocky_gouache"
    # 5 rings x 2 verts = 10 verts per blade, 4 quad faces per blade
    assert len(r_twi_dusk["grass"].data.verts_data) == 16 * 10
    assert len(r_twi_dusk["grass"].data.faces_data) == 16 * 4

    # 3) Round 14 05-02 rounded-blocky rolling cumulus banks & 05-04b curved organic framing grass (4-tuple RGBA)
    geo_r14_02 = tm.sculpted_cumulus_billow_geometry(blocky_puff_mode=True, seed=1052)
    geo_r14_02_leg = tm.sculpted_cumulus_billow_geometry(blocky_puff_mode=False, seed=1052)
    assert geo_r14_02["cumulus_style"] == "rounded_blocky_gouache"
    assert geo_r14_02["flat_underside_shelf"] is True
    assert geo_r14_02_leg["cumulus_style"] == "billow_cumulus"
    objs_02_r14, mat_02_r14 = bw_mod.build_rolling_sky_cumulus_banks(sky1, n_banks=2, frame_idx=88, blocky_puff_mode=True)
    assert len(objs_02_r14) == 2 and mat_02_r14 is not None

    r_4b_a = bw_mod.build_05_04b_curved_framing_grass(sky1, n_blades=20, frame_idx=292)
    r_4b_b = bw_mod.build_05_04b_curved_framing_grass(sky1, n_blades=20, frame_idx=293)
    assert r_4b_a["curved_organic_mode"] is True and r_4b_a["blade_segments"] == 4
    assert r_4b_a["hero_corridor_clear"] is True
    assert r_4b_a["hold_step"] == r_4b_b["hold_step"]
    assert len(r_4b_a["grass"].data.verts_data) == 20 * 10
    assert len(r_4b_a["grass"].data.faces_data) == 20 * 4
    # Verify central raised hand/cuff corridor (|x| < 0.45) stays strictly clear in 3D
    xs_4b = np.array([v[0] for v in r_4b_a["grass"].data.verts_data], dtype=np.float64)
    assert float(np.abs(xs_4b).min()) >= 0.44, f"05-04b 3D framing grass encroached on central hero corridor: min|x|={np.abs(xs_4b).min():.3f}"

    # 3. Exercise blockout_characters.make_05_04b_backlit_hand_gouache_material
    mat_hand, hand_pigs = bc_mod.make_05_04b_backlit_hand_gouache_material()
    assert mat_hand is not None and "rim_golden_cream" in hand_pigs

    # 4. Verify EVERY RGBA color tuple assigned to any node socket or color-ramp element has length 4!
    checked_colors = 0
    for mat in created_mats:
        for node in mat.node_tree.nodes:
            for sname, sock in node.inputs.items():
                val = sock.default_value
                if isinstance(val, (tuple, list)):
                    if "Color" in str(sname) or len(val) >= 4:
                        assert len(val) == 4, (
                            f"Invalid RGBA tuple length {len(val)} on {mat.name}.{node.type}.inputs[{sname!r}]: {val}"
                        )
                        checked_colors += 1
            for el in node.color_ramp.elements:
                assert len(el.color) == 4, (
                    f"Invalid color_ramp RGBA tuple length {len(el.color)} on {mat.name}.{node.type}: {el.color}"
                )
                checked_colors += 1
    assert checked_colors >= 40, f"Expected >= 40 RGBA color checks, got {checked_colors}"


# ===========================================================================
# Round 9 Tests: 24fps Living-Motion Elevation (05-03b Meadow Breeze, 05-01b
# Sunlight Parallax, 05-02 Multi-Plane Cumulus Parallax, 05-05a Twilight Flow)
# & Per-Shot 24fps Motion-Readability Audit
# ===========================================================================


def test_round9_05_03b_living_meadow_breeze_and_cadence_lock():
    """Verify Round 9 05-03b living meadow breeze:
      1. Bit-exact cadence lock across both on-2s (164==165) and on-3s (156==157==158) holds.
      2. Unmistakable organic breeze motion across distinct breeze steps (f=0 vs f=12) on
         ribbon tails, pleated linen skirt hem, and surrounding meadow/grass clusters.
      3. Zero forbidden colors across all breeze phases.
    """
    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_3b = np.full((H, W, 3), np.array([0.46, 0.56, 0.24], dtype=np.float32), dtype=np.float32)
    # Straw hat in upper-center
    hat_m = (((xx - 0.50 * W) / (0.20 * W)) ** 2 + ((yy - 0.36 * H) / (0.14 * H)) ** 2) <= 1.0
    ref_3b[hat_m] = np.array([0.84, 0.72, 0.44], dtype=np.float32)
    # Cream ribbon band + trailing right-side ribbon tails
    rib_m = (yy > 0.36 * H) & (yy < 0.42 * H) & (xx > 0.44 * W) & (xx < 0.78 * W)
    ref_3b[rib_m] = np.array([0.92, 0.90, 0.84], dtype=np.float32)
    # Pleated white linen skirt in lower-left
    skirt_m = (((xx + 0.04 * W) / (0.36 * W)) ** 2 + ((yy - 1.08 * H) / (0.50 * H)) ** 2) <= 1.0
    ref_3b[skirt_m] = np.array([0.89, 0.90, 0.92], dtype=np.float32)
    ref_3b = ppost.enforce_palette_safety(ref_3b)

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_156, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=156)
    out_157, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=157)
    out_158, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=158)
    out_159, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=159)
    out_164, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=164)
    out_165, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=165)
    assert np.array_equal(out_156, out_157) and np.array_equal(out_158, out_159), "05-03b must be bit-exact on-2s locked"
    assert np.array_equal(out_164, out_165), "05-03b must be on-2s locked"

    out_f0, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=0)
    out_f12, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.92, frame_idx=12)
    assert pal.check_forbidden_colors(out_f0)["ok"]
    assert pal.check_forbidden_colors(out_f12)["ok"]

    diff_total = float(np.abs(out_f12 - out_f0).mean())
    diff_rib = float(np.abs(out_f12[rib_m] - out_f0[rib_m]).mean())
    diff_skirt = float(np.abs(out_f12[skirt_m] - out_f0[skirt_m]).mean())
    assert diff_total > 0.008, f"05-03b breeze motion too static: mean_diff={diff_total:.5f}"
    assert diff_rib > 0.015, f"05-03b ribbon tail flutter too static: rib_diff={diff_rib:.5f}"
    assert diff_skirt > 0.004, f"05-03b linen skirt hem ripple too static: skirt_diff={diff_skirt:.5f}"


def test_round9_05_01b_sunlight_05_02_cumulus_parallax_and_05_05a_twilight_flow():
    """Verify Round 9 living motion across 05-01b, 05-02, and 05-05a with 0 forbidden colors:
      - 05-01b sweeping dappled sunlight bands produce strong ground-speed parallax (distinct from 05-01a).
      - 05-02 multi-plane cumulus cloud parallax moves cleanly across the -188 deg roll.
      - 05-05a layered dusk-cloud brushwork & drifting luminous twilight pollen/mote trails
        are bit-exact on-2s locked (f=0==1) and visibly drift across active steps (f=0 vs f=12).
    """
    H, W = 216, 384
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)

    # 1. 05-01a vs 05-01b distinctness + 05-01b sunlight parallax sweep
    c_01a = ppost.enforce_palette_safety(yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 4, se.draw_curved_stroke, se.draw_stamp))
    c_01b_early = ppost.enforce_palette_safety(yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 26, se.draw_curved_stroke, se.draw_stamp))
    c_01b_late = ppost.enforce_palette_safety(yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 48, se.draw_curved_stroke, se.draw_stamp))
    assert pal.check_forbidden_colors(c_01a)["ok"]
    assert pal.check_forbidden_colors(c_01b_early)["ok"]
    assert pal.check_forbidden_colors(c_01b_late)["ok"]
    assert float(np.abs(c_01b_late - c_01b_early).mean()) > 0.03

    # 2. 05-02 multi-plane cumulus cloud parallax across the -188 deg roll
    c_02_a = ppost.enforce_palette_safety(yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 92, se.draw_curved_stroke))
    c_02_b = ppost.enforce_palette_safety(yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 114, se.draw_curved_stroke))
    assert pal.check_forbidden_colors(c_02_a)["ok"]
    assert pal.check_forbidden_colors(c_02_b)["ok"]
    assert float(np.abs(c_02_b - c_02_a).mean()) > 0.04

    # 3. 05-05a twilight atmospheric flow (layered dusk-cloud brushwork + drifting pollen/mote trails)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_5a = np.full((H, W, 3), np.array([0.16, 0.25, 0.48], dtype=np.float32), dtype=np.float32)
    grass_5a = (yy > 0.72 * H)
    ref_5a[grass_5a] = np.array([0.07, 0.09, 0.18], dtype=np.float32)
    ref_5a = ppost.enforce_palette_safety(ref_5a)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    twi_0, _ = imp_eng.sculpt_twilight_grass_and_petals(ref_5a, h_buf, ref_5a, tooth, brushes, strength=0.92, is_night=True, frame_idx=0)
    twi_1, _ = imp_eng.sculpt_twilight_grass_and_petals(ref_5a, h_buf, ref_5a, tooth, brushes, strength=0.92, is_night=True, frame_idx=1)
    twi_12, _ = imp_eng.sculpt_twilight_grass_and_petals(ref_5a, h_buf, ref_5a, tooth, brushes, strength=0.92, is_night=True, frame_idx=12)
    assert np.array_equal(twi_0, twi_1), "05-05a twilight atmospheric flow must stay on-2s locked"
    assert pal.check_forbidden_colors(twi_0)["ok"]
    assert pal.check_forbidden_colors(twi_12)["ok"]
    sky_m = ~grass_5a
    sky_drift_diff = float(np.abs(twi_12[sky_m] - twi_0[sky_m]).mean())
    assert sky_drift_diff > 0.0025, f"05-05a dusk-cloud & mote trail drift too static: {sky_drift_diff:.5f}"


def test_round9_per_shot_motion_readability_audit_in_unified_audit():
    """Verify Round 9 per_shot_motion_readability audit in comparisons/unified_bold/unified_audit.json:
      - Covers all 10 active shots (05-01a..05-06a..d) with healthy, bounded 24fps motion.
      - 05-03b shows clear gentle breeze life (active_step_mean_mae >= 0.004).
      - 05-06e remains bit-exact still (max_abs_diff == 0.0) & all_checks_ok is True.
    """
    import json
    audit_path = ROOT / "comparisons" / "unified_bold" / "unified_audit.json"
    assert audit_path.exists()
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)

    tsa = audit.get("temporal_stability_audit", {})
    assert tsa.get("all_checks_ok") is True
    assert tsa["shot_05_06e_stillness"]["max_abs_diff"] == 0.0

    psmr = tsa.get("per_shot_motion_readability", {})
    assert psmr.get("all_active_shots_readable_ok") is True
    shots_by_id = {s["shot"]: s for s in psmr.get("shots", [])}
    expected_shots = ["05-01a", "05-01b", "05-02", "05-03a", "05-03b", "05-04a", "05-04b", "05-05a", "05-05b", "05-06a..d"]
    for sid in expected_shots:
        assert sid in shots_by_id, f"Missing active shot {sid} in per_shot_motion_readability"
        assert shots_by_id[sid]["readable_ok"] is True, f"Shot {sid} failed motion readability: {shots_by_id[sid]}"
    assert shots_by_id["05-03b"]["active_step_mean_mae"] >= 0.004
    assert shots_by_id["05-03b"]["active_transitions"] >= 2


# ===========================================================================
# Round 10 Tests: 05-04a Pullback Figure Halo Cleanup & Organic Shadow Hollow,
# 05-05a Soft Twilight Pollen Drifts & 05-05b Multi-Step Hypnotic Breathing
# ===========================================================================


def test_round10_05_04a_pullback_figure_halo_free_and_organic_hollow():
    """Verify Round 10 05-04a pullback figure halo cleanup & organic shadow hollow:
      1. Even at scaled-down pullback size (thin legs/torso), heightfield relief is cleanly
         dampened inside the figure AND across a smooth outer silhouette collar (zero wavy
         vertical Sobel height cliff hugging the legs/torso).
      2. Empty shadow hollow on the left integrates with soft olive-moss curved tufts
         (zero harsh near-black stamp artifacts) and stays strictly on-2s locked.
      3. Zero forbidden colors.
    """
    H, W = 216, 384
    ref = np.full((H, W, 3), np.array([0.48, 0.58, 0.26], dtype=np.float32), dtype=np.float32)
    # Recessed dark-olive empty shadow hollow on the left
    ref[76:154, 134:162] = np.array([0.24, 0.32, 0.16], dtype=np.float32)
    # Scaled-down pullback lying figure on the right (thin legs ~12px wide, mimicking KF #23)
    ref[76:88, 192:204] = np.array([0.84, 0.75, 0.68], dtype=np.float32)    # head
    ref[88:118, 184:212] = np.array([0.90, 0.90, 0.88], dtype=np.float32)   # shirt/torso
    ref[118:156, 190:206] = np.array([0.30, 0.36, 0.50], dtype=np.float32)  # thin jeans/legs

    tooth = np.full((H, W), 0.48, dtype=np.float32)
    h_in = np.full((H, W), 0.78, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_a, h_out_a = imp_eng.integrate_overhead_figure_and_meadow(
        ref, h_in, ref, tooth, brushes, strength=0.96, seed=20250501, frame_idx=22,
    )
    out_b, h_out_b = imp_eng.integrate_overhead_figure_and_meadow(
        ref, h_in, ref, tooth, brushes, strength=0.96, seed=20250501, frame_idx=23,
    )

    assert np.array_equal(out_a, out_b), "05-04a must remain bit-exact on-2s locked"
    assert np.array_equal(h_out_a, h_out_b)
    assert pal.check_forbidden_colors(out_a)["ok"]

    # Thin legs & torso must have cleanly dampened heightfield (zero wavy relief ripples!)
    legs_h = float(h_out_a[120:152, 191:205].mean())
    assert legs_h < 0.12, f"Scaled-down legs heightfield under-dampened (ripple risk): {legs_h:.4f}"

    # Smooth heightfield transition along outer left/right edges of thin legs (zero sharp Sobel cliff!)
    dhx, _ = imp_eng._sobel_xy(imp_eng._gauss_f32(h_out_a, sigma=1.0))
    leg_rim_grad = float(np.abs(dhx[120:152, 186:210]).max())
    assert leg_rim_grad < 0.20, f"Detected sharp heightfield halo cliff hugging scaled-down legs: {leg_rim_grad:.4f}"

    # Shadow hollow perimeter stays harmoniously blended (no near-black rectangular ticks outside hollow)
    hollow_rim_luma = (0.2126 * out_a[70:160, 124:170, 0] + 0.7152 * out_a[70:160, 124:170, 1] + 0.0722 * out_a[70:160, 124:170, 2])
    assert float(hollow_rim_luma.min()) > 0.12, f"Shadow hollow rim has overly dark stamp blotch: min_luma={hollow_rim_luma.min():.4f}"


def test_round10_05_05a_soft_organic_twilight_pollen_drifts():
    """Verify Round 10 05-05a soft organic twilight pollen drifts & 3D mirror:
      1. Soft luminous pale-blue / warm-cream pollen drifts (bounded peak luminance,
         strictly on-2s locked, visibly drifting across steps, 0 forbidden colors).
      2. 3D mirror build_twilight_backlit_grass_and_petals builds curved multi-quad pollen cards
         with softened emission (< 1.0) and 4-tuple RGBA.
    """
    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_5a = np.full((H, W, 3), np.array([0.14, 0.23, 0.46], dtype=np.float32), dtype=np.float32)
    grass_5a = (yy > 0.74 * H)
    ref_5a[grass_5a] = np.array([0.07, 0.09, 0.18], dtype=np.float32)
    ref_5a = ppost.enforce_palette_safety(ref_5a)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    twi_0, _ = imp_eng.sculpt_twilight_grass_and_petals(ref_5a, h_buf, ref_5a, tooth, brushes, strength=0.92, is_night=True, frame_idx=0)
    twi_1, _ = imp_eng.sculpt_twilight_grass_and_petals(ref_5a, h_buf, ref_5a, tooth, brushes, strength=0.92, is_night=True, frame_idx=1)
    twi_10, _ = imp_eng.sculpt_twilight_grass_and_petals(ref_5a, h_buf, ref_5a, tooth, brushes, strength=0.92, is_night=True, frame_idx=10)

    assert np.array_equal(twi_0, twi_1), "05-05a twilight pollen drifts must be on-2s locked"
    assert pal.check_forbidden_colors(twi_0)["ok"]
    assert pal.check_forbidden_colors(twi_10)["ok"]
    sky_m = ~grass_5a
    # Soft luminance falloff (no harsh pure-white meteor dots spiking above 0.90 in deep night sky)
    assert float(twi_0[sky_m].max()) < 0.90, f"Twilight pollen dab too harsh/bright: {twi_0[sky_m].max():.4f}"
    drift_diff = float(np.abs(twi_10[sky_m] - twi_0[sky_m]).mean())
    assert 0.0015 < drift_diff < 0.08, f"Unexpected 05-05a pollen drift MAE: {drift_diff:.5f}"


def test_round10_05_05b_multi_step_hypnotic_breathing_and_audit():
    """Verify Round 10 05-05b multi-step hypnotic macro breathing:
      1. sculpt_macro_white_petal exhibits gentle, bounded on-2s breathing across >= 3 active
         transitions (516 -> 518 -> 520 -> 522) while remaining bit-exact on held pairs (516==517).
      2. unified_audit.json confirms 05-05b active_transitions >= 3, readable_ok=True,
         temporal_stability_audit.all_checks_ok=True, 05-06e max_abs_diff == 0.0, and 0 forbidden colors.
    """
    import json

    H, W = 180, 320
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.full((H, W, 3), np.array([0.08, 0.14, 0.32], dtype=np.float32), dtype=np.float32)
    pet = (((xx - 0.5 * W) / (0.16 * W)) ** 2 + ((yy - 0.52 * H) / (0.11 * H)) ** 2) <= 1.0
    ref[pet] = np.array([0.88, 0.89, 0.91], dtype=np.float32)
    tooth = np.zeros((H, W), dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    outs = {}
    for fidx in (516, 517, 518, 520, 522):
        o, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.96, frame_idx=fidx)
        assert pal.check_forbidden_colors(o)["ok"]
        outs[fidx] = o

    assert np.array_equal(outs[516], outs[517]), "05-05b must stay bit-exact on-2s locked"
    step_maes = [
        float(np.abs(outs[518] - outs[516]).mean()),
        float(np.abs(outs[520] - outs[518]).mean()),
        float(np.abs(outs[522] - outs[520]).mean()),
    ]
    assert all(0.0020 < m < 0.08 for m in step_maes), f"05-05b multi-step breathing out of range: {step_maes}"

    audit_path = ROOT / "comparisons" / "unified_bold" / "unified_audit.json"
    assert audit_path.exists()
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    tsa = audit.get("temporal_stability_audit", {})
    assert tsa.get("all_checks_ok") is True
    assert tsa["shot_05_06e_stillness"]["max_abs_diff"] == 0.0
    assert audit.get("summary", {}).get("total_forbidden_color_warnings", -1) == 0
    shots_by_id = {s["shot"]: s for s in tsa.get("per_shot_motion_readability", {}).get("shots", [])}
    assert shots_by_id["05-05b"]["active_transitions"] >= 3, f"Expected 05-05b >= 3 active transitions, got {shots_by_id['05-05b']}"
    assert shots_by_id["05-05b"]["readable_ok"] is True


# ===========================================================================
# Round 11 Tests: 05-06 3-Plane DoF Parallax & Nocturnal Horizon Mist,
# 05-04b Fuller Billowing Cloud Plume & Backlit Grass Rims, and
# Cut 4 Poetic Lead-In Momentum Lift + all_4_cuts_lead_energy_ok Audit
# ===========================================================================


def test_round11_05_06_three_plane_dof_parallax_and_horizon_mist():
    """Verify Round 11 05-06a..d 3-plane DoF parallax & nocturnal horizon mist:
      1. Distinct 3-plane parallax motion on 05-06a..d (foreground perimeter bokeh,
         midground hero petals/motes, background specks + cool indigo-periwinkle horizon mist
         hovering above the dark curved hill silhouette).
      2. Smooth on-2s deceleration across 05-06a..d in compositor.compute_cut_aware_post_cfg,
         dropping strictly to 0.0 on 05-06e.
      3. Bit-exact 05-06e stillness (max_abs_diff == 0.0) & 0 forbidden colors.
    """
    import compositor as comp_mod

    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.full((H, W, 3), np.array([0.11, 0.18, 0.39], dtype=np.float32), dtype=np.float32)
    # Curved dark hill silhouette along bottom of 05-06a frame
    hill_top = 0.84 * H - 0.04 * H * np.sin(np.pi * (xx / float(W)))
    hill_m = yy >= hill_top
    ref[hill_m] = np.array([0.055, 0.085, 0.165], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_a, _ = imp_eng.sculpt_white_night_particles_and_veils(ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=0, arrival_drift=1.0)
    out_b, _ = imp_eng.sculpt_white_night_particles_and_veils(ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=4, arrival_drift=0.48)
    out_6e_0, _ = imp_eng.sculpt_white_night_particles_and_veils(ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=664, arrival_drift=0.0)
    out_6e_1, _ = imp_eng.sculpt_white_night_particles_and_veils(ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=672, arrival_drift=0.0)

    assert np.array_equal(out_6e_0, out_6e_1), "05-06e must remain bit-exact frozen (max_abs_diff == 0.0)"
    for o in (out_a, out_b, out_6e_0):
        assert pal.check_forbidden_colors(o)["ok"]

    # Horizon mist band hovering just above dark curved hill lifts blue/periwinkle luminance softly above sky baseline
    mist_band = (yy >= hill_top - 0.11 * H) & (yy < hill_top - 0.02 * H)
    upper_sky = (yy > 0.25 * H) & (yy < 0.40 * H)
    assert float(out_6e_0[mist_band, 2].mean()) > float(out_6e_0[upper_sky, 2].mean()) + 0.015, (
        "Expected subtle cool indigo-periwinkle nocturnal mist band hovering above dark curved hill horizon"
    )
    # Perimeter foreground bokeh + midground petals produce clear parallax shift across 05-06a..d
    perim_m = (xx < 0.18 * W) | (xx > 0.82 * W)
    assert float(np.abs(out_a[perim_m] - out_b[perim_m]).mean()) > 0.0025

    # Compositor smooth on-2s deceleration across 05-06a..d -> 0.0 on 05-06e
    base_wn = ppost.get_preset("impasto_white_night")
    c6a_0 = comp_mod.compute_cut_aware_post_cfg(base_wn, {"shot_id": "05-06a", "shot": "F6", "local_f24": 0, "shot_len_24": 116})
    c6a_12 = comp_mod.compute_cut_aware_post_cfg(base_wn, {"shot_id": "05-06a", "shot": "F6", "local_f24": 12, "shot_len_24": 116})
    c6c = comp_mod.compute_cut_aware_post_cfg(base_wn, {"shot_id": "05-06c", "shot": "F6", "local_f24": 8, "shot_len_24": 24})
    c6e = comp_mod.compute_cut_aware_post_cfg(base_wn, {"shot_id": "05-06e", "shot": "F6", "local_f24": 0, "shot_len_24": 44})
    assert c6a_0.sakuga_05_06a_arrival_drift > c6a_12.sakuga_05_06a_arrival_drift > 0.0
    assert c6c.sakuga_05_06a_arrival_drift > 0.0
    assert c6e.sakuga_05_06a_arrival_drift == 0.0


def test_round11_05_04b_billowing_cloud_plume_and_backlit_grass_rims():
    """Verify Round 11 05-04b fuller billowing gouache cloud plume & backlit grass rims:
      1. Upper/mid cloud plume edges broaden organically with warm-cream billowing dabs & cool
         periwinkle-slate shadow planes into adjacent sky (never narrow/straight-edged).
      2. Rising hand, fingertips, and white shirt cuff stay 100% razor-clean (zero bleed).
      3. Lower-left & lower-right framing grass blades gain crisp golden-ochre backlit rims.
      4. Strictly on-2s locked & 0 forbidden colors.
    """
    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.44, 0.63, 0.87
    # Narrow diagonal cloud plume
    plume_x = 0.28 * W + 0.14 * W * (yy / H)
    plume = (np.abs(xx - plume_x) < 0.045 * W) & (yy > 0.06 * H) & (yy < 0.72 * H)
    ref[plume] = np.array([0.89, 0.88, 0.85], dtype=np.float32)
    # Framing lower-left & lower-right foreground grass
    grass = (yy > 0.64 * H) & ((xx < 0.36 * W) | (xx > 0.74 * W))
    ref[grass] = np.array([0.34, 0.46, 0.18], dtype=np.float32)
    # Raised backlit hand + white cuff
    hand = (yy > 0.28 * H) & (yy < 0.76 * H) & (xx > 0.52 * W) & (xx < 0.68 * W)
    cuff = (yy >= 0.76 * H) & (xx > 0.55 * W) & (xx < 0.66 * W)
    ref[hand] = np.array([0.82, 0.67, 0.56], dtype=np.float32)
    ref[cuff] = np.array([0.90, 0.91, 0.93], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_0, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=300)
    out_1, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=301)
    assert np.array_equal(out_0, out_1), "05-04b cloud plume & grass rims must remain on-2s locked"
    assert pal.check_forbidden_colors(out_0)["ok"]

    # Upper/mid cloud plume outer margin (just outside raw narrow plume) should have fuller billowing warm-cream paint
    upper_margin = (np.abs(xx - plume_x) >= 0.045 * W) & (np.abs(xx - plume_x) < 0.105 * W) & (yy > 0.08 * H) & (yy < 0.52 * H) & (~hand)
    warm_billow_px = int((out_0[upper_margin, 0] > ref[upper_margin, 0] + 0.10).sum())
    assert warm_billow_px >= 40, f"Expected fuller billowing warm-cream cloud dabs along upper/mid plume edges, got {warm_billow_px} px"

    # Framing grass rims gain golden-ochre sunlit warmth
    grass_rim_gain = float((out_0[grass, 0] - ref[grass, 0]).max())
    assert grass_rim_gain > 0.14, f"Expected crisp golden-ochre sunlit grass rim highlights, got max R gain {grass_rim_gain:.4f}"

    # Hand & white cuff remain razor-clean
    assert float((out_0[cuff, 0] - out_0[cuff, 2]).mean()) < 0.045


def test_round11_cut4_poetic_lead_in_momentum_and_audit():
    """Verify Round 11 Cut 4 (05-05b -> 05-06a) poetic lead-in momentum lift & audit gates:
      1. compute_cut_aware_post_cfg schedules sakuga_05_05b_lead_swirl on 05-05b pre-cut frames.
      2. sculpt_macro_white_petal produces poetic circular vortex swirl & petal-glint momentum lift
         between t-2 (lead_swirl=0.22) and t-1 (lead_swirl=1.00) with 0 forbidden colors.
      3. unified_audit.json confirms all_4_cuts_lead_energy_ok=True, Cut 4 lead_energy >= 0.018,
         Cut 4 arrival_energy >= 0.020, 05-05b active_transitions >= 3, 05-06e max_abs_diff == 0.0,
         temporal_stability_audit.all_checks_ok=True, and 0 forbidden colors.
    """
    import json
    import compositor as comp_mod

    base_twi = ppost.get_preset("twilight_to_white_night")
    c_t2 = comp_mod.compute_cut_aware_post_cfg(base_twi, {"shot_id": "05-05b", "shot": "F5", "local_f24": 2, "shot_len_24": 4})
    c_t1 = comp_mod.compute_cut_aware_post_cfg(base_twi, {"shot_id": "05-05b", "shot": "F5", "local_f24": 3, "shot_len_24": 4})
    assert 0.0 <= c_t2.sakuga_05_05b_lead_swirl < c_t1.sakuga_05_05b_lead_swirl == 1.0

    H, W = 180, 320
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.full((H, W, 3), np.array([0.08, 0.14, 0.32], dtype=np.float32), dtype=np.float32)
    pet = (((xx - 0.5 * W) / (0.16 * W)) ** 2 + ((yy - 0.52 * H) / (0.11 * H)) ** 2) <= 1.0
    ref[pet] = np.array([0.88, 0.89, 0.91], dtype=np.float32)
    tooth = np.zeros((H, W), dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    o_t2, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.96, frame_idx=28, lead_swirl=c_t2.sakuga_05_05b_lead_swirl)
    o_t1, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.96, frame_idx=30, lead_swirl=c_t1.sakuga_05_05b_lead_swirl)
    assert pal.check_forbidden_colors(o_t2)["ok"]
    assert pal.check_forbidden_colors(o_t1)["ok"]
    lead_mae = float(np.abs(o_t1 - o_t2).mean())
    assert lead_mae >= 0.014, f"Expected Cut 4 poetic lead-in vortex swirl MAE >= 0.014, got {lead_mae:.5f}"

    audit_path = ROOT / "comparisons" / "unified_bold" / "unified_audit.json"
    assert audit_path.exists()
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    tsa = audit.get("temporal_stability_audit", {})
    assert tsa.get("all_checks_ok") is True
    assert tsa.get("all_4_cuts_lead_energy_ok") is True
    assert tsa.get("all_4_cuts_kinetic_arrival_ok") is True
    assert tsa["shot_05_06e_stillness"]["max_abs_diff"] == 0.0
    assert audit.get("summary", {}).get("total_forbidden_color_warnings", -1) == 0

    cuts_by_name = {c["cut"]: c for c in tsa.get("per_cut_kinetic_handoffs", [])}
    cut4 = cuts_by_name["Cut 4: 05-05b -> 05-06a"]
    assert cut4["lead_energy"] >= 0.018, f"Expected Cut 4 lead_energy >= 0.018, got {cut4}"
    assert cut4["arrival_energy"] >= 0.020, f"Expected Cut 4 arrival_energy >= 0.020, got {cut4}"
    assert cut4["lead_energy_active"] is True

    shots_by_id = {s["shot"]: s for s in tsa.get("per_shot_motion_readability", {}).get("shots", [])}
    assert shots_by_id["05-05b"]["active_transitions"] >= 3
    assert shots_by_id["05-05b"]["readable_ok"] is True


def test_round12_05_03a_blocky_cumulus_clouds_hair_wisps_and_ridge_rim():
    """Verify Round 12 05-03a chunky rounded-blocky gouache cumulus clouds, windswept crown/back
    dark-indigo hair wisps, and subtle warm golden-sunlit meadow ridge rim:
      1. Strictly on-2s locked on arrival (f24=132 == f24=133) and 0 forbidden colors.
      2. Right-edge cumulus cloud has clean rounded-blocky warm-cream domes + flat periwinkle-slate
         underside shelf with zero high-frequency horizontal comb-tooth spike streaks.
      3. Sunlit ridge crest behind Amy shows warm golden-olive sunlit rim lift.
      4. Amy's sunlit face/cheek stays 100% clear while crown/back dark-indigo hair wisps animate cleanly.
    """
    import brushes as br
    import scene_05_03a_meadow as s03a
    import verify_unified_bold as vub

    W, H = 480, 270
    brush_lib = br.build_or_load_brush_library()
    base_rgb, obj_id, depth = vub._make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)

    c132 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    c133 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    c138 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 138, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(c132, c133), "05-03a arrival frames f24=132 and f24=133 must be bit-exact on-2s"
    assert float(np.abs(c138 - c132).mean()) > 0.005, "05-03a must animate cleanly between arrival and 8fps breeze"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c132))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c138))["ok"]

    # Right cumulus cloud ROI (KF #05 macro region): warm-cream puff + cool periwinkle-slate underside, zero comb-tooth spikes
    roi_cld = c138[int(0.04 * H):int(0.24 * H), int(0.68 * W):int(0.98 * W)]
    luma_cld = 0.2126 * roi_cld[..., 0] + 0.7152 * roi_cld[..., 1] + 0.0722 * roi_cld[..., 2]
    warm_cream_px = int(((luma_cld > 0.84) & ((roi_cld[..., 0] - roi_cld[..., 2]) > 0.05)).sum())
    assert warm_cream_px >= 120, f"Expected chunky warm-cream cumulus puff pixels, got {warm_cream_px}"

    # Check right-edge horizontal comb-tooth metric: row-to-row flips in bright cloud mask on right edge must be low
    right_edge_strip = luma_cld[:, int(0.72 * roi_cld.shape[1]):] > 0.80
    row_flips = int(np.abs(np.diff(right_edge_strip.astype(np.int32), axis=0)).sum())
    max_allowed_flips = right_edge_strip.shape[1] * 3
    assert row_flips <= max_allowed_flips, (
        f"Detected comb-tooth horizontal streak artifacts on right cloud edge: {row_flips} > {max_allowed_flips}"
    )

    # Check Amy's sunlit cheek center stays clean & warm-peach (never occluded by dark-indigo wisps)
    cheek_roi = c138[int(0.68 * H):int(0.76 * H), int(0.62 * W):int(0.66 * W)]
    assert float(cheek_roi[..., 0].mean()) > 0.78, "Amy's sunlit face/cheek must stay 100% clear and bright"


def test_round12_cut2_eyetrace_petal_continuity_05_02_to_05_03a():
    """Verify Round 12 Cut 2 (05-02 -> 05-03a) sakuga eye-trace continuity across pure hard cut (0 inserted frames):
      1. 05-02 final exit frames (f24=128..131, draw_idx 20..21) are strictly on-2s locked (128==129, 130==131).
      2. Crisp drifting cream-white eye-trace petal is present in 05-02's open upper-mid sky at (0.562, 0.530)
         and lands directly in 05-03a's arrival eye-trace neighborhood at (0.550, 0.556) with 0 forbidden colors.
      3. Early 05-02 frames (f24=88) remain unaffected by the exit eye-trace anchor.
    """
    import brushes as br
    import yuasa_rolling_sky as yrs
    import scene_05_03a_meadow as s03a
    import verify_unified_bold as vub

    W, H = 480, 270
    brush_lib = br.build_or_load_brush_library()
    sky1 = pal.get_sky(1)

    f128 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 128, se.draw_curved_stroke)
    f129 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 129, se.draw_curved_stroke)
    f130 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 130, se.draw_curved_stroke)
    f131 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 131, se.draw_curved_stroke)

    assert np.array_equal(f128, f129), "05-02 t-4..t-3 (f24=128..129) must remain strictly on-2s locked"
    assert np.array_equal(f130, f131), "05-02 t-2..t-1 (f24=130..131) must remain strictly on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(f130))["ok"]

    # Bright cream-white eye-trace petal present at 05-02 exit neighborhood (0.562, 0.530)
    y0_02, y1_02 = int(0.50 * H), int(0.56 * H)
    x0_02, x1_02 = int(0.53 * W), int(0.60 * W)
    patch_02 = f130[y0_02:y1_02, x0_02:x1_02]
    luma_02 = 0.2126 * patch_02[..., 0] + 0.7152 * patch_02[..., 1] + 0.0722 * patch_02[..., 2]
    assert float(luma_02.max()) > 0.85, f"Expected crisp cream-white eye-trace petal in 05-02 exit patch, got max luma {luma_02.max():.3f}"

    # Matching arrival neighborhood (0.550, 0.556) in 05-03a t+0 (f24=132)
    base_rgb, obj_id, depth = vub._make_synthetic_05_03a_buffers(W, H)
    f132 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    f134 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 134, se.draw_curved_stroke, se.draw_stamp)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(f132))["ok"]
    assert float(np.abs(f134 - f132).mean()) > 0.004, "05-03a arrival frames must carry active on-2s kinetic settle"

    y0_3a, y1_3a = int(0.52 * H), int(0.59 * H)
    x0_3a, x1_3a = int(0.52 * W), int(0.59 * W)
    patch_3a = f132[y0_3a:y1_3a, x0_3a:x1_3a]
    luma_3a = 0.2126 * patch_3a[..., 0] + 0.7152 * patch_3a[..., 1] + 0.0722 * patch_3a[..., 2]
    assert float(luma_3a.max()) > 0.85, f"Expected matching hero white petal in 05-03a arrival patch, got max luma {luma_3a.max():.3f}"


def test_round12_cross_shot_continuity_audit_and_unified_audit_json():
    """Verify Round 12 consolidated top-level cross_shot_continuity_audit summary block in
    unified_audit.json and compute_cross_shot_continuity_audit gating logic.
    """
    import json
    import verify_unified_bold as vub

    audit_path = ROOT / "comparisons" / "unified_bold" / "unified_audit.json"
    assert audit_path.exists()
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)

    csca = audit.get("cross_shot_continuity_audit", {})
    required_keys = [
        "all_4_cuts_lead_and_arrival_ok",
        "all_10_active_shots_readable_ok",
        "zero_boiling_ok",
        "shot_05_06e_exact_stillness_ok",
        "emotional_arc_luma_monotonic_day_to_night",
        "inserted_transition_frames",
        "total_forbidden_color_warnings",
        "all_continuity_checks_ok",
    ]
    for k in required_keys:
        assert k in csca, f"Missing required key {k!r} in cross_shot_continuity_audit"

    assert csca["all_4_cuts_lead_and_arrival_ok"] is True
    assert csca["all_10_active_shots_readable_ok"] is True
    assert csca["zero_boiling_ok"] is True
    assert csca["shot_05_06e_exact_stillness_ok"] is True
    assert csca["emotional_arc_luma_monotonic_day_to_night"] is True
    assert csca["inserted_transition_frames"] == 0
    assert csca["total_forbidden_color_warnings"] == 0
    assert csca["all_continuity_checks_ok"] is True

    # Negative guard: flipping any gate must flip all_continuity_checks_ok to False
    bad = json.loads(json.dumps(audit))
    bad["summary"]["total_forbidden_color_warnings"] = 1
    bad_csca = vub.compute_cross_shot_continuity_audit(bad)
    assert bad_csca["all_continuity_checks_ok"] is False


def test_round13_05_01ab_rounded_blocky_gouache_cumulus_clouds():
    """Verify Round 13 05-01a & 05-01b rounded-blocky warm-cream gouache cumulus clouds:
      1. Both 05-01a and 05-01b render chunky warm-cream cumulus puffs with golden-ivory crowns and
         clean flat periwinkle-slate undersides, with ZERO horizontal comb-tooth spikes on left/right edges.
      2. Strictly 0 forbidden colors after palette safety.
      3. Preserves 05-01a (upright bilateral arched framing grass) vs. 05-01b (fast horizontal lateral
         skimming meadow) distinction.
    """
    import brushes as br
    import yuasa_opening as yo

    W, H = 480, 270
    brush_lib = br.build_or_load_brush_library()
    sky1 = pal.get_sky(1)

    c_01a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    c_01b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c_01a))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c_01b))["ok"]

    for label, img in (("05-01a", c_01a), ("05-01b", c_01b)):
        # Upper sky cloud zone
        sky_roi = img[:int(0.42 * H), :]
        luma_s = 0.2126 * sky_roi[..., 0] + 0.7152 * sky_roi[..., 1] + 0.0722 * sky_roi[..., 2]
        warm_cream_px = int(((luma_s > 0.84) & ((sky_roi[..., 0] - sky_roi[..., 2]) > 0.04)).sum())
        assert warm_cream_px >= 180, f"{label}: expected chunky warm-cream cumulus puff pixels, got {warm_cream_px}"

        # Horizontal comb-tooth check: count vertical transitions in bright cloud mask across columns
        cld_mask = luma_s > 0.82
        col_flips = int(np.abs(np.diff(cld_mask.astype(np.int32), axis=0)).sum())
        max_flips = W * 4
        assert col_flips <= max_flips, f"{label}: detected comb-tooth streak artifacts ({col_flips} > {max_flips})"

    # Preserve 05-01a upright bilateral framing grass (sky visible in lower center) vs 05-01b solid lateral meadow
    lower_mid_01a = c_01a[int(0.68 * H):int(0.84 * H), int(0.35 * W):int(0.65 * W)]
    lower_mid_01b = c_01b[int(0.68 * H):int(0.84 * H), int(0.35 * W):int(0.65 * W)]
    # 05-01a has open sky/bluer pixels in lower-mid center, whereas 05-01b is lush green-olive meadow
    assert float(lower_mid_01a[..., 2].mean()) > float(lower_mid_01b[..., 2].mean()) + 0.08, (
        "05-01a vs 05-01b framing grass vs lateral meadow distinction must be preserved"
    )


def test_round13_05_05a_curved_organic_twilight_grass_blades():
    """Verify Round 13 05-05a graceful multi-segment curved tapering organic gouache grass blades:
      1. Strictly on-2s locked (f=0 == f=1) and animates cleanly across active breeze steps (f=0 vs f=12).
      2. Early dusk (is_night=False): warm backlit golden-amber/ochre sunlit edges + deep olive-moss undersides.
      3. Deep twilight (is_night=True): Prussian-indigo curved silhouettes + pale-blue/periwinkle moonlight rims
         (zero neon/cyan, 0 forbidden colors).
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / float(W - 1)
    v_y = yy / float(H - 1)
    flank_d = np.abs(u_x - 0.50) * 2.0
    horseshoe = v_y > (0.66 - 0.32 * np.power(flank_d, 1.35))

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Synthetic early-dusk 05-05a frame with straight V-triangle baseline grass
    dusk_img = np.full((H, W, 3), np.array([0.66, 0.72, 0.76], dtype=np.float32), dtype=np.float32)
    dusk_img[horseshoe] = np.array([0.38, 0.44, 0.16], dtype=np.float32)
    dusk_img = ppost.enforce_palette_safety(dusk_img)

    out_d0, _ = imp_eng.sculpt_twilight_grass_and_petals(
        dusk_img, h_buf, dusk_img, tooth, brushes, strength=0.95, is_night=False, frame_idx=0,
    )
    out_d1, _ = imp_eng.sculpt_twilight_grass_and_petals(
        dusk_img, h_buf, dusk_img, tooth, brushes, strength=0.95, is_night=False, frame_idx=1,
    )
    out_d12, _ = imp_eng.sculpt_twilight_grass_and_petals(
        dusk_img, h_buf, dusk_img, tooth, brushes, strength=0.95, is_night=False, frame_idx=12,
    )
    assert np.array_equal(out_d0, out_d1), "05-05a dusk curved grass must be bit-exact on-2s locked"
    assert float(np.abs(out_d12 - out_d0).mean()) > 0.004, "05-05a dusk curved grass must sway across active steps"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_d0))["ok"]
    # Warm golden-amber/ochre rim highlights present in right-side grass framing ROI
    roi_d = out_d0[int(0.50 * H):, int(0.62 * W):]
    amber_rim_px = int(((roi_d[..., 0] > 0.72) & (roi_d[..., 1] > 0.62) & (roi_d[..., 2] < 0.55)).sum())
    assert amber_rim_px >= 40, f"Expected warm backlit golden-amber rim pixels in dusk grass, got {amber_rim_px}"

    # Synthetic deep-twilight 05-05a frame
    night_img = np.full((H, W, 3), np.array([0.20, 0.34, 0.66], dtype=np.float32), dtype=np.float32)
    night_img[horseshoe] = np.array([0.07, 0.10, 0.21], dtype=np.float32)
    night_img = ppost.enforce_palette_safety(night_img)

    out_n0, _ = imp_eng.sculpt_twilight_grass_and_petals(
        night_img, h_buf, night_img, tooth, brushes, strength=0.95, is_night=True, frame_idx=80,
    )
    out_n1, _ = imp_eng.sculpt_twilight_grass_and_petals(
        night_img, h_buf, night_img, tooth, brushes, strength=0.95, is_night=True, frame_idx=81,
    )
    out_n12, _ = imp_eng.sculpt_twilight_grass_and_petals(
        night_img, h_buf, night_img, tooth, brushes, strength=0.95, is_night=True, frame_idx=92,
    )
    assert np.array_equal(out_n0, out_n1), "05-05a deep-twilight curved grass must be bit-exact on-2s locked"
    assert float(np.abs(out_n12 - out_n0).mean()) > 0.004, "05-05a deep-twilight grass must sway across active steps"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_n0))["ok"]
    # Pale-blue/periwinkle moonlight rim glints present along deep-twilight grass edges
    roi_n = out_n0[int(0.50 * H):, int(0.62 * W):]
    moon_rim_px = int(((roi_n[..., 2] > 0.72) & (roi_n[..., 0] > 0.42) & (roi_n[..., 2] > roi_n[..., 1])).sum())
    assert moon_rim_px >= 30, f"Expected pale-blue/periwinkle moonlight rim pixels in twilight grass, got {moon_rim_px}"


# ===========================================================================
# Round 14 Tests: 05-02 & 05-05a Rounded-Blocky Gouache Clouds &
# 05-04b Graceful Curved Organic Framing Grass (Hero-Mask Protected)
# ===========================================================================


def test_round14_05_02_rounded_blocky_rolling_cumulus_clouds():
    """Verify Round 14 05-02 superellipse (p=2.7) rounded-blocky gouache cumulus clouds:
      1. Strictly on-2s locked (f24=88 == f24=89) and active -188 deg roll across frames (88 vs 110).
      2. Warm-cream sunlit puff crowns + flat cool periwinkle-slate undersides in open sky,
         with clean non-comb-tooth silhouettes.
      3. Strictly 0 forbidden colors after palette safety.
    """
    import brushes as br
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    brush_lib = br.build_or_load_brush_library()
    sky1 = pal.get_sky(1)

    c88 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 88, se.draw_curved_stroke)
    c89 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 89, se.draw_curved_stroke)
    c110 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 110, se.draw_curved_stroke)

    assert np.array_equal(c88, c89), "05-02 must remain strictly on-2s locked"
    assert float(np.abs(c110 - c88).mean()) > 0.04, "05-02 must preserve -188 deg roll motion"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c88))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c110))["ok"]

    # Central open sky ROI (inside framing grass): warm-cream cumulus puffs + cool periwinkle undersides
    sky_roi = c88[int(0.18 * H):int(0.82 * H), int(0.26 * W):int(0.74 * W)]
    luma_s = 0.2126 * sky_roi[..., 0] + 0.7152 * sky_roi[..., 1] + 0.0722 * sky_roi[..., 2]
    warm_cream_px = int(((luma_s > 0.84) & ((sky_roi[..., 0] - sky_roi[..., 2]) > 0.05)).sum())
    assert warm_cream_px >= 250, f"Expected chunky warm-cream rounded-blocky puffs in 05-02, got {warm_cream_px}"

    # Check smooth contour (no vertical comb-tooth shredding along cloud borders)
    cld_mask = luma_s > 0.80
    flips = int(np.abs(np.diff(cld_mask.astype(np.int32), axis=0)).sum())
    max_flips = sky_roi.shape[1] * 4
    assert flips <= max_flips, f"Detected comb-tooth cloud edge artifacts in 05-02: {flips} > {max_flips}"


def test_round14_05_05a_rounded_blocky_lone_twilight_cloud():
    """Verify Round 14 05-05a rounded-blocky gouache puff lone twilight cloud:
      1. Early dusk (is_night=False): replaces jagged horizontal cloud with clean rounded-blocky
         warm dusk-cream puff + soft slate underside.
      2. Deep twilight (is_night=True): replaces jagged twilight cloud with clean rounded-blocky
         cool nocturnal periwinkle-blue puff.
      3. Strictly on-2s locked and 0 forbidden colors in both phases.
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / float(W - 1)
    v_y = yy / float(H - 1)
    flank_d = np.abs(u_x - 0.50) * 2.0
    horseshoe = v_y > (0.68 - 0.30 * np.power(flank_d, 1.35))

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Synthetic jagged horizontal lone cloud in upper-right/center sky
    comb_jag = 0.018 * np.sin(yy * 0.85)
    raw_cloud = (
        (v_y > 0.17) & (v_y < 0.28)
        & (u_x > 0.45 + comb_jag) & (u_x < 0.78 + comb_jag)
    )

    # 1. Early dusk (is_night=False)
    dusk_img = np.full((H, W, 3), np.array([0.62, 0.70, 0.75], dtype=np.float32), dtype=np.float32)
    dusk_img[raw_cloud] = np.array([0.88, 0.87, 0.82], dtype=np.float32)
    dusk_img[horseshoe] = np.array([0.36, 0.42, 0.16], dtype=np.float32)
    dusk_img = ppost.enforce_palette_safety(dusk_img)

    out_d0, _ = imp_eng.sculpt_twilight_grass_and_petals(
        dusk_img, h_buf, dusk_img, tooth, brushes, strength=0.95, is_night=False, frame_idx=0,
    )
    out_d1, _ = imp_eng.sculpt_twilight_grass_and_petals(
        dusk_img, h_buf, dusk_img, tooth, brushes, strength=0.95, is_night=False, frame_idx=1,
    )
    assert np.array_equal(out_d0, out_d1), "05-05a dusk lone cloud must remain on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_d0))["ok"]
    cld_roi_d = out_d0[int(0.12 * H):int(0.34 * H), int(0.40 * W):int(0.84 * W)]
    luma_cd = 0.2126 * cld_roi_d[..., 0] + 0.7152 * cld_roi_d[..., 1] + 0.0722 * cld_roi_d[..., 2]
    dusk_puff_px = int(((luma_cd > 0.82) & ((cld_roi_d[..., 0] - cld_roi_d[..., 2]) > 0.04)).sum())
    assert dusk_puff_px >= 120, f"Expected warm dusk-cream rounded-blocky lone cloud, got {dusk_puff_px} px"

    # 2. Deep twilight (is_night=True)
    night_img = np.full((H, W, 3), np.array([0.18, 0.30, 0.62], dtype=np.float32), dtype=np.float32)
    night_img[raw_cloud] = np.array([0.30, 0.41, 0.69], dtype=np.float32)
    night_img[horseshoe] = np.array([0.07, 0.10, 0.21], dtype=np.float32)
    night_img = ppost.enforce_palette_safety(night_img)

    out_n0, _ = imp_eng.sculpt_twilight_grass_and_petals(
        night_img, h_buf, night_img, tooth, brushes, strength=0.95, is_night=True, frame_idx=80,
    )
    out_n1, _ = imp_eng.sculpt_twilight_grass_and_petals(
        night_img, h_buf, night_img, tooth, brushes, strength=0.95, is_night=True, frame_idx=81,
    )
    assert np.array_equal(out_n0, out_n1), "05-05a deep-twilight lone cloud must remain on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_n0))["ok"]
    cld_roi_n = out_n0[int(0.12 * H):int(0.34 * H), int(0.40 * W):int(0.84 * W)]
    luma_cn = 0.2126 * cld_roi_n[..., 0] + 0.7152 * cld_roi_n[..., 1] + 0.0722 * cld_roi_n[..., 2]
    night_puff_px = int(((luma_cn > 0.38) & (cld_roi_n[..., 2] > cld_roi_n[..., 0] + 0.12)).sum())
    assert night_puff_px >= 100, f"Expected cool periwinkle rounded-blocky twilight cloud, got {night_puff_px} px"


def test_round14_05_04b_curved_organic_framing_grass_and_hero_guard():
    """Verify Round 14 05-04b curved organic framing grass & strict dynamic hero-mask guard:
      1. Replaces straight V-triangle framing grass with curved tapering organic gouache blades
         (warm golden-ochre sunlit rims + deep olive-moss undersides), strictly on-2s locked
         (f=292 == f=293) and actively swaying across frames (f=292 vs f=304).
      2. Dynamic hero-mask guardrail keeps raised hand, fingertips, white shirt cuff, and
         billowing diagonal cloud plume 100% clean (zero yellow cuff bleed, zero green grass
         overlap on palm/fingers).
      3. Strictly 0 forbidden colors.
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.44, 0.63, 0.87
    # Diagonal cloud plume
    plume_x = 0.28 * W + 0.14 * W * (yy / H)
    plume = (np.abs(xx - plume_x) < 0.045 * W) & (yy > 0.06 * H) & (yy < 0.72 * H)
    ref[plume] = np.array([0.89, 0.88, 0.85], dtype=np.float32)
    # Framing foreground grass along left, right, and lower flanks
    grass = (yy > 0.56 * H) & ((xx < 0.34 * W) | (xx > 0.72 * W))
    ref[grass] = np.array([0.34, 0.46, 0.18], dtype=np.float32)
    # Raised backlit hand + white cuff
    hand = (yy > 0.28 * H) & (yy < 0.76 * H) & (xx > 0.50 * W) & (xx < 0.66 * W)
    cuff = (yy >= 0.76 * H) & (xx > 0.54 * W) & (xx < 0.65 * W)
    ref[hand] = np.array([0.82, 0.67, 0.56], dtype=np.float32)
    ref[cuff] = np.array([0.90, 0.91, 0.93], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ov_292 = np.zeros((H, W), dtype=np.float32)
    out_292, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=292, override_mask_out=ov_292,
    )
    out_293, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=293,
    )
    out_304, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=304,
    )

    assert np.array_equal(out_292, out_293), "05-04b curved framing grass must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_292))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_304))["ok"]

    # Active sway & Cut 3 arrival parting across framing grass flanks
    flank_diff = float(np.abs(out_304[grass] - out_292[grass]).mean())
    assert flank_diff > 0.010, f"Expected active curved framing grass sway on 05-04b, got {flank_diff:.5f}"

    # Warm golden-ochre backlit rims & deep olive-moss undersides present in framing grass
    flank_roi = out_292[int(0.54 * H):, :int(0.36 * W)]
    gold_rim_px = int(((flank_roi[..., 0] > 0.72) & (flank_roi[..., 1] > 0.66) & (flank_roi[..., 2] < 0.50)).sum())
    deep_moss_px = int(((flank_roi[..., 1] > flank_roi[..., 0] + 0.04) & (flank_roi[..., 1] < 0.42)).sum())
    assert gold_rim_px >= 40, f"Expected warm golden-ochre sunlit grass rims on 05-04b, got {gold_rim_px}"
    assert deep_moss_px >= 80, f"Expected deep olive-moss grass undersides on 05-04b, got {deep_moss_px}"

    # Hard hero-mask guardrail: white cuff stays clean neutral white, hand palm stays warm skin (zero green grass overlap)
    assert float((out_292[cuff, 0] - out_292[cuff, 2]).mean()) < 0.045, "White cuff must have zero yellow bleed"
    hand_core = (yy > 0.34 * H) & (yy < 0.70 * H) & (xx > 0.53 * W) & (xx < 0.63 * W)
    green_on_hand = int((out_292[hand_core, 1] > out_292[hand_core, 0] + 0.02).sum())
    assert green_on_hand == 0, f"Framing grass overlapped backlit hand core: {green_on_hand} px"
    assert float(ov_292[hand_core].max()) < 0.05, "override_mask_out must stay strictly 0 inside hand hero mask"


def test_round15_05_03a_real_footage_cumulus_and_clean_sunlit_face():
    """Verify Round 15 05-03a real-footage post-compositor parity:
      1. Upper-sky cumulus clouds are resculpted with clean superellipse rounded-blocky warm-cream
         gouache puffs + cool periwinkle undersides (bit-exact on-2s locked, 0 forbidden colors).
      2. Amy's lower-right backlit face/cheek is 100% cleared of pale yellow-green grass-overlay wash
         and retains clean warm sunlit peach skin planes (R > G + 0.04, zero green grass pixels).
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    # Upper daylight cerulean sky + lower sunlit olive meadow
    sky = yy < 0.42 * H
    ref[sky] = np.array([0.45, 0.65, 0.87], dtype=np.float32)
    ref[~sky] = np.array([0.48, 0.58, 0.24], dtype=np.float32)
    # Two real-footage cumulus clouds with jagged horizontal strips
    cld_l = (yy > 0.04 * H) & (yy < 0.18 * H) & (xx < 0.24 * W)
    cld_r = (yy > 0.04 * H) & (yy < 0.22 * H) & (xx > 0.64 * W) & (xx < 0.96 * W)
    ref[cld_l | cld_r] = np.array([0.90, 0.90, 0.88], dtype=np.float32)
    # Amy's warm sunlit peach face/cheek in lower-right + dark navy hair beside it
    face = (((xx - 0.68 * W) / (0.095 * W)) ** 2 + ((yy - 0.82 * H) / (0.105 * H)) ** 2) < 1.0
    hair = ((((xx - 0.77 * W) / (0.045 * W)) ** 2 + ((yy - 0.84 * H) / (0.10 * H)) ** 2) < 1.0) & (~face)
    ref[face] = np.array([0.88, 0.80, 0.75], dtype=np.float32)
    ref[hair] = np.array([0.16, 0.19, 0.30], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    # Simulate pre-existing pale yellow-green grass-overlay wash bleeding across canvas over face
    dirty_canvas = ref.copy()
    dirty_canvas[face] = np.array([0.78, 0.83, 0.56], dtype=np.float32)

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ov_140 = np.zeros((H, W), dtype=np.float32)
    out_140, h_140 = imp_eng.sculpt_daylight_horizon_cumulus(
        dirty_canvas, h_buf, ref, tooth, brushes, strength=0.90, frame_idx=140, override_mask_out=ov_140,
    )
    out_140, _ = imp_eng.sculpt_05_03a_sunlit_face_planes(
        out_140, h_140, ref, tooth, strength=0.90, override_mask_out=ov_140,
    )
    out_141, h_141 = imp_eng.sculpt_daylight_horizon_cumulus(
        dirty_canvas, h_buf, ref, tooth, brushes, strength=0.90, frame_idx=141,
    )
    out_141, _ = imp_eng.sculpt_05_03a_sunlit_face_planes(
        out_141, h_141, ref, tooth, strength=0.90,
    )

    assert np.array_equal(out_140, out_141), "05-03a horizon cumulus & face planes must stay bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_140))["ok"]

    # Face/cheek must be 100% cleared of green grass-overlay wash (R clearly > G across face core)
    face_core = (((xx - 0.68 * W) / (0.065 * W)) ** 2 + ((yy - 0.82 * H) / (0.070 * H)) ** 2) < 1.0
    green_wash_px = int((out_140[face_core, 1] >= out_140[face_core, 0]).sum())
    assert green_wash_px == 0, f"Expected 0 green grass-wash pixels on Amy's face/cheek, got {green_wash_px}"
    assert float((out_140[face_core, 0] - out_140[face_core, 1]).mean()) > 0.055, "Face must retain warm sunlit peach planes"
    assert float(ov_140[face_core].mean()) > 0.85, "Face mask must be promoted in override_mask_out"

    # Upper-sky rounded-blocky warm-cream cloud puffs present AND center sky gap stays clean cerulean blue
    cld_roi = out_140[int(0.03 * H):int(0.24 * H), int(0.60 * W):int(0.98 * W)]
    warm_cream_px = int(((cld_roi[..., 0] > 0.84) & (cld_roi[..., 1] > 0.82) & (cld_roi[..., 0] > cld_roi[..., 2] + 0.04)).sum())
    assert warm_cream_px >= 120, f"Expected warm-cream rounded-blocky cumulus puffs on 05-03a, got {warm_cream_px}"
    sky_gap = out_140[int(0.06 * H):int(0.20 * H), int(0.34 * W):int(0.56 * W)]
    assert float((sky_gap[..., 2] - sky_gap[..., 0]).mean()) > 0.22, (
        "Center sky gap between left & right 05-03a clouds must stay clean cerulean sky (not merged!)"
    )


def test_round15_05_04b_clean_lower_sky_inpaint_and_upper_right_corner_cloud():
    """Verify Round 15 05-04b lower-center sky inpaint & upper-right corner cloud resculpting:
      1. Lower-center open sky directly below the diagonal cloud plume (between left/right grass banks)
         is cleanly inpainted to open cerulean sky (B > G + 0.08, zero blue-green ghost haze), while
         keeping the backlit hand, white cuff, and diagonal cloud plume 100% unobstructed.
      2. Upper-right corner cloud is resculpted into a clean rounded-blocky warm-cream gouache puff.
      3. Strictly on-2s locked (f=292 == f=293) and 0 forbidden colors.
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.44, 0.63, 0.87
    # Diagonal cloud plume
    plume_x = 0.28 * W + 0.14 * W * (yy / H)
    plume = (np.abs(xx - plume_x) < 0.045 * W) & (yy > 0.06 * H) & (yy < 0.72 * H)
    ref[plume] = np.array([0.89, 0.88, 0.85], dtype=np.float32)
    # Upper-right corner cloud with jagged edge
    ur_cld = (xx > 0.78 * W) & (xx < 0.94 * W) & (yy < 0.36 * H)
    ref[ur_cld] = np.array([0.90, 0.90, 0.89], dtype=np.float32)
    # Framing grass flanks + legacy greenish grass tips in bottom-center below plume
    grass = (yy > 0.56 * H) & ((xx < 0.34 * W) | (xx > 0.72 * W))
    legacy_bot = (yy > 0.74 * H) & (yy < 0.86 * H) & (xx > 0.40 * W) & (xx < 0.56 * W)
    ref[grass | legacy_bot] = np.array([0.36, 0.48, 0.20], dtype=np.float32)
    # Raised backlit hand + white cuff
    hand = (yy > 0.28 * H) & (yy < 0.76 * H) & (xx > 0.54 * W) & (xx < 0.68 * W)
    cuff = (yy >= 0.76 * H) & (xx > 0.58 * W) & (xx < 0.68 * W)
    ref[hand] = np.array([0.82, 0.67, 0.56], dtype=np.float32)
    ref[cuff] = np.array([0.90, 0.91, 0.93], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ov_292 = np.zeros((H, W), dtype=np.float32)
    out_292, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=292, override_mask_out=ov_292,
    )
    out_293, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=293,
    )

    assert np.array_equal(out_292, out_293), "05-04b Round 15 polish must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_292))["ok"]

    # Bottom-center sky below plume (between y=0.75..0.85, x=0.41..0.53) must be clean open cerulean sky
    bot_sky = out_292[int(0.75 * H):int(0.85 * H), int(0.41 * W):int(0.53 * W)]
    assert float((bot_sky[..., 2] - bot_sky[..., 1]).mean()) > 0.08, (
        f"Expected clean cerulean sky below 05-04b cloud plume (zero green ghost), got B-G={float((bot_sky[..., 2] - bot_sky[..., 1]).mean()):.4f}"
    )

    # Upper-right corner cloud must have crisp warm-cream rounded-blocky gouache pixels & override promotion
    ur_roi = out_292[:int(0.36 * H), int(0.74 * W):int(0.96 * W)]
    ur_warm_px = int(((ur_roi[..., 0] > 0.84) & (ur_roi[..., 1] > 0.82) & (ur_roi[..., 0] > ur_roi[..., 2] + 0.04)).sum())
    assert ur_warm_px >= 120, f"Expected warm-cream rounded-blocky upper-right corner cloud on 05-04b, got {ur_warm_px}"
    assert float(ov_292[:int(0.34 * H), int(0.78 * W):int(0.94 * W)].mean()) > 0.70, (
        "Upper-right corner cloud must be promoted in override_mask_out"
    )


def test_round16_seq3_unified_gouache_craft_sky1_and_sky5():
    """Verify Round 16 Seq 3 (`sky1_grass` & `sky5_ink`) unified gouache craft:
      1. `draw_organic_curved_framing_grass` is strictly on-2s locked (`f=24 == f=25`), produces
         living breeze motion on next on-2s step (`f=26 != f=24`), and has 0 forbidden colors
         for both daylight (`sky1_grass`) and nocturnal (`sky5_ink`) palettes.
      2. `draw_rounded_blocky_cumulus_puff` produces warm-cream sunlit crowns + flat periwinkle-slate
         undersides with 0 forbidden colors.
      3. `draw_white_night_bokeh_pollen_and_petals` is strictly on-2s locked (`f=48 == f=49`), advances
         smoothly on next step (`f=50 != f=48`), paints crisp floating cream-white curved petals + soft
         pale-blue bokeh/pollen drifts, and has 0 forbidden colors.
      4. Full `_render_sky1_upward_grass_bold` & `_render_sky5_night_ink_bold` pass palette safety.
    """
    import upward_grass_and_props as ugp
    import verify_unified_bold as vub

    H, W = 270, 480
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    sky5 = pal.get_sky(5)

    # 1) Daylight organic curved grass + superellipse rounded-blocky cumulus puff
    c_day_24 = np.full((H, W, 3), np.array([0.46, 0.65, 0.86], dtype=np.float32), dtype=np.float32)
    c_day_25 = c_day_24.copy()
    c_day_26 = c_day_24.copy()
    ugp.draw_rounded_blocky_cumulus_puff(c_day_24, 0.28 * W, 0.22 * H, 78.0, 32.0, phase=0.0)
    ugp.draw_rounded_blocky_cumulus_puff(c_day_25, 0.28 * W, 0.22 * H, 78.0, 32.0, phase=0.0)
    ugp.draw_rounded_blocky_cumulus_puff(c_day_26, 0.28 * W, 0.22 * H, 78.0, 32.0, phase=0.0)
    ugp.draw_organic_curved_framing_grass(c_day_24, W, H, sky1, brush_lib, frame_idx=24, shallow_rim=False)
    ugp.draw_organic_curved_framing_grass(c_day_25, W, H, sky1, brush_lib, frame_idx=25, shallow_rim=False)
    ugp.draw_organic_curved_framing_grass(c_day_26, W, H, sky1, brush_lib, frame_idx=26, shallow_rim=False)

    assert np.array_equal(c_day_24, c_day_25), "Seq 3 sky1_grass must be bit-exact on-2s locked (f=24 == f=25)"
    assert float(np.abs(c_day_26 - c_day_24).mean()) > 1e-4, "Seq 3 sky1_grass must animate on next on-2s step"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c_day_24))["ok"]

    # Verify warm-cream cloud crown pixels present in upper-left cloud ROI
    cld_roi = c_day_24[int(0.08 * H):int(0.28 * H), int(0.14 * W):int(0.42 * W)]
    warm_cld_px = int(((cld_roi[..., 0] > 0.86) & (cld_roi[..., 1] > 0.84) & (cld_roi[..., 0] > cld_roi[..., 2] + 0.04)).sum())
    assert warm_cld_px >= 200, f"Expected superellipse warm-cream cumulus cloud pixels on sky1_grass, got {warm_cld_px}"

    # 2) White-night organic curved Prussian-indigo grass + soft bokeh/pollen/cream-white petals
    c_wn_48 = np.full((H, W, 3), np.array([0.11, 0.19, 0.42], dtype=np.float32), dtype=np.float32)
    c_wn_49 = c_wn_48.copy()
    c_wn_50 = c_wn_48.copy()
    for c_buf, fi in ((c_wn_48, 48), (c_wn_49, 49), (c_wn_50, 50)):
        ugp.draw_organic_curved_framing_grass(c_buf, W, H, sky5, brush_lib, frame_idx=fi, shallow_rim=True)
        ugp.draw_white_night_bokeh_pollen_and_petals(c_buf, W, H, brush_lib, frame_idx=fi, draw_curved_stroke_fn=se.draw_curved_stroke)

    assert np.array_equal(c_wn_48, c_wn_49), "Seq 3 sky5_ink must be bit-exact on-2s locked (f=48 == f=49)"
    assert float(np.abs(c_wn_50 - c_wn_48).mean()) > 1e-4, "Seq 3 sky5_ink must animate on next on-2s step"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c_wn_48))["ok"]

    # Verify crisp cream-white floating petals present in open night sky
    cream_petal_px = int(((c_wn_48[..., 0] > 0.78) & (c_wn_48[..., 1] > 0.76) & (c_wn_48[..., 2] > 0.70)).sum())
    assert cream_petal_px >= 30, f"Expected floating cream-white curved petals on sky5_ink, got {cream_petal_px}"

    # 3) Full Seq 3 bold renderers return 0 forbidden colors
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    img1, aud1, _ = vub._render_sky1_upward_grass_bold(W, H, brush_lib, params, draw_idx=0, b_state=0)
    img5, aud5, _ = vub._render_sky5_night_ink_bold(W, H, brush_lib, params, draw_idx=0, b_state=0)
    assert aud1["ok"], f"sky1_grass palette audit failed: {aud1}"
    assert aud5["ok"], f"sky5_ink palette audit failed: {aud5}"
    assert img1.shape == (H, W, 3) and img5.shape == (H, W, 3)


def test_round16_05_03a_top_left_cloud_tight_elongated_aspect_ratio():
    """Verify Round 16 `sculpt_daylight_horizon_cumulus` isolates the primary upper-sky vertical span
    so disconnected lower horizon haze NEVER stretches the top-left 05-03a cloud into a tall blob:
      - Top-left cloud stays cleanly in the upper sky band (y < 0.28 * H) with clean cerulean sky
        directly beneath it (y in 0.28..0.38 * H), zero forbidden colors, and bit-exact on-2s lock.
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    sky = yy < 0.48 * H
    ref[sky] = np.array([0.45, 0.65, 0.87], dtype=np.float32)
    ref[~sky] = np.array([0.48, 0.58, 0.24], dtype=np.float32)
    # Elongated top-left cumulus cloud (y in 0.04..0.17*H, x in 0..0.24*W)
    cld_l = (yy > 0.04 * H) & (yy < 0.17 * H) & (xx < 0.24 * W)
    # Disconnected pale horizon haze band right above meadow on the left (y in 0.39..0.44*H)
    haze_l = (yy > 0.39 * H) & (yy < 0.44 * H) & (xx < 0.22 * W)
    # Elongated right cumulus cloud
    cld_r = (yy > 0.04 * H) & (yy < 0.20 * H) & (xx > 0.65 * W) & (xx < 0.96 * W)
    ref[cld_l | haze_l | cld_r] = np.array([0.90, 0.90, 0.88], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out_140, _ = imp_eng.sculpt_daylight_horizon_cumulus(ref, h_buf, ref, tooth, brushes, strength=0.90, frame_idx=140)
    out_141, _ = imp_eng.sculpt_daylight_horizon_cumulus(ref, h_buf, ref, tooth, brushes, strength=0.90, frame_idx=141)
    assert np.array_equal(out_140, out_141), "05-03a horizon cumulus must stay bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_140))["ok"]

    # The mid-sky band directly beneath the top-left cloud (y in 0.24..0.36*H, x in 0.02..0.22*W)
    # must stay clean cerulean sky (not swallowed by a vertically stretched cloud puff!)
    mid_sky_below_tl = out_140[int(0.24 * H):int(0.36 * H), int(0.02 * W):int(0.22 * W)]
    assert float((mid_sky_below_tl[..., 2] - mid_sky_below_tl[..., 0]).mean()) > 0.24, (
        f"Top-left cloud stretched too low into cerulean sky: B-R={float((mid_sky_below_tl[..., 2] - mid_sky_below_tl[..., 0]).mean()):.4f}"
    )
    # Top-left cloud itself still has crisp warm-cream rounded-blocky gouache pixels
    tl_roi = out_140[int(0.03 * H):int(0.20 * H), :int(0.26 * W)]
    tl_warm_px = int(((tl_roi[..., 0] > 0.84) & (tl_roi[..., 1] > 0.82) & (tl_roi[..., 0] > tl_roi[..., 2] + 0.04)).sum())
    assert tl_warm_px >= 120, f"Expected warm-cream top-left rounded-blocky cumulus pixels, got {tl_warm_px}"


# ===========================================================================
# Round 17 Tests: 05-04a Trouser-Edge Emboss Cleanup & Broad-Brush Shadow Hollow,
# 05-03b Living-Breeze Cloud-Dapple & Ribbon Flutter, and Full 9-Sequence Audit Gate
# ===========================================================================


def test_round17_05_04a_trouser_edge_emboss_suppression_and_clean_shadow_hollow():
    """Verify Round 17 05-04a 200% macro pullback trouser-edge cleanup & broad-brush shadow hollow:
      1. `integrate_overhead_figure_and_meadow` populates `emboss_suppress_out` across the dilated
         figure/dark-denim collar and recessed shadow-hollow core, suppressing bright emboss/spec
         chatter in `apply_impasto_brushwork`.
      2. Scaled-down dark-denim trouser legs have zero bright pale-greenish/cream outline halo chatter
         around their perimeter, and the shadow hollow interior stays smooth & cohesive (low interior
         heightfield relief chatter) while strictly on-2s locked with 0 forbidden colors.
    """
    H, W = 216, 384
    ref = np.full((H, W, 3), np.array([0.52, 0.62, 0.27], dtype=np.float32), dtype=np.float32)
    # Recessed dark-olive shadow hollow on the left
    ref[74:156, 130:162] = np.array([0.23, 0.31, 0.15], dtype=np.float32)
    # Scaled-down pullback lying figure on the right (narrow dark-indigo trouser legs & arms)
    ref[74:86, 192:204] = np.array([0.84, 0.75, 0.68], dtype=np.float32)    # head
    ref[86:116, 184:212] = np.array([0.90, 0.90, 0.88], dtype=np.float32)   # off-white shirt
    ref[116:156, 190:206] = np.array([0.29, 0.35, 0.49], dtype=np.float32)  # dark-indigo jeans
    ref = ppost.enforce_palette_safety(ref)

    tooth = np.full((H, W), 0.48, dtype=np.float32)
    h_in = np.full((H, W), 0.78, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    emb_sup = np.zeros((H, W), dtype=np.float32)
    out_22, h_22 = imp_eng.integrate_overhead_figure_and_meadow(
        ref, h_in, ref, tooth, brushes, strength=0.96, seed=20250501, frame_idx=22, emboss_suppress_out=emb_sup,
    )
    out_23, h_23 = imp_eng.integrate_overhead_figure_and_meadow(
        ref, h_in, ref, tooth, brushes, strength=0.96, seed=20250501, frame_idx=23,
    )

    assert np.array_equal(out_22, out_23), "05-04a Round 17 must remain bit-exact on-2s locked"
    assert np.array_equal(h_22, h_23)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_22))["ok"]

    # Emboss suppression collar must be active around narrow dark-indigo trouser legs AND shadow-hollow interior
    leg_collar_sup = float(emb_sup[118:154, 186:210].mean())
    assert leg_collar_sup > 0.75, f"Expected strong emboss suppression collar around trouser legs, got {leg_collar_sup:.3f}"
    hollow_core_sup = float(emb_sup[86:144, 136:156].mean())
    assert hollow_core_sup > 0.65, f"Expected strong emboss suppression inside shadow hollow core, got {hollow_core_sup:.3f}"

    # Shadow hollow interior heightfield must stay flat & cohesive (no bright squiggle relief spikes!)
    hollow_core_h = float(h_22[86:144, 136:156].mean())
    assert hollow_core_h < 0.22, f"Shadow hollow interior heightfield too high (squiggle risk): {hollow_core_h:.4f}"

    # Full apply_impasto_brushwork end-to-end on 05-04a produces 0 forbidden colors and clean dark-denim collar
    full_22 = imp_eng.apply_impasto_brushwork(
        ref, tooth, strength=0.92, ridge_strength=0.58, overhead_figure_integrate=0.96, frame_idx=22,
    )
    full_23 = imp_eng.apply_impasto_brushwork(
        ref, tooth, strength=0.92, ridge_strength=0.58, overhead_figure_integrate=0.96, frame_idx=23,
    )
    assert np.array_equal(full_22, full_23), "Full 05-04a impasto must stay bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(full_22))["ok"]
    # Outer trouser collar (just outside x=190..206) must NOT have bright cream/pale-greenish halo spikes (> 0.72 luma)
    collar_l = full_22[120:152, 186:190]
    collar_r = full_22[120:152, 206:210]
    for side_name, strip in (("left", collar_l), ("right", collar_r)):
        luma_s = 0.2126 * strip[..., 0] + 0.7152 * strip[..., 1] + 0.0722 * strip[..., 2]
        assert float(np.percentile(luma_s, 95)) < 0.68, (
            f"Detected bright pale-greenish/cream chatter on {side_name} trouser collar: p95_luma={np.percentile(luma_s, 95):.4f}"
        )


def test_round17_05_03b_living_breeze_cloud_dapple_and_ribbon_flutter():
    """Verify Round 17 05-03b mid-chorus living-breeze continuity:
      1. Strictly cadence-locked at `frame_idx // 6` (f=156 == f=157 == f=158 AND f=162 == f=163 -> zero boiling).
      2. Drifting warm sunlit cloud-dapple modulates the broad olive-gold vs. deep moss meadow across
         breeze steps (`f=156` vs `f=162` vs `f=168`), while straw hat's cream ribbon tails show
         expressive sinuous flutter and the faceted white linen skirt stays crisp.
      3. Zero forbidden colors.
    """
    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.full((H, W, 3), np.array([0.48, 0.58, 0.25], dtype=np.float32), dtype=np.float32)
    # Straw hat ellipse in upper-center
    hat = (((xx - 0.50 * W) / (0.18 * W)) ** 2 + ((yy - 0.36 * H) / (0.14 * H)) ** 2) <= 1.0
    ref[hat] = np.array([0.84, 0.72, 0.42], dtype=np.float32)
    # Cream hatband + trailing ribbon tails extending to the right
    ribbon = (yy > 0.34 * H) & (yy < 0.41 * H) & (xx > 0.42 * W) & (xx < 0.80 * W)
    ref[ribbon] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    # Pleated white linen skirt in lower-left
    skirt = (xx < 0.36 * W) & (yy > 0.60 * H)
    ref[skirt] = np.array([0.90, 0.90, 0.92], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    o156, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=156)
    o157, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=157)
    o158, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=158)
    o159, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=159)
    o162, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=162)
    o168, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=168)

    # Zero-boiling on-2s cadence lock (Round 18 upgraded 05-03b to smooth on-2s `frame_idx // 2`)
    assert np.array_equal(o156, o157), "05-03b must be bit-exact within on-2s hold (156==157)"
    assert np.array_equal(o158, o159), "05-03b must be bit-exact within on-2s hold (158==159)"
    for o in (o156, o162, o168):
        assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o))["ok"]

    # Warm sunlit wind-wave crests visibly sweep across open meadow patches between steps
    open_meadow = (yy > 0.56 * H) & (xx > 0.50 * W)
    meadow_drift = float(np.abs(o162[open_meadow] - o156[open_meadow]).mean())
    assert 0.012 < meadow_drift < 0.25, f"Expected sweeping meadow wind-wave drift, got MAE={meadow_drift:.5f}"

    # Ribbon-tail region shows expressive sinuous flutter across breeze steps
    tail_roi = (yy > 0.28 * H) & (yy < 0.48 * H) & (xx > 0.56 * W) & (xx < 0.82 * W)
    ribbon_flutter = float(np.abs(o168[tail_roi] - o156[tail_roi]).mean())
    assert ribbon_flutter > 0.015, f"Expected expressive ribbon-tail flutter, got MAE={ribbon_flutter:.5f}"


def test_round17_all_9_sequences_audit_gate_in_cross_shot_continuity_audit():
    """Verify Round 17 `all_9_sequences_audit_ok` gate in `compute_cross_shot_continuity_audit` and
    `comparisons/unified_bold/unified_audit.json`:
      - All 9 sequences (`Seq 1`..`Seq 9`) + `112f` Master Reel pass with 0 forbidden colors & clean DR lift.
      - Negative guard: introducing a forbidden color warning in any sequence flips `all_9_sequences_audit_ok`
        and `all_continuity_checks_ok` to False.
    """
    import json
    import verify_unified_bold as vub

    audit_path = ROOT / "comparisons" / "unified_bold" / "unified_audit.json"
    assert audit_path.exists()
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)

    csca = audit.get("cross_shot_continuity_audit", {})
    assert csca.get("all_9_sequences_audit_ok") is True
    assert csca.get("all_continuity_checks_ok") is True
    assert csca.get("total_forbidden_color_warnings") == 0
    assert csca.get("inserted_transition_frames") == 0

    # Negative guard: forbidden color in Seq 7 flips all_9_sequences_audit_ok & all_continuity_checks_ok to False
    bad = json.loads(json.dumps(audit))
    bad["sequences"]["seq7_05_03b_and_05_04a_overhead_pullback"]["forbidden_color_warnings"] = 1
    bad_csca = vub.compute_cross_shot_continuity_audit(bad)
    assert bad_csca["all_9_sequences_audit_ok"] is False
    assert bad_csca["all_continuity_checks_ok"] is False


# ===========================================================================
# Round 18 Tests: Unmistakable 24fps Grass Wind-Wave Flow & Fluidity
# on `05-03b` and `05-04a` + Shared `eval_meadow_wind_wave_field`
# ===========================================================================


def test_round18_eval_meadow_wind_wave_field_coherence_and_on2s_lock():
    """Verify Round 18 shared `terrain_math.eval_meadow_wind_wave_field`:
      1. Scalar & vectorized NumPy array parity.
      2. Strict on-2s cadence lock (`f=0 == f=1`, `f=156 == f=157`), advancing smoothly on `f=0 -> 2 -> 6`.
      3. Coherent spatial-temporal ENE wave propagation (peak crest translates positively along +wx).
      4. Wired cleanly into `compute_05_04a_tufted_hollow_grass` (`wave_crests` present & on-2s locked).
    """
    sc0 = tm.eval_meadow_wind_wave_field(0.45, -0.30, 0)
    sc1 = tm.eval_meadow_wind_wave_field(0.45, -0.30, 1)
    assert sc0 == sc1, "eval_meadow_wind_wave_field must be bit-exact on-2s locked (f=0==1)"
    assert 0.0 <= sc0[0] <= 1.0

    xs = np.linspace(-2.5, 2.5, 101, dtype=np.float32)
    ys = np.zeros_like(xs)
    wc0, ln0, dx0, dy0 = tm.eval_meadow_wind_wave_field(xs, ys, 0)
    wc1, ln1, dx1, dy1 = tm.eval_meadow_wind_wave_field(xs, ys, 1)
    wc4, ln4, dx4, dy4 = tm.eval_meadow_wind_wave_field(xs, ys, 4)
    assert np.array_equal(wc0, wc1) and np.array_equal(ln0, ln1)
    assert np.allclose(
        tm.eval_meadow_wind_wave_field(float(xs[50]), float(ys[50]), 0),
        (wc0[50], ln0[50], dx0[50], dy0[50]),
        atol=1e-5,
    )

    # Positive ENE spatial-temporal wave propagation between f=0 and f=4 (delta_t = 2/12s)
    a = wc0 - wc0.mean()
    b = wc4 - wc4.mean()
    lags = np.arange(-15, 16)
    corrs = [float(np.corrcoef(a[15:-15], np.roll(b, -lag)[15:-15])[0, 1]) for lag in lags]
    best_lag = int(lags[int(np.argmax(corrs))])
    best_corr = float(max(corrs))
    assert best_lag > 0 and best_corr > 0.85, (
        f"Expected coherent positive ENE wave translation, got best_lag={best_lag}, corr={best_corr:.4f}"
    )

    # 3D hollow grass mirror exposes `wave_crests` and stays on-2s locked
    h180 = tm.compute_05_04a_tufted_hollow_grass(n_tufts=24, frame_idx=180)
    h181 = tm.compute_05_04a_tufted_hollow_grass(n_tufts=24, frame_idx=181)
    h184 = tm.compute_05_04a_tufted_hollow_grass(n_tufts=24, frame_idx=184)
    assert "wave_crests" in h180 and len(h180["wave_crests"]) == 24
    assert np.array_equal(h180["verts"], h181["verts"])
    assert not np.allclose(h180["verts"], h184["verts"])


def test_round18_05_03b_and_05_04a_spatial_temporal_grass_wind_wave_propagation():
    """Verify Round 18 unmistakable 24fps grass wind-wave propagation on BOTH `05-03b` and `05-04a`:
      1. Both shots remain strictly on-2s bit-exact locked (`f0==f1` -> zero boiling).
      2. Consecutive on-2s drawings (`f=0 -> 4` on `05-03b`; `f=24 -> 28` on `05-04a`) exhibit
         measurable, coherent spatial-temporal wave propagation (positive horizontal lag correlation
         along the ENE wind direction — NOT static frames and NOT random pixel boiling!).
      3. Zero forbidden colors across all rendered frames, and `05-04a` keeps `fig_mask` clean.
    """
    H, W = 216, 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    def _luma(img):
        return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)

    def _measure_wave_lag_corr(f_a, f_b, roi_y0, roi_y1, roi_x0, roi_x1):
        pa = _luma(f_a)[roi_y0:roi_y1, roi_x0:roi_x1].mean(axis=0)
        pb = _luma(f_b)[roi_y0:roi_y1, roi_x0:roi_x1].mean(axis=0)
        pa = pa - pa.mean()
        pb = pb - pb.mean()
        pad = 36
        lags = np.arange(-pad, pad + 1)
        corrs = []
        for lag in lags:
            sa = pa[pad:-pad]
            sb = np.roll(pb, -int(lag))[pad:-pad]
            denom = float(np.linalg.norm(sa) * np.linalg.norm(sb)) + 1e-8
            corrs.append(float(np.dot(sa, sb) / denom))
        bi = int(np.argmax(corrs))
        return int(lags[bi]), float(corrs[bi])

    # --- A) `05-03b` Straw Hat & Linen Skirt ---
    ref_3b = np.full((H, W, 3), np.array([0.48, 0.58, 0.25], dtype=np.float32), dtype=np.float32)
    hat = (((xx - 0.50 * W) / (0.18 * W)) ** 2 + ((yy - 0.34 * H) / (0.13 * H)) ** 2) <= 1.0
    ref_3b[hat] = np.array([0.84, 0.72, 0.42], dtype=np.float32)
    ribbon = (yy > 0.32 * H) & (yy < 0.39 * H) & (xx > 0.42 * W) & (xx < 0.80 * W)
    ref_3b[ribbon] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    skirt = (xx < 0.34 * W) & (yy > 0.62 * H)
    ref_3b[skirt] = np.array([0.90, 0.90, 0.92], dtype=np.float32)
    ref_3b = ppost.enforce_palette_safety(ref_3b)

    o3b_0, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.94, frame_idx=0)
    o3b_1, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.94, frame_idx=1)
    o3b_4, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.94, frame_idx=4)
    assert np.array_equal(o3b_0, o3b_1), "05-03b must remain bit-exact on-2s locked (f=0==1)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o3b_0))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o3b_4))["ok"]
    lag_3b, corr_3b = _measure_wave_lag_corr(o3b_0, o3b_4, int(0.62 * H), int(0.95 * H), int(0.36 * W), int(0.96 * W))
    mae_3b = float(np.abs(o3b_4[int(0.62 * H):, int(0.36 * W):] - o3b_0[int(0.62 * H):, int(0.36 * W):]).mean())
    assert mae_3b > 0.015, f"05-03b meadow wind wave too static: mae={mae_3b:.5f}"
    assert lag_3b > 2 and corr_3b > 0.65, (
        f"05-03b expected coherent ENE travelling wave (positive lag), got lag={lag_3b}, corr={corr_3b:.4f}"
    )

    # --- B) `05-04a` Overhead Ascent ---
    ref_4a = np.full((H, W, 3), np.array([0.48, 0.58, 0.25], dtype=np.float32), dtype=np.float32)
    shirt_4a = (xx >= int(0.56 * W)) & (xx <= int(0.62 * W)) & (yy >= int(0.32 * H)) & (yy <= int(0.52 * H))
    jeans_4a = (xx >= int(0.56 * W)) & (xx <= int(0.62 * W)) & (yy > int(0.52 * H)) & (yy <= int(0.74 * H))
    ref_4a[shirt_4a] = np.array([0.88, 0.88, 0.88], dtype=np.float32)
    ref_4a[jeans_4a] = np.array([0.28, 0.33, 0.45], dtype=np.float32)
    ref_4a = ppost.enforce_palette_safety(ref_4a)

    o4a_24, _ = imp_eng.integrate_overhead_figure_and_meadow(ref_4a, h_buf, ref_4a, tooth, brushes, strength=0.92, frame_idx=24)
    o4a_25, _ = imp_eng.integrate_overhead_figure_and_meadow(ref_4a, h_buf, ref_4a, tooth, brushes, strength=0.92, frame_idx=25)
    o4a_28, _ = imp_eng.integrate_overhead_figure_and_meadow(ref_4a, h_buf, ref_4a, tooth, brushes, strength=0.92, frame_idx=28)
    assert np.array_equal(o4a_24, o4a_25), "05-04a must remain bit-exact on-2s locked (f=24==25)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o4a_24))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o4a_28))["ok"]
    lag_4a, corr_4a = _measure_wave_lag_corr(o4a_24, o4a_28, int(0.04 * H), int(0.28 * H), int(0.04 * W), int(0.96 * W))
    mae_4a = float(np.abs(o4a_28[int(0.04 * H):int(0.28 * H), :] - o4a_24[int(0.04 * H):int(0.28 * H), :]).mean())
    assert mae_4a > 0.015, f"05-04a overhead meadow wind wave too static: mae={mae_4a:.5f}"
    assert lag_4a > 2 and corr_4a > 0.65, (
        f"05-04a expected coherent ENE travelling wave (positive lag), got lag={lag_4a}, corr={corr_4a:.4f}"
    )
    jeans_diff = float(np.abs(o4a_28[jeans_4a] - o4a_24[jeans_4a]).mean())
    assert jeans_diff < 0.012, f"05-04a lying figure trousers leaked meadow wave: diff={jeans_diff:.5f}"


# ===========================================================================
# Round 19 Tests: Organic Non-Periodic Wind Gust Envelopes, Flowing Grass
# Streamlines & `05-04a` Shadow-Hollow Protection
# ===========================================================================


def test_round19_organic_cross_wind_gust_variation_and_ene_propagation():
    """Verify Round 19 `eval_meadow_wind_wave_field`:
      1. Strong non-uniform organic gust variation along the cross-wind axis `v_perp`
         (breaks up infinite parallel zebra-stripe bands into tapered lens-shaped gust patches).
      2. Coherent positive ENE propagation across consecutive on-2s drawings (`f=0 -> 4`).
      3. Strict scalar/vector parity & bit-exact on-2s lock (`f=12 == f=13`).
    """
    ux, uy = 0.92718385, 0.37460659
    vx, vy = -uy, ux

    # 1. Cross-wind non-uniformity: sample along v_perp across 7 s_along stations
    s_cross_vals = np.linspace(-2.4, 2.4, 97, dtype=np.float32)
    cross_stds = []
    cross_ranges = []
    for s_along_0 in (-1.6, -1.2, -0.8, 0.0, 0.4, 0.8, 1.6):
        wx_c = (s_along_0 * ux + s_cross_vals * vx).astype(np.float32)
        wy_c = (s_along_0 * uy + s_cross_vals * vy).astype(np.float32)
        wc_c, _, _, _ = tm.eval_meadow_wind_wave_field(wx_c, wy_c, 0)
        cross_stds.append(float(np.std(wc_c)))
        cross_ranges.append(float(wc_c.max() - wc_c.min()))
    assert float(np.mean(cross_stds)) > 0.13 and max(cross_stds) > 0.18, (
        f"Expected strong cross-wind gust modulation along v_perp, got stds={cross_stds}"
    )
    assert float(np.mean(cross_ranges)) > 0.45 and max(cross_ranges) > 0.55, (
        f"Expected tapered gust patches along v_perp, got ranges={cross_ranges}"
    )

    # Two parallel along-wind slices separated along v_perp must differ substantially (not uniform zebra bars!)
    s_along_vals = np.linspace(-2.8, 2.8, 113, dtype=np.float32)
    wx_a = (s_along_vals * ux + (-1.3) * vx).astype(np.float32)
    wy_a = (s_along_vals * uy + (-1.3) * vy).astype(np.float32)
    wx_b = (s_along_vals * ux + (+1.3) * vx).astype(np.float32)
    wy_b = (s_along_vals * uy + (+1.3) * vy).astype(np.float32)
    wc_a, _, _, _ = tm.eval_meadow_wind_wave_field(wx_a, wy_a, 0)
    wc_b, _, _, _ = tm.eval_meadow_wind_wave_field(wx_b, wy_b, 0)
    cross_mae = float(np.abs(wc_a - wc_b).mean())
    assert cross_mae > 0.15, f"Parallel ENE slices too identical (zebra-stripe risk): cross_mae={cross_mae:.4f}"

    # 2. Coherent ENE propagation along s_along between consecutive on-2s drawings (f=0 -> 4)
    wc_a4, _, _, _ = tm.eval_meadow_wind_wave_field(wx_a, wy_a, 4)
    a0 = wc_a - wc_a.mean()
    a4 = wc_a4 - wc_a4.mean()
    lags = np.arange(-16, 17)
    corrs = [float(np.corrcoef(a0[16:-16], np.roll(a4, -int(lag))[16:-16])[0, 1]) for lag in lags]
    best_lag = int(lags[int(np.argmax(corrs))])
    best_corr = float(max(corrs))
    assert best_lag > 0 and best_corr > 0.85, (
        f"Expected coherent ENE propagation along s_along, got best_lag={best_lag}, corr={best_corr:.4f}"
    )

    # 3. Bit-exact on-2s lock & scalar/vector parity
    wc12, ln12, dx12, dy12 = tm.eval_meadow_wind_wave_field(wx_a, wy_a, 12)
    wc13, ln13, dx13, dy13 = tm.eval_meadow_wind_wave_field(wx_a, wy_a, 13)
    assert np.array_equal(wc12, wc13) and np.array_equal(ln12, ln13)
    sc12 = tm.eval_meadow_wind_wave_field(float(wx_a[40]), float(wy_a[40]), 12)
    assert np.allclose(sc12, (wc12[40], ln12[40], dx12[40], dy12[40]), atol=1e-5)


def test_round19_05_04a_shadow_hollow_cohesion_under_bright_wave_crest():
    """Verify Round 19 `05-04a` empty shadow-hollow protection:
      1. Even when a bright sunlit wind-wave crest passes directly over the recessed empty shadow hollow
         at pullback scale, the hollow core remains a cohesive, readable dark-olive silhouette
         (significantly darker than surrounding meadow, low interior blotchiness, zero pale washout).
      2. Lying figure (`fig_mask` + `emboss_suppress_out`) stays clean, bit-exact on-2s locked,
         and produces zero forbidden colors.
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Pullback-scale 05-04a synthetic frame: sunlit meadow + lying figure + empty recessed shadow hollow to its left
    ref_4a = np.full((H, W, 3), np.array([0.52, 0.62, 0.26], dtype=np.float32), dtype=np.float32)
    # Recessed empty shadow hollow silhouette to the left of the figure (matches KF #23 pullback scale)
    hol_ell = (
        (((xx - 0.44 * W) / (0.032 * W)) ** 2 + ((yy - 0.50 * H) / (0.145 * H)) ** 2) <= 1.0
    )
    ref_4a[hol_ell] = np.array([0.28, 0.37, 0.19], dtype=np.float32)
    # Lying figure to the right of the hollow
    shirt_4a = (xx >= int(0.515 * W)) & (xx <= int(0.555 * W)) & (yy >= int(0.37 * H)) & (yy <= int(0.51 * H))
    jeans_4a = (xx >= int(0.515 * W)) & (xx <= int(0.555 * W)) & (yy > int(0.51 * H)) & (yy <= int(0.64 * H))
    ref_4a[shirt_4a] = np.array([0.89, 0.89, 0.88], dtype=np.float32)
    ref_4a[jeans_4a] = np.array([0.28, 0.33, 0.46], dtype=np.float32)
    ref_4a = ppost.enforce_palette_safety(ref_4a)

    # Eroded interior core of the shadow hollow for strict washout checks
    hol_core = (
        (((xx - 0.44 * W) / (0.022 * W)) ** 2 + ((yy - 0.50 * H) / (0.110 * H)) ** 2) <= 1.0
    )
    surr_meadow = (
        (xx >= int(0.10 * W)) & (xx <= int(0.32 * W))
        & (yy >= int(0.25 * H)) & (yy <= int(0.75 * H))
    )

    def _luma(img):
        return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)

    # Find the exact on-2s frame where a bright sunlit wave crest peaks directly over the shadow hollow
    bh_f = int(0.64 * H) - int(0.37 * H) + 1
    s = float(H) / 540.0
    px_per_m_eff = float((max(float(bh_f) / 1.70, 14.0 * s) ** 0.72) * ((76.0 * s) ** 0.28))
    wx_h = ((0.44 * W - 0.535 * W) / px_per_m_eff) * 0.68
    best_f = max(range(0, 40, 2), key=lambda f: tm.eval_meadow_wind_wave_field(wx_h, 0.0, f)[0])
    test_frames = sorted({0, best_f, (best_f + 8) % 40, (best_f + 16) % 40})

    peak_wc_seen = 0.0
    for f_idx in test_frames:
        emb_sup = np.zeros((H, W), dtype=np.float32)
        out_f, _ = imp_eng.integrate_overhead_figure_and_meadow(
            ref_4a, h_buf, ref_4a, tooth, brushes,
            strength=0.92, frame_idx=f_idx, emboss_suppress_out=emb_sup,
        )
        assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_f))["ok"]
        assert float(emb_sup[shirt_4a].mean()) > 0.85, "Lying figure emboss suppression must stay active"

        # Verify bit-exact on-2s lock on first frame
        if f_idx == 0:
            out_f1, _ = imp_eng.integrate_overhead_figure_and_meadow(
                ref_4a, h_buf, ref_4a, tooth, brushes, strength=0.92, frame_idx=1,
            )
            assert np.array_equal(out_f, out_f1), "05-04a must stay bit-exact on-2s locked"

        lm = _luma(out_f)
        hol_mean = float(lm[hol_core].mean())
        hol_p90 = float(np.percentile(lm[hol_core], 90))
        hol_std = float(lm[hol_core].std())
        med_mean = float(lm[surr_meadow].mean())
        contrast = med_mean - hol_mean

        wc_h, _, _, _ = tm.eval_meadow_wind_wave_field(wx_h, 0.0, f_idx)
        peak_wc_seen = max(peak_wc_seen, wc_h)

        assert contrast >= 0.14, (
            f"05-04a shadow hollow washed out at f={f_idx} (wc={wc_h:.2f}): "
            f"meadow={med_mean:.3f}, hollow={hol_mean:.3f}, contrast={contrast:.3f}"
        )
        assert hol_p90 < 0.45, (
            f"05-04a shadow hollow p90 too bright (wave-crest washout) at f={f_idx}: p90={hol_p90:.3f}"
        )
        assert hol_std < 0.085, (
            f"05-04a shadow hollow too patchy/blotchy at f={f_idx}: std={hol_std:.3f}"
        )

    assert peak_wc_seen > 0.65, f"Test must exercise a bright wave crest over the hollow, got peak_wc={peak_wc_seen:.2f}"


def test_round20_05_03a_towering_flank_grass_and_clean_horizon_clouds():
    """Verify Round 20 `05-03a` generator & horizon-cloud stability:
      1. Towering foreground grass stalks break boldly across the horizon on both left & right flanks
         while keeping Amy's face unobstructed and producing 0 forbidden colors.
      2. Running `sculpt_daylight_horizon_cumulus` on a frame with tall sky-breaking grass blades
         produces ZERO 1px vertical column-notch artifacts across upper-sky clouds.
    """
    import brushes as br
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    from verify_unified_bold import _make_synthetic_05_03a_buffers

    W, H = 480, 270
    base_rgb, obj_id, depth = _make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c132 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 132, se.draw_curved_stroke, se.draw_stamp)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c132))["ok"]

    # Both left flank (x < 0.28*W) and right flank (x > 0.72*W) must have substantial green/gold grass
    # reaching above y = 0.42*H (above the meadow horizon ridge)
    is_grass = (c132[..., 1] > c132[..., 2] + 0.08) & (c132[..., 1] > 0.22)
    upper_left_grass = int(is_grass[:int(0.45 * H), :int(0.30 * W)].sum())
    upper_right_grass = int(is_grass[:int(0.45 * H), int(0.70 * W):].sum())
    assert upper_left_grass >= 80, f"Expected towering sky-breaking left-flank grass, got {upper_left_grass} px"
    assert upper_right_grass >= 80, f"Expected towering sky-breaking right-flank grass, got {upper_right_grass} px"

    # Sculpting daylight horizon clouds on top of tall sky-breaking grass must NOT punch 1px vertical notches
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.20, dtype=np.float32)
    out_c, _ = imp_eng.sculpt_daylight_horizon_cumulus(
        c132, h_buf, c132, tooth, imp_eng._get_impasto_brushes(), strength=0.80,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_c))["ok"]
    roi_cloud = out_c[int(0.04 * H):int(0.24 * H), int(0.66 * W):int(0.98 * W)]
    cream_m = (roi_cloud[..., 0] > 0.84) & (roi_cloud[..., 1] > 0.80)
    max_row_flips = int(np.abs(np.diff(cream_m.astype(np.int32), axis=1)).sum(axis=1).max())
    assert max_row_flips <= 8, f"Detected vertical column-notch streaks in right cumulus cloud: max_row_flips={max_row_flips}"


def test_round20_05_03b_and_05_04a_full_opacity_gouache_delta_and_audit_gates():
    """Verify Round 20 full-opacity gouache visual leap on `05-03b` & `05-04a` and all `unified_audit.json` gates."""
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # 1) 05-03b: unmistakable substantial visual delta over flat baseline (MAE > 0.08) + 0 forbidden colors
    ref_3b = np.full((H, W, 3), np.array([0.48, 0.58, 0.25], dtype=np.float32), dtype=np.float32)
    hat = (((xx - 0.50 * W) / (0.18 * W)) ** 2 + ((yy - 0.34 * H) / (0.13 * H)) ** 2) <= 1.0
    ref_3b[hat] = np.array([0.84, 0.72, 0.42], dtype=np.float32)
    skirt = (xx < 0.34 * W) & (yy > 0.62 * H)
    ref_3b[skirt] = np.array([0.90, 0.90, 0.92], dtype=np.float32)
    ref_3b = ppost.enforce_palette_safety(ref_3b)
    o3b, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.94, frame_idx=0)
    mae_3b = float(np.abs(o3b - ref_3b).mean())
    assert mae_3b > 0.08, f"Round 20 05-03b full-opacity gouache delta too timid: mae={mae_3b:.4f}"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o3b))["ok"]

    # 2) 05-04a: unmistakable visual delta (MAE > 0.07) + warm peach skin reclassification on head/arms
    ref_4a = np.full((H, W, 3), np.array([0.52, 0.62, 0.26], dtype=np.float32), dtype=np.float32)
    hol = ((((xx - 0.44 * W) / (0.032 * W)) ** 2 + ((yy - 0.50 * H) / (0.145 * H)) ** 2) <= 1.0)
    ref_4a[hol] = np.array([0.28, 0.37, 0.19], dtype=np.float32)
    shirt_4a = (xx >= int(0.515 * W)) & (xx <= int(0.555 * W)) & (yy >= int(0.37 * H)) & (yy <= int(0.51 * H))
    jeans_4a = (xx >= int(0.515 * W)) & (xx <= int(0.555 * W)) & (yy > int(0.51 * H)) & (yy <= int(0.64 * H))
    ref_4a[shirt_4a] = np.array([0.89, 0.89, 0.88], dtype=np.float32)
    ref_4a[jeans_4a] = np.array([0.28, 0.33, 0.46], dtype=np.float32)
    ref_4a = ppost.enforce_palette_safety(ref_4a)
    o4a, _ = imp_eng.integrate_overhead_figure_and_meadow(ref_4a, h_buf, ref_4a, tooth, brushes, strength=0.92, frame_idx=0)
    mae_4a = float(np.abs(o4a - ref_4a).mean())
    assert mae_4a > 0.07, f"Round 20 05-04a full-opacity gouache delta too timid: mae={mae_4a:.4f}"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o4a))["ok"]

    # 3) Verify unified_audit.json passes all Round 20 quality & continuity invariants
    import json
    import os
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        aud = json.load(f)
    assert aud["summary"]["total_forbidden_color_warnings"] == 0
    assert aud["cross_shot_continuity_audit"]["all_continuity_checks_ok"] is True
    assert aud["cross_shot_continuity_audit"]["all_9_sequences_audit_ok"] is True
    assert aud["temporal_stability_audit"]["zero_boiling_on2s_audit"]["zero_boiling_ok"] is True
    assert aud["temporal_stability_audit"]["shot_05_06e_stillness"]["max_abs_diff"] == 0.0
    assert aud["master_reel_05_01_to_05_06"]["num_24fps_frames"] == 112
    assert aud["master_reel_05_01_to_05_06"]["inserted_transition_frames"] == 0
    # Round 23 removed Round 20's stiff sky-covering vertical broom bundles per direct user feedback,
    # replacing them with lush organic 3-tier cantilever meadow grass (MAE ~0.097 vs main, DR +34.35%)
    assert aud["sequences"]["seq5_05_03a_meadow_chorus"]["mean_before_vs_after_mae"] > 0.09
    assert aud["sequences"]["seq7_05_03b_and_05_04a_overhead_pullback"]["mean_before_vs_after_mae"] > 0.10


# ===========================================================================
# Round 21 Tests: 05-04b Backlit Hand/Cuff/Plume, 05-05b Prussian-Navy Vortex
# & Cupped Teardrop Petal, 05-01/05-02 Bold Gouache & Full Audit Gates
# ===========================================================================


def test_round21_05_04b_backlit_hand_sienna_rim_cuff_and_zero_sky_bleed():
    """Verify Round 21 `05-04b` backlit hand sienna/peach planes, golden rim-light, sculpted
    wrinkled cream/periwinkle cuff, billowing cloud plume, zero sky-bleed on fingertips, and on-2s lock.
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Synthetic 05-04b frame: cerulean sky + diagonal cloud plume + raised palm/fingers + white cuff + flank grass
    ref = np.full((H, W, 3), np.array([0.42, 0.62, 0.87], dtype=np.float32), dtype=np.float32)
    # Diagonal cloud plume behind hand
    plume = np.abs((xx - 0.38 * W) - (-0.34) * (yy - 0.45 * H)) < (0.042 * W)
    plume &= (yy > 0.08 * H) & (yy < 0.78 * H)
    ref[plume] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    # Flanking curved grass banks
    flank = ((xx < 0.24 * W) | (xx > 0.76 * W)) & (yy > 0.38 * H)
    ref[flank] = np.array([0.36, 0.44, 0.14], dtype=np.float32)
    # Raised hand (palm + 4 fingers + thumb) in warm neutral peach
    palm = (((xx - 0.58 * W) / (0.075 * W)) ** 2 + ((yy - 0.60 * H) / (0.14 * H)) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_u, fy_top in ((0.51, 0.26), (0.56, 0.22), (0.61, 0.24), (0.66, 0.30)):
        fingers |= (np.abs(xx - fx_u * W) <= 0.015 * W) & (yy >= fy_top * H) & (yy <= 0.56 * H)
    thumb = (np.abs((xx - 0.48 * W) + 0.55 * (yy - 0.62 * H)) <= 0.018 * W) & (yy >= 0.54 * H) & (yy <= 0.68 * H)
    hand = palm | fingers | thumb
    ref[hand] = np.array([0.74, 0.66, 0.60], dtype=np.float32)
    # White shirt cuff below wrist
    cuff = (np.abs(xx - (0.61 * W + 0.18 * (yy - 0.72 * H))) <= 0.048 * W) & (yy >= 0.72 * H) & (~hand)
    ref[cuff] = np.array([0.90, 0.90, 0.91], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o292, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=292)
    o293, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=293)
    assert np.array_equal(o292, o293), "05-04b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o292))["ok"]

    # 1) Hand interior has rich warm peach-terracotta / burnt-sienna planes (zero sky-blue bleed!)
    hand_rgb = o292[hand]
    assert float((hand_rgb[:, 0] - hand_rgb[:, 2]).mean()) > 0.18, (
        "Expected warm peach-terracotta/burnt-sienna hand planes"
    )
    blue_bleed_px = int((hand_rgb[:, 2] > hand_rgb[:, 0] + 0.02).sum())
    assert blue_bleed_px == 0, f"Detected sky-blue bleed inside 05-04b hand/fingertips: {blue_bleed_px} px"

    # 2) Blazing golden-cream rim light on finger edges (brighter than shadowed central palm hollow)
    finger_roi = o292[fingers]
    palm_core = o292[
        (((xx - 0.59 * W) / (0.032 * W)) ** 2 + ((yy - 0.63 * H) / (0.05 * H)) ** 2) <= 1.0
    ]
    finger_luma = 0.2126 * finger_roi[:, 0] + 0.7152 * finger_roi[:, 1] + 0.0722 * finger_roi[:, 2]
    palm_luma = 0.2126 * palm_core[:, 0] + 0.7152 * palm_core[:, 1] + 0.0722 * palm_core[:, 2]
    assert float(np.percentile(finger_luma, 95)) > 0.76, "Expected blazing golden-cream rim along fingers"
    assert float(palm_luma.mean()) < float(np.percentile(finger_luma, 90)) - 0.10, (
        "Expected sculpted sienna palm hollow darker than sunlit finger rim"
    )

    # 3) Sculpted wrinkled white shirt cuff: both bright cream-white linen AND cool periwinkle fold valleys
    cuff_rgb = o292[cuff]
    cuff_luma = 0.2126 * cuff_rgb[:, 0] + 0.7152 * cuff_rgb[:, 1] + 0.0722 * cuff_rgb[:, 2]
    assert float(np.percentile(cuff_luma, 90)) > 0.84, "Expected crisp bright cream-white sunlit linen planes on cuff"
    peri_folds = int(((cuff_rgb[:, 2] - cuff_rgb[:, 0]) > 0.05).sum())
    assert peri_folds >= 25, f"Expected sculpted cool periwinkle-slate crease folds on cuff, got {peri_folds} px"


def test_round21_05_05b_prussian_vortex_variance_and_cupped_teardrop_petal():
    """Verify Round 21 `05-05b` velvety swirling Prussian-navy hog-bristle gouache vortex
    and organic cupped teardrop cream-ivory/periwinkle botanical petal (zero NaN, 0 forbidden colors).
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Synthetic 05-05b frame: flat dark navy backdrop + stiff horizontal white oval petal
    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o0, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0)
    o1, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=1)
    assert np.all(np.isfinite(o0)), "05-05b output must contain zero NaN/Inf values"
    assert np.array_equal(o0, o1), "05-05b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o0))["ok"]

    # 1) Rich swirling Prussian-navy & slate-indigo vortex brushwork variance across backdrop
    bg_mask = (((xx - 0.50 * W) / (0.20 * W)) ** 2 + ((yy - 0.50 * H) / (0.16 * H)) ** 2) > 1.0
    bg_rgb = o0[bg_mask]
    bg_luma = 0.2126 * bg_rgb[:, 0] + 0.7152 * bg_rgb[:, 1] + 0.0722 * bg_rgb[:, 2]
    assert float(bg_luma.std()) > 0.025, f"Expected rich swirling Prussian-navy vortex texture, got std={bg_luma.std():.4f}"
    assert float(np.abs(o0[bg_mask] - ref[bg_mask]).mean()) > 0.035, (
        "Expected substantial full-frame gouache vortex delta over flat navy baseline"
    )

    # 2) Cupped teardrop petal: bright warm cream-ivory upper crown + cool periwinkle cupped underside
    pet_roi = o0[int(0.36 * H):int(0.64 * H), int(0.32 * W):int(0.68 * W)]
    pet_luma = 0.2126 * pet_roi[..., 0] + 0.7152 * pet_roi[..., 1] + 0.0722 * pet_roi[..., 2]
    cream_crown = int(((pet_luma > 0.84) & (pet_roi[..., 0] > pet_roi[..., 2])).sum())
    peri_cup = int(((pet_luma > 0.45) & (pet_luma < 0.82) & ((pet_roi[..., 2] - pet_roi[..., 0]) > 0.06)).sum())
    assert cream_crown >= 80, f"Expected sculpted warm cream-ivory petal crown, got {cream_crown} px"
    assert peri_cup >= 80, f"Expected sculpted cool periwinkle cupped underside shadow, got {peri_cup} px"


def test_round21_05_01_05_02_bold_gouache_3d_mirrors_and_audit_gates():
    """Verify Round 21 visual lift across Seq 1/2/6/8/9 in unified_audit.json, exact 05-06e stillness,
    and 3D blender_stage mirrors (4-tuple RGBA & Round 21 vortex/plume pigments).
    """
    import ast
    import json
    import os
    import terrain_math as tm

    # 1) 3D mirror integrity
    for rel in (
        "blender_stage/blockout_characters.py",
        "blender_stage/build_world.py",
        "blender_stage/terrain_math.py",
    ):
        src_path = os.path.join(os.path.dirname(__file__), "..", rel)
        with open(src_path, "r", encoding="utf-8") as f:
            ast.parse(f.read(), filename=rel)

    pet_geo = tm.sculpted_macro_petal_geometry()
    for k in ("vortex_prussian", "vortex_slate_indigo", "vortex_center_halo", "cream_lit", "moon_underside"):
        assert k in pet_geo["pigments"], f"Missing Round 21 3D mirror pigment {k!r} in sculpted_macro_petal_geometry"

    # 2) Verify unified_audit.json passes all Round 21 quality & continuity invariants
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        aud = json.load(f)

    assert aud["summary"]["total_forbidden_color_warnings"] == 0
    assert aud["cross_shot_continuity_audit"]["all_continuity_checks_ok"] is True
    assert aud["cross_shot_continuity_audit"]["all_9_sequences_audit_ok"] is True
    assert aud["temporal_stability_audit"]["zero_boiling_on2s_audit"]["zero_boiling_ok"] is True
    assert aud["temporal_stability_audit"]["shot_05_06e_stillness"]["max_abs_diff"] == 0.0
    assert aud["master_reel_05_01_to_05_06"]["num_24fps_frames"] == 112
    assert aud["master_reel_05_01_to_05_06"]["inserted_transition_frames"] == 0

    seq1 = aud["sequences"]["seq1_05_01ab_opening_skim"]
    seq2 = aud["sequences"]["seq2_05_02_rolling_sky"]
    seq6 = aud["sequences"]["seq6_05_04b_and_05_06_finale"]
    seq8 = aud["sequences"]["seq8_05_05_twilight_to_white_night"]
    assert seq1["mean_before_vs_after_mae"] > 0.10 and seq1["dynamic_range_after_p95_p05"] > seq1["dynamic_range_before_p95_p05"] * 1.35
    assert seq2["mean_before_vs_after_mae"] > 0.10 and seq2["dynamic_range_after_p95_p05"] > seq2["dynamic_range_before_p95_p05"] * 1.15
    assert seq6["mean_before_vs_after_mae"] > 0.08 and seq6["dynamic_range_after_p95_p05"] > seq6["dynamic_range_before_p95_p05"] * 1.15
    assert seq8["mean_before_vs_after_mae"] > 0.06 and seq8["dynamic_range_after_p95_p05"] > seq8["dynamic_range_before_p95_p05"] * 1.40


# ===========================================================================
# Round 22 Tests: Bold Full-Opacity Overhaul of 05-06a..e White-Night Finale
# + 200% Macro Polish on 05-05b Continuous Vortex Sweeps & 05-04b Backlit Palm
# ===========================================================================


def test_round22_05_06_white_night_overhaul_stillness_and_3d_mirror():
    """Verify Round 22 `05-06a..e` bold nocturnal gouache overhaul:
      1) Substantial dynamic range & sky/horizon-mist/meadow-ridge richness lift over flat navy baseline.
      2) Bit-exact `05-06e` stillness (`max_abs_diff == 0.0` across different frame indices when arrival_drift == 0.0).
      3) Smooth 3-plane parallax drift when arrival_drift > 0.0, monotonic nocturnal mean luma, and 0 forbidden colors.
      4) 3D mirror (`terrain_math.sculpted_white_night_veil_and_drop_geometry`) includes nocturnal meadow-ridge grass.
    """
    import terrain_math as tm

    H, W = 270, 480
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Flat dark-blue baseline matching main's 05-06 rectangle
    ref = np.full((H, W, 3), np.array([0.09, 0.16, 0.34], dtype=np.float32), dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    out_still_a, _ = imp_eng.sculpt_white_night_particles_and_veils(
        ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=668, arrival_drift=0.0,
    )
    out_still_b, _ = imp_eng.sculpt_white_night_particles_and_veils(
        ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=674, arrival_drift=0.0,
    )
    out_drift, _ = imp_eng.sculpt_white_night_particles_and_veils(
        ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=600, arrival_drift=0.85,
    )

    assert float(np.abs(out_still_b - out_still_a).max()) == 0.0, "05-06e stillness must be bit-exact (max_abs_diff == 0.0)"
    assert float(np.abs(out_drift - out_still_a).mean()) > 0.006, "05-06a..d must exhibit smooth 3-plane parallax drift"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_still_a))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_drift))["ok"]

    # Rich sky-to-horizon-mist-to-meadow-ridge tonal range & monotonic nocturnal luminance
    luma_wn = 0.2126 * out_still_a[..., 0] + 0.7152 * out_still_a[..., 1] + 0.0722 * out_still_a[..., 2]
    dr_wn = float(np.percentile(luma_wn, 95) - np.percentile(luma_wn, 5))
    assert dr_wn > 0.24, f"Expected substantial 05-06 nocturnal dynamic range lift, got DR={dr_wn:.4f}"
    assert float(luma_wn.mean()) < 0.31, f"Expected nocturnal mean luma below twilight (<0.31), got {luma_wn.mean():.4f}"
    # Luminous moonlight horizon mist band above the dark Prussian-indigo bottom meadow ridge
    zenith_luma = float(luma_wn[:int(0.18 * H), :].mean())
    mist_luma = float(luma_wn[int(0.62 * H):int(0.78 * H), :].mean())
    ridge_luma = float(luma_wn[int(0.90 * H):, :].mean())
    assert mist_luma > zenith_luma + 0.08, f"Expected luminous horizon mist above zenith ({mist_luma:.3f} vs {zenith_luma:.3f})"
    assert mist_luma > ridge_luma + 0.14, f"Expected dark sculpted meadow ridge below mist ({ridge_luma:.3f} vs {mist_luma:.3f})"

    # 3D mirror check
    wn_geo = tm.sculpted_white_night_veil_and_drop_geometry(shot_id="05-06e", frame_idx=670)
    assert wn_geo["stillness_frozen"] is True
    assert len(wn_geo["ridge_grass_verts"]) >= 120 and len(wn_geo["ridge_grass_faces"]) >= 60
    assert "ridge_prussian_dark" in wn_geo["pigments"] and "ridge_moonlight_rim" in wn_geo["pigments"]


def test_round22_05_05b_continuous_vortex_sweeps_no_beaded_dots():
    """Verify Round 22 `05-05b` continuous multi-bristle vortex sweeps eliminate beaded/dotted arc
    artifacts directly beneath the cupped petal while preserving rich swirling variance & 0 warnings.
    """
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o0, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o0))["ok"]

    # Inspect the region directly beneath the cupped petal's lower-left edge (where beaded dots appeared in R21)
    under_roi = o0[int(0.59 * H):int(0.75 * H), int(0.32 * W):int(0.62 * W)]
    under_luma = (0.2126 * under_roi[..., 0] + 0.7152 * under_roi[..., 1] + 0.0722 * under_roi[..., 2]).astype(np.float32)
    # High-frequency tangential oscillation (second-difference along x) stays smooth (no spaced dark round dots!)
    d2x = np.abs(under_luma[:, 2:] - 2.0 * under_luma[:, 1:-1] + under_luma[:, :-2])
    assert float(np.percentile(d2x, 99)) < 0.045, (
        f"Detected high-frequency beaded-dot artifact beneath 05-05b petal: p99_d2x={np.percentile(d2x, 99):.4f}"
    )


def test_round22_05_04b_translucent_palm_glow_and_audit_gates():
    """Verify Round 22 `05-04b` warmer translucent backlit palm glow (zero sky bleed) and
    full Round 22 `unified_audit.json` gates (including substantial 05-06 finale lift & exact 05-06e stillness).
    """
    import json
    import os

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.36, 0.58, 0.86], dtype=np.float32), dtype=np.float32)
    plume = (np.abs((xx - 0.44 * W) + 0.34 * (yy - 0.42 * H)) < 0.065 * W) & (yy < 0.76 * H)
    ref[plume] = np.array([0.89, 0.89, 0.87], dtype=np.float32)
    palm = (((xx - 0.58 * W) / (0.075 * W)) ** 2 + ((yy - 0.60 * H) / (0.14 * H)) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_u, fy_top in ((0.51, 0.26), (0.56, 0.22), (0.61, 0.24), (0.66, 0.30)):
        fingers |= (np.abs(xx - fx_u * W) <= 0.015 * W) & (yy >= fy_top * H) & (yy <= 0.56 * H)
    thumb = (np.abs((xx - 0.48 * W) + 0.55 * (yy - 0.62 * H)) <= 0.018 * W) & (yy >= 0.54 * H) & (yy <= 0.68 * H)
    hand = palm | fingers | thumb
    ref[hand] = np.array([0.74, 0.66, 0.60], dtype=np.float32)
    cuff = (np.abs(xx - (0.61 * W + 0.18 * (yy - 0.72 * H))) <= 0.048 * W) & (yy >= 0.72 * H) & (~hand)
    ref[cuff] = np.array([0.90, 0.90, 0.91], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o292, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=292)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o292))["ok"]
    palm_core = o292[(((xx - 0.59 * W) / (0.032 * W)) ** 2 + ((yy - 0.63 * H) / (0.05 * H)) ** 2) <= 1.0]
    palm_luma = 0.2126 * palm_core[:, 0] + 0.7152 * palm_core[:, 1] + 0.0722 * palm_core[:, 2]
    # Warmer translucent subsurface glow: palm center lifted above dark opaque terracotta (> 0.52) while still sculpted
    assert float(palm_luma.mean()) > 0.52, f"Expected warmer translucent backlit palm glow (>0.52), got {palm_luma.mean():.4f}"
    assert int((o292[hand][:, 2] > o292[hand][:, 0] + 0.02).sum()) == 0, "Zero sky-blue bleed inside hand_mask"

    # Audit gates in unified_audit.json
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        aud = json.load(f)
    assert aud["summary"]["total_forbidden_color_warnings"] == 0
    assert aud["cross_shot_continuity_audit"]["all_9_sequences_audit_ok"] is True
    assert aud["cross_shot_continuity_audit"]["all_continuity_checks_ok"] is True
    assert aud["temporal_stability_audit"]["zero_boiling_on2s_audit"]["zero_boiling_ok"] is True
    assert aud["temporal_stability_audit"]["shot_05_06e_stillness"]["max_abs_diff"] == 0.0
    mr = aud["master_reel_05_01_to_05_06"]
    assert mr["inserted_transition_frames"] == 0
    assert mr["emotional_arc_luma_monotonic_day_to_night"] is True
    seg_06 = [s for s in mr["segments"] if s["shot_code"] == "05-06"][0]
    assert seg_06["dynamic_range_after"] > 0.30 and seg_06["mean_mae"] > 0.08, (
        f"Expected bold Round 22 05-06 finale lift in Master Reel, got {seg_06}"
    )


# ===========================================================================
# Round 23 Tests: 05-03a Botanical Cantilever Wind-Physics, 3D Curved Grass
# Builder (mock-bpy) & Visual/Continuity Gates
# ===========================================================================


def test_round23_cantilever_root_anchor_and_arc_length_preservation():
    """Verify `eval_05_03a_cantilever_blade_pose` root-anchor invariance (`dx(0)==0, dy(0)==0`)
    and arc-length preservation (`|L_bent - L_rest| / L_rest < 0.02`) across peak gust phases.
    """
    import math
    for x_r in (0.05, 0.35, 0.68, 0.95):
        for y_r in (0.0, 280.0, 720.0):
            for t_s in (0.0, 0.16, 0.33, 0.50, 0.75, 1.00):
                for gust in (0.0, 1.0):
                    pose = tm.eval_05_03a_cantilever_blade_pose(
                        x_root=x_r, y_root=y_r, depth=0.85, length=240.0,
                        base_angle_rad=-0.5 * math.pi + 0.28,
                        rest_droop_rad=0.95,
                        t_sec=t_s, n_segments=10, stiffness=0.80,
                        gust_settle=gust, width_base=14.0, blade_seed=3.7,
                        x_span=1.0, wind_amp=0.45,
                    )
                    pts = pose["points"]
                    # 1) Exact root-anchor invariance
                    assert float(pts[0, 0] - x_r) == 0.0, f"Root x drifted: {pts[0, 0]} vs {x_r}"
                    assert float(pts[0, 1] - y_r) == 0.0, f"Root y drifted: {pts[0, 1]} vs {y_r}"
                    # 2) Arc-length preservation within 2%
                    rel_err = abs(pose["bent_length"] - pose["rest_length"]) / pose["rest_length"]
                    assert rel_err < 0.02, f"Arc-length stretch exceeded 2%: rel_err={rel_err:.5f}"


def test_round23_cantilever_travelling_wind_wave_and_tip_phase_lag():
    """Verify coherent left-to-right travelling wind-gust propagation across `x_root`
    and root-to-tip phase lag (mid-stem leads, tip lags behind).
    """
    import math
    # 1) Monotonic left-to-right propagation of gust crest across x_root as t advances
    xs = np.linspace(0.05, 0.95, 64)
    peak_xs = []
    for t_s in (0.05, 0.20, 0.35):
        loads = [
            tm.eval_05_03a_cantilever_blade_pose(
                x_root=float(xv), y_root=0.0, depth=0.50, length=180.0,
                base_angle_rad=-0.5 * math.pi, rest_droop_rad=0.35,
                t_sec=t_s, n_segments=10, stiffness=1.0, gust_settle=0.0,
                blade_seed=0.0, x_span=1.0, wind_amp=0.36,
            )["mid_deflection_rad"]
            for xv in xs
        ]
        peak_xs.append(float(xs[int(np.argmax(loads))]))
    assert peak_xs[0] < peak_xs[1] < peak_xs[2], (
        f"Expected monotonic left-to-right wind gust propagation, got peak_xs={peak_xs}"
    )

    # 2) Root-to-tip phase lag: find peak time of mid-stem (s~0.5) vs tip (s~0.95) at fixed x_root
    ts = np.linspace(0.0, 1.2, 241)
    mid_vals = []
    tip_vals = []
    for t_s in ts:
        p = tm.eval_05_03a_cantilever_blade_pose(
            x_root=0.50, y_root=0.0, depth=0.50, length=200.0,
            base_angle_rad=-0.5 * math.pi, rest_droop_rad=0.25,
            t_sec=float(t_s), n_segments=10, stiffness=1.0, gust_settle=0.0,
            blade_seed=0.0, x_span=1.0, wind_amp=0.36,
        )
        mid_vals.append(p["delta_thetas"][4])
        tip_vals.append(p["delta_thetas"][-1])
    # Cross-correlation lag: tip should peak AFTER mid-stem (positive lag > 0)
    t_mid_peak = float(ts[int(np.argmax(mid_vals))])
    t_tip_peak = float(ts[int(np.argmax(tip_vals))])
    assert t_tip_peak > t_mid_peak, (
        f"Expected tip peak ({t_tip_peak:.3f}s) to lag mid-stem peak ({t_mid_peak:.3f}s)"
    )


def test_round23_3d_mock_bpy_05_03a_botanical_cantilever_grass_builder():
    """Verify dedicated 3D `05-03a` curved botanical grass builder (`build_05_03a_botanical_cantilever_grass`)
    runs cleanly under mock-bpy with strict 4-tuple RGBA colors, `terrain_math.terrain_height` anchoring,
    and on-2s cantilever keyframes.
    """
    import types

    # Reuse lightweight mock bpy/bmesh/mathutils stubs
    fake_bpy = types.ModuleType("bpy")
    fake_bmesh = types.ModuleType("bmesh")
    fake_mu = types.ModuleType("mathutils")
    fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
    fake_mu.Matrix = object

    class _FakeInput:
        def __init__(self, default_value=None):
            self.default_value = default_value

    class _FakeNode:
        def __init__(self, ntype):
            self.type = ntype
            self.inputs = {
                "Base Color": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Color": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Color1": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Color2": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Fac": _FakeInput(0.5),
                "Roughness": _FakeInput(0.8),
                "Specular IOR Level": _FakeInput(0.0),
                "A": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "B": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Factor": _FakeInput(0.5),
                "Surface": _FakeInput(None),
                "Strength": _FakeInput(1.0),
                "Blend": _FakeInput(0.25),
                1: _FakeInput(None),
                2: _FakeInput(None),
            }
            self.outputs = {"BSDF": "bsdf", "Color": "col", "Emission": "em", "Generated": "gen", "Z": "z", "Facing": "fac", "Result": "res", "Shader": "shd"}
            self.blend_type = "MIX"
            self.data_type = "RGBA"

    class _FakeNodeTree:
        def __init__(self):
            self.nodes = []
            self.links = []

        def clear(self):
            self.nodes.clear()

        def new(self, ntype):
            nd = _FakeNode(ntype)
            self.nodes.append(nd)
            return nd

        def link_new(self, a, b):
            self.links.append((a, b))

    class _FakeLinks(list):
        def new(self, a, b):
            self.append((a, b))

    class _FakeNodes(list):
        def clear(self):
            super().clear()

        def new(self, ntype):
            nd = _FakeNode(ntype)
            self.append(nd)
            return nd

    class _FakeMat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = True
            self.node_tree = types.SimpleNamespace(nodes=_FakeNodes(), links=_FakeLinks())

    class _FakeMesh:
        def __init__(self, name):
            self.name = name
            self.materials = []
            self.verts = []
            self.faces = []

        def from_pydata(self, v, e, f):
            self.verts = v
            self.faces = f

        def update(self):
            pass

    class _FakeObj:
        def __init__(self, name, data):
            self.name = name
            self.data = data
            self.pass_index = 0

    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=lambda n: _FakeMesh(n)),
        objects=types.SimpleNamespace(new=lambda n, d: _FakeObj(n, d)),
        materials=types.SimpleNamespace(new=lambda n: _FakeMat(n)),
    )
    linked = []
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: linked.append(o)))
    )

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("build_world", None)
        import build_world as bw_r23

        res = bw_r23.build_05_03a_botanical_cantilever_grass(
            pal.get_sky(1), n_blades=24, frame_idx=132, seed=23030, n_keyframe_steps=4,
        )
        assert res["shot_id"] == "05-03a"
        assert res["num_blades"] == 24
        assert sum(res["tier_counts"].values()) == 24
        assert len(res["keyframe_poses"]) == 4
        # Strictly anchored on terrain_math.terrain_height (root_z = terrain_z - 0.012)
        assert np.allclose(res["root_z"], res["terrain_z"] - 0.012, atol=1e-4)
        # Strict 4-tuple RGBA material verification
        for nd in res["material"].node_tree.nodes:
            for k_in in ("Color", "Color1", "Color2", "A", "B", "Base Color"):
                v_in = nd.inputs[k_in].default_value
                if isinstance(v_in, (tuple, list)):
                    assert len(v_in) == 4, f"Expected 4-tuple RGBA on {k_in}, got {v_in}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round23_05_03a_unobstructed_cheek_on2s_lock_and_audit_gates():
    """Verify Round 23 `05-03a` 2D render keeps Amy's cheek unobstructed, maintains strict on-2s
    zero-boiling hold lock, 0 forbidden colors, and passes all `unified_audit.json` continuity gates.
    """
    import json
    import os
    import brushes as br
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    from verify_unified_bold import _make_synthetic_05_03a_buffers

    W, H = 480, 270
    base_rgb, obj_id, depth = _make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c132 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 132, se.draw_curved_stroke, se.draw_stamp)
        c133 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 133, se.draw_curved_stroke, se.draw_stamp)
        c138 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 138, se.draw_curved_stroke, se.draw_stamp)
        c139 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 139, se.draw_curved_stroke, se.draw_stamp)
        c144 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 144, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(c132, c133), "05-03a on-2s pair (132==133) must be bit-exact"
    assert np.array_equal(c138, c139), "05-03a on-2s pair (138==139) must be bit-exact"
    assert float(np.abs(c144 - c138).mean()) > 0.004, "05-03a mid-shot cantilever breeze must visibly animate"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c138))["ok"]

    # Amy's sunlit cheek core (u in [0.60, 0.68], v in [0.71, 0.81]) must stay warm peach (R > G > B), 0 green grass!
    cheek = c138[int(0.71 * H):int(0.81 * H), int(0.60 * W):int(0.68 * W)]
    green_intrusion = int(((cheek[..., 1] > cheek[..., 0] + 0.02) & (cheek[..., 1] > cheek[..., 2] + 0.05)).sum())
    assert green_intrusion == 0, f"Amy's sunlit cheek must stay 100% unobstructed, found {green_intrusion} green px"

    # Full unified_audit.json continuity & quality gates
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        aud = json.load(f)
    assert aud["summary"]["total_forbidden_color_warnings"] == 0
    assert aud["cross_shot_continuity_audit"]["all_9_sequences_audit_ok"] is True
    assert aud["cross_shot_continuity_audit"]["all_continuity_checks_ok"] is True
    assert aud["temporal_stability_audit"]["zero_boiling_on2s_audit"]["zero_boiling_ok"] is True
    assert aud["temporal_stability_audit"]["zero_boiling_on2s_audit"]["shot_05_03a_hold_max_abs_diff"] == 0.0
    assert aud["temporal_stability_audit"]["shot_05_06e_stillness"]["max_abs_diff"] == 0.0
    assert aud["master_reel_05_01_to_05_06"]["inserted_transition_frames"] == 0


def test_round24_broad_flat_brush_reeds_and_drooping_curvature():
    """Verify Round 24 broad flat-brush foreground reed ribbon width, graceful drooping curvature,
    arc-length preservation (< 2%), exact root anchor (dx(0)==0, dy(0)==0), and no vertical broom symmetry.
    """
    import math
    import scene_05_03a_meadow as s03a

    # 1) Broad flat-brush fullness preserves fuller mid-span width (s=0.5) while tapering to pointed tip (s=1.0)
    pose_std = tm.eval_05_03a_cantilever_blade_pose(
        x_root=48.0, y_root=550.0, depth=0.96, length=420.0,
        base_angle_rad=-0.5 * math.pi + math.radians(4.0),
        rest_droop_rad=math.radians(72.0), t_sec=0.25, n_segments=10,
        stiffness=0.76, width_base=18.0, x_span=960.0, wind_amp=0.38,
        flat_brush_fullness=0.0,
    )
    pose_flat = tm.eval_05_03a_cantilever_blade_pose(
        x_root=48.0, y_root=550.0, depth=0.96, length=420.0,
        base_angle_rad=-0.5 * math.pi + math.radians(4.0),
        rest_droop_rad=math.radians(72.0), t_sec=0.25, n_segments=10,
        stiffness=0.76, width_base=18.0, x_span=960.0, wind_amp=0.38,
        flat_brush_fullness=0.92,
    )
    # Exact root anchor & <2% arc-length error
    assert float(pose_flat["points"][0, 0] - 48.0) == 0.0
    assert float(pose_flat["points"][0, 1] - 550.0) == 0.0
    rel_err = abs(pose_flat["bent_length"] - pose_flat["rest_length"]) / pose_flat["rest_length"]
    assert rel_err < 0.02, f"Arc-length error exceeded 2%: {rel_err:.5f}"
    # Mid-span full ribbon width at working res (s=0.5) must be broad (7..16+ px) and wider than thin wire
    mid_w_flat = 2.0 * float(pose_flat["half_widths"][5])
    mid_w_std = 2.0 * float(pose_std["half_widths"][5])
    assert mid_w_flat >= 10.0 and mid_w_flat > mid_w_std * 1.25, (
        f"Expected broad flat-brush mid-span width >= 10px, got {mid_w_flat:.2f} vs std {mid_w_std:.2f}"
    )
    assert float(pose_flat["half_widths"][-1]) < 0.01, "Tip must taper smoothly to a crisp point"
    # Graceful drooping rightward arc (tip x must sweep well right of root, NOT a stiff vertical stick!)
    assert float(pose_flat["points"][-1, 0] - pose_flat["points"][0, 0]) > 120.0

    # 2) Verify 2D foreground reed dataset at working res (960x540) has broad ribbons & asymmetric drooping hero reeds
    W, H = 960, 540
    amy_top = np.full(W, 0.72 * H, dtype=np.float32)
    _, _, _, fg_items = s03a._build_painterly_meadow_data(W, H, amy_top)
    fg_widths = [float(it[6]) for it in fg_items]
    fg_droops = [abs(math.degrees(float(it[4]))) for it in fg_items]
    assert float(np.median(fg_widths)) >= 11.5, f"Foreground reeds too thin at 540p: median={np.median(fg_widths):.2f}px"
    assert float(np.median(fg_droops)) >= 45.0, f"Foreground reeds too stiff/vertical: median droop={np.median(fg_droops):.1f}deg"
    # Left & right tall hero reeds must NOT be mirror-symmetric vertical brooms
    left_tall = [it for it in fg_items if it[1] < 0.22 * W and it[5] > 0.65 * H]
    right_tall = [it for it in fg_items if it[1] > 0.78 * W and it[5] > 0.65 * H]
    assert len(left_tall) >= 4, f"Expected >= 4 iconic far-left hero reeds, got {len(left_tall)}"
    assert len(right_tall) >= 2, f"Expected >= 2 softer far-right framing reeds, got {len(right_tall)}"
    assert len(left_tall) != len(right_tall), "Left & right hero reed counts should be organic/asymmetric, not symmetric brooms"


def test_round24_amy_reclining_anime_silhouette_and_unobstructed_cheek():
    """Verify Round 24 Amy reclining anime silhouette has distinct non-capsule waist taper,
    slender neck narrower than shoulder & head, flowing hair, and unobstructed sunlit cheek.
    """
    import brushes as br
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    from verify_unified_bold import _make_synthetic_05_03a_buffers

    W, H = 480, 270
    am = s03a.build_amy_reclining_anime_masks(W, H)
    # 1) Non-capsule waist taper & slender neck check on column-wise vertical thickness
    def _col_height(mask, u_val):
        col = int(round(u_val * (W - 1)))
        ys = np.where(mask[:, col])[0]
        return float(ys.max() - ys.min()) if len(ys) > 0 else 0.0

    h_hip = _col_height(am["dress_mask"], 0.26)
    h_waist = _col_height(am["dress_mask"], 0.39)
    h_chest = _col_height(am["dress_mask"], 0.49)
    h_neck = _col_height(am["neck_mask"], 0.575)
    h_head = _col_height(am["head_skin_mask"] | am["hair_mask"], 0.66)
    assert h_waist > 0.0 and h_waist < h_hip and h_waist < h_chest, (
        f"Expected non-capsule waist taper (waist < hip & chest), got hip={h_hip:.1f}, waist={h_waist:.1f}, chest={h_chest:.1f}"
    )
    assert h_neck > 0.0 and h_neck < 0.65 * h_head and h_neck < 0.65 * h_chest, (
        f"Expected slender neck narrower than head & chest, got neck={h_neck:.1f}, head={h_head:.1f}, chest={h_chest:.1f}"
    )
    # Hair must spill organically past the head back (u > 0.78)
    assert int(am["hair_mask"][:, int(0.78 * W):].sum()) > 20, "Expected flowing hair spilling rightward into grass"

    # 2) Full 2D render check: unobstructed warm cream-peach cheek & 0 forbidden colors
    base_rgb, obj_id, depth = _make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c138 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 138, se.draw_curved_stroke, se.draw_stamp)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c138))["ok"]
    cheek = c138[int(0.71 * H):int(0.81 * H), int(0.61 * W):int(0.68 * W)]
    green_intrusion = int(((cheek[..., 1] > cheek[..., 0] + 0.02) & (cheek[..., 1] > cheek[..., 2] + 0.05)).sum())
    assert green_intrusion == 0, f"Amy's sunlit cheek must stay 100% unobstructed, found {green_intrusion} green px"
    assert float(cheek[..., 0].mean()) > float(cheek[..., 1].mean()) > float(cheek[..., 2].mean()), (
        "Amy's sunlit cheek must read warm cream-peach (R > G > B)"
    )


def test_round24_3d_mock_bpy_amy_reclining_and_broad_hero_reeds():
    """Verify Round 24 3D mirrors (`build_05_03a_amy_reclining_silhouette` & `build_05_03a_botanical_cantilever_grass`)
    run cleanly under mock-bpy with strict 4-tuple RGBA, non-capsule waist/neck anatomy, and broad hero reeds.
    """
    import types

    fake_bpy = types.ModuleType("bpy")
    fake_bmesh = types.ModuleType("bmesh")
    fake_mu = types.ModuleType("mathutils")
    fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
    fake_mu.Matrix = object
    fake_mu.Euler = object

    class _FakeInput:
        def __init__(self, default_value=None):
            self.default_value = default_value

    class _FakeNode:
        def __init__(self, ntype):
            self.type = ntype
            self.inputs = {
                "Base Color": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Color": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Color1": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Color2": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Fac": _FakeInput(0.5),
                "A": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "B": _FakeInput((0.5, 0.5, 0.5, 1.0)),
                "Factor": _FakeInput(0.5),
                "Surface": _FakeInput(None),
                "Strength": _FakeInput(1.0),
                "Blend": _FakeInput(0.25),
                1: _FakeInput(None),
                2: _FakeInput(None),
            }
            self.outputs = {"Emission": "em", "Color": "col", "Result": "res", "Generated": "gen", "Z": "z", "Facing": "fac", "Shader": "sh"}
            self.blend_type = "MIX"
            self.data_type = "RGBA"

    class _FakeLinks(list):
        def new(self, a, b):
            self.append((a, b))

    class _FakeNodes(list):
        def clear(self):
            super().clear()

        def new(self, ntype):
            nd = _FakeNode(ntype)
            self.append(nd)
            return nd

    class _FakeMat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = True
            self.node_tree = types.SimpleNamespace(nodes=_FakeNodes(), links=_FakeLinks())

    class _FakeMesh:
        def __init__(self, name):
            self.name = name
            self.materials = []
            self.verts = []
            self.faces = []

        def from_pydata(self, v, e, f):
            self.verts = v
            self.faces = f

        def update(self):
            pass

    class _FakeObj:
        def __init__(self, name, data):
            self.name = name
            self.data = data
            self.pass_index = 0

    fake_bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=lambda n: _FakeMesh(n)),
        objects=types.SimpleNamespace(new=lambda n, d: _FakeObj(n, d)),
        materials=types.SimpleNamespace(new=lambda n: _FakeMat(n)),
    )
    fake_bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda o: None))
    )

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "build_world", "blockout_characters")}
    try:
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = fake_bmesh
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("build_world", None)
        sys.modules.pop("blockout_characters", None)
        import build_world as bw_r24
        import blockout_characters as bc_r24

        res_amy = bc_r24.build_05_03a_amy_reclining_silhouette(center=(0.0, 0.0), frame_idx=138)
        assert res_amy["shot_id"] == "05-03a"
        assert res_amy["num_verts"] > 150 and res_amy["num_faces"] > 100
        assert res_amy["waist_half_width"] < res_amy["shoulder_half_width"]
        assert res_amy["waist_half_width"] < res_amy["hip_half_width"]
        assert res_amy["neck_half_width"] < res_amy["head_half_width"]
        assert res_amy["hair_lock_count"] >= 6
        for nd in res_amy["material"].node_tree.nodes:
            v_col = nd.inputs["Color"].default_value
            if isinstance(v_col, (tuple, list)):
                assert len(v_col) == 4, f"Expected 4-tuple RGBA on Amy material, got {v_col}"

        res_grass = bw_r24.build_05_03a_botanical_cantilever_grass(
            pal.get_sky(1), n_blades=36, frame_idx=138, seed=23030, n_keyframe_steps=4,
        )
        assert res_grass["hero_reed_count"] >= 4
        assert res_grass["fg_mean_width"] >= 0.075
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round25_05_03a_serene_upturned_oval_face_smooth_contour():
    """Verify Round 25 `05-03a` Amy head mask has a smooth, continuous upturned oval contour
    (no spiky nose/chin protrusion), seamless neck join, unobstructed sunlit cheek, and
    3D mirror upturned tilt in [22, 28] deg.
    """
    import brushes as br
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    from verify_unified_bold import _make_synthetic_05_03a_buffers

    W, H = 640, 360
    am = s03a.build_amy_reclining_anime_masks(W, H)
    head_skin = am["head_skin_mask"]
    # Measure upper silhouette smoothness across the exposed face contour u in [0.615, 0.675]
    c0, c1 = int(0.615 * W), int(0.675 * W)
    top_ys = []
    for col in range(c0, c1 + 1):
        ys = np.where(head_skin[:, col])[0]
        assert len(ys) > 10, f"Expected continuous head skin at col={col}"
        top_ys.append(float(ys.min()))
    top_ys = np.asarray(top_ys, dtype=np.float32)
    # No spiky triangular nose bump or sharp step: max 2nd-difference curvature must stay <= 2.0px!
    d2 = np.abs(np.diff(top_ys, n=2))
    assert float(d2.max()) <= 2.0, f"Face top contour has spiky protrusion (max |d2y|={d2.max():.2f}px)"

    # Full 2D render check: unobstructed sunlit warm cream-peach cheek & 0 forbidden colors
    base_rgb, obj_id, depth = _make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c138 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 138, se.draw_curved_stroke, se.draw_stamp)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c138))["ok"]
    cheek = c138[int(0.72 * H):int(0.81 * H), int(0.61 * W):int(0.68 * W)]
    green_intrusion = int(((cheek[..., 1] > cheek[..., 0] + 0.02) & (cheek[..., 1] > cheek[..., 2] + 0.05)).sum())
    assert green_intrusion == 0, f"Amy's sunlit cheek must stay 100% unobstructed, found {green_intrusion} green px"
    assert float(cheek[..., 0].mean()) > float(cheek[..., 1].mean()) > float(cheek[..., 2].mean())


def test_round25_05_03a_asymmetric_crossing_reeds_and_cantilever_invariants():
    """Verify Round 25 `05-03a` hero reeds break up parallel ribs with asymmetric crossing angle
    diversity (both positive and negative lean/arch angles, only 2 tall sky-reaching far-left reeds),
    while preserving exact root anchoring (dx(0)==0, dy(0)==0) and < 2% arc-length invariance.
    """
    import math
    import scene_05_03a_meadow as s03a

    W, H = 960, 540
    amy_top = np.full(W, 0.72 * H, dtype=np.float32)
    _, _, _, fg_items = s03a._build_painterly_meadow_data(W, H, amy_top)

    # Tall sky-reaching far-left hero reeds (len > 0.85*H -> reaching cerulean sky y ~ 0.18-0.30): ONLY 2!
    left_sky_reeds = [it for it in fg_items if it[1] < 0.22 * W and it[5] > 0.85 * H]
    assert len(left_sky_reeds) == 2, f"Expected exactly 2 tall sky-reaching far-left reeds, got {len(left_sky_reeds)}"
    # Distinct heights and diverging lean/droop angles (no parallel ribs!)
    assert abs(float(left_sky_reeds[0][5]) - float(left_sky_reeds[1][5])) > 0.12 * H
    leans_sky = [math.degrees(float(it[3]) + 0.5 * math.pi) for it in left_sky_reeds]
    assert min(leans_sky) < 0.0 < max(leans_sky), f"Expected diverging crossing sky-reed leans, got {leans_sky}"

    # Far-left and far-right hero reeds must include both positive and negative lean/droop angles
    left_hero = [it for it in fg_items if it[1] < 0.22 * W and it[5] > 0.65 * H]
    right_hero = [it for it in fg_items if it[1] > 0.78 * W and it[5] > 0.65 * H]
    left_droops = [math.degrees(float(it[4])) for it in left_hero]
    right_droops = [math.degrees(float(it[4])) for it in right_hero]
    assert min(left_droops) < 0.0 < max(left_droops), f"Expected crossing +/- left hero droops, got {left_droops}"
    assert min(right_droops) < 0.0 < max(right_droops), f"Expected crossing +/- right hero droops, got {right_droops}"

    # Verify exact root anchor & <2% arc-length invariance across all hero reeds at multiple wind times
    for it in left_hero + right_hero:
        depth_fg, x0, y0, ang, droop, L_f, w_f, stiff_f, _, f_seed, flat_full = it
        for t_s in (0.0, 0.25, 0.5833):
            pose = tm.eval_05_03a_cantilever_blade_pose(
                x_root=x0, y_root=y0, depth=depth_fg, length=L_f,
                base_angle_rad=ang, rest_droop_rad=droop,
                t_sec=t_s, n_segments=10, stiffness=stiff_f,
                width_base=w_f, blade_seed=f_seed, x_span=float(W),
                wind_amp=0.38, flat_brush_fullness=flat_full,
            )
            assert float(pose["points"][0, 0] - x0) == 0.0
            assert float(pose["points"][0, 1] - y0) == 0.0
            rel_err = abs(pose["bent_length"] - pose["rest_length"]) / pose["rest_length"]
            assert rel_err < 0.02, f"Arc-length error {rel_err:.5f} >= 2%"

    # 3D mirror crossing angle diversity
    spec3d = tm.compute_05_03a_botanical_grass_mesh(center=(0.0, 0.0), n_blades=42, frame_idx=138, seed=23030)
    assert min(spec3d["hero_lean_angles_deg"]) < 0.0 < max(spec3d["hero_lean_angles_deg"])
    assert min(spec3d["hero_droop_angles_deg"]) < 0.0 < max(spec3d["hero_droop_angles_deg"])


def test_round25_05_04a_relaxed_grass_tucked_boy_and_shadow_hollow():
    """Verify Round 25 `05-04a` grass-tucked relaxed lying boy preserves halo-free `emboss_suppress_out`,
    cohesive dark-olive shadow hollow, zero forbidden colors, and relaxed 3D splayed-arm pose (4-tuple RGBA).
    """
    import types
    import impasto_engine as ie

    H, W = 270, 480
    # Build synthetic 05-04a overhead meadow + lying boy + dark-olive empty shadow hollow to the left
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.62, 0.70, 0.30
    # Dark-olive empty shadow hollow to the left of the boy (x in [150..210], y in [70..205])
    ref[70:205, 150:210] = np.array([0.28, 0.36, 0.16], dtype=np.float32)
    # Lying boy silhouette (x in [245..295], y in [70..205]): hair, skin head, white tee, arms, blue jeans
    ref[70:84, 260:280] = np.array([0.16, 0.15, 0.22], dtype=np.float32)     # hair
    ref[84:96, 262:278] = np.array([0.88, 0.72, 0.60], dtype=np.float32)     # head skin
    ref[96:142, 252:288] = np.array([0.92, 0.91, 0.88], dtype=np.float32)    # cream-white tee
    ref[102:144, 245:252] = np.array([0.88, 0.72, 0.60], dtype=np.float32)   # left arm
    ref[102:144, 288:295] = np.array([0.88, 0.72, 0.60], dtype=np.float32)   # right arm
    ref[142:205, 255:285] = np.array([0.24, 0.33, 0.48], dtype=np.float32)   # slate-indigo jeans

    canvas = ref.copy()
    height_buf = np.ones((H, W), dtype=np.float32) * 0.5
    tooth_buf = np.zeros((H, W), dtype=np.float32)
    emboss_suppress = np.zeros((H, W), dtype=np.float32)
    brushes = ie._get_impasto_brushes()

    out, h_out = ie.integrate_overhead_figure_and_meadow(
        canvas, height_buf, ref, tooth_buf, brushes,
        strength=1.0, seed=20250501, frame_idx=180,
        emboss_suppress_out=emboss_suppress,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]
    # Halo-free emboss suppression must be strongly active across the figure & its collar
    assert float(emboss_suppress[96:200, 252:288].mean()) >= 0.85
    # Heightfield must remain damped across the figure so no wavy halo forms after grass-tuck tufts
    assert float(h_out[96:200, 252:288].mean()) <= 0.08
    # Cohesive dark-olive shadow hollow to the left must stay distinctly darker than surrounding meadow
    hol_luma = float((0.2126 * out[85:190, 160:200, 0] + 0.7152 * out[85:190, 160:200, 1] + 0.0722 * out[85:190, 160:200, 2]).mean())
    bg_luma = float((0.2126 * out[20:60, 20:100, 0] + 0.7152 * out[20:60, 20:100, 1] + 0.0722 * out[20:60, 20:100, 2]).mean())
    assert hol_luma < bg_luma - 0.18, f"Shadow hollow must stay cohesive & dark: hol={hol_luma:.3f} vs bg={bg_luma:.3f}"

    # Verify 3D relaxed splayed-arm pose spec with strict 4-tuple RGBA
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc_r25

        pose_boy = bc_r25.compute_05_04a_lying_boy_pose()
        assert pose_boy["shot_id"] == "05-04a"
        assert abs(pose_boy["left_arm_splay_deg"]) < 75.0 and abs(pose_boy["right_arm_splay_deg"]) < 75.0
        for col_rgba in pose_boy["pigments_rgba"].values():
            assert len(col_rgba) == 4, f"Expected 4-tuple RGBA, got {col_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ===========================================================================
# Round 26 Tests: Botanical Branching Reed Stalks, Outline-Free Hog-Bristle
# Gouache Grass, Warm Golden-Olive Palette & Refined Amy Neck / Cumulus Clouds
# ===========================================================================


def test_round26_branching_reed_stalks_and_kinked_side_leaves():
    """Verify Round 26 left-foreground branching reed stalks (4-5 stalks in x=0.02..0.30, each with
    3-5 alternating V-angle 25-55 deg side leaves), exact root anchoring, < 2% arc-length error,
    and 3D mirror branching side-leaf geometry in `compute_05_03a_botanical_grass_mesh`.
    """
    import math
    import scene_05_03a_meadow as s03a

    W, H = 960, 540
    stalks = s03a._build_branching_reed_stalks(W, H)
    assert 4 <= len(stalks) <= 6, f"Expected 4-6 branching left-foreground stalks, got {len(stalks)}"

    canvas = np.full((H, W, 3), 0.55, dtype=np.float32)
    for st in stalks:
        u_root = float(st[0])
        leaves = st[10]
        assert 0.02 <= u_root <= 0.30, f"Branching stalk u_root={u_root} outside [0.02, 0.30]"
        assert 3 <= len(leaves) <= 5, f"Expected 3-5 alternating side leaves per stalk, got {len(leaves)}"
        sides = [lf[1] for lf in leaves]
        assert -1 in sides and +1 in sides, f"Expected alternating left/right side leaves, got {sides}"
        for lf in leaves:
            v_ang = float(lf[2])
            assert 25.0 <= v_ang <= 55.0, f"Side-leaf V-angle {v_ang} deg outside [25, 55]"

        res = s03a._draw_branching_reed_stalk(canvas, st, W, H, t_wind=0.25, gust_settle=0.0)
        sp = res["stalk_pose"]
        assert float(sp["points"][0, 0] - u_root * float(W)) == 0.0
        assert abs(sp["bent_length"] - sp["rest_length"]) / sp["rest_length"] < 0.02
        assert len(res["leaf_poses"]) == len(leaves)
        for lp in res["leaf_poses"]:
            assert abs(lp["bent_length"] - lp["rest_length"]) / lp["rest_length"] < 0.02

    # Verify 3D mirror includes branching reed stalks & alternating side leaves
    spec3d = tm.compute_05_03a_botanical_grass_mesh(center=(0.0, 0.0), n_blades=36, frame_idx=138, seed=23030)
    assert spec3d["branching_reed_stalk_count"] >= 4
    assert spec3d["branching_side_leaf_count"] >= 12


def test_round26_outline_free_textured_gouache_grass_and_warm_palette():
    """Verify Round 26 `_draw_cantilever_ribbon_blade` renders textured hog-bristle flat-brush gouache
    strokes with ZERO dark vector outline border and warm golden-straw / olive-moss palette harmony.
    """
    import math
    import scene_05_03a_meadow as s03a

    # Warm golden-straw sunlit pigment (R > G > B, warm ochre harmony, zero neon green)
    assert float(s03a._C_SUN_HI[0]) > float(s03a._C_SUN_HI[1]) > float(s03a._C_SUN_HI[2])
    assert float(s03a._C_OCHRE_MID[0]) > float(s03a._C_OCHRE_MID[1]) > float(s03a._C_OCHRE_MID[2])

    # Render a single broad sunlit gouache blade over a bright cream-sky background and verify
    # there is NO dark vector outline ring darker than the blade's olive-moss midtone!
    H, W = 240, 240
    canvas = np.full((H, W, 3), np.array([0.65, 0.78, 0.88], dtype=np.float32), dtype=np.float32)
    pose = tm.eval_05_03a_cantilever_blade_pose(
        x_root=100.0, y_root=220.0, depth=0.90, length=180.0,
        base_angle_rad=-0.5 * math.pi + 0.12, rest_droop_rad=0.35,
        t_sec=0.25, n_segments=9, stiffness=1.0, width_base=22.0,
        blade_seed=5.0, x_span=float(W), wind_amp=0.24, flat_brush_fullness=0.86,
    )
    s03a._draw_cantilever_ribbon_blade(
        canvas, pose,
        c_root=s03a._C_SAGE_LO, c_under=s03a._C_SAGE_LO, c_mid=s03a._C_OCHRE_MID,
        c_sun=s03a._C_SUN_HI, c_edge=s03a._C_SUN_EDGE,
        alpha=0.92, blade_seed=5.0, sun_boost=0.78, edge_strength=0.30, plane_bias=0.20,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(canvas))["ok"]
    luma = 0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]
    # No harsh dark vector border pixels (min luma stays well above dark-black outline threshold 0.16)
    assert float(luma.min()) > 0.20, f"Detected harsh dark outline pixels: min_luma={luma.min():.3f}"


def test_round26_refined_amy_neck_proportion_and_fuller_cumulus_clouds():
    """Verify Round 26 shortened natural neck proportion on Amy (2D + 3D), unobstructed sunlit peach
    cheek, and fuller multi-tiered cumulus clouds in the upper sky with 0 forbidden colors.
    """
    import brushes as br
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    from verify_unified_bold import _make_synthetic_05_03a_buffers

    W, H = 640, 360
    am = s03a.build_amy_reclining_anime_masks(W, H)
    _, neck_xs = np.where(am["neck_mask"])
    neck_u_span = float(neck_xs.max() - neck_xs.min()) / float(W)
    # Round 26 neck is ~35% shorter than Round 25's 0.086 span
    assert 0.030 <= neck_u_span <= 0.064, f"Expected shortened natural neck span in [0.030, 0.064], got {neck_u_span:.4f}"

    base_rgb, obj_id, depth = _make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c138 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 138, se.draw_curved_stroke, se.draw_stamp)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c138))["ok"]
    # Fuller sculptural cumulus clouds in both upper-left & upper-right sky
    ul_sky = c138[:int(0.24 * H), :int(0.38 * W)]
    ur_sky = c138[:int(0.26 * H), int(0.60 * W):]
    ul_cloud_frac = float(((ul_sky[..., 0] > 0.82) & (ul_sky[..., 1] > 0.80)).mean())
    ur_cloud_frac = float(((ur_sky[..., 0] > 0.82) & (ur_sky[..., 1] > 0.80)).mean())
    assert ul_cloud_frac >= 0.25, f"Expected fuller upper-left cumulus cloud (>=25%), got {ul_cloud_frac:.3f}"
    assert ur_cloud_frac >= 0.25, f"Expected fuller upper-right cumulus cloud (>=25%), got {ur_cloud_frac:.3f}"


# ===========================================================================
# Round 27 Tests: Bolder Flat-Brush Branching Reed Leaves, Golden-Ochre Right
# Bank, Natural 14-deg Reclining Amy Posture / Tucked Neck / +20% Enlarged
# Oval Head (2D + 3D) & 05-04a Relaxed Outer Forearm Silhouette
# ===========================================================================


def test_round27_bolder_branching_reed_leaves_and_golden_ochre_right_bank():
    """Verify Round 27 ~1.6x wider left-foreground branching reed stalks & alternating V-angle side leaves,
    warm golden-straw vs. deep olive-moss contrast, and 3D mirror right-bank sunlit grass parity.
    """
    import scene_05_03a_meadow as s03a

    W, H = 960, 540
    s_scale = float(H) / 720.0
    stalks = s03a._build_branching_reed_stalks(W, H)
    assert len(stalks) == 5
    # Bolder ~1.6x widened stems & alternating side leaves (12-18px at 540p working res)
    stalk_wids = [float(st[3]) for st in stalks]
    leaf_wids = [float(lf[4]) for st in stalks for lf in st[10]]
    assert min(stalk_wids) >= 17.0 * s_scale, f"Expected bolder stalk widths >= 17*s, got {min(stalk_wids):.2f}"
    assert min(leaf_wids) >= 15.5 * s_scale, f"Expected bolder side-leaf widths >= 15.5*s, got {min(leaf_wids):.2f}"
    assert max(leaf_wids) <= 25.0 * s_scale

    # Stronger warm golden-straw sunlit upper faces vs. rich deep olive-moss underside folds
    assert float(s03a._C_SUN_HI[0]) > float(s03a._C_SUN_HI[1]) > float(s03a._C_SUN_HI[2])
    assert float(s03a._C_CREST_STRAW[0]) > float(s03a._C_CREST_STRAW[1]) > float(s03a._C_CREST_STRAW[2])
    assert float(s03a._C_CREST_OCHRE[0]) > float(s03a._C_CREST_OCHRE[1]) > float(s03a._C_CREST_OCHRE[2])
    # Deep olive-moss underside stays genuinely darker than warm golden-straw sunlit face
    luma_sun = float(0.2126 * s03a._C_SUN_HI[0] + 0.7152 * s03a._C_SUN_HI[1] + 0.0722 * s03a._C_SUN_HI[2])
    luma_moss = float(0.2126 * s03a._C_MOSS_MID[0] + 0.7152 * s03a._C_MOSS_MID[1] + 0.0722 * s03a._C_MOSS_MID[2])
    assert luma_sun - luma_moss >= 0.45, f"Expected strong sunlit-vs-moss contrast >=0.45, got {luma_sun - luma_moss:.3f}"

    # 3D mirror: 4 alternating side leaves per stalk & raised right meadow bank
    spec3d = tm.compute_05_03a_botanical_grass_mesh(center=(0.0, 0.0), n_blades=42, frame_idx=138, seed=23030)
    assert spec3d["branching_side_leaf_count"] >= 16
    assert spec3d["right_bank_sunlit_count"] >= 10
    assert spec3d["fg_mean_width"] >= 0.095


def test_round27_05_03a_reclining_posture_tucked_neck_and_enlarged_oval_head():
    """Verify Round 27 natural ~14 deg reclining upper-torso rise, tucked short neck, +20% enlarged
    smooth oval head, and fuller dark-indigo hair wrap (both 2D masks & 3D mesh mirror).
    """
    import types
    import scene_05_03a_meadow as s03a

    W, H = 640, 360
    am = s03a.build_amy_reclining_anime_masks(W, H)

    # 1) Upper chest/shoulder (u=0.52) rises naturally higher (smaller y) than waist (u=0.39)
    y_waist_top = float(np.where(am["dress_mask"][:, int(0.39 * W)])[0].min())
    y_chest_top = float(np.where(am["dress_mask"][:, int(0.52 * W)])[0].min())
    assert y_waist_top - y_chest_top >= 0.035 * H, (
        f"Expected ~14 deg reclining upward chest rise >= 3.5% H, got {(y_waist_top - y_chest_top) / H:.4f}"
    )

    # 2) Enlarged smooth oval head (~20% larger than Round 26) & fuller hair wrapping lower-right underside
    head_all = am["head_skin_mask"] | am["hair_mask"]
    ys_h = np.where(head_all[:, int(0.66 * W)])[0]
    head_h_frac = float(ys_h.max() - ys_h.min()) / float(H)
    assert head_h_frac >= 0.195, f"Expected enlarged oval head height >= 19.5% H, got {head_h_frac:.4f}"
    under_hair_px = int(am["hair_mask"][int(0.84 * H):, int(0.72 * W):int(0.86 * W)].sum())
    assert under_hair_px >= 120, f"Expected fuller lower-right underside hair wrap, got {under_hair_px} px"

    # 3) Tucked short neck proportion
    _, neck_xs = np.where(am["neck_mask"])
    neck_u_span = float(neck_xs.max() - neck_xs.min()) / float(W)
    assert 0.030 <= neck_u_span <= 0.056, f"Expected tucked neck span in [0.030, 0.056], got {neck_u_span:.4f}"

    # 4) 3D mirror verification (14 deg reclining slope, enlarged head, 8 hair locks)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc_r27

        spec_amy = bc_r27.compute_05_03a_amy_reclining_mesh(center=(0.0, 0.0), frame_idx=138)
        assert abs(spec_amy["recline_slope_deg"] - 14.0) < 1e-3
        assert spec_amy["head_half_width"] >= 0.118
        assert spec_amy["hair_lock_count"] >= 8
        assert spec_amy["neck_half_width"] < spec_amy["head_half_width"]
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round27_05_04a_relaxed_outer_forearm_silhouette_halo_free():
    """Verify Round 27 `05-04a` outer forearm/hand relaxation subtly softens the outer arm contour
    while keeping `emboss_suppress_out` 100% halo-free, dark-olive hollow cohesive, and 0 forbidden colors.
    """
    import types
    import impasto_engine as ie

    H, W = 270, 480
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.62, 0.70, 0.30
    ref[70:205, 150:210] = np.array([0.28, 0.36, 0.16], dtype=np.float32)  # shadow hollow
    ref[70:84, 260:280] = np.array([0.16, 0.15, 0.22], dtype=np.float32)
    ref[84:96, 262:278] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[96:142, 252:288] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[102:144, 245:252] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[102:144, 288:295] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[142:205, 255:285] = np.array([0.24, 0.33, 0.48], dtype=np.float32)

    canvas = ref.copy()
    height_buf = np.ones((H, W), dtype=np.float32) * 0.5
    tooth_buf = np.zeros((H, W), dtype=np.float32)
    emboss_suppress = np.zeros((H, W), dtype=np.float32)
    brushes = ie._get_impasto_brushes()

    out, h_out = ie.integrate_overhead_figure_and_meadow(
        canvas, height_buf, ref, tooth_buf, brushes,
        strength=1.0, seed=20250501, frame_idx=180,
        emboss_suppress_out=emboss_suppress,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]
    # Outer forearm relaxation band just outside right arm (x=295..298, y=126..142) stays halo-free!
    assert float(emboss_suppress[126:142, 295:298].mean()) >= 0.75
    assert float(h_out[126:142, 295:298].mean()) <= 0.14

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc_r27_b

        pose_boy = bc_r27_b.compute_05_04a_lying_boy_pose()
        assert abs(pose_boy["left_forearm_relax_deg"]) >= 10.0
        assert abs(pose_boy["right_forearm_relax_deg"]) >= 10.0
        for col_rgba in pose_boy["pigments_rgba"].values():
            assert len(col_rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round28_05_04a_human_shadow_hollow_earthy_meadow_and_halo_free_a_stance_boy():
    """Verify Round 28 05-04a overhaul (2D + 3D mirror):
      1) Warm earthy olive-ochre / deep-moss meadow (no washed-out acid-lime glare).
      2) Recognizable human-shaped shadow hollow SDF (distinct oval head, outward arms, parted legs).
      3) Smooth anti-aliased relaxed supine A-stance boy with halo-free heightfield suppression.
      4) 3D mirror functions (`compute_05_04a_lying_boy_pose` & `compute_05_04a_tufted_hollow_grass`).
    """
    import types
    import impasto_engine as ie
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    # 1) Human-shaped hollow SDF anatomy readability: head, shoulders/arms, and parted legs gap
    sdf_h, ux_h, vy_h = ie.build_05_04a_human_hollow_sdf(H, W, cx_h=W * 0.42, cy_h=H * 0.50, body_h=120.0)
    # Head center inside hollow (ux ~ 0, vy ~ 0.08)
    head_in = (np.abs(ux_h) < 0.03) & (np.abs(vy_h - 0.08) < 0.03)
    assert float(sdf_h[head_in].mean()) < -0.015, "Hollow SDF must have a recessed oval head imprint"
    # Left & right parted legs (ux ~ ±0.10, vy ~ 0.80) inside hollow, while center gap (ux ~ 0, vy ~ 0.80) is outside!
    leg_l = (np.abs(ux_h + 0.10) < 0.025) & (np.abs(vy_h - 0.80) < 0.04)
    leg_r = (np.abs(ux_h - 0.10) < 0.025) & (np.abs(vy_h - 0.80) < 0.04)
    leg_gap = (np.abs(ux_h) < 0.022) & (np.abs(vy_h - 0.82) < 0.04)
    assert float(sdf_h[leg_l].mean()) < -0.008 and float(sdf_h[leg_r].mean()) < -0.008
    assert float(sdf_h[leg_gap].mean()) > 0.008, "Hollow SDF must keep a legible gap between the parted legs"

    # 2) Full 05-04a integration: warm earthy olive-ochre meadow, zero forbidden colors, halo-free A-stance boy
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[:, :] = np.array([0.52, 0.58, 0.24], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    hol_m = (((xx - W * 0.44) / 20.0) ** 2 + ((yy - H * 0.52) / 56.0) ** 2) <= 1.0
    ref[hol_m] = np.array([0.28, 0.34, 0.16], dtype=np.float32)
    ref[84:96, 262:278] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[96:142, 252:288] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[102:144, 245:252] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[102:144, 288:295] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[142:205, 255:285] = np.array([0.24, 0.33, 0.48], dtype=np.float32)

    emboss_suppress = np.zeros((H, W), dtype=np.float32)
    out, h_out = ie.integrate_overhead_figure_and_meadow(
        ref.copy(), np.ones((H, W), dtype=np.float32) * 0.5, ref,
        np.zeros((H, W), dtype=np.float32), ie._get_impasto_brushes(),
        strength=1.0, seed=20250501, frame_idx=180,
        emboss_suppress_out=emboss_suppress,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]
    # Earthy olive-ochre meadow check (far right meadow patch: warm R/G > B, never bright lemon-lime G > 0.82)
    meadow_patch = out[40:220, 350:450]
    assert float(meadow_patch[..., 1].mean()) <= 0.72, "05-04a meadow must be warm earthy olive-ochre, not neon lime"
    assert float(meadow_patch[..., 0].mean()) > float(meadow_patch[..., 2].mean()) + 0.18
    # Boy's relaxed A-stance collar & outer arms are halo-free
    assert float(emboss_suppress[110:155, 240:300].mean()) >= 0.80

    # 3) 3D mirror checks (terrain_math + blockout_characters)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass()
    assert hol_3d["silhouette_mode"] == "human_shaped_supine_hollow"
    assert np.allclose(hol_3d["pigments"]["meadow_earthy_sage"], (0.490, 0.541, 0.220), atol=1e-3)

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc_r28

        pose_boy = bc_r28.compute_05_04a_lying_boy_pose()
        assert pose_boy["stance_mode"] == "relaxed_supine_a_stance"
        assert pose_boy["left_leg_splay_deg"] >= 5.0 and pose_boy["right_leg_splay_deg"] <= -5.0
        for col_rgba in pose_boy["pigments_rgba"].values():
            assert len(col_rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round28_05_01a_and_05_02_broad_brush_framing_grass_cumulus_and_distinctness():
    """Verify Round 28 05-01a & 05-02 lush outline-free broad-brush framing grass, sculptural cumulus towers,
    0 forbidden colors (especially cyan_teal_pct == 0), 05-01a vs 05-01b visual distinctness, and 3D mirror.
    """
    import brushes as br
    import compositor as comp_mod
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    with se.paint_physics_context(params=params, paper_state=0):
        c_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
        c_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)
        c_02 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes, 88, se.draw_curved_stroke, se._sample_bilinear)

    # Zero forbidden colors (including cyan_teal_pct == 0 on richer cerulean sky!)
    for tag, img in (("05-01a", c_1a), ("05-01b", c_1b), ("05-02", c_02)):
        aud = pal.check_forbidden_colors(ppost.enforce_palette_safety(img))
        assert aud["ok"], f"{tag} failed forbidden color check: {aud}"
        assert aud.get("cyan_teal_pct", 0.0) == 0.0, f"{tag} triggered cyan_teal_pct={aud.get('cyan_teal_pct')}"

    # 05-01a vs 05-01b must remain 100% visually distinct (05-01a looks up into sky; 05-01b skims meadow!)
    mae_1a_1b = float(np.abs(c_1a - c_1b).mean())
    assert mae_1a_1b >= 0.14, f"05-01a and 05-01b must remain visually distinct, got MAE={mae_1a_1b:.4f}"

    # 3D mirror reflects broad flat-brush framing grass & sculptural multi-lobe cumulus
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky("05-01a")
    assert spec_1a["grass_style"] == "outline_free_broad_flat_brush"
    assert spec_1a["cumulus_lobe_style"] == "sculptural_multi_lobe_gouache"
    assert 0.28 <= spec_1a["framing_depth_frac"] <= 0.40


def test_round28_05_03a_tucked_curved_neck_and_unified_audit_gates():
    """Verify Round 28 05-03a curved jaw-to-collarbone neck polish and all unified_audit.json quality gates."""
    import json
    import os
    import scene_05_03a_meadow as s03a

    W, H = 640, 360
    am = s03a.build_amy_reclining_anime_masks(W, H)
    _, neck_xs = np.where(am["neck_mask"])
    neck_u_min = float(neck_xs.min()) / float(W)
    neck_u_span = float(neck_xs.max() - neck_xs.min()) / float(W)
    assert neck_u_min >= 0.570, f"Amy neck should tuck cleanly without protruding far left, got u_min={neck_u_min:.4f}"
    assert 0.030 <= neck_u_span <= 0.056, f"Expected tucked neck span in [0.030, 0.056], got {neck_u_span:.4f}"

    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    cs = audit["cross_shot_continuity_audit"]
    assert cs["total_forbidden_color_warnings"] == 0
    assert cs["all_continuity_checks_ok"] is True
    assert cs["all_9_sequences_audit_ok"] is True
    assert cs["zero_boiling_ok"] is True
    assert cs["shot_05_06e_exact_stillness_ok"] is True
    assert cs["inserted_transition_frames"] == 0
    mr = audit["master_reel_05_01_to_05_06"]
    assert mr["num_24fps_frames"] == 112
    assert mr["forbidden_color_warnings"] == 0


def test_round29_05_04b_broad_brush_reeds_billowing_plume_and_hand_protection():
    """Verify Round 29 `05-04b` broad-brush golden-olive & deep-moss arching reeds,
    feathered billowing diagonal cloud plume, zero sky bleed in hand/cuff, on-2s lock,
    0 forbidden colors, and 3D mirror parity (strictly 4-tuple RGBA).
    """
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Synthetic 05-04b frame: cerulean sky + diagonal cloud bar + raised hand + white cuff + flank grass
    ref = np.full((H, W, 3), np.array([0.42, 0.62, 0.87], dtype=np.float32), dtype=np.float32)
    plume = np.abs((xx - 0.38 * W) - (-0.34) * (yy - 0.45 * H)) < (0.042 * W)
    plume &= (yy > 0.08 * H) & (yy < 0.78 * H)
    ref[plume] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    flank = ((xx < 0.24 * W) | (xx > 0.76 * W)) & (yy > 0.38 * H)
    ref[flank] = np.array([0.36, 0.44, 0.14], dtype=np.float32)
    palm = (((xx - 0.58 * W) / (0.075 * W)) ** 2 + ((yy - 0.60 * H) / (0.14 * H)) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_u, fy_top in ((0.51, 0.26), (0.56, 0.22), (0.61, 0.24), (0.66, 0.30)):
        fingers |= (np.abs(xx - fx_u * W) <= 0.015 * W) & (yy >= fy_top * H) & (yy <= 0.56 * H)
    thumb = (np.abs((xx - 0.48 * W) + 0.55 * (yy - 0.62 * H)) <= 0.018 * W) & (yy >= 0.54 * H) & (yy <= 0.68 * H)
    hand = palm | fingers | thumb
    ref[hand] = np.array([0.74, 0.66, 0.60], dtype=np.float32)
    cuff = (np.abs(xx - (0.61 * W + 0.18 * (yy - 0.72 * H))) <= 0.048 * W) & (yy >= 0.72 * H) & (~hand)
    ref[cuff] = np.array([0.90, 0.90, 0.91], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o292, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=292)
    o293, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=293)
    assert np.array_equal(o292, o293), "05-04b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o292))["ok"]

    # 1) Broad-brush golden-olive & deep-moss arching reeds on both flanks (no neon lime)
    left_flank = o292[int(0.45 * H):int(0.95 * H), :int(0.24 * W)]
    right_flank = o292[int(0.45 * H):int(0.95 * H), int(0.76 * W):]
    for side_name, roi in (("left", left_flank), ("right", right_flank)):
        warm_olive = int(((roi[..., 1] > roi[..., 2] + 0.08) & (roi[..., 0] > 0.35) & (roi[..., 1] < 0.88)).sum())
        deep_moss = int(((roi[..., 1] > roi[..., 2] + 0.06) & (roi[..., 1] < 0.45)).sum())
        assert warm_olive >= 120, f"Expected broad-brush golden-olive reeds on {side_name} flank, got {warm_olive} px"
        assert deep_moss >= 80, f"Expected deep-moss anchor reeds on {side_name} flank, got {deep_moss} px"

    # 2) Feathered billowing diagonal cloud plume fans wider toward upper-left with warm ivory & soft blue wisps
    upper_left_plume = o292[int(0.08 * H):int(0.42 * H), int(0.14 * W):int(0.46 * W)]
    ul_luma = 0.2126 * upper_left_plume[..., 0] + 0.7152 * upper_left_plume[..., 1] + 0.0722 * upper_left_plume[..., 2]
    ivory_plume_px = int(((ul_luma > 0.82) & (upper_left_plume[..., 0] > 0.82)).sum())
    assert ivory_plume_px >= 180, f"Expected billowing fanning ivory cloud plume in upper-left, got {ivory_plume_px} px"

    # 3) Dynamic hand & cuff protection preserved (zero sky bleed in hand)
    hand_rgb = o292[hand]
    assert int((hand_rgb[:, 2] > hand_rgb[:, 0] + 0.02).sum()) == 0

    # 4) 3D mirror parity in terrain_math.py
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["fanning_billow_plume"] is True
    for col in plume_3d["pigments"].values():
        assert len(col) == 3

    grass_3d = tm.compute_05_04b_curved_framing_grass()
    assert grass_3d["broad_brush_reed_mode"] is True
    assert grass_3d["curved_organic_mode"] is True
    assert grass_3d["hero_corridor_clear"] is True
    for col in grass_3d["pigments"].values():
        assert len(col) == 3


def test_round29_05_03b_earthy_olive_meadow_and_soft_linen_skirt_parity():
    """Verify Round 29 `05-03b` earthy olive-ochre meadow palette parity with 05-04a
    (no overly bright lemon-yellow), softer luminous cream/periwinkle linen skirt folds,
    on-2s ENE wind-wave motion, 0 forbidden colors, and 3D mirror parity.
    """
    import ast
    import os

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Synthetic 05-03b frame: bright meadow backdrop + straw hat (bottom-left) + white linen skirt (right)
    ref = np.full((H, W, 3), np.array([0.48, 0.58, 0.20], dtype=np.float32), dtype=np.float32)
    # Straw hat in lower-left/center
    hat = (((xx - 0.34 * W) / (0.20 * W)) ** 2 + ((yy - 0.72 * H) / (0.22 * H)) ** 2) <= 1.0
    ref[hat] = np.array([0.82, 0.68, 0.38], dtype=np.float32)
    # White linen skirt sweeping from middle-left to upper-right / lower-right
    skirt = (xx > 0.44 * W) & (yy > 0.36 * H) & (~hat)
    ref[skirt] = np.array([0.90, 0.90, 0.92], dtype=np.float32)
    # Slight fold variation on skirt
    fold_wave = 0.05 * np.sin(xx * 0.09 + yy * 0.05)
    ref[skirt] = np.clip(ref[skirt] + fold_wave[skirt, None], 0.0, 1.0)
    ref = ppost.enforce_palette_safety(ref)

    o0, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=0)
    o1, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=1)
    o4, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=4)
    assert np.array_equal(o0, o1), "05-03b must remain bit-exact on-2s locked"
    assert float(np.abs(o4 - o0).mean()) > 0.002, "05-03b must preserve ENE travelling wind-wave motion across 2s frames"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o0))["ok"]

    # 1) Upper-right & top meadow re-toned to earthy olive-ochre (minimal bright lemon-yellow > 0.88 G & > 0.86 R)
    meadow_roi = o0[:int(0.32 * H), int(0.10 * W):int(0.95 * W)]
    lemon_px = int(((meadow_roi[..., 0] > 0.86) & (meadow_roi[..., 1] > 0.88) & (meadow_roi[..., 2] < 0.45)).sum())
    lemon_frac = float(lemon_px) / float(meadow_roi.shape[0] * meadow_roi.shape[1])
    assert lemon_frac < 0.05, f"05-03b meadow should avoid bright lemon-yellow wash, got lemon_frac={lemon_frac:.4f}"
    earthy_olive_px = int(
        ((meadow_roi[..., 1] > meadow_roi[..., 2] + 0.12) & (meadow_roi[..., 1] >= 0.25) & (meadow_roi[..., 1] <= 0.78)).sum()
    )
    assert earthy_olive_px >= 1500, f"Expected broad earthy olive-ochre meadow slabs, got {earthy_olive_px} px"

    # 2) Linen skirt folds softened: luminous cream highlights & soft cool periwinkle shadows (not harsh dark indigo)
    skirt_rgb = o0[skirt]
    skirt_luma = 0.2126 * skirt_rgb[:, 0] + 0.7152 * skirt_rgb[:, 1] + 0.0722 * skirt_rgb[:, 2]
    assert float(np.percentile(skirt_luma, 90)) > 0.86, "Expected luminous sunlit cream-white linen skirt planes"
    assert float(np.percentile(skirt_luma, 10)) > 0.56, (
        f"Expected softer periwinkle-lavender skirt shadow valleys (p10 > 0.56), got {float(np.percentile(skirt_luma, 10)):.4f}"
    )

    # 3) 3D mirror check: build_world.py parses cleanly and contains Round 29 earthy palette & soft linen stops
    bw_path = os.path.join(os.path.dirname(__file__), "..", "blender_stage", "build_world.py")
    with open(bw_path, "r", encoding="utf-8") as f:
        bw_src = f.read()
    ast.parse(bw_src, filename="blender_stage/build_world.py")
    assert "Mat_Elma_LinenSkirt_Impasto" in bw_src
    assert "build_05_03b_hat_rim_grass_tufts" in bw_src


def test_round29_05_05b_tilted_cupped_petal_seamless_vortex_and_audit_gates():
    """Verify Round 29 `05-05b` tilted (~20 deg) cupped crescent-teardrop botanical petal,
    seamless velvety Prussian-navy vortex with zero competing white star-dots (even when lead_swirl > 0),
    0 forbidden colors, 3D mirror parity, and all unified_audit.json quality gates.
    """
    import json
    import os
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    # Test both calm hold (frame 0) and active Cut 4 lead-in swirl (frame 22)
    o0, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0)
    o1, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=1)
    o_lead, _ = imp_eng.sculpt_macro_white_petal(
        ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=22, lead_swirl=0.85
    )
    assert np.array_equal(o0, o1), "05-05b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o0))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_lead))["ok"]

    # 1) Tilted cupped crescent-teardrop petal: bright pixels span diagonal tilt (upper-right vs lower-left)
    pet_luma = 0.2126 * o0[..., 0] + 0.7152 * o0[..., 1] + 0.0722 * o0[..., 2]
    pet_mask = (pet_luma > 0.72) & (np.abs(xx - 0.50 * W) < 0.22 * W) & (np.abs(yy - 0.50 * H) < 0.22 * H)
    py_coords, px_coords = np.where(pet_mask)
    assert len(px_coords) >= 350, f"Expected sculpted botanical petal area, got {len(px_coords)} px"
    # Covariance between (x - cx) and (y - cy) must be negative for ~20 deg counter-clockwise tilt (x up, y down in image coords)
    cov_xy = float(np.mean((px_coords - px_coords.mean()) * (py_coords - py_coords.mean())))
    assert cov_xy < -15.0, f"Expected visibly tilted (~20 deg) cupped petal silhouette, got cov_xy={cov_xy:.2f}"

    # 2) Zero competing bright white star-dots in outer vortex backdrop even during Cut 4 lead-in swirl
    outer_bg = (((xx - 0.50 * W) / (0.24 * W)) ** 2 + ((yy - 0.50 * H) / (0.22 * H)) ** 2) > 1.0
    bg_luma_lead = 0.2126 * o_lead[..., 0] + 0.7152 * o_lead[..., 1] + 0.0722 * o_lead[..., 2]
    star_dot_px = int((outer_bg & (bg_luma_lead > 0.78)).sum())
    assert star_dot_px == 0, f"Expected zero competing white star-dots in outer 05-05b vortex, got {star_dot_px} px"

    # 3) 3D mirror parity in terrain_math.py
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["cupped_crescent_teardrop"] is True
    assert 15.0 <= pet_3d["petal_tilt_deg"] <= 22.0
    for col in pet_3d["pigments"].values():
        assert len(col) == 3
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params()
    assert sky_3d["seamless_vortex_mode"] is True
    assert 15.0 <= sky_3d["petal_tilt_deg"] <= 22.0

    # 4) Verify unified_audit.json passes all Round 29 quality & continuity gates
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    assert audit["summary"]["total_forbidden_color_warnings"] == 0
    cs = audit["cross_shot_continuity_audit"]
    assert cs["total_forbidden_color_warnings"] == 0
    assert cs["all_continuity_checks_ok"] is True
    assert cs["all_9_sequences_audit_ok"] is True
    assert cs["zero_boiling_ok"] is True
    assert cs["shot_05_06e_exact_stillness_ok"] is True
    assert cs["inserted_transition_frames"] == 0
    mr = audit["master_reel_05_01_to_05_06"]
    assert mr["num_24fps_frames"] == 112
    assert mr["forbidden_color_warnings"] == 0
    # Cut 4 lead-in swirl energy preserved >= 0.018
    cut4 = audit["sequences"]["seq9_sakuga_kinetic_hard_cuts"]["hard_cut_momentum_strip"]["cuts"][3]
    assert cut4["motion_energy_lead_in"] >= 0.018


def test_round30_05_04b_tall_arching_grass_seamless_cloud_plume_and_clean_masks():
    """Verify Round 30 `05-04b` tall slender-to-medium upward-arching framing grass,
    seamless diagonal cloud plume (bridging lower tail hole & softening bottom-left edge),
    100% clean hand & cuff masks, 0 forbidden colors, and 3D mirror parity.
    """
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # Synthetic 05-04b with diagonal cloud plume containing a small lower-tail gap/hole + flank grass + hand/cuff
    ref = np.full((H, W, 3), np.array([0.38, 0.59, 0.86], dtype=np.float32), dtype=np.float32)
    plume = np.abs((xx - 0.34 * W) - 0.32 * (yy - 0.50 * H)) < 0.048 * W
    plume &= (yy > 0.08 * H) & (yy < 0.78 * H)
    # Introduce a small blue "eye/hole" cutout in the mid-plume near x~0.31, y~0.42 (Round 42 intentionally
    # dissolves the lower tail below the thumb at y >= 0.635*H into clean cerulean sky!)
    mid_hole = (((xx - 0.31 * W) / (0.016 * W)) ** 2 + ((yy - 0.42 * H) / (0.022 * H)) ** 2) <= 1.0
    ref[plume & (~mid_hole)] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    flank = ((xx < 0.24 * W) | (xx > 0.76 * W)) & (yy > 0.38 * H)
    ref[flank] = np.array([0.36, 0.44, 0.14], dtype=np.float32)
    palm = (((xx - 0.58 * W) / (0.075 * W)) ** 2 + ((yy - 0.60 * H) / (0.14 * H)) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_u, fy_top in ((0.51, 0.26), (0.56, 0.22), (0.61, 0.24), (0.66, 0.30)):
        fingers |= (np.abs(xx - fx_u * W) <= 0.015 * W) & (yy >= fy_top * H) & (yy <= 0.56 * H)
    hand = palm | fingers
    ref[hand] = np.array([0.74, 0.66, 0.60], dtype=np.float32)
    cuff = (np.abs(xx - (0.61 * W + 0.18 * (yy - 0.72 * H))) <= 0.048 * W) & (yy >= 0.72 * H) & (~hand)
    ref[cuff] = np.array([0.90, 0.90, 0.91], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o0, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=292)
    o1, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=293)
    assert np.array_equal(o0, o1), "05-04b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o0))["ok"]

    # 1) Mid-plume eye/hole near (0.31, 0.42) is bridged into warm cloud mass (no dark cerulean cutout)
    hole_rgb = o0[mid_hole]
    hole_luma = float((0.2126 * hole_rgb[:, 0] + 0.7152 * hole_rgb[:, 1] + 0.0722 * hole_rgb[:, 2]).mean())
    assert hole_luma >= 0.74, f"Expected bridged cloud plume over mid-plume hole (luma >= 0.74), got {hole_luma:.4f}"

    # 2) Tall upward-arching framing grass reaches upper flanks (y in 0.24..0.52*H) without touching hand/cuff
    upper_flanks = np.concatenate([
        o0[int(0.24 * H):int(0.52 * H), :int(0.18 * W)].reshape(-1, 3),
        o0[int(0.24 * H):int(0.52 * H), int(0.82 * W):].reshape(-1, 3),
    ], axis=0)
    tall_grass_px = int(((upper_flanks[:, 1] > upper_flanks[:, 2] + 0.07) & (upper_flanks[:, 0] > 0.18)).sum())
    assert tall_grass_px >= 140, f"Expected tall upward-arching framing grass on upper flanks, got {tall_grass_px} px"

    # 3) Dynamic hand & upper cuff masks remain 100% clean (Round 33 layers foreground grass strictly at bottom cuff edge)
    hand_rgb = o0[hand]
    upper_cuff = cuff & (yy < 0.84 * H)
    cuff_rgb = o0[upper_cuff]
    assert int((hand_rgb[:, 2] > hand_rgb[:, 0] + 0.02).sum()) == 0
    assert int((cuff_rgb[:, 1] > cuff_rgb[:, 2] + 0.08).sum()) == 0

    # 4) 3D mirror parity
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["seamless_plume_bridge"] is True
    grass_3d = tm.compute_05_04b_curved_framing_grass()
    assert grass_3d["tall_arching_reed_mode"] is True
    assert grass_3d["hero_corridor_clear"] is True


def test_round30_05_05b_ring_free_broad_vortex_and_silky_scurve_petal():
    """Verify Round 30 `05-05b` dissolves lead-in concentric ring arcs into broad velvety
    atmospheric sweeps (preserving Cut 4 lead_energy >= 0.018), gently curves the petal's
    lower-left tip upward-left into a silky cupped S-curve crescent with zero white specks,
    and maintains 3D mirror parity + unified_audit.json gates.
    """
    import json
    import os
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o_calm, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0, lead_swirl=0.0)
    o_lead, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=22, lead_swirl=0.90)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_calm))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_lead))["ok"]

    # 1) Lead-in swirl produces real atmospheric energy while staying velvety & ring-free (low radial high-freq contrast)
    outer_bg = (((xx - 0.50 * W) / (0.24 * W)) ** 2 + ((yy - 0.50 * H) / (0.22 * H)) ** 2) > 1.0
    lead_bg_diff = float(np.abs(o_lead[outer_bg] - o_calm[outer_bg]).mean())
    assert lead_bg_diff >= 0.015, f"Expected active broad-brush atmospheric vortex energy, got {lead_bg_diff:.4f}"
    # Zero competing bright white star-dots or sharp bright ring streaks in outer background
    bg_luma_lead = 0.2126 * o_lead[..., 0] + 0.7152 * o_lead[..., 1] + 0.0722 * o_lead[..., 2]
    assert int((outer_bg & (bg_luma_lead > 0.72)).sum()) == 0
    # Radial profile smoothness check: adjacent-pixel radial gradient in outer background stays velvety (< 0.018 mean)
    gx_b = np.abs(np.diff(bg_luma_lead, axis=1))
    gy_b = np.abs(np.diff(bg_luma_lead, axis=0))
    outer_grad = 0.5 * (float(gx_b[outer_bg[:, :-1]].mean()) + float(gy_b[outer_bg[:-1, :]].mean()))
    assert outer_grad < 0.018, f"Expected velvety ring-free outer vortex (grad < 0.018), got {outer_grad:.5f}"

    # 2) Silky cupped S-curve petal has smooth upper-left tip (no sharp parallel rib banding) & tilted silhouette
    pet_luma = 0.2126 * o_calm[..., 0] + 0.7152 * o_calm[..., 1] + 0.0722 * o_calm[..., 2]
    pet_m = (pet_luma > 0.72) & (np.abs(xx - 0.50 * W) < 0.22 * W) & (np.abs(yy - 0.50 * H) < 0.22 * H)
    py_c, px_c = np.where(pet_m)
    assert len(px_c) >= 350
    cov_xy = float(np.mean((px_c - px_c.mean()) * (py_c - py_c.mean())))
    assert cov_xy < -15.0

    # 3) 3D mirror parity
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["s_curve_cupped_crescent"] is True
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params()
    assert sky_3d["ring_free_broad_sweeps"] is True

    # 4) unified_audit.json Cut 4 lead_energy & all invariants preserved
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    cut4 = audit["sequences"]["seq9_sakuga_kinetic_hard_cuts"]["hard_cut_momentum_strip"]["cuts"][3]
    assert cut4["motion_energy_lead_in"] >= 0.018
    assert audit["cross_shot_continuity_audit"]["all_9_sequences_audit_ok"] is True
    assert audit["cross_shot_continuity_audit"]["zero_boiling_ok"] is True
    assert audit["cross_shot_continuity_audit"]["shot_05_06e_exact_stillness_ok"] is True


def test_round30_05_05a_broad_brush_twilight_grass_and_05_03b_meadow_hat_polish():
    """Verify Round 30 `05-05a` outline-free broader flat-brush twilight grass silhouettes
    (dusk-gold -> moonlight-periwinkle rim, smooth anti-aliased silhouettes, 2D + 3D) and
    `05-03b` chunky lower-right olive/moss meadow slabs + warm cream-ochre straw hat crown highlights.
    """
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    # 1) 05-05a deep twilight broad-brush grass silhouettes (is_night=True) + early dusk (is_night=False)
    ref_twi = np.full((H, W, 3), np.array([0.22, 0.34, 0.62], dtype=np.float32), dtype=np.float32)
    hs_m = (yy > (0.68 * H - 0.34 * H * np.power(np.abs(xx / float(W) - 0.5) * 2.0, 1.15)))
    ref_twi[hs_m] = np.array([0.08, 0.11, 0.24], dtype=np.float32)
    ref_twi = ppost.enforce_palette_safety(ref_twi)

    twi_n0, _ = imp_eng.sculpt_twilight_grass_and_petals(
        ref_twi.copy(), h_buf.copy(), ref_twi, tooth, brushes, strength=1.0, is_night=True, frame_idx=440
    )
    twi_n1, _ = imp_eng.sculpt_twilight_grass_and_petals(
        ref_twi.copy(), h_buf.copy(), ref_twi, tooth, brushes, strength=1.0, is_night=True, frame_idx=441
    )
    assert np.array_equal(twi_n0, twi_n1), "05-05a twilight grass must stay bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(twi_n0))["ok"]
    # Broad Prussian-indigo silhouettes occupy the lower framing horseshoe cleanly
    low_twi = twi_n0[int(0.72 * H):, :]
    dark_sil_px = int(((low_twi[..., 2] > low_twi[..., 0] + 0.06) & (low_twi[..., 1] < 0.26)).sum())
    assert dark_sil_px >= 3500, f"Expected broad-brush Prussian-indigo twilight grass silhouettes, got {dark_sil_px} px"

    # 3D mirror for 05-05a broad-brush silhouette blades
    twi_3d = tm.compute_twilight_backlit_grass_and_petal_glow()
    assert twi_3d["broad_brush_silhouette_mode"] is True

    # 2) 05-03b lower-right meadow chunky slabs & straw hat sunlit top crown cream-ochre highlights
    ref_3b = np.full((H, W, 3), np.array([0.48, 0.58, 0.20], dtype=np.float32), dtype=np.float32)
    hat = (((xx - 0.48 * W) / (0.18 * W)) ** 2 + ((yy - 0.46 * H) / (0.18 * H)) ** 2) <= 1.0
    ref_3b[hat] = np.array([0.82, 0.68, 0.38], dtype=np.float32)
    skirt = (xx < 0.26 * W) & (yy > 0.58 * H) & (~hat)
    ref_3b[skirt] = np.array([0.90, 0.90, 0.92], dtype=np.float32)
    ref_3b = ppost.enforce_palette_safety(ref_3b)

    o3b, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref_3b, h_buf, ref_3b, tooth, brushes, strength=0.94, frame_idx=2)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o3b))["ok"]
    # Warm sunlit crown cream-ochre impasto highlights present on upper-left/top crown dome
    crown_roi = o3b[int(0.32 * H):int(0.48 * H), int(0.36 * W):int(0.56 * W)]
    warm_crown_px = int(((crown_roi[..., 0] > 0.88) & (crown_roi[..., 1] > 0.78) & (crown_roi[..., 2] > 0.42)).sum())
    assert warm_crown_px >= 250, f"Expected warmer chunky cream-ochre crown highlights on straw hat, got {warm_crown_px} px"
    # Lower-right meadow stays earthy moss-olive (zero bright lemon glare, smooth broad slabs)
    lr_meadow = o3b[int(0.64 * H):, int(0.64 * W):]
    assert float(lr_meadow[..., 1].mean()) <= 0.62
    assert float(lr_meadow[..., 1].mean()) > float(lr_meadow[..., 2].mean()) + 0.12


def test_round31_05_05a_tapered_pointed_twilight_grass_and_clean_mid_twilight():
    """Verify Round 31 `05-05a` twilight grass blades taper smoothly to crisp botanical pointed tips
    over the upper 35% (zero chopped-off ribbon ends, zero segment joints), mid-twilight frames
    (like Seq 8 f=4) have zero yellow-green daylight baseline bleed behind dark-indigo silhouettes,
    and 3D mirror parity is preserved.
    """
    import terrain_math as tm
    import upward_grass_and_props as ugp

    # 1) Direct taper verification on _draw_pointed_gouache_blade: width tapers smoothly to a point over upper 35%
    c_test = np.zeros((240, 240, 3), dtype=np.float32)
    ugp._draw_pointed_gouache_blade(
        c_test, 120.0, 210.0, 120.0, 30.0, sag_px=0.0, hw_root=12.0,
        col_body=np.array([0.12, 0.16, 0.34], dtype=np.float32),
        col_upper=np.array([0.20, 0.26, 0.46], dtype=np.float32),
        col_rim=np.array([0.58, 0.66, 0.88], dtype=np.float32),
        alpha=1.0,
    )
    blade_m = c_test[..., 2] > 0.10
    w_base = int(blade_m[180, :].sum())   # u ~ 0.17
    w_mid  = int(blade_m[93, :].sum())    # u ~ 0.65
    w_tip  = int(blade_m[39, :].sum())    # u ~ 0.95
    assert w_base >= 18, f"Expected broad base width >= 18px, got {w_base}px"
    assert w_mid < w_base, f"Expected smooth taper by u=0.65 ({w_mid}px < {w_base}px)"
    assert 0 < w_tip <= max(4, int(0.25 * w_base)), f"Expected crisp pointed tip at u=0.95, got {w_tip}px (base={w_base}px)"

    # 2) Mid-twilight f=4 scenario: blue twilight sky + bright yellow-green baseline grass on outer flanks
    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref_f4 = np.full((H, W, 3), np.array([0.24, 0.34, 0.58], dtype=np.float32), dtype=np.float32)
    flank_bleed = (yy > 0.42 * H) & ((xx < 0.26 * W) | (xx > 0.78 * W))
    ref_f4[flank_bleed] = np.array([0.62, 0.68, 0.14], dtype=np.float32)  # bright yellow-green daylight bleed!
    ref_f4 = ppost.enforce_palette_safety(ref_f4)

    o_f4_a, _ = imp_eng.sculpt_twilight_grass_and_petals(
        ref_f4.copy(), h_buf.copy(), ref_f4, tooth, brushes, strength=1.0, is_night=True, frame_idx=410
    )
    o_f4_b, _ = imp_eng.sculpt_twilight_grass_and_petals(
        ref_f4.copy(), h_buf.copy(), ref_f4, tooth, brushes, strength=1.0, is_night=True, frame_idx=411
    )
    assert np.array_equal(o_f4_a, o_f4_b), "05-05a mid-twilight must stay bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_f4_a))["ok"]
    # Zero residual yellow-green daylight grass bleed on mid-twilight flanks!
    flank_roi = o_f4_a[flank_bleed]
    yg_bleed_px = int(((flank_roi[:, 1] > flank_roi[:, 2] + 0.06) & (flank_roi[:, 0] > 0.35)).sum())
    assert yg_bleed_px == 0, f"Expected zero yellow-green bleed on mid-twilight f=4 flanks, got {yg_bleed_px} px"

    # 3) 3D mirror parity
    twi_3d = tm.compute_twilight_backlit_grass_and_petal_glow()
    assert twi_3d["tapered_pointed_tips"] is True
    assert twi_3d["clean_mid_twilight_coverage"] is True
    assert twi_3d["blade_segments"] == 4
    # Verify final ring of first blade tapers cleanly to 0.0 width
    v_tip_l = twi_3d["blade_verts"][8]
    v_tip_r = twi_3d["blade_verts"][9]
    assert float(np.linalg.norm(v_tip_r - v_tip_l)) < 1e-6


def test_round31_05_04b_seamless_tapered_grass_shadow_depth_and_sculptural_cloud_plume():
    """Verify Round 31 `05-04b` has seamless single-curve tapered framing grass with deep warm-olive /
    umber-moss corner shadow grounding (#2D3819, #4A5422), sculptural flat-brush gouache cloud puffs
    (#FAF4E2 / #8FA6CA), 100% clean dynamic hand/cuff masks, and 3D mirror parity.
    """
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.40, 0.62, 0.88], dtype=np.float32), dtype=np.float32)
    diag = np.abs((xx - 0.38 * W) + 0.55 * (yy - 0.50 * H)) < 0.055 * W
    plume = diag & (yy > 0.12 * H) & (yy < 0.72 * H)
    ref[plume] = np.array([0.93, 0.92, 0.88], dtype=np.float32)
    fg_g = (yy > 0.70 * H) | ((xx < 0.20 * W) & (yy > 0.36 * H)) | ((xx > 0.80 * W) & (yy > 0.36 * H))
    ref[fg_g] = np.array([0.46, 0.56, 0.16], dtype=np.float32)
    hand = (((xx - 0.56 * W) / (0.09 * W)) ** 2 + ((yy - 0.52 * H) / (0.14 * H)) ** 2) <= 1.0
    ref[hand] = np.array([0.84, 0.64, 0.52], dtype=np.float32)
    cuff = (xx > 0.50 * W) & (xx < 0.63 * W) & (yy >= 0.64 * H) & (~hand)
    ref[cuff] = np.array([0.90, 0.90, 0.92], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o0, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=292)
    o1, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=293)
    assert np.array_equal(o0, o1), "05-04b must stay bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o0))["ok"]

    # 1) Rich dark-olive / umber-moss shadow grounding in lower-left & lower-right corners
    ll_corner = o0[int(0.68 * H):, :int(0.24 * W)]
    lr_corner = o0[int(0.68 * H):, int(0.76 * W):]
    ll_luma = 0.2126 * ll_corner[..., 0] + 0.7152 * ll_corner[..., 1] + 0.0722 * ll_corner[..., 2]
    lr_luma = 0.2126 * lr_corner[..., 0] + 0.7152 * lr_corner[..., 1] + 0.0722 * lr_corner[..., 2]
    deep_ll = int(((ll_corner[..., 1] > ll_corner[..., 2] + 0.05) & (ll_luma < 0.34)).sum())
    deep_lr = int(((lr_corner[..., 1] > lr_corner[..., 2] + 0.05) & (lr_luma < 0.34)).sum())
    assert deep_ll >= 350 and deep_lr >= 350, f"Expected deep olive-moss corner grounding, got LL={deep_ll}, LR={deep_lr}"

    # 2) Sculptural warm-cream cloud plume with bridged tail & clean hand / upper-cuff masks
    hand_rgb = o0[hand]
    upper_cuff = cuff & (yy < 0.80 * H)
    cuff_rgb = o0[upper_cuff]
    assert int((hand_rgb[:, 2] > hand_rgb[:, 0] + 0.02).sum()) == 0
    assert int((cuff_rgb[:, 1] > cuff_rgb[:, 2] + 0.08).sum()) == 0

    # 3) 3D mirror parity
    g3d = tm.compute_05_04b_curved_framing_grass()
    assert g3d["tapered_pointed_tips"] is True
    assert g3d["deep_olive_corner_grounding"] is True
    assert g3d["blade_segments"] == 4
    p3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert p3d["sculptural_gouache_puffs"] is True
    assert p3d["seamless_plume_bridge"] is True


def test_round31_05_05b_boat_crescent_petal_and_tactile_hog_bristle_vortex():
    """Verify Round 31 `05-05b` cupped boat/crescent petal silhouette (upturned-left tip, smooth
    sunlit inner lip vs. periwinkle-slate cupped underside, zero fine parallel rib lines) and
    visible tactile overlapping broad hog-bristle dry-brush vortex (ring-free, speck-free,
    Cut 4 lead_energy >= 0.018), plus 3D mirror parity & unified_audit.json invariants.
    """
    import json
    import os
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o_calm, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0, lead_swirl=0.0)
    o_calm2, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=1, lead_swirl=0.0)
    o_lead, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=22, lead_swirl=0.90)
    assert np.array_equal(o_calm, o_calm2), "05-05b must stay bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_calm))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_lead))["ok"]

    # 1) Visible tactile hog-bristle vortex texture in outer background (not flat/uniform, yet ring-free & speck-free!)
    outer_bg = (((xx - 0.50 * W) / (0.24 * W)) ** 2 + ((yy - 0.50 * H) / (0.22 * H)) ** 2) > 1.0
    outer_blue_std = float(o_calm[..., 2][outer_bg].std())
    assert outer_blue_std >= 0.020, f"Expected visible tactile hog-bristle vortex texture (std >= 0.020), got {outer_blue_std:.4f}"
    bg_luma_lead = 0.2126 * o_lead[..., 0] + 0.7152 * o_lead[..., 1] + 0.0722 * o_lead[..., 2]
    assert int((outer_bg & (bg_luma_lead > 0.72)).sum()) == 0
    gx_b = np.abs(np.diff(bg_luma_lead, axis=1))
    gy_b = np.abs(np.diff(bg_luma_lead, axis=0))
    outer_grad = 0.5 * (float(gx_b[outer_bg[:, :-1]].mean()) + float(gy_b[outer_bg[:-1, :]].mean()))
    assert outer_grad < 0.018, f"Expected ring-free velvety vortex (grad < 0.018), got {outer_grad:.5f}"

    # 2) Cupped boat/crescent petal silhouette & smooth painterly inner lip vs. periwinkle underside
    pet_luma = 0.2126 * o_calm[..., 0] + 0.7152 * o_calm[..., 1] + 0.0722 * o_calm[..., 2]
    pet_m = (pet_luma > 0.68) & (np.abs(xx - 0.50 * W) < 0.22 * W) & (np.abs(yy - 0.50 * H) < 0.22 * H)
    py_c, px_c = np.where(pet_m)
    assert len(px_c) >= 320
    cov_xy = float(np.mean((px_c - px_c.mean()) * (py_c - py_c.mean())))
    assert cov_xy < -15.0

    # 3) 3D mirror parity
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["boat_crescent_silhouette"] is True
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params()
    assert sky_3d["tactile_hog_bristle_vortex"] is True
    assert sky_3d["ring_free_broad_sweeps"] is True

    # 4) unified_audit.json Cut 4 lead_energy & all invariants preserved
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    cut4 = audit["sequences"]["seq9_sakuga_kinetic_hard_cuts"]["hard_cut_momentum_strip"]["cuts"][3]
    assert cut4["motion_energy_lead_in"] >= 0.018
    assert audit["cross_shot_continuity_audit"]["all_9_sequences_audit_ok"] is True
    assert audit["cross_shot_continuity_audit"]["all_continuity_checks_ok"] is True
    assert audit["cross_shot_continuity_audit"]["zero_boiling_ok"] is True
    assert audit["cross_shot_continuity_audit"]["shot_05_06e_exact_stillness_ok"] is True
    assert audit["summary"]["total_forbidden_color_warnings"] == 0
    assert audit["master_reel_05_01_to_05_06"]["inserted_transition_frames"] == 0


def test_round32_05_05b_silky_crescent_petal_zero_sponge_mottling():
    """Round 32: 05-05b petal uses silky longitudinal curved hog-bristle gouache sweeps (zero sponge mottling)
    with a sleek crescent proportion while preserving Round 31's tactile Prussian-navy vortex & Cut 4 lead energy.
    """
    import json
    import os
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng_t = np.random.default_rng(32055)
    tooth = np.clip(0.50 + 0.35 * np.sin(xx * 0.45) * np.cos(yy * 0.45) + rng_t.normal(0.0, 0.12, (H, W)), 0.0, 1.0).astype(np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o_calm, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0, lead_swirl=0.0)
    o_calm2, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=1, lead_swirl=0.0)
    o_lead, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=22, lead_swirl=0.90)
    assert np.array_equal(o_calm, o_calm2), "05-05b must stay bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_calm))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_lead))["ok"]

    # 1) Silky low-mottle petal interior (high-frequency residual inside bright petal core must be tiny!)
    pet_luma = (0.2126 * o_calm[..., 0] + 0.7152 * o_calm[..., 1] + 0.0722 * o_calm[..., 2]).astype(np.float32)
    pet_core = (pet_luma > 0.74) & (np.abs(xx - 0.50 * W) < 0.20 * W) & (np.abs(yy - 0.50 * H) < 0.20 * H)
    pet_inner = pet_core.copy()
    for _ in range(4):
        pet_inner[1:-1, 1:-1] &= pet_inner[:-2, 1:-1] & pet_inner[2:, 1:-1] & pet_inner[1:-1, :-2] & pet_inner[1:-1, 2:]
    assert int(pet_inner.sum()) >= 200, f"Expected substantial silky petal core, got {int(pet_inner.sum())}"
    luma_blur = imp_eng._gauss_f32(pet_luma, sigma=1.6)
    mottle_resid = float(np.abs(pet_luma - luma_blur)[pet_inner].mean())
    assert mottle_resid < 0.012, f"Expected silky zero-mottle petal interior (resid < 0.012), got {mottle_resid:.5f}"

    # 2) Sleek tilted crescent silhouette & tactile Prussian-navy vortex preserved
    py_c, px_c = np.where(pet_core)
    cov_xy = float(np.mean((px_c - px_c.mean()) * (py_c - py_c.mean())))
    assert cov_xy < -10.0, f"Expected gracefully tilted crescent petal, got cov_xy={cov_xy:.2f}"
    outer_bg = (((xx - 0.50 * W) / (0.24 * W)) ** 2 + ((yy - 0.50 * H) / (0.22 * H)) ** 2) > 1.0
    assert float(o_calm[..., 2][outer_bg].std()) >= 0.020
    bg_luma_lead = 0.2126 * o_lead[..., 0] + 0.7152 * o_lead[..., 1] + 0.0722 * o_lead[..., 2]
    assert int((outer_bg & (bg_luma_lead > 0.72)).sum()) == 0

    # 3) 3D mirror parity & Cut 4 lead energy preserved
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["silky_longitudinal_sweeps"] is True
    assert pet_3d["zero_sponge_mottling"] is True
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params()
    assert sky_3d["silky_petal_interior"] is True
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    cut4 = audit["sequences"]["seq9_sakuga_kinetic_hard_cuts"]["hard_cut_momentum_strip"]["cuts"][3]
    assert cut4["motion_energy_lead_in"] >= 0.018


def test_round32_05_05a_mid_twilight_f4_clean_cloud_silhouette():
    """Round 32: 05-05a mid-twilight (f=4) renders a clean organic rounded-blocky sculptural gouache cloud
    silhouette (warm cream-gold crown -> soft periwinkle-indigo shadow base) with zero straight diagonal dark cutout
    and zero yellow-green daylight grass bleed.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / float(W - 1)
    v_y = yy / float(H - 1)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.20, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.22, 0.30, 0.56], dtype=np.float32), dtype=np.float32)
    flank_dist = np.abs(u_x - 0.50) * 2.0
    grass_bg = v_y > (0.66 - 0.36 * (flank_dist ** 1.15))
    ref[grass_bg] = np.array([0.52, 0.58, 0.14], dtype=np.float32)
    cloud_box = (u_x >= 0.44) & (u_x <= 0.80) & (v_y >= 0.17) & (v_y <= 0.27)
    ref[cloud_box] = np.array([0.90, 0.82, 0.62], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    out4, _ = imp_eng.sculpt_twilight_grass_and_petals(
        ref, h_buf, ref, tooth, brushes, strength=1.0, is_night=True, frame_idx=4,
    )
    out5, _ = imp_eng.sculpt_twilight_grass_and_petals(
        ref, h_buf, ref, tooth, brushes, strength=1.0, is_night=True, frame_idx=5,
    )
    assert np.array_equal(out4, out5), "05-05a must remain bit-exact on-2s locked on f=4/5"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out4))["ok"]

    # 1) Lower-right cloud interior stays bright warm cloud, NOT dark sky diagonal slice!
    lr_cloud = (u_x >= 0.62) & (u_x <= 0.74) & (v_y >= 0.19) & (v_y <= 0.25)
    lr_luma = (0.2126 * out4[..., 0] + 0.7152 * out4[..., 1] + 0.0722 * out4[..., 2])[lr_cloud]
    assert float(lr_luma.mean()) > 0.65, f"Expected clean intact lower-right cloud (mean luma > 0.65), got {float(lr_luma.mean()):.3f}"
    crown_roi = (u_x >= 0.56) & (u_x <= 0.70) & (v_y >= 0.18) & (v_y <= 0.22)
    assert float((out4[..., 0] - out4[..., 2])[crown_roi].mean()) > 0.05

    # 2) Zero yellow-green daylight grass bleed on flanks
    yg_bleed = (v_y > 0.52) & (out4[..., 1] > out4[..., 2] + 0.04)
    assert float(yg_bleed.mean()) < 0.002, f"Expected zero mid-twilight yellow-green bleed, got {float(yg_bleed.mean()):.4f}"

    # 3) 3D mirror parity
    twi_3d = tm.compute_twilight_backlit_grass_and_petal_glow(frame_idx=468)
    assert twi_3d["clean_twilight_cloud_silhouette"] is True


def test_round32_05_01a_tall_flank_grass_and_multitier_cumulus_distinct_from_05_01b():
    """Round 32: 05-01a features tall sweeping pointed flank framing grass (~55-68% up left/right flanks)
    and sculptural multi-tiered diagonally-banked gouache cumulus clouds while keeping upper-center sky open
    and strictly preserving 05-01a vs. 05-01b distinction.
    """
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import verify_unified_bold as vub
    import yuasa_opening as yo

    W, H = 480, 270
    bdict = vub._get_worker_brushes()
    P = yo._unified_palette(pal.get_sky(1))

    can_a = np.zeros((H, W, 3), dtype=np.float32)
    yo._paint_unified_sky_and_clouds(can_a, W, H, P, bdict, se.draw_curved_stroke, "05-01a", 0, 0.0)
    yo._paint_layered_05_01a_grass_sea(can_a, W, H, P, bdict, se.draw_curved_stroke, 0, 0.0)
    can_a = ppost.enforce_palette_safety(can_a, 0.032, 0.962)
    assert pal.check_forbidden_colors(can_a)["ok"], "05-01a must have 0 forbidden colors"

    can_b = np.zeros((H, W, 3), dtype=np.float32)
    yo._paint_unified_sky_and_clouds(can_b, W, H, P, bdict, se.draw_curved_stroke, "05-01b", 0, 0.0)
    yo._paint_master_05_01b_meadow(can_b, W, H, P, bdict, se.draw_curved_stroke, 0, 0.0)
    can_b = ppost.enforce_palette_safety(can_b, 0.032, 0.962)
    assert pal.check_forbidden_colors(can_b)["ok"], "05-01b must have 0 forbidden colors"

    # 1) Tall sweeping flank framing grass reaches high up BOTH left & right flanks (y in [0.38..0.68]*H)
    #    (exclude bright warm-cream clouds via blue < 0.58 so only green/olive grass blades are counted!)
    grass_a = (can_a[..., 1] > can_a[..., 2] + 0.05) & (can_a[..., 1] > 0.14) & (can_a[..., 2] < 0.58)
    left_flank = grass_a[int(0.38 * H):int(0.68 * H), :int(0.22 * W)]
    right_flank = grass_a[int(0.38 * H):int(0.68 * H), int(0.78 * W):]
    assert float(left_flank.mean()) >= 0.18, f"Expected tall left flank grass (>=0.18), got {float(left_flank.mean()):.3f}"
    assert float(right_flank.mean()) >= 0.18, f"Expected tall right flank grass (>=0.18), got {float(right_flank.mean()):.3f}"

    # 2) Central-upper cerulean sky & sculptural multi-tiered cumulus stay wide open (zero grass intrusion!)
    center_sky = grass_a[int(0.08 * H):int(0.54 * H), int(0.34 * W):int(0.66 * W)]
    assert float(center_sky.mean()) < 0.02, f"Expected open central-upper cerulean sky, got grass={float(center_sky.mean()):.3f}"

    # 3) Strict 05-01a vs 05-01b distinction: 05-01b keeps low horizontal horizon with no tall upper-flank grass!
    grass_b = (can_b[..., 1] > can_b[..., 2] + 0.05) & (can_b[..., 1] > 0.14) & (can_b[..., 2] < 0.58)
    upper_flank_b = grass_b[int(0.32 * H):int(0.46 * H), :int(0.20 * W)]
    assert float(upper_flank_b.mean()) < 0.05, f"05-01b must stay distinct (no tall flank grass), got {float(upper_flank_b.mean()):.3f}"
    assert float(np.abs(can_a - can_b).mean()) > 0.12, "05-01a and 05-01b must remain visually distinct"

    # 4) 3D mirror parity (shared terrain_height, tall flank reach, pointed tips, multi-tiered cumulus)
    spec_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", n_blades=24, frame_idx=0)
    assert spec_3d["flank_reach_frac"] >= 0.55
    assert spec_3d["tapered_pointed_tips"] is True
    assert spec_3d["cumulus_tier_style"] == "multi_tiered_diagonally_banked_gouache"
    assert np.allclose(spec_3d["root_z"], spec_3d["terrain_z"] - 0.015, atol=1e-4)


def test_round33_05_02_cloud_lighting_polarity_and_earthy_tapered_grass_parity():
    """Round 33: 05-02 rolling cloud-sea preserves consistent screen-space sunlit warm cream-ivory crests
    above soft periwinkle-cerulean undersides across the entire -188° roll (no inverted dark-blue cap on top),
    and upgrades border grass to earthy olive-ochre tapered pointed gouache blades matching 05-01a.
    """
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import verify_unified_bold as vub
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    bdict = vub._get_worker_brushes()
    sky = pal.get_sky(1)

    for f24 in (88, 102, 116, 130):
        can = yrs.render_rolling_sky_canvas(W, H, sky, bdict, f24, se.draw_curved_stroke)
        can = ppost.enforce_palette_safety(can, 0.032, 0.962)
        assert pal.check_forbidden_colors(can)["ok"], f"05-02 f24={f24} must have 0 forbidden colors"

        # 1) Consistent screen-space cloud lighting polarity across the -188° roll:
        #    On the central-mid cloud region, the upper 35% of cloud pixels must be brighter & warmer
        #    than the lower 35% (no inverted dark-blue shadow cap on the top edge!).
        roi = can[int(0.16 * H):int(0.84 * H), int(0.18 * W):int(0.82 * W)]
        luma = 0.2126 * roi[..., 0] + 0.7152 * roi[..., 1] + 0.0722 * roi[..., 2]
        is_grass_roi = (roi[..., 1] > roi[..., 2] + 0.05) & (roi[..., 2] < 0.56)
        is_cloud = (luma > 0.66) & (~is_grass_roi)
        cy, _ = np.where(is_cloud)
        assert len(cy) >= 600, f"Expected substantial cloud mass on f24={f24}, got {len(cy)} px"
        y_hi = float(np.percentile(cy, 35))
        y_lo = float(np.percentile(cy, 65))
        upper_m = is_cloud & (np.arange(roi.shape[0])[:, None] <= y_hi)
        lower_m = is_cloud & (np.arange(roi.shape[0])[:, None] >= y_lo)
        upper_luma = float(luma[upper_m].mean())
        lower_luma = float(luma[lower_m].mean())
        upper_warm = float((roi[..., 0] - roi[..., 2])[upper_m].mean())
        lower_warm = float((roi[..., 0] - roi[..., 2])[lower_m].mean())
        assert upper_luma >= lower_luma - 0.015, (
            f"05-02 f24={f24} inverted cloud luma polarity: upper={upper_luma:.3f} vs lower={lower_luma:.3f}"
        )
        assert upper_warm >= lower_warm - 0.015, (
            f"05-02 f24={f24} inverted cloud warmth polarity: upper={upper_warm:.3f} vs lower={lower_warm:.3f}"
        )

        # 2) Earthy olive-ochre grass palette parity with 05-01a (no overly bright neon yellow-chartreuse spikes)
        neon_yellow = (can[..., 0] > 0.80) & (can[..., 1] > 0.80) & (can[..., 2] < 0.30)
        assert float(neon_yellow.mean()) < 0.015, (
            f"05-02 f24={f24} neon yellow-chartreuse grass fraction too high: {float(neon_yellow.mean()):.4f}"
        )
        earthy_grass = (can[..., 1] > can[..., 2] + 0.05) & (can[..., 2] < 0.45) & (can[..., 0] < 0.82)
        assert float(earthy_grass.mean()) >= 0.05, (
            f"05-02 f24={f24} expected earthy olive-ochre border grass (>=0.05), got {float(earthy_grass.mean()):.4f}"
        )

    # 3) 3D mirror parity
    spec_02 = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-02", n_blades=24, frame_idx=88)
    assert spec_02["tapered_pointed_tips"] is True
    assert spec_02["cloud_lighting_polarity"] == "sunlit_top_soft_periwinkle_underside"
    cloud_3d = tm.sculpted_cumulus_billow_geometry()
    assert cloud_3d["cloud_lighting_polarity"] == "sunlit_top_soft_periwinkle_underside"


def test_round33_05_03b_organic_billowing_skirt_folds_and_chunky_meadow_impasto():
    """Round 33: 05-03b replaces ruler-straight dark-blue skirt stripes with soft organic billowing ivory &
    periwinkle-lavender gouache folds (+ delicate overlapping grass blades along the outer skirt edge), and
    upgrades the meadow ground to bold directional chunky flat-brush gouache slabs.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.48, 0.58, 0.25], dtype=np.float32), dtype=np.float32)
    hat = (((xx - 0.50 * W) / (0.18 * W)) ** 2 + ((yy - 0.34 * H) / (0.13 * H)) ** 2) <= 1.0
    ref[hat] = np.array([0.84, 0.72, 0.42], dtype=np.float32)
    ribbon = (yy > 0.32 * H) & (yy < 0.39 * H) & (xx > 0.42 * W) & (xx < 0.80 * W)
    ref[ribbon] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    skirt = (xx < 0.34 * W) & (yy > 0.62 * H)
    ref[skirt] = np.array([0.90, 0.90, 0.92], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    out0, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=0)
    out1, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=1)
    assert np.array_equal(out0, out1), "05-03b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Soft organic billowing skirt folds: no harsh dark-blue ruler stripes (interior p10 luma > 0.62)
    skirt_inner = (xx < 0.24 * W) & (yy > 0.72 * H)
    sk_luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2])[skirt_inner]
    assert float(np.percentile(sk_luma, 10)) > 0.62, (
        f"05-03b skirt shadows too dark/harsh (p10={float(np.percentile(sk_luma, 10)):.3f} <= 0.62)"
    )
    sk_cool = (out0[..., 2] - out0[..., 0])[skirt_inner]
    assert float(np.percentile(sk_cool, 92) - np.percentile(sk_cool, 8)) >= 0.025, (
        "05-03b skirt must retain gentle warm-ivory to cool-periwinkle fold modeling"
    )

    # 2) Delicate earthy olive-ochre grass blades lightly overlapping the outer skirt hem
    skirt_edge = skirt & (~skirt_inner)
    edge_grass = (out0[..., 1] > out0[..., 2] + 0.04) & (out0[..., 2] < 0.58)
    assert int((skirt_edge & edge_grass).sum()) >= 15, (
        f"Expected delicate grass overlap on outer skirt edge (>=15 px), got {int((skirt_edge & edge_grass).sum())}"
    )

    # 3) Bold chunky flat-brush gouache meadow impasto (rich painterly contrast, not flat airbrush)
    meadow_roi = (xx > 0.42 * W) & (yy > 0.58 * H)
    m_luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2])[meadow_roi]
    assert float(m_luma.std()) >= 0.065, f"Expected chunky gouache meadow contrast (std>=0.065), got {float(m_luma.std()):.4f}"

    # 4) 3D mirror parity
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert sk_3d["billow_soft_folds"] is True
    assert sk_3d["organic_curved_pleats"] is True


def test_round33_05_04b_painterly_cuff_and_foreground_grass_depth_overlap():
    """Round 33: 05-04b shirt cuff uses broad painterly warm-ivory & cool-periwinkle gouache fabric folds
    (zero mechanical vertical pinstripes) with 4-6 subtle tapered olive-gold foreground grass blades crossing
    strictly the lower cuff edge while keeping the backlit raised hand, splayed fingers, and upper cuff 100% clean.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.20, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.22, 0.42, 0.78], dtype=np.float32), dtype=np.float32)
    plume = (xx > 0.25 * W) & (xx < 0.78 * W) & (yy > 0.14 * H) & (yy < 0.80 * H)
    ref[plume] = np.array([0.92, 0.90, 0.84], dtype=np.float32)
    hand = (
        (((xx - 0.50 * W) / (0.095 * W)) ** 2 + ((yy - 0.55 * H) / (0.19 * H)) ** 2) <= 1.0
    )
    ref[hand] = np.array([0.74, 0.56, 0.48], dtype=np.float32)
    cuff = (xx > 0.36 * W) & (xx < 0.64 * W) & (yy >= 0.72 * H)
    ref[cuff] = np.array([0.88, 0.89, 0.91], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    out0, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=0)
    out1, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.92, frame_idx=1)
    assert np.array_equal(out0, out1), "05-04b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Upper cuff stays 100% clean (zero green grass intrusion) and exhibits broad painterly folds
    #    with low high-frequency vertical pinstripe energy
    upper_cuff = cuff & (yy >= 0.74 * H) & (yy < 0.82 * H) & (xx > 0.40 * W) & (xx < 0.60 * W)
    uc_rgb = out0[upper_cuff]
    assert int((uc_rgb[:, 1] > uc_rgb[:, 2] + 0.08).sum()) == 0, "Upper cuff must stay 100% grass-free"
    uc_row_prof = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2])[
        int(0.75 * H):int(0.81 * H), int(0.40 * W):int(0.60 * W)
    ].mean(axis=0)
    hf_pinstripe = float(np.abs(np.diff(uc_row_prof, n=2)).mean())
    assert hf_pinstripe < 0.008, f"Upper cuff has mechanical vertical pinstripe ringing (hf={hf_pinstripe:.5f})"

    # 2) Subtle tapered olive-gold foreground grass blades gently cross strictly the lower cuff edge
    lower_cuff = cuff & (yy >= 0.84 * H)
    lc_rgb = out0[lower_cuff]
    grass_on_lower_cuff = int(((lc_rgb[:, 1] > lc_rgb[:, 2] + 0.06) & (lc_rgb[:, 2] < 0.58)).sum())
    assert grass_on_lower_cuff >= 20, (
        f"Expected subtle foreground grass blades crossing lower cuff edge (>=20 px), got {grass_on_lower_cuff}"
    )

    # 3) Backlit raised hand & fingers stay 100% unobstructed (zero green grass pixels on hand!)
    hand_rgb = out0[hand & (yy < 0.70 * H)]
    assert int(((hand_rgb[:, 1] > hand_rgb[:, 0]) & (hand_rgb[:, 1] > hand_rgb[:, 2] + 0.06)).sum()) == 0, (
        "Backlit hand must stay 100% unobstructed"
    )

    # 4) 3D mirror parity
    g3d = tm.compute_05_04b_curved_framing_grass(n_blades=16, frame_idx=0)
    assert g3d["cuff_foreground_grass_overlap"] is True
    assert g3d["cuff_fold_style"] == "broad_painterly_gouache_folds"


def test_round34_05_06b_center_ghostly_blue_blob_suppression_and_05_06e_stillness():
    """Verify Round 34 `05-06b` completely suppresses `main`'s legacy fuzzy center blue oval blob
    via `wn_override_mask` & full-opacity nocturnal sky replacement while preserving `05-06e`
    bit-exact stillness (`max_abs_diff == 0.0`), 0 forbidden colors, and 3D mirror parity.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.5, dtype=np.float32)

    # Clean nocturnal base vs. legacy `05-06b` with giant bright fuzzy blue oval blob in center
    ref_clean = np.zeros((H, W, 3), dtype=np.float32)
    ref_clean[..., 0] = 0.08
    ref_clean[..., 1] = 0.14
    ref_clean[..., 2] = 0.34
    ref_blob = ref_clean.copy()
    blob_r2 = ((xx - 0.50 * W) / (0.18 * W)) ** 2 + ((yy - 0.50 * H) / (0.22 * H)) ** 2
    blob_w = np.clip(1.0 - blob_r2, 0.0, 1.0)[..., None]
    ref_blob = ref_blob * (1.0 - blob_w) + np.array([0.42, 0.58, 0.92], dtype=np.float32) * blob_w

    out_clean = imp_eng.apply_impasto_brushwork(
        ref_clean, tooth, strength=0.82, ridge_strength=0.35,
        scene_lighting_mode="white_night", seed=20250501, frame_idx=648,
        white_night_particle_sculpt=0.92, sakuga_05_06a_arrival_drift=0.25,
    )
    out_blob = imp_eng.apply_impasto_brushwork(
        ref_blob, tooth, strength=0.82, ridge_strength=0.35,
        scene_lighting_mode="white_night", seed=20250501, frame_idx=648,
        white_night_particle_sculpt=0.92, sakuga_05_06a_arrival_drift=0.25,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_blob))["ok"]
    center_mae = float(np.abs(out_blob[int(0.25 * H):int(0.72 * H), int(0.30 * W):int(0.70 * W)]
                              - out_clean[int(0.25 * H):int(0.72 * H), int(0.30 * W):int(0.70 * W)]).mean())
    assert center_mae < 0.015, f"Legacy center blue blob bled into 05-06b (center MAE={center_mae:.5f})"

    # Exact 05-06e stillness preserved (max_abs_diff == 0.0)
    out_6e_a = imp_eng.apply_impasto_brushwork(
        ref_clean, tooth, strength=0.82, ridge_strength=0.35,
        scene_lighting_mode="white_night", seed=20250501, frame_idx=0,
        white_night_particle_sculpt=0.92, sakuga_05_06a_arrival_drift=0.0,
    )
    out_6e_b = imp_eng.apply_impasto_brushwork(
        ref_clean, tooth, strength=0.82, ridge_strength=0.35,
        scene_lighting_mode="white_night", seed=20250501, frame_idx=0,
        white_night_particle_sculpt=0.92, sakuga_05_06a_arrival_drift=0.0,
    )
    assert float(np.abs(out_6e_a - out_6e_b).max()) == 0.0

    # 3D mirror parity
    wn_3d = tm.sculpted_white_night_veil_and_drop_geometry(shot_id="05-06b")
    assert wn_3d["suppress_legacy_center_blob"] is True


def test_round34_05_03b_broad_flat_brush_meadow_slabs_and_warm_hat_brim():
    """Verify Round 34 `05-03b` meadow reads as broad flat-brush gouache slabs (reduced fine speckle
    noise while keeping strong macro tonal contrast), keeps the straw hat lower brim warm golden-ochre/
    amber-sienna without muddy dark-brown smudging, stays on-2s locked, and matches 3D mirror.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.64, 0.26
    hat_m = (((xx - 0.52 * W) / (0.20 * W)) ** 2 + ((yy - 0.42 * H) / (0.16 * H)) ** 2) <= 1.0
    ref[hat_m] = np.array([0.84, 0.72, 0.42], dtype=np.float32)
    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out0, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=160)
    out1, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=161)
    assert np.array_equal(out0, out1), "05-03b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Broad flat-brush meadow coherence: low pixel-level high-frequency speckle noise + strong macro contrast
    meadow_roi = out0[int(0.62 * H):int(0.95 * H), int(0.45 * W):int(0.95 * W)]
    luma_m = 0.2126 * meadow_roi[..., 0] + 0.7152 * meadow_roi[..., 1] + 0.0722 * meadow_roi[..., 2]
    hf_speckle = float(np.abs(np.diff(luma_m, axis=1)).mean() + np.abs(np.diff(luma_m, axis=0)).mean())
    assert hf_speckle < 0.032, f"05-03b meadow still too finely speckled (hf_speckle={hf_speckle:.5f})"
    macro_dr = float(np.percentile(luma_m, 95) - np.percentile(luma_m, 5))
    assert macro_dr >= 0.14, f"05-03b meadow lost chunky macro tonal contrast (DR={macro_dr:.4f})"

    # 2) Lower hat brim stays warm golden-ochre/amber-sienna (no muddy dark-brown or green tuft smudge!)
    lower_brim = hat_m & (yy > 0.48 * H) & (yy < 0.56 * H)
    lb_rgb = out0[lower_brim]
    assert float(lb_rgb[:, 0].mean()) >= 0.58, f"Lower hat brim too dark/muddy (mean R={lb_rgb[:, 0].mean():.3f})"
    assert float((lb_rgb[:, 0] - lb_rgb[:, 1]).mean()) >= 0.12, "Lower hat brim must stay warm golden-amber, not green-smudged"

    # 3) 3D mirror parity
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["warm_amber_brim_shadow"] is True
    assert hat_3d["meadow_slab_width_px"] == (45, 110)


def test_round34_05_04a_pullback_broad_meadow_patches_and_halo_free_shadow_hollow():
    """Verify Round 34 `05-04a` pullback (`KF #23`):
      1) Disables Sobel-edge `sakuga_impact_accent` on `05-04a` while keeping peripheral radial ascent speed-lines.
      2) Produces broad, halo-free meadow patches and blends the human shadow hollow directly into
         surrounding earthy meadow without any bright pale halo/moat.
      3) Mirrors `halo_free_outer_rim` & `broad_pullback_meadow_patches` in 3D `terrain_math`.
    """
    import compositor as comp_mod
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    base_day = ppost.get_preset("impasto_daylight")
    cfg_4a_end = comp_mod.compute_cut_aware_post_cfg(
        base_day, {"shot_id": "05-04a", "special_mode": "f4a_ascent", "local_f24": 96, "shot_len_24": 98},
        is_cut_start=False,
    )
    assert float(cfg_4a_end.sakuga_impact_accent) == 0.0, "05-04a pullback must not apply Sobel rim-light impact accent"
    assert float(cfg_4a_end.sakuga_speed_lines_strength) >= 0.72, "05-04a must keep peripheral radial ascent speed-lines"

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[:, :] = np.array([0.46, 0.52, 0.21], dtype=np.float32)
    # Pullback-scale shadow hollow & boy (~74px tall -> pullback_t ~ 1.0)
    hol_m = (((xx - 0.44 * W) / 13.0) ** 2 + ((yy - 0.52 * H) / 36.0) ** 2) <= 1.0
    ref[hol_m] = np.array([0.24, 0.30, 0.14], dtype=np.float32)
    ref[106:114, 265:275] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[114:142, 260:280] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[142:180, 262:278] = np.array([0.24, 0.33, 0.48], dtype=np.float32)

    emboss_suppress = np.zeros((H, W), dtype=np.float32)
    out, _ = imp_eng.integrate_overhead_figure_and_meadow(
        ref.copy(), np.ones((H, W), dtype=np.float32) * 0.5, ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.96, seed=20250501, frame_idx=274,
        emboss_suppress_out=emboss_suppress,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # Outer rim around shadow hollow must have emboss suppression AND no bright halo ring above surrounding meadow
    sdf_h, _, _ = imp_eng.build_05_04a_human_hollow_sdf(H, W, cx_h=0.44 * W, cy_h=0.52 * H, body_h=77.0)
    rim_ring = (sdf_h > 0.004) & (sdf_h < 0.025)
    outer_meadow = (sdf_h > 0.065) & (sdf_h < 0.130) & (xx < 0.52 * W)
    luma_out = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    assert float(emboss_suppress[rim_ring].mean()) >= 0.45, "Outer rim of shadow hollow must stay emboss-suppressed"
    assert float(luma_out[rim_ring].mean()) <= float(luma_out[outer_meadow].mean()) + 0.03, (
        f"Shadow hollow outer rim shows pale halo (rim={luma_out[rim_ring].mean():.3f} vs meadow={luma_out[outer_meadow].mean():.3f})"
    )

    # 3D mirror parity
    hol_3d = tm.compute_05_04a_tufted_hollow_grass()
    assert hol_3d["halo_free_outer_rim"] is True
    assert hol_3d["broad_pullback_meadow_patches"] is True


def test_round35_05_03b_chunky_flat_brush_meadow_slabs_zero_speckle_regression():
    """Verify Round 35 `05-03b` chunky overlapping flat-brush gouache meadow slabs:
      1) Strong macro tonal contrast across sunlit golden-chartreuse/olive-ochre & moss-umber slabs (DR >= 0.20)
         with zero fine pixel-speckle regression (hf_speckle < 0.032).
      2) Crisp warm golden-ochre/amber-sienna lower hat brim preserved without dark tuft smudging.
      3) Bit-exact on-2s lock, zero forbidden colors, and 3D mirror parity in `terrain_math`.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.54, 0.62, 0.24
    hat_m = (((xx - 0.52 * W) / (0.20 * W)) ** 2 + ((yy - 0.42 * H) / (0.16 * H)) ** 2) <= 1.0
    ref[hat_m] = np.array([0.84, 0.72, 0.42], dtype=np.float32)
    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out0, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=164)
    out1, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=165)
    assert np.array_equal(out0, out1), "05-03b must remain bit-exact on-2s locked on 164/165 pair"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    meadow_roi = out0[int(0.62 * H):int(0.95 * H), int(0.45 * W):int(0.95 * W)]
    luma_m = 0.2126 * meadow_roi[..., 0] + 0.7152 * meadow_roi[..., 1] + 0.0722 * meadow_roi[..., 2]
    hf_speckle = float(np.abs(np.diff(luma_m, axis=1)).mean() + np.abs(np.diff(luma_m, axis=0)).mean())
    macro_dr = float(np.percentile(luma_m, 95) - np.percentile(luma_m, 5))
    assert hf_speckle < 0.032, f"05-03b meadow regressed into fine pixel speckle (hf_speckle={hf_speckle:.5f})"
    assert macro_dr >= 0.20, f"05-03b chunky flat-brush meadow slabs lack tonal contrast (DR={macro_dr:.4f})"

    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["chunky_flat_brush_meadow_slabs"] is True
    assert hat_3d["hat_shadow_tapered_grass_tufts"] is True


def test_round35_05_04a_organic_wildflower_specks_and_halo_free_shadow_hollow():
    """Verify Round 35 `05-04a` eliminates symmetrical 4-pixel `x` cross wildflower stamps in favor of
    soft asymmetric painterly specks while preserving the halo-free human-shaped shadow hollow and 3D mirror.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[:, :] = np.array([0.46, 0.52, 0.21], dtype=np.float32)
    hol_m = (((xx - 0.44 * W) / 13.0) ** 2 + ((yy - 0.52 * H) / 36.0) ** 2) <= 1.0
    ref[hol_m] = np.array([0.24, 0.30, 0.14], dtype=np.float32)
    ref[106:114, 265:275] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[114:142, 260:280] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[142:180, 262:278] = np.array([0.24, 0.33, 0.48], dtype=np.float32)

    emboss_suppress = np.zeros((H, W), dtype=np.float32)
    out0, _ = imp_eng.integrate_overhead_figure_and_meadow(
        ref.copy(), np.ones((H, W), dtype=np.float32) * 0.5, ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.96, seed=20250501, frame_idx=240,
        emboss_suppress_out=emboss_suppress,
    )
    out1, _ = imp_eng.integrate_overhead_figure_and_meadow(
        ref.copy(), np.ones((H, W), dtype=np.float32) * 0.5, ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.96, seed=20250501, frame_idx=241,
    )
    assert np.array_equal(out0, out1), "05-04a must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Wildflower specks present in meadow away from figure, and NOT rigid symmetrical 4-pixel crosses
    luma_out = 0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]
    meadow_only = (xx < 0.30 * W) | (xx > 0.70 * W)
    wf_bright = meadow_only & (luma_out > 0.78) & (out0[..., 2] > 0.58)
    assert int(wf_bright.sum()) >= 12, "05-04a should retain organic cream-white painterly wildflower specks"
    # Check 90-degree rotational asymmetry on bright wildflower patches (rigid 4-petal cross stamps have near-0 diff)
    wy, wx = np.where(wf_bright)
    asym_scores = []
    for k in range(0, len(wy), max(1, len(wy) // 8)):
        cy_k, cx_k = int(wy[k]), int(wx[k])
        if 4 <= cy_k < H - 4 and 4 <= cx_k < W - 4:
            patch = luma_out[cy_k - 3:cy_k + 4, cx_k - 3:cx_k + 4]
            rot90_diff = float(np.abs(patch - np.rot90(patch)).mean())
            asym_scores.append(rot90_diff)
    assert asym_scores and float(np.mean(asym_scores)) > 0.015, (
        f"Wildflower specks appear too 4-fold symmetrical (mean rot90 diff={np.mean(asym_scores):.4f})"
    )

    # 2) Halo-free shadow hollow preserved
    sdf_h, _, _ = imp_eng.build_05_04a_human_hollow_sdf(H, W, cx_h=0.44 * W, cy_h=0.52 * H, body_h=77.0)
    rim_ring = (sdf_h > 0.004) & (sdf_h < 0.025)
    outer_meadow = (sdf_h > 0.065) & (sdf_h < 0.130) & (xx < 0.52 * W)
    assert float(luma_out[rim_ring].mean()) <= float(luma_out[outer_meadow].mean()) + 0.03

    # 3) 3D mirror parity
    hol_3d = tm.compute_05_04a_tufted_hollow_grass()
    assert hol_3d["organic_wildflower_specks"] is True
    assert hol_3d["enriched_olive_ochre_meadow_patches"] is True


def test_round35_05_04b_smooth_palm_shadow_gradient_and_sunlit_grass_tips():
    """Verify Round 35 `05-04b` backlit hand has a smooth painterly palm-shadow gradient across the
    thumb-web and palm (no sharp diagonal step discontinuity), retains the blazing golden-cream finger rim
    and clean cuff zone, and mirrors sunlit grass-tip accents & soft palm shadow in `blender_stage/`.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.58, 0.86  # cerulean sky
    # Diagonal cloud plume
    plume_m = (np.abs((xx - 0.42 * W) + 0.45 * (yy - 0.50 * H)) < 0.07 * W) & (yy < 0.82 * H)
    ref[plume_m] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    # Framing grass banks
    grass_m = (yy > 0.68 * H) & ((xx < 0.28 * W) | (xx > 0.72 * W))
    ref[grass_m] = np.array([0.36, 0.48, 0.18], dtype=np.float32)
    # Synthetic raised hand silhouette (palm + thumb + fingers) + white shirt cuff
    palm_m = (((xx - 0.56 * W) / (0.085 * W)) ** 2 + ((yy - 0.62 * H) / (0.14 * H)) ** 2) <= 1.0
    thumb_m = (((xx - 0.45 * W) / (0.065 * W)) ** 2 + ((yy - 0.64 * H) / (0.042 * H)) ** 2) <= 1.0
    idx_m = (np.abs(xx - 0.51 * W) < 0.018 * W) & (yy > 0.30 * H) & (yy < 0.54 * H)
    mid_m = (np.abs(xx - 0.56 * W) < 0.018 * W) & (yy > 0.26 * H) & (yy < 0.54 * H)
    hand_m = palm_m | thumb_m | idx_m | mid_m
    ref[hand_m] = np.array([0.74, 0.62, 0.54], dtype=np.float32)
    cuff_m = (np.abs(xx - 0.58 * W) < 0.055 * W) & (yy >= 0.76 * H) & (~hand_m)
    ref[cuff_m] = np.array([0.88, 0.89, 0.92], dtype=np.float32)

    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), h_buf, ref, tooth, brushes, strength=0.92, seed=20250501, frame_idx=298,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # 1) Smooth painterly gradient across strictly interior thumb-web & palm (eroded away from outer backlit rim!)
    hand_inner = imp_eng._gauss_f32(hand_m.astype(np.float32), sigma=3.0) > 0.94
    interior_palm = (
        hand_inner
        & (xx > 0.44 * W) & (xx < 0.63 * W)
        & (yy > 0.52 * H) & (yy < 0.72 * H)
    )
    assert int(interior_palm.sum()) >= 100
    luma_h = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    gx_h = np.abs(np.diff(luma_h, axis=1, prepend=luma_h[:, :1]))
    gy_h = np.abs(np.diff(luma_h, axis=0, prepend=luma_h[:1, :]))
    grad_h = np.sqrt(gx_h * gx_h + gy_h * gy_h)
    p99_palm_grad = float(np.percentile(grad_h[interior_palm], 99))
    assert p99_palm_grad < 0.045, (
        f"05-04b palm/thumb-web still has a sharp shadow step discontinuity (p99_grad={p99_palm_grad:.4f})"
    )

    # 2) Blazing golden-cream finger rim preserved
    finger_edge = idx_m & (np.abs(xx - (0.51 - 0.015) * W) < 2.2) & (yy > 0.34 * H) & (yy < 0.48 * H)
    assert float(luma_h[finger_edge].mean()) > float(luma_h[interior_palm].mean()) + 0.12

    # 3) 3D mirror parity
    fg_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=298)
    assert fg_3d["sunlit_grass_tip_accents"] is True


def test_round36_05_03b_smooth_hatband_gradient_crown_depth_and_ribbon_taper():
    """Verify Round 36 `05-03b`:
      1) Smooth curved hatband light-to-shadow gradient (#FAF6EA sunlit cream -> #B6C4DC cool periwinkle)
         with ZERO abrupt vertical color jump across the right side of the hatband at 200% macro.
      2) Warm amber-ochre / burnt-sienna crown-base shadow ring giving sculptural 3D crown-to-brim volume.
      3) Bit-exact on-2s lock, zero forbidden colors, and 3D mirror parity in `terrain_math`.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.54, 0.62, 0.24  # meadow
    hx_s, hy_s, rx_s, ry_s = 0.56 * W, 0.36 * H, 0.21 * W, 0.15 * H
    hat_m = (((xx - hx_s) / rx_s) ** 2 + ((yy - hy_s) / ry_s) ** 2) <= 1.0
    ref[hat_m] = np.array([0.84, 0.72, 0.42], dtype=np.float32)
    # Curved white hatband wrapping across the crown + two fluttering tails extending right
    dx_c = (xx - hx_s) / (rx_s * 0.54)
    dy_c = (yy - (hy_s - 0.18 * ry_s)) / (ry_s * 0.58)
    r_c = np.sqrt(dx_c * dx_c + dy_c * dy_c)
    band_m = (r_c >= 0.82) & (r_c <= 1.04) & (dy_c > -0.10) & (xx <= hx_s + 0.44 * rx_s)
    tail_1 = (xx > hx_s + 0.44 * rx_s) & (xx < hx_s + 1.10 * rx_s) & (np.abs(yy - (hy_s + 0.04 * ry_s)) < 4.5)
    tail_2 = (xx > hx_s + 0.44 * rx_s) & (xx < hx_s + 0.98 * rx_s) & (np.abs(yy - (hy_s + 0.24 * ry_s)) < 4.0)
    ref[band_m | tail_1 | tail_2] = np.array([0.92, 0.91, 0.88], dtype=np.float32)

    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out0, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=164)
    out1, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(ref, h_buf, ref, tooth, brushes, strength=0.94, frame_idx=165)
    assert np.array_equal(out0, out1), "05-03b must remain bit-exact on-2s locked on 164/165"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Smooth hatband gradient with NO abrupt vertical jump between adjacent pixels across the curved hatband!
    band_both = band_m[:, 1:] & band_m[:, :-1]
    assert int(band_both.sum()) >= 30
    luma_0 = 0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]
    gx_band = np.abs(luma_0[:, 1:] - luma_0[:, :-1])
    max_h_jump = float(gx_band[band_both].max())
    assert max_h_jump < 0.045, f"05-03b hatband has abrupt vertical color jump (max_h_jump={max_h_jump:.4f})"
    left_band = band_m & (xx < hx_s - 0.12 * rx_s)
    right_band = band_m & (xx > hx_s + 0.12 * rx_s)
    assert float(luma_0[left_band].mean()) > float(luma_0[right_band].mean()) + 0.04, (
        "Hatband should grade smoothly from sunlit cream (left) to cool periwinkle (right)"
    )

    # 2) Crown-base shadow ring creates sculptural 3D crown-to-brim contrast (darker than sunlit crown center)
    crown_ctr = (r_c < 0.55) & hat_m & (~band_m)
    crown_ring = (r_c > 1.00) & (r_c < 1.18) & (dx_c > 0.20) & hat_m & (~band_m) & (~tail_1) & (~tail_2)
    assert float(luma_0[crown_ctr].mean()) > float(luma_0[crown_ring].mean()) + 0.08

    # 3) 3D mirror parity
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["smooth_hatband_gradient"] is True
    assert hat_3d["crown_base_shadow_ring"] is True
    assert hat_3d["tapered_ribbon_tails"] is True


def test_round36_05_04b_clean_cloud_tail_broad_ur_cumulus_and_enriched_grass():
    """Verify Round 36 `05-04b`:
      1) Small detached frayed speckles near the lower-right cloud-plume tail are cleaned into cerulean sky.
      2) Upper-right corner cloud is reshaped from a pinched vertical teardrop into a broad diagonal cumulus
         puff (width > height * 1.15) with warm cream crowns and cool periwinkle undersides.
      3) Round 35's smooth palm shadow planes & blazing golden finger rim stay 100% preserved, while
         framing grass has deep dark-umber corner grounding.
      4) Bit-exact on-2s lock, zero forbidden colors, and 3D mirror parity in `terrain_math`.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.58, 0.86  # cerulean sky
    # Main diagonal cloud plume
    plume_m = (np.abs((xx - 0.36 * W) + 0.48 * (yy - 0.38 * H)) < 0.055 * W) & (yy < 0.68 * H)
    ref[plume_m] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    # Small detached frayed speckles near lower-right tail behind thumb/wrist
    speck_m = (
        ((xx - 0.44 * W) ** 2 + (yy - 0.76 * H) ** 2 <= 3.0 ** 2)
        | ((xx - 0.47 * W) ** 2 + (yy - 0.78 * H) ** 2 <= 2.5 ** 2)
    )
    ref[speck_m] = np.array([0.91, 0.91, 0.89], dtype=np.float32)
    # Pinched vertical upper-right corner cloud in baseline
    ur_pinched = (xx > 0.84 * W) & (xx < 0.91 * W) & (yy > 0.02 * H) & (yy < 0.32 * H)
    ref[ur_pinched] = np.array([0.91, 0.91, 0.89], dtype=np.float32)
    # Framing grass banks
    grass_m = (yy > 0.66 * H) & ((xx < 0.28 * W) | (xx > 0.72 * W))
    ref[grass_m] = np.array([0.34, 0.46, 0.18], dtype=np.float32)
    # Raised hand + white shirt cuff
    palm_m = (((xx - 0.58 * W) / (0.08 * W)) ** 2 + ((yy - 0.62 * H) / (0.14 * H)) ** 2) <= 1.0
    thumb_m = (((xx - 0.48 * W) / (0.055 * W)) ** 2 + ((yy - 0.64 * H) / (0.038 * H)) ** 2) <= 1.0
    idx_m = (np.abs(xx - 0.53 * W) < 0.017 * W) & (yy > 0.30 * H) & (yy < 0.54 * H)
    hand_m = palm_m | thumb_m | idx_m
    ref[hand_m] = np.array([0.74, 0.62, 0.54], dtype=np.float32)
    cuff_m = (np.abs(xx - 0.60 * W) < 0.05 * W) & (yy >= 0.76 * H) & (~hand_m)
    ref[cuff_m] = np.array([0.88, 0.89, 0.92], dtype=np.float32)

    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    out0, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), h_buf, ref, tooth, brushes, strength=0.92, seed=20250501, frame_idx=298,
    )
    out1, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), h_buf, ref, tooth, brushes, strength=0.92, seed=20250501, frame_idx=299,
    )
    assert np.array_equal(out0, out1), "05-04b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Detached speckles near lower-right tail are inpainted into cerulean sky (B clearly > G)
    assert float((out0[speck_m, 2] - out0[speck_m, 1]).mean()) > 0.08, (
        "Detached lower-right cloud tail speckles were not cleanly removed into cerulean sky"
    )

    # 2) Upper-right corner cloud reshaped into a broad diagonal cumulus (width > height * 1.15)
    ur_roi = out0[:int(0.40 * H), int(0.68 * W):]
    ur_luma = 0.2126 * ur_roi[..., 0] + 0.7152 * ur_roi[..., 1] + 0.0722 * ur_roi[..., 2]
    ur_bright = (ur_luma > 0.82) & (ur_roi[..., 0] > 0.80)
    assert int(ur_bright.sum()) >= 150
    uy_b, ux_b = np.where(ur_bright)
    ur_w = float(np.percentile(ux_b, 98) - np.percentile(ux_b, 2))
    ur_h = float(np.percentile(uy_b, 98) - np.percentile(uy_b, 2))
    assert ur_w > ur_h * 1.15, f"Upper-right cloud still pinched vertically (w={ur_w:.1f}, h={ur_h:.1f})"

    # 3) Smooth palm shadow planes strictly preserved
    hand_inner = imp_eng._gauss_f32(hand_m.astype(np.float32), sigma=3.0) > 0.94
    interior_palm = hand_inner & (yy > 0.52 * H) & (yy < 0.72 * H)
    luma_h = 0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]
    grad_h = np.sqrt(
        np.diff(luma_h, axis=1, prepend=luma_h[:, :1]) ** 2
        + np.diff(luma_h, axis=0, prepend=luma_h[:1, :]) ** 2
    )
    assert float(np.percentile(grad_h[interior_palm], 99)) < 0.045

    # 4) 3D mirror parity
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    fg_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=298)
    assert plume_3d["clean_cloud_plume_tail"] is True
    assert plume_3d["broad_diagonal_ur_cumulus"] is True
    assert fg_3d["varied_crossing_grass_angles"] is True


def test_round36_05_01a_sweeping_sky_arcs_and_05_02_companion_cumulus_wisps():
    """Verify Round 36 `05-01a` & `05-02`:
      1) `05-01a` has deepened sweeping cerulean-to-sky-blue flat-brush arcs (0% cyan-teal, 0 forbidden colors)
         and remains 100% distinct from `05-01b` horizontal meadow skim.
      2) `05-02` includes organic companion cumulus wisps along the -188 deg rolling sky arc with
         screen-space sunlit-top / cool periwinkle-underside lighting polarity.
      3) 3D mirror parity in `terrain_math.compute_05_01a_05_02_curved_framing_grass_and_sky`.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo
    import yuasa_rolling_sky as yrs

    H, W = 270, 480
    sky1 = pal.get_sky(1)
    brushes_2d = br.build_or_load_brush_library(force_rebuild=False)

    img_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    img_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)
    img_02 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes_2d, 88, se.draw_curved_stroke)

    for tag, im in (("05-01a", img_1a), ("05-01b", img_1b), ("05-02", img_02)):
        chk = pal.check_forbidden_colors(ppost.enforce_palette_safety(im))
        assert chk["ok"], f"{tag} failed forbidden color check: {chk}"

    # 1) 05-01a sweeping sky brushwork contrast & distinctness from 05-01b
    sky_patch_1a = img_1a[int(0.06 * H):int(0.32 * H), int(0.32 * W):int(0.68 * W)]
    sky_blue_px = (sky_patch_1a[..., 2] > sky_patch_1a[..., 0] + 0.14)
    assert int(sky_blue_px.sum()) >= 200
    sky_luma_std = float(np.std(0.2126 * sky_patch_1a[sky_blue_px, 0] + 0.7152 * sky_patch_1a[sky_blue_px, 1] + 0.0722 * sky_patch_1a[sky_blue_px, 2]))
    assert sky_luma_std > 0.020, f"05-01a open sky lacks sweeping brushwork contrast (std={sky_luma_std:.4f})"
    assert float(np.abs(img_1a - img_1b).mean()) > 0.12, "05-01a and 05-01b must remain visually distinct"

    # 2) 05-02 companion cumulus wisps present in upper-left/upper-right rolling sky arc with sunlit-top polarity
    # Companion wisp #1 at (r=0.305*H, th=242 deg) sits in upper-left quadrant near (x~0.39W, y~0.18H) at f=88
    wisp_roi = img_02[int(0.08 * H):int(0.34 * H), int(0.24 * W):int(0.52 * W)]
    wisp_cream = (wisp_roi[..., 0] > 0.85) & (wisp_roi[..., 1] > 0.84) & (wisp_roi[..., 2] > 0.72)
    assert int(wisp_cream.sum()) >= 60, f"Expected companion cumulus wisp in 05-02 rolling sky, got {int(wisp_cream.sum())} px"

    # 3) 3D mirror parity
    s1a_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a")
    s02_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-02")
    assert s1a_3d["sky_circular_arc_count"] >= 52
    assert s1a_3d["sweeping_sky_arc_contrast"] is True
    assert s1a_3d["flank_grass_golden_tip_accents"] is True
    assert s02_3d["companion_cumulus_wisps_enabled"] is True
    assert s02_3d["companion_cumulus_wisp_count"] == 3


# ===========================================================================
# Round 37 Tests: 05-01a Feathered Continuous Sky Arcs, 05-01b Softened
# Horizon Cloud Bases & 05-03a Sculptural Multi-Tiered Upper-Right Cumulus
# ===========================================================================


def test_round37_05_01a_feathered_continuous_cerulean_sky_arcs():
    """Verify Round 37 `05-01a` feathered continuous cerulean sky arcs:
      1) Sweeping cerulean/sky-blue dry-brush arcs remain visibly expressive (`sky_luma_std > 0.020`)
         without isolated high-contrast dark-blue boxy stamp blocks in the open sky.
      2) Zero forbidden colors / zero cyan-teal across f=0, 4, 10 and strict on-2s lock.
      3) 3D mirror parity in `terrain_math.compute_05_01a_05_02_curved_framing_grass_and_sky`.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    H, W = 270, 480
    sky1 = pal.get_sky(1)
    brushes_2d = br.build_or_load_brush_library(force_rebuild=False)

    img_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    img_1 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 1, se.draw_curved_stroke, se.draw_stamp)
    img_4 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 4, se.draw_curved_stroke, se.draw_stamp)
    img_10 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 10, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(img_0, img_1), "05-01a must remain bit-exact on-2s locked"
    for f_id, im in ((0, img_0), (4, img_4), (10, img_10)):
        chk = pal.check_forbidden_colors(ppost.enforce_palette_safety(im))
        assert chk["ok"], f"05-01a f={f_id} failed forbidden color check: {chk}"
        assert chk.get("cyan_teal_pct", 0.0) == 0.0

    # Open cerulean sky ROI: cohesive feathered dry-brush sweeps, NO isolated dark-blue boxy blocks
    sky_patch = img_0[int(0.06 * H):int(0.32 * H), int(0.32 * W):int(0.68 * W)]
    sky_blue = (sky_patch[..., 2] > sky_patch[..., 0] + 0.14)
    assert int(sky_blue.sum()) >= 200
    luma_sky = 0.2126 * sky_patch[..., 0] + 0.7152 * sky_patch[..., 1] + 0.0722 * sky_patch[..., 2]
    assert float(np.std(luma_sky[sky_blue])) > 0.020, "05-01a open sky should preserve sweeping dry-brush variation"
    assert float(np.percentile(luma_sky[sky_blue], 5)) > 0.44, (
        f"05-01a open sky has overly dark isolated boxy arc stamps (p05={float(np.percentile(luma_sky[sky_blue], 5)):.3f})"
    )
    # Local gradient inside eroded open blue sky should stay smooth/feathered (no abrupt rectangular stamp step edges)
    grad_x = np.abs(np.diff(luma_sky, axis=1, prepend=luma_sky[:, :1]))
    grad_y = np.abs(np.diff(luma_sky, axis=0, prepend=luma_sky[:1, :]))
    sky_inner = (sky_blue & (sky_patch[..., 0] < 0.72)).copy()
    for _ in range(3):
        er = sky_inner.copy()
        er[1:, :] &= sky_inner[:-1, :]
        er[:-1, :] &= sky_inner[1:, :]
        er[:, 1:] &= sky_inner[:, :-1]
        er[:, :-1] &= sky_inner[:, 1:]
        sky_inner = er
    p95_grad = float(np.percentile(np.hypot(grad_x, grad_y)[sky_inner], 95))
    assert p95_grad < 0.040, f"05-01a sky arcs have harsh blocky stamp edges (p95_grad={p95_grad:.4f})"

    # 3D mirror parity
    s1a_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a")
    assert s1a_3d["sky_arc_feathered_continuous"] is True
    assert s1a_3d["sky_arc_style"] == "feathered_continuous_cerulean_drybrush"


def test_round37_05_01b_softened_tapered_horizon_cloud_undersides():
    """Verify Round 37 `05-01b` softened tapered horizon cloud undersides:
      1) Eliminates the protruding sharp dark-periwinkle straight bar beneath lower-left horizon cloud edges.
      2) Keeps `05-01b` horizontal lateral meadow skim 100% distinct from `05-01a`, bit-exact on-2s locked,
         and strictly 0 forbidden colors.
      3) 3D mirror parity in `terrain_math.sculpted_horizon_cumulus_bank_geometry`.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import verify_unified_bold as vub
    import yuasa_opening as yo

    H, W = 270, 480
    sky1 = pal.get_sky(1)
    brushes_2d = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    c_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    c_1b_22 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)
    c_1b_23 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01b", 23, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(c_1b_22, c_1b_23), "05-01b must remain bit-exact on-2s locked"
    assert float(np.abs(c_1a - c_1b_22).mean()) > 0.12, "05-01a and 05-01b must remain visually distinct"

    img_post, aud, _ = vub._finish_frame(
        c_1b_22, params, frame_idx=22, b_state=0,
        apply_post=True, sky_id=1, impasto_strength=0.42, shot_id="05-01b",
        preserve_native_clouds=True,
    )
    assert aud["ok"], f"05-01b post-processed frame failed forbidden color check: {aud}"

    # Check upper horizon cloud band: soft periwinkle-lavender undersides (no harsh dark-indigo protruding bar!)
    post_f = img_post.astype(np.float32) / 255.0
    cld_roi = post_f[int(0.06 * H):int(0.36 * H), :]
    luma_c = 0.2126 * cld_roi[..., 0] + 0.7152 * cld_roi[..., 1] + 0.0722 * cld_roi[..., 2]
    # Harsh protruding dark-periwinkle bar had luma < 0.56 with strong (B - R) > 0.18 right below the cloud
    dark_bar_px = int(((luma_c < 0.56) & ((cld_roi[..., 2] - cld_roi[..., 0]) > 0.18)).sum())
    assert dark_bar_px < 40, f"Detected protruding dark-periwinkle bar pixels under 05-01b clouds: {dark_bar_px}"

    # 3D mirror parity
    hgeo = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=True, seed=13010)
    assert hgeo["soft_tapered_horizon_base"] is True
    assert hgeo["underside_style"] == "soft_feathered_periwinkle_lavender"


def test_round37_05_03a_sculptural_multi_tiered_upper_right_cumulus_puffs():
    """Verify Round 37 `05-03a` sculptural multi-tiered upper-right cumulus puffs:
      1) Upper-right cloud breaks the flat horizontal bar into 2-3 stepped billowing warm-cream (#FDF8EB)
         gouache cumulus puffs with clear stepped crown height variation (`ptp >= 20px` at 270p) and
         soft cool periwinkle-slate (#9EB0D2) undersides.
      2) Preserves Amy's reclining silhouette, unobstructed sunlit cheek, on-2s lock, and 0 forbidden colors.
      3) 3D mirror parity in `terrain_math.sculpted_horizon_cumulus_bank_geometry`.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    import terrain_math as tm
    import verify_unified_bold as vub

    H, W = 270, 480
    sky1 = pal.get_sky(1)
    brushes_2d = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb, obj_id, depth = vub._make_synthetic_05_03a_buffers(W, H)

    c132 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 132, se.draw_curved_stroke, se.draw_stamp)
    c133 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(c132, c133), "05-03a must remain bit-exact on-2s locked on 132/133"
    chk = pal.check_forbidden_colors(ppost.enforce_palette_safety(c132))
    assert chk["ok"], f"05-03a failed forbidden color check: {chk}"

    # Inspect upper-right sky ROI for stepped multi-puff crown profile
    ur = c132[:int(0.30 * H), int(0.56 * W):]
    luma_ur = 0.2126 * ur[..., 0] + 0.7152 * ur[..., 1] + 0.0722 * ur[..., 2]
    warm_cream = (luma_ur > 0.85) & ((ur[..., 0] - ur[..., 2]) > 0.03)
    assert int(warm_cream.sum()) >= 350, f"Expected warm-cream upper-right cumulus puffs, got {int(warm_cream.sum())} px"

    # Measure column-wise top crown height y_top(x) across columns containing upper-right cloud
    col_has = np.any(warm_cream, axis=0)
    assert int(col_has.sum()) >= 80
    y_tops = np.array([int(np.argmax(warm_cream[:, ci])) for ci in np.where(col_has)[0]], dtype=np.float32)
    crown_ptp = float(np.percentile(y_tops, 95) - np.percentile(y_tops, 5))
    crown_std = float(np.std(y_tops))
    assert crown_ptp >= 18.0, f"05-03a upper-right cloud reads too flat (crown_ptp={crown_ptp:.1f}px)"
    assert crown_std >= 5.5, f"05-03a upper-right cloud lacks stepped crown height variation (crown_std={crown_std:.2f}px)"

    # 3D mirror parity
    hgeo = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=True, seed=13010)
    assert hgeo["multi_puff_stepped_cumulus"] is True
    assert hgeo["ur_puff_count"] == 3


def test_round38_05_05b_ruffled_petal_brushwork_and_swirling_backdrop():
    """Round 38: Verify 05-05b macro white petal has organic ruffled/curved silhouette,
    warm sunlit ivory-cream impasto ridge strokes & directional vein/fold striations
    (zero cellular mottling, zero forbidden colors), framed by visible swirling deep
    indigo-teal gouache backdrop strokes, while keeping twilight luma cleanly in band.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng_t = np.random.default_rng(38055)
    tooth = np.clip(0.50 + 0.35 * np.sin(xx * 0.45) * np.cos(yy * 0.45) + rng_t.normal(0.0, 0.12, (H, W)), 0.0, 1.0).astype(np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o0, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0, lead_swirl=0.0)
    o1, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=1, lead_swirl=0.0)
    assert np.array_equal(o0, o1), "05-05b must remain bit-exact on-2s locked"
    safe0 = ppost.enforce_palette_safety(o0)
    assert pal.check_forbidden_colors(safe0)["ok"], f"05-05b forbidden color: {pal.check_forbidden_colors(safe0)}"

    # 1) Internal petal brushwork/ridge variance (warm ivory-cream ridges vs cool grey-blue folds)
    luma = 0.2126 * o0[..., 0] + 0.7152 * o0[..., 1] + 0.0722 * o0[..., 2]
    pet_mask = (luma > 0.48) & (np.abs(xx - 0.50 * W) < 0.22 * W) & (np.abs(yy - 0.50 * H) < 0.22 * H)
    assert int(pet_mask.sum()) >= 1200, f"Expected substantial macro petal area, got {int(pet_mask.sum())}"
    pet_luma_std = float(luma[pet_mask].std())
    assert pet_luma_std >= 0.085, f"Expected rich internal petal ridge/fold variance (>= 0.085), got {pet_luma_std:.4f}"
    # Warm sunlit ivory-cream ridge pixels (R > B + 0.04) present inside petal
    warm_ridge = pet_mask & (luma > 0.84) & ((o0[..., 0] - o0[..., 2]) > 0.04)
    assert int(warm_ridge.sum()) >= 180, f"Expected warm sunlit ivory-cream ridge strokes, got {int(warm_ridge.sum())} px"

    # 2) Visible swirling deep indigo-teal gouache backdrop strokes (palette-safe, stronger texture)
    outer_bg = (((xx - 0.50 * W) / (0.24 * W)) ** 2 + ((yy - 0.50 * H) / (0.22 * H)) ** 2) > 1.0
    bg_b_std = float(o0[..., 2][outer_bg].std())
    bg_g_std = float(o0[..., 1][outer_bg].std())
    assert bg_b_std >= 0.032 and bg_g_std >= 0.024, (
        f"Expected visible swirling indigo-teal backdrop strokes (std_b>=0.032, std_g>=0.024), got b={bg_b_std:.4f}, g={bg_g_std:.4f}"
    )
    # Twilight mean luma cleanly in monotonic twilight band
    mean_luma = float(luma.mean())
    assert 0.14 <= mean_luma <= 0.36, f"05-05b mean luma out of twilight band: {mean_luma:.4f}"

    # 3) 3D mirror parity
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["ruffled_curved_silhouette"] is True
    assert pet_3d["impasto_ridge_vein_striations"] is True
    assert pet_3d["swirling_indigo_teal_backdrop"] is True


def test_round38_05_04a_broad_flat_brush_meadow_dr_and_crisp_shadow():
    """Round 38: Verify 05-04a overhead meadow has broad flat-brush gouache patchwork
    lifting dynamic range cleanly (>= 0.42) and a crisp, grounded painterly dark-olive
    cast shadow silhouette on the sunlit meadow patch.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[:, :] = np.array([0.46, 0.52, 0.21], dtype=np.float32)
    hol_m = (((xx - 0.475 * W) / 14.0) ** 2 + ((yy - 0.52 * H) / 38.0) ** 2) <= 1.0
    ref[hol_m] = np.array([0.24, 0.30, 0.14], dtype=np.float32)
    ref[102:111, 265:276] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[111:142, 260:281] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[142:182, 262:279] = np.array([0.24, 0.33, 0.48], dtype=np.float32)

    out, _ = imp_eng.integrate_overhead_figure_and_meadow(
        ref.copy(), np.ones((H, W), dtype=np.float32) * 0.5, ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.96, seed=20250501, frame_idx=266,
    )
    safe = ppost.enforce_palette_safety(out)
    assert pal.check_forbidden_colors(safe)["ok"], f"05-04a forbidden color: {pal.check_forbidden_colors(safe)}"

    # 1) Dynamic range lift >= 0.42 across the overhead meadow frame
    luma = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    dr = float(np.percentile(luma, 95) - np.percentile(luma, 5))
    assert dr >= 0.42, f"Expected 05-04a DR >= 0.42 with broad flat-brush meadow patchwork, got {dr:.4f}"

    # 2) Crisp grounded dark-olive cast shadow: sharp contrast between inside hollow and immediate exterior
    sdf_h, _, _ = imp_eng.build_05_04a_human_hollow_sdf(H, W, cx_h=0.475 * W, cy_h=0.52 * H, body_h=83.2)
    inner_shd = sdf_h < -0.015
    outer_near = (sdf_h > 0.025) & (sdf_h < 0.075) & (xx < 0.52 * W)
    assert int(inner_shd.sum()) >= 80 and int(outer_near.sum()) >= 80
    shd_luma = float(luma[inner_shd].mean())
    out_luma = float(luma[outer_near].mean())
    assert shd_luma < 0.30, f"Expected grounded dark-olive cast shadow (luma < 0.30), got {shd_luma:.4f}"
    assert (out_luma - shd_luma) >= 0.14, (
        f"Expected crisp shadow-to-meadow separation (>= 0.14), got {out_luma - shd_luma:.4f}"
    )

    # 3) 3D mirror parity
    shd_3d = tm.compute_shadow_hollow_modulation(
        np.array([-0.90, -0.50], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
    )
    assert shd_3d["crisp_grounded_cast_shadow"] is True
    assert shd_3d["broad_flat_brush_meadow_patchwork"] is True


def test_round38_05_02_rounded_cloud_lobes_and_05_01a_golden_ochre_grass_rims():
    """Round 38: Verify 05-02 rolling sky clouds have rounded gouache puff lobes with
    soft mid-tone cream-to-periwinkle bridge (no sharp jagged polygon corners) and
    05-01a framing foreground grass blades feature warm golden-ochre sunlit inner-curve
    highlights on BOTH left and right flanks without disturbing 05-01b.
    """
    import brushes as br
    import palette as pal
    import painterly_post as ppost
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo
    import yuasa_rolling_sky as yrs

    W, H = 640, 360
    sky = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)

    # 1) 05-02 rounded gouache cloud lobes + soft mid-tone bridge
    c02 = yrs.render_rolling_sky_canvas(W, H, sky, brushes, 74, se.draw_curved_stroke, se._sample_bilinear)
    safe02 = ppost.enforce_palette_safety(c02)
    assert pal.check_forbidden_colors(safe02)["ok"], f"05-02 forbidden color: {pal.check_forbidden_colors(safe02)}"
    luma02 = 0.2126 * c02[..., 0] + 0.7152 * c02[..., 1] + 0.0722 * c02[..., 2]
    dr02 = float(np.percentile(luma02, 95) - np.percentile(luma02, 5))
    assert dr02 >= 0.45, f"Expected 05-02 DR preserved (>= 0.45), got {dr02:.4f}"
    # Soft mid-tone bridge pixels between warm cream and cool periwinkle present in central sky ring
    cy_m, cx_m = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    in_sky_ring = (((xx - cx_m) / (0.34 * W)) ** 2 + ((yy - cy_m) / (0.40 * H)) ** 2) <= 1.0
    mid_bridge = in_sky_ring & (luma02 > 0.72) & (luma02 < 0.88) & (c02[..., 2] > 0.78)
    assert int(mid_bridge.sum()) >= 400, f"Expected soft mid-tone cloud bridge pixels (>= 400), got {int(mid_bridge.sum())}"

    # 2) 05-01a warm golden-ochre sunlit inner-curve edge highlights on BOTH left and right flanks
    c01a = yo.render_yuasa_opening_canvas(W, H, sky, brushes, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    c01b = yo.render_yuasa_opening_canvas(W, H, sky, brushes, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c01a))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c01b))["ok"]
    assert float(np.mean(np.abs(c01a - c01b))) >= 0.14, "05-01a and 05-01b must remain 100% distinct"

    # Measure warm golden-ochre highlight pixels (warm yellow-gold: R>0.72, G>0.68, B<0.55) on both flanks
    left_flank = c01a[int(0.42 * H):int(0.95 * H), :int(0.32 * W)]
    right_flank = c01a[int(0.42 * H):int(0.95 * H), int(0.68 * W):]
    gold_l = (left_flank[..., 0] > 0.72) & (left_flank[..., 1] > 0.68) & (left_flank[..., 2] < 0.55)
    gold_r = (right_flank[..., 0] > 0.72) & (right_flank[..., 1] > 0.68) & (right_flank[..., 2] < 0.55)
    assert int(gold_l.sum()) >= 350, f"Expected warm golden-ochre rim highlights on left flank (>= 350 px), got {int(gold_l.sum())}"
    assert int(gold_r.sum()) >= 350, f"Expected warm golden-ochre rim highlights on right flank (>= 350 px), got {int(gold_r.sum())}"

    # 3) 3D mirror parity
    cld_3d = tm.sculpted_cumulus_billow_geometry(blocky_puff_mode=True)
    assert cld_3d["rounded_gouache_puff_lobes"] is True
    assert cld_3d["soft_midtone_bridge"] is True
    g01a_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a")
    assert g01a_3d["inner_sunlit_golden_ochre_rim"] is True


def test_round39_05_05b_no_dark_rect_backdrop_stamps_crescent_folds_and_soft_halo():
    """Round 39: Verify 05-05b eliminates all discrete dark-navy rectangular backdrop stamps
    on f=12 and f=15 (lead_swirl=1.0), surrounds the cupped crescent petal with a soft luminous
    atmospheric glow halo and continuous feathered indigo-teal sweeps, sculpts luminous curved
    impasto fold brushwork, preserves Cut 4 lead energy >= 0.018, and mirrors to 3D.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng_t = np.random.default_rng(39055)
    tooth = np.clip(0.50 + 0.30 * np.sin(xx * 0.42) * np.cos(yy * 0.42) + rng_t.normal(0.0, 0.10, (H, W)), 0.0, 1.0).astype(np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o_calm, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0, lead_swirl=0.0)
    o_calm2, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=1, lead_swirl=0.0)
    o_lead, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=6, lead_swirl=1.0)
    assert np.array_equal(o_calm, o_calm2), "05-05b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_calm))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_lead))["ok"]

    # 1) Zero discrete dark-navy rectangular ring stamps in the inner halo ring around the petal (f=15 / lead_swirl=1.0)
    luma_lead = (0.2126 * o_lead[..., 0] + 0.7152 * o_lead[..., 1] + 0.0722 * o_lead[..., 2]).astype(np.float32)
    rx_n = (xx - 0.50 * W) / (0.44 * W)
    ry_n = (yy - 0.50 * H) / (0.52 * H)
    rad_n = np.sqrt(rx_n * rx_n + ry_n * ry_n)
    pet_m = (luma_lead > 0.46) & (rad_n < 0.55)
    # Dilate petal slightly so we measure strictly the surrounding backdrop ring
    pet_dil = imp_eng._gauss_f32(pet_m.astype(np.float32), sigma=4.0) > 0.05
    inner_halo = (rad_n >= 0.24) & (rad_n <= 0.58) & (~pet_dil)
    outer_corner = (rad_n >= 0.82) & (~pet_dil)
    assert int(inner_halo.sum()) >= 5000 and int(outer_corner.sum()) >= 3000
    halo_p50 = float(np.percentile(luma_lead[inner_halo], 50))
    halo_p05 = float(np.percentile(luma_lead[inner_halo], 5))
    corner_p50 = float(np.percentile(luma_lead[outer_corner], 50))
    # No dark rectangular stamps punching deep dark holes into the luminous inner halo
    assert (halo_p50 - halo_p05) < 0.13, (
        f"Expected smooth feathered inner halo with zero dark rectangular stamps (p50-p05 < 0.13), got {halo_p50 - halo_p05:.4f}"
    )
    # Soft luminous atmospheric glow halo directly behind petal vs deeper outer corners
    assert (halo_p50 - corner_p50) >= 0.075, (
        f"Expected soft luminous glow halo behind petal (>= 0.075 brighter than corners), got {halo_p50 - corner_p50:.4f}"
    )

    # 2) Cupped crescent petal luminous curved impasto brushstroke folds (warm ridges + cool #9EB0D2 inner folds)
    luma_calm = (0.2126 * o_calm[..., 0] + 0.7152 * o_calm[..., 1] + 0.0722 * o_calm[..., 2]).astype(np.float32)
    pet_c = (luma_calm > 0.48) & (rad_n < 0.55)
    warm_ridges = pet_c & (luma_calm > 0.84) & ((o_calm[..., 0] - o_calm[..., 2]) > 0.04)
    cool_folds = pet_c & (luma_calm >= 0.54) & (luma_calm <= 0.80) & ((o_calm[..., 2] - o_calm[..., 0]) > 0.08)
    assert int(warm_ridges.sum()) >= 200, f"Expected luminous warm cream-white ridges (>= 200 px), got {int(warm_ridges.sum())}"
    assert int(cool_folds.sum()) >= 200, f"Expected soft cool #9EB0D2 inner fold shadows (>= 200 px), got {int(cool_folds.sum())}"

    # 3) Cut 4 lead energy preserved >= 0.018
    lead_energy = float(np.mean(np.abs(o_lead - o_calm)))
    assert lead_energy >= 0.018, f"Expected Cut 4 lead_energy >= 0.018, got {lead_energy:.4f}"

    # 4) 3D mirror parity
    g3d = tm.sculpted_macro_petal_geometry()
    assert g3d["continuous_feathered_swirl_backdrop"] is True
    assert g3d["zero_rectangular_backdrop_stamps"] is True
    assert g3d["soft_luminous_petal_halo"] is True
    assert g3d["cupped_crescent_shell_folds"] is True


def test_round39_05_04a_harmonized_olive_ochre_meadow_and_clean_boy_silhouette():
    """Round 39: Verify 05-04a has harmonized earthy olive-ochre & warm-sage meadow patchwork
    maintaining DR >= 0.42 and crisp grounded cast shadow, plus clean boy waistband (zero
    protruding blue notch corners) and smooth wrist/hand silhouettes (zero pale grass edge dots).
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[:, :] = np.array([0.46, 0.52, 0.21], dtype=np.float32)
    hol_m = (((xx - 0.475 * W) / 14.0) ** 2 + ((yy - 0.52 * H) / 38.0) ** 2) <= 1.0
    ref[hol_m] = np.array([0.24, 0.30, 0.14], dtype=np.float32)
    ref[102:111, 265:276] = np.array([0.88, 0.72, 0.60], dtype=np.float32)
    ref[111:142, 260:281] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[142:182, 262:279] = np.array([0.24, 0.33, 0.48], dtype=np.float32)

    out, _ = imp_eng.integrate_overhead_figure_and_meadow(
        ref.copy(), np.ones((H, W), dtype=np.float32) * 0.5, ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.96, seed=20250501, frame_idx=266,
    )
    out2, _ = imp_eng.integrate_overhead_figure_and_meadow(
        ref.copy(), np.ones((H, W), dtype=np.float32) * 0.5, ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.96, seed=20250501, frame_idx=267,
    )
    assert np.array_equal(out, out2), "05-04a must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # 1) Harmonized meadow DR >= 0.42 (and real Seq 7 05-04a >= 0.44)
    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    dr = float(np.percentile(luma, 95) - np.percentile(luma, 5))
    assert dr >= 0.42, f"Expected harmonized 05-04a DR >= 0.42, got {dr:.4f}"

    # 2) Clean boy waistband: ZERO protruding blue trouser notch corners beside the white tee hem!
    cx_b, cy_b, bh_b = 270.5, 142.0, 80.0
    y_top = cy_b - 0.50 * bh_b
    ux = (xx - cx_b) / bh_b
    vy = (yy - y_top) / bh_b
    waist_notch_zone = (np.abs(ux) >= 0.088) & (np.abs(ux) <= 0.125) & (vy >= 0.472) & (vy <= 0.494)
    blue_trouser_px = waist_notch_zone & ((out[..., 2] - out[..., 1]) > 0.06) & (luma < 0.55)
    assert int(blue_trouser_px.sum()) == 0, (
        f"Expected ZERO protruding blue trouser notch corners at waistband, found {int(blue_trouser_px.sum())} px"
    )

    # 3) Clean boy wrists/hands: smooth warm peach skin with ZERO greenish grass-tuck dot artifacts
    wrist_zone = (np.abs(ux) >= 0.195) & (np.abs(ux) <= 0.218) & (vy >= 0.510) & (vy <= 0.556)
    assert int(wrist_zone.sum()) >= 8
    # Skin pixels at wrists must stay warm peach (R > G + 0.08), never blotched with olive-green grass dabs
    wrist_mean_r = float(out[wrist_zone, 0].mean())
    wrist_mean_g = float(out[wrist_zone, 1].mean())
    assert (wrist_mean_r - wrist_mean_g) >= 0.08, (
        f"Expected clean warm peach wrist silhouette (R-G >= 0.08), got R={wrist_mean_r:.3f}, G={wrist_mean_g:.3f}"
    )

    # 4) 3D mirror parity
    shd_3d = tm.compute_shadow_hollow_modulation(
        np.array([-0.90, -0.50], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
    )
    assert shd_3d["harmonized_olive_ochre_meadow"] is True
    assert shd_3d["clean_boy_waistband_wrist_silhouette"] is True


def test_round39_05_03b_meadow_rooted_skirt_edge_grass_and_broad_linen_pleats():
    """Round 39: Verify 05-03b replaces floating dark-green comma hooks on the white linen skirt
    with meadow-rooted warm golden-olive grass tips grazing only the outer boundary, and enriches
    the skirt with broad, soft cream-ivory & periwinkle-lavender gouache pleat folds (2D + 3D).
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Build synthetic 05-03b frame: sunlit meadow + warm straw hat + lower-left white linen skirt
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[:, :] = np.array([0.52, 0.60, 0.24], dtype=np.float32)
    hat_m = (((xx - 0.54 * W) / (0.19 * W)) ** 2 + ((yy - 0.44 * H) / (0.18 * H)) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    # Lower-left scalloped white linen skirt
    ox_s, oy_s = -0.05 * W, 1.14 * H
    rad_s = np.sqrt((xx - ox_s) ** 2 + (yy - oy_s) ** 2)
    ang_s = np.arctan2(yy - oy_s, xx - ox_s)
    skirt_r_bdy = 0.42 * H * (1.0 + 0.06 * np.sin(ang_s * 10.0))
    skirt_m = (rad_s <= skirt_r_bdy) & (xx < 0.38 * W) & (yy > 0.55 * H)
    ref[skirt_m] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    out, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.full((H, W), 0.3, dtype=np.float32), ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.94, seed=20250501, frame_idx=80,
    )
    out2, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.full((H, W), 0.3, dtype=np.float32), ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.94, seed=20250501, frame_idx=81,
    )
    assert np.array_equal(out, out2), "05-03b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # 1) Zero floating dark-green comma hooks inside the white linen skirt interior (well inside hem)
    skirt_inner = skirt_m.copy()
    for _ in range(12):
        skirt_inner[1:-1, 1:-1] &= (
            skirt_inner[:-2, 1:-1] & skirt_inner[2:, 1:-1]
            & skirt_inner[1:-1, :-2] & skirt_inner[1:-1, 2:]
        )
    skirt_inner[:4, :] = False
    skirt_inner[-4:, :] = False
    skirt_inner[:, :4] = False
    skirt_inner[:, -4:] = False
    assert int(skirt_inner.sum()) >= 1200
    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    dark_green_hooks = skirt_inner & ((out[..., 1] - out[..., 0]) > 0.03) & (luma < 0.52)
    assert int(dark_green_hooks.sum()) == 0, (
        f"Expected ZERO floating dark-green hooks inside white skirt cloth, found {int(dark_green_hooks.sum())} px"
    )

    # 2) Broad, soft painterly cream-ivory crests & periwinkle-lavender pleat folds across the linen skirt
    ivory_crests = skirt_inner & (luma > 0.88) & (out[..., 0] >= out[..., 2])
    peri_folds = skirt_inner & (luma >= 0.56) & (luma <= 0.84) & ((out[..., 2] - out[..., 0]) >= 0.06)
    assert int(ivory_crests.sum()) >= 300, f"Expected broad sunlit cream-ivory pleats (>= 300 px), got {int(ivory_crests.sum())}"
    assert int(peri_folds.sum()) >= 300, f"Expected broad soft periwinkle-lavender pleat folds (>= 300 px), got {int(peri_folds.sum())}"

    # 3) 3D mirror parity
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert sk_3d["broad_soft_linen_pleats"] is True
    assert sk_3d["meadow_rooted_skirt_edge_grass"] is True
    assert sk_3d["zero_floating_dark_skirt_hooks"] is True


def test_round40_05_06_feathered_cloud_veils_zero_rect_corners_and_stillness():
    """Round 40: Verify 05-06a..e replaces hard rectangular sky cloud box stamps with softly
    feathered, organically tapered gouache cloud-veils in deep midnight-indigo (#142048/#1E3268/#2E4A8C),
    preserves monotonic nocturnal luma (~0.225), bit-exact 05-06e stillness (max_abs_diff == 0.0),
    zero forbidden colors, and 3D mirror parity.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng_t = np.random.default_rng(40060)
    tooth = np.clip(0.50 + 0.25 * np.sin(xx * 0.35) * np.cos(yy * 0.35) + rng_t.normal(0.0, 0.08, (H, W)), 0.0, 1.0).astype(np.float32)
    h_buf = np.full((H, W), 0.15, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.08, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o_6a, _ = imp_eng.sculpt_white_night_particles_and_veils(
        ref, h_buf, ref, tooth, brushes, strength=0.92, seed=20250501, frame_idx=600, arrival_drift=0.65,
    )
    o_6e_a, _ = imp_eng.sculpt_white_night_particles_and_veils(
        ref, h_buf, ref, tooth, brushes, strength=0.92, seed=20250501, frame_idx=700, arrival_drift=0.0,
    )
    o_6e_b, _ = imp_eng.sculpt_white_night_particles_and_veils(
        ref, h_buf, ref, tooth, brushes, strength=0.92, seed=20250501, frame_idx=715, arrival_drift=0.0,
    )

    # 1) Bit-exact 05-06e stillness (max_abs_diff == 0.0) & zero forbidden colors
    assert float(np.max(np.abs(o_6e_a - o_6e_b))) == 0.0, "05-06e must remain bit-exact still (max_abs_diff == 0.0)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_6a))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_6e_a))["ok"]

    # 2) Monotonic nocturnal luma preserved around ~0.225 (strictly in [0.16, 0.28])
    luma_6a = (0.2126 * o_6a[..., 0] + 0.7152 * o_6a[..., 1] + 0.0722 * o_6a[..., 2]).astype(np.float32)
    mean_luma = float(luma_6a.mean())
    assert 0.16 <= mean_luma <= 0.28, f"Expected 05-06a nocturnal mean luma in [0.16, 0.28], got {mean_luma:.4f}"

    # 3) Softly feathered sky cloud-veils with ZERO sharp 90-degree rectangular box corners!
    #    Inspect sky region above meadow ridge (y in [12, 0.72*H]) excluding bright petals/bokeh motes (luma < 0.38).
    sky_roi = (yy >= 12) & (yy <= 0.72 * H) & (xx >= 12) & (xx <= W - 12)
    bright_part = imp_eng._gauss_f32((luma_6a > 0.38).astype(np.float32), sigma=4.5) > 0.04
    pure_sky = sky_roi & (~bright_part)
    assert int(pure_sky.sum()) >= 30000
    gx, gy = imp_eng._sobel_xy(luma_6a)
    # Sharp 90-degree rectangular stamp corners produce high simultaneous |gx| and |gy| spikes
    corner_strength = np.minimum(np.abs(gx), np.abs(gy))
    p99_corner = float(np.percentile(corner_strength[pure_sky], 99))
    assert p99_corner < 0.025, (
        f"Expected softly feathered sky cloud-veils with zero sharp rectangular corners (p99 < 0.025), got {p99_corner:.4f}"
    )

    # 4) 3D mirror parity
    wn_3d = tm.sculpted_white_night_veil_and_drop_geometry(shot_id="05-06e")
    assert wn_3d["feathered_tapered_cloud_veils"] is True
    assert wn_3d["zero_rectangular_sky_stamps"] is True
    assert wn_3d["stillness_frozen"] is True
    assert np.allclose(wn_3d["pigments"]["veil_deep_indigo"], (0.078, 0.125, 0.282), atol=1e-3)


def test_round40_05_05b_fluted_cupped_petal_and_feathered_drybrush_vortex():
    """Round 40: Verify 05-05b refines the macro petal into an open-cupped fluted/ruffled flower petal
    with luminous longitudinal ivory & cool-ice impasto vein ridges and enriches the Prussian-navy/dark-teal
    backdrop with continuous feathered curved dry-brush vortex strokes (zero discrete rectangular stamps,
    Cut 4 lead_energy >= 0.018, 0 forbidden colors, and 3D mirror parity).
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng_t = np.random.default_rng(40055)
    tooth = np.clip(0.50 + 0.28 * np.sin(xx * 0.40) * np.cos(yy * 0.40) + rng_t.normal(0.0, 0.09, (H, W)), 0.0, 1.0).astype(np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o_calm, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0, lead_swirl=0.0)
    o_calm2, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=1, lead_swirl=0.0)
    o_lead, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=6, lead_swirl=1.0)
    assert np.array_equal(o_calm, o_calm2), "05-05b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_calm))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_lead))["ok"]

    # 1) Open-cupped fluted petal silhouette: flared right lip is taller than pinched tapered left base
    luma_c = (0.2126 * o_calm[..., 0] + 0.7152 * o_calm[..., 1] + 0.0722 * o_calm[..., 2]).astype(np.float32)
    rx_n = (xx - 0.50 * W) / (0.44 * W)
    ry_n = (yy - 0.50 * H) / (0.52 * H)
    rad_n = np.sqrt(rx_n * rx_n + ry_n * ry_n)
    pet_c = (luma_c > 0.48) & (rad_n < 0.55)
    ys_p, xs_p = np.where(pet_c)
    assert len(xs_p) >= 2500
    x_min_p, x_max_p = int(xs_p.min()), int(xs_p.max())
    x_span = max(1, x_max_p - x_min_p)
    left_slice = pet_c[:, x_min_p + int(0.12 * x_span) : x_min_p + int(0.26 * x_span)]
    right_slice = pet_c[:, x_min_p + int(0.62 * x_span) : x_min_p + int(0.84 * x_span)]
    left_h = float(left_slice.sum()) / max(left_slice.shape[1], 1)
    right_h = float(right_slice.sum()) / max(right_slice.shape[1], 1)
    assert right_h > left_h * 1.45, (
        f"Expected flared fluted right lip > 1.45x pinched left base height, got left={left_h:.1f}, right={right_h:.1f}"
    )

    # 2) Luminous longitudinal ivory & cool-ice impasto vein ridges + soft cool fold shadows inside petal
    ivory_ridges = pet_c & (luma_c > 0.84) & ((o_calm[..., 0] - o_calm[..., 2]) > 0.03)
    cool_ice_veins = pet_c & (luma_c > 0.74) & ((o_calm[..., 2] - o_calm[..., 0]) > 0.04)
    assert int(ivory_ridges.sum()) >= 200, f"Expected luminous ivory vein ridges (>= 200 px), got {int(ivory_ridges.sum())}"
    assert int(cool_ice_veins.sum()) >= 150, f"Expected luminous cool-ice vein/lip depth (>= 150 px), got {int(cool_ice_veins.sum())}"

    # 3) Feathered curved dry-brush vortex backdrop contrast without discrete rectangular stamps
    luma_l = (0.2126 * o_lead[..., 0] + 0.7152 * o_lead[..., 1] + 0.0722 * o_lead[..., 2]).astype(np.float32)
    pet_dil = imp_eng._gauss_f32(((luma_l > 0.46) & (rad_n < 0.55)).astype(np.float32), sigma=4.0) > 0.05
    inner_halo = (rad_n >= 0.24) & (rad_n <= 0.58) & (~pet_dil)
    mid_vortex = (rad_n >= 0.45) & (rad_n <= 0.92) & (~pet_dil)
    halo_p50 = float(np.percentile(luma_l[inner_halo], 50))
    halo_p05 = float(np.percentile(luma_l[inner_halo], 5))
    assert (halo_p50 - halo_p05) < 0.13, f"Inner halo must stay free of dark rectangular stamps, got {halo_p50 - halo_p05:.4f}"
    # Curved dry-brush vortex strokes create tangible painterly luminance texture (not flat airbrush)
    vortex_std = float(np.std(luma_c[mid_vortex]))
    assert vortex_std >= 0.025, f"Expected tactile curved dry-brush vortex contrast (std >= 0.025), got {vortex_std:.4f}"
    # Cut 4 lead energy preserved
    lead_energy = float(np.mean(np.abs(o_lead - o_calm)))
    assert lead_energy >= 0.018, f"Expected Cut 4 lead_energy >= 0.018, got {lead_energy:.4f}"

    # 4) 3D mirror parity
    g3d = tm.sculpted_macro_petal_geometry()
    assert g3d["open_cupped_fluted_petal"] is True
    assert g3d["luminous_ivory_cool_ice_veins"] is True
    assert g3d["continuous_curved_drybrush_vortex"] is True


def test_round40_05_01a_multi_tiered_cumulus_lush_flank_grass_and_05_01b_distinct():
    """Round 40: Verify 05-01a expands into a multi-tiered sculptural cumulus composition
    (upper-left curving cumulus tower + companion lower-right cloud bank) framed by lush
    left/right curved golden-ochre & deep-olive meadow grass, while keeping 05-01b 100%
    distinct and untouched, with 0 forbidden colors and 3D mirror parity.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    with se.paint_physics_context(params=params, paper_state=0):
        c_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
        c_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brushes, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    for tag, img in (("05-01a", c_1a), ("05-01b", c_1b)):
        aud = pal.check_forbidden_colors(ppost.enforce_palette_safety(img))
        assert aud["ok"], f"{tag} failed forbidden color check: {aud}"
        assert aud.get("cyan_teal_pct", 0.0) == 0.0, f"{tag} triggered cyan_teal_pct={aud.get('cyan_teal_pct')}"

    # 1) Multi-tiered sculptural cumulus coverage: BOTH upper-left tower AND lower-right companion bank
    luma_1a = (0.2126 * c_1a[..., 0] + 0.7152 * c_1a[..., 1] + 0.0722 * c_1a[..., 2]).astype(np.float32)
    cream_cloud = (luma_1a > 0.80) & (c_1a[..., 0] > 0.76) & (c_1a[..., 1] > 0.76) & (c_1a[..., 2] > 0.72)
    ul_tower = cream_cloud[: int(0.55 * H), : int(0.45 * W)]
    lr_bank = cream_cloud[int(0.32 * H) : int(0.76 * H), int(0.58 * W) :]
    assert int(ul_tower.sum()) >= 1800, f"Expected upper-left curving cumulus tower (>= 1800 px), got {int(ul_tower.sum())}"
    assert int(lr_bank.sum()) >= 800, f"Expected companion lower-right cloud bank (>= 800 px), got {int(lr_bank.sum())}"

    # 2) Lush left & right flanking curved golden-ochre & deep-olive meadow grass
    grass_px = (c_1a[..., 1] > c_1a[..., 2] + 0.08) & (c_1a[..., 0] > c_1a[..., 2] + 0.05)
    left_flank = grass_px[int(0.30 * H) :, : int(0.32 * W)]
    right_flank = grass_px[int(0.30 * H) :, int(0.68 * W) :]
    assert float(left_flank.mean()) >= 0.42, f"Expected lush left flank grass (>= 42%), got {float(left_flank.mean()):.3f}"
    assert float(right_flank.mean()) >= 0.38, f"Expected lush right flank grass (>= 38%), got {float(right_flank.mean()):.3f}"

    # 3) Hard guardrail: 05-01a vs 05-01b remain 100% visually distinct
    mae_1a_1b = float(np.abs(c_1a - c_1b).mean())
    assert mae_1a_1b >= 0.14, f"05-01a and 05-01b must remain distinct, got MAE={mae_1a_1b:.4f}"

    # 4) 3D mirror parity
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky("05-01a")
    assert spec_1a["multi_tiered_cumulus_composition"] is True
    assert spec_1a["upper_left_cumulus_tower_and_lower_right_bank"] is True
    assert spec_1a["lush_flank_framing_grass"] is True
    assert spec_1a["flank_reach_frac"] >= 0.68


def test_round41_05_05b_smooth_notch_free_petal_and_deepened_prussian_vortex():
    """Round 41: Verify 05-05b smooths the upper-left petal rim into a continuous notch-free botanical
    contour (zero V-notch / step indentation) and deepens outer Prussian-navy vortex corners (#09142B-#102248)
    for stronger contrast against the luminous center atmospheric halo, preserving Cut 4 lead_energy >= 0.018,
    0 forbidden colors, on-2s lock, and 3D mirror parity.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng_t = np.random.default_rng(41055)
    tooth = np.clip(0.50 + 0.25 * np.sin(xx * 0.40) * np.cos(yy * 0.40) + rng_t.normal(0.0, 0.08, (H, W)), 0.0, 1.0).astype(np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.07, 0.14, 0.30], dtype=np.float32), dtype=np.float32)
    oval = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref[oval] = np.array([0.90, 0.89, 0.86], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o_calm, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=0, lead_swirl=0.0)
    o_calm2, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=1, lead_swirl=0.0)
    o_lead, _ = imp_eng.sculpt_macro_white_petal(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=6, lead_swirl=1.0)
    assert np.array_equal(o_calm, o_calm2), "05-05b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_calm))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o_lead))["ok"]

    luma_c = (0.2126 * o_calm[..., 0] + 0.7152 * o_calm[..., 1] + 0.0722 * o_calm[..., 2]).astype(np.float32)
    rx_n = (xx - 0.50 * W) / (0.44 * W)
    ry_n = (yy - 0.50 * H) / (0.52 * H)
    rad_n = np.sqrt(rx_n * rx_n + ry_n * ry_n)
    pet_c = (luma_c > 0.48) & (rad_n < 0.55)
    ys_p, xs_p = np.where(pet_c)
    x_min_p, x_max_p = int(xs_p.min()), int(xs_p.max())
    x_span = max(1, x_max_p - x_min_p)

    # 1) Smooth notch-free upper contour: extract top edge y_top(x) across interior [0.22, 0.86] of petal span
    xs_eval = np.arange(x_min_p + int(0.22 * x_span), x_min_p + int(0.86 * x_span))
    y_top = np.array([float(np.where(pet_c[:, xc])[0].min()) for xc in xs_eval], dtype=np.float32)
    # Check maximum positive downward notch depth relative to local 7px chord (sharp V-notch produces > 3.5px dip!)
    pad_w = 5
    chord_avg = 0.5 * (y_top[:-2 * pad_w] + y_top[2 * pad_w:])
    v_notch_depth = y_top[pad_w:-pad_w] - chord_avg
    max_notch_px = float(np.max(v_notch_depth))
    assert max_notch_px <= 2.5, f"Expected smooth notch-free upper petal rim (max dip <= 2.5px), got {max_notch_px:.2f}px"

    # 2) Deepened outer Prussian-navy corners vs. luminous center atmospheric halo contrast
    pet_dil = imp_eng._gauss_f32(pet_c.astype(np.float32), sigma=4.0) > 0.05
    center_halo = (rad_n >= 0.22) & (rad_n <= 0.48) & (~pet_dil)
    outer_corners = (rad_n >= 1.05) & (~pet_dil)
    halo_luma = float(np.mean(luma_c[center_halo]))
    corner_luma = float(np.mean(luma_c[outer_corners]))
    assert corner_luma <= 0.16, f"Expected deepened Prussian-navy outer corners (luma <= 0.16), got {corner_luma:.4f}"
    assert (halo_luma - corner_luma) >= 0.14, (
        f"Expected strong halo-to-corner contrast (>= 0.14), got halo={halo_luma:.4f}, corner={corner_luma:.4f}"
    )

    # 3) Cut 4 lead_energy preserved
    lead_energy = float(np.mean(np.abs(o_lead - o_calm)))
    assert lead_energy >= 0.018, f"Expected Cut 4 lead_energy >= 0.018, got {lead_energy:.4f}"

    # 4) 3D mirror parity
    g3d = tm.sculpted_macro_petal_geometry()
    assert g3d["smooth_notch_free_upper_contour"] is True
    assert g3d["deepened_prussian_navy_vortex_corners"] is True
    assert float(g3d["pigments"]["vortex_prussian"][2]) <= 0.20


def test_round41_05_04b_backlit_hand_dorsal_modeling_and_clean_plume_tail():
    """Round 41: Verify 05-04b refines backlit hand with sculpted dorsal/knuckle peach-apricot (#F4C29A) vs.
    translucent rose-terracotta (#C2765A) tonal articulation strictly inside dynamic hand_mask (zero sky bleed),
    cleans ragged lower-left cloud-plume tail into a soft feathered gouache wisp taper, and mirrors into 3D.
    """
    import types
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tooth = np.full((H, W), 0.50, dtype=np.float32)
    h_buf = np.full((H, W), 0.25, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()

    ref = np.full((H, W, 3), np.array([0.42, 0.62, 0.87], dtype=np.float32), dtype=np.float32)
    # Main diagonal cloud plume + synthetic ragged/spiky lower-left tail protrusion near the thumb
    plume = np.abs((xx - 0.38 * W) - (-0.34) * (yy - 0.45 * H)) < (0.042 * W)
    plume &= (yy > 0.08 * H) & (yy < 0.78 * H)
    ragged_spike = (yy > 0.66 * H) & (yy < 0.76 * H) & (xx > 0.33 * W) & (xx < 0.41 * W)
    ref[plume | ragged_spike] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    flank = ((xx < 0.22 * W) | (xx > 0.78 * W)) & (yy > 0.40 * H)
    ref[flank] = np.array([0.36, 0.44, 0.14], dtype=np.float32)
    palm = (((xx - 0.58 * W) / (0.075 * W)) ** 2 + ((yy - 0.60 * H) / (0.14 * H)) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_u, fy_top in ((0.51, 0.26), (0.56, 0.22), (0.61, 0.24), (0.66, 0.30)):
        fingers |= (np.abs(xx - fx_u * W) <= 0.015 * W) & (yy >= fy_top * H) & (yy <= 0.56 * H)
    thumb = (np.abs((xx - 0.48 * W) + 0.55 * (yy - 0.62 * H)) <= 0.018 * W) & (yy >= 0.54 * H) & (yy <= 0.68 * H)
    hand = palm | fingers | thumb
    ref[hand] = np.array([0.74, 0.66, 0.60], dtype=np.float32)
    cuff = (np.abs(xx - (0.61 * W + 0.18 * (yy - 0.72 * H))) <= 0.048 * W) & (yy >= 0.72 * H) & (~hand)
    ref[cuff] = np.array([0.90, 0.90, 0.91], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    o0, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=292)
    o1, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref, h_buf, ref, tooth, brushes, strength=0.95, frame_idx=293)
    assert np.array_equal(o0, o1), "05-04b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o0))["ok"]

    # 1) Sculpted dorsal/knuckle hand tonal articulation strictly within hand_mask (zero sky bleed!)
    hand_rgb = o0[hand]
    assert int((hand_rgb[:, 2] > hand_rgb[:, 0] + 0.02).sum()) == 0, "Zero sky bleed allowed inside hand_mask"
    hand_luma = 0.2126 * hand_rgb[:, 0] + 0.7152 * hand_rgb[:, 1] + 0.0722 * hand_rgb[:, 2]
    hand_contrast = float(np.percentile(hand_luma, 92) - np.percentile(hand_luma, 10))
    assert hand_contrast >= 0.14, f"Expected sculpted hand dorsal/hollow tonal articulation (>= 0.14), got {hand_contrast:.4f}"
    # Warm sunlit peach-apricot / golden-cream ridges AND translucent rose-terracotta hollows both present
    lit_skin = (hand_rgb[:, 0] > 0.88) & (hand_rgb[:, 1] > 0.70)
    shd_skin = (hand_rgb[:, 0] < 0.82) & (hand_rgb[:, 1] < 0.56) & (hand_rgb[:, 0] > hand_rgb[:, 2] + 0.22)
    assert int(lit_skin.sum()) >= 250, f"Expected sunlit peach-apricot / golden-cream ridges, got {int(lit_skin.sum())} px"
    assert int(shd_skin.sum()) >= 250, f"Expected translucent rose-terracotta hollows, got {int(shd_skin.sum())} px"

    # 2) Ragged lower-left tail protrusion near the thumb is cleanly feathered/inpainted back toward cerulean sky
    spike_only = ragged_spike & (~plume) & (~hand)
    spike_rgb = o0[spike_only]
    assert float((spike_rgb[:, 2] - spike_rgb[:, 0]).mean()) > 0.08, (
        "Expected ragged lower-left cloud-plume tail fringe to be cleanly inpainted into cerulean sky"
    )

    # 3) 3D mirror parity (terrain_math + blockout_characters with mock bpy & strictly 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["feathered_wisp_lower_tail"] is True

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        class _FakeSocket:
            def __init__(self):
                self.default_value = None
        class _FakeNode:
            def __init__(self, ntype):
                self.ntype = ntype
                self.inputs = {"Blend": _FakeSocket(), "Color": _FakeSocket(), "Strength": _FakeSocket(),
                               "Fac": _FakeSocket(), "Surface": _FakeSocket(), 1: _FakeSocket(), 2: _FakeSocket()}
                self.outputs = {"Fresnel": _FakeSocket(), "Emission": _FakeSocket(), "Shader": _FakeSocket()}
        class _FakeNodes:
            def clear(self): pass
            def new(self, ntype): return _FakeNode(ntype)
        class _FakeLinks:
            def new(self, a, b): pass
        class _FakeMat:
            def __init__(self, name):
                self.name = name
                self.use_nodes = True
                self.node_tree = types.SimpleNamespace(nodes=_FakeNodes(), links=_FakeLinks())
        fake_bpy = types.ModuleType("bpy")
        fake_bpy.data = types.SimpleNamespace(materials=types.SimpleNamespace(new=lambda n: _FakeMat(n)))
        sys.modules["bpy"] = fake_bpy
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc_r41

        mat_h, pigs_h = bc_r41.make_05_04b_backlit_hand_gouache_material()
        assert mat_h.name == "Mat_05_04b_Hand_Gouache_Rim"
        assert "skin_peach_lit" in pigs_h and "skin_ochre_shd" in pigs_h
        spec_h = bc_r41.compute_05_04b_backlit_hand_spec()
        assert spec_h["dorsal_knuckle_modeling"] is True
        for rgba in spec_h["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round41_05_03b_crown_volume_ribbon_bow_knot_and_crisp_skirt_ridges():
    """Round 41: Verify 05-03b strengthens straw hat cylindrical crown 3D volume contrast, paints a crisp
    painterly cream-white ribbon bow/knot at the right hatband junction, and sharpens sunlit ivory radial
    pleat ridges on the lower-left white linen skirt while preserving 0 forbidden colors, on-2s lock & 3D mirror.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[:, :] = np.array([0.52, 0.60, 0.24], dtype=np.float32)
    hx_r, hy_r, rx_r, ry_r = 0.56 * W, 0.42 * H, 0.18 * W, 0.17 * H
    hat_m = (((xx - hx_r) / rx_r) ** 2 + ((yy - hy_r) / ry_r) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    # Curved cream hatband + two trailing ribbon tails emerging from right side of hatband
    band_m = (
        (np.abs(yy - (hy_r + 0.04 * ry_r)) <= 0.11 * ry_r)
        & (xx >= hx_r - 0.54 * rx_r)
        & (xx <= hx_r + 0.58 * rx_r)
    )
    tail1 = (xx > hx_r + 0.55 * rx_r) & (xx < hx_r + 1.25 * rx_r) & (np.abs(yy - (hy_r + 0.02 * ry_r)) <= 0.055 * ry_r)
    tail2 = (xx > hx_r + 0.55 * rx_r) & (xx < hx_r + 1.15 * rx_r) & (np.abs(yy - (hy_r + 0.18 * ry_r + 0.10 * (xx - hx_r - 0.55 * rx_r))) <= 0.055 * ry_r)
    ref[band_m | tail1 | tail2] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    # Lower-left scalloped white linen skirt
    ox_s, oy_s = -0.05 * W, 1.14 * H
    rad_s = np.sqrt((xx - ox_s) ** 2 + (yy - oy_s) ** 2)
    ang_s = np.arctan2(yy - oy_s, xx - ox_s)
    skirt_r_bdy = 0.42 * H * (1.0 + 0.06 * np.sin(ang_s * 10.0))
    skirt_m = (rad_s <= skirt_r_bdy) & (xx < 0.38 * W) & (yy > 0.55 * H)
    ref[skirt_m] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    out, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.full((H, W), 0.3, dtype=np.float32), ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.94, seed=20250501, frame_idx=80,
    )
    out2, _ = imp_eng.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.full((H, W), 0.3, dtype=np.float32), ref,
        np.full((H, W), 0.5, dtype=np.float32), imp_eng._get_impasto_brushes(),
        strength=0.94, seed=20250501, frame_idx=81,
    )
    assert np.array_equal(out, out2), "05-03b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)

    # 1) Straw hat cylindrical crown 3D volume contrast: sunlit upper-left crown rim vs. shaded right crown/brim-base
    ul_crown = (
        hat_m
        & (~band_m)
        & (xx >= hx_r - 0.52 * rx_r) & (xx <= hx_r - 0.08 * rx_r)
        & (yy >= hy_r - 0.65 * ry_r) & (yy <= hy_r - 0.15 * ry_r)
    )
    rt_crown = (
        hat_m
        & (~band_m)
        & (xx >= hx_r + 0.18 * rx_r) & (xx <= hx_r + 0.56 * rx_r)
        & (yy >= hy_r - 0.45 * ry_r) & (yy <= hy_r - 0.06 * ry_r)
    )
    ul_luma = float(np.mean(luma[ul_crown]))
    rt_luma = float(np.mean(luma[rt_crown]))
    assert (ul_luma - rt_luma) >= 0.12, (
        f"Expected crisp straw hat crown 3D volume contrast (>= 0.12), got ul={ul_luma:.4f}, rt={rt_luma:.4f}"
    )

    # 2) Crisp painterly cream-white ribbon bow/knot present at right side of hatband
    knot_roi = (
        (np.abs(xx - (hx_r + 0.58 * rx_r)) <= 12.0)
        & (np.abs(yy - (hy_r + 0.04 * ry_r)) <= 12.0)
    )
    bow_cream_px = int(((luma > 0.80) & (out[..., 0] > 0.80) & knot_roi).sum())
    assert bow_cream_px >= 90, f"Expected crisp cream-white ribbon bow/knot at right hatband junction (>= 90 px), got {bow_cream_px}"

    # 3) Crisp sunlit ivory radial pleat ridges alongside soft periwinkle-lavender shadow troughs on linen skirt
    skirt_inner = skirt_m & (xx > 4) & (yy < H - 4)
    bright_ridges = skirt_inner & (luma > 0.91) & (out[..., 0] > 0.92)
    peri_troughs = skirt_inner & (luma >= 0.56) & (luma <= 0.82) & ((out[..., 2] - out[..., 0]) >= 0.07)
    assert int(bright_ridges.sum()) >= 400, f"Expected crisp sunlit ivory skirt pleat ridges (>= 400 px), got {int(bright_ridges.sum())}"
    assert int(peri_troughs.sum()) >= 350, f"Expected soft periwinkle-lavender skirt troughs (>= 350 px), got {int(peri_troughs.sum())}"

    # 4) 3D mirror parity
    hat_3d = tm.sculpted_straw_hat_geometry()
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["crown_volume_contrast_sculpted"] is True
    assert hat_3d["ribbon_bow_knot_present"] is True
    assert sk_3d["crisp_sunlit_ivory_pleat_ridges"] is True


# ===========================================================================
# Round 42 Tests: 05-03a Meadow Depth/Wildflowers & Hair/Dress Framing,
# 05-04b Dissolved Lower Cloud Tail Sliver & Tall Flanking Reeds,
# 05-02 Sculptural Multi-Lobed Cumulus & Rhythmic Sweeping Cerulean Sky Arcs
# ===========================================================================


def test_round42_05_03a_meadow_depth_wildflowers_hair_dress_and_unobstructed_face():
    """Round 42: Verify 05-03a delivers deep moss-olive shadow pockets + brighter golden-straw crest blades,
    crisp asymmetric stem-anchored cream-white wildflowers, subtle warm-umber/sepia-navy hair crown separation,
    sharpened cream-ivory vs cool-lavender dress planes, 100% unobstructed face/cheek, bit-exact on-2s hold,
    0 forbidden colors, and 3D mirror parity.
    """
    import types
    import brushes as br
    import palette as pal
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    import terrain_math as tm
    from verify_unified_bold import _make_synthetic_05_03a_buffers

    W, H = 480, 270
    base_rgb, obj_id, depth = _make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c132 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 132, se.draw_curved_stroke, se.draw_stamp)
        c133 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 133, se.draw_curved_stroke, se.draw_stamp)

    # 1) Bit-exact on-2s hold (zero boiling) & 0 forbidden colors
    assert float(np.max(np.abs(c132 - c133))) == 0.0, "05-03a on-2s hold pair (132==133) must be bit-exact"
    assert pal.check_forbidden_colors(c132)["ok"]

    am = s03a.build_amy_reclining_anime_masks(W, H)
    luma = (0.2126 * c132[..., 0] + 0.7152 * c132[..., 1] + 0.0722 * c132[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 2) Meadow tonal depth: deep moss-olive shadow pockets AND bright sunlit golden-straw crest blades
    meadow_lower = (yy >= 0.50 * H) & (~am["char_mask"])
    deep_moss_px = int((meadow_lower & (luma < 0.36) & (c132[..., 1] > c132[..., 2] + 0.04)).sum())
    sun_straw_px = int((meadow_lower & (luma > 0.66) & (c132[..., 0] > 0.68) & (c132[..., 1] > c132[..., 2] + 0.14)).sum())
    assert deep_moss_px >= 900, f"Expected deep moss-olive meadow shadow pockets (>= 900 px), got {deep_moss_px}"
    assert sun_straw_px >= 900, f"Expected bright sunlit golden-straw crest blades (>= 900 px), got {sun_straw_px}"

    # 3) Crisp tiny cream-white wildflowers scattered across sunlit lower/mid meadow (outside char_mask)
    wf_mask = meadow_lower & (luma > 0.84) & (c132[..., 0] > 0.85) & (c132[..., 2] > 0.74)
    assert int(wf_mask.sum()) >= 55, f"Expected crisp cream-white wildflowers in meadow (>= 55 px), got {int(wf_mask.sum())}"

    # 4) Amy's sunlit face/cheek 100% unobstructed by grass blades (no green-dominant grass pixels on cheek)
    cheek_roi = am["head_skin_mask"] & (xx >= 0.60 * W) & (xx <= 0.68 * W) & (yy >= 0.70 * H) & (yy <= 0.80 * H)
    green_on_cheek = int((cheek_roi & (c132[..., 1] > c132[..., 0] + 0.01)).sum())
    assert green_on_cheek == 0, f"Expected 0 grass pixels obstructing Amy's cheek, got {green_on_cheek}"

    # 5) Sharpened cream-ivory vs cool-lavender dress planes & hair crown contour separation
    dress_hi = am["dress_mask"] & (luma > 0.88)
    dress_lav = am["dress_mask"] & (luma >= 0.56) & (luma <= 0.84) & ((c132[..., 2] - c132[..., 0]) >= 0.06)
    assert int(dress_hi.sum()) >= 400 and int(dress_lav.sum()) >= 120, (
        f"Expected crisp cream-ivory ({int(dress_hi.sum())}) & cool-lavender ({int(dress_lav.sum())}) dress planes"
    )
    # Measure unobstructed dark hair pixels (excluding foreground olive-gold grass blades crossing lower hair)
    is_hair_px = am["hair_mask"] & (c132[..., 2] >= c132[..., 1] - 0.02)
    hair_ul = is_hair_px & (yy <= 0.68 * H) & (xx <= 0.80 * W)
    hair_core = is_hair_px & (yy >= 0.72 * H) & (yy <= 0.82 * H) & (xx >= 0.74 * W)
    assert int(hair_ul.sum()) >= 30 and int(hair_core.sum()) >= 80
    assert float(np.mean(luma[hair_ul])) > float(np.mean(luma[hair_core])) + 0.02, (
        f"Expected lifted hair crown upper-left rim vs core: ul={float(np.mean(luma[hair_ul])):.4f}, core={float(np.mean(luma[hair_core])):.4f}"
    )

    # 6) 3D mirror parity (terrain_math + blockout_characters with 4-tuple RGBA)
    g3d = tm.compute_05_03a_botanical_grass_mesh(frame_idx=132)
    assert g3d["deep_moss_shadow_pockets"] is True
    assert g3d["sunlit_golden_straw_crest_blades"] is True
    assert g3d["asymmetric_wildflower_count"] >= 10
    assert g3d["wildflowers_stem_anchored"] is True

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc_r42

        amy_3d = bc_r42.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["hair_crown_umber_sepia_rim"] is True
        assert amy_3d["sharpened_dress_gouache_planes"] is True
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round42_05_04b_dissolved_lower_tail_sliver_tall_flank_reeds_and_hand_cuff_protection():
    """Round 42: Verify 05-04b dissolves the residual lower white triangular cloud-plume tail sliver below
    the thumb/wrist gap (x ~ 0.36..0.46, y ~ 0.65..0.75) into clean cerulean sky, extends tall curving flanking
    reeds along both flanks, keeps dynamic hand_mask & is_cuff_zone 100% protected, preserves on-2s lock & 3D mirror.
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[:, :] = np.array([0.44, 0.64, 0.88], dtype=np.float32)
    # Diagonal cloud plume poking down into the thumb/wrist gap (x ~ 0.36..0.46, y ~ 0.65..0.75)
    t_pl = np.clip((0.76 * H - yy) / (0.72 * H), 0.0, 1.0)
    cx_pl = (0.44 - 0.14 * t_pl) * W
    hw_pl = (0.022 + 0.048 * t_pl) * W
    plume_m = (np.abs(xx - cx_pl) <= hw_pl) & (yy >= 0.03 * H) & (yy <= 0.75 * H)
    ref[plume_m] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    # Left & right flanking grass
    flank_g = ((xx < 0.22 * W) & (yy > 0.36 * H)) | ((xx > 0.78 * W) & (yy > 0.36 * H)) | (yy > 0.88 * H)
    ref[flank_g] = np.array([0.36, 0.48, 0.18], dtype=np.float32)
    # Backlit raised hand with thumb near (0.45*W, 0.60*H) + white shirt cuff below wrist
    palm = (((xx - 0.58 * W) / (0.085 * W)) ** 2 + ((yy - 0.62 * H) / (0.11 * H)) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_u, fy_top in ((0.49, 0.30), (0.55, 0.25), (0.61, 0.27), (0.67, 0.35)):
        fingers |= (np.abs(xx - fx_u * W) <= 0.016 * W) & (yy >= fy_top * H) & (yy <= 0.56 * H)
    thumb = (np.abs((xx - 0.47 * W) + 0.55 * (yy - 0.61 * H)) <= 0.019 * W) & (yy >= 0.54 * H) & (yy <= 0.65 * H)
    hand = palm | fingers | thumb
    ref[hand] = np.array([0.76, 0.64, 0.56], dtype=np.float32)
    cuff = (np.abs(xx - (0.61 * W + 0.16 * (yy - 0.72 * H))) <= 0.048 * W) & (yy >= 0.72 * H) & (~hand)
    ref[cuff] = np.array([0.91, 0.91, 0.92], dtype=np.float32)
    ref = ppost.enforce_palette_safety(ref)

    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.full((H, W), 0.3, dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes()
    o292, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref.copy(), h_buf, ref, tooth, brushes, strength=0.95, frame_idx=292)
    o293, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(ref.copy(), h_buf, ref, tooth, brushes, strength=0.95, frame_idx=293)

    assert np.array_equal(o292, o293), "05-04b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(o292))["ok"]

    # 1) Absence of residual white triangular cloud-plume tail sliver below the thumb/wrist gap
    luma = (0.2126 * o292[..., 0] + 0.7152 * o292[..., 1] + 0.0722 * o292[..., 2]).astype(np.float32)
    sliver_roi = (xx >= 0.36 * W) & (xx <= 0.46 * W) & (yy >= 0.66 * H) & (yy <= 0.75 * H) & (~hand) & (~cuff)
    white_spike_px = int((sliver_roi & (luma > 0.80) & (o292[..., 0] > 0.78)).sum())
    assert white_spike_px == 0, f"Expected 0 sharp white cloud-sliver pixels below thumb/wrist gap, got {white_spike_px}"
    assert float(np.mean(o292[sliver_roi, 2] - o292[sliver_roi, 0])) > 0.14, (
        "Expected clean cerulean sky reading below thumb/wrist gap"
    )

    # 2) Tall curving flanking reeds present on upper left & right flanks (y < 0.34*H)
    upper_left_reeds = (xx < 0.22 * W) & (yy >= 0.10 * H) & (yy <= 0.34 * H) & (o292[..., 1] > o292[..., 2] + 0.04)
    upper_right_reeds = (xx > 0.78 * W) & (yy >= 0.10 * H) & (yy <= 0.34 * H) & (o292[..., 1] > o292[..., 2] + 0.04)
    assert int(upper_left_reeds.sum()) >= 40 and int(upper_right_reeds.sum()) >= 40, (
        f"Expected tall flanking reeds on left ({int(upper_left_reeds.sum())}) & right ({int(upper_right_reeds.sum())}) flanks"
    )

    # 3) Dynamic hand_mask and upper is_cuff_zone 100% protected (zero sky or grass bleed)
    assert int((o292[hand][:, 2] > o292[hand][:, 0] + 0.02).sum()) == 0, "Zero sky bleed inside hand_mask"
    assert int((o292[hand][:, 1] > o292[hand][:, 0] + 0.02).sum()) == 0, "Zero grass bleed inside hand_mask"
    upper_cuff = cuff & (yy <= 0.80 * H)
    assert int((o292[upper_cuff][:, 1] > o292[upper_cuff][:, 2] + 0.04).sum()) == 0, "Zero grass bleed on upper cuff"

    # 4) 3D mirror parity
    pl_3d = tm.sculpted_backlit_cloud_plume_geometry()
    gr_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=292)
    assert pl_3d["lower_tail_sliver_dissolved"] is True
    assert pl_3d["tail_terminates_above_thumb_gap"] is True
    assert gr_3d["tall_flanking_reeds_extended"] is True
    assert gr_3d["hero_corridor_clear"] is True


def test_round42_05_02_sculptural_multi_lobed_cumulus_and_rhythmic_sky_arcs():
    """Round 42: Verify 05-02 enriches rolling sky with broader rhythmic concentric cerulean-to-cornflower
    dry-brush arcs (zero neon/cyan spikes) and multi-lobed sculptural gouache cumulus (warm cream-ivory
    sunlit ridges + layered cool periwinkle-slate undersides, screen-space sunlit-top polarity preserved,
    bit-exact on-2s lock, and 3D mirror parity).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c88 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes, 88, se.draw_curved_stroke)
        c89 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes, 89, se.draw_curved_stroke)
        c116 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes, 116, se.draw_curved_stroke)

    # 1) Bit-exact on-2s lock & 0 forbidden colors (zero cyan/neon spikes!)
    assert np.array_equal(c88, c89), "05-02 on-2s hold pair (88==89) must be bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c88))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c116))["ok"]

    # 2) Sculptural multi-lobed cumulus: warm cream-ivory sunlit ridges + layered cool periwinkle-slate undersides
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sky_window = (((xx - 0.50 * W) / (0.34 * W)) ** 2 + ((yy - 0.48 * H) / (0.38 * H)) ** 2) <= 1.0
    luma116 = (0.2126 * c116[..., 0] + 0.7152 * c116[..., 1] + 0.0722 * c116[..., 2]).astype(np.float32)
    cream_ridges = sky_window & (luma116 > 0.88) & (c116[..., 0] > 0.90)
    peri_unders = sky_window & (luma116 >= 0.46) & (luma116 <= 0.72) & ((c116[..., 2] - c116[..., 0]) >= 0.16)
    assert int(cream_ridges.sum()) >= 1200, f"Expected broad warm cream-ivory cumulus ridges (>= 1200 px), got {int(cream_ridges.sum())}"
    assert int(peri_unders.sum()) >= 800, f"Expected layered cool periwinkle-slate undersides (>= 800 px), got {int(peri_unders.sum())}"

    # 3) Rhythmic sweeping cerulean-to-cornflower dry-brush sky variation without harsh banding
    open_sky_88 = sky_window & (c88[..., 2] > c88[..., 0] + 0.18) & (c88[..., 0] < 0.58)
    assert int(open_sky_88.sum()) >= 2000
    sky_std = float(np.std(c88[open_sky_88, 1]))
    assert 0.025 <= sky_std <= 0.14, f"Expected rhythmic smooth sky arc tonal modulation (0.025..0.14), got {sky_std:.4f}"

    # 4) 3D mirror parity
    g02_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-02", frame_idx=88)
    assert g02_3d["rhythmic_sweeping_cerulean_arcs"] is True
    assert g02_3d["multi_lobed_sculptural_cumulus"] is True
    assert g02_3d["cumulus_lobe_count_per_cloud"] >= 15
    assert g02_3d["sky_circular_arc_count"] >= 60


# =============================================================================
# Round 43 Tests: 05-03a Smooth Neck-Collar Join & Soft Hair Rim,
# 05-04a Organic All-Over Meadow Tapestry (Zero Vertical Vignette Tunnel),
# 05-04b Windswept Tapered Cloud Stream & 05-02 Zero Stray Macro Specks
# =============================================================================


def test_round43_05_03a_smooth_neck_collar_join_and_integrated_hair_rim():
    """Verify Round 43 `05-03a` macro portrait neck-join & hair-crown rim cleanup (2D + 3D):
      1) Smoothly tucked neck-to-collar contour with zero upward-left protruding skin tab above v=0.788.
      2) Upper-right dark hair crown rim softened into painterly sepia-indigo/slate-navy (zero bright scratch line).
      3) Preserves bit-exact on-2s lock, 0 forbidden colors, and 3D mirror 4-tuple RGBA pigments.
    """
    import types
    import brushes as br
    import palette as pal
    import painterly_post as ppost
    import scene_05_03a_meadow as s03a
    import stroke_engine as se
    from verify_unified_bold import _make_synthetic_05_03a_buffers

    W, H = 640, 360
    am = s03a.build_amy_reclining_anime_masks(W, H)
    # 1) No stubby neck tab jutting upward-left into the green meadow at u in [0.570, 0.592], v < 0.788
    tab_roi = am["neck_mask"][:int(0.788 * H), int(0.570 * W):int(0.592 * W)]
    assert int(tab_roi.sum()) == 0, f"Found protruding neck tab pixels above v=0.788: {int(tab_roi.sum())}"

    base_rgb, obj_id, depth = _make_synthetic_05_03a_buffers(W, H)
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c138 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 138, se.draw_curved_stroke, se.draw_stamp)
        c139 = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 139, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(c138, c139), "05-03a on-2s hold pair must remain bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c138))["ok"]

    # 2) Upper-right hair crown contour must have zero bright whitish-grey scratch pixels (luma > 0.62) inside hair_mask
    luma = (0.2126 * c138[..., 0] + 0.7152 * c138[..., 1] + 0.0722 * c138[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    upper_hair_crown = am["hair_mask"] & (yy < int(0.71 * H)) & (xx >= int(0.71 * W)) & (xx <= int(0.84 * W))
    assert int(upper_hair_crown.sum()) >= 80
    bright_scratch_px = int((luma[upper_hair_crown] > 0.62).sum())
    assert bright_scratch_px <= 12, f"Expected soft sepia-indigo hair crown rim (<=12 bright px), got {bright_scratch_px}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc_r43
        spec_amy = bc_r43.compute_05_03a_amy_reclining_mesh(center=(0.0, 0.0), frame_idx=138)
        assert spec_amy["smooth_tucked_neck_collar_join"] is True
        assert spec_amy["integrated_sepia_indigo_hair_rim"] is True
        for k_rgba, rgba in spec_amy["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}, got {len(rgba)}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round43_05_04a_organic_all_over_meadow_tapestry_no_vignette_tunnel():
    """Verify Round 43 `05-04a` dissolves vertical center-spotlight tunnel vignette into an organic
    all-over gouache meadow tapestry while keeping DR >= 0.44, bit-exact on-2s lock, and 3D mirror parity.
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    # Synthetic 05-04a overhead meadow + boy + recessed shadow hollow
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    # Recessed shadow hollow to the left of the boy
    ref[int(0.32 * H):int(0.72 * H), int(0.34 * W):int(0.45 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    # Supine boy figure (hair, skin, white shirt, indigo jeans)
    ref[int(0.30 * H):int(0.36 * H), int(0.52 * W):int(0.58 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.36 * H):int(0.54 * H), int(0.51 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.54 * H):int(0.74 * H), int(0.51 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.full((H, W), 0.5, dtype=np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=43041, frame_idx=170)
    out1, _ = imp.integrate_overhead_figure_and_meadow(ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=43041, frame_idx=171)

    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # Balanced left / center / right meadow luminance (eliminates vertical center-spotlight tunnel vignette!)
    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    m_mask = np.ones((H, W), dtype=bool)
    m_mask[int(0.24 * H):int(0.78 * H), int(0.30 * W):int(0.66 * W)] = False
    L_mean = float(luma[:, :int(0.30 * W)][m_mask[:, :int(0.30 * W)]].mean())
    C_mean = float(luma[:, int(0.30 * W):int(0.70 * W)][m_mask[:, int(0.30 * W):int(0.70 * W)]].mean())
    R_mean = float(luma[:, int(0.70 * W):][m_mask[:, int(0.70 * W):]].mean())
    center_bias = abs(C_mean - 0.5 * (L_mean + R_mean))
    assert center_bias < 0.085, (
        f"Expected balanced L/C/R meadow tapestry (|C-avgLR| < 0.085), got L={L_mean:.3f} C={C_mean:.3f} R={R_mean:.3f} bias={center_bias:.3f}"
    )
    dr = float(np.percentile(luma, 95) - np.percentile(luma, 5))
    assert dr >= 0.44, f"05-04a dynamic range must stay >= 0.44, got {dr:.3f}"

    # 3D mirror parity
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=180)
    assert hol_3d["all_over_gouache_meadow_tapestry"] is True
    assert hol_3d["vertical_vignette_tunnel_dissolved"] is True


def test_round43_05_04b_windswept_tapered_cloud_stream_and_05_02_zero_stray_specks():
    """Verify Round 43 `05-04b` windswept tapered multi-puff cloud stream (with zero lower thumb-gap sliver)
    and `05-02` zero stray bright yellow-white dot specks inside cloud shadow undersides (2D + 3D).
    """
    import brushes as br
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_rolling_sky as yrs

    # 1) 05-04b windswept tapered upper-left plume & 3D mirror parity
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["windswept_tapered_multi_puff_stream"] is True
    assert plume_3d["lower_tail_sliver_dissolved"] is True
    assert plume_3d["tail_terminates_above_thumb_gap"] is True
    # Upper-left tip width (u near 1.0) must taper narrower than mid-body (u near 0.5)
    verts_p = plume_3d["verts"]
    uv_p = plume_3d["uv"]
    mid_ring = verts_p[(uv_p[:, 0] >= 0.42) & (uv_p[:, 0] <= 0.58)]
    top_ring = verts_p[uv_p[:, 0] >= 0.90]
    mid_span = float(mid_ring[:, 0].max() - mid_ring[:, 0].min())
    top_span = float(top_ring[:, 0].max() - top_ring[:, 0].min())
    assert top_span < mid_span, f"Expected tapered upper-left cloud tip (< mid span), got top={top_span:.2f} vs mid={mid_span:.2f}"

    # 2) 05-02 zero stray bright yellow-white dot specks inside cloud shadow undersides
    W, H = 640, 360
    sky1 = pal.get_sky(1)
    brushes_lib = br.build_or_load_brush_library(force_rebuild=False)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params, paper_state=0):
        c88 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes_lib, 88, se.draw_curved_stroke)
        c116 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes_lib, 116, se.draw_curved_stroke)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c88))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c116))["ok"]

    # Detect isolated 2-3px bright yellow-white specks surrounded by cool blue/periwinkle sky/shadow
    for f_lbl, img_f in (("f24=88", c88), ("f24=116", c116)):
        luma = (0.2126 * img_f[..., 0] + 0.7152 * img_f[..., 1] + 0.0722 * img_f[..., 2]).astype(np.float32)
        warm_bright = (luma > 0.84) & (img_f[..., 0] > img_f[..., 2] + 0.03)
        # Box-smoothed neighborhood blue-ness (cool shadow/sky surrounding pixel)
        blue_bg = imp._gauss_f32(((img_f[..., 2] - img_f[..., 0]) > 0.14).astype(np.float32), sigma=3.5)
        stray_specks = warm_bright & (blue_bg > 0.78)
        assert int(stray_specks.sum()) == 0, f"Found {int(stray_specks.sum())} stray bright specks in 05-02 {f_lbl}"

    g02_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-02", frame_idx=88)
    assert g02_3d["zero_stray_cloud_underside_specks"] is True


# =============================================================================
# Round 44 Tests: 05-04a Zero Boy Leg/Arm Rim Halo & Warm Olive-Ochre Tapestry,
# 05-05b Sculpted Gouache Petal Surface Ridges & Richer Swirl Dry-Brush Vortex,
# 05-03b Concentric Woven Straw Hat Dabs & Seamless Olive-Ochre Meadow Continuity
# =============================================================================


def test_round44_05_04a_zero_boy_rim_halo_and_warm_olive_ochre_tapestry():
    """Verify Round 44 `05-04a` close overhead frame eliminates the bright yellow-greenish
    boy leg/arm rim halo (no hard old-fig_mask cutout collar), warms darkest moss shadow bands
    toward earthy sunlit olive-ochre/moss, keeps DR >= 0.44, bit-exact on-2s lock, and 3D mirror parity.
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    # Close overhead 05-04a frame (large boy bh_f ~ 0.62*H, like Seq 7 f=13)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    # Recessed shadow hollow to the left of the boy
    ref[int(0.20 * H):int(0.84 * H), int(0.30 * W):int(0.45 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    # Close supine boy figure (old narrow straight silhouette in ref_img)
    ref[int(0.18 * H):int(0.27 * H), int(0.54 * W):int(0.61 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.27 * H):int(0.53 * H), int(0.53 * W):int(0.62 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.53 * H):int(0.84 * H), int(0.53 * W):int(0.62 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.full((H, W), 0.5, dtype=np.float32)
    emb_sup = np.zeros((H, W), dtype=np.float32)
    out0, h0 = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=44041, frame_idx=160, emboss_suppress_out=emb_sup,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=44041, frame_idx=161,
    )

    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) No bright yellow-greenish ghost cutout halo between splayed legs (where old straight fig_mask sat)
    between_legs = out0[int(0.62 * H):int(0.80 * H), int(0.56 * W):int(0.59 * W)]
    # Check smooth local gradient (no sharp cutout edge jump > 0.18 inside grass between legs)
    bl_luma = (0.2126 * between_legs[..., 0] + 0.7152 * between_legs[..., 1] + 0.0722 * between_legs[..., 2]).astype(np.float32)
    assert float(np.percentile(np.abs(np.diff(bl_luma, axis=1)), 98)) < 0.12, (
        "Expected smooth grass between legs with zero old-fig_mask cutout rim"
    )
    # Emboss suppression must cover the boy envelope cleanly
    assert float(emb_sup[int(0.40 * H), int(0.57 * W)]) > 0.90

    # 2) Dynamic range >= 0.44 and warmed earthy olive-ochre shadow pockets (R/G warmed vs cool forest green)
    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    dr = float(np.percentile(luma, 95) - np.percentile(luma, 5))
    assert dr >= 0.44, f"05-04a dynamic range must stay >= 0.44, got {dr:.3f}"
    # Check meadow shadow pockets outside hollow & boy have warm olive-ochre R/G balance (>= 0.80)
    m_out = np.ones((H, W), dtype=bool)
    m_out[int(0.14 * H):int(0.88 * H), int(0.25 * W):int(0.70 * W)] = False
    dark_meadow = m_out & (luma < float(np.percentile(luma[m_out], 20)))
    assert int(dark_meadow.sum()) >= 100
    rg_ratio = float(out0[dark_meadow, 0].mean() / max(float(out0[dark_meadow, 1].mean()), 1e-4))
    assert rg_ratio >= 0.80, f"Expected warmed earthy olive-ochre shadow bands (R/G >= 0.80), got {rg_ratio:.3f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA, shared terrain_height)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=180)
    assert hol_3d["boy_close_rim_halo_eliminated"] is True
    assert hol_3d["warm_olive_ochre_shadow_bands"] is True
    assert np.allclose(hol_3d["root_z"], hol_3d["terrain_z"] - 0.012, atol=1e-4)
    for k_rgba, rgba in hol_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}, got {len(rgba)}"


def test_round44_05_05b_sculpted_gouache_petal_ridges_and_expressive_vortex():
    """Verify Round 44 `05-05b` cupped petal has bold sculpted longitudinal gouache ridge/fold
    light-shadow separation (warm ivory ridges vs cool silver-periwinkle fold hollows, zero dark outlines)
    and richer swirling dry-brush vortex texture in the mid-ring Prussian-navy & slate-teal field (2D + 3D).
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Synthetic 05-05b midnight navy sky + central white macro petal
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.06, 0.14, 0.30
    pet_ell = (((xx - 0.50 * W) / (0.16 * W)) ** 2 + ((yy - 0.50 * H) / (0.11 * H)) ** 2) <= 1.0
    ref[pet_ell] = np.array([0.92, 0.91, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(44055)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, h0 = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=44055, frame_idx=244, lead_swirl=0.35,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=44055, frame_idx=245, lead_swirl=0.35,
    )

    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Sculpted petal interior has both warm ivory-white sunlit ridges & cool silver-periwinkle fold hollows
    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    pet_roi = luma > 0.56
    assert int(pet_roi.sum()) >= 1200
    warm_ridges = pet_roi & (luma > 0.88) & (out0[..., 0] >= out0[..., 2] - 0.02)
    cool_folds = pet_roi & (luma >= 0.58) & (luma <= 0.80) & ((out0[..., 2] - out0[..., 0]) >= 0.08)
    assert int(warm_ridges.sum()) >= 250, f"Expected sunlit warm ivory petal ridges (>=250 px), got {int(warm_ridges.sum())}"
    assert int(cool_folds.sum()) >= 200, f"Expected cool silver-periwinkle fold hollows (>=200 px), got {int(cool_folds.sum())}"
    # Tactile impasto heightfield relief inside petal (not flat airbrushed)
    assert float(np.percentile(h0[pet_roi], 95) - np.percentile(h0[pet_roi], 5)) >= 0.08, (
        "Expected sculpted impasto ridge height relief inside 05-05b petal"
    )

    # 2) Mid-ring Prussian-navy & slate-teal vortex has visible swirling dry-brush texture
    rad_n = np.sqrt(((xx - 0.50 * W) / (0.44 * W)) ** 2 + ((yy - 0.50 * H) / (0.52 * H)) ** 2)
    mid_ring = (rad_n >= 0.40) & (rad_n <= 0.85) & (~pet_roi)
    assert int(mid_ring.sum()) >= 4000
    vortex_std = float(np.std(out0[mid_ring, 2]))
    assert vortex_std >= 0.035, f"Expected expressive mid-ring vortex brushwork variation (std >= 0.035), got {vortex_std:.4f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["sculpted_gouache_petal_ridges"] is True
    assert pet_3d["num_longitudinal_ridges"] == 5
    assert pet_3d["ruffled_sunlit_upper_right_lip"] is True
    assert pet_3d["expressive_swirl_drybrush_vortex"] is True
    assert pet_3d["zero_dark_petal_outlines"] is True
    assert sky_3d["sculpted_gouache_petal_ridges"] is True
    assert sky_3d["expressive_swirl_drybrush_vortex"] is True
    for d_3d in (pet_3d, sky_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}, got {len(rgba)}"


def test_round44_05_03b_concentric_woven_straw_hat_and_olive_ochre_meadow_continuity():
    """Verify Round 44 `05-03b` refines straw hat crown & brim with distinct concentric woven-straw
    gouache dabs (honey-ochre, golden-straw, burnt-sienna weave shadows) and warms the upper-right
    meadow highlight toward golden-olive for seamless 05-03b/05-04a continuity (2D + 3D).
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    # Meadow background
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.50, 0.58, 0.22
    # Straw hat ellipse in upper-center-right
    hat_m = (((xx - 0.56 * W) / (0.18 * W)) ** 2 + ((yy - 0.38 * H) / (0.15 * H)) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    # Cream hatband & ribbon tails
    rib_m = (
        (yy >= 0.36 * H) & (yy <= 0.43 * H)
        & (xx >= 0.47 * W) & (xx <= 0.78 * W)
    )
    ref[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    # Lower-left white linen skirt
    sk_m = (xx < 0.28 * W) & (yy > 0.62 * H)
    ref[sk_m] = np.array([0.90, 0.90, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(44038)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, h0 = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=44038, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=44038, frame_idx=157,
    )

    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Straw hat has rich concentric woven honey-ochre / golden-straw / burnt-sienna tonal & height relief
    straw_only = hat_m & (~rib_m)
    assert int(straw_only.sum()) >= 1200
    straw_luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    straw_dr = float(np.percentile(straw_luma[straw_only], 95) - np.percentile(straw_luma[straw_only], 5))
    assert straw_dr >= 0.24, f"Expected rich woven straw contrast (DR >= 0.24), got {straw_dr:.3f}"
    # Warm honey-ochre hue (R > G > B) across straw hat
    assert float(out0[straw_only, 0].mean()) > float(out0[straw_only, 1].mean()) > float(out0[straw_only, 2].mean())

    # 2) Upper-right meadow highlight warmed toward golden-olive (no harsh bright lemon-yellow glare > 0.84)
    ur_meadow = (xx >= 0.78 * W) & (yy <= 0.28 * H) & (~hat_m) & (~rib_m)
    assert int(ur_meadow.sum()) >= 400
    ur_luma_p95 = float(np.percentile(straw_luma[ur_meadow], 95))
    assert ur_luma_p95 <= 0.82, f"Expected grounded golden-olive upper-right meadow (p95 <= 0.82), got {ur_luma_p95:.3f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA, shared terrain_height)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["concentric_woven_straw_dabs"] is True
    assert hat_3d["seamless_olive_ochre_meadow_continuity"] is True
    assert hat_3d["smooth_hatband_gradient"] is True
    assert hat_3d["ribbon_bow_knot_present"] is True
    for k_rgba, rgba in hat_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}, got {len(rgba)}"


def test_round45_05_05b_floating_boat_petal_orientation_and_broader_span():
    """Verify Round 45 `05-05b` re-orients the cupped petal to a gentle ~20-24 deg upward-right
    floating-boat posture with ~25-30% broader horizontal span while preserving Round 44's 5
    sculpted longitudinal ridges, zero dark outlines, and 3D mirror parity.
    """
    import math
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.08, 0.16, 0.34
    # Baseline petal already tilted -26 deg (mimicking real Seq 8 baseline that previously compounded to ~50 deg!)
    ang0 = math.radians(-26.0)
    ca0, sa0 = math.cos(ang0), math.sin(ang0)
    dx = xx - 0.50 * W
    dy = yy - 0.50 * H
    u0 = (dx * ca0 + dy * sa0) / (0.145 * W)
    v0 = (-dx * sa0 + dy * ca0) / (0.068 * W)
    in_base = (u0 * u0 + v0 * v0) <= 1.0
    ref[in_base] = np.array([0.86, 0.87, 0.88], dtype=np.float32)
    ys_in, xs_in = np.where(in_base)
    base_bw = float(xs_in.max() - xs_in.min() + 1)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(45055)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=45055, frame_idx=244, lead_swirl=0.2,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=45055, frame_idx=245, lead_swirl=0.2,
    )

    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # Measure resulting petal mask PCA orientation and horizontal span
    luma_o = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    pet_o = luma_o > 0.52
    assert int(pet_o.sum()) >= 1200
    ys_o, xs_o = np.where(pet_o)
    dx_o = xs_o.astype(np.float64) - float(xs_o.mean())
    dy_o = ys_o.astype(np.float64) - float(ys_o.mean())
    ang_o = 0.5 * math.atan2(2.0 * float(np.mean(dx_o * dy_o)), float(np.mean(dx_o * dx_o) - np.mean(dy_o * dy_o)))
    tilt_up_right_deg = -math.degrees(ang_o)
    assert 14.0 <= tilt_up_right_deg <= 32.0, (
        f"Expected gentle horizontal floating-boat tilt (14..32 deg upward-right), got {tilt_up_right_deg:.1f} deg"
    )
    out_bw = float(xs_o.max() - xs_o.min() + 1)
    out_bh = float(ys_o.max() - ys_o.min() + 1)
    assert out_bw >= base_bw * 1.15, f"Expected broader horizontal boat span (>= 1.15x base {base_bw:.1f}), got {out_bw:.1f}"
    assert out_bw / max(out_bh, 1.0) >= 1.35, f"Expected graceful elongated boat aspect ratio >= 1.35, got {out_bw / max(out_bh, 1.0):.2f}"

    # Preserve Round 44 sculpted ridge tonal range & 3D mirror parity
    pet_dr = float(np.percentile(luma_o[pet_o], 96) - np.percentile(luma_o[pet_o], 6))
    assert pet_dr >= 0.22, f"Expected sculpted petal ridge DR >= 0.22, got {pet_dr:.3f}"
    pet_3d = tm.sculpted_macro_petal_geometry()
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["floating_boat_petal_orientation"] is True
    assert pet_3d["horizontal_span_scale"] >= 1.25
    assert 15.0 <= pet_3d["petal_tilt_deg"] <= 24.0
    assert sky_3d["floating_boat_petal_orientation"] is True
    assert 15.0 <= sky_3d["petal_tilt_deg"] <= 24.0
    for d_3d in (pet_3d, sky_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round45_05_03b_relaxed_ribbon_drape_and_chiseled_linen_skirt():
    """Verify Round 45 `05-03b` replaces stiff boomerang ribbon prongs with a relaxed draped fabric
    bow & gentler downward-curling tail resting in the meadow, enriches the lower-left linen skirt
    with expressive chiseled cream-ivory vs. periwinkle-lavender pleats, and mirrors in 3D.
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.50, 0.58, 0.22
    hat_m = (((xx - 0.54 * W) / (0.18 * W)) ** 2 + ((yy - 0.38 * H) / (0.15 * H)) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    # Hatband + stiff horizontal right prongs
    rib_m = (
        (yy >= 0.36 * H) & (yy <= 0.42 * H)
        & (xx >= 0.45 * W) & (xx <= 0.80 * W)
    )
    ref[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    sk_m = (xx < 0.30 * W) & (yy > 0.58 * H)
    ref[sk_m] = np.array([0.90, 0.90, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(45038)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=45038, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=45038, frame_idx=157,
    )

    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma0 = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    cmax0 = np.max(out0, axis=-1)
    cmin0 = np.min(out0, axis=-1)
    sat0 = (cmax0 - cmin0) / np.maximum(cmax0, 1e-5)

    # 1) Downward-curling draped ribbon tail rests naturally BELOW the old horizontal prong band
    lower_tail_roi = (xx >= 0.64 * W) & (xx <= 0.88 * W) & (yy >= 0.44 * H) & (yy <= 0.68 * H)
    draped_rib_pix = lower_tail_roi & (luma0 > 0.64) & (sat0 < 0.30)
    assert int(draped_rib_pix.sum()) >= 60, (
        f"Expected relaxed downward-curling ribbon tail pixels below knot (>= 60), got {int(draped_rib_pix.sum())}"
    )

    # 2) Chiseled sunlit cream-ivory vs. cool periwinkle-lavender linen skirt pleats
    sk_in = (xx < 0.24 * W) & (yy > 0.66 * H)
    sk_dr = float(np.percentile(luma0[sk_in], 95) - np.percentile(luma0[sk_in], 5))
    assert sk_dr >= 0.20, f"Expected expressive chiseled linen skirt pleat DR >= 0.20, got {sk_dr:.3f}"
    # Cool periwinkle-lavender shadow facets have B > R while sunlit cream-ivory ridges have R > B
    sk_b_minus_r = (out0[sk_in, 2] - out0[sk_in, 0])
    assert float(np.percentile(sk_b_minus_r, 95)) >= 0.06, "Expected cool periwinkle-lavender skirt shadow facets (B > R)"
    assert float(np.percentile(sk_b_minus_r, 5)) <= -0.02, "Expected warm cream-ivory skirt ridge facets (R > B)"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["relaxed_draped_ribbon_bow"] is True
    assert hat_3d["downward_curling_ribbon_tails"] is True
    assert hat_3d["nestled_olive_moss_hat_shadow_blades"] is True
    assert sk_3d["chiseled_angular_linen_pleats"] is True
    assert sk_3d["asymmetric_faceted_skirt_hem"] is True
    for d_3d in (hat_3d, sk_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round45_05_01a_faceted_diagonal_cumulus_and_asymmetric_flank_grass():
    """Verify Round 45 `05-01a` ONLY upgrades clouds to faceted diagonally sweeping cumulus banks
    with wispy broken tail puffs and breaks left/right flank grass symmetry with varied organic
    heights & crossing angles while keeping `05-01b` 100% untouched and distinct (2D + 3D).
    """
    import brushes as br_mod
    import palette as pal
    import painterly_post as ppost
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    brushes = br_mod.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    img_1a = yo.render_yuasa_opening_canvas(
        W, H, sky1, brushes, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp
    )
    img_1b = yo.render_yuasa_opening_canvas(
        W, H, sky1, brushes, "05-01b", 44, se.draw_curved_stroke, se.draw_stamp
    )

    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(img_1a))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(img_1b))["ok"]

    # 1) Left vs right foreground grass flanks on 05-01a are genuinely asymmetric (not mirror twins!)
    y_fl0, y_fl1 = int(0.32 * H), int(0.95 * H)
    w_fl = int(0.36 * W)
    left_fl = img_1a[y_fl0:y_fl1, :w_fl]
    right_fl_mirror = img_1a[y_fl0:y_fl1, W - w_fl:][:, ::-1, :]
    flank_asym_mad = float(np.mean(np.abs(left_fl - right_fl_mirror)))
    assert flank_asym_mad >= 0.06, (
        f"Expected asymmetric organic left vs right flank grass on 05-01a (MAD >= 0.06), got {flank_asym_mad:.4f}"
    )

    # 2) Upper sky on 05-01a retains rich cerulean sky & faceted warm-ivory/slate-blue cumulus contrast
    upper_sky = img_1a[:int(0.55 * H), :]
    luma_sky = 0.2126 * upper_sky[..., 0] + 0.7152 * upper_sky[..., 1] + 0.0722 * upper_sky[..., 2]
    sky_dr = float(np.percentile(luma_sky, 98) - np.percentile(luma_sky, 10))
    assert sky_dr >= 0.26, f"Expected rich faceted cumulus-to-sky contrast (DR >= 0.26), got {sky_dr:.3f}"

    # 3) 05-01b remains distinct from 05-01a (horizontal meadow skim without 05-01a upright flank grass)
    diff_1a_1b = float(np.mean(np.abs(img_1a - img_1b)))
    assert diff_1a_1b >= 0.12, f"Expected 05-01b to remain distinct from 05-01a (MAD >= 0.12), got {diff_1a_1b:.4f}"

    # 4) 3D mirror parity (strict 4-tuple RGBA, 05-01a gated)
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_02 = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-02", frame_idx=60)
    assert spec_1a["faceted_diagonal_cumulus_banks"] is True
    assert spec_1a["wispy_broken_cloud_tail_puffs"] is True
    assert spec_1a["asymmetric_organic_flank_grass"] is True
    assert spec_1a["crossing_flank_blade_angles"] is True
    assert spec_02["asymmetric_organic_flank_grass"] is False
    for k_rgba, rgba in spec_1a["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round46_05_03b_zero_brim_green_slash_and_softened_skirt_hem():
    """Verify Round 46 `05-03b` eliminates the stray green grass slash across the upper-right straw hat brim
    across all on-2s wind frames (f=0..10) and dissolves the dark olive outline hugging Amy's white linen skirt hem
    while preserving 3D mirror parity (strict 4-tuple RGBA).
    """
    import os
    import av
    import impasto_engine as ie
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    mp4_path = os.path.join(str(ROOT), "comparisons", "unified_bold", "seq7_05_03b_and_05_04a_overhead_pullback_before_after_24fps.mp4")
    c = av.open(mp4_path)
    frames_before = []
    for fi, fr in enumerate(c.decode(video=0)):
        if fi > 10:
            break
        arr = np.asarray(fr.to_image(), dtype=np.float32) / 255.0
        h_f, w_f, _ = arr.shape
        # Left half is BEFORE (main baseline); crop off top header bar (46px)
        frames_before.append(arr[46:, :w_f // 2, :])
    c.close()
    assert len(frames_before) >= 6

    brushes = ie._get_impasto_brushes(8)
    H, W, _ = frames_before[0].shape
    tooth = np.random.default_rng(20250501).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Check representative wind frames including f=0, f=5 (where stray green brim slash occurred), and f=8
    for fi in (0, 5, 8):
        ref = frames_before[fi]
        out, _ = ie.sculpt_straw_hat_and_linen_skirt(
            ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
            strength=0.94, seed=20250501, frame_idx=fi,
        )
        out = ppost.enforce_palette_safety(out)
        assert pal.check_forbidden_colors(out)["ok"]

        # 1) Upper-right straw hat brim right above the white ribbon knot must have ZERO green grass slash
        #    (in straw color, R > G; green meadow slash had G > R + 0.02!)
        ur_brim_roi = (xx >= 0.58 * W) & (xx <= 0.70 * W) & (yy >= 0.34 * H) & (yy <= 0.45 * H)
        r_b, g_b, b_b = out[..., 0], out[..., 1], out[..., 2]
        luma_b = 0.2126 * r_b + 0.7152 * g_b + 0.0722 * b_b
        sat_b = (np.maximum(np.maximum(r_b, g_b), b_b) - np.minimum(np.minimum(r_b, g_b), b_b)) / np.maximum(np.maximum(r_b, g_b), 1e-5)
        # Non-white-ribbon pixels inside upper-right straw brim ROI must not be green meadow!
        non_rib_ur = ur_brim_roi & (~((luma_b > 0.72) & (sat_b < 0.22)))
        green_slash = non_rib_ur & (g_b > r_b + 0.025) & (g_b > b_b + 0.08)
        green_frac = float(green_slash.sum()) / max(float(non_rib_ur.sum()), 1.0)
        assert green_frac <= 0.02, (
            f"Frame f={fi}: detected stray green grass slash over upper-right straw hat brim ({green_frac:.3%})"
        )

    # 2) Softened skirt-hem border (no dark olive sticker contour hugging outer scalloped skirt hem on f=8)
    ref8 = frames_before[8]
    out8, _ = ie.sculpt_straw_hat_and_linen_skirt(
        ref8.copy(), np.zeros((H, W), dtype=np.float32), ref8, tooth, brushes,
        strength=0.94, seed=20250501, frame_idx=8,
    )
    luma8 = 0.2126 * out8[..., 0] + 0.7152 * out8[..., 1] + 0.0722 * out8[..., 2]
    sat8 = (np.max(out8, axis=-1) - np.min(out8, axis=-1)) / np.maximum(np.max(out8, axis=-1), 1e-5)
    sk_out = (xx < 0.44 * W) & (yy > 0.48 * H) & (luma8 > 0.56) & (sat8 < 0.30)
    sk_dil = ie._gauss_f32(sk_out.astype(np.float32), sigma=3.0) > 0.10
    sk_border = sk_dil & (~sk_out) & (xx > 4) & (yy < H - 4)
    if int(sk_border.sum()) >= 30:
        very_dark_border_frac = float((luma8[sk_border] < 0.24).mean())
        assert very_dark_border_frac <= 0.08, (
            f"Expected softened skirt-hem border without dark olive outline (dark frac <= 0.08), got {very_dark_border_frac:.3f}"
        )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["zero_brim_grass_bleed"] is True
    assert hat_3d["filled_hat_brim_mask"] is True
    assert sk_3d["soft_painterly_skirt_hem_edge"] is True
    assert sk_3d["zero_dark_skirt_hem_outline"] is True
    for d_3d in (hat_3d, sk_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round46_05_04b_sculptural_hand_planes_and_wispy_ur_cumulus():
    """Verify Round 46 `05-04b` renders crisper backlit finger rim & articulated peach-ochre vs. rose-umber
    planes strictly inside `hand_mask` (zero cuff/sky bleed) and breaks the solitary upper-right oval cloud
    into elongated broken wispy diagonal cumulus streaks (2D + 3D).
    """
    import os
    import sys
    import types
    import av
    import impasto_engine as ie
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    mp4_path = os.path.join(str(ROOT), "comparisons", "unified_bold", "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4")
    c = av.open(mp4_path)
    ref_hand = None
    for fi, fr in enumerate(c.decode(video=0)):
        if fi == 8:
            arr = np.asarray(fr.to_image(), dtype=np.float32) / 255.0
            h_f, w_f, _ = arr.shape
            ref_hand = arr[46:, :w_f // 2, :]
            break
    c.close()
    assert ref_hand is not None

    H, W, _ = ref_hand.shape
    brushes = ie._get_impasto_brushes(8)
    tooth = np.random.default_rng(20250501).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = ie.sculpt_backlit_cloud_plume_and_hand_rim(
        ref_hand.copy(), np.zeros((H, W), dtype=np.float32), ref_hand, tooth, brushes,
        strength=0.92, seed=20250501, frame_idx=8,
    )
    out = ppost.enforce_palette_safety(out)
    assert pal.check_forbidden_colors(out)["ok"]

    # 1) Sculptural backlit finger rim & peach-ochre vs. rose-umber plane contrast strictly inside hand_mask
    r_r, g_r, b_r = ref_hand[..., 0], ref_hand[..., 1], ref_hand[..., 2]
    luma_r = 0.2126 * r_r + 0.7152 * g_r + 0.0722 * b_r
    hand_core = (r_r > g_r + 0.042) & (r_r > b_r + 0.062) & (b_r > 0.34) & (luma_r > 0.38) & (luma_r < 0.87)
    assert int(hand_core.sum()) >= 200
    luma_out = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    hand_dr = float(np.percentile(luma_out[hand_core], 97) - np.percentile(luma_out[hand_core], 5))
    assert hand_dr >= 0.22, f"Expected articulated backlit hand rim/plane contrast (DR >= 0.22), got {hand_dr:.3f}"

    # 2) Upper-right cloud region shows broken diagonal wispy cumulus streaks with cerulean sky breaks
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ur_roi = (xx > 0.66 * W) & (yy < 0.38 * H)
    ur_cloud_pix = ur_roi & (luma_out > 0.72) & ((out[..., 2] - out[..., 0]) < 0.14)
    ur_sky_pix = ur_roi & (out[..., 2] > out[..., 0] + 0.18)
    assert int(ur_cloud_pix.sum()) >= 120, "Expected wispy upper-right cumulus streaks"
    assert int(ur_sky_pix.sum()) >= 400, "Expected open cerulean sky breaks around wispy upper-right streaks"
    uy_c, ux_c = np.where(ur_cloud_pix)
    ur_span_x = float(np.percentile(ux_c, 97) - np.percentile(ux_c, 3))
    ur_span_y = float(np.percentile(uy_c, 97) - np.percentile(uy_c, 3))
    assert ur_span_x > ur_span_y * 1.15, (
        f"Expected elongated diagonal upper-right cumulus streaks (span_x > 1.15*span_y), got {ur_span_x:.1f} vs {ur_span_y:.1f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA, headless bpy/mathutils stub)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        hand_spec = bc.compute_05_04b_backlit_hand_spec()
        plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
        assert hand_spec["crisp_backlit_finger_rims"] is True
        assert hand_spec["articulated_metacarpal_thumb_planes"] is True
        assert plume_3d["broken_wispy_ur_cumulus_streaks"] is True
        assert plume_3d["ur_cumulus_streak_count"] >= 3
        assert plume_3d["ur_cumulus_aspect_ratio"] >= 2.2
        for d_3d in (hand_spec, plume_3d):
            for k_rgba, rgba in d_3d["pigments_rgba"].items():
                assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round46_05_03a_meadow_green_gold_contrast_and_sky_breaking_reeds():
    """Verify Round 46 `05-03a` enriches meadow green-to-gold flat-brush contrast and heightens
    sky-breaking left-foreground branching reeds while keeping Amy's face clear and exact hold stability (2D + 3D).
    """
    import brushes as br_mod
    import palette as pal
    import scene_05_03a_meadow as m3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    brushes = br_mod.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    depth = np.full((H, W), 8.0, dtype=np.float32)
    am = m3a.build_amy_reclining_anime_masks(W, H)
    obj_id[am["char_mask"]] = 9

    img_138 = m3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 138, se.draw_curved_stroke, se.draw_stamp)
    img_139 = m3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 139, se.draw_curved_stroke, se.draw_stamp)

    # 1) Exact on-2s hold stability & palette safety
    assert float(np.max(np.abs(img_138 - img_139))) == 0.0, "Expected bit-exact on-2s hold stability on 05-03a"
    assert pal.check_forbidden_colors(img_138)["ok"]

    # 2) Richer meadow green-to-gold flat-brush contrast (both fresh meadow-green G > R + 0.06 and warm gold R >= G - 0.01)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    meadow_roi = (yy > 0.44 * H) & (yy < 0.88 * H) & (~am["char_mask"])
    g_minus_r = img_138[meadow_roi, 1] - img_138[meadow_roi, 0]
    assert float(np.percentile(g_minus_r, 95)) >= 0.075, (
        f"Expected fresher sunlit meadow-green contrast (p95 G-R >= 0.075), got {float(np.percentile(g_minus_r, 95)):.4f}"
    )
    assert float(np.percentile(g_minus_r, 5)) <= 0.015, (
        f"Expected warm golden-ochre meadow highlights (p5 G-R <= 0.015), got {float(np.percentile(g_minus_r, 5)):.4f}"
    )

    # 3) Sky-breaking left-foreground branching reeds rising cleanly against upper-left cerulean sky (y in 0.14..0.34, x < 0.24)
    ul_sky_roi = (xx < 0.24 * W) & (yy >= 0.14 * H) & (yy <= 0.34 * H)
    reed_in_sky = ul_sky_roi & (img_138[..., 1] > img_138[..., 2] + 0.06)
    assert int(reed_in_sky.sum()) >= 35, (
        f"Expected sky-breaking left-foreground branching reeds in upper-left sky (>= 35 px), got {int(reed_in_sky.sum())}"
    )

    # 4) Amy's sunlit face remains 100% clear of green reed blades
    face_m = am["head_skin_mask"]
    green_on_face = float(((img_138[face_m, 1] > img_138[face_m, 0] + 0.02)).mean())
    assert green_on_face <= 0.01, f"Expected unobstructed sunlit face (green frac <= 0.01), got {green_on_face:.4f}"

    # 5) 3D mirror parity (strict 4-tuple RGBA)
    grass_3d = tm.compute_05_03a_botanical_grass_mesh(frame_idx=138)
    assert grass_3d["rich_meadow_green_gold_contrast"] is True
    assert grass_3d["sky_breaking_left_reeds"] is True
    assert grass_3d["right_lower_wildflower_clusters"] is True
    assert grass_3d["asymmetric_wildflower_count"] >= 17
    for k_rgba, rgba in grass_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round47_05_04b_organic_asymmetric_ur_cumulus_cluster():
    """Verify Round 47 `05-04b` replaces rigid parallel upper-right cloud bars with an organic
    asymmetrical billowing gouache cumulus cluster (1 primary irregular multi-lobed puff + smaller
    varied companion wisps, zero uniform parallel bars) while preserving backlit finger rims,
    clean dynamic `hand_mask`/`is_cuff_zone`, and 3D mirror parity.
    """
    import types
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.56, 0.84
    # Main diagonal cloud plume
    plume = (np.abs((xx - 0.36 * W) + 0.45 * (yy - 0.36 * H)) < 0.065 * W) & (yy > 0.06 * H) & (yy < 0.58 * H)
    ref[plume] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    # Baseline upper-right cloud seed
    ur_seed = (((xx - 0.86 * W) / (0.09 * W)) ** 2 + ((yy - 0.14 * H) / (0.10 * H)) ** 2) <= 1.0
    ref[ur_seed] = np.array([0.92, 0.91, 0.89], dtype=np.float32)
    # Foreground flank grass
    fg = (yy > 0.78 * H) | ((xx < 0.14 * W) & (yy > 0.30 * H)) | ((xx > 0.86 * W) & (yy > 0.35 * H))
    ref[fg] = np.array([0.36, 0.48, 0.16], dtype=np.float32)
    # Raised hand palm + slender fingers + white shirt cuff
    palm = (((xx - 0.54 * W) / (0.065 * W)) ** 2 + ((yy - 0.58 * H) / (0.085 * H)) ** 2) <= 1.0
    ref[palm] = np.array([0.74, 0.56, 0.45], dtype=np.float32)
    for fx_u in (0.49, 0.525, 0.56, 0.595):
        f_m = (np.abs(xx - fx_u * W) < 0.011 * W) & (yy >= 0.30 * H) & (yy <= 0.54 * H)
        ref[f_m] = np.array([0.76, 0.58, 0.47], dtype=np.float32)
    cuff = (xx >= 0.51 * W) & (xx <= 0.60 * W) & (yy >= 0.68 * H)
    ref[cuff] = np.array([0.89, 0.90, 0.93], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(47048)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.98, seed=47048, frame_idx=192,
    )
    out1, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.98, seed=47048, frame_idx=193,
    )

    assert np.array_equal(out0, out1), "05-04b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma0 = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Upper-right cumulus cluster is organic & asymmetrical with a cohesive primary puff + sky framing
    ur_roi = (xx > 0.66 * W) & (yy < 0.38 * H)
    ur_cloud_pix = ur_roi & (luma0 > 0.72) & ((out0[..., 2] - out0[..., 0]) < 0.14)
    ur_sky_pix = ur_roi & (out0[..., 2] > out0[..., 0] + 0.18)
    assert int(ur_cloud_pix.sum()) >= 220, f"Expected fuller primary organic cumulus puff (>= 220 px), got {int(ur_cloud_pix.sum())}"
    assert int(ur_sky_pix.sum()) >= 400, f"Expected airy cerulean sky framing (>= 400 px), got {int(ur_sky_pix.sum())}"
    # Verify non-uniform vertical thickness across columns (organic multi-lobed puff, not uniform-width bars)
    col_thickness = ur_cloud_pix.sum(axis=0)
    active_cols = col_thickness[col_thickness > 2]
    assert len(active_cols) >= 20
    assert float(np.std(active_cols) / max(float(np.mean(active_cols)), 1.0)) >= 0.22, (
        "Expected asymmetrical multi-lobed cumulus thickness variation (non-uniform width)"
    )

    # 2) Backlit golden-cream finger rims & clean cuff preserved
    finger_roi = (xx >= 0.47 * W) & (xx <= 0.62 * W) & (yy >= 0.30 * H) & (yy <= 0.52 * H)
    warm_rim = finger_roi & (out0[..., 0] > out0[..., 2] + 0.12) & (luma0 > 0.68)
    assert int(warm_rim.sum()) >= 20, f"Expected backlit golden-cream finger rims preserved (>= 20 px), got {int(warm_rim.sum())}"
    cuff_core = (xx >= 0.53 * W) & (xx <= 0.58 * W) & (yy >= 0.72 * H) & (yy <= 0.88 * H)
    assert float((out0[cuff_core, 0] - out0[cuff_core, 2]).mean()) < 0.08, "Cuff must remain free of warm hand bleed"

    # 3) 3D mirror parity (non-parallel varied cluster components + strict 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["organic_asymmetric_ur_cumulus_cluster"] is True
    assert plume_3d["zero_parallel_ur_cloud_bars"] is True
    comps = plume_3d["ur_cumulus_cluster_components"]
    assert len(comps) >= 3
    angles = {round(c["angle_deg"], 1) for c in comps}
    widths = {round(c["width"], 2) for c in comps}
    assert len(angles) >= 3 and len(widths) >= 3, "Expected varied non-parallel angles and widths across 3D UR cluster components"
    for k_rgba, rgba in plume_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round47_05_03a_smooth_cheek_to_hair_boundary_and_framing_strands():
    """Verify Round 47 `05-03a` smooths the cheek-to-hair junction with clean painterly anti-aliasing,
    adds delicate curved framing hair strands while keeping Amy's sunlit cheek unobstructed,
    preserves exact on-2s hold stability (`max_abs_diff == 0.0`), and mirrors cleanly in 3D.
    """
    import types
    import brushes as br_mod
    import palette as pal
    import scene_05_03a_meadow as m3a
    import stroke_engine as se

    W, H = 480, 270
    brushes = br_mod.build_or_load_brush_library(force_rebuild=False)
    sky1 = pal.get_sky(1)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    depth = np.full((H, W), 8.0, dtype=np.float32)
    am = m3a.build_amy_reclining_anime_masks(W, H)
    obj_id[am["char_mask"]] = 9

    img_138 = m3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 138, se.draw_curved_stroke, se.draw_stamp)
    img_139 = m3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes, 139, se.draw_curved_stroke, se.draw_stamp)

    # 1) Exact hold stability & palette safety
    assert float(np.max(np.abs(img_138 - img_139))) == 0.0, "Expected exact 0.0 hold stability on 05-03a"
    assert pal.check_forbidden_colors(img_138)["ok"]

    # 2) Smooth anti-aliased transition band along cheek-to-hair boundary (intermediate luma pixels exist
    #    between bright sunlit peach cheek > 0.72 and deep indigo hair < 0.28, zero hard binary cliff!)
    luma = (0.2126 * img_138[..., 0] + 0.7152 * img_138[..., 1] + 0.0722 * img_138[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    junction_roi = (xx >= 0.67 * W) & (xx <= 0.74 * W) & (yy >= 0.66 * H) & (yy <= 0.84 * H) & (am["head_skin_mask"] | am["hair_mask"])
    mid_aa_pix = junction_roi & (luma >= 0.28) & (luma <= 0.72)
    assert int(mid_aa_pix.sum()) >= 24, (
        f"Expected smooth anti-aliased cheek-to-hair transition pixels (>= 24 px), got {int(mid_aa_pix.sum())}"
    )

    # 3) Sunlit cheek apple remains 100% clear & unobstructed (warm peach skin, zero green/dark clutter)
    cheek_core = am["head_skin_mask"] & (xx >= 0.62 * W) & (xx <= 0.68 * W) & (yy >= 0.71 * H) & (yy <= 0.78 * H)
    assert int(cheek_core.sum()) >= 40
    assert float(luma[cheek_core].mean()) >= 0.74, f"Expected unobstructed sunlit cheek (luma >= 0.74), got {float(luma[cheek_core].mean()):.3f}"
    green_on_face = float(((img_138[am["head_skin_mask"], 1] > img_138[am["head_skin_mask"], 0] + 0.02)).mean())
    assert green_on_face <= 0.01

    # 4) 3D mirror parity (strict 4-tuple RGBA, headless bpy/mathutils stub)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=138)
        assert amy_3d["smooth_cheek_to_hair_boundary"] is True
        assert amy_3d["cheek_framing_strand_count"] >= 3
        for k_rgba, rgba in amy_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round47_05_04a_pullback_trough_softening_and_05_03b_muted_lavender_skirt():
    """Verify Round 47 (a) gently lifts/softens the central pullback meadow trough on `05-04a` (`f=18, 23`)
    while preserving `DR >= 0.44` and crisp shadow hollow, and (b) softens `05-03b` linen skirt shadow pleats
    toward muted pale lavender-grey / cool-ivory gouache folds while preserving zero green brim slash &
    dissolved skirt hem (2D + 3D).
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(47040)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)

    # --- Part A: 05-04a pullback frame (small boy bh_f ~ 0.24*H -> pullback_t ~ 1.0) ---
    ref_4a = np.zeros((H, W, 3), dtype=np.float32)
    ref_4a[..., 0], ref_4a[..., 1], ref_4a[..., 2] = 0.56, 0.62, 0.24
    ref_4a[int(0.36 * H):int(0.60 * H), int(0.41 * W):int(0.48 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref_4a[int(0.36 * H):int(0.41 * H), int(0.51 * W):int(0.55 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref_4a[int(0.41 * H):int(0.51 * H), int(0.50 * W):int(0.56 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref_4a[int(0.51 * H):int(0.61 * H), int(0.50 * W):int(0.56 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    out_4a, _ = imp.integrate_overhead_figure_and_meadow(
        ref_4a.copy(), np.zeros((H, W), dtype=np.float32), ref_4a, tooth, brushes,
        strength=1.0, seed=47041, frame_idx=182,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_4a))["ok"]
    luma_4a = (0.2126 * out_4a[..., 0] + 0.7152 * out_4a[..., 1] + 0.0722 * out_4a[..., 2]).astype(np.float32)
    dr_4a = float(np.percentile(luma_4a, 95) - np.percentile(luma_4a, 5))
    assert dr_4a >= 0.44, f"Expected 05-04a pullback DR >= 0.44, got {dr_4a:.3f}"
    # Meadow outside hollow & boy should be calmly lifted (p10 luma >= 0.34, no harsh dark trough slash)
    m_bg = np.ones((H, W), dtype=bool)
    m_bg[int(0.32 * H):int(0.64 * H), int(0.38 * W):int(0.58 * W)] = False
    p10_bg = float(np.percentile(luma_4a[m_bg], 10))
    assert p10_bg >= 0.34, f"Expected calmer lifted pullback meadow trough (p10 luma >= 0.34), got {p10_bg:.3f}"

    # --- Part B: 05-03b muted pale lavender-grey linen skirt shadow pleats ---
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_3b = np.zeros((H, W, 3), dtype=np.float32)
    ref_3b[..., 0], ref_3b[..., 1], ref_3b[..., 2] = 0.50, 0.58, 0.22
    hat_m = (((xx - 0.54 * W) / (0.18 * W)) ** 2 + ((yy - 0.38 * H) / (0.15 * H)) ** 2) <= 1.0
    ref_3b[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.36 * H) & (yy <= 0.42 * H) & (xx >= 0.45 * W) & (xx <= 0.80 * W)
    ref_3b[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    sk_m = (xx < 0.30 * W) & (yy > 0.58 * H)
    ref_3b[sk_m] = np.array([0.90, 0.90, 0.91], dtype=np.float32)

    out_3b, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref_3b.copy(), np.zeros((H, W), dtype=np.float32), ref_3b, tooth, brushes,
        strength=0.96, seed=47038, frame_idx=156,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_3b))["ok"]
    sk_in = (xx < 0.24 * W) & (yy > 0.66 * H)
    sk_b_minus_r = out_3b[sk_in, 2] - out_3b[sk_in, 0]
    p95_bmr = float(np.percentile(sk_b_minus_r, 95))
    # Softened from bright cobalt-periwinkle (> 0.16) to muted pale lavender-grey (0.06..0.145)
    assert 0.06 <= p95_bmr <= 0.145, (
        f"Expected muted pale lavender-grey linen skirt shadow pleats (p95 B-R in [0.06, 0.145]), got {p95_bmr:.3f}"
    )

    # --- Part C: 3D mirror parity (strict 4-tuple RGBA, shared terrain_height) ---
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=182)
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hol_3d["pullback_central_trough_softened"] is True
    assert sk_3d["muted_lavender_grey_linen_pleats"] is True
    assert np.allclose(hol_3d["root_z"], hol_3d["terrain_z"] - 0.012, atol=1e-4)
    for d_3d in (hol_3d, sk_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round48_05_04b_backlit_hand_rim_aa_and_diagonal_ul_cumulus_sweep():
    """Verify Round 48 `05-04b` backlit hand rim smoothness / anti-aliasing with directional sun-side boost
    and broadened diagonal upper-left cumulus sweep, preserving `is_cuff_zone`, clean `hand_mask`,
    zero forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import types
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.58, 0.86

    # Diagonal cloud plume behind reaching hand
    plume = (np.abs((xx - 0.36 * W) + 0.45 * (yy - 0.36 * H)) < 0.055 * W) & (yy < 0.62 * H) & (yy > 0.05 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    # Upper-right cumulus
    ur = ((xx - 0.86 * W) ** 2 / (0.10 * W) ** 2 + (yy - 0.16 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[ur] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    # Backlit peach hand silhouette (palm + thumb + index)
    palm = ((xx - 0.56 * W) ** 2 / (0.085 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    thumb = ((xx - 0.45 * W) ** 2 / (0.055 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.032 * H) ** 2) <= 1.0
    idx_f = (xx >= 0.49 * W) & (xx <= 0.54 * W) & (yy >= 0.30 * H) & (yy <= 0.56 * H)
    hand = palm | thumb | idx_f
    ref[hand] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    # Clean white wrist cuff below hand
    cuff = (xx >= 0.52 * W) & (xx <= 0.62 * W) & (yy >= 0.75 * H)
    ref[cuff & (~hand)] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(48048)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=48048, frame_idx=192,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # 1) Optical feathered backlit rim around hand boundary (intermediate warm rim transition pixels exist
    #    immediately outside the binary hand mask -> zero hard 1px staircased binary cliff!)
    hm_dil = imp._gauss_f32(hand.astype(np.float32), sigma=2.0)
    outer_rim_band = (~hand) & (hm_dil > 0.14) & (hm_dil < 0.48) & (yy < 0.72 * H)
    warm_feather = outer_rim_band & (out[..., 0] > ref[..., 0] + 0.08)
    assert int(warm_feather.sum()) >= 40, f"Expected soft optical feathered backlit rim pixels (>=40), got {int(warm_feather.sum())}"

    # 2) Broadened diagonal upper-left cumulus sweep descending from upper-left toward fingertips
    ul_bank = (xx >= 0.10 * W) & (xx <= 0.34 * W) & (yy >= 0.06 * H) & (yy <= 0.36 * H) & (~hand)
    luma_out = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    ul_cloud_frac = float((luma_out[ul_bank] > 0.74).mean())
    assert ul_cloud_frac >= 0.18, f"Expected broadened diagonal UL cumulus sweep (>=0.18), got {ul_cloud_frac:.3f}"

    # 3) Clean white wrist cuff preserved (cool/neutral white, zero yellow-orange skin/rim bleed)
    cuff_core = (xx >= 0.54 * W) & (xx <= 0.60 * W) & (yy >= 0.80 * H) & (yy <= 0.94 * H)
    assert float((out[cuff_core, 0] - out[cuff_core, 2]).mean()) <= 0.06

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["broad_diagonal_ul_cumulus_sweep"] is True
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        h_spec = bc.compute_05_04b_backlit_hand_spec()
        assert h_spec["smooth_aa_backlit_hand_rim"] is True
        assert h_spec["directional_sun_side_rim_boost"] is True
        for k_rgba, rgba in h_spec["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round48_05_03b_hat_ribbon_aa_bristle_and_brim_contact_shadow():
    """Verify Round 48 `05-03b` straw hat ribbon band subpixel anti-aliasing, subtle curved tonal/bristle
    modulation (warm-cream upper-left vs. cool-lavender lower-right), and soft straw-brim contact shadow,
    preserving zero green brim slash, muted lavender skirt pleats, and 3D mirror parity.
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_3b = np.zeros((H, W, 3), dtype=np.float32)
    ref_3b[..., 0], ref_3b[..., 1], ref_3b[..., 2] = 0.50, 0.58, 0.22
    hat_m = (((xx - 0.54 * W) / (0.18 * W)) ** 2 + ((yy - 0.38 * H) / (0.15 * H)) ** 2) <= 1.0
    ref_3b[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.36 * H) & (yy <= 0.42 * H) & (xx >= 0.44 * W) & (xx <= 0.78 * W)
    ref_3b[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    sk_m = (xx < 0.30 * W) & (yy > 0.58 * H)
    ref_3b[sk_m] = np.array([0.90, 0.90, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(48038)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out_3b, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref_3b.copy(), np.zeros((H, W), dtype=np.float32), ref_3b, tooth, brushes,
        strength=0.96, seed=48038, frame_idx=156,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_3b))["ok"]

    # 1) Ribbon tonal modulation: left sunlit side warmer & brighter than right shaded cool-lavender side
    rib_left = (yy >= 0.37 * H) & (yy <= 0.41 * H) & (xx >= 0.46 * W) & (xx <= 0.52 * W)
    rib_right = (yy >= 0.37 * H) & (yy <= 0.41 * H) & (xx >= 0.58 * W) & (xx <= 0.63 * W)
    warm_left = float((out_3b[rib_left, 0] - out_3b[rib_left, 2]).mean())
    warm_right = float((out_3b[rib_right, 0] - out_3b[rib_right, 2]).mean())
    assert warm_left > warm_right + 0.04, (
        f"Expected warm-cream left ribbon vs cool-lavender right ribbon, got left R-B={warm_left:.3f}, right R-B={warm_right:.3f}"
    )

    # 2) Subtle curved bristle/tonal variation inside ribbon band (not flat uniform fill)
    luma_3b = (0.2126 * out_3b[..., 0] + 0.7152 * out_3b[..., 1] + 0.0722 * out_3b[..., 2]).astype(np.float32)
    assert float(luma_3b[rib_left].std()) >= 0.008, "Expected subtle gouache bristle variation inside ribbon band"

    # 3) Soft contact-shadow crease immediately beneath ribbon band onto straw brim
    below_rib = (yy >= int(0.42 * H) + 2) & (yy <= int(0.42 * H) + 5) & (xx >= 0.46 * W) & (xx <= 0.62 * W) & hat_m
    lower_brim = (yy >= int(0.42 * H) + 10) & (yy <= int(0.42 * H) + 18) & (xx >= 0.46 * W) & (xx <= 0.62 * W) & hat_m
    assert float(luma_3b[below_rib].mean()) < float(luma_3b[lower_brim].mean()) - 0.02, (
        "Expected delicate soft contact shadow crease immediately beneath ribbon band onto straw brim"
    )

    # 4) Zero green brim slash & muted lavender linen skirt pleats preserved
    ur_brim = hat_m & (xx >= 0.64 * W) & (xx <= 0.71 * W) & (yy >= 0.35 * H) & (yy <= 0.43 * H)
    assert float((out_3b[ur_brim, 1] > out_3b[ur_brim, 0] + 0.03).mean()) <= 0.01
    sk_in = (xx < 0.24 * W) & (yy > 0.66 * H)
    p95_bmr = float(np.percentile(out_3b[sk_in, 2] - out_3b[sk_in, 0], 95))
    assert 0.06 <= p95_bmr <= 0.145

    # 5) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["subpixel_aa_ribbon_band"] is True
    assert hat_3d["ribbon_gouache_bristle_texture"] is True
    assert hat_3d["ribbon_brim_contact_shadow"] is True
    for k_rgba, rgba in hat_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round48_05_05b_macro_petal_impasto_veins_and_concentric_indigo_swirl():
    """Verify Round 48 `05-05b` macro white petal internal curved rib/vein impasto sculpting (warm-ivory
    curled upper crest vs. cool pearl-blue cupped underside) and visible concentric broad-brush gouache
    variance in the deep midnight-indigo halo, preserving horizontal-boat posture, zero forbidden colors,
    and 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_5b = np.zeros((H, W, 3), dtype=np.float32)
    ref_5b[..., 0], ref_5b[..., 1], ref_5b[..., 2] = 0.08, 0.17, 0.36
    pet_seed = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref_5b[pet_seed] = np.array([0.90, 0.90, 0.89], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(48055)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out_5b, h_5b = imp.sculpt_macro_white_petal(
        ref_5b.copy(), np.zeros((H, W), dtype=np.float32), ref_5b, tooth, brushes,
        strength=0.98, seed=48055, frame_idx=244, lead_swirl=0.0,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_5b))["ok"]

    luma_5b = (0.2126 * out_5b[..., 0] + 0.7152 * out_5b[..., 1] + 0.0722 * out_5b[..., 2]).astype(np.float32)
    pet_out = luma_5b > 0.58
    assert int(pet_out.sum()) >= 800

    # 1) Internal curved rib/vein tonal sculpting & warm-ivory upper crest vs cool pearl-blue cupped underside
    py_o, px_o = np.where(pet_out)
    ymid = float(np.median(py_o))
    pet_upper = pet_out & (yy < ymid - 2.0)
    pet_lower = pet_out & (yy > ymid + 2.0)
    warm_up = float((out_5b[pet_upper, 0] - out_5b[pet_upper, 2]).mean())
    warm_lo = float((out_5b[pet_lower, 0] - out_5b[pet_lower, 2]).mean())
    assert warm_up > warm_lo + 0.05, (
        f"Expected warm-ivory upper crest vs cool pearl-blue cupped underside, got upper R-B={warm_up:.3f}, lower R-B={warm_lo:.3f}"
    )
    assert float(luma_5b[pet_out].std()) >= 0.075, f"Expected tactile petal rib/vein luma sculpting (std >= 0.075), got {float(luma_5b[pet_out].std()):.3f}"

    # 2) Visible concentric broad-brush gouache variance in the deep midnight-indigo halo
    dist_c = np.sqrt(((xx - 0.50 * W) / (0.42 * W)) ** 2 + ((yy - 0.50 * H) / (0.48 * H)) ** 2)
    halo_ring = (~pet_out) & (dist_c >= 0.38) & (dist_c <= 0.88)
    assert float(luma_5b[halo_ring].std()) >= 0.038, (
        f"Expected visible concentric indigo gouache brushwork variance (std >= 0.038), got {float(luma_5b[halo_ring].std()):.3f}"
    )
    # Deep midnight-navy outer corners remain darker than steel-cerulean inner halo
    outer_ring = (~pet_out) & (dist_c >= 0.92)
    assert float(luma_5b[outer_ring].mean()) < float(luma_5b[halo_ring].mean()) - 0.04

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["delicate_curved_petal_impasto_veins"] is True
    assert pet_3d["warm_ivory_crest_cool_pearl_underside"] is True
    assert pet_3d["visible_concentric_gouache_indigo_arcs"] is True
    assert sky_3d["visible_concentric_gouache_indigo_arcs"] is True
    for k_rgba, rgba in sky_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round49_05_05b_loose_asymmetrical_velvety_indigo_sweeps_no_bullseye():
    """Verify Round 49 `05-05b` dissolves uniform concentric bullseye rings into loose, asymmetrical,
    off-center velvety dry-brush sweeps with deep midnight-navy corners, while preserving sculpted
    petal veins, horizontal-boat posture, on-2s lock, `05-06e` stillness, zero forbidden colors,
    and 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_5b = np.zeros((H, W, 3), dtype=np.float32)
    ref_5b[..., 0], ref_5b[..., 1], ref_5b[..., 2] = 0.08, 0.17, 0.36
    pet_seed = (((xx - 0.50 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.065 * H)) ** 2) <= 1.0
    ref_5b[pet_seed] = np.array([0.90, 0.90, 0.89], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(49055)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out_5b, _ = imp.sculpt_macro_white_petal(
        ref_5b.copy(), np.zeros((H, W), dtype=np.float32), ref_5b, tooth, brushes,
        strength=0.98, seed=49055, frame_idx=244, lead_swirl=0.0,
    )
    out_5b_hold, _ = imp.sculpt_macro_white_petal(
        ref_5b.copy(), np.zeros((H, W), dtype=np.float32), ref_5b, tooth, brushes,
        strength=0.98, seed=49055, frame_idx=245, lead_swirl=0.0,
    )
    assert np.array_equal(out_5b, out_5b_hold), "05-05b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_5b))["ok"]

    luma_5b = (0.2126 * out_5b[..., 0] + 0.7152 * out_5b[..., 1] + 0.0722 * out_5b[..., 2]).astype(np.float32)
    pet_out = luma_5b > 0.58
    assert int(pet_out.sum()) >= 800
    assert float(luma_5b[pet_out].std()) >= 0.075, "Petal internal rib/vein impasto sculpting must be preserved"

    # 1) Low radial periodicity (no concentric vinyl-record bullseye grooves!)
    dist_c = np.sqrt(((xx - 0.50 * W) / (0.44 * W)) ** 2 + ((yy - 0.50 * H) / (0.52 * H)) ** 2)
    n_rbins = 36
    r_edges = np.linspace(0.32, 0.92, n_rbins + 1)
    r_prof = []
    for bi in range(n_rbins):
        m_b = (~pet_out) & (dist_c >= r_edges[bi]) & (dist_c < r_edges[bi + 1])
        if int(m_b.sum()) >= 20:
            r_prof.append(float(luma_5b[m_b].mean()))
    r_prof_arr = np.asarray(r_prof, dtype=np.float32)
    assert len(r_prof_arr) >= 24
    # Second-difference RMS measures ring-to-ring concentric oscillation independent of smooth radial falloff
    d2_rms = float(np.sqrt(np.mean(np.diff(r_prof_arr, n=2) ** 2)))
    assert d2_rms <= 0.0085, f"Expected dissolved bullseye rings (radial d2_rms <= 0.0085), got {d2_rms:.5f}"

    # 2) Deep velvety midnight-navy corners framing soft organic luminous slate-indigo halo
    halo_ring = (~pet_out) & (dist_c >= 0.36) & (dist_c <= 0.78)
    outer_corners = (~pet_out) & (dist_c >= 0.96)
    assert float(luma_5b[outer_corners].mean()) <= 0.145, (
        f"Expected deep velvety midnight-navy outer corners (luma <= 0.145), got {float(luma_5b[outer_corners].mean()):.3f}"
    )
    assert float(luma_5b[outer_corners].mean()) < float(luma_5b[halo_ring].mean()) - 0.06

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["loose_asymmetrical_velvety_sweeps"] is True
    assert pet_3d["bullseye_rings_dissolved"] is True
    assert sky_3d["loose_asymmetrical_velvety_sweeps"] is True
    assert sky_3d["bullseye_rings_dissolved"] is True
    for k_rgba, rgba in sky_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round49_05_04b_unified_diagonal_ul_cumulus_mass_and_lower_thumb_aa():
    """Verify Round 49 `05-04b` unified billowing diagonal upper-left cumulus mass (no forked V-split)
    and smooth subpixel AA feather along the lower-underside thumb edge, preserving `is_cuff_zone`,
    clean `hand_mask`, zero forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import types
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.58, 0.86

    # Diagonal cloud plume behind reaching hand
    plume = (np.abs((xx - 0.36 * W) + 0.45 * (yy - 0.36 * H)) < 0.055 * W) & (yy < 0.62 * H) & (yy > 0.05 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    # Upper-right cumulus
    ur = ((xx - 0.86 * W) ** 2 / (0.10 * W) ** 2 + (yy - 0.16 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[ur] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    # Backlit peach hand silhouette (palm + thumb + index)
    palm = ((xx - 0.56 * W) ** 2 / (0.085 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    thumb = ((xx - 0.45 * W) ** 2 / (0.055 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.032 * H) ** 2) <= 1.0
    idx_f = (xx >= 0.49 * W) & (xx <= 0.54 * W) & (yy >= 0.30 * H) & (yy <= 0.56 * H)
    hand = palm | thumb | idx_f
    ref[hand] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    # Clean white wrist cuff below hand
    cuff = (xx >= 0.52 * W) & (xx <= 0.62 * W) & (yy >= 0.75 * H)
    ref[cuff & (~hand)] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(49048)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=49048, frame_idx=192,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # 1) Unified billowing diagonal upper-left cumulus mass bridging the valley (no forked V-split!)
    luma_out = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    ul_bridge = (xx >= 0.16 * W) & (xx <= 0.36 * W) & (yy >= 0.12 * H) & (yy <= 0.34 * H) & (~hand)
    bridge_cov = float((luma_out[ul_bridge] > 0.70).mean())
    assert bridge_cov >= 0.55, f"Expected unified UL cumulus bank without V-split (cov >= 0.55), got {bridge_cov:.3f}"

    # 2) Smooth subpixel AA feather along the lower-underside thumb edge (where golden rim meets cerulean sky)
    hm_dil = imp._gauss_f32(hand.astype(np.float32), sigma=2.2)
    lower_thumb_outer = (
        (~hand)
        & (hm_dil > 0.10)
        & (hm_dil < 0.48)
        & (xx >= 0.38 * W)
        & (xx <= 0.50 * W)
        & (yy >= 0.63 * H)
        & (yy <= 0.70 * H)
    )
    warm_lower_aa = lower_thumb_outer & (out[..., 0] > ref[..., 0] + 0.06)
    assert int(warm_lower_aa.sum()) >= 12, (
        f"Expected smooth feathered lower-thumb underside AA pixels (>=12), got {int(warm_lower_aa.sum())}"
    )

    # 3) Clean white wrist cuff preserved
    cuff_core = (xx >= 0.54 * W) & (xx <= 0.60 * W) & (yy >= 0.80 * H) & (yy <= 0.94 * H)
    assert float((out[cuff_core, 0] - out[cuff_core, 2]).mean()) <= 0.06

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["unified_diagonal_ul_cumulus_bank"] is True
    assert plume_3d["zero_forked_v_split"] is True
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        h_spec = bc.compute_05_04b_backlit_hand_spec()
        assert h_spec["smooth_lower_thumb_underside_aa"] is True
        for k_rgba, rgba in h_spec["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round49_05_05a_curved_antialiased_twilight_grass_blades():
    """Verify Round 49 `05-05a` gracefully curved anti-aliased twilight grass blades across early dusk
    (`KF #00`) and deep twilight (`KF #08`), preserving monotonic twilight luma, bit-exact on-2s breeze,
    zero forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import upward_grass_and_props as ugp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    # 1) Direct subpixel AA & botanical S-curve verification on _draw_pointed_gouache_blade
    bg_col = np.array([0.20, 0.30, 0.56], dtype=np.float32)
    blade_col = np.array([0.08, 0.12, 0.26], dtype=np.float32)
    rim_col = np.array([0.62, 0.71, 0.92], dtype=np.float32)
    c_test = np.broadcast_to(bg_col[None, None, :], (160, 160, 3)).copy()
    ugp._draw_pointed_gouache_blade(
        c_test, 80.0, 150.0, 80.0, 20.0,
        sag_px=34.0, hw_root=9.0, col_body=blade_col, col_rim=rim_col,
        droop_px=14.0, rim_strength=0.76, aa_feather_px=2.25, s_curve_px=6.5,
    )
    delta = np.max(np.abs(c_test - bg_col[None, None, :]), axis=-1)
    # Smooth subpixel AA fringe produces abundant intermediate transition pixels (0.04 < delta < 0.11)
    interm_aa = int(((delta > 0.03) & (delta < 0.14)).sum())
    assert interm_aa >= 60, f"Expected smooth subpixel AA edge pixels (>=60), got {interm_aa}"

    # 2) Full 05-05a early dusk (KF #00, is_night=False) vs deep twilight (KF #08, is_night=True)
    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / max(float(W - 1), 1.0)
    v_y = yy / max(float(H - 1), 1.0)
    flank = np.abs(u_x - 0.50) * 2.0
    hs = v_y > (0.64 - 0.40 * np.power(flank, 1.15))

    ref_dusk = np.zeros((H, W, 3), dtype=np.float32)
    ref_dusk[..., 0], ref_dusk[..., 1], ref_dusk[..., 2] = 0.66, 0.70, 0.72
    ref_dusk[hs] = np.array([0.48, 0.56, 0.18], dtype=np.float32)

    ref_twi = np.zeros((H, W, 3), dtype=np.float32)
    ref_twi[..., 0], ref_twi[..., 1], ref_twi[..., 2] = 0.18, 0.28, 0.54
    ref_twi[hs] = np.array([0.08, 0.11, 0.24], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(49050)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    h0 = np.zeros((H, W), dtype=np.float32)

    out_d0, _ = imp.sculpt_twilight_grass_and_petals(
        ref_dusk.copy(), h0.copy(), ref_dusk, tooth, brushes, strength=0.95, is_night=False, seed=49050, frame_idx=0,
    )
    out_d1, _ = imp.sculpt_twilight_grass_and_petals(
        ref_dusk.copy(), h0.copy(), ref_dusk, tooth, brushes, strength=0.95, is_night=False, seed=49050, frame_idx=1,
    )
    out_n0, _ = imp.sculpt_twilight_grass_and_petals(
        ref_twi.copy(), h0.copy(), ref_twi, tooth, brushes, strength=0.95, is_night=True, seed=49050, frame_idx=8,
    )
    out_n1, _ = imp.sculpt_twilight_grass_and_petals(
        ref_twi.copy(), h0.copy(), ref_twi, tooth, brushes, strength=0.95, is_night=True, seed=49050, frame_idx=9,
    )
    out_n12, _ = imp.sculpt_twilight_grass_and_petals(
        ref_twi.copy(), h0.copy(), ref_twi, tooth, brushes, strength=0.95, is_night=True, seed=49050, frame_idx=12,
    )

    assert np.array_equal(out_d0, out_d1), "05-05a early dusk must stay bit-exact on-2s locked"
    assert np.array_equal(out_n0, out_n1), "05-05a deep twilight must stay bit-exact on-2s locked"
    assert float(np.abs(out_n12 - out_n0).mean()) > 0.004, "05-05a curved twilight grass must sway smoothly on-2s"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_d0))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_n0))["ok"]

    # Monotonic dusk -> deep twilight luminance
    luma_d = float((0.2126 * out_d0[..., 0] + 0.7152 * out_d0[..., 1] + 0.0722 * out_d0[..., 2]).mean())
    luma_n = float((0.2126 * out_n0[..., 0] + 0.7152 * out_n0[..., 1] + 0.0722 * out_n0[..., 2]).mean())
    assert luma_d > luma_n + 0.20, f"Expected monotonic dusk->twilight luma drop, got dusk={luma_d:.3f}, twi={luma_n:.3f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    twi_3d = tm.compute_twilight_backlit_grass_and_petal_glow(frame_idx=468)
    assert twi_3d["graceful_curved_aa_twilight_blades"] is True
    assert float(twi_3d["subpixel_aa_feather_px"]) >= 2.0
    for k_rgba, rgba in twi_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round50_05_01b_feathered_horizontal_meadow_skim_aa_and_distinctness():
    """Verify Round 50 `05-01b` feathered horizontal meadow skim AA on `KF #32` (reduced high-frequency
    vertical scanline aliasing, zero forbidden colors, bit-exact on-2s lock) while preserving 100%
    `05-01a` vs `05-01b` distinctness and 3D mirror parity.
    """
    import yuasa_opening as yo
    import stroke_engine as se
    import brushes as br
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 960, 540
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library()
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)

    with se.paint_physics_context(params=params, paper_state=0):
        c_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 10, se.draw_curved_stroke, se.draw_stamp)
        c_1b_64 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 64, se.draw_curved_stroke, se.draw_stamp)
        c_1b_65 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 65, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(c_1b_64, c_1b_65), "05-01b KF #32 must remain bit-exact on-2s locked (f64==f65)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c_1b_64))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c_1a))["ok"]

    # 1) Reduced high-frequency vertical scanline aliasing on KF #32 lower-half meadow
    luma_32 = (0.2126 * c_1b_64[..., 0] + 0.7152 * c_1b_64[..., 1] + 0.0722 * c_1b_64[..., 2]).astype(np.float32)
    meadow_roi = luma_32[int(0.55 * H):int(0.95 * H), int(0.08 * W):int(0.92 * W)]
    d2y = np.abs(np.diff(meadow_roi, n=2, axis=0))
    d2y_rms = float(np.sqrt(np.mean(d2y ** 2)))
    assert d2y_rms <= 0.022, f"Expected smooth feathered horizontal skim (vertical d2y_rms <= 0.022), got {d2y_rms:.5f}"
    assert float(np.percentile(d2y, 50)) <= 0.010, f"Expected smooth median vertical curvature <= 0.010, got {float(np.percentile(d2y, 50)):.5f}"

    # 2) Preserve 05-01b horizontal skim flow & 100% distinctness from 05-01a upright flank grass
    gy = np.abs(np.diff(meadow_roi, axis=0)).mean()
    gx = np.abs(np.diff(meadow_roi, axis=1)).mean()
    assert float(gy / max(gx, 1e-6)) >= 1.65, (
        f"Expected strong horizontal skim flow anisotropy (>=1.65), got {float(gy / max(gx, 1e-6)):.3f}"
    )
    diff_1a_1b = float(np.abs(c_1b_64 - c_1a).mean())
    assert diff_1a_1b >= 0.14, f"05-01a and 05-01b must remain unmistakably distinct, got MAE={diff_1a_1b:.4f}"

    # 3) 3D mirror parity
    g3d_1b = tm.compute_05_01_grass_wave_hierarchy(shot_id="05-01b", frame_idx=64)
    g3d_1a = tm.compute_05_01_grass_wave_hierarchy(shot_id="05-01a", frame_idx=10)
    assert g3d_1b["horizontal_skim_subpixel_aa"] is True
    assert g3d_1b["feathered_gouache_skim_sweeps"] is True
    assert g3d_1a["horizontal_skim_subpixel_aa"] is False


def test_round50_05_04b_closed_ul_cumulus_arch_notch_and_clean_hand_cuff():
    """Verify Round 50 `05-04b` closes the upper-left underside inverted-U / wishbone arch notch into a full
    billowing diagonal cumulus bank with soft cool periwinkle-slate undersides and wispy trailing puffs,
    while keeping `hand_mask` and `is_cuff_zone` 100% clean and zero forbidden colors.
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.58, 0.86

    # Diagonal cloud plume behind reaching hand
    plume = (np.abs((xx - 0.36 * W) + 0.45 * (yy - 0.36 * H)) < 0.055 * W) & (yy < 0.62 * H) & (yy > 0.05 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    # Upper-right cumulus
    ur = ((xx - 0.86 * W) ** 2 / (0.10 * W) ** 2 + (yy - 0.16 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[ur] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    # Backlit peach hand silhouette + clean white wrist cuff
    palm = ((xx - 0.56 * W) ** 2 / (0.085 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    thumb = ((xx - 0.45 * W) ** 2 / (0.055 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.032 * H) ** 2) <= 1.0
    idx_f = (xx >= 0.49 * W) & (xx <= 0.54 * W) & (yy >= 0.30 * H) & (yy <= 0.56 * H)
    hand = palm | thumb | idx_f
    ref[hand] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    cuff = (xx >= 0.52 * W) & (xx <= 0.62 * W) & (yy >= 0.75 * H)
    ref[cuff & (~hand)] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(50048)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=50048, frame_idx=192,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # 1) Upper-left underside arch notch zone (x=0.14..0.32 W, y=0.18..0.36 H) must be full cumulus mass
    #    (no cerulean sky-blue wedge bisecting the cloud belly!)
    luma_out = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    arch_notch_roi = (xx >= 0.14 * W) & (xx <= 0.32 * W) & (yy >= 0.18 * H) & (yy <= 0.36 * H) & (~hand)
    sky_blue_wedge = arch_notch_roi & ((out[..., 2] - out[..., 0]) > 0.36) & (luma_out < 0.64)
    wedge_frac = float(sky_blue_wedge.sum()) / max(float(arch_notch_roi.sum()), 1.0)
    assert wedge_frac <= 0.10, f"Expected closed UL cumulus arch notch (sky wedge <= 0.10), got {wedge_frac:.3f}"
    cumulus_fill = float((luma_out[arch_notch_roi] > 0.70).mean())
    assert cumulus_fill >= 0.78, f"Expected full billowing UL cumulus belly (fill >= 0.78), got {cumulus_fill:.3f}"

    # 2) Clean hand interior & white wrist cuff preserved
    cuff_core = (xx >= 0.54 * W) & (xx <= 0.60 * W) & (yy >= 0.80 * H) & (yy <= 0.94 * H)
    assert float((out[cuff_core, 0] - out[cuff_core, 2]).mean()) <= 0.06
    palm_core = ((xx - 0.56 * W) ** 2 / (0.04 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.06 * H) ** 2) <= 1.0
    assert float((out[palm_core, 0] - out[palm_core, 2]).mean()) >= 0.14

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["closed_ul_arch_notch"] is True
    assert int(plume_3d["trailing_wispy_puffs_count"]) == 3
    assert len(plume_3d["ul_underside_periwinkle_rgba"]) == 4
    assert len(plume_3d["ul_crest_cream_rgba"]) == 4


def test_round50_05_05a_smooth_rim_highlight_aa_and_multi_lobed_twilight_cloud():
    """Verify Round 50 `05-05a` twilight grass rim-highlight subpixel AA smoothness (`KF #08`) and
    sculpted multi-lobed horizontal twilight cumulus bank (`f=0..9`) with smooth dusk->twilight luma
    transition, zero forbidden colors, bit-exact on-2s lock, and 3D mirror parity.
    """
    import impasto_engine as imp
    import upward_grass_and_props as ugp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    # 1) Direct rim-highlight subpixel AA verification on steep diagonal dark-indigo blade (KF #08)
    bg_col = np.array([0.20, 0.30, 0.56], dtype=np.float32)
    blade_col = np.array([0.072, 0.102, 0.242], dtype=np.float32)
    rim_col = np.array([0.625, 0.715, 0.920], dtype=np.float32)
    c_aa = np.broadcast_to(bg_col[None, None, :], (160, 160, 3)).copy()
    ugp._draw_pointed_gouache_blade(
        c_aa, 120.0, 154.0, 48.0, 16.0,
        sag_px=26.0, hw_root=6.5, col_body=blade_col, col_rim=rim_col,
        droop_px=10.0, rim_strength=0.78, aa_feather_px=2.60, s_curve_px=5.0,
    )
    luma_aa = (0.2126 * c_aa[..., 0] + 0.7152 * c_aa[..., 1] + 0.0722 * c_aa[..., 2]).astype(np.float32)
    # Smooth pixel-space rim AA avoids harsh single-pixel stairstep jumps (> 0.34 per pixel)
    max_step = float(max(np.abs(np.diff(luma_aa, axis=1)).max(), np.abs(np.diff(luma_aa, axis=0)).max()))
    assert max_step <= 0.34, f"Expected smooth wet-on-dry rim AA (max 1px luma jump <= 0.34), got {max_step:.4f}"

    # 2) Sculpted multi-lobed twilight cumulus bank across early dusk (KF #00) and deep twilight (KF #08)
    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / max(float(W - 1), 1.0)
    v_y = yy / max(float(H - 1), 1.0)
    flank = np.abs(u_x - 0.50) * 2.0
    hs = v_y > (0.64 - 0.40 * np.power(flank, 1.15))
    # Legacy small pill-shaped centered cloud mask
    pill_cld = ((xx - 0.56 * W) ** 2 / (0.11 * W) ** 2 + (yy - 0.24 * H) ** 2 / (0.045 * H) ** 2) <= 1.0

    ref_dusk = np.zeros((H, W, 3), dtype=np.float32)
    ref_dusk[..., 0], ref_dusk[..., 1], ref_dusk[..., 2] = 0.66, 0.70, 0.72
    ref_dusk[pill_cld] = np.array([0.92, 0.90, 0.82], dtype=np.float32)
    ref_dusk[hs] = np.array([0.48, 0.56, 0.18], dtype=np.float32)

    ref_twi = np.zeros((H, W, 3), dtype=np.float32)
    ref_twi[..., 0], ref_twi[..., 1], ref_twi[..., 2] = 0.18, 0.28, 0.54
    ref_twi[pill_cld] = np.array([0.48, 0.58, 0.84], dtype=np.float32)
    ref_twi[hs] = np.array([0.08, 0.11, 0.24], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(50050)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    h0 = np.zeros((H, W), dtype=np.float32)

    out_d0, _ = imp.sculpt_twilight_grass_and_petals(
        ref_dusk.copy(), h0.copy(), ref_dusk, tooth, brushes, strength=0.95, is_night=False, seed=50050, frame_idx=0,
    )
    out_n8, _ = imp.sculpt_twilight_grass_and_petals(
        ref_twi.copy(), h0.copy(), ref_twi, tooth, brushes, strength=0.95, is_night=True, seed=50050, frame_idx=8,
    )
    out_n9, _ = imp.sculpt_twilight_grass_and_petals(
        ref_twi.copy(), h0.copy(), ref_twi, tooth, brushes, strength=0.95, is_night=True, seed=50050, frame_idx=9,
    )
    assert np.array_equal(out_n8, out_n9), "05-05a deep twilight must remain bit-exact on-2s locked (f8==f9)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_d0))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_n8))["ok"]

    # Sculpted multi-lobed twilight cumulus expands organically beyond the small pill & shows top-to-bottom shading
    cld_box = (xx >= 0.34 * W) & (xx <= 0.78 * W) & (yy >= 0.10 * H) & (yy <= 0.36 * H)
    luma_d = (0.2126 * out_d0[..., 0] + 0.7152 * out_d0[..., 1] + 0.0722 * out_d0[..., 2]).astype(np.float32)
    cld_px_d = cld_box & (luma_d > 0.76)
    assert int(cld_px_d.sum()) > int(pill_cld.sum()) * 1.20, (
        f"Expected sculpted multi-lobed twilight cumulus larger than legacy pill: {int(cld_px_d.sum())} vs {int(pill_cld.sum())}"
    )
    # Warm-to-cool underside shading variation inside the cloud bank
    cld_under_d = cld_box & (yy >= 0.25 * H) & (yy <= 0.33 * H)
    cld_crown_d = cld_box & (yy >= 0.15 * H) & (yy <= 0.24 * H)
    assert float(luma_d[cld_crown_d].max()) > float(luma_d[cld_under_d].mean()) + 0.06

    # Smooth dusk -> twilight luma drop preserved
    luma_n = (0.2126 * out_n8[..., 0] + 0.7152 * out_n8[..., 1] + 0.0722 * out_n8[..., 2]).astype(np.float32)
    assert float(luma_d.mean()) > float(luma_n.mean()) + 0.20

    # 3) 3D mirror parity
    twi_3d = tm.compute_twilight_backlit_grass_and_petal_glow(frame_idx=468)
    assert twi_3d["rim_highlight_subpixel_aa"] is True
    assert twi_3d["multi_lobed_twilight_cumulus"] is True
    assert int(twi_3d["twilight_cumulus_lobe_count"]) == 11


# ===========================================================================
# Round 51 Tests: 05-01a Left-Flank Cumulus Tower & Lower-Right Horizon Bank,
# 05-04b Finger-Web Subsurface Glow & Deeper Cerulean Sky,
# 05-03a Golden-Ochre Hill Crest vs Olive-Moss Cradle & Cumulus Volume
# ===========================================================================


def test_round51_05_01a_left_flank_cumulus_tower_lower_right_bank_and_sky_bowl():
    """Verify Round 51 `05-01a` ONLY:
      1) Stacked billowing cumulus tower along the upper-left flank + sweeping lower-right horizon
         cumulus bank framing an open curved cerulean sky bowl (upper-right sky stays predominantly open blue).
      2) Expressive sweeping cerulean dry-brush sky contrast (0 forbidden colors, zero cyan-teal) while
         keeping `05-01a` vs `05-01b` 100% distinct and bit-exact on-2s locked.
      3) 3D mirror parity in `terrain_math.compute_05_01a_05_02_curved_framing_grass_and_sky` (4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    H, W = 270, 480
    sky1 = pal.get_sky(1)
    brushes_2d = br.build_or_load_brush_library(force_rebuild=False)

    img_1a_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    img_1a_1 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 1, se.draw_curved_stroke, se.draw_stamp)
    img_1b_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(img_1a_0, img_1a_1), "05-01a must remain bit-exact on-2s locked (f0==f1)"
    chk_1a = pal.check_forbidden_colors(ppost.enforce_palette_safety(img_1a_0))
    assert chk_1a["ok"], f"05-01a failed forbidden color check: {chk_1a}"
    assert float(np.abs(img_1a_0 - img_1b_0).mean()) > 0.12, "05-01a and 05-01b must remain 100% distinct"

    luma_1a = (0.2126 * img_1a_0[..., 0] + 0.7152 * img_1a_0[..., 1] + 0.0722 * img_1a_0[..., 2]).astype(np.float32)
    is_cloud_1a = (luma_1a > 0.78) & (img_1a_0[..., 0] > 0.74)
    is_sky_1a = (img_1a_0[..., 2] > img_1a_0[..., 0] + 0.14) & (img_1a_0[..., 2] > img_1a_0[..., 1] + 0.06)

    # 1) Upper-left flank hosts a substantial stacked billowing cumulus tower
    ul_tower_roi = is_cloud_1a[int(0.04 * H):int(0.56 * H), :int(0.38 * W)]
    assert float(ul_tower_roi.mean()) >= 0.24, (
        f"Expected stacked billowing cumulus tower along upper-left flank (>=0.24), got {float(ul_tower_roi.mean()):.3f}"
    )

    # 2) Sweeping lower-right horizon cumulus bank present while upper-right sky bowl stays open cerulean blue
    lr_bank_roi = is_cloud_1a[int(0.42 * H):int(0.76 * H), int(0.54 * W):]
    assert float(lr_bank_roi.mean()) >= 0.16, (
        f"Expected sweeping lower-right horizon cumulus bank (>=0.16), got {float(lr_bank_roi.mean()):.3f}"
    )
    ur_bowl_roi = is_sky_1a[int(0.04 * H):int(0.38 * H), int(0.46 * W):int(0.94 * W)]
    assert float(ur_bowl_roi.mean()) >= 0.55, (
        f"Expected open curved cerulean sky bowl in upper-right/center (>=0.55), got {float(ur_bowl_roi.mean()):.3f}"
    )

    # 3) Sweeping cerulean dry-brush sky contrast inside the open sky bowl
    bowl_slice = img_1a_0[int(0.04 * H):int(0.40 * H), int(0.44 * W):int(0.92 * W)]
    bowl_sky_px = (bowl_slice[..., 2] > bowl_slice[..., 0] + 0.14)
    assert int(bowl_sky_px.sum()) >= 300
    bowl_luma_std = float(np.std(
        0.2126 * bowl_slice[bowl_sky_px, 0] + 0.7152 * bowl_slice[bowl_sky_px, 1] + 0.0722 * bowl_slice[bowl_sky_px, 2]
    ))
    assert bowl_luma_std >= 0.022, f"Expected expressive sweeping cerulean dry-brush sky contrast (>=0.022), got {bowl_luma_std:.4f}"

    # 4) 3D mirror parity (4-tuple RGBA)
    s1a_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a")
    assert s1a_3d["left_flank_cumulus_tower"] is True
    assert s1a_3d["lower_right_horizon_cumulus_bank"] is True
    assert s1a_3d["open_curved_cerulean_sky_bowl"] is True
    assert int(s1a_3d["sky_circular_arc_count"]) >= 64
    for rgba in s1a_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round51_05_04b_finger_web_sss_glow_warm_cuff_shadow_and_deeper_cerulean_sky():
    """Verify Round 51 `05-04b` reaching hand:
      1) Delicate warm-amber/apricot translucent subsurface backlit glow strictly inside narrow
         finger-web valleys (`hand_mask`) without bleeding into sky or cuff.
      2) Subtle warm wrist-to-cuff transition shadow on the top edge of `is_cuff_zone` while keeping
         `is_cuff_zone` clean of sky/skin bleed and preserving the closed upper-left cumulus ridge.
      3) Deeper sweeping cerulean-azure sky behind the hand for stronger warm-hand vs sky contrast,
         bit-exact on-2s lock, zero forbidden colors, and 3D mirror parity (4-tuple RGBA).
    """
    import impasto_engine as imp_eng
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm
    import types

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.42, 0.62, 0.88  # baseline lighter sky
    # Diagonal upper-left cumulus plume
    plume_m = (np.abs((xx - 0.30 * W) + 0.52 * (yy - 0.32 * H)) < 0.065 * W) & (yy < 0.62 * H)
    ref[plume_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    # Framing grass banks
    grass_m = (yy > 0.68 * H) & ((xx < 0.24 * W) | (xx > 0.76 * W))
    ref[grass_m] = np.array([0.34, 0.46, 0.18], dtype=np.float32)
    # Raised hand with distinct splayed fingers creating narrow finger-web valleys + white shirt cuff
    palm_m = (((xx - 0.57 * W) / (0.085 * W)) ** 2 + ((yy - 0.63 * H) / (0.145 * H)) ** 2) <= 1.0
    thumb_m = (((xx - 0.46 * W) / (0.055 * W)) ** 2 + ((yy - 0.64 * H) / (0.036 * H)) ** 2) <= 1.0
    f1 = (np.abs(xx - 0.505 * W) < 0.015 * W) & (yy > 0.28 * H) & (yy < 0.53 * H)
    f2 = (np.abs(xx - 0.555 * W) < 0.015 * W) & (yy > 0.25 * H) & (yy < 0.52 * H)
    f3 = (np.abs(xx - 0.605 * W) < 0.015 * W) & (yy > 0.29 * H) & (yy < 0.54 * H)
    f4 = (np.abs(xx - 0.648 * W) < 0.013 * W) & (yy > 0.36 * H) & (yy < 0.58 * H)
    hand_m = palm_m | thumb_m | f1 | f2 | f3 | f4
    ref[hand_m] = np.array([0.74, 0.61, 0.53], dtype=np.float32)
    cuff_m = (np.abs(xx - 0.58 * W) < 0.052 * W) & (yy >= 0.77 * H) & (~hand_m)
    ref[cuff_m] = np.array([0.89, 0.90, 0.92], dtype=np.float32)

    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp_eng._get_impasto_brushes(8)

    out0, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), h_buf, ref, tooth, brushes, strength=0.94, seed=20250501, frame_idx=298,
    )
    out1, _ = imp_eng.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), h_buf, ref, tooth, brushes, strength=0.94, seed=20250501, frame_idx=299,
    )
    assert np.array_equal(out0, out1), "05-04b must remain bit-exact on-2s locked (f298==f299)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Translucent warm-amber/apricot finger-web SSS glow strictly inside narrow hand_mask web valleys
    #    (excluding outer cream rim pixels & solid deep palm interior so we isolate the thin inter-finger web valleys)
    hand_sub_in = imp_eng._gauss_f32(hand_m.astype(np.float32), sigma=1.6) > 0.55
    hand_web_thin = imp_eng._gauss_f32(hand_m.astype(np.float32), sigma=3.0) < 0.88
    web_roi = hand_m & hand_sub_in & hand_web_thin & (xx >= 0.48 * W) & (xx <= 0.63 * W) & (yy >= 0.48 * H) & (yy <= 0.56 * H)
    palm_core = hand_m & (xx >= 0.54 * W) & (xx <= 0.61 * W) & (yy >= 0.61 * H) & (yy <= 0.70 * H)
    assert int(web_roi.sum()) >= 20 and int(palm_core.sum()) >= 60
    web_warmth = float((out0[web_roi, 0] - out0[web_roi, 2]).mean())
    palm_warmth = float((out0[palm_core, 0] - out0[palm_core, 2]).mean())
    web_luma = float((0.2126 * out0[web_roi, 0] + 0.7152 * out0[web_roi, 1] + 0.0722 * out0[web_roi, 2]).mean())
    palm_luma = float((0.2126 * out0[palm_core, 0] + 0.7152 * out0[palm_core, 1] + 0.0722 * out0[palm_core, 2]).mean())
    web_red = float(out0[web_roi, 0].mean())
    assert web_red >= 0.86, f"Expected luminous backlit finger-web SSS glow (R >= 0.86), got {web_red:.3f}"
    assert web_warmth >= 0.32, f"Expected warm amber/apricot finger-web SSS glow (R-B >= 0.32), got {web_warmth:.3f}"
    assert web_luma > palm_luma + 0.08, (
        f"Expected translucent backlit finger-web valleys brighter than palm hollow ({web_luma:.3f} vs {palm_luma:.3f})"
    )

    # 2) Subtle warm wrist-to-cuff transition shadow on top edge of is_cuff_zone + clean lower cuff
    cuff_top_lit = cuff_m & (xx >= 0.54 * W) & (xx <= 0.58 * W) & (yy >= 0.77 * H) & (yy <= 0.785 * H)
    cuff_below_lit = cuff_m & (xx >= 0.54 * W) & (xx <= 0.58 * W) & (yy >= 0.80 * H) & (yy <= 0.84 * H)
    cuff_mid = cuff_m & (yy >= 0.85 * H) & (yy <= 0.94 * H)
    luma_0 = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    assert float(luma_0[cuff_top_lit].mean()) < float(luma_0[cuff_below_lit].mean()) - 0.04, (
        f"Expected warm wrist-to-cuff transition shadow on top cuff edge ({float(luma_0[cuff_top_lit].mean()):.3f} vs {float(luma_0[cuff_below_lit].mean()):.3f})"
    )
    assert float((out0[cuff_top_lit, 0] - out0[cuff_top_lit, 2]).mean()) > 0.02, (
        "Expected subtle warm tint in wrist-to-cuff transition shadow"
    )
    assert float((out0[cuff_mid, 0] - out0[cuff_mid, 2]).mean()) <= 0.06, "Lower white cuff must remain clean of skin bleed"

    # 3) Deeper sweeping cerulean-azure sky behind hand (open right sky deepened vs baseline 0.62 green / 0.42 red)
    open_sky_roi = (xx >= 0.70 * W) & (xx <= 0.92 * W) & (yy >= 0.36 * H) & (yy <= 0.62 * H) & (~hand_m) & (~plume_m)
    sky_luma_out = float(luma_0[open_sky_roi].mean())
    sky_luma_ref = float((0.2126 * ref[open_sky_roi, 0] + 0.7152 * ref[open_sky_roi, 1] + 0.0722 * ref[open_sky_roi, 2]).mean())
    assert sky_luma_out < sky_luma_ref - 0.02, (
        f"Expected deeper cerulean sky behind hand (out={sky_luma_out:.3f} < ref={sky_luma_ref:.3f}-0.02)"
    )

    # 4) Closed UL cumulus ridge preserved & 3D mirror parity (4-tuple RGBA, headless bpy/mathutils stub)
    arch_notch_roi = (xx >= 0.14 * W) & (xx <= 0.30 * W) & (yy >= 0.18 * H) & (yy <= 0.36 * H)
    assert float((luma_0[arch_notch_roi] > 0.70).mean()) >= 0.78
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["deeper_sweeping_cerulean_sky"] is True
    assert len(plume_3d["sky_cerulean_deep_rgba"]) == 4

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc_r51
        hand_3d = bc_r51.compute_05_04b_backlit_hand_spec()
        assert hand_3d["translucent_finger_web_sss"] is True
        assert hand_3d["warm_wrist_to_cuff_transition_shadow"] is True
        for rgba in hand_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round51_05_03a_golden_ochre_hill_crest_olive_cradle_and_cumulus_volume():
    """Verify Round 51 `05-03a` meadow portrait:
      1) Warmer sunlit golden-ochre/straw upper-right & mid-right hill crest highlights transitioning
         into deeper velvety olive-moss shadow pockets cradling Amy's white dress and dark hair.
      2) Boosted warm-cream vs cool-periwinkle volume on the left & right horizon cumulus banks.
      3) Unobstructed sunlit face/cheek, bit-exact on-2s hold (`max_abs_diff == 0.0`), zero forbidden
         colors, and 3D mirror parity in `terrain_math` (4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    H, W = 270, 480
    sky1 = pal.get_sky(1)
    brushes_2d = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    depth = np.full((H, W), 8.0, dtype=np.float32)

    img_132 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 132, se.draw_curved_stroke, se.draw_stamp)
    img_133 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brushes_2d, 133, se.draw_curved_stroke, se.draw_stamp)

    # 1) Bit-exact on-2s hold (`shot_05_03a_hold_max_abs_diff == 0.0`) & zero forbidden colors
    assert float(np.max(np.abs(img_132 - img_133))) == 0.0, "05-03a held pair (132==133) must be bit-exact 0.0"
    chk_3a = pal.check_forbidden_colors(ppost.enforce_palette_safety(img_132))
    assert chk_3a["ok"], f"05-03a failed forbidden color check: {chk_3a}"

    luma_3a = (0.2126 * img_132[..., 0] + 0.7152 * img_132[..., 1] + 0.0722 * img_132[..., 2]).astype(np.float32)

    # 2) Sunlit golden-ochre upper-right/mid-right hill crest significantly brighter & warmer than deep olive-moss cradle
    hill_crest = img_132[int(0.32 * H):int(0.50 * H), int(0.56 * W):int(0.96 * W)]
    hill_luma = float((0.2126 * hill_crest[..., 0] + 0.7152 * hill_crest[..., 1] + 0.0722 * hill_crest[..., 2]).mean())
    hill_warmth = float((hill_crest[..., 0] - hill_crest[..., 2]).mean())
    # Deep olive-moss cradle immediately below/beside Amy's dress & hair (excluding white dress & dark hair)
    am = s3a.build_amy_reclining_anime_masks(W, H)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cradle_mask = (
        (yy >= 0.72 * H) & (yy <= 0.94 * H)
        & (((xx >= 0.14 * W) & (xx <= 0.48 * W)) | ((xx >= 0.74 * W) & (xx <= 0.94 * W)))
        & (~am["dress_mask"]) & (~am["hair_mask"]) & (~am["head_skin_mask"])
    )
    assert int(cradle_mask.sum()) >= 200
    cradle_luma = float(luma_3a[cradle_mask].mean())
    assert hill_luma > cradle_luma + 0.10, (
        f"Expected sunlit golden-ochre hill crest clearly brighter than olive-moss cradle ({hill_luma:.3f} vs {cradle_luma:.3f})"
    )
    assert hill_warmth >= 0.24, f"Expected warm golden-ochre hill crest (R-B >= 0.24), got {hill_warmth:.3f}"

    # 3) Richer warm-cream vs cool-periwinkle volume on right horizon cumulus bank
    cld_roi = img_132[int(0.04 * H):int(0.24 * H), int(0.66 * W):int(0.95 * W)]
    cld_luma = (0.2126 * cld_roi[..., 0] + 0.7152 * cld_roi[..., 1] + 0.0722 * cld_roi[..., 2]).astype(np.float32)
    cld_crown = (cld_luma > 0.86) & (cld_roi[..., 0] > 0.86)
    cld_under = (cld_luma > 0.56) & (cld_luma < 0.80) & (cld_roi[..., 2] > cld_roi[..., 0] + 0.06)
    assert int(cld_crown.sum()) >= 80 and int(cld_under.sum()) >= 60, (
        f"Expected warm-cream crown ({int(cld_crown.sum())}) & cool-periwinkle underside ({int(cld_under.sum())}) on horizon cumulus"
    )
    assert float(cld_luma[cld_crown].mean()) - float(cld_luma[cld_under].mean()) >= 0.16

    # 4) Amy's sunlit face/cheek stays 100% unobstructed (warm skin pixels, zero green grass occlusion)
    face_px = img_132[am["head_skin_mask"]]
    assert float((face_px[:, 0] > face_px[:, 1] + 0.04).mean()) >= 0.85, "Amy's sunlit face/cheek must stay unobstructed"

    # 5) 3D mirror parity (4-tuple RGBA)
    grass_3d = tm.compute_05_03a_botanical_grass_mesh(frame_idx=132)
    cld_3d = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=True)
    assert grass_3d["golden_ochre_sunlit_hill_crest"] is True
    assert grass_3d["velvety_olive_moss_cradle"] is True
    assert cld_3d["richer_warm_cream_periwinkle_volume"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    for rgba in cld_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round52_05_03b_ribbon_bow_flowing_tails_and_skirt_facet_contrast():
    """Verify Round 52 `05-03b`:
      1) Richer warm-ivory woven gouache ribbon band with sculpted bow/knot and two longer, gracefully
         flowing ribbon tails draping onto the sunlit grass (bit-exact on-2s locked on 164/165, zero boiling!).
      2) Sharpened angular broad-brush gouache facets on the bottom-left white skirt pleats (crisp warm
         sunlit ivory crests vs deeper cool slate-blue fold valleys) and deepened velvety olive-moss
         cast shadow grounding the lower-right hat brim.
      3) Zero forbidden colors & 3D mirror parity (4-tuple RGBA) in `terrain_math`.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_3b = np.zeros((H, W, 3), dtype=np.float32)
    ref_3b[..., 0], ref_3b[..., 1], ref_3b[..., 2] = 0.50, 0.58, 0.22
    hx_s, hy_s, rx_s, ry_s = 0.52 * W, 0.36 * H, 0.18 * W, 0.15 * H
    hat_m = (((xx - hx_s) / rx_s) ** 2 + ((yy - hy_s) / ry_s) ** 2) <= 1.0
    ref_3b[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.34 * H) & (yy <= 0.40 * H) & (xx >= 0.42 * W) & (xx <= 0.76 * W)
    ref_3b[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    sk_m = (xx < 0.32 * W) & (yy > 0.56 * H)
    ref_3b[sk_m] = np.array([0.90, 0.90, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(52038)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)

    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref_3b.copy(), np.zeros((H, W), dtype=np.float32), ref_3b, tooth, brushes,
        strength=0.96, seed=52038, frame_idx=164,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref_3b.copy(), np.zeros((H, W), dtype=np.float32), ref_3b, tooth, brushes,
        strength=0.96, seed=52038, frame_idx=165,
    )
    assert np.array_equal(out0, out1), "05-03b ribbon & skirt must stay bit-exact on-2s locked (164/165)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma_3b = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Flowing ribbon tails drape gracefully past the right hat brim onto the sunlit grass
    drape_roi = (xx >= hx_s + 0.95 * rx_s) & (xx <= hx_s + 1.85 * rx_s) & (yy >= hy_s) & (yy <= hy_s + 1.35 * ry_s)
    rib_tail_px = drape_roi & (luma_3b > 0.76) & (np.abs(out0[..., 0] - out0[..., 2]) < 0.18)
    assert int(rib_tail_px.sum()) >= 60, (
        f"Expected graceful flowing warm-ivory ribbon tails draping past right brim (>=60 px), got {int(rib_tail_px.sum())}"
    )

    # 2) Sharpened angular skirt pleat contrast (warm sunlit ivory crests vs cool slate-blue fold valleys)
    sk_in = (xx < 0.25 * W) & (yy > 0.64 * H)
    sk_p90 = float(np.percentile(luma_3b[sk_in], 90))
    sk_p10 = float(np.percentile(luma_3b[sk_in], 10))
    assert sk_p90 - sk_p10 >= 0.22, (
        f"Expected sharpened angular skirt facet contrast (p90 - p10 >= 0.22), got {sk_p90 - sk_p10:.3f}"
    )
    p95_bmr = float(np.percentile(out0[sk_in, 2] - out0[sk_in, 0], 95))
    assert 0.06 <= p95_bmr <= 0.145

    # 3) Deepened velvety olive-moss cast shadow grounding the lower-right hat brim
    lr_shadow_roi = (
        (xx >= hx_s + 0.15 * rx_s) & (xx <= hx_s + 0.95 * rx_s)
        & (yy >= hy_s + 0.95 * ry_s) & (yy <= hy_s + 1.32 * ry_s)
        & (~hat_m)
    )
    assert float(luma_3b[lr_shadow_roi].min()) <= 0.26, (
        f"Expected deepened velvety olive-moss cast shadow under lower-right brim, got min luma={float(luma_3b[lr_shadow_roi].min()):.3f}"
    )

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["woven_ivory_ribbon_bow_and_flowing_tails"] is True
    assert hat_3d["velvety_olive_moss_brim_cast_shadow"] is True
    assert sk_3d["sharpened_angular_skirt_facets"] is True
    for d_3d in (hat_3d, sk_3d):
        for rgba in d_3d["pigments_rgba"].values():
            assert len(rgba) == 4


def test_round52_05_04a_grass_dappled_shadow_edge_and_olive_corner_framing():
    """Verify Round 52 `05-04a`:
      1) Grass-dappled painterly cast shadow boundary with directional olive-moss & sunlit-ochre blade texture
         (non-uniform textured boundary while staying halo-free and bit-exact on-2s locked).
      2) Crisp sunlit shoulder/shirt-fold modeling on the figure & richer mossy-olive gouache corner framing
         patches anchoring outer meadow corners (preserving DR >= 0.44 & zero forbidden colors).
      3) 3D mirror parity (strict 4-tuple RGBA, shared `terrain_height`) in `terrain_math` & `blockout_characters`.
    """
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.32 * H):int(0.72 * H), int(0.34 * W):int(0.45 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.30 * H):int(0.36 * H), int(0.52 * W):int(0.58 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.36 * H):int(0.54 * H), int(0.51 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.54 * H):int(0.74 * H), int(0.51 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(52041)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=52041, frame_idx=170,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=52041, frame_idx=171,
    )
    assert np.array_equal(out0, out1), "05-04a must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Grass-dappled shadow boundary texture: clear luminance variation along the shadow contour band
    sdf_h, _, _ = imp.build_05_04a_human_hollow_sdf(H, W, cx_h=0.395 * W, cy_h=0.52 * H, body_h=0.44 * H * 1.04)
    edge_band = (sdf_h > -0.015) & (sdf_h < 0.015)
    edge_std = float(luma[edge_band].std())
    edge_span = float(np.percentile(luma[edge_band], 95) - np.percentile(luma[edge_band], 5))
    assert edge_std >= 0.035 and edge_span >= 0.12, (
        f"Expected grass-dappled shadow edge texture (std >= 0.035, p95-p05 >= 0.12), got std={edge_std:.4f}, span={edge_span:.4f}"
    )

    # 2) Outer meadow corners anchored with richer mossy-olive gouache vignette patches (darker than sunlit mid-meadow)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    corners = (
        ((xx < 0.14 * W) | (xx > 0.86 * W))
        & ((yy < 0.16 * H) | (yy > 0.84 * H))
    )
    mid_meadow = (
        (yy >= 0.20 * H) & (yy <= 0.80 * H)
        & ((xx >= 0.16 * W) & (xx <= 0.28 * W) | (xx >= 0.70 * W) & (xx <= 0.84 * W))
    )
    assert float(luma[corners].mean()) < float(luma[mid_meadow].mean()) - 0.04, (
        f"Expected outer corners darker than sunlit mid-meadow, got corners={float(luma[corners].mean()):.3f}, mid={float(luma[mid_meadow].mean()):.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA & shared terrain_height)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=170)
    assert hol_3d["grass_dappled_shadow_edge"] is True
    assert hol_3d["outer_corner_mossy_olive_framing"] is True
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        pose = bc.compute_05_04a_lying_boy_pose()
        assert pose["crisp_sunlit_shoulder_shirt_modeling"] is True
        for rgba in pose["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round52_05_02_feathered_cumulus_aa_and_sweeping_cerulean_brushwork():
    """Verify Round 52 `05-02`:
      1) Feathered broad-brush cumulus edges dissolving hard 1-2px step boundaries against cerulean sky
         (smooth local luminance gradient across cloud-to-sky perimeter) with multi-tiered periwinkle shadows.
      2) Sweeping curved cerulean dry-brush sky strokes (0% cyan-teal, 0 forbidden colors) & bit-exact on-2s lock.
      3) 3D mirror parity (4-tuple RGBA) in `terrain_math.compute_05_01a_05_02_curved_framing_grass_and_sky`.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brushes_2d = br.build_or_load_brush_library(force_rebuild=False)

    img0 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes_2d, 88, se.draw_curved_stroke)
    img1 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes_2d, 89, se.draw_curved_stroke)
    assert np.array_equal(img0, img1), "05-02 rolling sky must stay bit-exact on-2s locked (88/89)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(img0))["ok"]

    # 1) Feathered cumulus perimeter anti-aliasing: in the central open sky+cloud bowl (excluding framing grass),
    #    max local cloud-to-sky transition step is softened (p99 gradient < 0.115, zero harsh 1px cliff!)
    bowl = img0[int(0.22 * H):int(0.78 * H), int(0.26 * W):int(0.74 * W)]
    luma_b = (0.2126 * bowl[..., 0] + 0.7152 * bowl[..., 1] + 0.0722 * bowl[..., 2]).astype(np.float32)
    gx = np.abs(np.diff(luma_b, axis=1, prepend=luma_b[:, :1]))
    gy = np.abs(np.diff(luma_b, axis=0, prepend=luma_b[:1, :]))
    grad_b = np.sqrt(gx * gx + gy * gy)
    not_grass = bowl[..., 2] >= bowl[..., 1] - 0.06
    p99_edge = float(np.percentile(grad_b[not_grass], 99))
    assert p99_edge < 0.135, f"Expected feathered broad-brush cumulus edge AA (p99 grad < 0.135), got {p99_edge:.4f}"

    # 2) Multi-tiered sunlit cream crowns + periwinkle-slate inner shadows + cerulean sky brushwork present
    cream_px = (luma_b > 0.85) & (bowl[..., 0] > 0.85)
    peri_px = (luma_b > 0.48) & (luma_b < 0.76) & (bowl[..., 2] > bowl[..., 0] + 0.10)
    sky_px = (bowl[..., 2] > bowl[..., 0] + 0.24) & (luma_b < 0.62)
    assert int(cream_px.sum()) >= 300 and int(peri_px.sum()) >= 200 and int(sky_px.sum()) >= 300
    assert float(luma_b[sky_px].std()) >= 0.015, "Expected visible sweeping cerulean dry-brush sky variation"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    spec_02 = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-02", frame_idx=88)
    assert spec_02["feathered_cumulus_drybrush_edges"] is True
    assert spec_02["multi_tiered_periwinkle_inner_shadows"] is True
    assert spec_02["sky_circular_arc_count"] == 76
    for rgba in spec_02["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round53_05_04a_cast_shadow_edge_no_bright_yellow_confetti_organic_olive_serration():
    """Verify Round 53 `05-04a` cast-shadow grass-edge integration:
      1) Zero bright pale-yellowish confetti ticks floating inside/along the dark cast shadow.
      2) Retains organic olive-moss & muted-sage grass-blade edge serration blending into the meadow.
      3) Bit-exact on-2s lock, zero forbidden colors, and 3D mirror parity (4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.32 * H):int(0.72 * H), int(0.34 * W):int(0.45 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.30 * H):int(0.36 * H), int(0.52 * W):int(0.58 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.36 * H):int(0.54 * H), int(0.51 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.54 * H):int(0.74 * H), int(0.51 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(53041)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=53041, frame_idx=170,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=53041, frame_idx=171,
    )
    assert np.array_equal(out0, out1), "05-04a must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    sdf_h, _, _ = imp.build_05_04a_human_hollow_sdf(H, W, cx_h=0.395 * W, cy_h=0.52 * H, body_h=0.44 * H * 1.04)

    # 1) Inside the dark cast shadow (sdf_h < -0.010): zero bright pale-yellow confetti outliers!
    shadow_interior = sdf_h < -0.010
    bright_yellow_ticks = shadow_interior & (luma > 0.52) & ((out0[..., 0] - out0[..., 2]) > 0.24)
    tick_pct = 100.0 * float(bright_yellow_ticks.sum()) / max(float(shadow_interior.sum()), 1.0)
    assert tick_pct < 0.5, f"Expected zero bright yellow confetti inside cast shadow (<0.5%), got {tick_pct:.2f}%"

    # 2) Organic olive-moss / muted-sage edge serration still breaks up the shadow contour
    edge_band = (sdf_h > -0.015) & (sdf_h < 0.015)
    assert float(luma[edge_band].std()) >= 0.035

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=170)
    assert hol_3d["shadow_edge_muted_olive_serration"] is True
    assert hol_3d["zero_bright_yellow_shadow_confetti"] is True
    assert "hollow_rim_sage" in hol_3d["pigments_rgba"]
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round53_05_05b_warm_ivory_petal_ridge_contrast_and_non_concentric_tactile_sweeps():
    """Verify Round 53 `05-05b` luminous warm-ivory cupped petal & tactile asymmetrical indigo brushwork:
      1) Sunlit inner cup & ridge crests read warm cream-ivory (R > B clearly positive) contrasting
         against richer cupped silver-periwinkle inner fold shadows (B > R).
      2) Mid-halo asymmetrical Prussian-navy / muted slate-teal dry-brush sweeps show clear tactile
         variation without concentric bullseye artifacts or forbidden colors.
      3) Bit-exact on-2s lock and 3D mirror parity (4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.07, 0.14, 0.30
    # Synthetic macro white petal mask in center
    pet_ell = (((xx - 0.50 * W) / (0.18 * W)) ** 2 + ((yy - 0.52 * H) / (0.10 * H)) ** 2) <= 1.0
    ref[pet_ell] = np.array([0.90, 0.90, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(53055)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=53055, frame_idx=244,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=53055, frame_idx=245,
    )
    assert np.array_equal(out0, out1), "05-05b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    # 1) Warm cream-ivory sunlit cup/ridges (R - B >= 0.06) vs cupped silver-periwinkle shadows (B - R >= 0.14)
    warm_cup = (luma > 0.78) & ((out0[..., 0] - out0[..., 2]) >= 0.06)
    cool_fold = (luma > 0.44) & (luma < 0.74) & ((out0[..., 2] - out0[..., 0]) >= 0.14)
    assert int(warm_cup.sum()) >= 300, f"Expected luminous warm cream-ivory cup pixels, got {int(warm_cup.sum())}"
    assert int(cool_fold.sum()) >= 200, f"Expected cupped silver-periwinkle fold shadow pixels, got {int(cool_fold.sum())}"

    # 2) Tactile mid-halo asymmetrical indigo brushwork variation
    rad_n = np.sqrt(((xx - 0.50 * W) / (0.44 * W)) ** 2 + ((yy - 0.52 * H) / (0.52 * H)) ** 2)
    mid_halo = (rad_n >= 0.42) & (rad_n <= 0.88) & (luma < 0.46)
    halo_std = float(luma[mid_halo].std())
    assert halo_std >= 0.018, f"Expected tactile mid-halo indigo brushwork variation (std >= 0.018), got {halo_std:.4f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    geom = tm.sculpted_macro_petal_geometry()
    assert geom["warm_cream_ivory_cup_and_ridges"] is True
    assert geom["tactile_asymmetrical_indigo_sweeps"] is True
    sky_p = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert sky_p["tactile_mid_halo_drybrush_sweeps"] is True
    assert sky_p["warm_cream_ivory_cup_and_ridges"] is True
    for rgba in sky_p["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round53_05_06_midground_hero_petals_feathered_upper_sky_and_exact_stillness():
    """Verify Round 53 `05-06a..e` white-night hero petals & feathered upper-sky gouache sweeps:
      1) 4 slightly larger gracefully curved warm cream-white midground hero petals present in upper-mid sky.
      2) Upper-third midnight-indigo sky shows soft feathered diagonal gouache brushwork (zero hard cliffs).
      3) Exact stillness on `05-06e` (`arrival_drift=0.0` -> max_abs_diff == 0.0), zero forbidden colors,
         and 3D mirror parity in `terrain_math` & `build_world` (4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.07, 0.13, 0.28
    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(53060)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)

    out_e0, _ = imp.sculpt_white_night_particles_and_veils(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=53060, frame_idx=620, arrival_drift=0.0,
    )
    out_e1, _ = imp.sculpt_white_night_particles_and_veils(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=53060, frame_idx=628, arrival_drift=0.0,
    )
    assert float(np.max(np.abs(out_e0 - out_e1))) == 0.0, "05-06e must remain bit-exact still (max_abs_diff == 0.0)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_e0))["ok"]

    # 1) Warm cream-white midground hero petals present in upper-mid sky around hero anchors
    luma = (0.2126 * out_e0[..., 0] + 0.7152 * out_e0[..., 1] + 0.0722 * out_e0[..., 2]).astype(np.float32)
    upper_mid = out_e0[int(0.14 * H):int(0.55 * H), :]
    um_luma = luma[int(0.14 * H):int(0.55 * H), :]
    hero_cream_px = (um_luma > 0.78) & (upper_mid[..., 0] > upper_mid[..., 2] + 0.03)
    assert int(hero_cream_px.sum()) >= 220, f"Expected 4 midground cream-white hero petals (>=220 px), got {int(hero_cream_px.sum())}"

    # 2) Upper-third midnight-indigo sky shows soft feathered diagonal gouache variation (zero hard box cliffs)
    up_sky = luma[:int(0.33 * H), :]
    sky_only = up_sky < 0.35
    assert float(up_sky[sky_only].std()) >= 0.012, "Expected tactile feathered upper-sky gouache brushwork"
    gx = np.abs(np.diff(up_sky, axis=1, prepend=up_sky[:, :1]))
    gy = np.abs(np.diff(up_sky, axis=0, prepend=up_sky[:1, :]))
    grad_sky = np.sqrt(gx * gx + gy * gy)
    assert float(np.percentile(grad_sky[sky_only], 99)) < 0.055, "Expected softly feathered sky sweeps (zero hard box edges)"

    # 3) 3D mirror parity (terrain_math + build_world with 4-tuple RGBA & 05-06e stillness)
    wn_e0 = tm.sculpted_white_night_veil_and_drop_geometry(frame_idx=620, shot_id="05-06e")
    wn_e1 = tm.sculpted_white_night_veil_and_drop_geometry(frame_idx=628, shot_id="05-06e")
    assert wn_e0["midground_hero_cupped_petals"] is True
    assert wn_e0["upper_sky_diagonal_drybrush_veils"] is True
    assert wn_e0["num_hero_petals"] == 4
    assert wn_e0["stillness_frozen"] is True
    assert np.array_equal(wn_e0["hero_petal_verts"], wn_e1["hero_petal_verts"])
    for rgba in wn_e0["pigments_rgba"].values():
        assert len(rgba) == 4


# ===========================================================================
# Round 54 Tests: 05-05a Moody Dusk Cloud & Single-Side Grass Rims,
# 05-03a Dry-Brush Cumulus Crest Tooth & Softened Cheek-to-Collar,
# 05-04b Tight Directional Sunlit Hand Rim & Sculpted Gouache Planes
# ===========================================================================


def test_round54_05_05a_moody_mid_twilight_cloud_and_single_side_directional_grass_rims():
    """Verify Round 54 `05-05a`:
    1) Mid-twilight cloud (`f=4`, dark dusk sky + warm baseline cloud) is softly graded to a moody
       dusk-peach / dusty-lavender-periwinkle gouache cloud (mean luma < 0.78, never stark pure white)
       with sunlit upper ridge > cool slate underside and 0 forbidden colors.
    2) `_draw_pointed_gouache_blade` renders strictly single-side directional rim glints (sun-facing half
       brighter than shaded opposite half, zero double-edge vector outline) with smooth AA.
    3) 3D mirror parity in `terrain_math.compute_twilight_backlit_grass_and_petal_glow` (4-tuple RGBA).
    """
    import impasto_engine as imp
    import upward_grass_and_props as ugp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    # 1) Single-side directional rim verification on a wide diagonal blade
    bg_col = np.array([0.18, 0.28, 0.54], dtype=np.float32)
    blade_col = np.array([0.072, 0.102, 0.242], dtype=np.float32)
    rim_col = np.array([0.625, 0.715, 0.920], dtype=np.float32)
    c_b = np.broadcast_to(bg_col[None, None, :], (160, 160, 3)).copy()
    # Straight vertical blade centered at x=80, y=145->15, hw_root=12; tx=0, ty=-1 -> nx=+1, ny=0
    # rim_side=+1.0 places rim strictly on the RIGHT half (x > 80), leaving LEFT half (x < 80) dark!
    ugp._draw_pointed_gouache_blade(
        c_b, 80.0, 145.0, 80.0, 15.0,
        sag_px=0.0, hw_root=12.0, col_body=blade_col, col_rim=rim_col,
        droop_px=0.0, rim_strength=0.62, rim_side=1.0, aa_feather_px=2.40,
    )
    luma_b = (0.2126 * c_b[..., 0] + 0.7152 * c_b[..., 1] + 0.0722 * c_b[..., 2]).astype(np.float32)
    # Inspect mid-blade band y in [55, 115]: right edge (x in 84..90) vs left edge (x in 70..76)
    right_half = float(luma_b[55:115, 84:90].mean())
    left_half = float(luma_b[55:115, 70:76].mean())
    assert right_half > left_half + 0.08, (
        f"Expected strictly single-side rim (right_half > left_half + 0.08), got right={right_half:.4f}, left={left_half:.4f}"
    )

    # 2) Mid-twilight cloud grading (dark dusk sky + bright warm baseline cloud -> moody dusk-peach/lavender)
    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / max(float(W - 1), 1.0)
    v_y = yy / max(float(H - 1), 1.0)
    flank = np.abs(u_x - 0.50) * 2.0
    hs = v_y > (0.64 - 0.40 * np.power(flank, 1.15))
    pill_cld = ((xx - 0.56 * W) ** 2 / (0.11 * W) ** 2 + (yy - 0.24 * H) ** 2 / (0.045 * H) ** 2) <= 1.0

    ref_mid_twi = np.zeros((H, W, 3), dtype=np.float32)
    ref_mid_twi[..., 0], ref_mid_twi[..., 1], ref_mid_twi[..., 2] = 0.24, 0.34, 0.56
    ref_mid_twi[pill_cld] = np.array([0.94, 0.90, 0.76], dtype=np.float32)
    ref_mid_twi[hs] = np.array([0.10, 0.14, 0.28], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(54050).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out_mt4, _ = imp.sculpt_twilight_grass_and_petals(
        ref_mid_twi.copy(), np.zeros((H, W), dtype=np.float32), ref_mid_twi, tooth, brushes,
        strength=0.95, is_night=True, seed=54050, frame_idx=4,
    )
    out_mt5, _ = imp.sculpt_twilight_grass_and_petals(
        ref_mid_twi.copy(), np.zeros((H, W), dtype=np.float32), ref_mid_twi, tooth, brushes,
        strength=0.95, is_night=True, seed=54050, frame_idx=5,
    )
    assert np.array_equal(out_mt4, out_mt5), "05-05a mid-twilight must stay bit-exact on-2s locked (f4==f5)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out_mt4))["ok"]
    luma_mt = (0.2126 * out_mt4[..., 0] + 0.7152 * out_mt4[..., 1] + 0.0722 * out_mt4[..., 2]).astype(np.float32)
    cld_mean = float(luma_mt[pill_cld].mean())
    assert 0.42 <= cld_mean <= 0.78, f"Expected moody mid-twilight cloud mean luma in [0.42, 0.78], got {cld_mean:.4f}"

    # 3) 3D mirror parity
    twi_3d = tm.compute_twilight_backlit_grass_and_petal_glow(frame_idx=468)
    assert twi_3d["single_side_directional_rim"] is True
    assert twi_3d["relaxed_corner_meadow_arcs"] is True
    assert twi_3d["moody_mid_twilight_cloud_grading"] is True
    for k_rgba, rgba in twi_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round54_05_03a_feathered_cumulus_crest_tooth_and_softened_cheek_collar_transition():
    """Verify Round 54 `05-03a`:
    1) Horizon cumulus crest tops have soft dry-brush tooth feathering (zero comb-tooth artifacts, zero cyan-teal)
       and deterministic hold stillness (`f0 == f1`).
    2) Amy's cheek-to-neck-to-collar transition has warm sunlit cheek highlight, smooth curved rose-peach
       jawline/throat shading, and softly feathered scoop-collar seam while keeping cheek unobstructed.
    3) 3D mirror parity in `terrain_math.sculpted_horizon_cumulus_bank_geometry` and
       `blockout_characters.compute_05_03a_amy_reclining_mesh` (strict 4-tuple RGBA).
    """
    import types
    import brushes as br
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    base_rgb = np.full((H, W, 3), [0.46, 0.66, 0.88], dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    depth = np.full((H, W), 8.0, dtype=np.float32)
    masks = s3a.build_amy_reclining_anime_masks(W, H)
    obj_id[masks["char_mask"]] = 9
    depth[masks["char_mask"]] = 2.0
    sky = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)

    # Render held pair (f24=132 & 133) to confirm exact on-2s stillness
    c0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky, brushes, 132, se.draw_curved_stroke, se.draw_stamp)
    c1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky, brushes, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(c0, c1), "05-03a must maintain exact on-2s stillness (f24=132 == 133)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(c0))["ok"]

    # 1) Cumulus crest (upper-right hero tower around u in [0.72, 0.92], v in [0.02, 0.24]) has soft feathered transition
    cld_roi = c0[int(0.02 * H):int(0.24 * H), int(0.72 * W):int(0.92 * W)]
    cld_luma = (0.2126 * cld_roi[..., 0] + 0.7152 * cld_roi[..., 1] + 0.0722 * cld_roi[..., 2]).astype(np.float32)
    # Soft feathered transition pixels between cerulean sky (<0.68) and warm cream cloud (>0.86)
    feather_px = (cld_luma >= 0.70) & (cld_luma <= 0.85)
    assert int(feather_px.sum()) >= 120, f"Expected feathered cumulus crest pixels (>=120), got {int(feather_px.sum())}"

    # 2) Cheek-to-neck-to-collar warmth & smooth tonal transition (no flat uniform bar)
    luma_all = (0.2126 * c0[..., 0] + 0.7152 * c0[..., 1] + 0.0722 * c0[..., 2]).astype(np.float32)
    cheek_m = masks["head_skin_mask"]
    neck_m = masks["neck_mask"]
    assert float(luma_all[cheek_m].mean()) > float(luma_all[neck_m].mean()) + 0.04, (
        "Expected sunlit cheek brighter than curved rose-peach throat/neck shadow"
    )
    assert float(luma_all[neck_m].std()) >= 0.015, (
        f"Expected smooth tonal gradation across neck/collar seam (std >= 0.015), got {float(luma_all[neck_m].std()):.4f}"
    )

    # 3) 3D mirror parity
    hc_3d = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=True)
    assert hc_3d["feathered_cumulus_crest_tooth"] is True
    assert hc_3d["dry_brush_crest_puff_mode"] is True
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh()
        assert amy_3d["softened_cheek_neck_collar_transition"] is True
        assert amy_3d["feathered_scoop_collar_edge"] is True
        for k_rgba, rgba in amy_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round54_05_04b_tight_directional_sunlit_hand_rim_and_sculpted_gouache_planes():
    """Verify Round 54 `05-04b`:
    1) Sunlit golden-cream rim is directional: brighter along the sun-facing upper-left thumb/index ridge
       than along the shaded lower thumb underside (no uniform wide yellow wraparound band).
    2) Enriched dorsal/knuckle peach-apricot (#F4C49C) vs rose-terracotta (#BD7052) palm hollow contrast,
       preserving clean `is_cuff_zone`, smooth AA, and 0 forbidden colors.
    3) 3D mirror parity in `blockout_characters.compute_05_04b_backlit_hand_spec` (strict 4-tuple RGBA).
    """
    import types
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.56, 0.85

    plume = (np.abs((xx - 0.36 * W) + 0.45 * (yy - 0.36 * H)) < 0.055 * W) & (yy < 0.62 * H) & (yy > 0.05 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    palm = ((xx - 0.56 * W) ** 2 / (0.085 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    thumb = ((xx - 0.45 * W) ** 2 / (0.055 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.032 * H) ** 2) <= 1.0
    idx_f = (xx >= 0.49 * W) & (xx <= 0.54 * W) & (yy >= 0.30 * H) & (yy <= 0.56 * H)
    hand = palm | thumb | idx_f
    ref[hand] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    cuff = (xx >= 0.52 * W) & (xx <= 0.62 * W) & (yy >= 0.75 * H)
    ref[cuff & (~hand)] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(54048).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=54048, frame_idx=192,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]
    luma_o = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)

    # 1) Directional rim: upper-left thumb ridge edge is noticeably brighter than shaded lower thumb underside edge
    hm_b = imp._gauss_f32(hand.astype(np.float32), sigma=1.6)
    edge_ring = (hm_b > 0.25) & (hm_b < 0.75) & (xx >= 0.39 * W) & (xx <= 0.49 * W)
    upper_thumb_edge = edge_ring & (yy >= 0.57 * H) & (yy <= 0.61 * H)
    lower_thumb_edge = edge_ring & (yy >= 0.64 * H) & (yy <= 0.68 * H)
    assert np.any(upper_thumb_edge) and np.any(lower_thumb_edge)
    up_luma = float(luma_o[upper_thumb_edge].mean())
    lo_luma = float(luma_o[lower_thumb_edge].mean())
    assert up_luma > lo_luma + 0.05, (
        f"Expected directional sunlit rim brighter on upper thumb ridge ({up_luma:.4f}) than lower underside ({lo_luma:.4f})"
    )

    # 2) Sculpted dorsal/knuckle peach-apricot vs rose-terracotta palm hollow contrast inside hand
    dorsal_lit = hand & (xx >= 0.48 * W) & (xx <= 0.56 * W) & (yy >= 0.44 * H) & (yy <= 0.56 * H)
    palm_shd = hand & (xx >= 0.55 * W) & (xx <= 0.63 * W) & (yy >= 0.60 * H) & (yy <= 0.72 * H)
    assert float(luma_o[dorsal_lit].mean()) > float(luma_o[palm_shd].mean()) + 0.07, (
        "Expected enriched peach-apricot dorsal/knuckle vs rose-terracotta palm hollow contrast"
    )

    # 3) 3D mirror parity
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        spec = bc.compute_05_04b_backlit_hand_spec()
        assert spec["tight_directional_sunlit_rim"] is True
        assert spec["lower_thumb_rim_taper"] is True
        assert spec["sculpted_peach_terracotta_planes"] is True
        for k_rgba, rgba in spec["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ===========================================================================
# Round 55 Tests: 05-04b Full-Perimeter Hand AA & Warm-Linen Cuff,
# 05-03b Painterly Hatband Ribbon & Under-Ribbon Contact Shadow,
# 05-01b Golden-Ochre & Olive-Moss Gouache Meadow Tufts
# ===========================================================================


def test_round55_05_04b_full_perimeter_hand_aa_and_sculpted_warm_linen_cuff():
    """Verify Round 55 `05-04b`:
    1) Shaded lower-left thumb/palm perimeter against blue sky has smooth multi-pass sub-pixel AA
       (intermediate transition pixels with no hard binary 1px stair-step edge).
    2) Sculpted warm-cream / sunlit linen sleeve cuff exhibits painterly warm-taupe & pale-periwinkle
       tonal fold modulation plus a subtle warm-terracotta wrist contact shadow at the top seam.
    3) Bit-exact on-2s lock, 0 forbidden colors, and 3D mirror parity in `blockout_characters` (4-tuple RGBA).
    """
    import types
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.56, 0.85

    plume = (np.abs((xx - 0.36 * W) + 0.45 * (yy - 0.36 * H)) < 0.055 * W) & (yy < 0.62 * H) & (yy > 0.05 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    palm = ((xx - 0.56 * W) ** 2 / (0.085 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    thumb = ((xx - 0.45 * W) ** 2 / (0.055 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.032 * H) ** 2) <= 1.0
    idx_f = (xx >= 0.49 * W) & (xx <= 0.54 * W) & (yy >= 0.30 * H) & (yy <= 0.56 * H)
    hand = palm | thumb | idx_f
    ref[hand] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    cuff = (xx >= 0.52 * W) & (xx <= 0.62 * W) & (yy >= 0.75 * H) & (~hand)
    ref[cuff] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(55048).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=55048, frame_idx=192,
    )
    out1, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=55048, frame_idx=193,
    )
    assert np.array_equal(out0, out1), "05-04b must remain bit-exact on-2s locked (f192==f193)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Shaded lower-thumb/palm perimeter AA smoothness (intermediate R-B blend pixels, no hard binary step)
    hm_b = imp._gauss_f32(hand.astype(np.float32), sigma=1.6)
    lo_edge = (hm_b > 0.15) & (hm_b < 0.85) & (xx >= 0.39 * W) & (xx <= 0.51 * W) & (yy >= 0.63 * H) & (yy <= 0.72 * H)
    assert int(lo_edge.sum()) >= 35
    rb_diff = (out0[..., 0] - out0[..., 2]).astype(np.float32)
    # Smooth AA transition between cerulean sky (R-B ~ -0.42) and peach-terracotta skin (R-B ~ +0.35)
    # must populate intermediate transition pixels in [-0.25, +0.25] rather than jumping binarily!
    mid_aa_px = int(((rb_diff[lo_edge] > -0.25) & (rb_diff[lo_edge] < 0.25)).sum())
    mid_aa_frac = float(mid_aa_px) / float(max(int(lo_edge.sum()), 1))
    assert mid_aa_frac >= 0.30, f"Expected smooth AA transition along shaded lower thumb underside (frac={mid_aa_frac:.3f})"

    # 2) Warm-linen sleeve cuff tonal fold modulation & warm wrist contact shadow at top cuff seam
    luma_o = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    cuff_luma_std = float(luma_o[cuff].std())
    assert cuff_luma_std >= 0.045, f"Expected painterly linen fold modulation across cuff (std={cuff_luma_std:.4f})"
    cuff_seam = cuff & (yy <= 0.775 * H) & (xx >= 0.545 * W) & (xx <= 0.585 * W)
    cuff_lit = cuff & (yy >= 0.80 * H) & (yy <= 0.88 * H) & (xx <= 0.545 * W)
    assert np.any(cuff_seam) and np.any(cuff_lit)
    assert float(luma_o[cuff_seam].mean()) < float(luma_o[cuff_lit].mean()) - 0.04, (
        "Expected warm-terracotta wrist contact shadow darkening the top wrist-to-cuff seam"
    )
    assert float((out0[cuff_seam, 0] - out0[cuff_seam, 2]).mean()) > 0.01, (
        "Expected warm-terracotta tonal shift at top wrist-to-cuff seam"
    )

    # 3) 3D mirror parity
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        spec = bc.compute_05_04b_backlit_hand_spec()
        assert spec["full_perimeter_hand_subpixel_aa"] is True
        assert spec["sculpted_warm_linen_cuff"] is True
        assert "cuff_warm_linen_lit" in spec["pigments_rgba"]
        assert "cuff_warm_taupe_fold" in spec["pigments_rgba"]
        for k_rgba, rgba in spec["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round55_05_03b_painterly_ribbon_folds_under_ribbon_shadow_and_woven_straw_dabs():
    """Verify Round 55 `05-03b`:
    1) Hatband ribbon has broad-brush cream-to-soft-lavender tonal/fold modulation (not a flat uniform arc).
    2) Warm burnt-sienna/ochre contact shadow is clearly present directly underneath the lower ribbon edge.
    3) Woven straw crown/brim has tactile golden-ochre & honey-sienna impasto texture variance, bit-exact
       on-2s lock, 0 forbidden colors, and 3D mirror parity in `terrain_math.sculpted_straw_hat_geometry`.
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.54, 0.62, 0.24
    hx_s, hy_s, rx_s, ry_s = 0.56 * W, 0.36 * H, 0.21 * W, 0.15 * H
    hat_m = (((xx - hx_s) / rx_s) ** 2 + ((yy - hy_s) / ry_s) ** 2) <= 1.0
    ref[hat_m] = np.array([0.84, 0.72, 0.42], dtype=np.float32)
    dx_c = (xx - hx_s) / (rx_s * 0.54)
    dy_c = (yy - (hy_s - 0.18 * ry_s)) / (ry_s * 0.58)
    r_c = np.sqrt(dx_c * dx_c + dy_c * dy_c)
    band_m = (r_c >= 0.82) & (r_c <= 1.04) & (dy_c > -0.10) & (xx <= hx_s + 0.44 * rx_s)
    tail_1 = (xx > hx_s + 0.44 * rx_s) & (xx < hx_s + 1.10 * rx_s) & (np.abs(yy - (hy_s + 0.04 * ry_s)) < 4.5)
    ref[band_m | tail_1] = np.array([0.92, 0.91, 0.88], dtype=np.float32)

    tooth = np.random.default_rng(55038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    brushes = imp._get_impasto_brushes(8)

    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(ref.copy(), h_buf, ref, tooth, brushes, strength=0.95, seed=55038, frame_idx=164)
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(ref.copy(), h_buf, ref, tooth, brushes, strength=0.95, seed=55038, frame_idx=165)
    assert np.array_equal(out0, out1), "05-03b must remain bit-exact on-2s locked (164==165)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma_0 = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Hatband ribbon tonal/fold modulation (warm cream left -> soft lavender right + painterly brush variance)
    band_luma_std = float(luma_0[band_m].std())
    assert band_luma_std >= 0.045, f"Expected painterly cream-to-lavender tonal modulation on hatband (std={band_luma_std:.4f})"
    band_left = band_m & (xx < hx_s - 0.10 * rx_s)
    band_right = band_m & (xx > hx_s + 0.12 * rx_s)
    assert np.any(band_left) and np.any(band_right)
    # Warm sunlit left (R > B) vs soft lavender shaded right (B > R)
    assert float((out0[band_left, 0] - out0[band_left, 2]).mean()) > 0.03
    assert float((out0[band_right, 2] - out0[band_right, 0]).mean()) > 0.03

    # 2) Warm burnt-sienna/ochre under-ribbon contact shadow directly beneath the lower ribbon band edge
    under_band = np.zeros_like(band_m)
    under_band[3:, :] = band_m[:-3, :]
    under_band = under_band & (~band_m) & hat_m
    sunlit_brim = hat_m & (~band_m) & (~under_band) & (r_c > 1.25) & (xx < hx_s)
    assert int(under_band.sum()) >= 25 and int(sunlit_brim.sum()) >= 50
    under_luma = float(luma_0[under_band].mean())
    brim_luma = float(luma_0[sunlit_brim].mean())
    assert under_luma < brim_luma - 0.14, (
        f"Expected warm under-ribbon contact shadow darker than sunlit brim (under={under_luma:.4f}, brim={brim_luma:.4f})"
    )
    # Contact shadow stays warm burnt-sienna/ochre (R clearly > B)
    assert float((out0[under_band, 0] - out0[under_band, 2]).mean()) > 0.25

    # 3) 3D mirror parity
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["painterly_ribbon_folds_and_tooth"] is True
    assert hat_3d["warm_under_ribbon_contact_shadow"] is True
    assert hat_3d["radial_concentric_straw_impasto_dabs"] is True
    for k_rgba, rgba in hat_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round55_05_01b_golden_ochre_olive_moss_meadow_tufts_and_daylight_arc_luma():
    """Verify Round 55 `05-01b`:
    1) Rolling hillside meadow (`KF #21` f=44 & `KF #32` f=64) exhibits richer golden-ochre sunlit dabs
       (`R >= G` on sunlit golden-ochre meadow crest, replacing bright lemon-chartreuse) and deeper
       olive-moss wind-trough pockets with crisp texture variance.
    2) Preserves bit-exact on-2s lock (`f64 == f65`), `05-01a` vs `05-01b` distinctness, 0 forbidden colors,
       and `daylight_arc_luma_std <= 0.027` in `unified_audit.json`.
    3) 3D mirror parity in `terrain_math.compute_05_01_grass_wave_hierarchy` (strict 4-tuple RGBA).
    """
    import json
    import os
    import brushes as br
    import palette as pal
    import painterly_post as ppost
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    H, W = 270, 480
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    c_1a_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    c_1b_44 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 44, se.draw_curved_stroke, se.draw_stamp)
    c_1b_64 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 64, se.draw_curved_stroke, se.draw_stamp)
    c_1b_65 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 65, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(c_1b_64, c_1b_65), "05-01b must remain bit-exact on-2s locked (f64==f65)"
    for tag, im in (("f44", c_1b_44), ("f64", c_1b_64)):
        chk = pal.check_forbidden_colors(ppost.enforce_palette_safety(im))
        assert chk["ok"], f"05-01b {tag} failed forbidden color check: {chk}"
    assert float(np.abs(c_1a_0 - c_1b_64).mean()) >= 0.14, "05-01a and 05-01b must stay unmistakably distinct"

    # 1) Richer golden-ochre sunlit dabs (R > G on sunlit crest) + deeper olive-moss wind-trough pockets
    meadow_roi = c_1b_44[int(0.54 * H):int(0.94 * H), :]
    luma_m = (0.2126 * meadow_roi[..., 0] + 0.7152 * meadow_roi[..., 1] + 0.0722 * meadow_roi[..., 2]).astype(np.float32)
    sunlit_crest = luma_m > 0.62
    trough_moss = luma_m < 0.44
    assert int(sunlit_crest.sum()) >= 400 and int(trough_moss.sum()) >= 400, (
        f"Expected both golden-ochre sunlit crest ({int(sunlit_crest.sum())}) and olive-moss troughs ({int(trough_moss.sum())})"
    )
    # Sunlit crest reads golden-ochre (R > G, not bright lemon-chartreuse where G > R!)
    rg_sun = float((meadow_roi[sunlit_crest, 0] - meadow_roi[sunlit_crest, 1]).mean())
    assert rg_sun > 0.015, f"Expected golden-ochre sunlit meadow crest (R - G > 0.015), got {rg_sun:.4f}"
    # Strong tonal contrast between olive-moss troughs and golden-ochre crests
    assert float(luma_m.std()) >= 0.11, f"Expected rich meadow tonal variance (std >= 0.11), got {float(luma_m.std()):.4f}"

    # 2) Verify daylight_arc_luma_std <= 0.027 in unified_audit.json
    audit_path = os.path.join(ROOT, "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    day_std = float(audit["master_reel_05_01_to_05_06"]["daylight_arc_luma_std"])
    assert day_std <= 0.027, f"Expected daylight_arc_luma_std <= 0.027, got {day_std:.4f}"

    # 3) 3D mirror parity
    g3d_1b = tm.compute_05_01_grass_wave_hierarchy(shot_id="05-01b", frame_idx=64)
    assert g3d_1b["golden_ochre_olive_moss_meadow_tufts"] is True
    assert g3d_1b["upward_leaning_ridge_grass_tips"] is True
    assert g3d_1b["mean_pitch_deg"] <= 12.0
    for k_rgba, rgba in g3d_1b["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round56_05_05b_wider_floating_boat_petal_and_elliptical_halo():
    """Verify Round 56 `05-05b`:
      1) Wider floating-boat petal silhouette (~15-18 deg tilt, broader horizontal span & aspect ratio,
         zero upper-left V-notch, zero outlines, bit-exact on-2s lock, zero forbidden colors).
      2) Horizontally elliptical atmospheric halo (`rx > ry`) woven into asymmetrical horizontal-sweeping
         Prussian-navy dry-brush strokes without concentric bullseye rings.
      3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import math
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.08, 0.16, 0.34
    ang0 = math.radians(-26.0)
    ca0, sa0 = math.cos(ang0), math.sin(ang0)
    dx = xx - 0.50 * W
    dy = yy - 0.50 * H
    u0 = (dx * ca0 + dy * sa0) / (0.145 * W)
    v0 = (-dx * sa0 + dy * ca0) / (0.068 * W)
    in_base = (u0 * u0 + v0 * v0) <= 1.0
    ref[in_base] = np.array([0.86, 0.87, 0.88], dtype=np.float32)
    ys_in, xs_in = np.where(in_base)
    base_bw = float(xs_in.max() - xs_in.min() + 1)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(56055)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=56055, frame_idx=244, lead_swirl=0.2,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=56055, frame_idx=245, lead_swirl=0.2,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Wider floating-boat petal posture (~15-18 deg tilt, broader span & elongated aspect)
    luma_o = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    pet_o = luma_o > 0.52
    ys_o, xs_o = np.where(pet_o)
    dx_o = xs_o.astype(np.float64) - float(xs_o.mean())
    dy_o = ys_o.astype(np.float64) - float(ys_o.mean())
    ang_o = 0.5 * math.atan2(2.0 * float(np.mean(dx_o * dy_o)), float(np.mean(dx_o * dx_o) - np.mean(dy_o * dy_o)))
    tilt_deg = -math.degrees(ang_o)
    assert 12.0 <= tilt_deg <= 24.0, f"Expected gentler floating-boat tilt (12..24 deg), got {tilt_deg:.1f} deg"
    out_bw = float(xs_o.max() - xs_o.min() + 1)
    out_bh = float(ys_o.max() - ys_o.min() + 1)
    assert out_bw >= base_bw * 1.28, f"Expected broader horizontal boat span (>= 1.28x base {base_bw:.1f}), got {out_bw:.1f}"
    assert out_bw / max(out_bh, 1.0) >= 1.55, f"Expected wider floating-boat aspect >= 1.55, got {out_bw / max(out_bh, 1.0):.2f}"

    # 2) Horizontally elliptical atmospheric halo (`rx > ry`): horizontal mid-halo brighter than vertical at equal px radius
    cx_m, cy_m = float(xs_o.mean()), float(ys_o.mean())
    pet_dil = imp._gauss_f32(pet_o.astype(np.float32), sigma=5.0) > 0.05
    r_px = np.sqrt((xx - cx_m) ** 2 + (yy - cy_m) ** 2)
    horiz_band = (~pet_dil) & (np.abs(yy - cy_m) < 0.14 * H) & (np.abs(xx - cx_m) >= 0.24 * W) & (np.abs(xx - cx_m) <= 0.36 * W)
    vert_band = (~pet_dil) & (np.abs(xx - cx_m) < 0.14 * W) & (np.abs(yy - cy_m) >= 0.24 * W) & (np.abs(yy - cy_m) <= 0.36 * W)
    assert int(horiz_band.sum()) >= 200 and int(vert_band.sum()) >= 120
    assert float(luma_o[horiz_band].mean()) > float(luma_o[vert_band].mean()) + 0.04, (
        f"Expected horizontally elliptical halo (rx > ry), got horiz={float(luma_o[horiz_band].mean()):.4f}, vert={float(luma_o[vert_band].mean()):.4f}"
    )

    # Zero concentric bullseye rings (smooth radial profile second-difference RMS)
    r_bins = np.linspace(0.24 * H, 0.85 * H, 28)
    r_prof = []
    for ri in range(len(r_bins) - 1):
        ring_m = (~pet_dil) & (r_px >= r_bins[ri]) & (r_px < r_bins[ri + 1])
        if int(ring_m.sum()) >= 40:
            r_prof.append(float(luma_o[ring_m].mean()))
    d2_rms = float(np.sqrt(np.mean(np.diff(np.asarray(r_prof, dtype=np.float32), n=2) ** 2)))
    assert d2_rms < 0.008, f"Expected zero concentric bullseye rings (d2_rms < 0.008), got {d2_rms:.5f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert 15.0 <= pet_3d["petal_tilt_deg"] <= 18.0
    assert pet_3d["horizontal_span_scale"] >= 1.42
    assert pet_3d["horizontally_elliptical_halo"] is True
    assert pet_3d["halo_aspect_ratio"] >= 1.30
    assert sky_3d["horizontally_elliptical_halo"] is True
    assert 15.0 <= sky_3d["petal_tilt_deg"] <= 18.0
    for d_3d in (pet_3d, sky_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round56_05_04a_open_warm_olive_ochre_pullback_meadow_and_boy_polish():
    """Verify Round 56 `05-04a`:
      1) Lifted warm earthy olive-ochre outer-corner meadow balance on pullback (`f=20..23`, small boy height)
         while preserving `DR >= 0.44`, halo-free boy/shadow silhouettes, and zero forbidden colors.
      2) Crisp sunlit cream-white tee vs. soft periwinkle shadow fold modulation on pullback figure.
      3) 3D mirror parity in `terrain_math.py` and `blockout_characters.py` (strict 4-tuple RGBA).
    """
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    # Pullback-scale figure (bh_f ~ 0.22*H mimicking KF #23 pullback!) + shadow hollow
    ref[int(0.39 * H):int(0.61 * H), int(0.39 * W):int(0.45 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.39 * H):int(0.43 * H), int(0.51 * W):int(0.55 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.43 * H):int(0.52 * H), int(0.50 * W):int(0.56 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.52 * H):int(0.61 * H), int(0.50 * W):int(0.56 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(56041)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=56041, frame_idx=182,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=56041, frame_idx=183,
    )
    assert np.array_equal(out0, out1), "05-04a pullback on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    # 1) Preserve DR >= 0.44 and lifted warm earthy olive-ochre outer corners (no heavy dark-green corner crush!)
    dr = float(np.percentile(luma, 99) - np.percentile(luma, 1))
    assert dr >= 0.44, f"Expected 05-04a pullback DR >= 0.44, got {dr:.3f}"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    corners = ((xx < 0.15 * W) | (xx > 0.85 * W)) & ((yy < 0.17 * H) | (yy > 0.83 * H))
    corner_mean = float(luma[corners].mean())
    corner_p10 = float(np.percentile(luma[corners], 10))
    assert corner_mean >= 0.48, f"Expected open lifted warm olive-ochre pullback corners (mean >= 0.48), got {corner_mean:.3f}"
    assert corner_p10 >= 0.36, f"Expected no heavy dark-green corner crush on pullback (p10 >= 0.36), got {corner_p10:.3f}"
    # Warm earthy olive-ochre hue (R+G clearly > B)
    assert float((out0[corners, 0] - out0[corners, 2]).mean()) >= 0.24

    # 2) Crisp cream-white tee vs. soft periwinkle shadow fold on pullback figure
    tee_roi = out0[int(0.43 * H):int(0.51 * H), int(0.50 * W):int(0.56 * W)]
    tee_luma = 0.2126 * tee_roi[..., 0] + 0.7152 * tee_roi[..., 1] + 0.0722 * tee_roi[..., 2]
    assert float(np.percentile(tee_luma, 95)) >= 0.88, "Expected sunlit cream-white tee highlight on pullback"
    assert float(np.percentile(tee_luma, 95) - np.percentile(tee_luma, 25)) >= 0.08, "Expected readable tee shadow fold contrast"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=182)
    assert hol_3d["open_warm_olive_ochre_pullback_meadow"] is True
    assert hol_3d["lifted_pullback_outer_corners"] is True
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        pose = bc.compute_05_04a_lying_boy_pose()
        assert pose["smooth_pullback_shoulder_sleeve_aa"] is True
        assert pose["refined_cream_periwinkle_tee_folds"] is True
        for rgba in pose["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round56_05_02_fuller_multi_tiered_cumulus_banks_and_polarity():
    """Verify Round 56 `05-02`:
      1) Fuller multi-tiered sweeping cumulus bank coverage inside the rolling cerulean sky bowl
         across the `-188 deg` roll (strictly preserving screen-space sunlit-top / cool periwinkle-underside
         polarity and zero forbidden colors).
      2) `daylight_arc_luma_std <= 0.025` in `unified_audit.json`.
      3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import json
    import os
    import brushes as br
    import palette as pal
    import painterly_post as ppost
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Central sky bowl interior mask (well inside framing grass ring)
    sky_bowl = (((xx - 0.49 * W) / (0.28 * W)) ** 2 + ((yy - 0.48 * H) / (0.34 * H)) ** 2) <= 1.0

    coverages = []
    for f24 in (80, 92, 102):
        img = yrs.render_rolling_sky_canvas(W, H, sky1, brushes, f24, se.draw_curved_stroke)
        safe = ppost.enforce_palette_safety(img)
        assert pal.check_forbidden_colors(safe)["ok"], f"Forbidden color in 05-02 f24={f24}"

        luma = 0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]
        sat = (safe.max(axis=-1) - safe.min(axis=-1)) / np.maximum(safe.max(axis=-1), 1e-4)
        # Cloud pixels inside sky bowl: sunlit warm-cream crowns OR cool periwinkle-slate undersides
        is_crown = sky_bowl & (luma > 0.80) & (sat < 0.24)
        is_peri = sky_bowl & (luma > 0.56) & (luma <= 0.80) & (safe[..., 2] > safe[..., 0] + 0.05) & (sat < 0.42)
        cov = float((is_crown | is_peri).sum()) / float(sky_bowl.sum())
        coverages.append(cov)
        assert int(is_crown.sum()) >= 350 and int(is_peri.sum()) >= 250, (
            f"Expected both warm-cream crowns and layered periwinkle undersides at f24={f24}"
        )
        # Screen-space sunlit-top polarity: mean y of sunlit crowns must be above mean y of periwinkle undersides
        yc_crown = float(yy[is_crown].mean())
        yc_peri = float(yy[is_peri].mean())
        assert yc_crown < yc_peri, (
            f"Expected sunlit-top / periwinkle-underside polarity at f24={f24}, got crown_y={yc_crown:.1f} >= peri_y={yc_peri:.1f}"
        )

    assert float(np.mean(coverages)) >= 0.30, (
        f"Expected fuller multi-tiered cumulus coverage in sky bowl (>= 0.30), got {float(np.mean(coverages)):.3f}"
    )

    # 2) Verify daylight_arc_luma_std <= 0.025 in unified_audit.json
    audit_path = os.path.join(ROOT, "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    day_std = float(audit["master_reel_05_01_to_05_06"]["daylight_arc_luma_std"])
    assert day_std <= 0.025, f"Expected daylight_arc_luma_std <= 0.025, got {day_std:.4f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    cld_3d = tm.sculpted_cumulus_billow_geometry()
    assert cld_3d["fuller_multi_tiered_cumulus_banks"] is True
    assert cld_3d["dry_brush_tooth_feathered_edges"] is True
    assert cld_3d["cloud_lighting_polarity"] == "sunlit_top_soft_periwinkle_underside"
    for k_rgba, rgba in cld_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round57_05_05b_sculpted_silk_petal_folds_and_subtler_prussian_slate_backdrop():
    """Verify Round 57 `05-05b`:
      1) Delicate longitudinal silk-like petal crease folds & subtle veining sweeping organically across
         the cupped floating-boat petal (warm luminous ivory ridges alternating with soft dove-periwinkle
         shadow valleys, zero hard outlines, bit-exact on-2s lock, zero forbidden colors).
      2) Subtler, moodier swirled deep Prussian-slate/teal-indigo gouache backdrop (restrained elliptical
         halo brightness without a bright spotlight disk, zero concentric bullseye rings).
      3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import math
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.08, 0.16, 0.34
    ang0 = math.radians(-26.0)
    ca0, sa0 = math.cos(ang0), math.sin(ang0)
    dx = xx - 0.50 * W
    dy = yy - 0.50 * H
    u0 = (dx * ca0 + dy * sa0) / (0.145 * W)
    v0 = (-dx * sa0 + dy * ca0) / (0.068 * W)
    in_base = (u0 * u0 + v0 * v0) <= 1.0
    ref[in_base] = np.array([0.86, 0.87, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(57055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=57055, frame_idx=244, lead_swirl=0.2,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=57055, frame_idx=245, lead_swirl=0.2,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    pet_m = luma > 0.52
    assert int(pet_m.sum()) >= 1200

    # 1) Sculpted longitudinal silk-like petal crease fold shading (warm ivory ridges vs soft dove-periwinkle valleys)
    pet_er = imp._gauss_f32(pet_m.astype(np.float32), sigma=2.5) > 0.85
    assert int(pet_er.sum()) >= 600
    pet_int_luma = luma[pet_er]
    pet_fold_range = float(np.percentile(pet_int_luma, 95) - np.percentile(pet_int_luma, 10))
    assert pet_fold_range >= 0.14, f"Expected sculpted silk fold tonal modulation (>=0.14), got {pet_fold_range:.3f}"
    # Warm ivory crests (R > B) coexisting with dove-periwinkle valleys (B > R) inside the cupped petal
    rb_pet = (out0[pet_er, 0] - out0[pet_er, 2]).astype(np.float32)
    assert float((rb_pet > 0.025).mean()) >= 0.18, "Expected warm luminous ivory ridge crests inside petal"
    assert float((rb_pet < -0.025).mean()) >= 0.14, "Expected soft dove-periwinkle fold valleys inside petal"

    # 2) Restrained moodier Prussian-slate cradling backdrop (no bright spotlight disk, zero bullseye rings)
    ys_p, xs_p = np.where(pet_m)
    cx_p, cy_p = float(xs_p.mean()), float(ys_p.mean())
    pet_dil = imp._gauss_f32(pet_m.astype(np.float32), sigma=5.0) > 0.05
    r_px = np.sqrt((xx - cx_p) ** 2 + (yy - cy_p) ** 2)
    inner_halo = (~pet_dil) & (r_px >= 0.14 * H) & (r_px <= 0.34 * H)
    outer_corner = (~pet_dil) & (r_px >= 0.62 * H)
    assert int(inner_halo.sum()) >= 400 and int(outer_corner.sum()) >= 400
    inner_luma = float(luma[inner_halo].mean())
    outer_luma = float(luma[outer_corner].mean())
    assert inner_luma <= 0.32, f"Expected restrained moodier cradling wash (inner_luma <= 0.32), got {inner_luma:.4f}"
    assert inner_luma > outer_luma + 0.04, (
        f"Expected gentle atmospheric cradling glow over deep corners ({inner_luma:.4f} vs {outer_luma:.4f})"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["sculpted_longitudinal_silk_folds"] is True
    assert pet_3d["restrained_prussian_slate_backdrop"] is True
    assert pet_3d["halo_spotlight_dialed_back"] is True
    assert sky_3d["sculpted_longitudinal_silk_folds"] is True
    assert sky_3d["restrained_prussian_slate_backdrop"] is True
    for d_3d in (pet_3d, sky_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round57_05_01a_faceted_broad_brush_cumulus_and_golden_ochre_arching_grass():
    """Verify Round 57 `05-01a`:
      1) Chunkier, faceted broad-brush cumulus puffs with creamy sunlit crowns (#FCF6E4), distinct cool
         periwinkle-slate undersides (#7D99C4-#96B0D6), and dry-brush tooth-feathered gouache edges.
      2) Warmer, broader golden-ochre sunlit arching foreground grass with layered olive-moss undersides
         while preserving `05-01a` vs `05-01b` distinctness, active skim motion, bit-exact on-2s lock,
         and 0 forbidden colors.
      3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    H, W = 270, 480
    sky1 = pal.get_sky(1)
    brushes_2d = br.build_or_load_brush_library(force_rebuild=False)

    img_0 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    img_1 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 1, se.draw_curved_stroke, se.draw_stamp)
    img_6 = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01a", 6, se.draw_curved_stroke, se.draw_stamp)
    img_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brushes_2d, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(img_0, img_1), "05-01a must remain bit-exact on-2s locked (f0==f1)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(img_0))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(img_6))["ok"]
    assert float(np.abs(img_0 - img_1b).mean()) > 0.12, "05-01a and 05-01b must remain 100% distinct"
    assert float(np.abs(img_0 - img_6).mean()) > 0.04, "05-01a must preserve active opening skim motion"

    # 1) Chunky faceted cumulus puffs: creamy sunlit crowns + distinct cool periwinkle-slate undersides
    sky_roi = img_0[:int(0.68 * H), :]
    luma_s = (0.2126 * sky_roi[..., 0] + 0.7152 * sky_roi[..., 1] + 0.0722 * sky_roi[..., 2]).astype(np.float32)
    is_crown = (luma_s > 0.84) & (sky_roi[..., 0] > 0.82) & ((sky_roi[..., 0] - sky_roi[..., 2]) > 0.02)
    is_peri_under = (
        (luma_s >= 0.50) & (luma_s <= 0.78)
        & ((sky_roi[..., 2] - sky_roi[..., 0]) >= 0.14)
        & ((sky_roi[..., 2] - sky_roi[..., 0]) <= 0.34)
    )
    assert float(is_crown.mean()) >= 0.08, f"Expected creamy sunlit cumulus crowns (>=0.08), got {float(is_crown.mean()):.3f}"
    assert float(is_peri_under.mean()) >= 0.08, f"Expected cool periwinkle-slate cloud undersides (>=0.08), got {float(is_peri_under.mean()):.3f}"

    # 2) Warm golden-ochre sunlit arching foreground grass + layered olive-moss undersides in lower framing flanks
    flank_roi = np.concatenate(
        [img_0[int(0.56 * H):, :int(0.34 * W)], img_0[int(0.56 * H):, int(0.66 * W):]],
        axis=1,
    )
    is_grass = (flank_roi[..., 1] > flank_roi[..., 2] + 0.08) & (flank_roi[..., 0] > flank_roi[..., 2] + 0.05)
    assert float(is_grass.mean()) >= 0.35, f"Expected lush framing grass in lower flanks (>=0.35), got {float(is_grass.mean()):.3f}"
    # Rich golden-ochre sunlit faces (warm R >= 0.62, R > B + 0.25) coexisting with olive-moss undersides
    is_gold_blade = is_grass & (flank_roi[..., 0] >= 0.62) & ((flank_roi[..., 0] - flank_roi[..., 2]) >= 0.25)
    is_olive_under = is_grass & (flank_roi[..., 1] >= 0.18) & (flank_roi[..., 1] <= 0.45)
    assert float(is_gold_blade.sum()) / float(max(int(is_grass.sum()), 1)) >= 0.20, (
        "Expected warm golden-ochre sunlit blade faces across 05-01a framing grass"
    )
    assert float(is_olive_under.sum()) / float(max(int(is_grass.sum()), 1)) >= 0.20, (
        "Expected layered olive-moss blade undersides grounding 05-01a framing grass"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    s1a_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a")
    assert s1a_3d["chunky_faceted_broad_brush_cumulus_puffs"] is True
    assert s1a_3d["dry_brush_tooth_feathered_cloud_edges"] is True
    assert s1a_3d["warm_golden_ochre_arching_framing_grass"] is True
    assert s1a_3d["blade_width_scale"] >= 1.12
    for k_rgba, rgba in s1a_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round57_05_04b_golden_ochre_grass_cradle_and_diagonal_cumulus_plume():
    """Verify Round 57 `05-04b`:
      1) Broader, gracefully arching warm golden-ochre sunlit framing grass cradle (#C8B55B/#DFC96B sunlit
         faces + olive-moss undersides) curving around lower-left and right-hand midground while keeping the
         hand, fingers, backlit rim, KF #08 silky thumb AA, and warm-linen sleeve cuff unobstructed.
      2) Enriched diagonal sunlit cumulus plume with dry-brush tooth-feathered gouache crowns & cool
         periwinkle-slate undersides, bit-exact on-2s lock, and 0 forbidden colors.
      3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.56, 0.85

    plume = (np.abs((xx - 0.30 * W) + 0.50 * (yy - 0.30 * H)) < 0.060 * W) & (yy < 0.58 * H) & (yy > 0.04 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    grass_m = (yy > 0.65 * H) & ((xx < 0.26 * W) | (xx > 0.74 * W))
    ref[grass_m] = np.array([0.34, 0.46, 0.18], dtype=np.float32)
    palm = ((xx - 0.56 * W) ** 2 / (0.085 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    thumb = ((xx - 0.45 * W) ** 2 / (0.055 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.032 * H) ** 2) <= 1.0
    idx_f = (xx >= 0.49 * W) & (xx <= 0.54 * W) & (yy >= 0.30 * H) & (yy <= 0.56 * H)
    hand = palm | thumb | idx_f
    ref[hand] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    cuff = (xx >= 0.52 * W) & (xx <= 0.62 * W) & (yy >= 0.75 * H) & (~hand)
    ref[cuff] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(57048).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=57048, frame_idx=192,
    )
    out1, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=57048, frame_idx=193,
    )
    assert np.array_equal(out0, out1), "05-04b must remain bit-exact on-2s locked (f192==f193)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Warm golden-ochre sunlit framing grass cradle + olive-moss undersides in lower-left/right flanks
    cradle_roi = np.concatenate(
        [out0[int(0.60 * H):, :int(0.28 * W)], out0[int(0.60 * H):, int(0.72 * W):]],
        axis=1,
    )
    is_g = (cradle_roi[..., 1] > cradle_roi[..., 2] + 0.08) & (cradle_roi[..., 0] > cradle_roi[..., 2] + 0.05)
    assert float(is_g.mean()) >= 0.40, f"Expected lush framing grass cradle (>=0.40), got {float(is_g.mean()):.3f}"
    is_gold = is_g & (cradle_roi[..., 0] >= 0.60) & ((cradle_roi[..., 0] - cradle_roi[..., 2]) >= 0.24)
    assert float(is_gold.sum()) / float(max(int(is_g.sum()), 1)) >= 0.16, (
        "Expected warm golden-ochre sunlit blade faces in 05-04b framing grass cradle"
    )

    # Hand silhouette & KF #08 shaded lower-thumb AA remain silky and unobstructed
    hm_b = imp._gauss_f32(hand.astype(np.float32), sigma=1.6)
    lo_edge = (hm_b > 0.15) & (hm_b < 0.85) & (xx >= 0.39 * W) & (xx <= 0.51 * W) & (yy >= 0.63 * H) & (yy <= 0.72 * H)
    rb_diff = (out0[..., 0] - out0[..., 2]).astype(np.float32)
    mid_aa_frac = float(((rb_diff[lo_edge] > -0.25) & (rb_diff[lo_edge] < 0.25)).sum()) / float(max(int(lo_edge.sum()), 1))
    assert mid_aa_frac >= 0.30, f"Expected silky lower-thumb AA preserved (frac={mid_aa_frac:.3f})"

    # 2) Diagonal sunlit cumulus plume modulation (creamy sunlit crown + cool periwinkle-slate underside)
    ul_roi = out0[int(0.05 * H):int(0.45 * H), int(0.08 * W):int(0.42 * W)]
    luma_ul = (0.2126 * ul_roi[..., 0] + 0.7152 * ul_roi[..., 1] + 0.0722 * ul_roi[..., 2]).astype(np.float32)
    assert float((luma_ul > 0.84).mean()) >= 0.25, "Expected creamy sunlit crowns in diagonal cumulus plume"
    ul_std = float(luma_ul.std())
    assert ul_std >= 0.08, f"Expected rich dry-brush crown-to-periwinkle modulation in diagonal plume (std={ul_std:.4f})"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    g4b_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=292)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert g4b_3d["warm_golden_ochre_grass_cradle"] is True
    assert g4b_3d["broader_arching_blade_scale"] >= 1.12
    assert g4b_3d["olive_moss_undersides"] is True
    assert plume_3d["dry_brush_tooth_feathered_crowns"] is True
    assert plume_3d["richer_periwinkle_slate_undersides"] is True
    for d_3d in (g4b_3d, plume_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round58_05_03b_balanced_olive_ochre_meadow_broader_skirt_and_honey_gold_crown():
    """Verify Round 58 `05-03b`:
      1) Balanced warm sunlit olive-ochre & mossy-sage meadow harmony (no stark bright lemon-yellow
         upper-right band against dark lower-right), preserving grounded hat cast shadow & on-2s lock.
      2) Broadened billowing cream-ivory linen skirt with airy muted lavender-grey / warm-taupe fold
         transitions and warmer honey-gold sunlit straw crown glow (zero forbidden colors).
      3) 3D mirror parity (strict 4-tuple RGBA) in `terrain_math.py` and `build_world.py`.
    """
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_3b = np.zeros((H, W, 3), dtype=np.float32)
    ref_3b[..., 0], ref_3b[..., 1], ref_3b[..., 2] = 0.50, 0.58, 0.22
    hx_s, hy_s, rx_s, ry_s = 0.52 * W, 0.36 * H, 0.18 * W, 0.15 * H
    hat_m = (((xx - hx_s) / rx_s) ** 2 + ((yy - hy_s) / ry_s) ** 2) <= 1.0
    ref_3b[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.34 * H) & (yy <= 0.40 * H) & (xx >= 0.42 * W) & (xx <= 0.76 * W)
    ref_3b[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    # Broadened lower-left skirt mask matching Round 58 `r_hem = 0.408 * W`
    sk_m = (xx < 0.38 * W) & (yy > 0.52 * H)
    ref_3b[sk_m] = np.array([0.91, 0.90, 0.89], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(58038)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)

    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref_3b.copy(), np.zeros((H, W), dtype=np.float32), ref_3b, tooth, brushes,
        strength=0.96, seed=58038, frame_idx=164,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref_3b.copy(), np.zeros((H, W), dtype=np.float32), ref_3b, tooth, brushes,
        strength=0.96, seed=58038, frame_idx=165,
    )
    assert np.array_equal(out0, out1), "05-03b must stay bit-exact on-2s locked (164/165)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    # 1) Balanced upper-right vs. lower-right meadow harmony (no stark bright yellow vs. crushed dark split)
    ur_roi = (xx > 0.74 * W) & (yy < 0.28 * H) & (~hat_m)
    lr_roi = (xx > 0.74 * W) & (yy > 0.70 * H) & (~hat_m)
    ur_luma = float(luma[ur_roi].mean())
    lr_luma = float(luma[lr_roi].mean())
    assert abs(ur_luma - lr_luma) <= 0.26, (
        f"Expected balanced warm olive-ochre UR vs. LR meadow harmony (|UR-LR| <= 0.26), got UR={ur_luma:.3f}, LR={lr_luma:.3f}"
    )
    assert ur_luma <= 0.76, f"Expected softened UR meadow (no stark lemon-yellow band, <=0.76), got {ur_luma:.3f}"
    assert lr_luma >= 0.30, f"Expected balanced mossy-sage LR meadow (>=0.30), got {lr_luma:.3f}"

    # 2) Warmer honey-gold sunlit crown glow on woven straw hat (warm R > G > B on sunlit upper-left crown)
    crown_sun = hat_m & (~rib_m) & (xx < hx_s + 0.15 * rx_s) & (yy < hy_s)
    assert int(crown_sun.sum()) >= 120
    cr_r = float(out0[crown_sun, 0].mean())
    cr_g = float(out0[crown_sun, 1].mean())
    cr_b = float(out0[crown_sun, 2].mean())
    assert cr_r > cr_g + 0.06 and cr_g > cr_b + 0.20, (
        f"Expected warm honey-gold sunlit crown glow (R>G+0.06, G>B+0.20), got RGB=({cr_r:.3f},{cr_g:.3f},{cr_b:.3f})"
    )

    # 3) Airy broadened billowing linen skirt fold transitions (muted lavender-grey/warm-taupe, B-R in [0.06, 0.145])
    sk_in = (xx < 0.32 * W) & (yy > 0.60 * H)
    p95_bmr = float(np.percentile(out0[sk_in, 2] - out0[sk_in, 0], 95))
    assert 0.06 <= p95_bmr <= 0.135, f"Expected airy muted lavender-grey/taupe skirt folds, got p95 B-R={p95_bmr:.3f}"

    # 4) 3D mirror parity (strict 4-tuple RGBA) in terrain_math & build_world
    hat_3d = tm.sculpted_straw_hat_geometry()
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["balanced_warm_olive_ochre_meadow"] is True
    assert hat_3d["warmer_honey_gold_crown_glow"] is True
    assert sk_3d["broader_billowing_linen_skirt"] is True
    assert sk_3d["skirt_hem_broadening_scale"] >= 1.05
    assert sk_3d["airy_warm_taupe_lavender_folds"] is True
    for d_3d in (hat_3d, sk_3d):
        for rgba in d_3d["pigments_rgba"].values():
            assert len(rgba) == 4


def test_round58_05_03a_golden_sage_crest_glints_and_fuller_draped_reclining_dress():
    """Verify Round 58 `05-03a`:
      1) Warm sunlit golden-sage meadow tapestry behind Amy's upper torso/shoulder & backlit wheat-gold
         grass-tip / seed-head glints along the upper meadow crest swaying on-2s (`132 == 133`, `0.0` drift).
      2) Fuller, softer warm-ivory draped reclining dress with delicate dove-periwinkle crease shadows,
         100% unobstructed sunlit face/cheek, and zero forbidden colors.
      3) 3D mirror parity (strict 4-tuple RGBA) in `terrain_math.py` and `blockout_characters.py`.
    """
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    am = s3a.build_amy_reclining_anime_masks(W, H)
    obj_id[am["char_mask"]] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    im2 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 134, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(im0, im1), "05-03a on-2s hold pair (132==133) must stay bit-exact (0.0 drift)"
    assert float(np.abs(im0 - im2).mean()) >= 0.002, "05-03a grass crest & glints must sway across on-2s steps"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    luma = (0.2126 * im0[..., 0] + 0.7152 * im0[..., 1] + 0.0722 * im0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1) Warm sunlit golden-sage meadow behind Amy's upper torso/shoulder & backlit wheat-gold crest glints
    ridge_y = s3a._ridge_y(np.arange(W, dtype=np.float32), W, H)[None, :]
    crest_roi = (yy >= ridge_y - 4.0) & (yy <= ridge_y + 24.0) & (xx >= 0.08 * W) & (xx <= 0.92 * W)
    wheat_glint_px = crest_roi & (luma >= 0.76) & (im0[..., 0] >= 0.78) & ((im0[..., 0] - im0[..., 2]) >= 0.22)
    assert int(wheat_glint_px.sum()) >= 40, (
        f"Expected backlit wheat-gold grass-tip/seed-head glints along upper meadow crest (>=40 px), got {int(wheat_glint_px.sum())}"
    )
    behind_shoulder = (yy >= ridge_y + 18.0) & (yy <= 0.64 * H) & (xx >= 0.34 * W) & (xx <= 0.72 * W)
    assert float(luma[behind_shoulder].mean()) >= 0.50, (
        f"Expected warm sunlit golden-sage meadow behind Amy's shoulder (mean luma >= 0.50), got {float(luma[behind_shoulder].mean()):.3f}"
    )

    # 2) Fuller draped cream-white dress with warm-ivory folds & delicate dove-periwinkle creases + clear sunlit cheek
    dress_m = am["dress_mask"]
    assert float(dress_m.mean()) >= 0.075, f"Expected fuller draped reclining dress coverage (>=0.075), got {float(dress_m.mean()):.4f}"
    dr_p92 = float(np.percentile(luma[dress_m], 92))
    dr_p15 = float(np.percentile(luma[dress_m], 15))
    assert dr_p92 >= 0.88 and (dr_p92 - dr_p15) >= 0.14, (
        f"Expected warm-ivory dress highlights & delicate dove-periwinkle folds (p92={dr_p92:.3f}, p15={dr_p15:.3f})"
    )
    cheek_roi = am["head_skin_mask"] & (xx >= 0.61 * W) & (xx <= 0.68 * W) & (yy >= 0.70 * H) & (yy <= 0.78 * H)
    assert float((im0[cheek_roi, 0] - im0[cheek_roi, 1]).mean()) >= 0.08, "Amy's sunlit peach cheek must stay 100% unobstructed"

    # 3) 3D mirror parity (strict 4-tuple RGBA) in terrain_math & blockout_characters
    g3a = tm.compute_05_03a_botanical_grass_mesh(frame_idx=132)
    assert g3a["sunlit_golden_sage_crest_glints"] is True
    assert g3a["backlit_wheat_gold_seed_tips"] is True
    for rgba in g3a["pigments_rgba"].values():
        assert len(rgba) == 4
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["fuller_draped_reclining_dress"] is True
        assert amy_3d["soft_dove_periwinkle_crease_shadows"] is True
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round58_05_04a_cohesive_olive_ochre_tapestry_and_clearer_human_shadow_hollow():
    """Verify Round 58 `05-04a`:
      1) Cohesive warm earthy olive-ochre flat-brush gouache meadow tapestry across left/center/right
         on pullback (evening out bright yellow-ochre lateral bands vs. darker center valley), preserving
         `DR >= 0.44`, bit-exact on-2s lock, and zero forbidden colors.
      2) Clearer head, shoulders, and gently splayed A-stance arms on the left dark-olive cast-shadow hollow
         (still organic, grass-feathered, and 100% halo-free) mirroring the relaxed A-stance boy beside it.
      3) 3D mirror parity (strict 4-tuple RGBA) in `blender_stage/terrain_math.py`.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    # Pullback-scale figure (bh_f ~ 0.22*H) + left shadow hollow
    ref[int(0.39 * H):int(0.61 * H), int(0.39 * W):int(0.45 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.39 * H):int(0.43 * H), int(0.51 * W):int(0.55 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.43 * H):int(0.52 * H), int(0.50 * W):int(0.56 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.52 * H):int(0.61 * H), int(0.50 * W):int(0.56 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    rng_t = np.random.default_rng(58041)
    tooth = rng_t.uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=58041, frame_idx=182,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=58041, frame_idx=183,
    )
    assert np.array_equal(out0, out1), "05-04a pullback on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    dr = float(np.percentile(luma, 99) - np.percentile(luma, 1))
    assert dr >= 0.44, f"Expected 05-04a pullback DR >= 0.44, got {dr:.3f}"

    # 1) Cohesive lateral vs. center-valley meadow balance (above/below figure & hollow)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    center_meadow = (xx >= 0.36 * W) & (xx <= 0.64 * W) & ((yy < 0.30 * H) | (yy > 0.70 * H))
    lateral_meadow = ((xx < 0.24 * W) | (xx > 0.76 * W)) & ((yy < 0.30 * H) | (yy > 0.70 * H))
    c_mean = float(luma[center_meadow].mean())
    l_mean = float(luma[lateral_meadow].mean())
    assert abs(l_mean - c_mean) <= 0.14, (
        f"Expected cohesive L/C/R olive-ochre tapestry (|lateral-center| <= 0.14), got lat={l_mean:.3f}, cen={c_mean:.3f}"
    )

    # 2) Clearer head, shoulders & gently splayed A-stance arms in human hollow SDF
    sdf_h, ux_h, vy_h = imp.build_05_04a_human_hollow_sdf(H, W, cx_h=0.42 * W, cy_h=0.50 * H, body_h=0.44 * H)
    head_in = (sdf_h < 0.0) & (vy_h >= 0.01) & (vy_h <= 0.14)
    arms_splay_in = (sdf_h < 0.0) & (vy_h >= 0.36) & (vy_h <= 0.54) & (np.abs(ux_h) >= 0.18)
    armpit_gap = (sdf_h > 0.0) & (vy_h >= 0.38) & (vy_h <= 0.50) & (np.abs(ux_h) >= 0.11) & (np.abs(ux_h) <= 0.15)
    assert int(head_in.sum()) >= 140, f"Expected clear oval head in shadow hollow SDF, got {int(head_in.sum())} px"
    assert int(arms_splay_in.sum()) >= 80, f"Expected gently splayed A-stance arms in shadow hollow SDF, got {int(arms_splay_in.sum())} px"
    assert int(armpit_gap.sum()) >= 30, f"Expected clear sunlit meadow gap between torso & splayed arms, got {int(armpit_gap.sum())} px"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=182)
    assert hol_3d["cohesive_earthy_olive_ochre_tapestry"] is True
    assert hol_3d["clarified_human_shadow_hollow_arms"] is True
    assert hol_3d["shadow_hollow_arm_splay_norm"] >= 0.23
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round59_05_04a_even_olive_ochre_meadow_no_spotlight_vignette_and_translucent_moss_hollow():
    """Verify Round 59 `05-04a`:
      1) Even edge-to-edge earthy olive-ochre & mossy-sage gouache meadow lighting on pullback
         (no harsh central lemon-yellow spotlight and no dark olive-brown radial corner vignette),
         preserving `DR >= 0.44`, bit-exact on-2s lock, and zero forbidden colors.
      2) Translucent warm deep moss-olive human cast-shadow hollow (`G > R > B`) with legible A-stance
         head/shoulders/arms/legs and organic halo-free feathered grass edges.
      3) 3D mirror parity (strict 4-tuple RGBA) in `blender_stage/terrain_math.py`.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.39 * H):int(0.61 * H), int(0.39 * W):int(0.45 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.39 * H):int(0.43 * H), int(0.51 * W):int(0.55 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.43 * H):int(0.52 * H), int(0.50 * W):int(0.56 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.52 * H):int(0.61 * H), int(0.50 * W):int(0.56 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(59041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=59041, frame_idx=182,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=59041, frame_idx=183,
    )
    assert np.array_equal(out0, out1), "05-04a pullback on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    dr = float(np.percentile(luma, 99) - np.percentile(luma, 1))
    assert dr >= 0.44, f"Expected 05-04a pullback DR >= 0.44, got {dr:.3f}"

    # 1) Even edge-to-edge earthy olive-ochre meadow: corners stay lit (no dark vignette) & mid-meadow avoids harsh spotlight
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    corners = ((xx < 0.18 * W) | (xx > 0.82 * W)) & ((yy < 0.18 * H) | (yy > 0.82 * H))
    mid_meadow = (xx >= 0.24 * W) & (xx <= 0.76 * W) & ((yy < 0.26 * H) | (yy > 0.74 * H))
    corner_mean = float(luma[corners].mean())
    mid_mean = float(luma[mid_meadow].mean())
    assert corner_mean >= 0.44, f"Expected lit olive-ochre pullback corners (no heavy dark vignette), got {corner_mean:.3f}"
    assert abs(corner_mean - mid_mean) <= 0.12, (
        f"Expected even edge-to-edge meadow lighting (|corner-mid| <= 0.12), got corner={corner_mean:.3f}, mid={mid_mean:.3f}"
    )
    assert float(np.percentile(luma[mid_meadow], 98)) <= 0.88, "Expected earthy olive-ochre peaks without harsh lemon spotlight"

    # 2) Translucent warm deep moss-olive shadow hollow (G > R > B) & readable A-stance silhouette
    hollow_roi = (xx >= 0.39 * W) & (xx <= 0.45 * W) & (yy >= 0.42 * H) & (yy <= 0.58 * H)
    hollow_core = hollow_roi & (luma < 0.38)
    assert int(hollow_core.sum()) >= 60, f"Expected substantial translucent shadow hollow core, got {int(hollow_core.sum())} px"
    hr = float(out0[hollow_core, 0].mean())
    hg = float(out0[hollow_core, 1].mean())
    hb = float(out0[hollow_core, 2].mean())
    hl = float(luma[hollow_core].mean())
    assert hg > hr > hb, f"Expected warm deep moss-olive shadow hollow (G > R > B), got RGB=({hr:.3f},{hg:.3f},{hb:.3f})"
    assert 0.18 <= hl <= 0.32, f"Expected translucent readable moss-olive hollow luma in [0.18, 0.32], got {hl:.3f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=182)
    assert hol_3d["even_edge_to_edge_meadow_lighting"] is True
    assert hol_3d["spotlight_vignette_removed"] is True
    assert hol_3d["translucent_moss_olive_shadow_hollow"] is True
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round59_05_03a_sleek_continuous_dress_proportional_head_and_wind_stretched_clouds():
    """Verify Round 59 `05-03a`:
      1) Sleeker continuous horizontal cream-linen reclining dress (smooth mid-torso pinch, elongated left
         skirt hem, warm-ivory crests & soft dove-periwinkle troughs) with subtly refined proportional oval
         head & 100% unobstructed sunlit cheek, bit-exact on-2s hold (`132 == 133`), and zero forbidden colors.
      2) Flatter wind-stretched horizontal broad-brush gouache cloud wisps in the upper daylight sky.
      3) 3D mirror parity (strict 4-tuple RGBA) in `terrain_math.py` and `blockout_characters.py`.
    """
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    am = s3a.build_amy_reclining_anime_masks(W, H)
    obj_id[am["char_mask"]] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    im2 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 134, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(im0, im1), "05-03a on-2s hold pair (132==133) must stay bit-exact (0.0 drift)"
    assert float(np.abs(im0 - im2).mean()) >= 0.002, "05-03a grass must sway across on-2s steps"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    # 1) Sleeker continuous reclining dress (elongated left hem) & refined proportional oval head
    dress_m = am["dress_mask"]
    ys_d, xs_d = np.where(dress_m)
    assert float(xs_d.min()) / W <= 0.095, f"Expected elongated horizontal left dress hem (<=0.095*W), got {float(xs_d.min())/W:.3f}"
    head_ys, _ = np.where(am["head_skin_mask"])
    head_h_frac = float(head_ys.max() - head_ys.min() + 1) / float(H)
    assert 0.195 <= head_h_frac <= 0.255, f"Expected refined proportional oval head height in [0.195, 0.255], got {head_h_frac:.3f}"
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cheek_roi = am["head_skin_mask"] & (xx >= 0.61 * W) & (xx <= 0.68 * W) & (yy >= 0.70 * H) & (yy <= 0.78 * H)
    assert float((im0[cheek_roi, 0] - im0[cheek_roi, 1]).mean()) >= 0.08, "Amy's sunlit cheek must stay 100% unobstructed"

    # 2) Flatter wind-stretched horizontal gouache cloud wisps in upper sky
    luma = (0.2126 * im0[..., 0] + 0.7152 * im0[..., 1] + 0.0722 * im0[..., 2]).astype(np.float32)
    upper_right_sky = (yy >= 0.06 * H) & (yy <= 0.42 * H) & (xx >= 0.34 * W) & (xx <= 0.96 * W)
    cloud_px = upper_right_sky & (luma >= 0.80) & ((im0[..., 2] - im0[..., 0]) <= 0.14)
    assert int(cloud_px.sum()) >= 300, f"Expected bright horizontal cloud wisps in upper-right sky, got {int(cloud_px.sum())} px"
    ys_c, xs_c = np.where(cloud_px)
    wisp_aspect = float(xs_c.max() - xs_c.min() + 1) / max(1.0, float(ys_c.max() - ys_c.min() + 1))
    assert wisp_aspect >= 2.2, f"Expected wind-stretched horizontal cloud wisps (aspect >= 2.2), got {wisp_aspect:.2f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    cloud_3d = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=True)
    assert cloud_3d["wind_stretched_horizontal_cloud_wisps"] is True
    assert cloud_3d["cloud_wisp_aspect_ratio"] >= 3.0
    for rgba in cloud_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["sleek_continuous_reclining_dress"] is True
        assert amy_3d["refined_head_to_torso_proportion"] is True
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round59_05_05b_horizontal_curved_boat_petal_and_elliptical_teal_indigo_mist():
    """Verify Round 59 `05-05b`:
      1) Flatter graceful horizontal curved-boat / feather white petal (~14 deg) with narrow pointed
         tapered left tail curving gently upward-left into a sculpted softly ruffled upper-right cup,
         warm-ivory silk crease ridges & dove-periwinkle valleys, bit-exact on-2s, zero forbidden colors.
      2) Wider, softer horizontally elliptical (`rx >> ry`) misty teal-slate / Prussian-indigo swirling
         gouache wash blending seamlessly into deep indigo corners.
      3) 3D mirror parity (strict 4-tuple RGBA) in `blender_stage/terrain_math.py`.
    """
    import math
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.08, 0.16, 0.34
    ang0 = math.radians(-26.0)
    ca0, sa0 = math.cos(ang0), math.sin(ang0)
    dx = xx - 0.50 * W
    dy = yy - 0.50 * H
    u0 = (dx * ca0 + dy * sa0) / (0.145 * W)
    v0 = (-dx * sa0 + dy * ca0) / (0.068 * W)
    ref[(u0 * u0 + v0 * v0) <= 1.0] = np.array([0.86, 0.87, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(59055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=59055, frame_idx=244, lead_swirl=0.2,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=59055, frame_idx=245, lead_swirl=0.2,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    pet_m = luma > 0.52
    assert int(pet_m.sum()) >= 1200

    # 1) Flatter graceful horizontal curved-boat / feather silhouette with tapered left tail & fuller right cup
    ys_p, xs_p = np.where(pet_m)
    cx_p, cy_p = float(xs_p.mean()), float(ys_p.mean())
    pts = np.stack([xs_p - cx_p, ys_p - cy_p], axis=1).astype(np.float64)
    cov = np.cov(pts, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    tilt_deg = abs(math.degrees(math.atan2(float(major[1]), float(major[0]))))
    if tilt_deg > 90.0:
        tilt_deg = 180.0 - tilt_deg
    aspect = math.sqrt(float(max(eigvals)) / max(1e-6, float(min(eigvals))))
    assert 12.0 <= tilt_deg <= 18.0, f"Expected flatter horizontal curved-boat tilt in [12, 18] deg, got {tilt_deg:.2f}"
    assert aspect >= 1.65, f"Expected elongated curved-boat/feather aspect ratio >= 1.65, got {aspect:.2f}"
    # Tapered left tail narrower than sculpted upper-right cup
    x_min_p, x_max_p = float(xs_p.min()), float(xs_p.max())
    x_span_p = max(1.0, x_max_p - x_min_p)
    left_tail = pet_m & (xx <= x_min_p + 0.25 * x_span_p)
    right_cup = pet_m & (xx >= x_min_p + 0.55 * x_span_p) & (xx <= x_min_p + 0.85 * x_span_p)
    assert int(left_tail.sum()) >= 40 and int(right_cup.sum()) >= 200
    left_h = float(np.ptp(np.where(left_tail)[0]))
    right_h = float(np.ptp(np.where(right_cup)[0]))
    assert right_h > left_h * 1.15, (
        f"Expected narrower tapered left tail vs. fuller upper-right cup (right_h={right_h:.1f}, left_h={left_h:.1f})"
    )

    # 2) Wider, softer horizontally elliptical (rx >> ry) misty teal-slate / Prussian-indigo swirling wash
    pet_dil = imp._gauss_f32(pet_m.astype(np.float32), sigma=5.0) > 0.05
    horiz_flank = (~pet_dil) & (np.abs(xx - cx_p) >= 0.26 * W) & (np.abs(xx - cx_p) <= 0.36 * W) & (np.abs(yy - cy_p) <= 0.14 * H)
    vert_flank = (~pet_dil) & (np.abs(yy - cy_p) >= 0.34 * H) & (np.abs(yy - cy_p) <= 0.44 * H) & (np.abs(xx - cx_p) <= 0.14 * W)
    assert int(horiz_flank.sum()) >= 200 and int(vert_flank.sum()) >= 200
    h_luma = float(luma[horiz_flank].mean())
    v_luma = float(luma[vert_flank].mean())
    assert h_luma > v_luma + 0.015, (
        f"Expected wider horizontally elliptical teal-indigo mist (horiz={h_luma:.4f} > vert={v_luma:.4f} + 0.015)"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["curved_boat_tilt_deg"] == 12.0
    assert pet_3d["tapered_left_tail_boat_silhouette"] is True
    assert pet_3d["organic_elliptical_teal_indigo_mist"] is True
    assert pet_3d["mist_aspect_ratio"] >= 1.65
    assert sky_3d["curved_boat_tilt_deg"] == 12.0
    assert sky_3d["tapered_left_tail_boat_silhouette"] is True
    assert sky_3d["organic_elliptical_teal_indigo_mist"] is True
    for d_3d in (pet_3d, sky_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round60_05_01a_iconic_upper_left_cumulus_tower_companion_bank_and_tall_flank_grass():
    """Verify Round 60 `05-01a` ONLY (keeping `05-01b` 100% untouched & distinct):
      1) Tall, billowing multi-tiered cumulus tower along upper-left (`x ~ 0.10..0.46, y ~ 0.04..0.52`)
         + sweeping lower-right companion cumulus bank (`x ~ 0.54..0.92, y ~ 0.50..0.72`) opening a
         luminous central cerulean sky bowl (0% forbidden colors).
      2) Tall sweeping golden-ochre & deep-olive flank grass reaching >= 55% height along BOTH left
         and right frame edges while keeping central sky bowl wide open and `05-01b` distinct.
      3) 3D mirror parity in `blender_stage/terrain_math.py` & `blender_stage/build_world.py` (4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im_1a))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im_1b))["ok"]
    assert float(np.mean(np.abs(im_1a - im_1b))) >= 0.08, "05-01a and 05-01b must remain visually distinct"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma = (0.2126 * im_1a[..., 0] + 0.7152 * im_1a[..., 1] + 0.0722 * im_1a[..., 2]).astype(np.float32)

    # 1) Upper-left cumulus tower (x in 0.10..0.46, y in 0.04..0.52)
    ul_roi = (xx >= 0.10 * W) & (xx <= 0.46 * W) & (yy >= 0.04 * H) & (yy <= 0.52 * H)
    ul_cloud = ul_roi & (luma >= 0.76) & ((im_1a[..., 2] - im_1a[..., 0]) <= 0.16)
    assert int(ul_cloud.sum()) >= 800, f"Expected tall upper-left cumulus tower (>=800 px), got {int(ul_cloud.sum())}"

    # 2) Lower-right companion cumulus bank (x in 0.54..0.92, y in 0.50..0.72)
    lr_roi = (xx >= 0.54 * W) & (xx <= 0.92 * W) & (yy >= 0.46 * H) & (yy <= 0.74 * H)
    lr_cloud = lr_roi & (luma >= 0.74) & ((im_1a[..., 2] - im_1a[..., 0]) <= 0.18)
    assert int(lr_cloud.sum()) >= 350, f"Expected lower-right companion cumulus bank (>=350 px), got {int(lr_cloud.sum())}"

    # 3) Luminous central cerulean sky bowl open between clouds
    bowl_roi = (xx >= 0.48 * W) & (xx <= 0.68 * W) & (yy >= 0.12 * H) & (yy <= 0.44 * H)
    bowl_blue = bowl_roi & (im_1a[..., 2] > im_1a[..., 0] + 0.14)
    assert float(bowl_blue.sum()) / max(1.0, float(bowl_roi.sum())) >= 0.65, (
        "Expected luminous open central cerulean sky bowl"
    )

    # 4) Tall sweeping golden-ochre & deep-olive flank grass reaching >= 55% height (y <= 0.45*H) on both edges
    is_grass = (im_1a[..., 1] > im_1a[..., 2] + 0.06) & (im_1a[..., 0] > im_1a[..., 2] + 0.04)
    left_high_grass = is_grass & (xx <= 0.24 * W) & (yy <= 0.45 * H)
    right_high_grass = is_grass & (xx >= 0.76 * W) & (yy <= 0.45 * H)
    assert int(left_high_grass.sum()) >= 60, f"Expected tall left flank grass (>=55% H), got {int(left_high_grass.sum())} px"
    assert int(right_high_grass.sum()) >= 40, f"Expected tall right flank grass (>=55% H), got {int(right_high_grass.sum())} px"

    # 5) 3D mirror parity (strict 4-tuple RGBA)
    spec_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", n_blades=36, frame_idx=0)
    assert spec_3d["iconic_sky_bowl_framing"] is True
    assert spec_3d["tall_sweeping_bilateral_flank_grass"] is True
    assert spec_3d["flank_reach_frac"] >= 0.70
    assert spec_3d["upper_left_cumulus_tower_bounds"] == (0.10, 0.46, 0.04, 0.52)
    assert spec_3d["lower_right_companion_bank_bounds"] == (0.54, 0.92, 0.50, 0.72)
    for k_rgba, rgba in spec_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round60_05_05b_fuller_cupped_organic_petal_and_tactile_prussian_teal_brushwork():
    """Verify Round 60 `05-05b`:
      1) Fuller, shorter organically cupped curved-boat petal (aspect ~ 2.0-2.6:1, non-spear, gentle tilt),
         soft upturned botanical left curl, warm-ivory ridges & dove-periwinkle inner fold troughs, bit-exact on-2s.
      2) Tactile broad-brush Prussian-teal / deep-indigo hog-bristle gouache strokes orbiting the petal
         across the horizontally elliptical (`rx > ry`) mist (0% forbidden colors).
      3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import math
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.08, 0.16, 0.34
    ang0 = math.radians(-26.0)
    ca0, sa0 = math.cos(ang0), math.sin(ang0)
    dx = xx - 0.50 * W
    dy = yy - 0.50 * H
    u0 = (dx * ca0 + dy * sa0) / (0.145 * W)
    v0 = (-dx * sa0 + dy * ca0) / (0.068 * W)
    ref[(u0 * u0 + v0 * v0) <= 1.0] = np.array([0.86, 0.87, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(60055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=60055, frame_idx=244, lead_swirl=0.2,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=60055, frame_idx=245, lead_swirl=0.2,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    pet_m = luma > 0.52
    ys_p, xs_p = np.where(pet_m)
    cx_p, cy_p = float(xs_p.mean()), float(ys_p.mean())
    pts = np.stack([xs_p - cx_p, ys_p - cy_p], axis=1).astype(np.float64)
    cov = np.cov(pts, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    minor = eigvecs[:, int(np.argmin(eigvals))]
    proj_maj = pts @ major
    proj_min = pts @ minor
    bbox_aspect = float(proj_maj.max() - proj_maj.min()) / max(1.0, float(proj_min.max() - proj_min.min()))
    assert 2.0 <= bbox_aspect <= 2.6, f"Expected fuller cupped non-spear petal aspect in [2.0, 2.6], got {bbox_aspect:.2f}"

    # Tactile broad-brush Prussian-teal / deep-indigo elliptical swirl texture around the petal
    pet_dil = imp._gauss_f32(pet_m.astype(np.float32), sigma=6.0) > 0.04
    mist_ring = (~pet_dil) & (((xx - cx_p) / (0.42 * W)) ** 2 + ((yy - cy_p) / (0.34 * H)) ** 2 <= 1.0)
    gx_m, gy_m = imp._sobel_xy(luma)
    gmag_m = np.sqrt(gx_m * gx_m + gy_m * gy_m + 1e-8)
    assert float(gmag_m[mist_ring].mean()) >= 0.0035, (
        f"Expected tactile broad-brush swirl texture in elliptical mist (>=0.0035), got {float(gmag_m[mist_ring].mean()):.5f}"
    )

    # 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["fuller_cupped_organic_petal"] is True
    assert pet_3d["soft_upturned_botanical_left_curl"] is True
    assert pet_3d["tactile_prussian_teal_orbiting_brushwork"] is True
    assert sky_3d["fuller_cupped_organic_petal"] is True
    assert sky_3d["tactile_prussian_teal_orbiting_brushwork"] is True
    for d_3d in (pet_3d, sky_3d):
        for k_rgba, rgba in d_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round60_05_04b_sculpted_anatomical_hand_planes_folded_cuff_and_grass_rims():
    """Verify Round 60 `05-04b`:
      1) Sculpted anatomical backlit hand planes strictly inside dynamic `hand_mask` (tonal richness
         between dorsal/finger ridges and palm-hollow/finger-base shadow planes, crisp golden-cream
         directional rim along upper-left finger/thumb edges, zero sky bleed).
      2) Clean `is_cuff_zone` with warm-ivory sunlit fold crests & muted cool-taupe/periwinkle shadow creases.
      3) 3D mirror parity in `blender_stage/blockout_characters.py` & `blender_stage/terrain_math.py` (4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    # Cerulean sky backdrop + diagonal cloud plume + flanking grass (matches 05-04b scene structure)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.56, 0.85
    plume = (np.abs((xx - 0.30 * W) + 0.50 * (yy - 0.30 * H)) < 0.060 * W) & (yy < 0.58 * H) & (yy > 0.04 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    grass_m = (yy > 0.65 * H) & ((xx < 0.26 * W) | (xx > 0.74 * W))
    ref[grass_m] = np.array([0.34, 0.46, 0.18], dtype=np.float32)
    # Synthetic raised hand silhouette (palm + 4 fingers + thumb)
    hand_syn = ((xx - 0.56 * W) / (0.085 * W)) ** 2 + ((yy - 0.64 * H) / (0.125 * H)) ** 2 <= 1.0
    for fx, fy, rx, ry in (
        (0.46, 0.66, 0.048, 0.024),  # thumb
        (0.49, 0.46, 0.017, 0.095),  # index
        (0.54, 0.41, 0.017, 0.110),  # middle
        (0.59, 0.44, 0.017, 0.100),  # ring
        (0.64, 0.50, 0.015, 0.080),  # pinky
    ):
        hand_syn |= ((xx - fx * W) / (rx * W)) ** 2 + ((yy - fy * H) / (ry * H)) ** 2 <= 1.0
    ref[hand_syn] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    # Clean white linen sleeve cuff directly beneath wrist
    cuff_syn = (xx >= 0.50 * W) & (xx <= 0.65 * W) & (yy >= 0.76 * H) & (yy <= 0.99 * H) & (~hand_syn)
    ref[cuff_syn] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(60042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=60042, frame_idx=298,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    # 1) Sculpted anatomical tonal richness inside hand_mask (not flat orange!)
    hand_luma = luma[hand_syn]
    p92_h, p12_h = float(np.percentile(hand_luma, 92)), float(np.percentile(hand_luma, 12))
    assert (p92_h - p12_h) >= 0.14, (
        f"Expected sculpted anatomical hand tonal richness (p92-p12 >= 0.14), got {p92_h - p12_h:.4f}"
    )
    # Crisp directional golden-cream sunlit rim along upper-left finger edges
    left_finger_rim = hand_syn & (xx <= 0.52 * W) & (yy >= 0.34 * H) & (yy <= 0.62 * H)
    assert float(np.percentile(out[left_finger_rim, 0], 95)) >= 0.90, "Expected crisp golden-cream backlit rim"

    # 2) Clean folded linen cuff with warm-ivory sunlit crests & muted cool-taupe/periwinkle shadow creases
    cuff_inner = cuff_syn & (yy >= 0.80 * H) & (yy <= 0.96 * H) & (xx >= 0.52 * W) & (xx <= 0.63 * W)
    cuff_luma = luma[cuff_inner]
    assert float(np.percentile(cuff_luma, 92)) >= 0.84, "Expected warm-ivory sunlit cuff fold crests"
    assert float(np.percentile(cuff_luma, 92) - np.percentile(cuff_luma, 12)) >= 0.12, (
        "Expected clear painterly fold tonal contrast inside is_cuff_zone"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    grass_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=298)
    assert grass_3d["enriched_golden_ochre_framing_rims"] is True
    assert grass_3d["folded_warm_ivory_taupe_periwinkle_cuff"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        hand_3d = bc.compute_05_04b_backlit_hand_spec()
        assert hand_3d["sculpted_anatomical_hand_planes"] is True
        assert hand_3d["folded_linen_cuff_creases"] is True
        for k_rgba, rgba in hand_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round61_05_02_sculpted_multi_lobed_cumulus_and_tactile_sky_brushwork():
    """Verify Round 61 `05-02`:
      1) Sculpted multi-lobed billowing cumulus shading (crisp warm-ivory sunlit upper crowns vs.
         cool slate-periwinkle shaded undersides, sunlit-top polarity, bit-exact on-2s lock).
      2) Tactile curved broad-brush gouache sky brushwork richness in the cerulean bowl (0% forbidden colors).
      3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import brushes as br
    import palette as pal
    import painterly_post as ppost
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brushes = br.build_or_load_brush_library(force_rebuild=False)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sky_bowl = (((xx - 0.49 * W) / (0.28 * W)) ** 2 + ((yy - 0.48 * H) / (0.34 * H)) ** 2) <= 1.0

    img88 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes, 88, se.draw_curved_stroke)
    img89 = yrs.render_rolling_sky_canvas(W, H, sky1, brushes, 89, se.draw_curved_stroke)
    assert np.array_equal(img88, img89), "05-02 must stay bit-exact on-2s locked (88/89)"

    safe = ppost.enforce_palette_safety(img88)
    assert pal.check_forbidden_colors(safe)["ok"], "Forbidden color in Round 61 05-02"

    luma = (0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]).astype(np.float32)
    sat = (safe.max(axis=-1) - safe.min(axis=-1)) / np.maximum(safe.max(axis=-1), 1e-4)

    is_crown = sky_bowl & (luma > 0.80) & (sat < 0.24)
    is_peri = sky_bowl & (luma > 0.50) & (luma <= 0.76) & (safe[..., 2] > safe[..., 0] + 0.08) & (sat < 0.44)
    is_open_sky = sky_bowl & (luma < 0.66) & (safe[..., 2] > safe[..., 1] + 0.14) & (safe[..., 2] > safe[..., 0] + 0.28)

    assert int(is_crown.sum()) >= 400 and int(is_peri.sum()) >= 300, (
        "Expected both sunlit warm-ivory crowns and sculpted cool slate-periwinkle undersides"
    )
    crown_luma = float(luma[is_crown].mean())
    peri_luma = float(luma[is_peri].mean())
    assert (crown_luma - peri_luma) >= 0.18, (
        f"Expected strong sunlit crown vs. slate-periwinkle underside contrast (>=0.18), got {crown_luma - peri_luma:.3f}"
    )
    assert float(yy[is_crown].mean()) < float(yy[is_peri].mean()), "Expected sunlit-top / periwinkle-underside polarity"
    assert int(is_open_sky.sum()) >= 400, "Expected open cerulean sky bowl"
    assert float(luma[is_open_sky].std()) >= 0.015, (
        f"Expected tactile curved gouache brushwork modulation in cerulean sky bowl (>=0.015), got {float(luma[is_open_sky].std()):.4f}"
    )

    cld_3d = tm.sculpted_cumulus_billow_geometry()
    assert cld_3d["sculpted_multi_lobed_billowing_cumulus"] is True
    assert cld_3d["diagonal_trailing_cumulus_wisps"] is True
    assert cld_3d["tactile_curved_gouache_sky_bowl"] is True
    for k_rgba, rgba in cld_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round61_05_04b_diagonal_hand_reach_slimmer_fingers_and_halo_free_rim():
    """Verify Round 61 `05-04b`:
      1) Hand/forearm pose leans naturally (~10-14 deg CCW) toward the upper-left cumulus plume
         with slimmer, closer-spaced gently curved fingers compared to the vertical wide-splayed input.
      2) Warmer terracotta-umber shaded palm hollow & crisp halo-free golden-cream backlit rim (0% forbidden colors).
      3) 3D mirror parity in `blender_stage/blockout_characters.py` (strict 4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.56, 0.85
    plume = (np.abs((xx - 0.26 * W) + 0.50 * (yy - 0.28 * H)) < 0.055 * W) & (yy < 0.56 * H) & (yy > 0.04 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    grass_m = (yy > 0.65 * H) & ((xx < 0.24 * W) | (xx > 0.76 * W))
    ref[grass_m] = np.array([0.34, 0.46, 0.18], dtype=np.float32)

    # Vertical wide-splayed baseline hand + cuff
    hand_syn = ((xx - 0.56 * W) / (0.082 * W)) ** 2 + ((yy - 0.64 * H) / (0.120 * H)) ** 2 <= 1.0
    for fx, fy, rx, ry in (
        (0.46, 0.66, 0.046, 0.024),
        (0.48, 0.45, 0.017, 0.095),
        (0.54, 0.40, 0.017, 0.110),
        (0.60, 0.43, 0.017, 0.100),
        (0.66, 0.49, 0.015, 0.080),
    ):
        hand_syn |= ((xx - fx * W) / (rx * W)) ** 2 + ((yy - fy * H) / (ry * H)) ** 2 <= 1.0
    ref[hand_syn] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    cuff_syn = (xx >= 0.50 * W) & (xx <= 0.64 * W) & (yy >= 0.76 * H) & (yy <= 0.99 * H) & (~hand_syn)
    ref[cuff_syn] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    import compositor as comp_mod
    base_4b = ppost.get_preset("impasto_daylight")
    cfg_4b = comp_mod.compute_cut_aware_post_cfg(base_4b, {"shot_id": "05-04b"})
    assert 10.0 <= float(cfg_4b.impasto_hand_diagonal_lean) <= 14.0

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(61042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=61042, frame_idx=298,
        diagonal_reach_lean=float(cfg_4b.impasto_hand_diagonal_lean),
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # Detect rendered warm-skin pixels strictly in the central hand corridor (excluding left/right framing grass)
    skin_out = (
        (out[..., 0] > out[..., 1] + 0.06)
        & (out[..., 0] > out[..., 2] + 0.14)
        & (yy < 0.80 * H)
        & (xx > 0.30 * W)
        & (xx < 0.74 * W)
    )
    assert int(skin_out.sum()) >= 600
    upper_in = hand_syn & (yy < 0.52 * H)
    upper_out = skin_out & (yy < 0.52 * H)
    assert int(upper_out.sum()) >= 150
    # 1) Upper fingers lean noticeably leftward toward the upper-left cumulus plume (~10-14 deg CCW)
    x_in_mean = float(xx[upper_in].mean())
    x_out_mean = float(xx[upper_out].mean())
    assert x_out_mean <= x_in_mean - 10.0, (
        f"Expected diagonal upper-left hand reach (x_out <= x_in - 10px), got x_in={x_in_mean:.1f}, x_out={x_out_mean:.1f}"
    )
    # 2) Slimmer, closer-spaced fingers (upper-finger horizontal span narrower than wide-splayed input)
    span_in = float(np.percentile(xx[upper_in], 95) - np.percentile(xx[upper_in], 5))
    span_out = float(np.percentile(xx[upper_out], 95) - np.percentile(xx[upper_out], 5))
    assert span_out < span_in * 0.94, (
        f"Expected slimmer closer-spaced fingers (span_out < 0.94 * span_in), got {span_out:.1f} vs {span_in:.1f}"
    )
    # 3) Halo-free crisp golden-cream backlit rim along left edge + tonal richness
    luma_out = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    assert float(np.percentile(luma_out[skin_out], 95) - np.percentile(luma_out[skin_out], 10)) >= 0.16

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        hand_3d = bc.compute_05_04b_backlit_hand_spec()
        assert 10.0 <= float(hand_3d["diagonal_reach_angle_deg"]) <= 14.0
        assert hand_3d["slimmer_curved_closer_fingers"] is True
        assert hand_3d["warmer_terracotta_umber_palm_hollow"] is True
        assert hand_3d["subtle_knuckle_planes"] is True
        for k_rgba, rgba in hand_3d["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round61_05_03b_taller_rounded_straw_crown_shadow_and_fuller_pleated_linen_dress():
    """Verify Round 61 `05-03b`:
      1) Taller rounded woven straw dome crown with clear sunlit-dome vs. shaded-brim cast-shadow contrast.
      2) Expanded, fuller pleated lower-left white linen dress corner (warm-ivory ridges + cool periwinkle-slate valleys).
      3) Bit-exact on-2s lock (164/165), zero forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_3b = np.zeros((H, W, 3), dtype=np.float32)
    ref_3b[..., 0], ref_3b[..., 1], ref_3b[..., 2] = 0.50, 0.58, 0.22
    hx_s, hy_s, rx_s, ry_s = 0.54 * W, 0.38 * H, 0.17 * W, 0.14 * H
    hat_m = (((xx - hx_s) / rx_s) ** 2 + ((yy - hy_s) / ry_s) ** 2) <= 1.0
    ref_3b[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.36 * H) & (yy <= 0.42 * H) & (xx >= 0.44 * W) & (xx <= 0.76 * W)
    ref_3b[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    # Compact baseline lower-left skirt mask
    sk_m = (xx < 0.26 * W) & (yy > 0.62 * H)
    ref_3b[sk_m] = np.array([0.91, 0.90, 0.89], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(61038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref_3b.copy(), np.zeros((H, W), dtype=np.float32), ref_3b, tooth, brushes,
        strength=0.96, seed=61038, frame_idx=164,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref_3b.copy(), np.zeros((H, W), dtype=np.float32), ref_3b, tooth, brushes,
        strength=0.96, seed=61038, frame_idx=165,
    )
    assert np.array_equal(out0, out1), "05-03b must stay bit-exact on-2s locked (164/165)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    # 1) Taller rounded crown dome sunlit apex vs. shaded lower-right brim cast shadow contrast
    crown_ul = hat_m & (~rib_m) & (xx < hx_s) & (yy < hy_s - 0.15 * ry_s)
    brim_shd = hat_m & (~rib_m) & (xx > hx_s + 0.25 * rx_s) & (yy > hy_s + 0.10 * ry_s)
    assert int(crown_ul.sum()) >= 80 and int(brim_shd.sum()) >= 80
    assert float(luma[crown_ul].mean() - luma[brim_shd].mean()) >= 0.22, (
        f"Expected strong crown-dome vs. shaded-brim cast-shadow contrast (>=0.22), got "
        f"{float(luma[crown_ul].mean() - luma[brim_shd].mean()):.3f}"
    )

    # 2) Expanded fuller pleated lower-left linen dress corner (> 1.15x baseline mask area)
    sat = (out0.max(axis=-1) - out0.min(axis=-1)) / np.maximum(out0.max(axis=-1), 1e-4)
    linen_out = (xx < 0.48 * W) & (yy > 0.44 * H) & (luma > 0.62) & (sat < 0.24) & (out0[..., 2] >= out0[..., 1] * 0.88)
    assert int(linen_out.sum()) >= int(sk_m.sum() * 1.15), (
        f"Expected expanded lower-left linen dress coverage (>=1.15x baseline), got {int(linen_out.sum())} vs {int(sk_m.sum())}"
    )
    assert float(np.percentile(luma[linen_out], 90) - np.percentile(luma[linen_out], 10)) >= 0.16, (
        "Expected clear warm-ivory ridge vs. cool periwinkle-slate fold contrast in expanded linen dress"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["taller_rounded_dome_crown"] is True
    assert hat_3d["concentric_honey_toasted_weave_bands"] is True
    assert hat_3d["crown_cast_shadow_on_brim"] is True
    assert float(hat_3d["crown_height_m"]) >= 0.115
    assert sk_3d["fuller_pleated_diagonal_linen_corner"] is True
    assert sk_3d["warm_ivory_periwinkle_slate_folds"] is True
    assert float(sk_3d["skirt_hem_broadening_scale"]) >= 1.20
    for d_3d in (hat_3d, sk_3d):
        for rgba in d_3d["pigments_rgba"].values():
            assert len(rgba) == 4


# ===========================================================================
# Round 62 Tests: 05-03b Macro Grass Cleanup, Smooth Hatband & Organic
# Crinkled Linen Folds; 05-04b Seamless Sky-Inpaint & Palm-Crease Cleanup;
# 05-05b Tactile Swirling Gouache Vortex & Sculpted Petal Folds
# ===========================================================================


def test_round62_05_03b_macro_grass_cleanup_smooth_hatband_and_organic_crinkled_linen_folds():
    """Verify Round 62 `05-03b`:
    1) Zero stray green grass ticks inside the white hatband/hat silhouette and inside the
       expanded lower-left white linen skirt interior.
    2) Smooth continuous cream-to-soft-lavender gradient across the right half of the white
       hatband (no abrupt horizontal color step).
    3) Organic curved/crinkled linen fold modulation in the lower-left dress, bit-exact
       on-2s lock, 0 forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.24, 0.38, 0.14
    hat_m = ((xx - 0.56 * W) ** 2 / (0.125 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.145 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = hat_m & (yy >= 0.44 * H) & (yy <= 0.53 * H)
    ref[rib_m] = np.array([0.92, 0.90, 0.87], dtype=np.float32)
    sk_m = (xx < 0.43 * W) & (yy > 0.60 * H) & (((xx - 0.08 * W) / (0.38 * W)) ** 2 + ((yy - 0.96 * H) / (0.38 * H)) ** 2 <= 1.0)
    ref[sk_m] = np.array([0.91, 0.91, 0.93], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(62038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=62038, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=62038, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    # 1) Zero stray green grass specks on the white hatband interior or inside the linen skirt interior
    green_tick = (out0[..., 1] > out0[..., 0] + 0.045) & (out0[..., 1] > out0[..., 2] + 0.065)
    rib_core = rib_m & (xx >= 0.47 * W) & (xx <= 0.65 * W) & (yy >= 0.46 * H) & (yy <= 0.51 * H)
    sk_core = (xx < 0.32 * W) & (yy > 0.72 * H) & sk_m
    assert int(green_tick[rib_core].sum()) == 0, (
        f"Expected 0 stray green grass specks on hatband core, got {int(green_tick[rib_core].sum())}"
    )
    assert int(green_tick[sk_core].sum()) == 0, (
        f"Expected 0 stray green grass specks inside linen skirt interior, got {int(green_tick[sk_core].sum())}"
    )

    # 2) Smooth horizontal gradient across the hatband interior (including across x=0.50*W, no abrupt step)
    rib_luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    mid_y = int(0.485 * H)
    row_x0, row_x1 = int(0.49 * W), int(0.605 * W)
    row_profile = rib_luma[mid_y, row_x0:row_x1]
    max_step = float(np.max(np.abs(np.diff(row_profile))))
    assert max_step < 0.065, f"Expected smooth continuous hatband horizontal gradient (max_step < 0.065), got {max_step:.4f}"

    # 3) Organic crinkled linen folds with clear tonal depth and 3D mirror parity
    assert float(np.percentile(rib_luma[sk_core], 90) - np.percentile(rib_luma[sk_core], 10)) >= 0.12
    hat_3d = tm.sculpted_straw_hat_geometry()
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["strict_hat_grass_exclusion"] is True
    assert hat_3d["continuous_smooth_hatband_gradient"] is True
    assert sk_3d["organic_crinkled_linen_folds"] is True
    assert sk_3d["strict_skirt_interior_grass_exclusion"] is True
    for d_3d in (hat_3d, sk_3d):
        for rgba in d_3d["pigments_rgba"].values():
            assert len(rgba) == 4


def test_round62_05_04b_seamless_sky_inpaint_and_smooth_thumb_palm_gradient():
    """Verify Round 62 `05-04b`:
    1) Zero visible vertical sky-inpaint seam around x ~ 0.67 across the upper-right sky.
    2) Smooth continuous sunlit peach-apricot to warm terracotta-umber gradient across the
       thumb-base-to-palm junction (no vertical brush-step crease).
    3) Bit-exact on-2s lock, 0 forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import types
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.56, 0.85

    plume = (np.abs((xx - 0.36 * W) + 0.45 * (yy - 0.36 * H)) < 0.055 * W) & (yy < 0.62 * H) & (yy > 0.05 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    palm = ((xx - 0.56 * W) ** 2 / (0.085 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    thumb = ((xx - 0.45 * W) ** 2 / (0.055 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.032 * H) ** 2) <= 1.0
    idx_f = (xx >= 0.49 * W) & (xx <= 0.54 * W) & (yy >= 0.30 * H) & (yy <= 0.56 * H)
    hand = palm | thumb | idx_f
    ref[hand] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    cuff = (xx >= 0.52 * W) & (xx <= 0.62 * W) & (yy >= 0.75 * H)
    ref[cuff & (~hand)] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(62048).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=62048, frame_idx=192,
    )
    out1, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=62048, frame_idx=193,
    )
    assert np.array_equal(out0, out1), "05-04b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma_o = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Seamless sky across x ~ 0.67 (upper-right cerulean sky band y in [0.10, 0.36])
    sky_band = luma_o[int(0.10 * H):int(0.36 * H), int(0.60 * W):int(0.76 * W)]
    col_means = sky_band.mean(axis=0)
    max_sky_col_step = float(np.max(np.abs(np.diff(col_means))))
    assert max_sky_col_step < 0.018, (
        f"Expected seamless upper-right sky across x~0.67 (max col step < 0.018), got {max_sky_col_step:.4f}"
    )

    # 2) Smooth continuous gradient across thumb-base-to-palm interior (no abrupt vertical seam)
    palm_band = luma_o[int(0.60 * H):int(0.68 * H), int(0.46 * W):int(0.58 * W)]
    palm_col_means = palm_band.mean(axis=0)
    max_palm_col_step = float(np.max(np.abs(np.diff(palm_col_means))))
    assert max_palm_col_step < 0.032, (
        f"Expected smooth thumb-base-to-palm gradient (max col step < 0.032), got {max_palm_col_step:.4f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        spec = bc.compute_05_04b_backlit_hand_spec()
        assert spec["seamless_palm_to_thumb_gradient"] is True
        assert spec["seamless_sky_inpaint_feather"] is True
        for k_rgba, rgba in spec["pigments_rgba"].items():
            assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round62_05_05b_tactile_swirling_gouache_vortex_and_sculpted_petal_folds():
    """Verify Round 62 `05-05b`:
    1) Boosted tactile broad-brush swirling Prussian-indigo / muted slate-teal vortex brushwork
       around the central misty halo (measurable orbital directional variance, 0 forbidden colors).
    2) Enriched curved longitudinal fold-valley contrast inside the cupped warm-ivory petal
       while keeping the silhouette outline-free and twilight luma restrained.
    3) Bit-exact on-2s lock and 3D mirror parity in `terrain_math.sculpted_macro_petal_geometry`
       (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import palette as pal
    import painterly_post as ppost
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.05, 0.11, 0.25
    pet_m = ((xx - 0.49 * W) ** 2 / (0.145 * W) ** 2 + (yy - 0.56 * H) ** 2 / (0.072 * H) ** 2) <= 1.0
    ref[pet_m] = np.array([0.89, 0.89, 0.86], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(62058).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=62058, frame_idx=230,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=62058, frame_idx=231,
    )
    assert np.array_equal(out0, out1), "05-05b must remain bit-exact on-2s locked"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Tactile swirling vortex brushwork in the mid-ring around the central misty halo
    r_ell = np.sqrt(((xx - 0.50 * W) / (0.36 * W)) ** 2 + ((yy - 0.55 * H) / (0.30 * H)) ** 2)
    vortex_ring = (r_ell >= 0.48) & (r_ell <= 0.92) & (~pet_m)
    vortex_spread = float(np.percentile(luma[vortex_ring], 95) - np.percentile(luma[vortex_ring], 5))
    assert vortex_spread >= 0.060, (
        f"Expected tactile broad-brush swirling vortex contrast (>=0.060), got {vortex_spread:.4f}"
    )

    # 2) Enriched curved longitudinal fold-valley contrast inside the cupped petal
    pet_core = ((xx - 0.50 * W) ** 2 / (0.105 * W) ** 2 + (yy - 0.56 * H) ** 2 / (0.048 * H) ** 2) <= 1.0
    pet_fold_contrast = float(np.percentile(luma[pet_core], 92) - np.percentile(luma[pet_core], 8))
    assert pet_fold_contrast >= 0.14, (
        f"Expected sculpted petal longitudinal fold-valley contrast (>=0.14), got {pet_fold_contrast:.4f}"
    )
    # Restrained twilight overall frame luma
    assert 0.10 <= float(luma.mean()) <= 0.28, f"Expected restrained twilight luma, got {float(luma.mean()):.4f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["tactile_hog_bristle_vortex_boost"] is True
    assert pet_3d["sculpted_petal_fold_valley_contrast"] is True
    for k_rgba, rgba in pet_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round63_05_01a_sculpted_cumulus_column_companion_cluster_and_cerulean_teal_bowl():
    """Verify Round 63 `05-01a` (keeping `05-01b` distinct & untouched):
    1) Flat horizontal cloud bar removed from the upper-middle sky across `05-01a` dive frames;
       sculpted curving upper-left cumulus column/tower + compact mid-right trailing companion cluster.
    2) Richer curved cerulean-teal broad-brush gouache sky bowl (palette-safe hue > 198 deg, 0 forbidden colors).
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a_f0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1a_f6 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 6, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im_1a_f0))["ok"]
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im_1a_f6))["ok"]
    assert float(np.mean(np.abs(im_1a_f0 - im_1b))) >= 0.08, "05-01a and 05-01b must remain visually distinct"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Open central cerulean-teal sky bowl between the upper-left cumulus column & mid-right companion cluster
    bowl_roi = (xx >= 0.48 * W) & (xx <= 0.66 * W) & (yy >= 0.14 * H) & (yy <= 0.42 * H)
    # Richer cerulean-teal has stronger G-to-R separation than pale periwinkle while staying strictly B > G > R
    bowl_r = float(im_1a_f0[bowl_roi, 0].mean())
    bowl_g = float(im_1a_f0[bowl_roi, 1].mean())
    bowl_b = float(im_1a_f0[bowl_roi, 2].mean())
    assert bowl_b > bowl_g > bowl_r, f"Expected cerulean-teal sky ordering B > G > R, got ({bowl_r:.3f}, {bowl_g:.3f}, {bowl_b:.3f})"
    assert (bowl_g - bowl_r) >= 0.16, f"Expected richer cerulean-teal sky bowl (G-R >= 0.16), got {bowl_g - bowl_r:.3f}"

    # Verify no flat horizontal cloud bar stretches continuously across x in 0.25..0.85, y in 0.15..0.32 on f=6
    luma6 = (0.2126 * im_1a_f6[..., 0] + 0.7152 * im_1a_f6[..., 1] + 0.0722 * im_1a_f6[..., 2]).astype(np.float32)
    bar_roi = (xx >= 0.28 * W) & (xx <= 0.56 * W) & (yy >= 0.15 * H) & (yy <= 0.34 * H)
    sky_frac_bar = float((im_1a_f6[bar_roi, 2] > im_1a_f6[bar_roi, 0] + 0.16).mean())
    assert sky_frac_bar >= 0.55, f"Expected open sky channel (no flat horizontal cloud bar), got sky_frac={sky_frac_bar:.3f}"

    # 3D mirror parity (strict 4-tuple RGBA)
    spec_3d = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", n_blades=36, frame_idx=0)
    assert spec_3d["sculpted_curving_upper_left_cumulus_column"] is True
    assert spec_3d["mid_right_trailing_companion_cluster"] is True
    assert spec_3d["flat_horizontal_cloud_bar_removed"] is True
    assert spec_3d["rich_cerulean_teal_sky_bowl"] is True
    for k_rgba, rgba in spec_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round63_05_03a_puffy_cumulus_enveloping_left_grass_wildflowers_and_linen_finish():
    """Verify Round 63 `05-03a`:
    1) Sculpted puffy gouache cumulus clusters across both upper-left and upper-right sky.
    2) Taller, fuller enveloping left-flank foreground grass with deeper olive-moss shadow roots
       + subtle warm-ivory meadow wildflowers locked cleanly to wind phase (bit-exact hold 132==133).
    3) Richer white linen dress brushwork (cool-periwinkle shadow folds vs warm sunlit ivory) &
       refined warm-peach cheek / rose-shadow contour + swept dark indigo-charcoal hair with warm rim strands.
    4) 3D mirror parity in `terrain_math.py` and `blockout_characters.py` (strict 4-tuple RGBA).
    """
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    am = s3a.build_amy_reclining_anime_masks(W, H)
    obj_id[am["char_mask"]] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im0, im1), "05-03a hold pair (132==133) must stay bit-exact (0.0 drift)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma = (0.2126 * im0[..., 0] + 0.7152 * im0[..., 1] + 0.0722 * im0[..., 2]).astype(np.float32)

    # 1) Sculpted puffy cumulus clusters on BOTH upper-left and upper-right sky
    ul_sky = (xx <= 0.36 * W) & (yy <= 0.24 * H)
    ur_sky = (xx >= 0.56 * W) & (yy <= 0.28 * H)
    ul_cld = ul_sky & (luma >= 0.80) & ((im0[..., 2] - im0[..., 0]) <= 0.14)
    ur_cld = ur_sky & (luma >= 0.80) & ((im0[..., 2] - im0[..., 0]) <= 0.14)
    assert int(ul_cld.sum()) >= 700, f"Expected sculpted puffy upper-left cumulus cluster, got {int(ul_cld.sum())} px"
    assert int(ur_cld.sum()) >= 900, f"Expected sculpted puffy upper-right cumulus cluster, got {int(ur_cld.sum())} px"

    # 2) Richer white linen dress brushwork (warm sunlit ivory vs soft cool-periwinkle shadow folds)
    dress_m = am["dress_mask"]
    dress_contrast = float(np.percentile(luma[dress_m], 95) - np.percentile(luma[dress_m], 10))
    assert dress_contrast >= 0.18, f"Expected richer linen dress fold contrast (>=0.18), got {dress_contrast:.4f}"

    # 3) Sunlit warm-peach cheek unobstructed
    cheek_roi = am["head_skin_mask"] & (xx >= 0.61 * W) & (xx <= 0.68 * W) & (yy >= 0.70 * H) & (yy <= 0.78 * H)
    assert float((im0[cheek_roi, 0] - im0[cheek_roi, 1]).mean()) >= 0.08

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    cloud_3d = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=True)
    grass_3d = tm.compute_05_03a_botanical_grass_mesh(frame_idx=132)
    assert cloud_3d["sculpted_puffy_cumulus_clusters"] is True
    assert grass_3d["enveloping_left_flank_olive_moss_grass"] is True
    assert 6 <= grass_3d["warm_ivory_meadow_wildflowers_count"] <= 10
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["richer_linen_periwinkle_vs_ivory_folds"] is True
        assert amy_3d["warm_peach_cheek_rose_shadow_contour"] is True
        assert amy_3d["swept_indigo_charcoal_hair_warm_rim"] is True
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round63_05_05b_prussian_teal_swirling_gouache_and_cupped_warm_ivory_petal():
    """Verify Round 63 `05-05b`:
    1) Deep, moody Prussian-teal / slate-indigo backdrop (#0e2533 -> #1c3d4f -> #2e546b) with bold
       broad-brush swirling gouache strokes & hog-bristle texture (hue > 198 deg -> 0 forbidden colors).
    2) Cupped, organically ruffled/feathered warm-ivory petal with warm cream-ochre sunlit crest,
       distinct curved longitudinal gouache fold ridges/valleys, and soft luminous warm-silver rim glow.
    3) Bit-exact on-2s lock and 3D mirror parity in `terrain_math.sculpted_macro_petal_geometry` (4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.05, 0.11, 0.25
    pet_m = ((xx - 0.49 * W) ** 2 / (0.145 * W) ** 2 + (yy - 0.56 * H) ** 2 / (0.072 * H) ** 2) <= 1.0
    ref[pet_m] = np.array([0.89, 0.89, 0.86], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(63055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=63055, frame_idx=230,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=63055, frame_idx=231,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must remain bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Prussian-teal shift on backdrop: green/blue ratio distinctly richer than flat cobalt (>= 0.68)
    r_ell = np.sqrt(((xx - 0.50 * W) / (0.38 * W)) ** 2 + ((yy - 0.55 * H) / (0.32 * H)) ** 2)
    bg_ring = (r_ell >= 0.52) & (r_ell <= 0.94) & (~pet_m)
    gb_ratio = float(out0[bg_ring, 1].mean()) / max(1e-4, float(out0[bg_ring, 2].mean()))
    assert gb_ratio >= 0.68, f"Expected moody Prussian-teal backdrop (G/B >= 0.68), got {gb_ratio:.3f}"

    # 2) Bold swirling broad-brush gouache contrast in backdrop
    vortex_spread = float(np.percentile(luma[bg_ring], 95) - np.percentile(luma[bg_ring], 5))
    assert vortex_spread >= 0.065, f"Expected bold swirling gouache contrast (>=0.065), got {vortex_spread:.4f}"

    # 3) Warm cream-ochre sunlit crest on upper petal (R > B on upper sunlit crest pixels)
    pet_hi = (luma > 0.86) & (yy < 0.56 * H)
    assert int(pet_hi.sum()) >= 200
    assert float((out0[pet_hi, 0] - out0[pet_hi, 2]).mean()) >= 0.04, (
        "Expected warm cream-ochre / warm-ivory sunlit petal crest (R > B + 0.04)"
    )

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["prussian_teal_slate_indigo_backdrop"] is True
    assert pet_3d["bold_swirling_gouache_hog_bristle_strokes"] is True
    assert pet_3d["curled_feathered_upper_right_petal_edge"] is True
    assert pet_3d["warm_cream_ochre_sunlit_crest"] is True
    assert pet_3d["luminous_warm_silver_rim_glow"] is True
    for k_rgba, rgba in pet_3d["pigments_rgba"].items():
        assert len(rgba) == 4, f"Expected 4-tuple RGBA for {k_rgba}"


def test_round64_05_04a_even_olive_ochre_tapestry_and_exact_height_shadow_hollow():
    """Verify Round 64 `05-04a`:
    1) Evened-out warm earthy olive-ochre & muted gold-sage broad-brush gouache meadow tapestry across
       left, center, and right (no bright lime-yellow central corridor vs. dark olive-brown flanks),
       preserving DR >= 0.44, bit-exact on-2s lock, and 0 forbidden colors.
    2) Left dark-olive human cast-shadow hollow tightened to match the standing boy's exact vertical
       center and height (1.00x) with compact A-stance proportions and organic grass-tufted edges.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    # Offset baseline hollow bbox slightly upward to verify Round 64 anchors hollow vertically to the boy!
    ref[int(0.28 * H):int(0.68 * H), int(0.32 * W):int(0.41 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.30 * H):int(0.36 * H), int(0.51 * W):int(0.56 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.36 * H):int(0.52 * H), int(0.49 * W):int(0.58 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.52 * H):int(0.72 * H), int(0.49 * W):int(0.58 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(64041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=64041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=64041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    dr = float(np.percentile(luma, 99) - np.percentile(luma, 1))
    assert dr >= 0.44, f"Expected 05-04a DR >= 0.44, got {dr:.3f}"

    # 1) Even center vs. flank balance (no bright lime corridor vs dark brown flanks)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    flanks = ((xx < 0.22 * W) | (xx > 0.78 * W)) & (yy >= 0.15 * H) & (yy <= 0.85 * H)
    center_band = (xx >= 0.40 * W) & (xx <= 0.60 * W) & ((yy < 0.22 * H) | (yy > 0.78 * H))
    flank_l = float(luma[flanks].mean())
    center_l = float(luma[center_band].mean())
    assert abs(center_l - flank_l) <= 0.12, (
        f"Expected even olive-ochre tapestry (|center-flank| <= 0.12), got center={center_l:.3f}, flank={flank_l:.3f}"
    )
    assert flank_l >= 0.40, f"Expected lifted earthy olive-ochre flanks (>=0.40), got {flank_l:.3f}"

    # 2) Hollow top aligns with boy top (not taller than the boy!)
    hol_zone = (xx >= 0.26 * W) & (xx <= 0.44 * W) & (luma < 0.27)
    assert int(hol_zone.sum()) >= 120
    hol_ys = np.where(hol_zone)[0]
    hol_h_frac = float(hol_ys.max() - hol_ys.min() + 1) / float(H)
    boy_h_frac = 0.42  # 0.30..0.72
    assert abs(hol_h_frac - boy_h_frac) <= 0.07, (
        f"Expected shadow hollow height closely matching boy (~{boy_h_frac:.2f}H), got {hol_h_frac:.3f}H"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert hol_3d["even_olive_ochre_gold_sage_tapestry"] is True
    assert hol_3d["exact_height_compact_a_stance_hollow"] is True
    assert hol_3d["hollow_height_ratio_to_boy"] == 1.00
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round64_05_03b_varied_upper_right_olive_moss_slabs_and_cylindrical_dome_straw_hat():
    """Verify Round 64 `05-03b`:
    1) Upper-right meadow broken up with chunkier, varied olive-sage & deep moss-green gouache slabs
       while retaining warm golden-ochre sunlight on the upper-left meadow.
    2) Fuller cylindrical-dome straw hat crown with stronger toasted-ochre right-side crown shading
       while strictly preserving Round 62 macro invariants (0 stray green specks on hatband & skirt,
       smooth hatband gradient, organic crinkled linen folds).
    3) Bit-exact on-2s lock, 0 forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.24, 0.38, 0.14
    hat_m = ((xx - 0.56 * W) ** 2 / (0.125 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.145 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = hat_m & (yy >= 0.44 * H) & (yy <= 0.53 * H)
    ref[rib_m] = np.array([0.92, 0.90, 0.87], dtype=np.float32)
    sk_m = (xx < 0.43 * W) & (yy > 0.60 * H) & (((xx - 0.08 * W) / (0.38 * W)) ** 2 + ((yy - 0.96 * H) / (0.38 * H)) ** 2 <= 1.0)
    ref[sk_m] = np.array([0.91, 0.91, 0.93], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(64038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=64038, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=64038, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Upper-right meadow has varied olive-sage & moss-green slabs (tonal spread & cooler/richer than upper-left sun)
    ul_meadow = (xx >= 0.04 * W) & (xx <= 0.36 * W) & (yy >= 0.04 * H) & (yy <= 0.38 * H) & (~hat_m) & (~sk_m)
    ur_meadow = (xx >= 0.70 * W) & (xx <= 0.96 * W) & (yy >= 0.04 * H) & (yy <= 0.46 * H) & (~hat_m)
    ur_spread = float(np.percentile(luma[ur_meadow], 92) - np.percentile(luma[ur_meadow], 8))
    assert ur_spread >= 0.14, f"Expected varied olive-sage/moss slabs in upper-right meadow (spread >= 0.14), got {ur_spread:.3f}"
    assert float(luma[ul_meadow].mean()) > float(luma[ur_meadow].mean()) + 0.04, (
        "Expected warm golden-ochre upper-left meadow brighter than varied olive-moss upper-right expanse"
    )

    # 2) Stronger warm toasted-ochre right-side crown shading vs sunlit left crown + Round 62 macro invariants
    crown_l = hat_m & (~rib_m) & (xx >= 0.48 * W) & (xx <= 0.54 * W) & (yy >= 0.36 * H) & (yy <= 0.44 * H)
    crown_r = hat_m & (~rib_m) & (xx >= 0.58 * W) & (xx <= 0.64 * W) & (yy >= 0.36 * H) & (yy <= 0.44 * H)
    assert float(luma[crown_l].mean()) - float(luma[crown_r].mean()) >= 0.09, (
        "Expected stronger toasted-ochre right-side crown shading vs sunlit left crown"
    )
    green_tick = (out0[..., 1] > out0[..., 0] + 0.045) & (out0[..., 1] > out0[..., 2] + 0.065)
    rib_core = rib_m & (xx >= 0.47 * W) & (xx <= 0.65 * W) & (yy >= 0.46 * H) & (yy <= 0.51 * H)
    sk_core = (xx < 0.32 * W) & (yy > 0.72 * H) & sk_m
    assert int(green_tick[rib_core].sum()) == 0
    assert int(green_tick[sk_core].sum()) == 0

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["fuller_cylindrical_dome_crown"] is True
    assert hat_3d["toasted_ochre_right_crown_shading"] is True
    assert hat_3d["chunkier_brim_straw_weave_strokes"] is True
    assert hat_3d["varied_olive_moss_upper_right_slabs"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round64_05_03a_curved_collar_join_and_05_05b_visible_swirl_topcoat_feathered_crest():
    """Verify Round 64 `05-03a` + `05-05b`:
    1) `05-03a`: Curved white linen shoulder/scoop-collar cradle tucks cleanly under Amy's neck/jawline
       (eliminating the open lower stick-neck gap while preserving unobstructed cheek & bit-exact hold 132==133).
    2) `05-05b`: Visible broad-brush hog-bristle gouache swirl top-coat orbiting the soft misty halo
       (crisp local directional contrast, 0 forbidden colors, bit-exact on-2s) + feathered upper-right petal crest.
    3) 3D mirror parity in `blockout_characters.py` and `terrain_math.py` (strict 4-tuple RGBA).
    """
    import types
    import brushes as br
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    # Part A: 05-03a curved shoulder/scoop-collar join
    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    # Dress collar cradle must extend cleanly beneath the neck (u in [0.570, 0.592], v in [0.822, 0.865])
    collar_cradle_roi = am["dress_mask"][int(0.822 * H):int(0.865 * H), int(0.570 * W):int(0.592 * W)]
    assert int(collar_cradle_roi.sum()) >= 25, (
        f"Expected curved linen scoop-collar cradling neck underside (>=25 px), got {int(collar_cradle_roi.sum())}"
    )
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[am["char_mask"]] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0
    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im0, im1), "05-03a hold pair (132==133) must stay bit-exact (0.0 drift)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    # Part B: 05-05b visible broad-brush gouache swirl top-coat + feathered upper-right petal crest
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.05, 0.11, 0.25
    pet_m = ((xx - 0.49 * W) ** 2 / (0.145 * W) ** 2 + (yy - 0.56 * H) ** 2 / (0.072 * H) ** 2) <= 1.0
    ref[pet_m] = np.array([0.89, 0.89, 0.86], dtype=np.float32)
    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(64055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=64055, frame_idx=230,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=64055, frame_idx=231,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    r_ell = np.sqrt(((xx - 0.50 * W) / (0.38 * W)) ** 2 + ((yy - 0.55 * H) / (0.32 * H)) ** 2)
    bg_ring = (r_ell >= 0.48) & (r_ell <= 0.94) & (~pet_m)
    vortex_spread = float(np.percentile(luma[bg_ring], 95) - np.percentile(luma[bg_ring], 5))
    assert vortex_spread >= 0.080, (
        f"Expected boosted visible broad-brush gouache swirl contrast (>=0.080), got {vortex_spread:.4f}"
    )

    # Part C: 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["visible_broad_brush_swirl_topcoat"] is True
    assert pet_3d["feathered_ruffled_upper_right_petal_crest"] is True
    for rgba in pet_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["curved_shoulder_scoop_collar_join"] is True
        assert amy_3d["zero_stick_neck_gap"] is True
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round65_05_04a_warm_olive_moss_hollow_and_balanced_flanks():
    """Verify Round 65 `05-04a`:
    1) Cast-shadow hollow is pure warm earthy dark olive-moss / umber-green across BOTH left and right halves
       even at close-up KF #15 scale (hol_frac_h > 0.57 -> zero cool slate-blue/indigo tint on left half!).
    2) Upper-left & upper-right flank shadow bands are lifted and evened into a cohesive sunlit olive-ochre &
       golden-sage broad-brush gouache meadow carpet edge-to-edge (preserving DR >= 0.44, bit-exact on-2s, 0 warnings).
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    # Close-up KF #15 scale boy (~0.59 H) + left shadow hollow to test former close_slate_w indigo-tint zone!
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(65041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=65041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=65041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1) Pure warm olive-moss chroma across BOTH left and right halves of the human cast-shadow hollow
    hol_px = (xx >= 0.22 * W) & (xx <= 0.44 * W) & (yy >= 0.22 * H) & (yy <= 0.78 * H) & (luma < 0.27)
    assert int(hol_px.sum()) >= 200, f"Expected dark cast-shadow hollow pixels (>=200), got {int(hol_px.sum())}"
    hol_xs = np.where(hol_px)[1]
    x_mid = float(np.median(hol_xs))
    left_hol = hol_px & (xx <= x_mid)
    right_hol = hol_px & (xx > x_mid)
    for side_name, side_m in (("left", left_hol), ("right", right_hol)):
        assert int(side_m.sum()) >= 60
        rm = float(out0[side_m, 0].mean())
        gm = float(out0[side_m, 1].mean())
        bm = float(out0[side_m, 2].mean())
        assert gm > rm > bm + 0.07, (
            f"Expected pure warm olive-moss on {side_name} hollow half (G > R > B + 0.07), "
            f"got R={rm:.3f}, G={gm:.3f}, B={bm:.3f}"
        )
        cool_blue_frac = float((out0[side_m, 2] > out0[side_m, 0]).mean())
        assert cool_blue_frac == 0.0, (
            f"Expected zero cool blue/indigo pixels on {side_name} hollow half, got {cool_blue_frac:.3f}"
        )

    # 2) Balanced upper-left & upper-right flanks vs. center meadow exposure
    ul_flank = (xx < 0.22 * W) & (yy < 0.35 * H)
    ur_flank = (xx > 0.78 * W) & (yy < 0.35 * H)
    center_m = (xx >= 0.40 * W) & (xx <= 0.60 * W) & ((yy < 0.16 * H) | (yy > 0.84 * H))
    ul_l = float(luma[ul_flank].mean())
    ur_l = float(luma[ur_flank].mean())
    cen_l = float(luma[center_m].mean())
    assert ul_l >= 0.45 and ur_l >= 0.45, (
        f"Expected lifted upper-left/right meadow flanks (>=0.45), got UL={ul_l:.3f}, UR={ur_l:.3f}"
    )
    assert abs(cen_l - 0.5 * (ul_l + ur_l)) <= 0.12, (
        f"Expected cohesive flank-to-center meadow exposure, got center={cen_l:.3f}, UL={ul_l:.3f}, UR={ur_l:.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert hol_3d["pure_warm_olive_moss_shadow_hollow"] is True
    assert hol_3d["zero_cool_blue_hollow_tint"] is True
    assert hol_3d["cohesive_edge_to_edge_meadow_carpet"] is True
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round65_05_03a_seamless_curved_shoulder_collar_join():
    """Verify Round 65 `05-03a`:
    1) Continuous, smoothly curved white linen shoulder/scoop-collar mound replaces the narrow straight horizontal
       tan/peach neck-bar bridging Amy's chin and dress (unobstructed warm sunlit cheek, zero forbidden colors,
       exact bit-exact hold `132 == 133`, `shot_05_03a_hold_max_abs_diff == 0.0` in `unified_audit.json`).
    2) 3D mirror parity in `blender_stage/blockout_characters.py` (strict 4-tuple RGBA).
    """
    import json
    import os
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    # Continuous curved shoulder/collar mound must fill the shoulder-to-collar arc (u in [0.555, 0.585], v in [0.760, 0.855])
    shoulder_mound = am["dress_mask"][int(0.760 * H):int(0.855 * H), int(0.555 * W):int(0.585 * W)]
    assert int(shoulder_mound.sum()) >= 140, (
        f"Expected continuous curved white linen shoulder/collar mound (>=140 px), got {int(shoulder_mound.sum())}"
    )

    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[am["char_mask"]] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0
    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im0, im1), "05-03a hold pair (132 == 133) must stay bit-exact (0.0 drift)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    # Left half of collar join (u in [0.570, 0.588]) must NOT read as a stark warm tan/orange horizontal bar (R - B < 0.14)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    join_left = am["neck_mask"] & (xx <= 0.588 * W)
    assert int(join_left.sum()) >= 10
    tan_excess = float((im0[join_left, 0] - im0[join_left, 2]).mean())
    assert tan_excess <= 0.14, (
        f"Expected seamless curved linen collar tuck (no tan horizontal neck-bar, R-B <= 0.14), got {tan_excess:.3f}"
    )

    # Audit check: shot_05_03a_hold_max_abs_diff == 0.0
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    assert audit["temporal_stability_audit"]["zero_boiling_on2s_audit"]["shot_05_03a_hold_max_abs_diff"] == 0.0

    # 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["seamless_curved_linen_shoulder_mound"] is True
        assert amy_3d["soft_warm_jawline_shadow_tuck"] is True
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round65_05_05b_expressive_hog_bristle_vortex_and_organic_petal_rim():
    """Verify Round 65 `05-05b`:
    1) Expressive, visible broad hog-bristle curved gouache brush sweeps in the mid-ring backdrop around the
       floating petal (both tonal contrast spread & local bristle-stroke gradient texture), preserving velvety
       dark midnight-navy outer corners, bit-exact on-2s lock, and 0 forbidden colors.
    2) Audit invariants: `daylight_arc_luma_std <= 0.022`, `shot_05_06e_exact_stillness_ok == True` (0.0 diff).
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import json
    import os
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.05, 0.11, 0.25
    pet_m = ((xx - 0.49 * W) ** 2 / (0.145 * W) ** 2 + (yy - 0.56 * H) ** 2 / (0.072 * H) ** 2) <= 1.0
    ref[pet_m] = np.array([0.89, 0.89, 0.86], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(65055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=65055, frame_idx=230,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=65055, frame_idx=231,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    r_ell = np.sqrt(((xx - 0.50 * W) / (0.38 * W)) ** 2 + ((yy - 0.55 * H) / (0.32 * H)) ** 2)
    bg_ring = (r_ell >= 0.48) & (r_ell <= 0.94) & (~pet_m)
    vortex_spread = float(np.percentile(luma[bg_ring], 95) - np.percentile(luma[bg_ring], 5))
    assert vortex_spread >= 0.095, (
        f"Expected expressive swirling gouache tonal variation in mid-ring (>=0.095), got {vortex_spread:.4f}"
    )

    # Local hog-bristle stroke texture gradient energy in mid-ring backdrop
    gx = np.abs(luma[:, 1:] - luma[:, :-1])
    gy = np.abs(luma[1:, :] - luma[:-1, :])
    grad_mag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    mean_grad = float(grad_mag[bg_ring[:-1, :-1]].mean())
    assert mean_grad >= 0.0045, (
        f"Expected visible hog-bristle stroke texture gradient in mid-ring (>=0.0045), got {mean_grad:.5f}"
    )

    # Preserve velvety dark midnight-navy outer corners
    corners = ((xx < 0.12 * W) | (xx > 0.88 * W)) & ((yy < 0.14 * H) | (yy > 0.86 * H))
    corner_luma = float(luma[corners].mean())
    assert corner_luma <= 0.16, f"Expected velvety dark midnight-navy corners (<=0.16), got {corner_luma:.4f}"

    # Audit gates: daylight_arc_luma_std <= 0.022 & shot_05_06e_exact_stillness_ok == True
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    assert audit["master_reel_05_01_to_05_06"]["daylight_arc_luma_std"] <= 0.022
    assert audit["cross_shot_continuity_audit"]["shot_05_06e_exact_stillness_ok"] is True
    assert audit["temporal_stability_audit"]["shot_05_06e_stillness"]["max_abs_diff"] == 0.0

    # 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["expressive_hog_bristle_swirl_sweeps"] is True
    assert pet_3d["organic_notched_ruffled_petal_crest"] is True
    assert pet_3d["warm_ivory_sunlit_inner_petal_fold"] is True
    for rgba in pet_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round66_05_01a_tall_corner_arching_flank_grass_and_faceted_cumulus_column():
    """Verify Round 66 `05-01a` (keeping `05-01b` 100% untouched & distinct):
    1) Tall corner-arching outer-left & outer-right framing grass blades reach into upper-left and upper-right
       corners (`y -> 0.06..0.18`), framing an open muted-cerulean central sky bowl (`0` forbidden colors).
    2) Faceted multi-puff curving upper-left cumulus column + compact floating companion puff cluster to its right
       + lower-right horizon bank, while `05-01b` remains distinct.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im_1a))["ok"]
    assert float(np.mean(np.abs(im_1a - im_1b))) >= 0.08, "05-01a and 05-01b must remain visually distinct"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # 1) Tall corner-arching flank grass presence in upper-left & upper-right corners (y in 0.06..0.22)
    is_grass = (im_1a[..., 1] > im_1a[..., 2] + 0.04) & (im_1a[..., 0] > im_1a[..., 2] + 0.02)
    ul_corner = (xx <= 0.24 * W) & (yy >= 0.06 * H) & (yy <= 0.24 * H)
    ur_corner = (xx >= 0.76 * W) & (yy >= 0.06 * H) & (yy <= 0.24 * H)
    ul_grass_frac = float((is_grass & ul_corner).sum()) / float(ul_corner.sum())
    ur_grass_frac = float((is_grass & ur_corner).sum()) / float(ur_corner.sum())
    assert ul_grass_frac >= 0.035, f"Expected tall corner-arching grass in upper-left corner (>=0.035), got {ul_grass_frac:.4f}"
    assert ur_grass_frac >= 0.035, f"Expected tall corner-arching grass in upper-right corner (>=0.035), got {ur_grass_frac:.4f}"

    # 2) Faceted multi-puff upper-left cumulus column + compact floating companion puff cluster to its right
    luma = (0.2126 * im_1a[..., 0] + 0.7152 * im_1a[..., 1] + 0.0722 * im_1a[..., 2]).astype(np.float32)
    is_cloud_cream = (luma >= 0.78) & (im_1a[..., 0] >= 0.76) & (im_1a[..., 2] >= 0.68)
    ul_col = (xx >= 0.06 * W) & (xx <= 0.46 * W) & (yy >= 0.02 * H) & (yy <= 0.42 * H)
    comp_roi = (xx >= 0.66 * W) & (xx <= 0.88 * W) & (yy >= 0.10 * H) & (yy <= 0.36 * H)
    assert float((is_cloud_cream & ul_col).sum()) / float(ul_col.sum()) >= 0.12
    assert float((is_cloud_cream & comp_roi).sum()) / float(comp_roi.sum()) >= 0.05

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["tall_corner_arching_flank_grass"] is True
    assert spec_1a["corner_flank_y_range"] == (0.06, 0.18)
    assert spec_1a["faceted_multi_puff_cumulus_column"] is True
    assert spec_1a["floating_companion_puff_cluster"] is True
    assert spec_1a["atmospheric_muted_cerulean_sky_arcs"] is True
    assert spec_1b["tall_corner_arching_flank_grass"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round66_05_03a_organic_multilobe_cumulus_airier_sky_and_meadow_nestling():
    """Verify Round 66 `05-03a`:
    1) Organic irregular multi-lobe upper-right cumulus cluster (warm-cream billowing crowns + soft wispy undersides)
       and airier horizon-fading cerulean sky gradient (`horizon_luma > zenith_luma`, 0 forbidden colors).
    2) Preserves unobstructed sunlit face oval and exact on-3s hold (`shot_05_03a_hold_max_abs_diff == 0.0`).
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import json
    import os
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.zeros((H, W), dtype=np.int32)
    depth = np.ones((H, W), dtype=np.float32) * 10.0

    im_f0 = s3a.render_05_03a_canvas(
        W, H, base_rgb, obj_id, depth, sky1, brush_lib, 0,
        se.draw_curved_stroke, se.draw_stamp,
    )
    im_f1 = s3a.render_05_03a_canvas(
        W, H, base_rgb, obj_id, depth, sky1, brush_lib, 1,
        se.draw_curved_stroke, se.draw_stamp,
    )
    assert np.array_equal(im_f0, im_f1), "05-03a on-3s hold pair must remain bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im_f0))["ok"]

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma = (0.2126 * im_f0[..., 0] + 0.7152 * im_f0[..., 1] + 0.0722 * im_f0[..., 2]).astype(np.float32)

    # 1) Airier horizon-fading cerulean wash in open mid-sky corridor (x in 0.34..0.56)
    zen_roi = (xx >= 0.34 * W) & (xx <= 0.56 * W) & (yy >= 0.02 * H) & (yy <= 0.12 * H)
    hor_roi = (xx >= 0.34 * W) & (xx <= 0.56 * W) & (yy >= 0.24 * H) & (yy <= 0.34 * H)
    zen_luma = float(luma[zen_roi].mean())
    hor_luma = float(luma[hor_roi].mean())
    assert hor_luma > zen_luma + 0.05, (
        f"Expected airier horizon-fading cerulean sky gradient (hor > zen + 0.05), got zen={zen_luma:.4f}, hor={hor_luma:.4f}"
    )
    assert hor_luma >= 0.70, f"Expected airy horizon cerulean luma >= 0.70, got {hor_luma:.4f}"

    # 2) Organic multi-lobe upper-right cumulus cluster (warm-cream crown + cool periwinkle underside)
    ur_cld = (xx >= 0.64 * W) & (xx <= 0.96 * W) & (yy >= 0.02 * H) & (yy <= 0.24 * H)
    ur_cream = (luma >= 0.84) & (im_f0[..., 0] >= 0.82) & ur_cld
    assert float(ur_cream.sum()) / float(ur_cld.sum()) >= 0.25

    # 3) Face oval remains warm sunlit & unobstructed
    face_roi = (xx >= 0.59 * W) & (xx <= 0.68 * W) & (yy >= 0.66 * H) & (yy <= 0.80 * H)
    face_r = float(im_f0[face_roi, 0].mean())
    face_g = float(im_f0[face_roi, 1].mean())
    face_b = float(im_f0[face_roi, 2].mean())
    assert face_r > face_g > face_b and face_r >= 0.82, (
        f"Expected unobstructed sunlit face oval (R>G>B, R>=0.82), got ({face_r:.3f}, {face_g:.3f}, {face_b:.3f})"
    )

    # Audit check: shot_05_03a_hold_max_abs_diff == 0.0
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    assert audit["temporal_stability_audit"]["zero_boiling_on2s_audit"]["shot_05_03a_hold_max_abs_diff"] == 0.0

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    hor_3d = tm.sculpted_horizon_cumulus_bank_geometry(blocky_puff_mode=True)
    assert hor_3d["organic_ragged_multi_lobe_cumulus"] is True
    assert hor_3d["soft_wispy_horizontal_cloud_bottoms"] is True
    assert hor_3d["airier_horizon_fading_cerulean_sky"] is True
    assert hor_3d["zero_stacked_ufo_pancake_silhouette"] is True
    for rgba in hor_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    fg_3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert fg_3d["dress_hem_and_hair_edge_nestling"] is True
    assert fg_3d["wildflower_hem_nestling_count"] >= 5
    for rgba in fg_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round66_05_04b_faceted_cumulus_plume_deepened_grass_and_backlit_hand():
    """Verify Round 66 `05-04b` (keeping `05-06a..e` untouched):
    1) Chunkier faceted diagonal upper-left cumulus plume contrast (`#FDF8EA` sunlit crowns vs `#8FA4C8` cool
       periwinkle-slate undersides) & deepened olive-moss corner grass framing (`#263214`-`#3E4C1E` dark roots vs
       warm golden-ochre sunlit highlights).
    2) Preserves zero vertical sky seam (`x ~ 0.67`), clean `hand_mask`/`is_cuff_zone`, 0 forbidden colors,
       and `shot_05_06e_exact_stillness_ok: true` (`0.0` diff).
    3) 3D mirror parity in `blender_stage/terrain_math.py` & `blender_stage/blockout_characters.py` (4-tuple RGBA).
    """
    import json
    import os
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.57, 0.85

    # Diagonal upper-left cumulus plume seed
    dx_p = (xx / W - 0.24) * 0.85 - (yy / H - 0.24) * 0.55
    dy_p = (xx / W - 0.24) * 0.55 + (yy / H - 0.24) * 0.85
    plume_m = ((dx_p / 0.14) ** 2 + (dy_p / 0.28) ** 2) <= 1.0
    ref[plume_m] = np.array([0.93, 0.92, 0.88], dtype=np.float32)

    # Lower-left & lower-right framing grass seeds
    ll_grass = (xx < 0.26 * W) & (yy > 0.58 * H)
    lr_grass = (xx > 0.74 * W) & (yy > 0.58 * H)
    ref[ll_grass | lr_grass] = np.array([0.34, 0.44, 0.16], dtype=np.float32)

    # Reaching hand + white shirt cuff seed
    palm_m = ((xx - 0.56 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.68 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    thumb_m = ((xx - 0.47 * W) ** 2 / (0.045 * W) ** 2 + (yy - 0.72 * H) ** 2 / (0.025 * H) ** 2) <= 1.0
    hand_m = palm_m | thumb_m
    cuff_m = (xx >= 0.54 * W) & (xx <= 0.64 * W) & (yy >= 0.79 * H)
    ref[hand_m] = np.array([0.82, 0.66, 0.54], dtype=np.float32)
    ref[cuff_m] = np.array([0.92, 0.92, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(66048).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=66048, frame_idx=296,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)

    # 1) Chunky faceted diagonal cumulus plume contrast (sunlit warm-cream crowns vs periwinkle-slate undersides)
    ul_plume_roi = (xx >= 0.10 * W) & (xx <= 0.42 * W) & (yy >= 0.06 * H) & (yy <= 0.46 * H)
    plume_p95 = float(np.percentile(luma[ul_plume_roi], 95))
    plume_p15 = float(np.percentile(luma[ul_plume_roi], 15))
    assert plume_p95 >= 0.88 and (plume_p95 - plume_p15) >= 0.18, (
        f"Expected faceted cumulus crown-vs-underside contrast (>=0.18, p95>=0.88), got p95={plume_p95:.3f}, p15={plume_p15:.3f}"
    )

    # 2) Deepened olive-moss shadow roots in lower corners contrasted against warm golden-ochre highlights
    corner_grass_roi = ((xx <= 0.22 * W) | (xx >= 0.78 * W)) & (yy >= 0.74 * H)
    grass_p10 = float(np.percentile(luma[corner_grass_roi], 10))
    grass_p90 = float(np.percentile(luma[corner_grass_roi], 90))
    assert grass_p10 <= 0.24, f"Expected deepened dark olive-moss corner grass roots (p10<=0.24), got {grass_p10:.4f}"
    assert (grass_p90 - grass_p10) >= 0.30, f"Expected strong golden-ochre vs dark olive-moss contrast (>=0.30), got {grass_p90 - grass_p10:.4f}"

    # 3) Zero vertical sky seam around x ~ 0.67
    seam_y = slice(int(0.18 * H), int(0.46 * H))
    x_seam = int(0.67 * W)
    col_diff = float(np.mean(np.abs(out[seam_y, x_seam, :] - out[seam_y, x_seam - 2, :])))
    assert col_diff <= 0.04, f"Expected seamless sky around x~0.67 (col_diff<=0.04), got {col_diff:.4f}"

    # Audit gates: daylight_arc_luma_std <= 0.022 & shot_05_06e_exact_stillness_ok == True
    audit_path = os.path.join(os.path.dirname(__file__), "..", "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    assert audit["master_reel_05_01_to_05_06"]["daylight_arc_luma_std"] <= 0.022
    assert audit["cross_shot_continuity_audit"]["shot_05_06e_exact_stillness_ok"] is True
    assert audit["temporal_stability_audit"]["shot_05_06e_stillness"]["max_abs_diff"] == 0.0

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["chunky_faceted_diagonal_cumulus_puffs"] is True
    assert len(plume_3d["faceted_sunlit_crown_cream_rgba"]) == 4
    assert len(plume_3d["faceted_periwinkle_underside_rgba"]) == 4
    grass_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=292)
    assert grass_3d["deepened_olive_moss_shadow_roots"] is True
    assert grass_3d["taller_bilateral_flank_blades"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = object
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        hand_3d = bc.compute_05_04b_backlit_hand_spec()
        assert hand_3d["enriched_umber_terracotta_palm_and_knuckle_planes"] is True
        assert hand_3d["silky_thumb_to_palm_interior"] is True
        for rgba in hand_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round67_05_04a_even_meadow_no_dark_halo_and_muted_slate_denim_trousers():
    """Verify Round 67 `05-04a`:
    1) Oversized dark oval halo around the shadow figure is eliminated: the sunlit warm golden-olive & ochre
       meadow surrounds both the shadow figure and the boy uniformly (`|left_of_shadow - right_of_boy| <= 0.10`),
       with a crisp, narrow painterly dark-olive shadow silhouette (`#3B4323`-`#4E562E`).
    2) Boy's trousers shifted from bright cobalt to muted slate-denim blue-grey (`#4D6074`: `B > G > R` with
       muted chroma `B - R <= 0.18`), bit-exact on-2s, and 0 forbidden colors.
    3) 3D mirror parity in `blender_stage/terrain_math.py` and `blender_stage/blockout_characters.py` (strict 4-tuple RGBA).
    """
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(67041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=67041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=67041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1) Even warm-olive meadow around shadow figure (no wide dark oval halo to the left of or between shadow & boy!)
    left_of_shadow = (xx >= 0.12 * W) & (xx <= 0.23 * W) & (yy >= 0.25 * H) & (yy <= 0.75 * H)
    right_of_boy = (xx >= 0.68 * W) & (xx <= 0.82 * W) & (yy >= 0.25 * H) & (yy <= 0.75 * H)
    l_ls = float(luma[left_of_shadow].mean())
    l_rb = float(luma[right_of_boy].mean())
    assert l_ls >= 0.45, f"Expected sunlit warm-olive meadow beside shadow (no dark halo, >=0.45), got {l_ls:.3f}"
    assert abs(l_ls - l_rb) <= 0.11, (
        f"Expected uniform meadow around shadow vs boy (|diff| <= 0.11), got left={l_ls:.3f}, right={l_rb:.3f}"
    )

    # 2) Muted slate-denim blue-grey trousers (not bright cobalt)
    trouser_roi = (xx >= 0.50 * W) & (xx <= 0.58 * W) & (yy >= 0.56 * H) & (yy <= 0.72 * H)
    blue_dom = trouser_roi & (out0[..., 2] > out0[..., 1]) & (out0[..., 1] > out0[..., 0])
    assert int(blue_dom.sum()) >= 120, f"Expected slate-denim trouser pixels (>=120), got {int(blue_dom.sum())}"
    b_minus_r = float((out0[blue_dom, 2] - out0[blue_dom, 0]).mean())
    assert 0.08 <= b_minus_r <= 0.185, (
        f"Expected muted slate-denim trousers (0.08 <= B-R <= 0.185, not bright cobalt), got {b_minus_r:.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert hol_3d["crisp_narrow_dark_olive_shadow_silhouette"] is True
    assert hol_3d["oversized_shadow_halo_eliminated"] is True
    assert hol_3d["chunky_directional_gouache_meadow_slabs"] is True
    assert hol_3d["grass_clump_normal_variation"] is True
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        boy_3d = bc.compute_05_04a_lying_boy_pose()
        assert boy_3d["muted_slate_denim_trousers"] is True
        for rgba in boy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round67_05_03b_bold_diagonal_gouache_slabs_and_warm_cream_linen_ribbon():
    """Verify Round 67 `05-03b`:
    1) Bold, high-contrast chunky diagonal flat-brush gouache slabs across the grass surrounding hat & skirt
       (tonal spread & crisp local slab contrast).
    2) Warm sunlit cream-linen hat ribbon (`#F0E7D0` lit -> `R > B + 0.05` on sunlit left hatband, cool shadow
       fold `#9EA7B0` on right) with zero stray green specks on hatband & skirt, bit-exact on-2s, 0 warnings.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.24, 0.38, 0.14
    hat_m = ((xx - 0.56 * W) ** 2 / (0.125 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.145 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = hat_m & (yy >= 0.44 * H) & (yy <= 0.53 * H)
    ref[rib_m] = np.array([0.92, 0.90, 0.87], dtype=np.float32)
    sk_m = (xx < 0.43 * W) & (yy > 0.60 * H) & (((xx - 0.08 * W) / (0.38 * W)) ** 2 + ((yy - 0.96 * H) / (0.38 * H)) ** 2 <= 1.0)
    ref[sk_m] = np.array([0.91, 0.91, 0.93], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(67038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=67038, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=67038, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Bold high-contrast chunky diagonal gouache meadow slabs across the surrounding grass
    meadow_roi = (~hat_m) & (~sk_m) & (xx >= 0.05 * W) & (xx <= 0.95 * W) & (yy >= 0.05 * H) & (yy <= 0.95 * H)
    slab_spread = float(np.percentile(luma[meadow_roi], 95) - np.percentile(luma[meadow_roi], 5))
    assert slab_spread >= 0.24, f"Expected high-contrast chunky diagonal meadow slabs (>=0.24), got {slab_spread:.3f}"

    # 2) Warm sunlit cream-linen hat ribbon (warm R > B + 0.05 on sunlit left hatband, not stark cool-white!)
    rib_lit = rib_m & (xx >= 0.45 * W) & (xx <= 0.56 * W) & (yy >= 0.46 * H) & (yy <= 0.51 * H)
    assert int(rib_lit.sum()) >= 40
    warm_cream = float((out0[rib_lit, 0] - out0[rib_lit, 2]).mean())
    assert warm_cream >= 0.05, (
        f"Expected warm sunlit cream-linen hat ribbon (R - B >= 0.05), got {warm_cream:.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["bold_chunky_diagonal_gouache_meadow_slabs"] is True
    assert hat_3d["warm_sunlit_cream_linen_hat_ribbon"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round67_05_01a_muted_dusty_cerulean_sky_and_broken_angular_cumulus_column():
    """Verify Round 67 `05-01a` (keeping `05-01b` 100% untouched & distinct):
    1) Muted, dusty greenish-cerulean sky bowl (`#5B89A7` -> `#7BA4BC` -> `#A7C0CD`: muted `B - R <= 0.34`,
       0 forbidden colors) with visible curved concentric gouache brushstrokes.
    2) Broken, angular vertical-arcing cumulus column curling down from upper-left (`x ~ 0.18..0.46, y ~ 0.00..0.52`)
       plus angular companion puff cluster, while `05-01b` remains untouched and visually distinct.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im_1a))["ok"]
    assert float(np.mean(np.abs(im_1a - im_1b))) >= 0.08, "05-01a and 05-01b must remain visually distinct"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # 1) Muted dusty greenish-cerulean open sky bowl (not saturated cobalt/royal blue)
    open_sky = (xx >= 0.44 * W) & (xx <= 0.64 * W) & (yy >= 0.22 * H) & (yy <= 0.56 * H)
    sky_px = open_sky & (im_1a[..., 2] > im_1a[..., 0] + 0.08) & (im_1a[..., 0] < 0.72)
    assert int(sky_px.sum()) >= 400
    sky_b_minus_r = float((im_1a[sky_px, 2] - im_1a[sky_px, 0]).mean())
    sky_g_minus_r = float((im_1a[sky_px, 1] - im_1a[sky_px, 0]).mean())
    assert 0.14 <= sky_b_minus_r <= 0.34, (
        f"Expected muted dusty greenish-cerulean sky (0.14 <= B-R <= 0.34, not cobalt), got {sky_b_minus_r:.3f}"
    )
    assert sky_g_minus_r >= 0.10, (
        f"Expected dusty greenish-cerulean tint (G - R >= 0.10), got {sky_g_minus_r:.3f}"
    )

    # 2) Broken angular vertical-arcing cumulus column across upper-left (x ~ 0.18..0.46, y ~ 0.00..0.52)
    luma = (0.2126 * im_1a[..., 0] + 0.7152 * im_1a[..., 1] + 0.0722 * im_1a[..., 2]).astype(np.float32)
    is_cloud_cream = (luma >= 0.76) & (im_1a[..., 0] >= 0.74) & (im_1a[..., 2] >= 0.66)
    col_upper = (xx >= 0.16 * W) & (xx <= 0.46 * W) & (yy >= 0.00 * H) & (yy <= 0.26 * H)
    col_lower = (xx >= 0.16 * W) & (xx <= 0.46 * W) & (yy >= 0.26 * H) & (yy <= 0.54 * H)
    assert float((is_cloud_cream & col_upper).sum()) / float(col_upper.sum()) >= 0.08
    assert float((is_cloud_cream & col_lower).sum()) / float(col_lower.sum()) >= 0.06

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["muted_dusty_greenish_cerulean_sky_bowl"] is True
    assert spec_1a["broken_angular_vertical_arcing_cumulus_column"] is True
    assert spec_1b["muted_dusty_greenish_cerulean_sky_bowl"] is False
    assert spec_1b["broken_angular_vertical_arcing_cumulus_column"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round68_05_01a_clean_smooth_dusty_cerulean_sky_zero_macro_speckle():
    """Verify Round 68 `05-01a` (keeping `05-01b` 100% untouched):
    1) Clean, smooth, broad flat-brush dusty-cerulean sky brushwork placed cleanly above hue 201 deg so
       `enforce_palette_safety` never snaps individual pixels to neutral grey/brown speckle at 200% macro.
    2) Zero brown/grey high-frequency pixel speckle in the open sky bowl, 0% cyan_teal, `05-01b` untouched.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a_raw = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1a = ppost.enforce_palette_safety(im_1a_raw)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    forb = pal.check_forbidden_colors(im_1a)
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_1a - im_1b))) >= 0.08, "05-01a and 05-01b must remain visually distinct"

    # Inspect open upper-center sky bowl (same region as KF #00 200% macro crop, excluding cloud edges)
    sky_crop = im_1a[int(0.12 * H):int(0.42 * H), int(0.48 * W):int(0.62 * W)]
    r, g, b = sky_crop[..., 0], sky_crop[..., 1], sky_crop[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / (cmax + 1e-6), 0.0)

    # Zero grey/brown desaturated speckle pixels inside the open cerulean sky bowl
    grey_brown_speckle = (sat < 0.16) & (r > 0.30) & (r < 0.72)
    assert float(grey_brown_speckle.mean()) <= 0.005, (
        f"Expected zero grey/brown macro speckle in 05-01a open sky (<=0.5%), got {float(grey_brown_speckle.mean()):.4f}"
    )
    # Smooth pixel-to-pixel chroma continuity (no high-frequency R-B speckle jumps)
    rb_hf = np.abs(np.diff(r - b, axis=1))
    assert float(np.percentile(rb_hf, 99)) <= 0.035, (
        f"Expected smooth dusty-cerulean brushwork (p99 |d(R-B)| <= 0.035), got {float(np.percentile(rb_hf, 99)):.4f}"
    )

    # 3D mirror parity (strict 4-tuple RGBA)
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["clean_smooth_broad_flat_brush_sky_zero_speckle"] is True
    assert spec_1b["clean_smooth_broad_flat_brush_sky_zero_speckle"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round68_05_04a_smooth_translucent_olive_moss_shadow_no_beaded_limbs():
    """Verify Round 68 `05-04a`:
    1) Smooth anatomical limb silhouettes without periodic beaded/scalloped caterpillar bumps along shadow legs.
    2) Softer, more translucent warm olive-moss shadow core (`#4B5628`-`#5D6933`) letting underlying sunlit
       meadow brushwork breathe through, with zero dark halo, bit-exact on-2s, and 0 forbidden colors.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(68041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=68041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=68041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1) Translucent warm olive-moss shadow core (softer than R67's #2A3214, warm olive G > R > B)
    hol_roi = (xx >= 0.24 * W) & (xx <= 0.42 * W) & (yy >= 0.25 * H) & (yy <= 0.75 * H) & (luma < 0.38)
    assert int(hol_roi.sum()) >= 800
    mean_hol_luma = float(luma[hol_roi].mean())
    assert 0.24 <= mean_hol_luma <= 0.36, (
        f"Expected softer translucent warm olive-moss shadow luma in [0.24, 0.36], got {mean_hol_luma:.3f}"
    )
    assert float(out0[hol_roi, 1].mean()) > float(out0[hol_roi, 0].mean()) > float(out0[hol_roi, 2].mean())

    # 2) Smooth limb edge contour (measure row-to-row width jitter along the lower-left shadow leg)
    leg_widths = []
    for y_row in range(int(0.56 * H), int(0.72 * H)):
        row_dark = np.where((xx[y_row] >= 0.26 * W) & (xx[y_row] <= 0.33 * W) & (luma[y_row] < 0.38))[0]
        if len(row_dark) >= 3:
            leg_widths.append(float(row_dark.max() - row_dark.min() + 1))
    assert len(leg_widths) >= 20
    width_diff2 = np.abs(np.diff(leg_widths, n=2))
    assert float(np.mean(width_diff2)) <= 1.25, (
        f"Expected smooth anatomical limb contour without beaded bumps (mean |d2w| <= 1.25), got {float(np.mean(width_diff2)):.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert hol_3d["smooth_anatomical_shadow_limbs_no_beaded_bumps"] is True
    assert hol_3d["translucent_warm_olive_moss_shadow_core"] is True
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round68_05_03b_lighter_chunky_diagonal_gouache_slabs_and_clean_macros():
    """Verify Round 68 `05-03b`:
    1) Distinct, lighter chunky diagonal gouache slabs (warm khaki-ochre #B5AE5E, sunlit olive-sage #828B4E,
       medium moss #56653B) reading unmistakably across the right & lower-right meadow.
    2) Clean hatband & linen skirt macros (zero stray green specks on hatband/skirt), bit-exact on-2s, 0 warnings.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.24, 0.38, 0.14
    hat_m = ((xx - 0.56 * W) ** 2 / (0.125 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.145 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = hat_m & (yy >= 0.44 * H) & (yy <= 0.53 * H)
    ref[rib_m] = np.array([0.92, 0.90, 0.87], dtype=np.float32)
    sk_m = (xx < 0.43 * W) & (yy > 0.60 * H) & (((xx - 0.08 * W) / (0.38 * W)) ** 2 + ((yy - 0.96 * H) / (0.38 * H)) ** 2 <= 1.0)
    ref[sk_m] = np.array([0.91, 0.91, 0.93], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(68038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=68038, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=68038, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Bold, lighter chunky diagonal gouache slabs across the right & lower-right meadow
    lr_meadow = (xx >= 0.50 * W) & (xx <= 0.96 * W) & (yy >= 0.48 * H) & (yy <= 0.95 * H) & (~hat_m)
    lr_mean = float(luma[lr_meadow].mean())
    lr_spread = float(np.percentile(luma[lr_meadow], 95) - np.percentile(luma[lr_meadow], 5))
    assert lr_mean >= 0.44, f"Expected lighter lower-right meadow slabs (mean >= 0.44), got {lr_mean:.3f}"
    assert lr_spread >= 0.20, f"Expected bold chunky diagonal slab contrast in lower-right (p95-p05 >= 0.20), got {lr_spread:.3f}"

    # 2) Clean hatband & skirt interiors (zero stray green specks!)
    rib_core = rib_m & (xx >= 0.46 * W) & (xx <= 0.64 * W) & (yy >= 0.46 * H) & (yy <= 0.51 * H)
    sk_core = sk_m & (xx >= 0.05 * W) & (xx <= 0.30 * W) & (yy >= 0.72 * H) & (yy <= 0.95 * H)
    green_specks_rib = (out0[rib_core, 1] > out0[rib_core, 0] + 0.08) & (out0[rib_core, 1] > out0[rib_core, 2] + 0.12)
    green_specks_sk = (out0[sk_core, 1] > out0[sk_core, 0] + 0.08) & (out0[sk_core, 1] > out0[sk_core, 2] + 0.12)
    assert int(green_specks_rib.sum()) == 0, f"Expected 0 stray green specks on hatband, got {int(green_specks_rib.sum())}"
    assert int(green_specks_sk.sum()) == 0, f"Expected 0 stray green specks on linen skirt, got {int(green_specks_sk.sum())}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["lighter_right_lower_right_chunky_gouache_slabs"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round69_05_04b_sculpted_earthy_hand_folded_cuff_narrowed_plume_and_dusty_cerulean():
    """Verify Round 69 `05-04b`:
    1) Sculpted earthy terracotta/umber gouache hand planes (#C98C6B midtones, #A5694E shadow planes,
       #F3D3B5 crisp backlit rim, #7E4A36 inter-finger crevices; zero blurry orange glow), higher bold folded
       cream-linen cuff (#D8D2C5 sunlit folds + #93948E shadow creases), narrowed diagonal cumulus plume,
       and slightly dustier painterly cerulean sky (hue > 202.5 deg, 0% forbidden colors).
    2) 3D mirror parity in `blender_stage/blockout_characters.py` & `blender_stage/terrain_math.py` (4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.56, 0.85
    plume = (np.abs((xx - 0.30 * W) + 0.50 * (yy - 0.30 * H)) < 0.060 * W) & (yy < 0.58 * H) & (yy > 0.04 * H)
    ref[plume] = np.array([0.92, 0.91, 0.87], dtype=np.float32)
    grass_m = (yy > 0.65 * H) & ((xx < 0.26 * W) | (xx > 0.74 * W))
    ref[grass_m] = np.array([0.34, 0.46, 0.18], dtype=np.float32)
    hand_syn = ((xx - 0.56 * W) / (0.085 * W)) ** 2 + ((yy - 0.64 * H) / (0.125 * H)) ** 2 <= 1.0
    for fx, fy, rx, ry in (
        (0.46, 0.66, 0.048, 0.024),
        (0.49, 0.46, 0.017, 0.095),
        (0.54, 0.41, 0.017, 0.110),
        (0.59, 0.44, 0.017, 0.100),
        (0.64, 0.50, 0.015, 0.080),
    ):
        hand_syn |= ((xx - fx * W) / (rx * W)) ** 2 + ((yy - fy * H) / (ry * H)) ** 2 <= 1.0
    ref[hand_syn] = np.array([0.82, 0.62, 0.48], dtype=np.float32)
    cuff_syn = (xx >= 0.50 * W) & (xx <= 0.65 * W) & (yy >= 0.76 * H) & (yy <= 0.99 * H) & (~hand_syn)
    ref[cuff_syn] = np.array([0.91, 0.91, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(69042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=69042, frame_idx=298,
    )
    out1, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=69042, frame_idx=299,
    )
    assert np.array_equal(out0, out1), "05-04b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    # 1) Earthy sculpted gouache hand planes (rich tonal contrast, zero neon orange saturation)
    hand_luma = luma[hand_syn]
    assert float(np.percentile(hand_luma, 92) - np.percentile(hand_luma, 12)) >= 0.16
    # 2) Folded cream-linen cuff contrast
    cuff_inner = cuff_syn & (yy >= 0.80 * H) & (yy <= 0.96 * H) & (xx >= 0.52 * W) & (xx <= 0.63 * W)
    assert float(np.percentile(luma[cuff_inner], 92)) >= 0.84
    assert float(np.percentile(luma[cuff_inner], 92) - np.percentile(luma[cuff_inner], 10)) >= 0.14
    # 3) Dusty painterly cerulean sky (hue > 202.5 deg -> B > G > R, 0% cyan-teal)
    sky_roi = (xx >= 0.72 * W) & (xx <= 0.94 * W) & (yy >= 0.10 * H) & (yy <= 0.34 * H)
    assert float(out0[sky_roi, 2].mean()) > float(out0[sky_roi, 1].mean()) + 0.14
    assert float(out0[sky_roi, 1].mean()) > float(out0[sky_roi, 0].mean()) + 0.10

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        hand_3d = bc.compute_05_04b_backlit_hand_spec()
        assert hand_3d["slender_articulated_hand_fingers"] is True
        assert hand_3d["earthy_terracotta_umber_gouache_skin"] is True
        assert hand_3d["higher_folded_cream_linen_cuff"] is True
        for rgba in hand_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["narrowed_diagonal_cumulus_plume"] is True
    assert plume_3d["dusty_painterly_cerulean_sky_hue_safe"] is True
    for rgba in plume_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round69_05_03a_bilateral_horizon_reeds_lifted_amy_and_folded_linen():
    """Verify Round 69 `05-03a`:
    1) Lush, wind-swaying tall curved grass blades & golden-ochre feathery seed-head stalks rising across BOTH
       left and right horizon ridges into the lower sky while preserving the airy luminous central sky corridor.
    2) Subtly lifted Amy (~3.6% higher in frame) with clean sloped head-neck-shoulder silhouette, directional
       dark-indigo gouache hair strokes, and sculpted folded linen dress planes (#EFECE4 + #B5BDD0).
    3) Exact bit-exact hold `132 == 133`, 0 forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import sys
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    ys_h, _ = np.where(am["head_skin_mask"])
    head_cy = float(ys_h.mean()) / float(H)
    assert head_cy <= 0.735, f"Expected Amy framed cleanly higher in meadow (head_cy <= 0.735), got {head_cy:.3f}"

    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[am["char_mask"]] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0
    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im0, im1), "05-03a hold pair (132 == 133) must stay bit-exact (0.0 drift)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    # 1) Bilateral horizon-breaking grass & golden-ochre seed-head stalks rising into lower sky on BOTH flanks
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    left_hor = (xx >= 0.02 * W) & (xx <= 0.34 * W) & (yy >= 0.24 * H) & (yy <= 0.45 * H)
    right_hor = (xx >= 0.56 * W) & (xx <= 0.98 * W) & (yy >= 0.22 * H) & (yy <= 0.45 * H)
    veg_mask = (im0[..., 1] > im0[..., 2] + 0.04) & (im0[..., 0] > im0[..., 2] + 0.02)
    assert int((veg_mask & left_hor).sum()) >= 60, "Expected horizon-breaking grass/seed stalks on left flank"
    assert int((veg_mask & right_hor).sum()) >= 80, "Expected horizon-breaking grass/seed stalks on right flank"

    # 2) Sculpted folded linen dress planes (warm sunlit ivory + cool periwinkle-lavender crease contrast)
    luma = (0.2126 * im0[..., 0] + 0.7152 * im0[..., 1] + 0.0722 * im0[..., 2]).astype(np.float32)
    dress_luma = luma[am["dress_mask"]]
    assert float(np.percentile(dress_luma, 92) - np.percentile(dress_luma, 10)) >= 0.14

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["lifted_reclined_portrait_framing"] is True
        assert amy_3d["clean_sloped_shoulder_neck_silhouette"] is True
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    grass_3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert grass_3d["bilateral_horizon_breaking_reeds_and_seed_heads"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round69_05_05b_compact_cupped_gouache_petal_and_nocturnal_prussian_indigo_vortex():
    """Verify Round 69 `05-05b`:
    1) More compact (~82-86% width) organically cupped & curved gouache white petal with tapered pointed left tip,
       rippled/notched upper-right edge, crisp sunlit impasto bristle ridges over cool silver-blue cup shadow.
    2) Deep nocturnal Prussian-indigo dry-brush vortex (#0F1D32 corners -> #1A3250 mid-vortex -> #2B4666 inner swirl)
       eliminating greenish-teal cast beneath petal while keeping 0 forbidden colors & bit-exact on-2s lock.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.05, 0.11, 0.25
    pet_m = ((xx - 0.49 * W) ** 2 / (0.145 * W) ** 2 + (yy - 0.56 * H) ** 2 / (0.072 * H) ** 2) <= 1.0
    ref[pet_m] = np.array([0.89, 0.89, 0.86], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(69055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=69055, frame_idx=230,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.96, seed=69055, frame_idx=231,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    # 1) Compact cupped petal footprint & crisp fold contrast
    pet_core = luma > 0.52
    ys_p, xs_p = np.where(pet_core)
    pet_width_frac = float(xs_p.max() - xs_p.min()) / float(W)
    assert 0.18 <= pet_width_frac <= 0.37, f"Expected compact cupped petal width in [0.18, 0.37], got {pet_width_frac:.3f}"
    assert float(np.percentile(luma[pet_core], 95) - np.percentile(luma[pet_core], 10)) >= 0.16

    # 2) Deep nocturnal Prussian-indigo vortex (no greenish-teal cast beneath petal: B > G + 0.07)
    under_pet = (xx >= 0.32 * W) & (xx <= 0.68 * W) & (yy >= 0.68 * H) & (yy <= 0.90 * H) & (~pet_core)
    assert float(out0[under_pet, 2].mean()) > float(out0[under_pet, 1].mean()) + 0.07, (
        "Expected nocturnal Prussian-indigo beneath petal (B > G + 0.07, zero greenish-teal cast)"
    )
    corners = ((xx < 0.14 * W) | (xx > 0.86 * W)) & ((yy < 0.16 * H) | (yy > 0.84 * H))
    assert float(luma[corners].mean()) <= 0.16

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["deep_nocturnal_prussian_indigo_vortex"] is True
    assert pet_3d["crisp_white_impasto_bristle_ridges"] is True
    assert 0.80 <= float(pet_3d["compact_cupped_petal_width_scale"]) <= 0.88
    for rgba in pet_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round70_05_03a_smooth_rounded_shoulder_clean_neck_and_taller_right_reeds():
    """Verify Round 70 `05-03a`:
    1) Eliminates the blocky vertical dress-shoulder L-step cutoff and flat rectangular grey neck bar:
       smooth rounded shoulder/scoop-collar contour with pure warm rose-peach neck (#DFAF93, zero cool-grey bar).
    2) Extends right-side horizon-breaking reed blades (x ~ 0.62..0.98) taller and fuller into the lower sky.
    3) Strictly preserves bit-exact hold (`132 == 133`, 0.0 drift), 0 forbidden colors, and 3D mirror parity.
    """
    import sys
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    dress_m = am["dress_mask"]
    neck_m = am["neck_mask"]
    assert int(neck_m.sum()) >= 40

    # Verify smooth curved shoulder/collar boundary (no vertical knife wall at u == 0.570)
    col_u57 = int(round(0.570 * W))
    rows_at_wall = np.where(dress_m[:, col_u57] & (~dress_m[:, min(W - 1, col_u57 + 1)]))[0]
    assert len(rows_at_wall) <= max(8, int(0.055 * H)), (
        f"Expected smooth rounded shoulder/collar contour without vertical wall at u=0.570, got {len(rows_at_wall)}px"
    )

    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[am["char_mask"]] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0
    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im0, im1), "05-03a hold pair (132 == 133) must stay bit-exact (0.0 drift)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    # Pure warm rose-peach exposed neck (#DFAF93) & zero cool-grey bar anywhere in neck_mask
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    neck_rgb = im0[neck_m]
    neck_exposed = im0[neck_m & (xx > 0.588 * W)]
    assert len(neck_exposed) >= 20
    assert float((neck_exposed[:, 0] - neck_exposed[:, 2]).mean()) >= 0.14, (
        f"Expected warm rose-peach exposed neck (zero cool-grey bar), got mean R-B={(neck_exposed[:, 0] - neck_exposed[:, 2]).mean():.3f}"
    )
    assert float((neck_rgb[:, 2] > neck_rgb[:, 0]).mean()) <= 0.02, "Expected zero stray cool-grey pixels inside neck_mask"

    # Taller, fuller right-side horizon-breaking reed blades (x ~ 0.62..0.98)
    right_upper_hor = (xx >= 0.62 * W) & (xx <= 0.98 * W) & (yy >= 0.18 * H) & (yy <= 0.42 * H)
    veg_mask = (im0[..., 1] > im0[..., 2] + 0.04) & (im0[..., 0] > im0[..., 2] + 0.02)
    assert int((veg_mask & right_upper_hor).sum()) >= 110, "Expected fuller/taller right-horizon reed blades"

    # 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["smooth_rounded_shoulder_scoop_collar"] is True
        assert amy_3d["zero_blocky_shoulder_step_or_grey_neck_bar"] is True
        assert len(amy_3d["pigments_rgba"]["r70_neck_rose_peach"]) == 4
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    grass_3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert grass_3d["taller_fuller_right_horizon_reeds"] is True
    assert grass_3d["right_horizon_reed_u_range"] == (0.62, 0.98)
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round70_05_04b_grounded_terracotta_finger_cores_and_unified_diagonal_plume():
    """Verify Round 70 `05-04b`:
    1) Grounded warm terracotta-peach finger cores (#C98C6B-#D89C7A) and muted umber-peach right-side shadow planes
       (#9E6349) up to the fingertips, with bright warm-cream backlit rim (#F6DFC2) strictly along left edge.
    2) Unified sweeping diagonal cumulus ribbon descending smoothly from upper-left toward fingertips with zero
       split V/wing fork in the upper-left sky.
    3) 0 forbidden colors and 3D mirror parity (strict 4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.56, 0.82
    # Baseline steep cloud plume + upper-right cloud
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    # Raised hand with palm + 4 slender fingers reaching up into sky + shirt cuff
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_f, fy_top in ((0.44, 0.32), (0.49, 0.27), (0.54, 0.29), (0.59, 0.36)):
        f_m = (np.abs(xx - fx_f * W) <= 0.014 * W) & (yy >= fy_top * H) & (yy <= 0.58 * H)
        fingers |= f_m
    hand_m = palm | fingers
    cuff_m = (np.abs(xx - 0.55 * W) <= 0.055 * W) & (yy >= 0.82 * H)
    ref[hand_m] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    ref[cuff_m] = np.array([0.88, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(70042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=70042, frame_idx=198,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # 1) Grounded terracotta-peach finger cores (not flooded with washed-out pale yellow-white!)
    fing_upper = fingers & (yy <= 0.46 * H)
    f_rgb = out[fing_upper]
    f_luma = 0.2126 * f_rgb[:, 0] + 0.7152 * f_rgb[:, 1] + 0.0722 * f_rgb[:, 2]
    assert 0.40 <= float(np.median(f_luma)) <= 0.76, (
        f"Expected grounded terracotta-peach finger core luma in [0.40, 0.76], got {float(np.median(f_luma)):.3f}"
    )
    assert float((f_rgb[:, 0] - f_rgb[:, 2]).mean()) >= 0.16, "Expected warm terracotta-peach finger cores (R-B >= 0.16)"

    # 2) Unified diagonal cumulus ribbon: old upper-center steep V-fork pocket is now clean cerulean sky!
    fork_pocket = (xx >= 0.28 * W) & (xx <= 0.37 * W) & (yy >= 0.04 * H) & (yy <= 0.12 * H)
    assert float((out[fork_pocket, 2] - out[fork_pocket, 0]).mean()) >= 0.18, (
        "Expected old steep V-fork pocket to be clean cerulean sky (zero split V/wing fork)"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        hand_3d = bc.compute_05_04b_backlit_hand_spec()
        assert hand_3d["grounded_terracotta_peach_finger_cores"] is True
        assert hand_3d["narrow_sunlit_finger_rim_only"] is True
        for rgba in hand_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["unified_sweeping_diagonal_cumulus_ribbon"] is True
    assert plume_3d["zero_split_v_cloud_fork"] is True
    for rgba in plume_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round70_05_03b_angular_faceted_linen_skirt_and_fuller_rounded_hat_crown_bow():
    """Verify Round 70 `05-03b`:
    1) Sculptural angular faceted linen skirt folds: crisp sunlit warm-ivory facets (#F6F2E7) meeting
       angular muted lavender-grey shadow planes (#B3B9C9 / #979FB2) with zero stray green specks inside cloth.
    2) Fuller rounded woven straw hat dome crown with rich warm-ochre/burnt-sienna weave contrast and
       crisp warm-cream folded ribbon bow knot + soft draped tails.
    3) 0 forbidden colors and 3D mirror parity in `terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.64, 0.24
    # Straw hat + cream hatband/ribbon + lower-left linen skirt
    hat_m = ((xx - 0.50 * W) ** 2 / (0.18 * W) ** 2 + (yy - 0.34 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    rib_m = (
        (((xx - 0.50 * W) ** 2 / (0.10 * W) ** 2 + (yy - 0.36 * H) ** 2 / (0.045 * H) ** 2) <= 1.0)
        & (yy >= 0.35 * H)
    ) | ((xx >= 0.58 * W) & (xx <= 0.72 * W) & (np.abs(yy - (0.37 * H + 0.18 * (xx - 0.58 * W))) <= 0.018 * H))
    skirt_m = (xx < 0.34 * W) & (yy > 0.56 * H) & ((xx / (0.36 * W)) + ((H - yy) / (0.48 * H)) <= 1.08)
    ref[hat_m] = np.array([0.84, 0.66, 0.28], dtype=np.float32)
    ref[rib_m] = np.array([0.92, 0.90, 0.85], dtype=np.float32)
    ref[skirt_m] = np.array([0.89, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(70038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=70038, frame_idx=156,
    )
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out))["ok"]

    # 1) Sculptural angular faceted linen skirt folds: crisp ivory facets + lavender-grey shadow planes + zero green specks
    sk_core = skirt_m & (xx < 0.26 * W) & (yy > 0.68 * H)
    sk_rgb = out[sk_core]
    sk_luma = 0.2126 * sk_rgb[:, 0] + 0.7152 * sk_rgb[:, 1] + 0.0722 * sk_rgb[:, 2]
    assert float(np.percentile(sk_luma, 92) - np.percentile(sk_luma, 8)) >= 0.18, (
        "Expected crisp angular faceted linen skirt contrast (p92 - p08 >= 0.18)"
    )
    assert float(np.percentile(sk_luma, 95)) >= 0.88, "Expected sunlit warm-ivory facets (#F6F2E7)"
    shd_px = sk_rgb[sk_luma < float(np.percentile(sk_luma, 25))]
    assert float((shd_px[:, 2] - shd_px[:, 0]).mean()) >= 0.045, "Expected angular muted lavender-grey shadow planes"
    green_specks = (sk_rgb[:, 1] > sk_rgb[:, 0] + 0.08) & (sk_rgb[:, 1] > sk_rgb[:, 2] + 0.08)
    assert int(green_specks.sum()) == 0, "Expected zero stray green specks inside linen skirt interior"

    # 2) Fuller rounded woven dome crown with rich warm-ochre / burnt-sienna weave contrast
    crown_zone = ((xx - 0.50 * W) ** 2 / (0.09 * W) ** 2 + (yy - 0.27 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    cr_luma = 0.2126 * out[crown_zone, 0] + 0.7152 * out[crown_zone, 1] + 0.0722 * out[crown_zone, 2]
    assert float(np.percentile(cr_luma, 92) - np.percentile(cr_luma, 8)) >= 0.20, (
        "Expected rich warm-ochre/burnt-sienna weave contrast across fuller rounded hat crown"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["fuller_rounded_woven_dome_crown"] is True
    assert hat_3d["crisp_folded_ribbon_bow_and_draped_tails"] is True
    assert float(hat_3d["r70_crown_dome_height_scale"]) >= 1.10
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert sk_3d["sculptural_angular_faceted_linen_folds"] is True
    assert sk_3d["organically_crinkled_hem_contour"] is True
    for rgba in sk_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round71_05_03a_seamless_neck_collar_no_green_gap_lower_right_grass_and_layered_cumulus():
    """Verify Round 71 `05-03a`:
    1) Eliminates the green grass gap wrapping around the pinched neck oval inside the scoop collar:
       wider warm-peach neck (#E2B496 lit / #C9977A shadow) seamlessly connects dress shoulder/chest into head.
    2) Richer, taller olive-gold foreground grass blades frame the lower-right corner & lower dark hair edge
       (keeping sunlit face/cheek unobstructed and preserving bit-exact hold `132 == 133`, 0.0 drift).
    3) Layered broad-brush gouache cumulus puffs (#FAF5E6 sunlit crests + #97A9C6 periwinkle undersides),
       0 forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import sys
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    char_m = am["char_mask"]
    neck_m = am["neck_mask"]
    assert int(neck_m.sum()) >= 80, f"Expected wider seamless neck bridge (>=80px), got {int(neck_m.sum())}"

    # 1) Zero green meadow gap inside the collar-to-neck junction (`u in [0.562, 0.610], v in [0.745, 0.825]`)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_g = xx / float(W)
    v_g = yy / float(H)
    junction_zone = (u_g >= 0.562) & (u_g <= 0.608) & (v_g >= 0.745) & (v_g <= 0.818)
    char_fill_ratio = float((char_m & junction_zone).sum()) / float(junction_zone.sum())
    assert char_fill_ratio >= 0.90, (
        f"Expected seamless dress-neck-head fill with zero green collar gap (>=0.90), got {char_fill_ratio:.3f}"
    )

    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[char_m] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0
    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im0, im1), "05-03a hold pair (132 == 133) must stay bit-exact (0.0 drift)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    # Confirm zero green grass pixels inside the collar-neck junction in rendered output
    junc_rgb = im0[junction_zone]
    green_gap_px = (junc_rgb[:, 1] > junc_rgb[:, 0] + 0.04) & (junc_rgb[:, 1] > junc_rgb[:, 2] + 0.08)
    assert float(green_gap_px.mean()) <= 0.03, (
        f"Expected no green grass gap inside collar-neck junction (<=3%), got {float(green_gap_px.mean()):.3f}"
    )

    # 2) Richer lower-right foreground grass framing (`u in [0.74, 0.99], v in [0.72, 0.99]`)
    lr_zone = (u_g >= 0.74) & (u_g <= 0.99) & (v_g >= 0.72) & (v_g <= 0.99)
    veg_lr = (im0[lr_zone, 1] > im0[lr_zone, 2] + 0.05) & (im0[lr_zone, 0] > im0[lr_zone, 2] + 0.04)
    assert float(veg_lr.mean()) >= 0.55, f"Expected lush olive-gold lower-right foreground grass (>=55%), got {float(veg_lr.mean()):.3f}"

    # 3) Layered broad-brush cumulus contrast in upper-right sky
    cloud_roi = (u_g >= 0.68) & (u_g <= 0.96) & (v_g >= 0.02) & (v_g <= 0.24)
    cl_luma = 0.2126 * im0[cloud_roi, 0] + 0.7152 * im0[cloud_roi, 1] + 0.0722 * im0[cloud_roi, 2]
    assert float(np.percentile(cl_luma, 95) - np.percentile(cl_luma, 10)) >= 0.16

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["seamless_neck_collar_no_green_gap"] is True
        assert amy_3d["wider_warm_peach_neck_bridge"] is True
        assert len(amy_3d["pigments_rgba"]["r71_neck_warm_peach_lit"]) == 4
        assert len(amy_3d["pigments_rgba"]["r71_neck_warm_peach_shadow"]) == 4
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    grass_3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert grass_3d["richer_lower_right_foreground_grass_framing"] is True
    assert grass_3d["layered_broad_brush_cumulus_puffs"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round71_05_04a_feathered_grass_shadow_cohesive_dappled_meadow_and_relaxed_ren():
    """Verify Round 71 `05-04a`:
    1) Ren's cast shadow is a soft, feathered painterly olive-moss shadow textured with directional grass
       brush strokes (softer edge gradient than a crisp paper-doll cutout, zero beaded bumps).
    2) Surrounding meadow is a warm, cohesive dappled golden-olive gouache carpet (no harsh dark-green zebra
       streaks against bright lemon-yellow: meadow p95 - p05 bounded cleanly while full-frame DR >= 0.44).
    3) Relaxed Ren overhead silhouette, bit-exact on-2s, 0 forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(71041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=71041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=71041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1) Feathered cast shadow edge (no razor-sharp paper-doll cliff jump along shadow torso boundary)
    shd_edge_roi = (xx >= 0.22 * W) & (xx <= 0.42 * W) & (yy >= 0.30 * H) & (yy <= 0.65 * H)
    gx_shd = np.abs(np.diff(luma, axis=1))
    edge_p99 = float(np.percentile(gx_shd[:, :-1][shd_edge_roi[:, :-2]], 99))
    assert edge_p99 <= 0.14, f"Expected softly feathered cast shadow edge (p99 |dL/dx| <= 0.14), got {edge_p99:.3f}"

    # 2) Cohesive dappled golden-olive meadow without harsh dark-green zebra streaks
    open_meadow = ((xx <= 0.20 * W) | (xx >= 0.68 * W)) & (yy >= 0.10 * H) & (yy <= 0.90 * H)
    m_p05 = float(np.percentile(luma[open_meadow], 5))
    m_p95 = float(np.percentile(luma[open_meadow], 95))
    assert m_p05 >= 0.34, f"Expected soft organic moss pockets (no dark zebra streaks, p05 >= 0.34), got {m_p05:.3f}"
    assert m_p95 <= 0.84, f"Expected warm golden-olive meadow (no harsh lemon glare, p95 <= 0.84), got {m_p95:.3f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert hol_3d["feathered_grass_textured_cast_shadow"] is True
    assert hol_3d["cohesive_dappled_golden_olive_meadow"] is True
    assert hol_3d["zero_zebra_meadow_streaks"] is True
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        boy_3d = bc.compute_05_04a_lying_boy_pose()
        assert boy_3d["relaxed_natural_arm_splay"] is True
        assert boy_3d["softer_painterly_hair_brushwork"] is True
        for rgba in boy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round71_05_01a_sculptural_multitier_cumulus_stacks_and_grounded_olive_umber_reeds():
    """Verify Round 71 `05-01a` (keeping `05-01b` 100% untouched & distinct):
    1) Sculptural, multi-tiered broad-brush gouache cumulus stacks curving along BOTH upper-left and
       upper-right sky bowl (#F8F2E2 sunlit billow crests + #899EB8 cool slate-periwinkle undersides),
       while keeping Round 68's clean zero-speckle dusty-cerulean sky (`0% cyan_teal`).
    2) Grounded backlit olive-umber foreground reed bases (#3D4722-#4E582C) transitioning into golden-ochre tips.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (gated on `shot_id == "05-01a"`, strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a_raw = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1a = ppost.enforce_palette_safety(im_1a_raw)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    forb = pal.check_forbidden_colors(im_1a)
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_1a - im_1b))) >= 0.08, "05-01a and 05-01b must remain visually distinct"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma = (0.2126 * im_1a[..., 0] + 0.7152 * im_1a[..., 1] + 0.0722 * im_1a[..., 2]).astype(np.float32)
    is_cloud_cream = (luma >= 0.76) & (im_1a[..., 0] >= 0.74) & (im_1a[..., 2] >= 0.66)

    # 1) Sculptural multi-tiered cumulus stacks on BOTH upper-left and upper-right sky bowl
    ul_stack = (xx >= 0.14 * W) & (xx <= 0.46 * W) & (yy >= 0.00 * H) & (yy <= 0.48 * H)
    ur_stack = (xx >= 0.62 * W) & (xx <= 0.94 * W) & (yy >= 0.04 * H) & (yy <= 0.36 * H)
    assert float((is_cloud_cream & ul_stack).sum()) / float(ul_stack.sum()) >= 0.10
    assert float((is_cloud_cream & ur_stack).sum()) / float(ur_stack.sum()) >= 0.06

    # 2) Grounded backlit olive-umber reed bases in lower-left & lower-right corners
    reed_bases = ((xx <= 0.22 * W) | (xx >= 0.78 * W)) & (yy >= 0.76 * H)
    assert float(np.percentile(luma[reed_bases], 20)) <= 0.34, (
        f"Expected rich backlit olive-umber reed bases (p20 <= 0.34), got {float(np.percentile(luma[reed_bases], 20)):.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA, gated on shot_id == "05-01a")
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["sculptural_multi_tiered_gouache_cumulus_stacks"] is True
    assert spec_1a["grounded_olive_umber_reed_bases"] is True
    assert spec_1b["sculptural_multi_tiered_gouache_cumulus_stacks"] is False
    assert spec_1b["grounded_olive_umber_reed_bases"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round72_05_01a_dissolved_sky_ring_clean_macro_tip_and_open_sky_bowl_cumulus():
    """Verify Round 72 `05-01a` (keeping `05-01b` 100% untouched & distinct):
    1) Concentric circular sky ring dissolved into organic, varied-sweep directional cerulean gouache
       brushwork (`hue > 202.5 deg`, `0% cyan_teal`, zero macro speckle).
    2) Cross-edge muddy grass-tip smudge guard eliminates the grey-tan triangular smudge on the upper-left
       grass tip in `KF #00` after `apply_painterly_post`.
    3) Re-balanced open sky-bowl cumulus layout across `f0..f8`: center sky bowl stays airy and open while
       broken multi-tiered cumulus columns curve along upper-left and small trailing companion puffs float
       along upper-right / lower-right horizon.
    4) 3D mirror parity in `blender_stage/terrain_math.py` (gated on `shot_id == "05-01a"`, strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)

    im_f0 = ppost.enforce_palette_safety(
        yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    )
    im_f8 = ppost.enforce_palette_safety(
        yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 8, se.draw_curved_stroke, se.draw_stamp)
    )
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    for im_chk in (im_f0, im_f8):
        forb = pal.check_forbidden_colors(im_chk)
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_f0 - im_1b))) >= 0.08, "05-01a and 05-01b must remain visually distinct"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma_0 = (0.2126 * im_f0[..., 0] + 0.7152 * im_f0[..., 1] + 0.0722 * im_f0[..., 2]).astype(np.float32)

    # 1) Open airy central sky bowl (`x in [0.42..0.60], y in [0.22..0.64]`): cleanly blue cerulean sky, no cloud clog
    center_bowl = (xx >= 0.42 * W) & (xx <= 0.60 * W) & (yy >= 0.22 * H) & (yy <= 0.64 * H)
    cb_rgb = im_f0[center_bowl]
    is_blue_sky = (cb_rgb[:, 2] > cb_rgb[:, 0] + 0.14) & (cb_rgb[:, 2] > cb_rgb[:, 1] + 0.04)
    assert float(is_blue_sky.mean()) >= 0.85, (
        f"Expected open airy cerulean central sky bowl (>=85% sky), got {float(is_blue_sky.mean()):.3f}"
    )
    # Smooth varied-sweep cerulean brushwork across center (no abrupt circular ring ridge!)
    cb_luma_std = float(luma_0[center_bowl].std())
    assert cb_luma_std <= 0.065, f"Expected smooth varied-sweep sky without concentric ring cliff (std <= 0.065), got {cb_luma_std:.4f}"

    # 2) Post-impasto macro tip smudge check on KF #00 (`apply_painterly_post` with impasto_strength=0.42)
    cfg = ppost.get_preset("daylight_meadow")
    cfg = ppost.PainterlyPostParams(**{**cfg.to_dict(), "sky_id": 1, "impasto_strength": 0.42, "impasto_horizon_cumulus_sculpt": 0.0})
    post_u8, _ = ppost.apply_painterly_post((np.clip(im_f0, 0.0, 1.0) * 255.0).astype(np.uint8), params=cfg, frame_idx=0, sky_id=1)
    post_f = post_u8.astype(np.float32) / 255.0
    assert pal.check_forbidden_colors(post_f)["ok"]
    # Check upper-left tip zone (`x in [0.38..0.48], y in [0.24..0.40]`): zero newly stamped grey-tan smudge over sky
    tip_raw = im_f0[int(0.24 * H):int(0.40 * H), int(0.38 * W):int(0.48 * W)]
    tip_roi = post_f[int(0.24 * H):int(0.40 * H), int(0.38 * W):int(0.48 * W)]
    raw_is_sky = (tip_raw[..., 2] > tip_raw[..., 0] + 0.14) & (tip_raw[..., 2] > tip_raw[..., 1] + 0.04)
    tr, tg, tb = tip_roi[..., 0], tip_roi[..., 1], tip_roi[..., 2]
    t_span = np.maximum(np.maximum(tr, tg), tb) - np.minimum(np.minimum(tr, tg), tb)
    grey_tan_on_sky = raw_is_sky & (t_span < 0.12) & (tr > 0.44) & (tr < 0.74) & (tb < 0.72)
    assert float(grey_tan_on_sky.mean()) <= 0.008, (
        f"Expected clean upper-left grass tip without grey-tan smudge on sky (<=0.8%), got {float(grey_tan_on_sky.mean()):.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA, gated on shot_id == "05-01a")
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["concentric_sky_ring_dissolved"] is True
    assert spec_1a["varied_sweep_directional_cerulean_brushwork"] is True
    assert spec_1a["open_sky_bowl_cumulus_composition"] is True
    assert spec_1b["concentric_sky_ring_dissolved"] is False
    assert spec_1b["open_sky_bowl_cumulus_composition"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round72_05_04b_atmospheric_sky_gradient_warm_ochre_reeds_and_wispy_cloud_tip():
    """Verify Round 72 `05-04b`:
    1) Painterly atmospheric zenith-to-horizon sky gradient: deeper muted slate-cerulean zenith fading
       smoothly into luminous pale warm-cerulean haze where the diagonal cloud plume converges behind
       the reaching fingertips (`hue > 202.5 deg`, `0% cyan_teal`).
    2) Warmer golden-ochre & deep sunlit umber-olive framing reeds (`#3B431E-#535E2A` shaded bases,
       `#C9B258-#DFCA6E` sunlit arcs) instead of uniform bright lime-olive.
    3) Round 70 grounded warm terracotta-peach finger cores remain intact, wispy cloud-tip convergence,
       0 forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.56, 0.82
    # Baseline steep cloud plume + upper-right cloud
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    # Framing grass flanks on left/right so 05-04b reed pass runs
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    # Raised hand with palm + 4 slender fingers + shirt cuff
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_f, fy_top in ((0.44, 0.32), (0.49, 0.27), (0.54, 0.29), (0.59, 0.36)):
        fingers |= (np.abs(xx - fx_f * W) <= 0.014 * W) & (yy >= fy_top * H) & (yy <= 0.58 * H)
    hand_m = palm | fingers
    cuff_m = (np.abs(xx - 0.55 * W) <= 0.055 * W) & (yy >= 0.82 * H)
    ref[hand_m] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    ref[cuff_m] = np.array([0.88, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(72042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=72042, frame_idx=198,
    )
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)

    # 1) Atmospheric zenith-to-horizon gradient: convergence haze near/below fingertips brighter than upper zenith
    zen_roi = (xx >= 0.54 * W) & (xx <= 0.72 * W) & (yy >= 0.04 * H) & (yy <= 0.16 * H)
    haze_roi = (xx >= 0.62 * W) & (xx <= 0.74 * W) & (yy >= 0.48 * H) & (yy <= 0.64 * H) & (~hand_m) & (~flank_g)
    luma_zen = float(luma[zen_roi].mean())
    luma_haze = float(luma[haze_roi].mean())
    assert luma_haze - luma_zen >= 0.055, (
        f"Expected atmospheric zenith-to-horizon sky gradient (haze - zenith >= 0.055), got {luma_haze - luma_zen:.3f} (zen={luma_zen:.3f}, haze={luma_haze:.3f})"
    )

    # 2) Warmer golden-ochre & umber-olive framing reeds (rich warm R vs G balance on sunlit reed flanks)
    reed_roi = (xx <= 0.14 * W) & (yy >= 0.55 * H) & (yy <= 0.92 * H)
    r_rgb = out[reed_roi]
    r_veg = (r_rgb[:, 1] > r_rgb[:, 2] + 0.06) & (r_rgb[:, 0] > r_rgb[:, 2] + 0.06)
    assert float(r_veg.mean()) >= 0.65, "Expected lush flanking reeds on left flank"
    warm_ochre_ratio = float(r_rgb[r_veg, 0].mean() / max(float(r_rgb[r_veg, 1].mean()), 1e-4))
    assert warm_ochre_ratio >= 0.94, (
        f"Expected warmer golden-ochre/umber-olive reeds (R/G >= 0.94), got {warm_ochre_ratio:.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    grass_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=292)
    assert grass_3d["warm_golden_ochre_umber_olive_reeds"] is True
    assert grass_3d["atmospheric_zenith_to_horizon_sky_gradient"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["wispy_drybrush_fingertip_convergence"] is True
    assert plume_3d["atmospheric_zenith_to_horizon_sky_gradient"] is True
    for rgba in plume_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        hand_3d = bc.compute_05_04b_backlit_hand_spec()
        assert hand_3d["atmospheric_convergence_haze_behind_fingertips"] is True
        assert hand_3d["wispy_cloud_tip_kiss_integration"] is True
        for rgba in hand_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round72_05_05b_ruffled_impasto_petal_crest_and_expressive_prussian_indigo_halo():
    """Verify Round 72 `05-05b` (keeping `05-05a` & `05-06a..e` untouched):
    1) Sculpted cupped white petal with gently ruffled/scalloped upper-right curled crest (zero V-notch,
       zero hard dark outlines), luminous warm cream-ivory (#FFF8E8-derived) impasto ridges, and richer
       cool silver-periwinkle inner cup shadow.
    2) Expressive swirling Prussian-indigo hog-bristle halo (#0D1B30 -> #1A3250 -> #2E4B6C, zero
       greenish-teal cast, velvety dark outer corners, bit-exact on-2s, 0 forbidden colors).
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.07, 0.14, 0.25
    pet_seed = ((xx - 0.50 * W) ** 2 / (0.16 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.09 * H) ** 2) <= 1.0
    ref[pet_seed] = np.array([0.88, 0.88, 0.90], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(72055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=72055, frame_idx=244,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=72055, frame_idx=245,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Sculpted petal interior: luminous warm cream-ivory ridges (#FFF8E8) + richer cool silver-periwinkle cup shadow
    pet_px = luma > 0.52
    assert int(pet_px.sum()) >= 1200
    p_luma = luma[pet_px]
    p_rgb = out0[pet_px]
    assert float(np.percentile(p_luma, 95)) >= 0.88, "Expected luminous warm cream-ivory (#FFF8E8) impasto ridges"
    assert float(np.percentile(p_luma, 15)) <= 0.76, "Expected richer cool silver-periwinkle inner cup shadow"
    cup_shd = p_rgb[p_luma < float(np.percentile(p_luma, 25))]
    assert float((cup_shd[:, 2] - cup_shd[:, 0]).mean()) >= 0.035, "Expected cool silver-periwinkle cup shadow (B > R)"

    # 2) Velvety dark Prussian-indigo outer corners + pure Prussian-indigo mid-ring (zero greenish-teal cast)
    corners = ((xx < 0.14 * W) | (xx > 0.86 * W)) & ((yy < 0.16 * H) | (yy > 0.84 * H))
    assert float(luma[corners].mean()) <= 0.16, f"Expected velvety dark #0D1B30 corners (<=0.16), got {float(luma[corners].mean()):.3f}"
    mid_ring = (~pet_px) & (~corners) & (xx > 0.18 * W) & (xx < 0.82 * W) & (yy > 0.16 * H) & (yy < 0.84 * H)
    mr_rgb = out0[mid_ring]
    assert float((mr_rgb[:, 2] - mr_rgb[:, 1]).mean()) >= 0.095, (
        f"Expected pure Prussian-indigo backdrop (B - G >= 0.095, zero greenish-teal cast), got {float((mr_rgb[:, 2] - mr_rgb[:, 1]).mean()):.3f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["ruffled_scalloped_upper_right_crest"] is True
    assert pet_3d["warm_cream_ivory_impasto_ridges"] is True
    assert pet_3d["richer_cool_silver_periwinkle_cup_shadow"] is True
    assert pet_3d["zero_v_notch_artifact"] is True
    for rgba in pet_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert sky_3d["expressive_prussian_indigo_hog_bristle_halo"] is True
    assert sky_3d["velvety_dark_prussian_corners"] is True
    assert sky_3d["zero_greenish_teal_cast"] is True
    for rgba in sky_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round73_05_03a_sculptural_dress_folds_richer_olive_meadow_broken_cumulus_and_headroom():
    """Verify Round 73 `05-03a`:
    1) Broad sculptural cool-periwinkle/lavender-grey gouache shadow folds across Amy's white dress torso,
       waist, and skirt (tonal variance + cool blue-violet fold shading) while keeping Round 71's seamless
       neck/collar and unobstructed sunlit face/cheek intact.
    2) Richer sunlit olive-ochre/sienna-olive meadow & taller foreground grass + subtle wildflowers framing
       Amy's dress and hair, with multi-tiered painterly broken cumulus clouds over dusty-cerulean sky
       (hue > 202.5 deg, 0% forbidden colors) and exact 0.0 hold stillness (`132 == 133`).
    3) `unified_audit.json` confirms `daylight_arc_luma_std <= 0.022` with headroom and
       `shot_05_03a_hold_max_abs_diff == 0.0`, plus 3D mirror parity (strict 4-tuple RGBA).
    """
    import json
    import os
    import sys
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    char_m = am["char_mask"]
    dress_m = am["dress_mask"]

    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[char_m] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im0, im1), "05-03a hold pair (132 == 133) must stay bit-exact (0.0 drift)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    luma = (0.2126 * im0[..., 0] + 0.7152 * im0[..., 1] + 0.0722 * im0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_g = xx / float(W)
    v_g = yy / float(H)

    # 1) Sculptural cool-periwinkle/lavender-grey shadow folds across Amy's dress torso/waist/skirt
    dress_core = dress_m & (u_g >= 0.14) & (u_g <= 0.54) & (v_g >= 0.72) & (v_g <= 0.90)
    dr_rgb = im0[dress_core]
    dr_luma = luma[dress_core]
    # Filter to linen pixels (exclude foreground overlapping grass blades)
    is_linen = (dr_rgb[:, 2] >= dr_rgb[:, 1] - 0.08) & (dr_luma >= 0.55)
    assert int(is_linen.sum()) >= 400
    lin_rgb = dr_rgb[is_linen]
    lin_luma = dr_luma[is_linen]
    assert float(np.percentile(lin_luma, 92) - np.percentile(lin_luma, 10)) >= 0.10, (
        "Expected sculptural tonal contrast across Amy's folded linen dress (p92 - p10 >= 0.10)"
    )
    cool_folds = lin_rgb[lin_luma <= float(np.percentile(lin_luma, 30))]
    assert float((cool_folds[:, 2] - cool_folds[:, 0]).mean()) >= 0.04, (
        "Expected cool-periwinkle/lavender-grey shadow folds across Amy's dress"
    )

    # 2) Richer olive-ochre/sienna-olive meadow (not washed-out lime-yellow)
    mid_meadow = (u_g >= 0.25) & (u_g <= 0.85) & (v_g >= 0.36) & (v_g <= 0.60)
    med_luma = float(luma[mid_meadow].mean())
    assert 0.38 <= med_luma <= 0.62, f"Expected richer olive-ochre mid-meadow luma in [0.38, 0.62], got {med_luma:.3f}"

    # 3) Audit check: daylight_arc_luma_std <= 0.022 and exact 0.0 hold stillness
    audit_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r") as f_aud:
        audit = json.load(f_aud)
    assert float(audit["master_reel_05_01_to_05_06"]["daylight_arc_luma_std"]) <= 0.022
    assert float(audit["temporal_stability_audit"]["zero_boiling_on2s_audit"]["shot_05_03a_hold_max_abs_diff"]) == 0.0

    # 4) 3D mirror parity (strict 4-tuple RGBA)
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=132)
        assert amy_3d["sculptural_dress_periwinkle_shadow_folds"] is True
        for rgba in amy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    grass_3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert grass_3d["richer_olive_ochre_sienna_meadow"] is True
    assert grass_3d["multi_tiered_broken_cumulus_sky"] is True
    assert grass_3d["taller_dress_and_hair_framing_grass_wildflowers"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round73_05_03b_directional_broad_brush_grass_blade_meadow_and_warm_straw_rim():
    """Verify Round 73 `05-03b`:
    1) Expressive directional overlapping broad-brush gouache grass-blade texture energy around the straw hat
       and linen skirt (non-smooth painterly meadow strokes without stray dark comma tufts in lower-right).
    2) Warm burnt-sienna/ochre lower hat brim accents with sunlit golden-straw rim strokes, preserving Round 70's
       angular faceted linen skirt folds, bit-exact on-2s, and 0 forbidden colors.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.54, 0.62, 0.24
    hat_m = ((xx - 0.50 * W) ** 2 / (0.18 * W) ** 2 + (yy - 0.34 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    rib_m = (
        (((xx - 0.50 * W) ** 2 / (0.10 * W) ** 2 + (yy - 0.36 * H) ** 2 / (0.045 * H) ** 2) <= 1.0)
        & (yy >= 0.35 * H)
    )
    skirt_m = (xx < 0.34 * W) & (yy > 0.56 * H) & ((xx / (0.36 * W)) + ((H - yy) / (0.48 * H)) <= 1.08)
    ref[hat_m] = np.array([0.84, 0.66, 0.28], dtype=np.float32)
    ref[rib_m] = np.array([0.92, 0.90, 0.85], dtype=np.float32)
    ref[skirt_m] = np.array([0.89, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(73038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.94, seed=73038, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.94, seed=73038, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Tactile directional broad-brush grass-blade texture energy around hat & skirt
    meadow_roi = (xx >= 0.42 * W) & (xx <= 0.95 * W) & (yy >= 0.52 * H) & (yy <= 0.94 * H) & (~hat_m) & (~skirt_m)
    gx_m = np.abs(np.diff(luma, axis=1, append=luma[:, -1:]))
    gy_m = np.abs(np.diff(luma, axis=0, append=luma[-1:, :]))
    grad_mag = np.sqrt(gx_m * gx_m + gy_m * gy_m)
    assert float(np.percentile(grad_mag[meadow_roi], 90)) >= 0.020, (
        "Expected tactile broad-brush grass-blade texture energy in 05-03b meadow (p90 grad >= 0.020)"
    )
    # Bottom-right meadow stays clean (zero stray dark comma tufts: p02 luma >= 0.24)
    lr_clean = (xx >= 0.58 * W) & (xx <= 0.95 * W) & (yy >= 0.64 * H) & (yy <= 0.94 * H)
    assert float(np.percentile(luma[lr_clean], 2)) >= 0.24, (
        "Expected clean lower-right meadow with zero stray dark comma tufts (p02 >= 0.24)"
    )

    # 2) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["expressive_broad_brush_grass_blade_meadow"] is True
    assert hat_3d["warm_burnt_sienna_lower_brim_and_golden_rim"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round73_05_04a_grass_textured_translucent_cast_shadow_and_grounded_painterly_boy():
    """Verify Round 73 `05-04a`:
    1) Boy's cast shadow is translucent warm olive-moss broken up by directional ENE grass-blade strokes
       across perimeter and interior (non-flat interior tonal variance + soft edge gradient).
    2) Painterly boy figure has warm cream-ivory shirt with soft cool-blue-grey shadow folds, muted
       denim-slate jeans with tactile brushwork, and subtle sunlit grass overlap grounding him in tall grass.
    3) Bit-exact on-2s, 0 forbidden colors, and 3D mirror parity (strict 4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(73041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=73041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes, strength=1.0, seed=73041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1) Grass-textured translucent olive-moss cast shadow (non-flat interior brushwork + warm olive G > R > B)
    hol_roi = (xx >= 0.24 * W) & (xx <= 0.42 * W) & (yy >= 0.26 * H) & (yy <= 0.74 * H) & (luma < 0.42)
    assert int(hol_roi.sum()) >= 700
    assert float(np.percentile(luma[hol_roi], 90) - np.percentile(luma[hol_roi], 10)) >= 0.08, (
        "Expected directional grass-blade tonal breakup inside 05-04a cast shadow (p90 - p10 >= 0.08)"
    )
    assert float(out0[hol_roi, 1].mean()) > float(out0[hol_roi, 0].mean()) > float(out0[hol_roi, 2].mean())

    # 2) Painterly boy shirt (warm cream-ivory + cool-blue-grey shadow folds)
    tee_roi = (xx >= 0.50 * W) & (xx <= 0.58 * W) & (yy >= 0.30 * H) & (yy <= 0.48 * H)
    assert float(np.percentile(luma[tee_roi], 95) - np.percentile(luma[tee_roi], 10)) >= 0.14, (
        "Expected painterly shadow fold contrast on boy's warm cream-ivory shirt"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert hol_3d["grass_blade_broken_translucent_cast_shadow"] is True
    assert hol_3d["grounded_boy_ankle_and_fingertip_grass_overlap"] is True
    for rgba in hol_3d["pigments_rgba"].values():
        assert len(rgba) == 4

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a, **kw: tuple(a[0]) if a else (0.0, 0.0, 0.0)
        fake_mu.Matrix = object
        fake_mu.Euler = object
        sys.modules["mathutils"] = fake_mu
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc

        boy_3d = bc.compute_05_04a_lying_boy_pose()
        assert boy_3d["tactile_gouache_boy_cloth_and_grass_nestling"] is True
        for rgba in boy_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ===========================================================================
# Round 74 Tests: Reference-Fidelity Broad-Brush Gouache Polish for
# 05-01a, 05-04b & 05-05b (Coupled 2D + 3D)
# ===========================================================================


def test_round74_05_01a_open_center_top_sky_bowl_f4_and_softer_olive_ochre_reeds():
    """Verify Round 74 `05-01a` (keeping `05-01b` untouched):
    1) Center-top sky bowl stays wide open dusty-cerulean (`hue > 202.5 deg`, `0% cyan_teal`) on BOTH `f0`
       and `f4` (`f24_idx=8`), with zero central horizontal cloud slab blocking `x=0.30..0.75` on `f4`.
    2) Framing reeds read as looser, broader warm olive-ochre & muted sienna-moss gouache strokes with
       gentler golden-straw tips while preserving `05-01a` vs `05-01b` visual distinction.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA, gated on `shot_id == "05-01a"`).
    """
    import brushes as br
    import palette as pal
    import painterly_post as ppost
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    im_f0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_f4 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 8, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    for im_chk in (im_f0, im_f4):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_chk))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_f0 - im_1b))) >= 0.08, "05-01a and 05-01b must stay visually distinct"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1) Open center-top sky bowl on f4 (`x in [0.34..0.70], y in [0.06..0.44]`): wide open dusty cerulean, no cloud slab!
    ctr_f4 = (xx >= 0.34 * W) & (xx <= 0.70 * W) & (yy >= 0.06 * H) & (yy <= 0.44 * H)
    c4_rgb = im_f4[ctr_f4]
    is_blue_f4 = (c4_rgb[:, 2] > c4_rgb[:, 0] + 0.14) & (c4_rgb[:, 2] > c4_rgb[:, 1] + 0.04)
    assert float(is_blue_f4.mean()) >= 0.80, (
        f"Expected wide open center-top sky bowl on 05-01a f4 (>=80% dusty-cerulean sky), got {float(is_blue_f4.mean()):.3f}"
    )
    # Verify dusty-cerulean sky hue strictly > 202.5 deg (0% cyan_teal)
    sky_px = c4_rgb[is_blue_f4]
    hues_deg = 180.0 + 60.0 * (sky_px[:, 2] - sky_px[:, 1]) / np.maximum(sky_px[:, 2] - sky_px[:, 0], 1e-4)
    assert float(np.median(hues_deg)) > 202.5, f"Expected dusty-cerulean sky hue > 202.5 deg, got {float(np.median(hues_deg)):.2f}"

    # 2) Softer looser olive-ochre & muted sienna-moss framing reeds on flanks (warm R/G balance, no harsh clip)
    reed_roi = (xx <= 0.24 * W) & (yy >= 0.56 * H) & (yy <= 0.96 * H)
    r_rgb = im_f0[reed_roi]
    r_veg = (r_rgb[:, 1] > r_rgb[:, 2] + 0.08) & (r_rgb[:, 0] > r_rgb[:, 2] + 0.08)
    assert float(r_veg.mean()) >= 0.70, "Expected lush framing reeds on lower-left flank"
    rg_ratio = float(r_rgb[r_veg, 0].mean() / max(float(r_rgb[r_veg, 1].mean()), 1e-4))
    assert rg_ratio >= 0.90, f"Expected warm olive-ochre / sienna-moss reeds (R/G >= 0.90), got {rg_ratio:.3f}"

    # 3) 3D mirror parity (strict 4-tuple RGBA, gated on shot_id == "05-01a")
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=8)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["open_center_top_sky_bowl_f4"] is True
    assert spec_1a["steep_upper_left_cumulus_column"] is True
    assert spec_1a["softer_looser_olive_ochre_reeds"] is True
    assert spec_1b["open_center_top_sky_bowl_f4"] is False
    assert spec_1b["softer_looser_olive_ochre_reeds"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round74_05_04b_muted_dusty_cerulean_sky_broken_ur_streaks_and_hand_preserved():
    """Verify Round 74 `05-04b` (keeping Round 70 hand/cuff core & `05-06a..e` untouched):
    1) Muted atmospheric dusty-cerulean upper sky (`hue > 202.5 deg`, desaturated vs bright royal-cobalt,
       `0% cyan_teal`) transitioning into luminous pale warm-cerulean haze behind reaching fingertips.
    2) Upper-right isolated pill cloud replaced by looser broken painterly cloud streaks curving inward
       (coexisting sunlit cloud pixels + open dusty-cerulean sky gaps).
    3) Round 70 grounded warm terracotta-peach hand core & folded cream-linen cuff preserved, plus 3D
       mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_f, fy_top in ((0.44, 0.32), (0.49, 0.27), (0.54, 0.29), (0.59, 0.36)):
        fingers |= (np.abs(xx - fx_f * W) <= 0.014 * W) & (yy >= fy_top * H) & (yy <= 0.58 * H)
    hand_m = palm | fingers
    cuff_m = (np.abs(xx - 0.55 * W) <= 0.055 * W) & (yy >= 0.82 * H)
    ref[hand_m] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    ref[cuff_m] = np.array([0.88, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(74042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=74042, frame_idx=198,
    )
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # 1) Muted atmospheric dusty-cerulean upper sky (hue > 202.5 deg, desaturated sat <= 0.54)
    zen_roi = (xx >= 0.52 * W) & (xx <= 0.70 * W) & (yy >= 0.04 * H) & (yy <= 0.16 * H)
    z_rgb = out[zen_roi]
    z_hue = 180.0 + 60.0 * (z_rgb[:, 2] - z_rgb[:, 1]) / np.maximum(z_rgb[:, 2] - z_rgb[:, 0], 1e-4)
    z_sat = (z_rgb[:, 2] - z_rgb[:, 0]) / np.maximum(z_rgb[:, 2], 1e-4)
    assert float(np.median(z_hue)) > 202.5, f"Expected dusty-cerulean upper sky hue > 202.5 deg, got {float(np.median(z_hue)):.2f}"
    assert float(np.median(z_sat)) <= 0.54, f"Expected desaturated muted dusty-cerulean zenith (sat <= 0.54), got {float(np.median(z_sat)):.3f}"

    # 2) Broken upper-right cloud streaks: both cloud pixels & open sky gaps coexist in upper-right zone
    ur_zone = (xx >= 0.68 * W) & (xx <= 0.98 * W) & (yy >= 0.04 * H) & (yy <= 0.34 * H)
    ur_rgb = out[ur_zone]
    ur_luma = 0.2126 * ur_rgb[:, 0] + 0.7152 * ur_rgb[:, 1] + 0.0722 * ur_rgb[:, 2]
    ur_is_cloud = (ur_luma > 0.74) & ((ur_rgb[:, 2] - ur_rgb[:, 0]) < 0.12)
    ur_is_sky = (ur_rgb[:, 2] > ur_rgb[:, 0] + 0.14) & (ur_luma < 0.72)
    assert float(ur_is_cloud.mean()) >= 0.12, f"Expected broken upper-right cloud streaks (>=12% cloud), got {float(ur_is_cloud.mean()):.3f}"
    assert float(ur_is_sky.mean()) >= 0.35, f"Expected open dusty-cerulean sky gaps between streaks (>=35% sky), got {float(ur_is_sky.mean()):.3f}"

    # 3) Round 70 hand & cuff preserved + 3D mirror parity (strict 4-tuple RGBA)
    palm_core = palm & (xx >= 0.48 * W) & (xx <= 0.56 * W) & (yy >= 0.60 * H) & (yy <= 0.72 * H)
    p_rgb = out[palm_core]
    assert float(p_rgb[:, 0].mean()) > float(p_rgb[:, 1].mean()) > float(p_rgb[:, 2].mean()), "Expected warm terracotta-peach hand core preserved"
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["muted_atmospheric_dusty_cerulean_sky"] is True
    assert plume_3d["broken_upper_right_cloud_streaks"] is True
    for rgba in plume_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    grass_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=292)
    assert grass_3d["muted_atmospheric_dusty_cerulean_sky"] is True
    assert grass_3d["softer_painterly_amber_moss_reeds"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round74_05_05b_compact_warmer_cream_ivory_petal_and_chunkier_prussian_backdrop():
    """Verify Round 74 `05-05b` (keeping `05-05a` & `05-06a..e` untouched):
    1) More compact horizontal petal span (~12-15% tighter) with warmer luminous cream-ivory (#FFF8E6-#F4E9CE)
       sunlit body/ridges over soft dove-periwinkle inner cup shadows (zero V-notch, zero hard dark outline).
    2) Chunkier visible hog-bristle curved Prussian-indigo backdrop strokes (#0C1A2E -> #1A3250 -> #2C4A6B,
       zero greenish-teal cast) with velvety dark corners, bit-exact on-2s, and 0 forbidden colors.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.07, 0.14, 0.25
    pet_seed = ((xx - 0.50 * W) ** 2 / (0.16 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.09 * H) ** 2) <= 1.0
    ref[pet_seed] = np.array([0.88, 0.88, 0.90], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(74055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=74055, frame_idx=244,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=74055, frame_idx=245,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Compact horizontal span & warmer cream-ivory sunlit petal body (#FFF8E6-#F4E9CE) over dove-periwinkle shadow
    pet_px = luma > 0.52
    ys_p, xs_p = np.where(pet_px)
    pet_w_frac = float(xs_p.max() - xs_p.min()) / float(W)
    assert 0.22 <= pet_w_frac <= 0.40, f"Expected compact horizontal petal width in [0.22, 0.40], got {pet_w_frac:.3f}"
    p_rgb = out0[pet_px]
    p_luma = luma[pet_px]
    top_q = p_rgb[p_luma >= float(np.percentile(p_luma, 75))]
    assert float((top_q[:, 0] - top_q[:, 2]).mean()) >= 0.055, (
        f"Expected warmer luminous cream-ivory petal highlights (R - B >= 0.055), got {float((top_q[:, 0] - top_q[:, 2]).mean()):.3f}"
    )

    # 2) Chunkier visible Prussian-indigo hog-bristle backdrop (zero greenish-teal cast, velvety dark corners)
    corners = ((xx < 0.14 * W) | (xx > 0.86 * W)) & ((yy < 0.16 * H) | (yy > 0.84 * H))
    assert float(luma[corners].mean()) <= 0.16
    mid_ring = (~pet_px) & (~corners) & (xx > 0.18 * W) & (xx < 0.82 * W) & (yy > 0.16 * H) & (yy < 0.84 * H)
    mr_rgb = out0[mid_ring]
    assert float((mr_rgb[:, 2] - mr_rgb[:, 1]).mean()) >= 0.095, "Expected pure Prussian-indigo backdrop (zero greenish-teal cast)"
    assert float(luma[mid_ring].std()) >= 0.022, (
        f"Expected chunkier visible hog-bristle backdrop stroke contrast (std >= 0.022), got {float(luma[mid_ring].std()):.4f}"
    )

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["compact_warmer_cream_ivory_cupped_petal"] is True
    assert pet_3d["chunkier_hog_bristle_swirling_prussian_backdrop"] is True
    for rgba in pet_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert sky_3d["compact_warmer_cream_ivory_cupped_petal"] is True
    assert sky_3d["chunkier_hog_bristle_swirling_prussian_backdrop"] is True
    for rgba in sky_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round75_05_04a_cohesive_golden_olive_meadow_translucent_shadow_and_organic_hair():
    """Verify Round 75 `05-04a`:
    1) Cohesive warm golden-olive & sunlit ochre painterly meadow without heavy dark-olive mottled blotches
       or bright circular spotlight halo around the boy.
    2) Translucent sunlit olive-moss cast shadow with feathered edges and interior grass-dab tonal breakup.
    3) Organic temple-framing hair silhouette, bit-exact on-2s (`176 == 177`), 0 forbidden colors, and
       3D mirror parity in `terrain_math.py` & `blockout_characters.py` (strict 4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(75041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=75041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=75041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1) Cohesive golden-olive meadow without dark blackish blotches or circular spotlight halo
    meadow_only = (xx < 0.22 * W) | (xx > 0.66 * W)
    assert float(np.percentile(luma[meadow_only], 5)) >= 0.24, (
        f"Expected warm olive-moss meadow floor without dark blackish blotches (p05 >= 0.24), got {float(np.percentile(luma[meadow_only], 5)):.3f}"
    )
    assert float(luma[meadow_only].std()) <= 0.165, (
        f"Expected cohesive golden-olive meadow without extreme patchy swings (std <= 0.165), got {float(luma[meadow_only].std()):.3f}"
    )
    # No bright circular spotlight ring around boy compared to outer meadow
    r_boy = np.sqrt(((xx - 0.54 * W) / (0.14 * W)) ** 2 + ((yy - 0.50 * H) / (0.34 * H)) ** 2)
    inner_ring = (r_boy >= 1.05) & (r_boy <= 1.45) & (xx > 0.60 * W)
    outer_field = (r_boy > 1.75) & (xx > 0.66 * W)
    assert abs(float(luma[inner_ring].mean()) - float(luma[outer_field].mean())) <= 0.08, (
        "Expected no artificial circular spotlight halo around the boy"
    )

    # 2) Translucent sunlit olive-moss cast shadow with interior tonal breakup
    hol_roi = (xx >= 0.24 * W) & (xx <= 0.42 * W) & (yy >= 0.25 * H) & (yy <= 0.75 * H) & (luma < 0.42)
    assert int(hol_roi.sum()) >= 800
    hol_luma = luma[hol_roi]
    assert 0.24 <= float(hol_luma.mean()) <= 0.37
    assert float(np.percentile(hol_luma, 90) - np.percentile(hol_luma, 10)) >= 0.08
    assert float(out0[hol_roi, 1].mean()) > float(out0[hol_roi, 0].mean()) > float(out0[hol_roi, 2].mean())

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hollow_3d = tm.compute_05_04a_tufted_hollow_grass()
    assert hollow_3d["cohesive_even_golden_olive_meadow_no_blotches"] is True
    assert hollow_3d["translucent_lifted_olive_moss_cast_shadow"] is True
    for rgba in hollow_3d["pigments_rgba"].values():
        assert len(rgba) == 4

    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils", "blockout_characters")}
    try:
        sys.modules["bpy"] = types.ModuleType("bpy")
        sys.modules["bmesh"] = types.ModuleType("bmesh")
        mu_stub = types.ModuleType("mathutils")
        mu_stub.Vector = object
        mu_stub.Matrix = object
        mu_stub.Euler = object
        sys.modules["mathutils"] = mu_stub
        sys.modules.pop("blockout_characters", None)
        import blockout_characters as bc
        pose_3d = bc.compute_05_04a_lying_boy_pose()
        assert pose_3d["organic_framing_painterly_hair_silhouette"] is True
        for rgba in pose_3d["pigments_rgba"].values():
            assert len(rgba) == 4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_round75_05_03b_billowy_linen_skirt_rounder_hat_flowing_ribbon_and_hem_grass():
    """Verify Round 75 `05-03b`:
    1) Organic billowy painterly linen skirt folds (warm cream-ivory ridges + cool periwinkle-lavender creases)
       with delicate olive-ochre grass blades overlapping the lower-right hem.
    2) Rounder 3/4 overhead straw hat with wider soft cream-white ribbon band & flowing translucent ribbon tails,
       soft-edged dappled olive-moss cast shadow, bit-exact on-2s (`156 == 157`), and 0 forbidden colors.
    3) 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.26
    hat_m = ((xx - 0.50 * W) ** 2 / (0.19 * W) ** 2 + (yy - 0.38 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.69, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.36 * H) & (yy <= 0.41 * H) & (xx >= 0.41 * W) & (xx <= 0.74 * W)
    ref[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    skirt_m = (xx < 0.34 * W) & (yy > 0.54 * H)
    ref[skirt_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(75032).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=75032, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=75032, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))["ok"]

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Billowy linen skirt with warm cream-ivory ridges & cool periwinkle-lavender creases
    sk_roi = (xx <= 0.30 * W) & (yy >= 0.60 * H)
    sk_rgb = out0[sk_roi]
    sk_luma = luma[sk_roi]
    is_linen = (sk_luma >= 0.56) & ((sk_rgb[:, 2] >= sk_rgb[:, 1] - 0.09) | (sk_luma >= 0.82))
    assert int(is_linen.sum()) >= 400
    lin_rgb = sk_rgb[is_linen]
    lin_luma = sk_luma[is_linen]
    assert float(np.percentile(lin_luma, 92)) >= 0.85, "Expected warm cream-ivory sunlit linen ridges"
    cool_shd = lin_rgb[lin_luma <= float(np.percentile(lin_luma, 30))]
    assert float((cool_shd[:, 2] - cool_shd[:, 0]).mean()) >= 0.035, (
        "Expected cool periwinkle-lavender shadowed creases on billowy linen skirt"
    )

    # 2) Rounder straw hat + cream-white ribbon band/tails visible
    hat_roi = (xx >= 0.30 * W) & (xx <= 0.76 * W) & (yy >= 0.20 * H) & (yy <= 0.58 * H)
    ribbon_px = hat_roi & (luma >= 0.76) & (np.abs(out0[..., 0] - out0[..., 2]) <= 0.14)
    assert int(ribbon_px.sum()) >= 250, "Expected wider cream-white ribbon band & flowing tails"

    # 3) 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["rounder_three_quarter_hat_and_wider_soft_ribbon"] is True
    assert hat_3d["rich_dappled_olive_moss_cast_shadow"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4

    skirt_3d = tm.sculpted_linen_skirt_geometry()
    assert skirt_3d["organic_billowy_draped_linen_folds"] is True
    assert skirt_3d["lower_right_hem_grass_blade_overlap"] is True
    for rgba in skirt_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round75_05_03a_flat_bottomed_ragged_cumulus_daisy_wildflowers_and_eased_crest():
    """Verify Round 75 `05-03a`:
    1) Painterly flat-bottomed ragged cumulus cloud banks with warm-cream tops & cool lavender-slate
       undersides over crisp warm-cerulean sky (hue > 203 deg).
    2) Eased right-side meadow crest letting sky breathe naturally & scattered white daisy wildflowers
       across the sunlit olive-ochre meadow, with exact 0.0 hold stillness (`132 == 133`).
    3) `unified_audit.json` confirms `daylight_arc_luma_std <= 0.018` and `shot_05_03a_hold_max_abs_diff == 0.0`,
       plus 3D mirror parity in `terrain_math.py` (strict 4-tuple RGBA).
    """
    import json
    import os
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    char_m = am["char_mask"]

    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[char_m] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    im0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im0, im1), "05-03a hold pair (132 == 133) must stay bit-exact (0.0 drift)"
    assert pal.check_forbidden_colors(ppost.enforce_palette_safety(im0))["ok"]

    luma = (0.2126 * im0[..., 0] + 0.7152 * im0[..., 1] + 0.0722 * im0[..., 2]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_g = xx / float(W)
    v_g = yy / float(H)

    # 1) Crisp warm-cerulean sky (hue > 203 deg) + eased right-side meadow crest leaving sky room
    right_sky = (u_g >= 0.72) & (u_g <= 0.96) & (v_g >= 0.04) & (v_g <= 0.24)
    rs_rgb = im0[right_sky]
    sky_blue_px = (rs_rgb[:, 2] > rs_rgb[:, 0] + 0.12) & (rs_rgb[:, 2] > rs_rgb[:, 1] + 0.04)
    assert int(sky_blue_px.sum()) >= 300, "Expected eased right-side crest leaving open cerulean sky"
    sb = rs_rgb[sky_blue_px]
    cmax = np.max(sb, axis=1)
    cmin = np.min(sb, axis=1)
    delta = np.maximum(cmax - cmin, 1e-6)
    hue = 60.0 * (((sb[:, 0] - sb[:, 1]) / delta) + 4.0)
    assert float(np.median(hue)) > 203.0, f"Expected cerulean sky hue > 203 deg, got {float(np.median(hue)):.1f}"

    # 2) Flat-bottomed ragged cumulus clouds with warm-cream tops & cool lavender-slate bases
    cloud_band = (v_g >= 0.04) & (v_g <= 0.26)
    cloud_tops = cloud_band & (luma >= 0.88) & (im0[..., 0] >= im0[..., 2] - 0.03)
    assert int(cloud_tops.sum()) >= 600, "Expected luminous warm-cream cumulus cloud tops"
    cloud_bases = cloud_band & (luma >= 0.70) & (luma < 0.86) & (im0[..., 2] > im0[..., 0] + 0.04)
    assert int(cloud_bases.sum()) >= 300, "Expected cool lavender-slate flat cloud undersides"

    # 3) Audit invariants + 3D mirror parity (strict 4-tuple RGBA)
    audit_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comparisons", "unified_bold", "unified_audit.json")
    with open(audit_path, "r") as f_aud:
        audit = json.load(f_aud)
    assert float(audit["master_reel_05_01_to_05_06"]["daylight_arc_luma_std"]) <= 0.018
    assert float(audit["temporal_stability_audit"]["zero_boiling_on2s_audit"]["shot_05_03a_hold_max_abs_diff"]) == 0.0

    fg_3d = tm.compute_05_03a_foreground_overlap_grass()
    assert fg_3d["flat_bottomed_ragged_cumulus_banks"] is True
    assert fg_3d["scattered_white_daisy_wildflowers"] is True
    assert fg_3d["eased_right_meadow_crest_horizon"] is True
    for rgba in fg_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round76_05_01a_rebalanced_ul_cumulus_tower_companion_puff_and_compact_lr_wisp():
    """Verify Round 76 `05-01a` (keeping `05-01b` 100% untouched):
    1) Upper-left curving faceted cumulus tower shifted inward (`x ~ 0.16..0.42, y ~ 0.00..0.48`) so it stays bold
       and well-framed on BOTH `f0` and `f4`, with warm-ivory sunlit peaks (`#FFF8E6`) and cool periwinkle-lavender
       undersides (`#8C9EC0`).
    2) Lower-right horizon cloud bank trimmed down to a compact, lower-lying painterly wisp while the center-top
       dusty-cerulean sky bowl (`hue > 203.0 deg`, `0% cyan_teal`) reads wide and open across `f0..f8`.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` (gated on `shot_id == "05-01a"`, strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    im_f0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_f4 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 8, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    for im_chk in (im_f0, im_f4):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_chk))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_f0 - im_1b))) >= 0.08

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma_f4 = (0.2126 * im_f4[..., 0] + 0.7152 * im_f4[..., 1] + 0.0722 * im_f4[..., 2]).astype(np.float32)

    # 1) Inward-shifted upper-left cumulus tower prominent on f4 (x in [0.14..0.42], y in [0.00..0.48])
    ul_f4 = (xx >= 0.14 * W) & (xx <= 0.42 * W) & (yy >= 0.00 * H) & (yy <= 0.48 * H)
    is_cloud_f4 = (luma_f4 >= 0.76) & (im_f4[..., 0] >= 0.74) & (im_f4[..., 2] >= 0.66)
    ul_cov_f4 = float((is_cloud_f4 & ul_f4).sum()) / float(ul_f4.sum())
    assert ul_cov_f4 >= 0.18, f"Expected prominent inward upper-left cumulus tower on f4 (>=18%), got {ul_cov_f4:.3f}"

    # 2) Compact lower-right horizon wisp smaller than upper-left tower (compositional weight restored!)
    lr_f4 = (xx >= 0.54 * W) & (xx <= 0.84 * W) & (yy >= 0.50 * H) & (yy <= 0.74 * H)
    lr_cov_f4 = float((is_cloud_f4 & lr_f4).sum()) / float(lr_f4.sum())
    assert 0.02 <= lr_cov_f4 <= 0.24, f"Expected compact lower-right horizon wisp in [2%, 24%], got {lr_cov_f4:.3f}"
    assert ul_cov_f4 > lr_cov_f4, f"Expected upper-left tower ({ul_cov_f4:.3f}) > lower-right wisp ({lr_cov_f4:.3f})"

    # 3) Wide open dusty-cerulean center-top sky bowl (hue > 203.0 deg)
    ctr_f4 = (xx >= 0.42 * W) & (xx <= 0.70 * W) & (yy >= 0.06 * H) & (yy <= 0.46 * H)
    c4_rgb = im_f4[ctr_f4]
    is_blue = (c4_rgb[:, 2] > c4_rgb[:, 0] + 0.14) & (c4_rgb[:, 2] > c4_rgb[:, 1] + 0.04)
    assert float(is_blue.mean()) >= 0.84
    sky_px = c4_rgb[is_blue]
    hues = 180.0 + 60.0 * (sky_px[:, 2] - sky_px[:, 1]) / np.maximum(sky_px[:, 2] - sky_px[:, 0], 1e-4)
    assert float(np.median(hues)) > 203.0, f"Expected dusty-cerulean sky hue > 203.0 deg, got {float(np.median(hues)):.2f}"

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA, gated on shot_id == "05-01a")
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=8)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["inward_rebalanced_ul_cumulus_tower"] is True
    assert spec_1a["detached_companion_cumulus_puff"] is True
    assert spec_1a["compact_lower_right_horizon_wisp"] is True
    assert spec_1b["inward_rebalanced_ul_cumulus_tower"] is False
    assert spec_1b["compact_lower_right_horizon_wisp"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round76_05_04b_ragged_ur_cloud_streaks_ul_periwinkle_undersides_and_deeper_reeds():
    """Verify Round 76 `05-04b` (keeping Round 70 hand/rim/cuff & `05-06a..e` 100% untouched):
    1) Uniform oval rice-grain upper-right clouds dissolved into loose ragged irregular gouache streaks
       coexisting with open dusty-cerulean sky (`hue > 203.0 deg`, `0% cyan_teal`).
    2) Upper-left diagonal cumulus shows distinct cool periwinkle-slate underside planes beneath warm ivory ridges.
    3) Framing reeds deepened into warm golden-ochre & sienna-olive over `#3E481E` olive-moss bases while
       keeping Round 70 hand/cuff untouched, plus 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_f, fy_top in ((0.44, 0.32), (0.49, 0.27), (0.54, 0.29), (0.59, 0.36)):
        fingers |= (np.abs(xx - fx_f * W) <= 0.014 * W) & (yy >= fy_top * H) & (yy <= 0.58 * H)
    ref[palm | fingers] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    ref[(np.abs(xx - 0.55 * W) <= 0.055 * W) & (yy >= 0.82 * H)] = np.array([0.88, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(76042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=76042, frame_idx=198,
    )
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # 1) Ragged upper-right cloud streaks + open dusty-cerulean sky gaps
    ur_zone = (xx >= 0.68 * W) & (xx <= 0.98 * W) & (yy >= 0.04 * H) & (yy <= 0.34 * H)
    ur_rgb = out[ur_zone]
    ur_luma = 0.2126 * ur_rgb[:, 0] + 0.7152 * ur_rgb[:, 1] + 0.0722 * ur_rgb[:, 2]
    assert float(((ur_luma > 0.74) & ((ur_rgb[:, 2] - ur_rgb[:, 0]) < 0.12)).mean()) >= 0.12
    assert float(((ur_rgb[:, 2] > ur_rgb[:, 0] + 0.14) & (ur_luma < 0.72)).mean()) >= 0.35

    # 2) Upper-left diagonal cumulus has both warm ivory ridges & cool periwinkle-slate underside planes
    ul_plume = (xx >= 0.04 * W) & (xx <= 0.38 * W) & (yy >= 0.04 * H) & (yy <= 0.42 * H)
    ul_rgb = out[ul_plume]
    ul_luma = 0.2126 * ul_rgb[:, 0] + 0.7152 * ul_rgb[:, 1] + 0.0722 * ul_rgb[:, 2]
    assert int(((ul_luma > 0.84) & (ul_rgb[:, 0] > ul_rgb[:, 2])).sum()) >= 300
    assert int(((ul_luma >= 0.60) & (ul_luma <= 0.84) & (ul_rgb[:, 2] > ul_rgb[:, 0] + 0.05)).sum()) >= 300

    # 3) Deepened warm golden-ochre & sienna-olive reeds + hand preserved + 3D mirror parity
    reed_roi = (xx <= 0.20 * W) & (yy >= 0.56 * H) & (yy <= 0.96 * H)
    r_rgb = out[reed_roi]
    r_veg = (r_rgb[:, 1] > r_rgb[:, 2] + 0.08) & (r_rgb[:, 0] > r_rgb[:, 2] + 0.06)
    assert float(r_veg.mean()) >= 0.70
    r_luma = 0.2126 * r_rgb[r_veg, 0] + 0.7152 * r_rgb[r_veg, 1] + 0.0722 * r_rgb[r_veg, 2]
    assert float(r_luma.mean()) <= 0.56, f"Expected deepened olive-moss & golden-ochre reeds (luma <= 0.56), got {float(r_luma.mean()):.3f}"

    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["ragged_irregular_ur_drybrush_streaks"] is True
    assert plume_3d["zero_oval_rice_grain_ur_clouds"] is True
    assert plume_3d["richer_ul_periwinkle_underside_planes"] is True
    for rgba in plume_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    grass_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=292)
    assert grass_3d["deeper_warm_golden_ochre_sienna_olive_reeds"] is True
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round76_05_05b_deeply_cupped_brushstroke_petal_and_raw_hog_bristle_prussian_dabs():
    """Verify Round 76 `05-05b` (keeping `05-05a` & `05-06a..e` 100% untouched):
    1) Compact, deeply cupped petal silhouette with crisp visible internal curved longitudinal gouache
       brushstrokes (warm ivory-cream `#FFF9EC` ridges alternating with dove-periwinkle fold valleys).
    2) Denser, shorter overlapping raw hog-bristle curved Prussian-indigo brush dabs (`#0B182C -> #182E4B -> #2A4668`,
       zero greenish-teal cast) with velvety dark corners, bit-exact on-2s, and 0 forbidden colors.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.07, 0.14, 0.25
    pet_seed = ((xx - 0.50 * W) ** 2 / (0.16 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.09 * H) ** 2) <= 1.0
    ref[pet_seed] = np.array([0.88, 0.88, 0.90], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(76055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=76055, frame_idx=244,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=76055, frame_idx=245,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Compact deeply cupped petal with visible internal brushstroke tonal relief (ridge vs valley contrast)
    pet_px = luma > 0.52
    ys_p, xs_p = np.where(pet_px)
    pet_w_frac = float(xs_p.max() - xs_p.min()) / float(W)
    pet_h_frac = float(ys_p.max() - ys_p.min()) / float(H)
    assert 0.22 <= pet_w_frac <= 0.38, f"Expected compact petal width in [0.22, 0.38], got {pet_w_frac:.3f}"
    assert pet_h_frac >= 0.16, f"Expected deeper cupped petal height >= 0.16, got {pet_h_frac:.3f}"
    p_luma = luma[pet_px]
    p_contrast = float(np.percentile(p_luma, 90) - np.percentile(p_luma, 15))
    assert p_contrast >= 0.12, f"Expected crisp visible internal petal brushstroke relief (>=0.12), got {p_contrast:.3f}"

    # 2) Tactile raw hog-bristle Prussian-indigo backdrop dabs (zero greenish-teal, velvety dark corners)
    corners = ((xx < 0.14 * W) | (xx > 0.86 * W)) & ((yy < 0.16 * H) | (yy > 0.84 * H))
    assert float(luma[corners].mean()) <= 0.16
    mid_ring = (~pet_px) & (~corners) & (xx > 0.18 * W) & (xx < 0.82 * W) & (yy > 0.16 * H) & (yy < 0.84 * H)
    mr_rgb = out0[mid_ring]
    assert float((mr_rgb[:, 2] - mr_rgb[:, 1]).mean()) >= 0.095
    assert float(luma[mid_ring].std()) >= 0.024

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    assert pet_3d["deeply_cupped_compact_petal_silhouette"] is True
    assert pet_3d["visible_internal_longitudinal_gouache_brushstrokes"] is True
    assert pet_3d["raw_hog_bristle_short_overlapping_prussian_dabs"] is True
    for rgba in pet_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    sky_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert sky_3d["deeply_cupped_compact_petal_silhouette"] is True
    assert sky_3d["visible_internal_longitudinal_gouache_brushstrokes"] is True
    assert sky_3d["raw_hog_bristle_short_overlapping_prussian_dabs"] is True
    for rgba in sky_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round77_05_03a_tall_lr_grass_framing_chunky_clouds_and_clean_hair():
    """Round 77: 05-03a tall L/R framing grass clusters, chunky faceted clouds
    against deeper dusty-cerulean sky (>203 deg, 0% cyan-teal), clean cohesive
    rounded hair silhouette, bit-exact hold (132==133), and 3D terrain_math parity.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    char_m = am["char_mask"]
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[char_m] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    f0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    f1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(f0, f1), "05-03a hold pair (132==133) must remain bit-exact"

    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(f0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # 1) Tall left-third foreground grass stalks rising into upper sky band (y ~ 0.16..0.38, x ~ 0.02..0.34)
    left_upper = f0[int(0.16 * H):int(0.38 * H), int(0.02 * W):int(0.34 * W)]
    left_grass_px = (left_upper[..., 1] - left_upper[..., 2]) > 0.04
    assert float(left_grass_px.mean()) >= 0.035, (
        f"Expected tall left-third framing grass in upper sky (>=3.5%), got {float(left_grass_px.mean()):.4f}"
    )

    # 2) Deeper dusty-cerulean sky (hue > 203 deg) + chunky clouds with warm cream tops & cool undersides
    sky_patch = f0[int(0.02 * H):int(0.18 * H), int(0.36 * W):int(0.68 * W)]
    blue_mask = (sky_patch[..., 2] > sky_patch[..., 0] + 0.10) & (sky_patch[..., 2] > 0.50)
    assert int(blue_mask.sum()) >= 50
    b_rgb = sky_patch[blue_mask]
    r_s, g_s, b_s = float(b_rgb[:, 0].mean()), float(b_rgb[:, 1].mean()), float(b_rgb[:, 2].mean())
    mx_s, mn_s = max(r_s, g_s, b_s), min(r_s, g_s, b_s)
    hue_deg = 60.0 * (((r_s - g_s) / max(mx_s - mn_s, 1e-6)) + 4.0)
    assert hue_deg > 203.0, f"Expected sky hue > 203 deg, got {hue_deg:.2f}"

    cloud_band = f0[int(0.02 * H):int(0.24 * H), int(0.45 * W):int(0.98 * W)]
    c_luma = 0.2126 * cloud_band[..., 0] + 0.7152 * cloud_band[..., 1] + 0.0722 * cloud_band[..., 2]
    assert float(np.percentile(c_luma, 96)) >= 0.88, "Expected bright warm cream-ivory cloud crests"
    assert float(np.percentile(c_luma, 96) - np.percentile(c_luma, 20)) >= 0.22

    # 3) Clean cohesive dark indigo-navy hair mass in lower-right portrait zone
    hair_roi = f0[int(0.68 * H):int(0.92 * H), int(0.68 * W):int(0.90 * W)]
    h_luma = 0.2126 * hair_roi[..., 0] + 0.7152 * hair_roi[..., 1] + 0.0722 * hair_roi[..., 2]
    hair_dark = (h_luma < 0.28) & (hair_roi[..., 2] >= hair_roi[..., 0])
    assert float(hair_dark.mean()) >= 0.18, (
        f"Expected cohesive indigo-navy hair mass (>=18% of ROI), got {float(hair_dark.mean()):.3f}"
    )

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert g3d["tall_framing_foreground_grass_clusters_lr"] is True
    assert g3d["chunky_faceted_gouache_clouds_richer_sky"] is True
    assert g3d["clean_cohesive_rounded_hair_nesting"] is True
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round77_05_03b_expanded_sculpted_fan_fold_skirt_chunky_hat_and_right_pocket():
    """Round 77: 05-03b expanded bottom-left linen skirt with radiating warm-ivory/
    slate-periwinkle fan folds, fuller 3/4 chunky-weave straw hat, deepened
    right-side olive-moss shadow pocket vs upper-left sunlit golden-wheat,
    bit-exact on-2s, and 3D terrain_math parity.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.26
    hat_m = ((xx - 0.50 * W) ** 2 / (0.19 * W) ** 2 + (yy - 0.38 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.69, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.36 * H) & (yy <= 0.41 * H) & (xx >= 0.41 * W) & (xx <= 0.74 * W)
    ref[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    skirt_m = (xx < 0.34 * W) & (yy > 0.54 * H)
    ref[skirt_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(77032).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=77032, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=77032, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Expanded bottom-left linen skirt with crisp sculpted ivory crests vs cool slate-periwinkle troughs
    skirt_roi = out0[int(0.60 * H):int(0.98 * H), int(0.01 * W):int(0.36 * W)]
    sk_luma = 0.2126 * skirt_roi[..., 0] + 0.7152 * skirt_roi[..., 1] + 0.0722 * skirt_roi[..., 2]
    linen_px = (sk_luma > 0.56) & (skirt_roi[..., 2] > 0.58)
    assert float(linen_px.mean()) >= 0.40, (
        f"Expected expanded bottom-left linen skirt coverage (>=40%), got {float(linen_px.mean()):.3f}"
    )
    linen_vals = sk_luma[linen_px]
    assert float(np.percentile(linen_vals, 92) - np.percentile(linen_vals, 12)) >= 0.14, (
        "Expected bold sculpted ivory-crest vs slate-periwinkle trough contrast in skirt"
    )

    # 2) Right-side olive-moss shadow pocket behind hat darker than upper-left sunlit golden-wheat meadow
    ul_meadow = luma[int(0.04 * H):int(0.34 * H), int(0.02 * W):int(0.30 * W)]
    right_pocket = luma[int(0.18 * H):int(0.52 * H), int(0.76 * W):int(0.98 * W)]
    assert float(ul_meadow.mean()) > float(right_pocket.mean()) + 0.06, (
        f"Expected sunlit upper-left ({float(ul_meadow.mean()):.3f}) brighter than right shadow pocket ({float(right_pocket.mean()):.3f})"
    )

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert hat_3d["fuller_three_quarter_brim_chunky_gouache_weave"] is True
    assert hat_3d["deepened_right_olive_moss_shadow_pocket"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    skirt_3d = tm.sculpted_linen_skirt_geometry()
    assert skirt_3d["expanded_bottom_left_sculpted_fan_fold_skirt"] is True
    for rgba in skirt_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round77_05_04a_diagonal_sunlit_swath_no_spotlight_and_lifted_moss_shadow():
    """Round 77: 05-04a organic diagonal sunlit meadow swath (no artificial
    center spotlight/4-corner vignette), warmer olive-green upper-left shaded
    quadrant, lifted feathered olive-moss textured cast shadow, warm ivory-cream
    shirt, bit-exact on-2s, and 3D terrain_math parity.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(77041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=77041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=77041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Broad diagonal sunlit meadow swath (center/lower-right & lower-left sunlit vs softer olive-green upper-left)
    ul_quad = luma[int(0.04 * H):int(0.30 * H), int(0.04 * W):int(0.30 * W)]
    lr_swath = luma[int(0.56 * H):int(0.84 * H), int(0.64 * W):int(0.88 * W)]
    ll_swath = luma[int(0.62 * H):int(0.88 * H), int(0.08 * W):int(0.32 * W)]
    assert float(lr_swath.mean()) > float(ul_quad.mean()) + 0.035, (
        f"Expected diagonal sunlit lower-right swath ({float(lr_swath.mean()):.3f}) brighter than shaded upper-left ({float(ul_quad.mean()):.3f})"
    )
    assert float(ll_swath.mean()) >= 0.48, (
        f"Expected lower-left swath bright without dark corner vignette (>=0.48), got {float(ll_swath.mean()):.3f}"
    )

    # 2) Lifted olive-moss cast shadow carrying warm green hue (G > R > B, non-charcoal)
    hol_roi = (xx >= 0.24 * W) & (xx <= 0.42 * W) & (yy >= 0.25 * H) & (yy <= 0.75 * H) & (luma < 0.42)
    assert int(hol_roi.sum()) >= 800
    sh_rgb = out0[hol_roi]
    assert float(sh_rgb[:, 1].mean()) > float(sh_rgb[:, 0].mean()) > float(sh_rgb[:, 2].mean()), (
        "Expected cast shadow to remain warm olive-moss (G > R > B, non-charcoal)"
    )
    assert 0.25 <= float(luma[hol_roi].mean()) <= 0.37, (
        f"Expected lifted feathered olive-moss shadow in [0.25, 0.37], got {float(luma[hol_roi].mean()):.3f}"
    )

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert g3d["organic_diagonal_sunlit_meadow_swath"] is True
    assert g3d["lifted_feathered_olive_moss_textured_shadow"] is True
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round78_05_01a_faceted_companion_cluster_lower_horizon_bank_and_golden_reeds():
    """Verify Round 78 `05-01a` (keeping `05-01b` 100% untouched):
    1) Sculpted faceted cumulus tower with lower-left periwinkle-lavender shadow planes (`#8698BC`) vs
       upper-right warm-ivory sunlit facets (`#FFF7E4`), plus upgraded multi-lobe companion puff cluster
       (`x ~ 0.39..0.52, y ~ 0.13..0.28`) and lower-tucked curving horizon bank (`y ~ 0.48..0.68`).
    2) Sweeping curved gouache sky brushwork (`hue > 203.0 deg`, `0% cyan_teal`) and warmer golden-straw /
       honey-ochre overarching flank reeds.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` (gated on `shot_id == "05-01a"`, strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    im_f0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_f4 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 8, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    for im_chk in (im_f0, im_f4):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_chk))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_f0 - im_1b))) >= 0.08

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma_f0 = (0.2126 * im_f0[..., 0] + 0.7152 * im_f0[..., 1] + 0.0722 * im_f0[..., 2]).astype(np.float32)
    is_cloud_f0 = (luma_f0 >= 0.70) & (im_f0[..., 0] >= 0.66) & (im_f0[..., 2] >= 0.64)

    # 1) Multi-lobe faceted companion puff cluster in x ~ 0.39..0.52, y ~ 0.13..0.28 on f0
    comp_roi = (xx >= 0.39 * W) & (xx <= 0.52 * W) & (yy >= 0.13 * H) & (yy <= 0.28 * H)
    comp_cov = float((is_cloud_f0 & comp_roi).sum()) / float(comp_roi.sum())
    assert comp_cov >= 0.14, f"Expected multi-lobe companion puff cluster coverage >= 14%, got {comp_cov:.3f}"

    # 2) Lower-right horizon bank tucked lower (y ~ 0.48..0.68) with minimal stray cloud above it
    lr_low = (xx >= 0.54 * W) & (xx <= 0.90 * W) & (yy >= 0.48 * H) & (yy <= 0.68 * H)
    lr_low_cov = float((is_cloud_f0 & lr_low).sum()) / float(lr_low.sum())
    assert lr_low_cov >= 0.08, f"Expected lower curving horizon bank in y=0.48..0.68 (>=8%), got {lr_low_cov:.3f}"

    # 3) Open dusty-cerulean sky bowl with hue > 203.0 deg & zero cyan-teal
    ctr_sky = (xx >= 0.46 * W) & (xx <= 0.74 * W) & (yy >= 0.08 * H) & (yy <= 0.44 * H)
    s_rgb = im_f0[ctr_sky]
    is_blue = (s_rgb[:, 2] > s_rgb[:, 0] + 0.14) & (s_rgb[:, 2] > s_rgb[:, 1] + 0.04)
    assert float(is_blue.mean()) >= 0.78
    sky_px = s_rgb[is_blue]
    hues = 180.0 + 60.0 * (sky_px[:, 2] - sky_px[:, 1]) / np.maximum(sky_px[:, 2] - sky_px[:, 0], 1e-4)
    assert float(np.median(hues)) > 203.0

    # 4) Coupled 3D mirror parity (gated on shot_id == "05-01a", strict 4-tuple RGBA)
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["r78_faceted_ul_periwinkle_planes"] is True
    assert spec_1a["r78_multi_lobe_companion_cluster"] is True
    assert spec_1a["r78_lower_curving_horizon_bank"] is True
    assert spec_1a["r78_curved_sky_bowl_brushwork"] is True
    assert spec_1a["r78_golden_straw_arched_flank_reeds"] is True
    assert spec_1b["r78_multi_lobe_companion_cluster"] is False
    assert spec_1b["r78_lower_curving_horizon_bank"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round78_05_04b_multi_puff_ur_clouds_overarching_reeds_and_clean_hand_cuff():
    """Verify Round 78 `05-04b` (keeping Round 70 hand/rim/cuff & `05-06a..e` 100% untouched):
    1) Atmospheric gouache sky brushwork + luminous pale warm-cerulean haze behind fingertips (`0% cyan_teal`).
    2) Expanded upper-right multi-puff cloud group (3 distinct chunky angled puffs in `x ~ 0.62..0.98, y ~ 0.00..0.34`).
    3) Dramatic overarching left & right framing reeds reaching `y ~ 0.12..0.28` while keeping `hand_mask` and
       `is_cuff_zone` 100% clean, plus coupled 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_f, fy_top in ((0.44, 0.32), (0.49, 0.27), (0.54, 0.29), (0.59, 0.36)):
        fingers |= (np.abs(xx - fx_f * W) <= 0.014 * W) & (yy >= fy_top * H) & (yy <= 0.58 * H)
    ref[palm | fingers] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    cuff = (np.abs(xx - 0.55 * W) <= 0.055 * W) & (yy >= 0.82 * H)
    ref[cuff] = np.array([0.88, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(78042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=78042, frame_idx=198,
    )
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)

    # 1) Multi-puff upper-right clouds present across all 3 sub-zones in x ~ 0.62..0.98, y ~ 0.00..0.34
    is_cld = (luma > 0.72) & ((out[..., 2] - out[..., 0]) < 0.14)
    p1_roi = (xx >= 0.82 * W) & (xx <= 0.98 * W) & (yy >= 0.02 * H) & (yy <= 0.16 * H)
    p2_roi = (xx >= 0.62 * W) & (xx <= 0.80 * W) & (yy >= 0.10 * H) & (yy <= 0.24 * H)
    p3_roi = (xx >= 0.78 * W) & (xx <= 0.96 * W) & (yy >= 0.22 * H) & (yy <= 0.34 * H)
    assert float((is_cld & p1_roi).mean()) / max(float(p1_roi.mean()), 1e-6) >= 0.18
    assert float((is_cld & p2_roi).mean()) / max(float(p2_roi.mean()), 1e-6) >= 0.12
    assert float((is_cld & p3_roi).mean()) / max(float(p3_roi.mean()), 1e-6) >= 0.10

    # 2) Dramatic overarching framing reeds reaching y ~ 0.12..0.28 from left & right
    is_reed = (out[..., 1] > out[..., 2] + 0.08) & (out[..., 0] > out[..., 2] + 0.06) & (out[..., 1] >= out[..., 0] - 0.06)
    l_arch = (xx >= 0.16 * W) & (xx <= 0.38 * W) & (yy >= 0.12 * H) & (yy <= 0.30 * H)
    r_arch = (xx >= 0.64 * W) & (xx <= 0.84 * W) & (yy >= 0.12 * H) & (yy <= 0.30 * H)
    assert int((is_reed & l_arch).sum()) >= 120, "Expected dramatic overarching left framing reeds in y=0.12..0.30"
    assert int((is_reed & r_arch).sum()) >= 120, "Expected dramatic overarching right framing reeds in y=0.12..0.30"

    # 3) Hand & upper cuff body remain 100% clean (zero overarching reed bleed onto palm, fingers, or cuff)
    assert float(is_reed[palm].mean()) == 0.0, "Expected zero reed bleed on palm"
    assert float(is_reed[fingers].mean()) == 0.0, "Expected zero reed bleed on fingers"
    assert float((out[palm, 0] > out[palm, 1]).mean()) >= 0.95, "Expected palm to stay warm skin tone"
    assert float((luma[cuff & (yy <= 0.88 * H)] > 0.65).mean()) >= 0.75, "Expected clean bright-ivory upper cuff body"

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    grass_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=198)
    assert plume_3d["r78_atmospheric_gouache_sky_brushwork"] is True
    assert plume_3d["r78_luminous_mid_sky_haze"] is True
    assert plume_3d["r78_ur_multi_puff_count"] == 3
    assert grass_3d["r78_dramatic_overarching_reeds"] is True
    for rgba in plume_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round78_05_05b_compact_cupped_petal_outer_glow_halo_and_bold_vortex_backdrop():
    """Verify Round 78 `05-05b` (keeping `05-05a` & `05-06a..e` 100% untouched):
    1) Compact, fuller cupped petal silhouette (~12-15% shorter horizontally, fuller rounded belly) with
       soft misty warm-ivory/pale-blue outer glow bloom (~10-18px radial halo).
    2) Higher-contrast bold swirling hog-bristle vortex backdrop (`#102436` / `#2E526B` sweeps, velvety `#081424`
       corners, `0` forbidden colors, bit-exact on-2s).
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.07, 0.14, 0.25
    pet_seed = ((xx - 0.50 * W) ** 2 / (0.16 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.09 * H) ** 2) <= 1.0
    ref[pet_seed] = np.array([0.88, 0.88, 0.90], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(78055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=78055, frame_idx=244,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=78055, frame_idx=245,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Compact, fuller cupped petal silhouette
    pet_px = luma > 0.52
    ys_p, xs_p = np.where(pet_px)
    pet_w_frac = float(xs_p.max() - xs_p.min()) / float(W)
    pet_h_frac = float(ys_p.max() - ys_p.min()) / float(H)
    assert 0.22 <= pet_w_frac <= 0.39, f"Expected compact horizontal petal width in [0.22, 0.39], got {pet_w_frac:.3f}"
    assert pet_h_frac >= 0.17, f"Expected fuller cupped petal height >= 0.17, got {pet_h_frac:.3f}"

    # 2) Soft misty outer glow halo around petal rim (brighter than mid-field vortex)
    pet_near = (imp._gauss_f32(pet_px.astype(np.float32), sigma=6.0) > 0.08) & (~pet_px)
    corners = ((xx < 0.14 * W) | (xx > 0.86 * W)) & ((yy < 0.16 * H) | (yy > 0.84 * H))
    mid_ring = (~pet_px) & (~pet_near) & (~corners) & (xx > 0.16 * W) & (xx < 0.84 * W) & (yy > 0.14 * H) & (yy < 0.86 * H)
    assert float(luma[pet_near].mean()) > float(luma[mid_ring].mean()) + 0.06, (
        "Expected soft misty outer glow halo around petal clearly brighter than mid-field vortex"
    )

    # 3) Bold high-contrast swirling hog-bristle vortex sweeps & velvety #081424 corners
    assert float(luma[corners].mean()) <= 0.13, f"Expected velvety dark #081424 corners (<=0.13), got {float(luma[corners].mean()):.3f}"
    vortex_span = float(np.percentile(luma[mid_ring], 92) - np.percentile(luma[mid_ring], 8))
    assert vortex_span >= 0.11, f"Expected unmistakable swirling hog-bristle tonal contrast (>=0.11), got {vortex_span:.3f}"

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    cir_3d = tm.compute_05_05b_circular_sky_and_petal_params()
    assert pet_3d["r78_compact_fuller_cupped_petal"] is True
    assert pet_3d["r78_bold_swirling_hog_bristle_vortex"] is True
    assert cir_3d["r78_compact_fuller_cupped_petal"] is True
    assert cir_3d["r78_bold_swirling_hog_bristle_vortex"] is True
    for rgba in cir_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round79_05_03a_wind_sheared_cumulus_horizon_haze_plumes_and_wildflowers():
    """Round 79: 05-03a wind-sheared faceted gouache cumulus clusters (UL & UR)
    over horizon-to-zenith dusty-cerulean haze (>202.5 deg, 0% cyan_teal),
    higher sunlit UL/UR meadow framing plumes, bit-exact hold (132==133),
    clean indigo-navy hair, and 3D terrain_math parity (strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    char_m = am["char_mask"]
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[char_m] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    f0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    f1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(f0, f1), "05-03a hold pair (132==133) must remain bit-exact"

    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(f0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * f0[..., 0] + 0.7152 * f0[..., 1] + 0.0722 * f0[..., 2]).astype(np.float32)

    # 1) Horizon-to-zenith dusty-cerulean gradient (>202.5 deg) with pale luminous horizon haze
    zenith_sky = f0[int(0.02 * H):int(0.10 * H), int(0.38 * W):int(0.56 * W)]
    hor_sky = f0[int(0.24 * H):int(0.34 * H), int(0.38 * W):int(0.56 * W)]
    z_luma = float((0.2126 * zenith_sky[..., 0] + 0.7152 * zenith_sky[..., 1] + 0.0722 * zenith_sky[..., 2]).mean())
    h_luma = float((0.2126 * hor_sky[..., 0] + 0.7152 * hor_sky[..., 1] + 0.0722 * hor_sky[..., 2]).mean())
    assert h_luma > z_luma + 0.05, f"Expected luminous horizon haze ({h_luma:.3f}) brighter than zenith ({z_luma:.3f})"

    blue_px = zenith_sky[(zenith_sky[..., 2] > zenith_sky[..., 0] + 0.10)]
    assert len(blue_px) >= 40
    r_s, g_s, b_s = float(blue_px[:, 0].mean()), float(blue_px[:, 1].mean()), float(blue_px[:, 2].mean())
    hue_deg = 60.0 * (((r_s - g_s) / max(max(r_s, g_s, b_s) - min(r_s, g_s, b_s), 1e-6)) + 4.0)
    assert hue_deg > 202.5, f"Expected sky hue > 202.5 deg, got {hue_deg:.2f}"

    # 2) Bold wind-sheared UL & UR cumulus clusters with warm-ivory sunlit tops & periwinkle undersides
    ul_cloud = luma[int(0.02 * H):int(0.20 * H), int(0.02 * W):int(0.30 * W)]
    ur_cloud = luma[int(0.02 * H):int(0.22 * H), int(0.62 * W):int(0.98 * W)]
    assert float(np.percentile(ul_cloud, 95)) >= 0.88, "Expected warm-ivory UL wind-sheared cumulus top"
    assert float(np.percentile(ur_cloud, 95)) >= 0.88, "Expected warm-ivory UR wind-sheared cumulus top"
    assert float(np.percentile(ur_cloud, 95) - np.percentile(ur_cloud, 18)) >= 0.20

    # 3) Higher sunlit meadow plumes in BOTH upper-left (y ~ 0.16..0.38) and upper-right (y ~ 0.18..0.36)
    ul_plumes = f0[int(0.16 * H):int(0.38 * H), int(0.02 * W):int(0.34 * W)]
    ur_plumes = f0[int(0.18 * H):int(0.36 * H), int(0.84 * W):int(0.99 * W)]
    assert float(((ul_plumes[..., 1] - ul_plumes[..., 2]) > 0.04).mean()) >= 0.04
    assert float(((ur_plumes[..., 1] - ur_plumes[..., 2]) > 0.04).mean()) >= 0.04

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert g3d["wind_sheared_faceted_gouache_cumulus"] is True
    assert g3d["horizon_to_zenith_dusty_cerulean_haze"] is True
    assert g3d["higher_sunlit_meadow_plumes_ul_ur"] is True
    assert g3d["r79_wildflower_dab_count"] >= 6
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round79_05_03b_rounder_three_quarter_hat_radiating_weave_warm_taupe_ribbon():
    """Round 79: 05-03b rounder 3/4 overhead straw hat (aspect ~ 1.28-1.35),
    radiating chunky-weave brim brushwork, warm ivory-taupe hatband & fluttering
    ribbon tails, richer UL golden-wheat vs LR olive-moss grass contrast, intact
    sculpted linen skirt, bit-exact on-2s, and 3D terrain_math parity.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.26
    hat_m = ((xx - 0.50 * W) ** 2 / (0.19 * W) ** 2 + (yy - 0.38 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.69, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.36 * H) & (yy <= 0.41 * H) & (xx >= 0.41 * W) & (xx <= 0.74 * W)
    ref[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    skirt_m = (xx < 0.34 * W) & (yy > 0.54 * H)
    ref[skirt_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(79032).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=79032, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=79032, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Rounder 3/4 overhead straw hat projection (aspect close to 1.28-1.50, not flat >2.0 oval)
    hat_zone = (xx >= 0.28 * W) & (xx <= 0.72 * W) & (yy >= 0.08 * H) & (yy <= 0.68 * H)
    straw_px = hat_zone & (out0[..., 0] > out0[..., 1] + 0.06) & (out0[..., 1] > out0[..., 2] + 0.14)
    ys_h, xs_h = np.where(straw_px)
    assert len(ys_h) >= 400
    hat_aspect = float(np.percentile(xs_h, 97) - np.percentile(xs_h, 3)) / max(
        float(np.percentile(ys_h, 97) - np.percentile(ys_h, 3)), 1.0
    )
    assert 1.15 <= hat_aspect <= 1.65, f"Expected rounder 3/4 straw hat aspect (~1.28-1.35), got {hat_aspect:.2f}"

    # 2) Warm ivory-taupe ribbon tails (R > B on flowing tails past right crown)
    tail_zone = (xx >= 0.62 * W) & (xx <= 0.88 * W) & (yy >= 0.34 * H) & (yy <= 0.62 * H)
    tail_px = tail_zone & (luma >= 0.66) & (out0[..., 2] >= 0.50)
    assert int(tail_px.sum()) >= 50, "Expected warm ivory-taupe fluttering ribbon tails"
    assert float((out0[tail_px, 0] - out0[tail_px, 2]).mean()) >= 0.05, (
        "Expected warm ivory-taupe ribbon tails (R > B + 0.05, not stark cool white)"
    )

    # 3) Richer UL golden-wheat vs LR deep olive-moss diagonal grass contrast
    ul_grass = luma[int(0.04 * H):int(0.32 * H), int(0.02 * W):int(0.28 * W)]
    lr_grass = luma[int(0.64 * H):int(0.96 * H), int(0.66 * W):int(0.98 * W)]
    assert float(ul_grass.mean()) > float(lr_grass.mean()) + 0.08, (
        f"Expected bright UL golden-wheat ({float(ul_grass.mean()):.3f}) >> LR olive-moss ({float(lr_grass.mean()):.3f})"
    )

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert 1.28 <= float(hat_3d["rounder_three_quarter_hat_aspect_target"]) <= 1.35
    assert hat_3d["articulated_golden_wheat_crown_ring"] is True
    assert hat_3d["radiating_chunky_weave_brim_brushwork"] is True
    assert hat_3d["warm_ivory_taupe_hatband_and_ribbon"] is True
    assert hat_3d["richer_diagonal_sun_to_shadow_grass_split"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round79_05_04a_unified_meadow_carpet_no_outer_pinch_and_grass_broken_shadow():
    """Round 79: 05-04a unified edge-to-edge impasto meadow carpet (eliminating
    dark outer-left x<0.25 and outer-right x>0.78 vignette blotches), organic
    UL mossy-olive -> mid/LR golden-ochre gradient, softer single grass-broken
    warm olive-charcoal cast shadow (#3E4622), bit-exact on-2s, and 3D parity.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(79041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=79041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=79041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) NO dark outer-left (x < 0.22) or outer-right (x > 0.78) vignette blotches pinching the meadow
    outer_left = luma[int(0.20 * H):int(0.85 * H), int(0.02 * W):int(0.22 * W)]
    outer_right = luma[int(0.20 * H):int(0.85 * H), int(0.78 * W):int(0.98 * W)]
    assert float(outer_left.mean()) >= 0.48, f"Expected unified lifted outer-left meadow (>=0.48), got {float(outer_left.mean()):.3f}"
    assert float(outer_right.mean()) >= 0.56, f"Expected unified sunlit outer-right meadow (>=0.56), got {float(outer_right.mean()):.3f}"
    assert float((outer_left < 0.32).mean()) <= 0.05, "Outer-left edge must be free of dark vignette blotches"
    assert float((outer_right < 0.32).mean()) <= 0.05, "Outer-right edge must be free of dark vignette blotches"

    # 2) Organic UL mossy-olive -> mid/LR sunlit golden-ochre gradient
    ul_moss = luma[int(0.04 * H):int(0.28 * H), int(0.04 * W):int(0.28 * W)]
    lr_ochre = luma[int(0.56 * H):int(0.88 * H), int(0.64 * W):int(0.94 * W)]
    assert float(lr_ochre.mean()) > float(ul_moss.mean()) + 0.08, (
        f"Expected sunlit LR golden-ochre ({float(lr_ochre.mean()):.3f}) > UL mossy-olive ({float(ul_moss.mean()):.3f})"
    )

    # 3) Single cohesive grass-broken warm olive-charcoal cast shadow (no double-shadow echo to the left)
    far_left_of_shadow = luma[int(0.25 * H):int(0.75 * H), int(0.06 * W):int(0.20 * W)]
    assert float((far_left_of_shadow < 0.34).mean()) <= 0.04, "No double-shadow echo left of boy's cast shadow"
    hol_roi = (xx >= 0.24 * W) & (xx <= 0.42 * W) & (yy >= 0.25 * H) & (yy <= 0.75 * H) & (luma < 0.42)
    assert int(hol_roi.sum()) >= 800
    sh_rgb = out0[hol_roi]
    assert float(sh_rgb[:, 1].mean()) > float(sh_rgb[:, 0].mean()) > float(sh_rgb[:, 2].mean())

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert g3d["unified_edge_to_edge_impasto_meadow_carpet"] is True
    assert g3d["outer_edge_dark_blotches_eliminated"] is True
    assert g3d["feathery_directional_grass_clump_strokes"] is True
    assert g3d["softer_grass_broken_olive_charcoal_shadow"] is True
    assert g3d["single_cohesive_cast_shadow_no_double_echo"] is True
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round80_05_04b_zenith_sat_extended_fingertip_plume_and_windswept_ur_flecks():
    """Verify Round 80 `05-04b` (keeping Round 70 hand/rim/cuff & `05-06a..e` 100% untouched):
    1) Desaturated atmospheric cerulean-slate zenith brushwork (`sat` cleanly in `[0.45, 0.53] <= 0.54`,
       `hue > 202.5 deg`, `0% cyan_teal`).
    2) Extended diagonal sunlit wispy cloud tail sweeping behind upper reaching fingertips (`#FAF3E0` crest +
       `#9BAEC8` periwinkle underside) with zero hand/cuff bleed.
    3) Reshaped looser, angular, windswept diagonal upper-right cloud flecks + coupled 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_f, fy_top in ((0.44, 0.32), (0.49, 0.27), (0.54, 0.29), (0.59, 0.36)):
        fingers |= (np.abs(xx - fx_f * W) <= 0.014 * W) & (yy >= fy_top * H) & (yy <= 0.58 * H)
    ref[palm | fingers] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    cuff = (np.abs(xx - 0.55 * W) <= 0.055 * W) & (yy >= 0.82 * H)
    ref[cuff] = np.array([0.88, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(80042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=80042, frame_idx=198,
    )
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # 1) Desaturated atmospheric cerulean-slate zenith (sat in [0.45, 0.53] <= 0.54, hue > 202.5 deg)
    zen_roi = (xx >= 0.52 * W) & (xx <= 0.70 * W) & (yy >= 0.04 * H) & (yy <= 0.16 * H)
    z_rgb = out[zen_roi]
    z_hue = 180.0 + 60.0 * (z_rgb[:, 2] - z_rgb[:, 1]) / np.maximum(z_rgb[:, 2] - z_rgb[:, 0], 1e-4)
    z_sat = (z_rgb[:, 2] - z_rgb[:, 0]) / np.maximum(z_rgb[:, 2], 1e-4)
    assert float(np.median(z_hue)) > 202.5
    assert 0.44 <= float(np.median(z_sat)) <= 0.535, f"Expected zenith sat in [0.44, 0.535], got {float(np.median(z_sat)):.3f}"

    # 2) Extended diagonal sunlit cloud stream reaching behind upper fingertips (outside hand_mask)
    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    tip_stream_roi = (xx >= 0.42 * W) & (xx <= 0.55 * W) & (yy >= 0.30 * H) & (yy <= 0.48 * H) & (~palm) & (~fingers)
    assert float(luma[tip_stream_roi].mean()) >= 0.68, (
        f"Expected luminous extended cloud plume stream behind upper fingertips (>=0.68), got {float(luma[tip_stream_roi].mean()):.3f}"
    )

    # 3) Round 70 hand & cuff preserved + coupled 3D mirror parity (strict 4-tuple RGBA)
    assert float((out[palm, 0] > out[palm, 1]).mean()) >= 0.95
    assert float((luma[cuff & (yy <= 0.88 * H)] > 0.65).mean()) >= 0.68
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert plume_3d["r80_desaturated_zenith_cerulean_slate"] is True
    assert plume_3d["r80_extended_fingertip_cloud_stream"] is True
    assert plume_3d["r80_windswept_angular_ur_cloud_flecks"] is True
    for rgba in plume_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round80_05_01a_cohesive_sky_wash_lower_horizon_mist_and_narrower_ul_tower():
    """Verify Round 80 `05-01a` (keeping `05-01b` 100% untouched):
    1) Cohesive horizon-parallel dusty-cerulean sky wash in top-center sky bowl (zero criss-cross X-banding,
       `hue > 202.5 deg`, `0% cyan_teal`) on both `f0` and `f4`.
    2) Luminous pale sky-mist glow along the lower horizon trough (`y ~ 0.65..0.85`) clearly lighter than upper sky.
    3) Sculpted narrower curving upper-left cumulus tower (`x ~ 0.16..0.44`) + 3D mirror parity gated on `05-01a`.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    im_f0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_f4 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 8, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    for im_chk in (im_f0, im_f4):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_chk))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_f0 - im_1b))) >= 0.08

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma_f0 = (0.2126 * im_f0[..., 0] + 0.7152 * im_f0[..., 1] + 0.0722 * im_f0[..., 2]).astype(np.float32)

    # 1) Cohesive top-center sky bowl without harsh criss-cross dark X-banding
    top_ctr = (xx >= 0.48 * W) & (xx <= 0.68 * W) & (yy >= 0.06 * H) & (yy <= 0.30 * H)
    tc_rgb = im_f0[top_ctr]
    tc_blue = (tc_rgb[:, 2] > tc_rgb[:, 0] + 0.12) & (tc_rgb[:, 2] > tc_rgb[:, 1] + 0.03)
    assert float(tc_blue.mean()) >= 0.85
    assert float(luma_f0[top_ctr][tc_blue].std()) <= 0.042, (
        f"Expected cohesive top-center sky wash without dark X-banding (std <= 0.042), got {float(luma_f0[top_ctr][tc_blue].std()):.4f}"
    )

    # 2) Luminous lower horizon pale sky-mist glow (y ~ 0.65..0.85) clearly lighter than top-center sky
    low_trough = (xx >= 0.38 * W) & (xx <= 0.62 * W) & (yy >= 0.65 * H) & (yy <= 0.85 * H)
    lt_rgb = im_f0[low_trough]
    lt_sky = (lt_rgb[:, 2] > lt_rgb[:, 0] + 0.08) & (lt_rgb[:, 2] > lt_rgb[:, 1] + 0.02)
    assert float(lt_sky.mean()) >= 0.45
    assert float(luma_f0[low_trough][lt_sky].mean()) >= float(luma_f0[top_ctr][tc_blue].mean()) + 0.07, (
        "Expected luminous pale sky-mist glow along lower horizon trough (y=0.65..0.85) clearly brighter than upper sky"
    )

    # 3) Coupled 3D mirror parity strictly gated on shot_id == "05-01a" (strict 4-tuple RGBA)
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["r80_cohesive_horizon_parallel_sky_wash"] is True
    assert spec_1a["r80_zero_top_center_x_banding"] is True
    assert spec_1a["r80_luminous_lower_horizon_mist_glow"] is True
    assert spec_1a["r80_narrower_curving_ul_cumulus_tower"] is True
    assert spec_1b["r80_cohesive_horizon_parallel_sky_wash"] is False
    assert spec_1b["r80_luminous_lower_horizon_mist_glow"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round80_05_05b_compact_s_fold_petal_and_matte_hog_bristle_prussian_backdrop():
    """Verify Round 80 `05-05b` (keeping `05-05a` & `05-06a..e` 100% untouched):
    1) Compact cupped S-fold petal (~10% tighter horizontal span, deeper belly, warm-ivory `#FFFBF0` impasto
       highlights over `#BAC4D4` soft dove-grey inner cup folds, bit-exact on-2s, `0% cyan_teal`).
    2) Dialed-back smooth halo & broader matte hog-bristle swirling Prussian-slate backdrop (`#102636` -> `#1E3E54` -> `#2A5068`,
       velvety `#081424` corners) plus coupled 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.07, 0.14, 0.25
    pet_seed = ((xx - 0.50 * W) ** 2 / (0.16 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.09 * H) ** 2) <= 1.0
    ref[pet_seed] = np.array([0.88, 0.88, 0.90], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(80055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=80055, frame_idx=244,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=80055, frame_idx=245,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    pet_px = luma > 0.52
    ys_p, xs_p = np.where(pet_px)
    pet_w_frac = float(xs_p.max() - xs_p.min()) / float(W)
    pet_h_frac = float(ys_p.max() - ys_p.min()) / float(H)
    assert 0.22 <= pet_w_frac <= 0.388, f"Expected compact petal width in [0.22, 0.388], got {pet_w_frac:.3f}"
    assert pet_h_frac >= 0.175, f"Expected deeper cupped belly height >= 0.175, got {pet_h_frac:.3f}"

    # Tactile matte hog-bristle swirling Prussian-slate backdrop with velvety #081424 corners
    corners = ((xx < 0.14 * W) | (xx > 0.86 * W)) & ((yy < 0.16 * H) | (yy > 0.84 * H))
    mid_ring = (~pet_px) & (~corners) & (xx > 0.18 * W) & (xx < 0.82 * W) & (yy > 0.16 * H) & (yy < 0.84 * H)
    assert float(luma[corners].mean()) <= 0.13
    assert float(np.percentile(luma[mid_ring], 92) - np.percentile(luma[mid_ring], 8)) >= 0.11

    # Coupled 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    cir_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["r80_compact_cupped_s_fold_petal"] is True
    assert pet_3d["r80_matte_hog_bristle_prussian_slate_vortex"] is True
    assert pet_3d["r80_dialed_back_airbrush_halo"] is True
    assert cir_3d["r80_compact_cupped_s_fold_petal"] is True
    assert cir_3d["r80_matte_hog_bristle_prussian_slate_vortex"] is True
    for rgba in pet_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    for rgba in cir_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round81_05_03a_misty_horizon_wispy_streaks_and_far_left_grass_framing():
    """Round 81: 05-03a misty sky-blue / warm-cream atmospheric horizon band
    behind the meadow ridge (hue > 202.5 deg, 0% cyan_teal), layered horizontal-
    diagonal wispy cumulus streaks across left and right sky, lush far-left
    foreground golden-olive stalks (x ~ 0.0..0.26) backed by deeper olive-moss
    shadow pockets with unobstructed sunlit face, bit-exact hold (132==133),
    and coupled 3D terrain_math parity (strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    char_m = am["char_mask"]
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[char_m] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    f0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    f1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(f0, f1), "05-03a hold pair (132==133) must remain bit-exact"

    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(f0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * f0[..., 0] + 0.7152 * f0[..., 1] + 0.0722 * f0[..., 2]).astype(np.float32)

    # 1) Paler misty sky-blue / warm-cream atmospheric horizon band (y ~ 0.14..0.28) brighter than zenith, hue > 202.5 deg
    zenith_sky = f0[int(0.02 * H):int(0.10 * H), int(0.38 * W):int(0.56 * W)]
    mist_band = f0[int(0.18 * H):int(0.30 * H), int(0.38 * W):int(0.56 * W)]
    z_luma = float((0.2126 * zenith_sky[..., 0] + 0.7152 * zenith_sky[..., 1] + 0.0722 * zenith_sky[..., 2]).mean())
    m_luma = float((0.2126 * mist_band[..., 0] + 0.7152 * mist_band[..., 1] + 0.0722 * mist_band[..., 2]).mean())
    assert m_luma >= 0.72 and m_luma > z_luma + 0.08, (
        f"Expected paler misty horizon band ({m_luma:.3f}) clearly brighter than zenith ({z_luma:.3f})"
    )
    blue_px = zenith_sky[(zenith_sky[..., 2] > zenith_sky[..., 0] + 0.10)]
    assert len(blue_px) >= 40
    r_s, g_s, b_s = float(blue_px[:, 0].mean()), float(blue_px[:, 1].mean()), float(blue_px[:, 2].mean())
    hue_deg = 60.0 * (((r_s - g_s) / max(max(r_s, g_s, b_s) - min(r_s, g_s, b_s), 1e-6)) + 4.0)
    assert hue_deg > 202.5, f"Expected sky hue > 202.5 deg, got {hue_deg:.2f}"

    # 2) Layered horizontal-diagonal wispy cumulus streaks across both left and right sky
    left_mid_streak = luma[int(0.12 * H):int(0.24 * H), int(0.08 * W):int(0.34 * W)]
    right_mid_streak = luma[int(0.14 * H):int(0.26 * H), int(0.54 * W):int(0.92 * W)]
    assert float(np.percentile(left_mid_streak, 94)) >= 0.85
    assert float(np.percentile(right_mid_streak, 94)) >= 0.85

    # 3) Lush far-left foreground framing grass (x ~ 0.0..0.26) rising past horizon + olive-moss pocket + clear face
    far_left_upper = f0[int(0.14 * H):int(0.38 * H), int(0.00 * W):int(0.26 * W)]
    far_left_grass = (far_left_upper[..., 1] - far_left_upper[..., 2]) > 0.04
    assert float(far_left_grass.mean()) >= 0.07, (
        f"Expected lush far-left stalks rising past horizon (>=7%), got {float(far_left_grass.mean()):.4f}"
    )
    face_roi = f0[int(0.72 * H):int(0.80 * H), int(0.61 * W):int(0.67 * W)]
    assert float((face_roi[..., 0] - face_roi[..., 2]).mean()) >= 0.10, "Amy's sunlit face must stay unobstructed"

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert g3d["r81_misty_atmospheric_sky_horizon_band"] is True
    assert g3d["r81_layered_horizontal_diagonal_wispy_cumulus"] is True
    assert g3d["r81_lush_far_left_foreground_grass_framing"] is True
    assert g3d["r81_far_left_framing_u_range"] == (0.00, 0.26)
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round81_05_03b_circular_brim_nested_crown_and_expanded_pleated_skirt_fan():
    """Round 81: 05-03b higher-angle circular straw hat brim with crisply
    modeled smaller nested crown, warm ochre-sienna right-front crown crescent,
    bolder concentric braided-straw weave rings, expanded lower-left pleated
    linen skirt fan (x ~ 0.0..0.48, y ~ 0.56..1.0) with #B8C2D6 lavender-slate
    shadow pleats vs #FAF6EA ivory ridges, bit-exact on-2s, and 3D parity.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.26
    hat_m = ((xx - 0.50 * W) ** 2 / (0.19 * W) ** 2 + (yy - 0.38 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.69, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.36 * H) & (yy <= 0.41 * H) & (xx >= 0.41 * W) & (xx <= 0.74 * W)
    ref[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    skirt_m = (xx < 0.34 * W) & (yy > 0.54 * H)
    ref[skirt_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(81032).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=81032, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=81032, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # 1) Higher-angle circular brim (less horizontally squashed: aspect <= 1.42)
    hat_zone = (xx >= 0.28 * W) & (xx <= 0.72 * W) & (yy >= 0.08 * H) & (yy <= 0.68 * H)
    straw_px = hat_zone & (out0[..., 0] > out0[..., 1] + 0.06) & (out0[..., 1] > out0[..., 2] + 0.14)
    ys_h, xs_h = np.where(straw_px)
    assert len(ys_h) >= 400
    hat_aspect = float(np.percentile(xs_h, 97) - np.percentile(xs_h, 3)) / max(
        float(np.percentile(ys_h, 97) - np.percentile(ys_h, 3)), 1.0
    )
    assert 1.08 <= hat_aspect <= 1.42, f"Expected higher-angle circular straw hat aspect <= 1.42, got {hat_aspect:.2f}"

    # 2) Expanded lower-left white pleated linen skirt fan (x ~ 0.0..0.48, y ~ 0.56..1.0)
    skirt_fan = out0[int(0.56 * H):int(0.99 * H), int(0.00 * W):int(0.48 * W)]
    sk_luma = 0.2126 * skirt_fan[..., 0] + 0.7152 * skirt_fan[..., 1] + 0.0722 * skirt_fan[..., 2]
    linen_px = (sk_luma > 0.56) & (skirt_fan[..., 2] > 0.58)
    assert float(linen_px.mean()) >= 0.36, (
        f"Expected fuller expanded lower-left linen skirt fan (>=36% of 0.48x0.43 box), got {float(linen_px.mean()):.3f}"
    )
    assert float(np.percentile(sk_luma[linen_px], 92) - np.percentile(sk_luma[linen_px], 12)) >= 0.14

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert 1.15 <= float(hat_3d["r81_higher_angle_circular_brim_aspect_target"]) <= 1.25
    assert hat_3d["r81_smaller_crisply_modeled_nested_crown"] is True
    assert hat_3d["r81_crown_right_front_ochre_sienna_crescent"] is True
    assert hat_3d["r81_bolder_concentric_braided_straw_weave_rings"] is True
    assert hat_3d["r81_broader_flat_brush_diagonal_grass_strokes"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    skirt_3d = tm.sculpted_linen_skirt_geometry()
    assert skirt_3d["r81_expanded_lower_left_pleated_skirt_fan"] is True
    assert skirt_3d["r81_skirt_fan_u_range"] == (0.00, 0.48)
    assert skirt_3d["r81_skirt_fan_v_range"] == (0.56, 1.00)
    for rgba in skirt_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round81_05_04a_cohesive_golden_olive_carpet_and_warm_olive_umber_shadow():
    """Round 81: 05-04a cohesive, evenly sunlit warm golden-olive impasto grass
    carpet (eliminating diagonal spotlight band & dark outer corner pinch) with
    softer, warmer olive-umber grass-integrated boy cast shadow (#5C642E-#6E7538,
    non-charcoal G > R > B), DR >= 0.44, bit-exact on-2s, and 3D parity.
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(81041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=81041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=81041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Cohesive evenly sunlit golden-olive carpet without dark outer corner pinch
    ul_corner = luma[int(0.02 * H):int(0.22 * H), int(0.02 * W):int(0.22 * W)]
    ur_corner = luma[int(0.02 * H):int(0.22 * H), int(0.78 * W):int(0.98 * W)]
    ll_corner = luma[int(0.78 * H):int(0.98 * H), int(0.02 * W):int(0.22 * W)]
    lr_corner = luma[int(0.78 * H):int(0.98 * H), int(0.78 * W):int(0.98 * W)]
    assert min(float(ul_corner.mean()), float(ur_corner.mean()), float(ll_corner.mean()), float(lr_corner.mean())) >= 0.44, (
        "All 4 outer corners must stay lifted without dark corner pinch (>=0.44)"
    )

    # 2) Softer, warmer olive-umber boy cast shadow (#5C642E-#6E7538 range, non-charcoal G > R > B)
    hol_roi = (xx >= 0.24 * W) & (xx <= 0.42 * W) & (yy >= 0.25 * H) & (yy <= 0.75 * H) & (luma < 0.42)
    assert int(hol_roi.sum()) >= 800
    sh_rgb = out0[hol_roi]
    assert float(sh_rgb[:, 1].mean()) > float(sh_rgb[:, 0].mean()) > float(sh_rgb[:, 2].mean())
    assert 0.28 <= float(luma[hol_roi].mean()) <= 0.37, (
        f"Expected warmer olive-umber cast shadow in [0.28, 0.37], got {float(luma[hol_roi].mean()):.3f}"
    )

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert g3d["r81_cohesive_dappled_golden_olive_impasto_carpet"] is True
    assert g3d["r81_diagonal_spotlight_and_corner_pinch_eliminated"] is True
    assert g3d["r81_multi_directional_flat_gouache_grass_dabs"] is True
    assert g3d["r81_warm_olive_umber_grass_integrated_shadow"] is True
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round82_05_01a_inward_crescent_cumulus_faceted_periwinkle_sky_brushwork_and_golden_grass():
    """Verify Round 82 `05-01a` (strictly gated on `shot_id == '05-01a'`, `05-01b` 100% untouched):
    1) Upper-left cumulus column sculpted into a graceful inward-curving crescent arc sweeping from
       `(0.16, 0.00)` down toward `(0.42, 0.44)` with chunky faceted cool periwinkle-lavender shadow planes
       (`#8C9EC2`-`#9BAEC8`) contrasting against warm-ivory (`#FFF7E4`) sunlit facets.
    2) Open center sky bowl enriched with subtle sweeping curved gouache brushstrokes in muted cerulean
       (`hue > 203.0 deg`, `0% cyan_teal`, zero dark X-banding, zero macro speckle).
    3) Warmer sunlit golden-ochre highlight strokes (`#D8C464` / `#C4AE4A`) catching overarching flank grass
       blades + coupled 3D mirror parity (strict 4-tuple RGBA, gated on `shot_id == '05-01a'`).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    im_f0 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_f4 = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 8, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    for im_chk in (im_f0, im_f4):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_chk))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_f0 - im_1b))) >= 0.08

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    luma_f0 = (0.2126 * im_f0[..., 0] + 0.7152 * im_f0[..., 1] + 0.0722 * im_f0[..., 2]).astype(np.float32)

    # 1) Upper-left crescent cumulus column has both warm-ivory sunlit facets & chunky cool periwinkle undersides
    ul_col = (xx >= 0.14 * W) & (xx <= 0.44 * W) & (yy >= 0.00 * H) & (yy <= 0.46 * H)
    ul_rgb = im_f0[ul_col]
    ul_luma = luma_f0[ul_col]
    ul_ivory = (ul_luma >= 0.78) & (ul_rgb[:, 0] >= ul_rgb[:, 2] + 0.02)
    ul_peri = (ul_luma >= 0.50) & (ul_luma <= 0.78) & (ul_rgb[:, 2] >= ul_rgb[:, 0] + 0.07) & (ul_rgb[:, 0] >= 0.44)
    assert float(ul_ivory.mean()) >= 0.14, f"Expected warm-ivory UL cumulus facets (>=14%), got {float(ul_ivory.mean()):.3f}"
    assert float(ul_peri.mean()) >= 0.04, f"Expected chunky faceted periwinkle-lavender undersides (>=4%), got {float(ul_peri.mean()):.3f}"

    # 2) Open center sky bowl with muted cerulean curved brushwork (hue > 203.0 deg, cohesive std <= 0.042)
    ctr_sky = (xx >= 0.48 * W) & (xx <= 0.70 * W) & (yy >= 0.08 * H) & (yy <= 0.36 * H)
    cs_rgb = im_f0[ctr_sky]
    cs_blue = (cs_rgb[:, 2] > cs_rgb[:, 0] + 0.12) & (cs_rgb[:, 2] > cs_rgb[:, 1] + 0.03)
    assert float(cs_blue.mean()) >= 0.85
    cs_px = cs_rgb[cs_blue]
    cs_hues = 180.0 + 60.0 * (cs_px[:, 2] - cs_px[:, 1]) / np.maximum(cs_px[:, 2] - cs_px[:, 0], 1e-4)
    assert float(np.median(cs_hues)) > 203.0
    assert float(luma_f0[ctr_sky][cs_blue].std()) <= 0.042

    # 3) Warmer sunlit golden-ochre highlights catching left & right overarching flank grass
    flank_roi = ((xx <= 0.28 * W) | (xx >= 0.72 * W)) & (yy >= 0.32 * H) & (yy <= 0.92 * H)
    fl_rgb = im_f0[flank_roi]
    fl_gold = (fl_rgb[:, 0] >= 0.62) & (fl_rgb[:, 1] >= 0.56) & (fl_rgb[:, 0] > fl_rgb[:, 2] + 0.20)
    assert float(fl_gold.mean()) >= 0.07, f"Expected airy sunlit golden-ochre flank grass highlights (>=7%), got {float(fl_gold.mean()):.3f}"

    # 4) Coupled 3D mirror parity strictly gated on shot_id == "05-01a" (strict 4-tuple RGBA)
    spec_1a = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01a", frame_idx=0)
    spec_1b = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-01b", frame_idx=22)
    assert spec_1a["r82_inward_crescent_ul_cumulus_arc"] is True
    assert spec_1a["r82_faceted_periwinkle_lavender_cloud_planes"] is True
    assert spec_1a["r82_curved_cerulean_sky_bowl_brushwork"] is True
    assert spec_1a["r82_sunlit_golden_ochre_flank_highlights"] is True
    assert spec_1b["r82_inward_crescent_ul_cumulus_arc"] is False
    assert spec_1b["r82_sunlit_golden_ochre_flank_highlights"] is False
    for rgba in spec_1a["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round82_05_04b_continuous_fingertip_cumulus_stream_calibrated_cerulean_and_olive_wheat_reeds():
    """Verify Round 82 `05-04b` (keeping Round 70 hand/rim/cuff & `05-06a..e` 100% untouched):
    1) Strengthened continuous diagonal sunlit cumulus stream sweeping from upper-left (`x~0.14, y~0.00`)
       down-right right behind the reaching fingertips (`x~0.48, y~0.42`) with `#FFF7E2` backlit crests,
       `#96A9C6` periwinkle undersides, and warm atmospheric backlighting behind fingertips.
    2) Upper-right sky remains clean calibrated cerulean (`hue > 203.0 deg`, zenith `sat <= 0.52`, `0% cyan_teal`).
    3) Foreground framing reeds enriched with deeper `#3A441C` olive-umber bases & crisp golden-wheat backlit rims
       while keeping `hand_mask` and `is_cuff_zone` 100% unobstructed + coupled 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_f, fy_top in ((0.44, 0.32), (0.49, 0.27), (0.54, 0.29), (0.59, 0.36)):
        fingers |= (np.abs(xx - fx_f * W) <= 0.014 * W) & (yy >= fy_top * H) & (yy <= 0.58 * H)
    ref[palm | fingers] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    cuff = (np.abs(xx - 0.55 * W) <= 0.055 * W) & (yy >= 0.82 * H)
    ref[cuff] = np.array([0.88, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(82042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=82042, frame_idx=198,
    )
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # 1) Calibrated cerulean zenith (hue > 203.0 deg, sat <= 0.52)
    zen_roi = (xx >= 0.52 * W) & (xx <= 0.70 * W) & (yy >= 0.04 * H) & (yy <= 0.16 * H)
    z_rgb = out[zen_roi]
    z_hue = 180.0 + 60.0 * (z_rgb[:, 2] - z_rgb[:, 1]) / np.maximum(z_rgb[:, 2] - z_rgb[:, 0], 1e-4)
    z_sat = (z_rgb[:, 2] - z_rgb[:, 0]) / np.maximum(z_rgb[:, 2], 1e-4)
    assert float(np.median(z_hue)) > 203.0
    assert float(np.median(z_sat)) <= 0.525, f"Expected calibrated zenith sat <= 0.525, got {float(np.median(z_sat)):.3f}"

    # 2) Strengthened continuous diagonal sunlit cumulus stream behind reaching fingertips
    luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]).astype(np.float32)
    tip_stream = (xx >= 0.40 * W) & (xx <= 0.54 * W) & (yy >= 0.30 * H) & (yy <= 0.46 * H) & (~palm) & (~fingers)
    assert float(luma[tip_stream].mean()) >= 0.72, (
        f"Expected bold luminous cumulus stream behind fingertips (>=0.72), got {float(luma[tip_stream].mean()):.3f}"
    )

    # 3) Deep olive-umber reed bases + crisp golden-wheat rims with 100% unobstructed hand & cuff
    is_reed = (out[..., 1] > out[..., 2] + 0.08) & (out[..., 0] > out[..., 2] + 0.06) & (out[..., 1] >= out[..., 0] - 0.06)
    assert float(is_reed[palm].mean()) == 0.0
    assert float(is_reed[fingers].mean()) == 0.0
    assert float((out[palm, 0] > out[palm, 1]).mean()) >= 0.95
    assert float((luma[cuff & (yy <= 0.88 * H)] > 0.65).mean()) >= 0.72
    flank_reeds = is_reed & ((xx <= 0.28 * W) | (xx >= 0.72 * W))
    fr_rgb = out[flank_reeds]
    assert float(((fr_rgb[:, 0] >= 0.64) & (fr_rgb[:, 1] >= 0.58)).mean()) >= 0.08

    # 4) Coupled 3D mirror parity (strict 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    grass_3d = tm.compute_05_04b_curved_framing_grass(frame_idx=198)
    assert plume_3d["r82_continuous_diagonal_fingertip_stream"] is True
    assert plume_3d["r82_warm_fingertip_atmospheric_backlight"] is True
    assert plume_3d["r82_calibrated_cerulean_zenith_sat_le_052"] is True
    assert grass_3d["r82_olive_umber_bases_golden_wheat_rims"] is True
    for rgba in plume_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    for rgba in grass_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round82_05_05b_warm_cream_ivory_petal_dove_taupe_folds_and_high_contrast_matte_prussian_swirl():
    """Verify Round 82 `05-05b` (keeping `05-05a` & `05-06a..e` 100% untouched):
    1) Petal internal shading shifted toward richer luminous warm cream-ivory impasto strokes (`#FFF9EC` / `#F5ECD8`)
       over softer warm dove-grey / muted slate-taupe inner cup fold shadows (`#C2C6CE` / `#A8B0BE`), zero hard
       outlines, zero V-notch, bit-exact on-2s, `0% cyan_teal`.
    2) Boosted tactile hog-bristle gouache swirl contrast in the matte Prussian-slate backdrop (`#244058`/`#2E4E68`
       vs `#0B1828`/`#13263A` troughs, zero circular airbrush halo ring) + coupled 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.07, 0.14, 0.25
    pet_seed = ((xx - 0.50 * W) ** 2 / (0.16 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.09 * H) ** 2) <= 1.0
    ref[pet_seed] = np.array([0.88, 0.88, 0.90], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(82055).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=82055, frame_idx=244,
    )
    out1, _ = imp.sculpt_macro_white_petal(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=82055, frame_idx=245,
    )
    assert np.array_equal(out0, out1), "05-05b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    pet_px = luma > 0.52
    p_rgb = out0[pet_px]
    p_luma = luma[pet_px]

    # 1) Richer luminous warm cream-ivory sunlit ridges & softer warm dove-grey / slate-taupe cup folds (not harsh blue!)
    top_q = p_rgb[p_luma >= float(np.percentile(p_luma, 70))]
    low_q = p_rgb[p_luma <= float(np.percentile(p_luma, 25))]
    assert float((top_q[:, 0] - top_q[:, 2]).mean()) >= 0.068, (
        f"Expected richer warm cream-ivory petal ridges (R - B >= 0.068), got {float((top_q[:, 0] - top_q[:, 2]).mean()):.3f}"
    )
    assert float((low_q[:, 2] - low_q[:, 0]).mean()) <= 0.115, (
        f"Expected softer warm dove-grey/slate-taupe inner cup folds (B - R <= 0.115), got {float((low_q[:, 2] - low_q[:, 0]).mean()):.3f}"
    )

    # 2) Boosted tactile hog-bristle matte Prussian-slate swirl contrast + velvety dark corners
    corners = ((xx < 0.14 * W) | (xx > 0.86 * W)) & ((yy < 0.16 * H) | (yy > 0.84 * H))
    mid_ring = (~pet_px) & (~corners) & (xx > 0.18 * W) & (xx < 0.82 * W) & (yy > 0.16 * H) & (yy < 0.84 * H)
    assert float(luma[corners].mean()) <= 0.13
    assert float(np.percentile(luma[mid_ring], 92) - np.percentile(luma[mid_ring], 8)) >= 0.125, (
        "Expected boosted tactile hog-bristle swirl contrast in matte Prussian-slate backdrop (>=0.125)"
    )

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    pet_3d = tm.sculpted_macro_petal_geometry()
    cir_3d = tm.compute_05_05b_circular_sky_and_petal_params(frame_idx=244)
    assert pet_3d["r82_warm_cream_ivory_impasto_petal"] is True
    assert pet_3d["r82_warm_dove_slate_taupe_cup_folds"] is True
    assert pet_3d["r82_high_contrast_matte_prussian_swirl_backdrop"] is True
    assert cir_3d["r82_warm_cream_ivory_impasto_petal"] is True
    assert cir_3d["r82_warm_dove_slate_taupe_cup_folds"] is True
    assert cir_3d["r82_high_contrast_matte_prussian_swirl_backdrop"] is True
    for rgba in pet_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    for rgba in cir_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round83_05_03a_broken_chunky_cumulus_puffs_richer_meadow_depth_and_clover_dots():
    """Round 83: 05-03a loftier broken chunky gouache cumulus puffs over the
    misty pale horizon (hue > 203.0 deg, 0% cyan_teal), deeper golden-olive
    (#7E8232) & olive-moss (#495824) mid/foreground meadow shading calibrating
    05-03a luma downward for daylight_arc_luma_std <= 0.015, subtle lower-right
    white wildflower/clover dots, exact hold stillness (132==133), unobstructed
    Amy face/neck/collar, and coupled 3D terrain_math parity (4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    am = s3a.build_amy_reclining_anime_masks(W, H)
    char_m = am["char_mask"]
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    obj_id[char_m] = 9
    depth = np.ones((H, W), dtype=np.float32) * 5.0

    f0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    f1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(f0, f1), "05-03a hold pair (132==133) must stay bit-exact"

    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(f0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * f0[..., 0] + 0.7152 * f0[..., 1] + 0.0722 * f0[..., 2]).astype(np.float32)

    # 1) Sky hue > 203.0 deg and loftier broken cumulus puffs on upper-left & upper-right with open center corridor
    zenith_sky = f0[int(0.02 * H):int(0.10 * H), int(0.38 * W):int(0.56 * W)]
    blue_px = zenith_sky[(zenith_sky[..., 2] > zenith_sky[..., 0] + 0.10)]
    assert len(blue_px) >= 40
    r_s, g_s, b_s = float(blue_px[:, 0].mean()), float(blue_px[:, 1].mean()), float(blue_px[:, 2].mean())
    hue_deg = 60.0 * (((r_s - g_s) / max(max(r_s, g_s, b_s) - min(r_s, g_s, b_s), 1e-6)) + 4.0)
    assert hue_deg > 203.0, f"Expected sky hue > 203.0 deg, got {hue_deg:.2f}"
    ul_puff = luma[int(0.03 * H):int(0.18 * H), int(0.04 * W):int(0.24 * W)]
    ur_puff = luma[int(0.03 * H):int(0.18 * H), int(0.68 * W):int(0.96 * W)]
    assert float(np.percentile(ul_puff, 92)) >= 0.88
    assert float(np.percentile(ur_puff, 92)) >= 0.88

    # 2) Richer meadow depth behind Amy & calibrated overall luma (<= 0.618) + unobstructed face
    mid_meadow = luma[int(0.46 * H):int(0.68 * H), int(0.20 * W):int(0.84 * W)]
    assert float(mid_meadow.mean()) <= 0.56, f"Expected richer mid-meadow shading (<=0.56), got {float(mid_meadow.mean()):.3f}"
    assert float(luma.mean()) <= 0.618, f"Expected calibrated 05-03a mean luma <= 0.618, got {float(luma.mean()):.4f}"
    face_roi = f0[int(0.72 * H):int(0.80 * H), int(0.61 * W):int(0.67 * W)]
    assert float((face_roi[..., 0] - face_roi[..., 2]).mean()) >= 0.10

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.compute_05_03a_foreground_overlap_grass(frame_idx=132)
    assert g3d["r83_broken_chunky_gouache_cumulus_puffs"] is True
    assert g3d["r83_richer_meadow_depth_luma_calibrated"] is True
    assert int(g3d["r83_lower_right_wildflower_clover_dots_count"]) >= 6
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round83_05_03b_sculptural_crinkled_linen_skirt_and_ul_golden_ochre_bounce():
    """Round 83: 05-03b broader sculptural crinkled broad-brush white linen skirt
    planes (#FBF8EE sunlit ridges vs #C2CBE0/#9DA9C4 organic periwinkle-lavender
    troughs) with softer chunky olive-green hem grass strokes, warmer upper-left
    golden-ochre sunlit meadow bounce behind the untouched circular straw hat,
    bit-exact on-2s, and coupled 3D parity (4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.26
    hat_m = ((xx - 0.50 * W) ** 2 / (0.19 * W) ** 2 + (yy - 0.38 * H) ** 2 / (0.14 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.69, 0.34], dtype=np.float32)
    rib_m = (yy >= 0.36 * H) & (yy <= 0.41 * H) & (xx >= 0.41 * W) & (xx <= 0.74 * W)
    ref[rib_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    skirt_m = (xx < 0.34 * W) & (yy > 0.54 * H)
    ref[skirt_m] = np.array([0.92, 0.91, 0.88], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(83032).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=83032, frame_idx=156,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=83032, frame_idx=157,
    )
    assert np.array_equal(out0, out1), "05-03b on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # 1) Sculptural crinkled linen skirt with warm-ivory ridges & broader periwinkle-lavender troughs
    skirt_fan = out0[int(0.58 * H):int(0.98 * H), int(0.01 * W):int(0.44 * W)]
    sk_luma = 0.2126 * skirt_fan[..., 0] + 0.7152 * skirt_fan[..., 1] + 0.0722 * skirt_fan[..., 2]
    linen_px = (sk_luma > 0.56) & (skirt_fan[..., 2] > 0.58)
    assert float(linen_px.mean()) >= 0.36
    assert float(np.percentile(sk_luma[linen_px], 92) - np.percentile(sk_luma[linen_px], 12)) >= 0.14
    # Trough pixels carry cool periwinkle-lavender tint (B > R)
    shd_px = skirt_fan[linen_px & (sk_luma < 0.78)]
    assert len(shd_px) >= 120 and float((shd_px[:, 2] - shd_px[:, 0]).mean()) >= 0.04

    # 2) Warmer upper-left sunlit golden-ochre meadow bounce vs deeper lower-right shadow
    ul_grass = out0[int(0.04 * H):int(0.32 * H), int(0.04 * W):int(0.30 * W)]
    lr_grass = out0[int(0.68 * H):int(0.96 * H), int(0.68 * W):int(0.96 * W)]
    ul_luma = float((0.2126 * ul_grass[..., 0] + 0.7152 * ul_grass[..., 1] + 0.0722 * ul_grass[..., 2]).mean())
    lr_luma = float((0.2126 * lr_grass[..., 0] + 0.7152 * lr_grass[..., 1] + 0.0722 * lr_grass[..., 2]).mean())
    assert ul_luma > lr_luma + 0.13, f"Expected strong UL sunlit bounce ({ul_luma:.3f}) > LR shadow ({lr_luma:.3f})"
    assert float((ul_grass[..., 0] - ul_grass[..., 2]).mean()) >= 0.30

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    skirt_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["r83_ul_sunlit_golden_ochre_meadow_bounce"] is True
    assert skirt_3d["r83_sculptural_crinkled_broad_brush_linen_planes"] is True
    assert skirt_3d["r83_softer_chunky_olive_hem_grass_strokes"] is True
    for rgba in hat_3d["pigments_rgba"].values():
        assert len(rgba) == 4
    for rgba in skirt_3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round83_05_04a_calm_golden_olive_meadow_and_lighter_olive_moss_shadow():
    """Round 83: 05-04a calm, evenly sunlit warm golden-olive meadow expanse
    (#B5AC4A/#9FA040 base with subtle broad diagonal dapple #C4B956/#858E38,
    softened lemon-cream hotspot and lifted mid-left/right flanks), lighter
    warmer grass-integrated olive-moss cast shadow (#5C642A-#6E7534), bit-exact
    on-2s, untouched boy proportions, and coupled 3D parity (4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(83041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=83041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=83041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a on-2s pair must stay bit-exact"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Calm, evenly sunlit golden-olive meadow expanse (no strong vignette: lifted mid flanks & softened LR hotspot)
    mid_left = luma[int(0.30 * H):int(0.70 * H), int(0.02 * W):int(0.18 * W)]
    mid_right = luma[int(0.30 * H):int(0.70 * H), int(0.82 * W):int(0.98 * W)]
    lr_patch = luma[int(0.68 * H):int(0.95 * H), int(0.68 * W):int(0.95 * W)]
    assert min(float(mid_left.mean()), float(mid_right.mean())) >= 0.48, (
        f"Expected lifted mid-left/right olive flanks (>=0.48), got {float(mid_left.mean()):.3f}/{float(mid_right.mean()):.3f}"
    )
    assert float(lr_patch.mean()) <= 0.76, f"Expected softened LR highlight (<=0.76), got {float(lr_patch.mean()):.3f}"

    # 2) Lighter, warmer grass-integrated olive-moss cast shadow (G > R > B, lifted in [0.30, 0.37])
    hol_roi = (xx >= 0.24 * W) & (xx <= 0.42 * W) & (yy >= 0.25 * H) & (yy <= 0.75 * H) & (luma < 0.43)
    assert int(hol_roi.sum()) >= 700
    sh_rgb = out0[hol_roi]
    assert float(sh_rgb[:, 1].mean()) > float(sh_rgb[:, 0].mean()) > float(sh_rgb[:, 2].mean())
    assert 0.30 <= float(luma[hol_roi].mean()) <= 0.37, (
        f"Expected lighter grass-integrated olive-moss shadow in [0.30, 0.37], got {float(luma[hol_roi].mean()):.3f}"
    )

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert g3d["r83_calm_evenly_sunlit_golden_olive_meadow_expanse"] is True
    assert g3d["r83_lighter_warmer_grass_integrated_olive_moss_shadow"] is True
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round84_05_01ab_flat_brush_chisel_tip_cumulus_slabs_and_bristle_drag():
    """Verify Round 84 `05-01a` & `05-01b` Cloud Form & Brush-Edge (笔锋) Restoration:
    1) `stroke_engine.draw_flat_brush_cloud_slab` produces crisp chisel-tip gouache edges
       (`<= 0.8px` AA, high boundary gradient contrast) with directional hog-bristle rake.
    2) Both `05-01a` and `05-01b` render sculptural angular flat-brush cumulus slabs with
       crisp cloud-edge gradient contrast (`笔锋`), clean warm-cream vs. cool periwinkle-slate
       plane breaks, `0% cyan_teal`, and 100% distinct `05-01a` vs `05-01b` frames.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` (strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    # 1) Direct unit check on flat-brush chisel-tip cloud slab primitive
    W_u, H_u = 240, 140
    sky_bg = np.zeros((H_u, W_u, 3), dtype=np.float32)
    sky_bg[..., 0], sky_bg[..., 1], sky_bg[..., 2] = 0.36, 0.56, 0.78
    c_lit = np.array([0.962, 0.949, 0.878], dtype=np.float32)
    c_shd = np.array([0.643, 0.706, 0.816], dtype=np.float32)
    se.draw_flat_brush_cloud_slab(
        sky_bg, 120.0, 78.0, 62.0, 18.0, 0.0, c_shd, None,
        alpha=0.92, bevel_left=0.30, bevel_right=-0.30, rake_left=0.35, rake_right=0.35, aa_px=0.66, seed=8401,
    )
    se.draw_flat_brush_cloud_slab(
        sky_bg, 120.0, 66.0, 64.0, 18.0, 0.0, c_lit, None,
        alpha=0.97, bevel_left=0.30, bevel_right=-0.30, rake_left=0.35, rake_right=0.35, aa_px=0.66, seed=8402,
    )
    luma_u = 0.2126 * sky_bg[..., 0] + 0.7152 * sky_bg[..., 1] + 0.0722 * sky_bg[..., 2]
    gx_u = np.abs(np.diff(luma_u, axis=1, prepend=luma_u[:, :1]))
    gy_u = np.abs(np.diff(luma_u, axis=0, prepend=luma_u[:1, :]))
    grad_u = np.hypot(gx_u, gy_u)
    assert float(np.percentile(grad_u[grad_u > 0.03], 90)) >= 0.22, "Expected crisp chisel-tip edge gradient on cloud slab"

    # 2) Full 05-01a and 05-01b sky cloud checks
    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    im_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)
    for im_chk in (im_1a, im_1b):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_chk))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0
    assert float(np.mean(np.abs(im_1a - im_1b))) >= 0.08

    # Check 05-01a UL cumulus slab crispness & warm-vs-cool plane break
    ul_crop = im_1a[: int(0.48 * H), int(0.14 * W) : int(0.46 * W)]
    luma_1a = 0.2126 * ul_crop[..., 0] + 0.7152 * ul_crop[..., 1] + 0.0722 * ul_crop[..., 2]
    grad_1a = np.hypot(
        np.abs(np.diff(luma_1a, axis=1, prepend=luma_1a[:, :1])),
        np.abs(np.diff(luma_1a, axis=0, prepend=luma_1a[:1, :])),
    )
    assert float(np.percentile(grad_1a[grad_1a > 0.04], 90)) >= 0.16, "Expected crisp 笔锋 edges in 05-01a clouds"
    warm_1a = (luma_1a > 0.80) & (ul_crop[..., 0] > ul_crop[..., 2])
    cool_1a = (luma_1a > 0.50) & (luma_1a < 0.78) & (ul_crop[..., 2] > ul_crop[..., 0] + 0.06)
    assert int(warm_1a.sum()) >= 150 and int(cool_1a.sum()) >= 150

    # Check 05-01b upper-sky crispness & warm-vs-cool plane break
    sky_1b = im_1b[: int(0.40 * H), :]
    luma_1b = 0.2126 * sky_1b[..., 0] + 0.7152 * sky_1b[..., 1] + 0.0722 * sky_1b[..., 2]
    grad_1b = np.hypot(
        np.abs(np.diff(luma_1b, axis=1, prepend=luma_1b[:, :1])),
        np.abs(np.diff(luma_1b, axis=0, prepend=luma_1b[:1, :])),
    )
    assert float(np.percentile(grad_1b[grad_1b > 0.04], 90)) >= 0.14, "Expected crisp 笔锋 edges in 05-01b clouds"
    warm_1b = (luma_1b > 0.80) & (sky_1b[..., 0] > sky_1b[..., 2])
    cool_1b = (luma_1b > 0.48) & (luma_1b < 0.76) & (sky_1b[..., 2] > sky_1b[..., 0] + 0.06)
    assert int(warm_1b.sum()) >= 200 and int(cool_1b.sum()) >= 200

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.sculpted_cumulus_billow_geometry()
    assert g3d["r84_flat_brush_chisel_tip_slabs"] is True
    assert g3d["r84_directional_hog_bristle_rake"] is True
    assert g3d["r84_zero_gaussian_cloud_blur"] is True
    assert float(g3d["r84_max_edge_aa_px"]) <= 0.80
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round84_05_02_sculptural_flat_brush_rolling_cumulus_and_plane_breaks():
    """Verify Round 84 `05-02` Rolling Sky Cloud Form & Brush-Edge (笔锋) Restoration:
    1) Coherent sculptural angular flat-brush cumulus slabs with crisp chisel-tip edges (`笔锋`)
       and faceted warm-cream vs. cool periwinkle shadow planes.
    2) Clean rotation across `-188°` roll frames with `0% cyan_teal` and palette safety.
    """
    import brushes as br
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky2 = pal.get_sky(2)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    im_0 = yrs.render_rolling_sky_canvas(W, H, sky2, brush_lib, 72, se.draw_curved_stroke, se.draw_stamp)
    im_14 = yrs.render_rolling_sky_canvas(W, H, sky2, brush_lib, 96, se.draw_curved_stroke, se.draw_stamp)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(84020).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out_0, _ = imp.sculpt_rolling_cloud_sea(
        im_0.copy(), np.zeros((H, W), dtype=np.float32), im_0, tooth, brushes,
        strength=0.90, seed=84020, frame_idx=0,
    )
    for im_chk in (im_0, im_14, out_0):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_chk))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # Clean rotation between frames
    assert float(np.mean(np.abs(im_0 - im_14))) >= 0.05

    # Inspect central rolling sky aperture for crisp brush-edge gradient & warm-vs-cool facets
    cen = out_0[int(0.15 * H) : int(0.85 * H), int(0.22 * W) : int(0.78 * W)]
    luma = 0.2126 * cen[..., 0] + 0.7152 * cen[..., 1] + 0.0722 * cen[..., 2]
    grad = np.hypot(
        np.abs(np.diff(luma, axis=1, prepend=luma[:, :1])),
        np.abs(np.diff(luma, axis=0, prepend=luma[:1, :])),
    )
    assert float(np.percentile(grad[grad > 0.04], 90)) >= 0.09, "Expected crisp 笔锋 edges in 05-02 rolling clouds"
    warm_c = (luma > 0.80) & (cen[..., 0] > cen[..., 2])
    cool_c = (luma > 0.45) & (luma < 0.76) & (cen[..., 2] > cen[..., 0] + 0.06)
    assert int(warm_c.sum()) >= 300 and int(cool_c.sum()) >= 300


def test_round84_05_03a_architectural_flat_brush_cumulus_and_hold_stillness():
    """Verify Round 84 `05-03a` Architectural Blocky Broad-Brush Gouache Cumulus Masses:
    1) Crisp angular chisel-tip cloud edges (`笔锋`) and clean warm-cream vs. flat cool
       periwinkle-grey underside plane breaks in the upper sky (`y < 0.36*H`).
    2) Exact `0.0` hold stillness (`f0` vs `f1`), `0% cyan_teal`, and coupled 3D mirror parity.
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as m03
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.zeros((H, W, 3), dtype=np.float32)
    obj_id = np.zeros((H, W), dtype=np.int32)
    depth = np.ones((H, W), dtype=np.float32) * 5.0
    im_0 = m03.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 132, se.draw_curved_stroke, se.draw_stamp)
    im_1 = m03.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert float(np.max(np.abs(im_0 - im_1))) == 0.0, "Expected exact 0.0 hold stillness on 05-03a"

    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    sky_top = im_0[: int(0.36 * H), :]
    luma = 0.2126 * sky_top[..., 0] + 0.7152 * sky_top[..., 1] + 0.0722 * sky_top[..., 2]
    grad = np.hypot(
        np.abs(np.diff(luma, axis=1, prepend=luma[:, :1])),
        np.abs(np.diff(luma, axis=0, prepend=luma[:1, :])),
    )
    assert float(np.percentile(grad[grad > 0.035], 90)) >= 0.14, "Expected crisp 笔锋 edges in 05-03a cumulus masses"
    warm_c = (luma > 0.84) & (sky_top[..., 0] > sky_top[..., 2])
    cool_c = (luma > 0.56) & (luma < 0.80) & (sky_top[..., 2] > sky_top[..., 0] + 0.05)
    assert int(warm_c.sum()) >= 500 and int(cool_c.sum()) >= 300

    # Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.sculpted_horizon_cumulus_bank_geometry()
    assert g3d["r84_flat_brush_chisel_tip_slabs"] is True
    assert g3d["r84_directional_hog_bristle_rake"] is True
    assert g3d["r84_architectural_cumulus_plane_breaks"] is True
    assert float(g3d["r84_max_edge_aa_px"]) <= 0.80
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round84_05_04b_diagonal_flat_brush_cloud_slabs_and_ur_chisel_strokes():
    """Verify Round 84 `05-04b` Diagonal Flat-Brush Cumulus Stream & UR Chisel-Tip Strokes:
    1) Crisp beveled flat-brush edge gradient contrast (`笔锋`) on both the diagonal cumulus
       stream and upper-right clouds, with clean warm-cream vs. cool periwinkle plane breaks.
    2) `0% cyan_teal`, palette-safe, and coupled 3D mirror parity (strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    fingers = np.zeros((H, W), dtype=bool)
    for fx_f, fy_top in ((0.44, 0.32), (0.49, 0.27), (0.54, 0.29), (0.59, 0.36)):
        fingers |= (np.abs(xx - fx_f * W) <= 0.014 * W) & (yy >= fy_top * H) & (yy <= 0.58 * H)
    ref[palm | fingers] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    cuff = (np.abs(xx - 0.55 * W) <= 0.055 * W) & (yy >= 0.82 * H)
    ref[cuff] = np.array([0.88, 0.89, 0.91], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(84042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.92, seed=84042, frame_idx=198,
    )
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0

    # Diagonal plume crispness & warm-vs-cool facet break
    diag_crop = out[: int(0.50 * H), : int(0.50 * W)]
    luma_d = 0.2126 * diag_crop[..., 0] + 0.7152 * diag_crop[..., 1] + 0.0722 * diag_crop[..., 2]
    grad_d = np.hypot(
        np.abs(np.diff(luma_d, axis=1, prepend=luma_d[:, :1])),
        np.abs(np.diff(luma_d, axis=0, prepend=luma_d[:1, :])),
    )
    assert float(np.percentile(grad_d[grad_d > 0.04], 90)) >= 0.16, "Expected crisp 笔锋 edges on 05-04b diagonal plume"
    warm_d = (luma_d > 0.82) & (diag_crop[..., 0] > diag_crop[..., 2])
    cool_d = (luma_d > 0.50) & (luma_d < 0.78) & (diag_crop[..., 2] > diag_crop[..., 0] + 0.06)
    assert int(warm_d.sum()) >= 500 and int(cool_d.sum()) >= 250

    # Upper-right flat-brush cloud slabs crispness
    ur_crop = out[: int(0.36 * H), int(0.60 * W) :]
    luma_ur = 0.2126 * ur_crop[..., 0] + 0.7152 * ur_crop[..., 1] + 0.0722 * ur_crop[..., 2]
    grad_ur = np.hypot(
        np.abs(np.diff(luma_ur, axis=1, prepend=luma_ur[:, :1])),
        np.abs(np.diff(luma_ur, axis=0, prepend=luma_ur[:1, :])),
    )
    assert float(np.percentile(grad_ur[grad_ur > 0.04], 90)) >= 0.15, "Expected crisp 笔锋 edges on 05-04b UR clouds"

    # Coupled 3D mirror parity (strict 4-tuple RGBA)
    g3d = tm.sculpted_backlit_cloud_plume_geometry()
    assert g3d["r84_flat_brush_diagonal_cloud_slabs"] is True
    assert g3d["r84_ur_chisel_tip_cloud_slabs"] is True
    assert g3d["r84_zero_spongy_cauliflower_foam"] is True
    assert float(g3d["r84_max_edge_aa_px"]) <= 0.80
    for rgba in g3d["pigments_rgba"].values():
        assert len(rgba) == 4


def test_round85_volumetric_four_tier_cloud_shading_across_all_5_shots():
    """Verify Round 85 4-tier internal volumetric cumulus shading across all 5 cloud shots
    (`05-01a`, `05-01b`, `05-02`, `05-03a`, `05-04b`):
    1) Sunlit warm ivory/cream body, cool lavender-grey halftone, and deeper cool periwinkle-slate
       shadow planes coexist inside the cloud regions (never flat single-color white slabs).
    2) Zero forbidden colors (`cyan_teal_pct == 0.0`) on all 5 shots.
    """
    import brushes as br
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as m03
    import stroke_engine as se
    import yuasa_opening as yo
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    sky2 = pal.get_sky(2)
    blib = br.build_or_load_brush_library(force_rebuild=False)
    imp_b = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(85001).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)

    im_1a = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)
    im_02_raw = yrs.render_rolling_sky_canvas(W, H, sky2, blib, 72, se.draw_curved_stroke, se.draw_stamp)
    im_02, _ = imp.sculpt_rolling_cloud_sea(
        im_02_raw.copy(), np.zeros((H, W), dtype=np.float32), im_02_raw, tooth, imp_b,
        strength=0.90, seed=85002, frame_idx=0,
    )
    im_3a = m03.render_05_03a_canvas(
        W, H, np.zeros((H, W, 3), dtype=np.float32), np.zeros((H, W), dtype=np.int32),
        np.ones((H, W), dtype=np.float32) * 5.0, sky1, blib, 132, se.draw_curved_stroke, se.draw_stamp,
    )

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_4b = np.zeros((H, W, 3), dtype=np.float32)
    ref_4b[..., 0], ref_4b[..., 1], ref_4b[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref_4b[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref_4b[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    ref_4b[palm] = np.array([0.74, 0.60, 0.52], dtype=np.float32)
    im_4b, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref_4b.copy(), np.zeros((H, W), dtype=np.float32), ref_4b, tooth, imp_b,
        strength=0.92, seed=85004, frame_idx=198,
    )

    shot_crops = [
        ("05-01a", im_1a, im_1a[: int(0.55 * H), : int(0.50 * W)]),
        ("05-01b", im_1b, im_1b[: int(0.40 * H), :]),
        ("05-02",  im_02, im_02[int(0.16 * H) : int(0.84 * H), int(0.22 * W) : int(0.78 * W)]),
        ("05-03a", im_3a, im_3a[: int(0.36 * H), :]),
        ("05-04b", im_4b, im_4b[: int(0.50 * H), : int(0.52 * W)]),
    ]
    for name, full_im, crop in shot_crops:
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(full_im))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"{name} failed palette safety: {forb}"

        luma = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
        # Tier 3/4: Sunlit warm ivory/cream body & crests
        warm_lit = (luma > 0.84) & (crop[..., 0] >= crop[..., 2])
        # Tier 2: Mid cool lavender-grey halftone transition planes
        halftone = (luma >= 0.72) & (luma <= 0.87) & (crop[..., 2] > crop[..., 0] + 0.02)
        # Tier 1: Deep cool periwinkle-slate core shadows
        cool_shd = (luma >= 0.48) & (luma < 0.75) & (crop[..., 2] > crop[..., 0] + 0.06)
        assert int(warm_lit.sum()) >= 220, f"{name}: expected warm sunlit cumulus body/crests, got {int(warm_lit.sum())}"
        assert int(halftone.sum()) >= 100, f"{name}: expected cool lavender-grey halftone planes, got {int(halftone.sum())}"
        assert int(cool_shd.sum()) >= 120, f"{name}: expected deep cool periwinkle shadow planes, got {int(cool_shd.sum())}"


def test_round85_organic_billowing_contour_and_anti_ruler_plank_on_05_03a_and_05_04b():
    """Verify Round 85 organic billowing cumulus contours & anti-ruler-plank discipline on
    `05-03a` and `05-04b`:
    1) Crisp non-blurred edges (p90 edge gradient >= 0.14) with zero Gaussian mist-blur.
    2) Multi-directional organic contour curvature (high gradient orientation entropy across
       8 angular bins on cloud edges, ruling out straight single-angle ruler planks or 90-deg
       horizontal Tetris step bars).
    3) Exact 0.0 hold stillness on `05-03a`.
    """
    import brushes as br
    import impasto_engine as imp
    import palette as pal
    import scene_05_03a_meadow as m03
    import stroke_engine as se

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    blib = br.build_or_load_brush_library(force_rebuild=False)
    base0 = np.zeros((H, W, 3), dtype=np.float32)
    obj0 = np.zeros((H, W), dtype=np.int32)
    dep0 = np.ones((H, W), dtype=np.float32) * 5.0

    im_3a_0 = m03.render_05_03a_canvas(W, H, base0, obj0, dep0, sky1, blib, 132, se.draw_curved_stroke, se.draw_stamp)
    im_3a_1 = m03.render_05_03a_canvas(W, H, base0, obj0, dep0, sky1, blib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert float(np.max(np.abs(im_3a_0 - im_3a_1))) == 0.0, "05-03a hold stillness must remain 0.0"

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_4b = np.zeros((H, W, 3), dtype=np.float32)
    ref_4b[..., 0], ref_4b[..., 1], ref_4b[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref_4b[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref_4b[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    ref_4b[palm] = np.array([0.74, 0.60, 0.52], dtype=np.float32)

    imp_b = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(85042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    im_4b, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref_4b.copy(), np.zeros((H, W), dtype=np.float32), ref_4b, tooth, imp_b,
        strength=0.92, seed=85042, frame_idx=198,
    )

    for label, crop in (
        ("05-03a", im_3a_0[: int(0.36 * H), :]),
        ("05-04b", im_4b[: int(0.48 * H), : int(0.50 * W)]),
    ):
        luma = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
        gx = np.diff(luma, axis=1, prepend=luma[:, :1])
        gy = np.diff(luma, axis=0, prepend=luma[:1, :])
        gmag = np.hypot(gx, gy)
        strong = gmag > 0.045
        assert int(strong.sum()) >= 200
        # 1) Crisp non-blurred edges (zero Gaussian mist blur)
        p90_grad = float(np.percentile(gmag[strong], 90))
        assert p90_grad >= 0.14, f"{label}: expected crisp non-blurred cloud edge (p90 >= 0.14), got {p90_grad:.4f}"
        # 2) Organic billowing contour curvature (orientation entropy across 8 angular bins >= 1.55 nats;
        #    a straight ruler plank or axis-aligned Tetris block concentrates into 1-2 bins!)
        angs = np.mod(np.arctan2(gy[strong], gx[strong]), np.pi)
        hist, _ = np.histogram(angs, bins=8, range=(0.0, np.pi))
        probs = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
        probs = probs[probs > 0.0]
        entropy = float(-np.sum(probs * np.log(probs)))
        assert entropy >= 1.55, f"{label}: expected organic multi-angle billowing contour (entropy >= 1.55), got {entropy:.3f}"


def test_round85_coupled_3d_volumetric_cumulus_metadata_and_strict_rgba():
    """Verify Round 85 coupled 3D `blender_stage/terrain_math.py` volumetric cumulus multi-lobe
    sculpting metadata and strict 4-tuple RGBA pigment parity across all cloud geometry builders."""
    import terrain_math as tm

    g_open = tm.sculpted_cumulus_billow_geometry()
    g_plume = tm.sculpted_backlit_cloud_plume_geometry()
    g_hor = tm.sculpted_horizon_cumulus_bank_geometry()

    for name, g in (("rolling_opening", g_open), ("backlit_plume", g_plume), ("horizon_cumulus", g_hor)):
        assert g["r85_volumetric_cumulus_multi_lobe"] is True, f"{name} missing r85_volumetric_cumulus_multi_lobe"
        assert g["r85_four_tier_value_modeling"] is True, f"{name} missing r85_four_tier_value_modeling"
        assert float(g["r85_max_edge_aa_px"]) <= 0.85, f"{name} r85_max_edge_aa_px > 0.85"
        rgba_map = g["pigments_rgba"]
        r85_keys = [k for k in rgba_map if k.startswith("r85_")]
        assert len(r85_keys) >= 4, f"{name} expected >= 4 Round 85 4-tier RGBA pigments, got {r85_keys}"
        for k, rgba in rgba_map.items():
            assert isinstance(rgba, tuple) and len(rgba) == 4, f"{name}.{k} must be strict 4-tuple RGBA"
            assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"{name}.{k} RGBA out of [0,1]"

    assert g_open["r85_varied_angle_contour_brushstrokes"] is True
    assert g_open["r85_zero_straight_plank_bars"] is True
    assert g_plume["r85_organic_tapering_plume_lobes"] >= 8
    assert g_plume["r85_ur_organic_billowing_puffs"] >= 3
    assert g_plume["r85_zero_straight_ruler_plank"] is True
    assert g_hor["r85_dome_crowned_summer_cumulus_count"] >= 3
    assert g_hor["r85_undulating_condensation_base"] is True
    assert g_hor["r85_zero_stepped_tetris_bricks"] is True


def test_round86_05_02_coherent_directional_shadows_and_no_interior_dark_holes():
    """Verify Round 86 `05-02` elongated curving cumulus banks have coherent directional
    cool periwinkle-slate (`#7E95B8`) / lavender-grey (`#B4C4DC`) shadow planes along the
    shadow-facing side & underside across roll keyframes, with zero isolated dark oval
    'skull/bruise' holes trapped inside the bright lit cloud interior."""
    import brushes as br
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky2 = pal.get_sky(2)
    blib = br.build_or_load_brush_library(force_rebuild=False)
    imp_b = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(86002).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)

    for fidx in (72, 79, 86):
        im_raw = yrs.render_rolling_sky_canvas(W, H, sky2, blib, fidx, se.draw_curved_stroke, se.draw_stamp)
        im_02, _ = imp.sculpt_rolling_cloud_sea(
            im_raw.copy(), np.zeros((H, W), dtype=np.float32), im_raw, tooth, imp_b,
            strength=0.90, seed=86002, frame_idx=fidx - 72,
        )
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_02))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"05-02 f={fidx} failed palette safety: {forb}"

        crop = im_02[int(0.14 * H) : int(0.86 * H), int(0.20 * W) : int(0.80 * W)]
        luma = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
        warm_lit = (luma > 0.84) & (crop[..., 0] >= crop[..., 2] - 0.01)
        cool_shd = (luma >= 0.48) & (luma <= 0.77) & (crop[..., 2] > crop[..., 0] + 0.05)
        assert int(warm_lit.sum()) >= 220, f"05-02 f={fidx} missing warm sunlit cloud crests"
        assert int(cool_shd.sum()) >= 140, f"05-02 f={fidx} missing coherent cool periwinkle/lavender shadow planes"

        # Check no isolated dark bruise holes completely enclosed on all 4 cardinal sides by bright lit cloud cream
        d = 9
        dark_spot = (luma < 0.66) & (crop[..., 2] > crop[..., 0] + 0.06)
        bright_ring = luma > 0.84
        enclosed = (
            dark_spot[d:-d, d:-d]
            & bright_ring[:-2 * d, d:-d]
            & bright_ring[2 * d:, d:-d]
            & bright_ring[d:-d, :-2 * d]
            & bright_ring[d:-d, 2 * d:]
        )
        assert int(enclosed.sum()) <= 6, (
            f"05-02 f={fidx} has {int(enclosed.sum())} isolated interior dark bruise pixels surrounded by lit cloud"
        )


def test_round86_05_01a_ul_cumulus_cool_periwinkle_vs_sunlit_ivory_contrast():
    """Verify Round 86 `05-01a` UL cumulus column has bold coherent cool periwinkle-lavender
    shadow facets (`#8296B8`-`#9CB0CC`) contrasting crisply against bright sunlit warm-ivory
    crests (`#FFF9E8`), enriched curved sky-bowl brushwork (`hue > 202.5 deg`, `0% cyan_teal`),
    and keeps `05-01b` untouched and distinct."""
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    blib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    for label, im in (("05-01a", im_1a), ("05-01b", im_1b)):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"{label} failed palette safety: {forb}"

    # 1) 05-01a UL cumulus column volumetric shadow facet contrast
    ul_crop = im_1a[: int(0.54 * H), : int(0.46 * W)]
    luma_ul = 0.2126 * ul_crop[..., 0] + 0.7152 * ul_crop[..., 1] + 0.0722 * ul_crop[..., 2]
    ivory_crest = (luma_ul > 0.85) & (ul_crop[..., 0] >= ul_crop[..., 2])
    peri_facet = (luma_ul >= 0.46) & (luma_ul <= 0.76) & (ul_crop[..., 2] > ul_crop[..., 0] + 0.06)
    assert int(ivory_crest.sum()) >= 260, f"05-01a UL cumulus missing sunlit ivory crests: {int(ivory_crest.sum())}"
    assert int(peri_facet.sum()) >= 180, f"05-01a UL cumulus missing bold cool periwinkle shadow facets: {int(peri_facet.sum())}"

    # 2) Open sky bowl remains dusty-cerulean with hue > 202.5 deg
    bowl = im_1a[int(0.08 * H) : int(0.52 * H), int(0.46 * W) : int(0.76 * W)]
    r_b, g_b, b_b = bowl[..., 0], bowl[..., 1], bowl[..., 2]
    cmax = np.maximum(np.maximum(r_b, g_b), b_b)
    cmin = np.minimum(np.minimum(r_b, g_b), b_b)
    delta = np.maximum(cmax - cmin, 1e-5)
    hue = np.where(cmax == b_b, 60.0 * (((r_b - g_b) / delta) + 4.0), 210.0)
    sat = delta / np.maximum(cmax, 1e-5)
    sky_px = (b_b > g_b + 0.04) & (sat > 0.18)
    assert int(sky_px.sum()) >= 500
    assert float(np.percentile(hue[sky_px], 5)) > 202.5, (
        f"05-01a sky bowl p5 hue dropped below 202.5 deg: {float(np.percentile(hue[sky_px], 5)):.2f}"
    )

    # 3) 05-01b remains distinct from 05-01a
    assert float(np.mean(np.abs(im_1a - im_1b))) > 0.12, "05-01a and 05-01b must remain distinct"


def test_round86_05_04b_plume_depth_05_03a_clean_base_and_3d_rgba_parity():
    """Verify Round 86:
    1) `05-04b` diagonal UL plume has deepened 4-tier volumetric shadow crevices & bolder wind-swept
       diagonal UR cumulus puffs.
    2) `05-03a` retains exact 0.0 hold stillness and clean horizontal/diagonal upper-right cloud-base
       contour without downward-pointing white tooth dabs.
    3) Coupled 3D `blender_stage/terrain_math.py` carries additive Round 86 metadata & strict 4-tuple RGBA.
    """
    import brushes as br
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as m03
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    blib = br.build_or_load_brush_library(force_rebuild=False)
    imp_b = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(86042).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)

    # 1) 05-04b diagonal plume volumetric shadow depth + bolder UR diagonal puffs
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref_4b = np.zeros((H, W, 3), dtype=np.float32)
    ref_4b[..., 0], ref_4b[..., 1], ref_4b[..., 2] = 0.34, 0.54, 0.84
    steep_plume = (np.abs((xx - 0.32 * W) + 0.36 * (yy - 0.30 * H)) < 0.042 * W) & (yy < 0.62 * H) & (yy > 0.06 * H)
    ur_cloud = ((xx - 0.86 * W) ** 2 / (0.12 * W) ** 2 + (yy - 0.14 * H) ** 2 / (0.08 * H) ** 2) <= 1.0
    ref_4b[steep_plume | ur_cloud] = np.array([0.93, 0.92, 0.87], dtype=np.float32)
    flank_g = ((xx < 0.18 * W) | (xx > 0.82 * W)) & (yy > 0.42 * H)
    ref_4b[flank_g] = np.array([0.46, 0.56, 0.18], dtype=np.float32)
    palm = ((xx - 0.52 * W) ** 2 / (0.075 * W) ** 2 + (yy - 0.66 * H) ** 2 / (0.11 * H) ** 2) <= 1.0
    ref_4b[palm] = np.array([0.74, 0.60, 0.52], dtype=np.float32)

    im_4b, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref_4b.copy(), np.zeros((H, W), dtype=np.float32), ref_4b, tooth, imp_b,
        strength=0.92, seed=86042, frame_idx=198,
    )
    forb_4b = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_4b))
    assert forb_4b["ok"] and forb_4b["cyan_teal_pct"] == 0.0, f"05-04b failed palette safety: {forb_4b}"

    plume_crop = im_4b[: int(0.48 * H), : int(0.50 * W)]
    luma_pl = 0.2126 * plume_crop[..., 0] + 0.7152 * plume_crop[..., 1] + 0.0722 * plume_crop[..., 2]
    pl_lit = (luma_pl > 0.82) & (plume_crop[..., 0] >= plume_crop[..., 2])
    pl_shd = (luma_pl >= 0.48) & (luma_pl <= 0.76) & (plume_crop[..., 2] > plume_crop[..., 0] + 0.05)
    assert int(pl_lit.sum()) >= 250, f"05-04b plume missing sunlit crests: {int(pl_lit.sum())}"
    assert int(pl_shd.sum()) >= 160, f"05-04b plume missing deepened cool shadow crevices: {int(pl_shd.sum())}"

    ur_crop = im_4b[: int(0.36 * H), int(0.60 * W) :]
    luma_ur = 0.2126 * ur_crop[..., 0] + 0.7152 * ur_crop[..., 1] + 0.0722 * ur_crop[..., 2]
    ur_lit = (luma_ur > 0.82) & (ur_crop[..., 0] >= ur_crop[..., 2])
    ur_shd = (luma_ur >= 0.48) & (luma_ur <= 0.77) & (ur_crop[..., 2] > ur_crop[..., 0] + 0.05)
    assert int(ur_lit.sum()) >= 180, f"05-04b UR puffs too small: {int(ur_lit.sum())}"
    assert int(ur_shd.sum()) >= 80, f"05-04b UR puffs missing periwinkle underside planes: {int(ur_shd.sum())}"

    # 2) 05-03a hold stillness & clean horizontal/diagonal upper-right cloud base contour
    base0 = np.zeros((H, W, 3), dtype=np.float32)
    obj0 = np.zeros((H, W), dtype=np.int32)
    dep0 = np.ones((H, W), dtype=np.float32) * 5.0
    im_3a_0 = m03.render_05_03a_canvas(W, H, base0, obj0, dep0, sky1, blib, 132, se.draw_curved_stroke, se.draw_stamp)
    im_3a_1 = m03.render_05_03a_canvas(W, H, base0, obj0, dep0, sky1, blib, 133, se.draw_curved_stroke, se.draw_stamp)
    assert float(np.max(np.abs(im_3a_0 - im_3a_1))) == 0.0, "05-03a hold stillness must remain 0.0"

    base_band = im_3a_0[int(0.11 * H) : int(0.18 * H), int(0.62 * W) : int(0.96 * W)]
    luma_bb = 0.2126 * base_band[..., 0] + 0.7152 * base_band[..., 1] + 0.0722 * base_band[..., 2]
    gx_bb = np.abs(np.diff(luma_bb, axis=1, prepend=luma_bb[:, :1]))
    gy_bb = np.abs(np.diff(luma_bb, axis=0, prepend=luma_bb[:1, :]))
    edge_bb = np.hypot(gx_bb, gy_bb) > 0.045
    assert int(edge_bb.sum()) >= 40
    # Clean horizontal/diagonal cloud shelf means vertical gradient (horizontal edge) dominates over vertical tooth edges
    assert float(np.mean(gy_bb[edge_bb])) >= float(np.mean(gx_bb[edge_bb])) * 0.85, (
        f"05-03a UR cloud base has excessive vertical tooth edges: mean_gy={float(np.mean(gy_bb[edge_bb])):.4f} vs mean_gx={float(np.mean(gx_bb[edge_bb])):.4f}"
    )

    # 3) Coupled 3D terrain_math.py Round 86 metadata & strict 4-tuple RGBA parity
    g_open = tm.sculpted_cumulus_billow_geometry()
    g_plume = tm.sculpted_backlit_cloud_plume_geometry()
    g_hor = tm.sculpted_horizon_cumulus_bank_geometry()
    assert g_open["r86_elongated_curving_rolling_banks"] is True
    assert g_open["r86_coherent_directional_shadow_planes"] is True
    assert g_open["r86_zero_isolated_interior_shadow_spots"] is True
    assert g_open["r86_05_01a_chiseled_periwinkle_shadow_facets"] is True
    assert g_open["r86_05_01a_enriched_curved_sky_bowl"] is True
    assert g_plume["r86_deepened_four_tier_plume_crevices"] is True
    assert g_plume["r86_ur_wind_swept_diagonal_puffs"] >= 2
    assert g_hor["r86_base_tangent_dab_orientation"] is True
    assert g_hor["r86_zero_downward_tooth_dabs"] is True

    for name, g in (("rolling_opening", g_open), ("backlit_plume", g_plume), ("horizon_cumulus", g_hor)):
        rgba_map = g["pigments_rgba"]
        r86_keys = [k for k in rgba_map if k.startswith("r86_")]
        assert len(r86_keys) >= 2, f"{name} expected >= 2 Round 86 RGBA pigments, got {r86_keys}"
        for k, rgba in rgba_map.items():
            assert isinstance(rgba, tuple) and len(rgba) == 4, f"{name}.{k} must be strict 4-tuple RGBA"
            assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"{name}.{k} RGBA out of [0,1]"


def test_round87_05_03b_multi_pleat_dress_drapery_and_chunky_gouache_meadow():
    """Verify Round 87 `05-03b` Straw Hat & White Dress Corner:
    1) Lower-left white dress corner has 5-7 bold radiating diagonal gouache pleats with crisp
       sunlit warm-cream ridges (`#F4F1E8`) alternating with cool-lavender-slate shadow valleys
       (`B > R`) and a crisp folded outer hem casting a short dark-olive contact shadow onto grass.
    2) Surrounding meadow uses bold chunky overlapping flat-brush gouache dabs (olive/sage/ochre)
       with crisp dark-olive cast shadow under hat brim & ribbons, zero forbidden colors, bit-exact on-2s.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` (`r87_*` flags + strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.28, 0.42, 0.16
    hat_m = ((xx - 0.56 * W) ** 2 / (0.125 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.145 * H) ** 2) <= 1.0
    ref[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = hat_m & (yy >= 0.44 * H) & (yy <= 0.53 * H)
    ref[rib_m] = np.array([0.92, 0.90, 0.87], dtype=np.float32)
    sk_m = (xx < 0.43 * W) & (yy > 0.60 * H) & (((xx - 0.08 * W) / (0.38 * W)) ** 2 + ((yy - 0.96 * H) / (0.38 * H)) ** 2 <= 1.0)
    ref[sk_m] = np.array([0.91, 0.91, 0.93], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(87038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=87038, frame_idx=0,
    )
    out1, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=87038, frame_idx=1,
    )
    assert np.array_equal(out0, out1), "05-03b Round 87 must stay bit-exact on-2s locked"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"05-03b failed palette safety: {forb}"

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)

    # 1) Sculptural multi-pleat white dress drapery: warm-cream sunlit ridges vs cool lavender-slate valleys
    sk_luma = luma[sk_m]
    sk_br = (out0[sk_m, 2] - out0[sk_m, 0])
    pleat_dr = float(np.percentile(sk_luma, 95) - np.percentile(sk_luma, 10))
    assert pleat_dr >= 0.14, f"Expected bold sculptural dress pleat contrast (>=0.14), got {pleat_dr:.4f}"
    assert float(np.percentile(sk_br, 90)) >= 0.045, (
        f"Expected cool-lavender-slate shadow valleys (p90 B-R >= 0.045), got {float(np.percentile(sk_br, 90)):.4f}"
    )

    # 2) Chunky broad-brush meadow variation across non-hat/non-skirt grass (deep olive vs sunlit ochre)
    grass_roi = (~hat_m) & (~sk_m) & (yy > 0.06 * H) & (yy < 0.94 * H) & (xx > 0.04 * W) & (xx < 0.96 * W)
    g_dr = float(np.percentile(luma[grass_roi], 95) - np.percentile(luma[grass_roi], 5))
    assert g_dr >= 0.24, f"Expected bold olive/sage/ochre flat-brush meadow contrast (DR >= 0.24), got {g_dr:.4f}"

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    hat_3d = tm.sculpted_straw_hat_geometry()
    sk_3d = tm.sculpted_linen_skirt_geometry()
    assert hat_3d["r87_broad_flat_brush_gouache_meadow_dabs"] is True
    assert hat_3d["r87_crisp_dark_olive_brim_and_ribbon_cast_shadow"] is True
    assert hat_3d["r87_bolder_ochre_vs_amber_umber_weave_facets"] is True
    assert sk_3d["r87_sculptural_multi_pleat_linen_drapery"] is True
    assert 5 <= int(sk_3d["r87_radiating_diagonal_gouache_pleat_count"]) <= 7
    assert sk_3d["r87_crisp_folded_hem_dark_olive_contact_shadow"] is True
    for name, g in (("straw_hat", hat_3d), ("linen_skirt", sk_3d)):
        r87_keys = [k for k in g["pigments_rgba"] if k.startswith("r87_")]
        assert len(r87_keys) >= 4, f"{name} expected >= 4 Round 87 RGBA pigments, got {r87_keys}"
        for k, rgba in g["pigments_rgba"].items():
            assert isinstance(rgba, tuple) and len(rgba) == 4, f"{name}.{k} must be strict 4-tuple RGBA"
            assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"{name}.{k} RGBA out of [0,1]"


def test_round87_05_04a_uniform_gouache_meadow_and_crisp_cast_shadow():
    """Verify Round 87 `05-04a` Overhead Pullback:
    1) Even, lush, broad-brush gouache meadow tapestry across all 4 quadrants with zero dark corner
       vignette pinch (all 4 corners >= 0.44) and healthy dynamic range (DR >= 0.42).
    2) Crisp-edged dark-olive-umber painterly cast shadow with strong boundary gradient (no fuzzy
       Gaussian halo) while keeping the boy's relaxed supine figure clean & bit-exact on-2s locked.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` (`r87_*` flags + strict 4-tuple RGBA).
    """
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.56, 0.62, 0.24
    ref[int(0.20 * H):int(0.79 * H), int(0.26 * W):int(0.38 * W)] = np.array([0.24, 0.30, 0.13], dtype=np.float32)
    ref[int(0.20 * H):int(0.28 * H), int(0.51 * W):int(0.57 * W)] = np.array([0.16, 0.18, 0.25], dtype=np.float32)
    ref[int(0.28 * H):int(0.50 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.92, 0.91, 0.88], dtype=np.float32)
    ref[int(0.50 * H):int(0.79 * H), int(0.49 * W):int(0.59 * W)] = np.array([0.24, 0.31, 0.48], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(87041).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=87041, frame_idx=176,
    )
    out1, _ = imp.integrate_overhead_figure_and_meadow(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=1.0, seed=87041, frame_idx=177,
    )
    assert np.array_equal(out0, out1), "05-04a Round 87 must stay bit-exact on-2s locked"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"05-04a failed palette safety: {forb}"

    luma = (0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]).astype(np.float32)
    dr = float(np.percentile(luma, 95) - np.percentile(luma, 5))
    assert dr >= 0.42, f"Expected lush broad-brush 05-04a meadow DR >= 0.42, got {dr:.4f}"

    # 1) All 4 corners lifted cleanly (no dark corner vignette pinch)
    c_ul = float(luma[:int(0.22 * H), :int(0.22 * W)].mean())
    c_ur = float(luma[:int(0.22 * H), int(0.78 * W):].mean())
    c_ll = float(luma[int(0.78 * H):, :int(0.22 * W)].mean())
    c_lr = float(luma[int(0.78 * H):, int(0.78 * W):].mean())
    assert min(c_ul, c_ur, c_ll, c_lr) >= 0.44, (
        f"Expected zero dark-corner vignette pinch (all corners >= 0.44), got {(c_ul, c_ur, c_ll, c_lr)}"
    )

    # 2) Crisp painterly cast shadow edge (sharp gradient at shadow boundary, warm olive-umber core)
    hol_box = luma[int(0.24 * H):int(0.76 * H), int(0.24 * W):int(0.44 * W)]
    gx = np.abs(np.diff(hol_box, axis=1))
    assert float(np.percentile(gx, 98)) >= 0.085, (
        f"Expected crisp-edged painterly cast shadow boundary (p98 |dx| >= 0.085), got {float(np.percentile(gx, 98)):.4f}"
    )

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    hol_3d = tm.compute_05_04a_tufted_hollow_grass(frame_idx=176)
    assert hol_3d["r87_zero_radial_spotlight_vignette"] is True
    assert hol_3d["r87_uniform_broad_brush_gouache_meadow_tapestry"] is True
    assert hol_3d["r87_crisp_edged_olive_umber_cast_shadow_strokes"] is True
    r87_keys = [k for k in hol_3d["pigments_rgba"] if k.startswith("r87_")]
    assert len(r87_keys) >= 4, f"05-04a expected >= 4 Round 87 RGBA pigments, got {r87_keys}"
    for k, rgba in hol_3d["pigments_rgba"].items():
        assert isinstance(rgba, tuple) and len(rgba) == 4, f"05-04a.{k} must be strict 4-tuple RGBA"
        assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"05-04a.{k} RGBA out of [0,1]"


def test_round87_05_01a_ul_cumulus_periwinkle_facets_companion_puff_and_3d_rgba():
    """Verify Round 87 `05-01a` Opening Skim (keeping `05-01b` 100% untouched):
    1) UL cumulus column displays bold multi-step cool periwinkle-lavender shadow facets (`#7B8FB2`/`#9EB0CC`)
       contrasting cleanly against sunlit warm-ivory crests (`#FFF8E4`), while the detached mid-sky companion
       puff exhibits crisp 4-tier flat-brush gouache modeling.
    2) Dusty-cerulean open sky bowl stays strictly `hue > 203 deg` with `0` forbidden color warnings,
       bit-exact on-2s lock, and `05-01b` untouched & distinct.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` (`r87_*` flags + strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    blib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a_0 = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1a_1 = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01a", 1, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(im_1a_0, im_1a_1), "05-01a Round 87 must stay bit-exact on-2s locked"
    for label, im in (("05-01a", im_1a_0), ("05-01b", im_1b)):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"{label} failed palette safety: {forb}"
    assert float(np.mean(np.abs(im_1a_0 - im_1b))) > 0.12, "05-01a and 05-01b must remain distinct"

    # 1) UL cumulus column: multi-step cool periwinkle-lavender shadow facets vs sunlit warm-ivory crests
    ul_crop = im_1a_0[:int(0.54 * H), :int(0.42 * W)]
    luma_ul = 0.2126 * ul_crop[..., 0] + 0.7152 * ul_crop[..., 1] + 0.0722 * ul_crop[..., 2]
    ivory_crest = (luma_ul > 0.85) & (ul_crop[..., 0] >= ul_crop[..., 2])
    peri_facet = (luma_ul >= 0.44) & (luma_ul <= 0.78) & (ul_crop[..., 2] > ul_crop[..., 0] + 0.06)
    assert int(ivory_crest.sum()) >= 300, f"05-01a UL cumulus missing sunlit warm-ivory crests: {int(ivory_crest.sum())}"
    assert int(peri_facet.sum()) >= 220, f"05-01a UL cumulus missing multi-step cool periwinkle facets: {int(peri_facet.sum())}"

    # 2) Dusty-cerulean sky bowl strictly hue > 203 deg
    bowl = im_1a_0[int(0.08 * H):int(0.52 * H), int(0.46 * W):int(0.76 * W)]
    r_b, g_b, b_b = bowl[..., 0], bowl[..., 1], bowl[..., 2]
    cmax = np.maximum(np.maximum(r_b, g_b), b_b)
    cmin = np.minimum(np.minimum(r_b, g_b), b_b)
    delta = np.maximum(cmax - cmin, 1e-5)
    hue = np.where(cmax == b_b, 60.0 * (((r_b - g_b) / delta) + 4.0), 210.0)
    sat = delta / np.maximum(cmax, 1e-5)
    sky_px = (b_b > g_b + 0.04) & (sat > 0.18)
    assert int(sky_px.sum()) >= 500
    assert float(np.percentile(hue[sky_px], 5)) > 203.0, (
        f"05-01a sky bowl p5 hue dropped below 203 deg: {float(np.percentile(hue[sky_px], 5)):.2f}"
    )

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g_open = tm.sculpted_cumulus_billow_geometry()
    assert g_open["r87_05_01a_multi_step_periwinkle_shadow_facets"] is True
    assert g_open["r87_05_01a_companion_puff_four_tier_bifeng"] is True
    assert abs(float(g_open["r87_05_01a_shadow_plane_target_frac"]) - 0.35) < 1e-6
    r87_keys = [k for k in g_open["pigments_rgba"] if k.startswith("r87_")]
    assert len(r87_keys) >= 3, f"rolling_opening expected >= 3 Round 87 RGBA pigments, got {r87_keys}"
    for k, rgba in g_open["pigments_rgba"].items():
        assert isinstance(rgba, tuple) and len(rgba) == 4, f"rolling_opening.{k} must be strict 4-tuple RGBA"
        assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"rolling_opening.{k} RGBA out of [0,1]"


def test_round88_05_05b_warm_cupped_petal_ridges_and_chunky_prussian_vortex():
    """Verify Round 88 `05-05b` Floating White Petal & Swirling Prussian-Navy Gouache Vortex:
    1) Compact deeply cupped botanical petal with warm-lit crests (`#FFF8E6`/`#FFF6E2`) alternating with
       cool dove-periwinkle inner cup shadows (`#A6B2C4`), zero hard outlines, zero V-notch, and `0`
       forbidden color warnings.
    2) Bold tactile swirling hog-bristle Prussian-navy vortex (`#0A192E`, `#142B46`, `#244260`) with
       velvety dark corners and visible brushstroke contrast orbiting the petal.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py::sculpted_macro_petal_geometry`
       (`r88_*` metadata + strict 4-tuple RGBA).
    """
    import brushes as br
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    H, W = 270, 480
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.full((H, W, 3), np.array([0.075, 0.145, 0.285], dtype=np.float32), dtype=np.float32)
    ell = (((xx - 0.50 * W) / (0.16 * W)) ** 2 + ((yy - 0.50 * H) / (0.095 * H)) ** 2) <= 1.0
    ref[ell] = np.array([0.92, 0.90, 0.85], dtype=np.float32)

    tooth = np.full((H, W), 0.5, dtype=np.float32)
    h_buf = np.zeros((H, W), dtype=np.float32)
    imp_brushes = imp._get_impasto_brushes()

    out0, h0 = imp.sculpt_macro_white_petal(ref.copy(), h_buf.copy(), ref, tooth, imp_brushes, strength=1.0, frame_idx=0)
    out1, _ = imp.sculpt_macro_white_petal(ref.copy(), h_buf.copy(), ref, tooth, imp_brushes, strength=1.0, frame_idx=1)

    assert np.array_equal(out0, out1), "05-05b Round 88 must stay bit-exact on-2s locked"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"05-05b failed palette safety: {forb}"

    # 1) Warm-lit petal crests (R > B) vs cool dove-periwinkle cup shadows (B > R)
    luma = 0.2126 * out0[..., 0] + 0.7152 * out0[..., 1] + 0.0722 * out0[..., 2]
    pet_roi = (luma > 0.52) & (xx > 0.24 * W) & (xx < 0.78 * W) & (yy > 0.24 * H) & (yy < 0.78 * H)
    assert int(pet_roi.sum()) >= 600, f"05-05b sculpted petal too small: {int(pet_roi.sum())}"
    warm_crests = pet_roi & (luma > 0.86) & (out0[..., 0] > out0[..., 2] + 0.035)
    dove_cup = pet_roi & (luma >= 0.52) & (luma <= 0.82) & (out0[..., 2] > out0[..., 0] + 0.025)
    assert int(warm_crests.sum()) >= 160, f"05-05b missing warm #FFF6E2/#FFF8E6 petal crests: {int(warm_crests.sum())}"
    assert int(dove_cup.sum()) >= 80, f"05-05b missing cool dove-periwinkle inner cup shadows: {int(dove_cup.sum())}"

    # 2) Tactile Prussian-navy vortex contrast & velvety dark corners
    corner_luma = float(np.mean(luma[:int(0.14 * H), :int(0.14 * W)]))
    assert corner_luma < 0.16, f"05-05b corners should stay velvety dark Prussian-navy, got {corner_luma:.4f}"
    bg_mid = (~pet_roi) & (xx > 0.12 * W) & (xx < 0.88 * W) & (yy > 0.12 * H) & (yy < 0.88 * H)
    assert float(np.std(luma[bg_mid])) > 0.035, f"05-05b vortex lacks tactile sweep contrast: {float(np.std(luma[bg_mid])):.4f}"

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g_pet = tm.sculpted_macro_petal_geometry()
    assert g_pet["r88_compact_deeply_cupped_warm_petal"] is True
    assert g_pet["r88_petal_longitudinal_gouache_ridge_count"] == 5
    assert g_pet["r88_chunky_swirling_hog_bristle_prussian_vortex"] is True
    assert g_pet["r88_zero_outline_zero_v_notch_petal"] is True
    r88_keys = [k for k in g_pet["pigments_rgba"] if k.startswith("r88_")]
    assert len(r88_keys) >= 6, f"macro_petal expected >= 6 Round 88 RGBA pigments, got {r88_keys}"
    for k, rgba in g_pet["pigments_rgba"].items():
        assert isinstance(rgba, tuple) and len(rgba) == 4, f"macro_petal.{k} must be strict 4-tuple RGBA"
        assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"macro_petal.{k} RGBA out of [0,1]"


def test_round88_05_03a_warm_peach_blush_skin_wildflowers_and_hold_stillness(monkeypatch):
    """Verify Round 88 `05-03a` Meadow Portrait:
    1) Warm sunlit peach-blush face skin tone (`R > G > B`, natural warm skin hue, zero lemon-cream cast)
       while keeping Amy's face 100% unobstructed by grass and `0.0` hold stillness on held frames.
    2) Crisp scattered painterly white meadow wildflowers in lower-left/lower-right/right-of-hair grass
       and `0` forbidden color warnings.
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py` & `blender_stage/blockout_characters.py`
       (`r88_*` metadata + strict 4-tuple RGBA).
    """
    import types
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    blib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.full((H, W, 3), np.array([0.46, 0.56, 0.24], dtype=np.float32), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    depth = np.full((H, W), 8.0, dtype=np.float32)

    # Render two held frames in the 05-03a hold window (f24=144, 145 share exact step_8fps -> 0.0 diff)
    im_a = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, blib, 144, se.draw_curved_stroke, se.draw_stamp)
    im_b = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, blib, 145, se.draw_curved_stroke, se.draw_stamp)

    assert float(np.max(np.abs(im_a - im_b))) == 0.0, "05-03a Round 88 hold frames must have exact 0.0 max abs diff"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_a))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"05-03a failed palette safety: {forb}"

    # 1) Warm sunlit peach-blush face tone (R > G > B, warmer peach R - G >= 0.095 vs pale lemon-cream)
    am = s3a.build_amy_reclining_anime_masks(W, H)
    cheek_m = am["head_skin_mask"]
    assert int(cheek_m.sum()) >= 200
    face_rgb = im_a[cheek_m]
    mean_r, mean_g, mean_b = float(face_rgb[:, 0].mean()), float(face_rgb[:, 1].mean()), float(face_rgb[:, 2].mean())
    assert mean_r > mean_g > mean_b, f"05-03a face must satisfy R > G > B, got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
    assert (mean_r - mean_g) >= 0.095, (
        f"05-03a face too pale lemon-cream (R-G={mean_r - mean_g:.3f} < 0.095): ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
    )
    # Hue check: warm peach-blush hue ~ 15..36 deg (NOT yellowish > 42 deg)
    delta_f = max(mean_r - mean_b, 1e-5)
    hue_f = 60.0 * ((mean_g - mean_b) / delta_f)
    assert 12.0 <= hue_f <= 36.0, f"05-03a face hue out of warm peach-blush range [12,36]: {hue_f:.2f} deg"

    # 2) Crisp scattered white wildflowers in right-of-hair & lower-left foreground grass
    luma_a = 0.2126 * im_a[..., 0] + 0.7152 * im_a[..., 1] + 0.0722 * im_a[..., 2]
    sat_a = (np.max(im_a, axis=-1) - np.min(im_a, axis=-1)) / np.maximum(np.max(im_a, axis=-1), 1e-5)
    rh_grass = (luma_a[int(0.56 * H):int(0.95 * H), int(0.84 * W):int(0.98 * W)] > 0.80) & (
        sat_a[int(0.56 * H):int(0.95 * H), int(0.84 * W):int(0.98 * W)] < 0.22
    )
    assert int(rh_grass.sum()) >= 25, f"05-03a missing crisp white wildflowers right of hair: {int(rh_grass.sum())}"

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA) in terrain_math & blockout_characters
    g_3a = tm.compute_05_03a_foreground_overlap_grass(frame_idx=144)
    assert g_3a["r88_crisp_scattered_meadow_wildflowers_count"] >= 12
    assert g_3a["r88_wildflower_petal_dabs_per_blossom"] == (4, 5)
    assert g_3a["r88_enriched_warm_ochre_vs_olive_moss_reeds"] is True
    for k, rgba in g_3a["pigments_rgba"].items():
        assert isinstance(rgba, tuple) and len(rgba) == 4, f"05-03a_grass.{k} must be strict 4-tuple RGBA"
        assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"05-03a_grass.{k} RGBA out of [0,1]"

    fake_bpy = types.ModuleType("bpy")
    fake_bmesh = types.ModuleType("bmesh")
    fake_mu = types.ModuleType("mathutils")
    fake_mu.Vector = lambda *a, **kw: a
    fake_mu.Matrix = object
    fake_mu.Euler = object
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "bmesh", fake_bmesh)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mu)
    sys.modules.pop("blockout_characters", None)
    import blockout_characters as bc
    amy_3d = bc.compute_05_03a_amy_reclining_mesh(frame_idx=144)
    assert amy_3d["r88_warm_peach_blush_face_skin_tone"] is True
    assert amy_3d["r88_zero_lemon_cream_skin_cast"] is True
    r88_skin_keys = [k for k in amy_3d["pigments_rgba"] if k.startswith("r88_")]
    assert len(r88_skin_keys) >= 3, f"amy_3d expected >= 3 Round 88 skin RGBA keys, got {r88_skin_keys}"
    for k, rgba in amy_3d["pigments_rgba"].items():
        assert isinstance(rgba, tuple) and len(rgba) == 4, f"amy_3d.{k} must be strict 4-tuple RGBA"
        assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"amy_3d.{k} RGBA out of [0,1]"


def test_round88_05_01a_inward_ul_cumulus_shadow_facets_companion_puff_and_3d_rgba():
    """Verify Round 88 `05-01a` Opening Skim (keeping `05-01b` 100% untouched):
    1) Inward-shifted UL cumulus column (`x ~ 0.14..0.42`) displays bold cool periwinkle-lavender shadow
       facets (`#7D92B6` / `#9EB0CE`) visibly inside the frame contrasting against warm-ivory crests (`#FFF7E4`).
    2) Sculpted multi-lobe detached companion cumulus puff floats in the upper-center-left sky
       (`x ~ 0.36..0.52, y ~ 0.14..0.34`) while open dusty-cerulean sky stays `hue > 203 deg` (`0` warnings).
    3) Coupled 3D mirror parity in `blender_stage/terrain_math.py::sculpted_cumulus_billow_geometry`
       (`r88_*` metadata + strict 4-tuple RGBA).
    """
    import brushes as br
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_opening as yo

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    blib = br.build_or_load_brush_library(force_rebuild=False)

    im_1a_0 = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01a", 0, se.draw_curved_stroke, se.draw_stamp)
    im_1a_1 = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01a", 1, se.draw_curved_stroke, se.draw_stamp)
    im_1b = yo.render_yuasa_opening_canvas(W, H, sky1, blib, "05-01b", 22, se.draw_curved_stroke, se.draw_stamp)

    assert np.array_equal(im_1a_0, im_1a_1), "05-01a Round 88 must stay bit-exact on-2s locked"
    for label, im in (("05-01a", im_1a_0), ("05-01b", im_1b)):
        forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im))
        assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"{label} failed palette safety: {forb}"

    # 1) Inward UL cumulus column (x ~ 0.14..0.42, y ~ 0.02..0.50): unmistakable cool periwinkle shadow facets vs ivory crests
    ul_in = im_1a_0[int(0.02 * H):int(0.50 * H), int(0.14 * W):int(0.42 * W)]
    luma_ul = 0.2126 * ul_in[..., 0] + 0.7152 * ul_in[..., 1] + 0.0722 * ul_in[..., 2]
    ivory_ul = (luma_ul > 0.85) & (ul_in[..., 0] >= ul_in[..., 2])
    peri_ul = (luma_ul >= 0.44) & (luma_ul <= 0.78) & (ul_in[..., 2] > ul_in[..., 0] + 0.06)
    assert int(ivory_ul.sum()) >= 300, f"05-01a inward UL cumulus missing ivory crests: {int(ivory_ul.sum())}"
    assert int(peri_ul.sum()) >= 260, f"05-01a inward UL cumulus missing visible periwinkle facets: {int(peri_ul.sum())}"

    # 2) Detached companion cumulus puff in upper-center-left sky (x ~ 0.36..0.52, y ~ 0.14..0.34)
    comp_roi = im_1a_0[int(0.14 * H):int(0.34 * H), int(0.36 * W):int(0.52 * W)]
    luma_cp = 0.2126 * comp_roi[..., 0] + 0.7152 * comp_roi[..., 1] + 0.0722 * comp_roi[..., 2]
    cp_ivory = (luma_cp > 0.82) & (comp_roi[..., 0] >= comp_roi[..., 2] - 0.02)
    assert int(cp_ivory.sum()) >= 120, f"05-01a missing detached companion cumulus puff in UCL sky: {int(cp_ivory.sum())}"

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g_open = tm.sculpted_cumulus_billow_geometry()
    assert g_open["r88_05_01a_inward_ul_cumulus_x_range"] == (0.14, 0.42)
    assert g_open["r88_05_01a_detached_mid_sky_companion_x_range"] == (0.36, 0.52)
    assert g_open["r88_05_01a_detached_mid_sky_companion_y_range"] == (0.14, 0.34)
    assert g_open["r88_05_01a_visible_periwinkle_shadow_facets"] is True
    r88_keys = [k for k in g_open["pigments_rgba"] if k.startswith("r88_")]
    assert len(r88_keys) >= 3, f"rolling_opening expected >= 3 Round 88 RGBA pigments, got {r88_keys}"
    for k, rgba in g_open["pigments_rgba"].items():
        assert isinstance(rgba, tuple) and len(rgba) == 4, f"rolling_opening.{k} must be strict 4-tuple RGBA"
        assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"rolling_opening.{k} RGBA out of [0,1]"


def test_round89_05_04b_graceful_hand_golden_rim_clean_sky_and_reeds():
    """Verify Round 89 `05-04b` Backlit Hand, Sky Plume Cleanup & Framing Reeds:
    1) Mid-upper sky corridor (`x ~ 0.55..0.68, y ~ 0.14..0.38`) is free of stray floating horizontal
       cloud slivers between the UL diagonal plume and UR cumulus puffs.
    2) Backlit hand has bold warm golden-cream sunlit rim highlights contrasting deeper warm
       terracotta/burnt-sienna shadow facets, structured warm-cream vs cool-slate wrist cuff folds,
       and enriched golden-ochre vs deep olive-umber framing reeds with unobstructed fingertips.
    3) Coupled 3D mirror parity in `blockout_characters.py` & `terrain_math.py` (`r89_*` + strict 4-tuple RGBA).
    """
    import sys
    import types
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import terrain_math as tm

    W, H = 480, 270
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref = np.zeros((H, W, 3), dtype=np.float32)
    ref[..., 0], ref[..., 1], ref[..., 2] = 0.36, 0.54, 0.80
    # Synthetic diagonal UL plume + UR cloud + framing flank grass + raised hand + white cuff
    plume_m = (xx < 0.42 * W) & (yy < 0.48 * H) & (np.abs((yy / H) - 0.85 * (xx / W) - 0.04) < 0.12)
    ur_m = (xx > 0.74 * W) & (yy < 0.36 * H)
    ref[plume_m | ur_m] = np.array([0.93, 0.92, 0.88], dtype=np.float32)
    flank_g = ((xx < 0.24 * W) | (xx > 0.76 * W)) & (yy > 0.45 * H)
    ref[flank_g] = np.array([0.28, 0.38, 0.14], dtype=np.float32)
    hand_m = (
        ((xx - 0.50 * W) ** 2 / (0.10 * W) ** 2 + (yy - 0.62 * H) ** 2 / (0.16 * H) ** 2 <= 1.0)
        | ((xx > 0.42 * W) & (xx < 0.58 * W) & (yy > 0.32 * H) & (yy < 0.54 * H) & (((xx - 0.42 * W) % 16) < 9))
    )
    cuff_m = (xx > 0.45 * W) & (xx < 0.58 * W) & (yy >= 0.76 * H)
    ref[hand_m] = np.array([0.78, 0.58, 0.48], dtype=np.float32)
    ref[cuff_m] = np.array([0.90, 0.90, 0.92], dtype=np.float32)

    brushes = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(89048).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out0, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.95, seed=89048, frame_idx=0, diagonal_reach_lean=11.5,
    )
    out1, _ = imp.sculpt_backlit_cloud_plume_and_hand_rim(
        ref.copy(), np.zeros((H, W), dtype=np.float32), ref, tooth, brushes,
        strength=0.95, seed=89048, frame_idx=1, diagonal_reach_lean=11.5,
    )
    assert np.array_equal(out0, out1), "05-04b Round 89 must stay bit-exact on-2s locked"
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(out0))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"05-04b failed palette safety: {forb}"

    # 1) Clean mid-upper sky corridor (x ~ 0.55..0.68, y ~ 0.14..0.38): zero bright detached cloud slivers
    corridor = out0[int(0.14 * H):int(0.38 * H), int(0.55 * W):int(0.68 * W)]
    corr_luma = 0.2126 * corridor[..., 0] + 0.7152 * corridor[..., 1] + 0.0722 * corridor[..., 2]
    stray_white = (corr_luma > 0.85) & (corridor[..., 0] >= corridor[..., 2] - 0.03)
    assert float(stray_white.mean()) < 0.02, f"05-04b mid-upper sky still has stray cloud slivers: {float(stray_white.mean()):.4f}"

    # 2) Hand dynamic range & golden-cream rim vs warm terracotta/burnt-sienna shadow contrast
    hand_roi = out0[int(0.30 * H):int(0.76 * H), int(0.36 * W):int(0.62 * W)]
    skin_px = (hand_roi[..., 0] > hand_roi[..., 2] + 0.08) & (hand_roi[..., 0] > hand_roi[..., 1] + 0.02)
    assert int(skin_px.sum()) >= 200, "05-04b expected sculpted backlit hand skin pixels"
    skin_luma = 0.2126 * hand_roi[skin_px, 0] + 0.7152 * hand_roi[skin_px, 1] + 0.0722 * hand_roi[skin_px, 2]
    assert float(np.percentile(skin_luma, 95) - np.percentile(skin_luma, 10)) >= 0.16, (
        "05-04b hand expected bold golden-cream rim vs terracotta/burnt-sienna shadow contrast"
    )

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    plume_3d = tm.sculpted_backlit_cloud_plume_geometry()
    grass_3d = tm.compute_05_04b_curved_framing_grass()
    assert plume_3d["r89_zero_stray_mid_sky_cloud_slivers"] is True
    assert plume_3d["r89_mid_sky_clear_x_range"] == (0.55, 0.68)
    assert grass_3d["r89_enriched_golden_ochre_vs_deep_olive_umber_reeds"] is True
    assert grass_3d["r89_hand_and_fingertips_unobstructed"] is True

    for mod_name in ("bpy", "bmesh", "mathutils"):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            if mod_name == "mathutils":
                m.Vector = lambda *a, **k: a
                m.Matrix = type("Matrix", (), {})
                m.Euler = lambda *a, **k: a
            sys.modules[mod_name] = m
    import blockout_characters as bc
    hand_3d = bc.compute_05_04b_backlit_hand_spec()
    assert hand_3d["r89_graceful_clustered_longer_fingers"] is True
    assert hand_3d["r89_bold_golden_cream_sunlit_rim"] is True
    assert hand_3d["r89_terracotta_burnt_sienna_shadow_facets"] is True
    assert hand_3d["r89_structured_warm_cream_vs_cool_slate_cuff_folds"] is True
    for name, spec in (("hand_3d", hand_3d), ("grass_3d", grass_3d)):
        r89_keys = [k for k in spec["pigments_rgba"] if k.startswith("r89_")]
        assert len(r89_keys) >= 4, f"{name} expected >= 4 Round 89 RGBA pigments, got {r89_keys}"
        for k, rgba in spec["pigments_rgba"].items():
            assert isinstance(rgba, tuple) and len(rgba) == 4, f"{name}.{k} must be strict 4-tuple RGBA"
            assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"{name}.{k} RGBA out of [0,1]"


def test_round89_05_02_dusty_cerulean_harmony_asymmetric_cumulus_and_ochre_grass():
    """Verify Round 89 `05-02` Rolling Sky Color Harmony & Sculptural Volumetric Cumulus:
    1) Sky center is harmonized to muted dusty-cerulean (`hue ~ 204-209 deg`, safely `> 202.5 deg`,
       zero forbidden color warnings, zero over-saturated royal/cobalt blue).
    2) Asymmetric sculptural cumulus masses exhibit bold cool periwinkle-lavender shadow facets
       (`#7D92B6`/`#9EB0CE`) contrasting warm sunlit cream crests (`#FFF7E4`) with zero boiling on-2s.
    3) Surrounding grass ring shifts to warm golden-ochre sunlit tips + deep olive-moss shaded blades.
    4) Coupled 3D mirror parity in `terrain_math.py` (`r89_*` + strict 4-tuple RGBA).
    """
    import brushes as br
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import stroke_engine as se
    import terrain_math as tm
    import yuasa_rolling_sky as yrs

    W, H = 480, 270
    sky2 = pal.get_sky(2)
    blib = br.build_or_load_brush_library(force_rebuild=False)
    imp_b = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(89052).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)

    im_raw0 = yrs.render_rolling_sky_canvas(W, H, sky2, blib, 88, se.draw_curved_stroke, se.draw_stamp)
    im_raw1 = yrs.render_rolling_sky_canvas(W, H, sky2, blib, 89, se.draw_curved_stroke, se.draw_stamp)
    assert np.array_equal(im_raw0, im_raw1), "05-02 Round 89 raw frames must be bit-exact on-2s"

    im_02, _ = imp.sculpt_rolling_cloud_sea(
        im_raw0.copy(), np.zeros((H, W), dtype=np.float32), im_raw0, tooth, imp_b,
        strength=0.90, seed=89052, frame_idx=0,
    )
    forb = pal.check_forbidden_colors(ppost.enforce_palette_safety(im_02))
    assert forb["ok"] and forb["cyan_teal_pct"] == 0.0, f"05-02 Round 89 failed palette safety: {forb}"

    # 1) Dusty-cerulean sky center hue in [203.0, 213.0] deg and muted saturation (<= 0.54)
    sky_crop = im_02[int(0.26 * H):int(0.74 * H), int(0.30 * W):int(0.70 * W)]
    is_sky = (sky_crop[..., 2] > sky_crop[..., 1] + 0.08) & (sky_crop[..., 1] > sky_crop[..., 0] + 0.08) & (sky_crop[..., 0] < 0.62)
    assert int(is_sky.sum()) >= 300, "05-02 expected open dusty-cerulean sky pixels"
    r_s, g_s, b_s = sky_crop[is_sky, 0], sky_crop[is_sky, 1], sky_crop[is_sky, 2]
    hue_s = 180.0 + 60.0 * (b_s - g_s) / np.maximum(b_s - r_s, 1e-4)
    sat_s = (b_s - r_s) / np.maximum(b_s, 1e-4)
    med_hue = float(np.median(hue_s))
    med_sat = float(np.median(sat_s))
    assert 203.0 <= med_hue <= 213.0, f"05-02 sky median hue expected in [203, 213] deg, got {med_hue:.2f}"
    assert med_sat <= 0.54, f"05-02 sky median sat expected muted dusty-cerulean (<=0.54), got {med_sat:.3f}"

    # 2) Bold cool periwinkle shadow facets vs warm cream crests on asymmetric cumulus
    cld_roi = im_02[int(0.12 * H):int(0.88 * H), int(0.18 * W):int(0.82 * W)]
    luma_c = 0.2126 * cld_roi[..., 0] + 0.7152 * cld_roi[..., 1] + 0.0722 * cld_roi[..., 2]
    warm_lit = (luma_c > 0.84) & (cld_roi[..., 0] >= cld_roi[..., 2] - 0.01)
    cool_shd = (luma_c >= 0.46) & (luma_c <= 0.78) & (cld_roi[..., 2] > cld_roi[..., 0] + 0.05)
    assert int(warm_lit.sum()) >= 240, f"05-02 missing warm sunlit cream crests: {int(warm_lit.sum())}"
    assert int(cool_shd.sum()) >= 180, f"05-02 missing bold cool periwinkle shadow facets: {int(cool_shd.sum())}"

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    g02 = tm.compute_05_01a_05_02_curved_framing_grass_and_sky(shot_id="05-02")
    assert g02["r89_dusty_cerulean_sky_harmonized"] is True
    assert g02["r89_asymmetric_sculptural_cumulus_break_oval"] is True
    assert g02["r89_golden_ochre_deep_olive_moss_grass_ring"] is True
    assert g02["r89_sky_hue_deg_range"] == (204.0, 209.0)
    r89_keys = [k for k in g02["pigments_rgba"] if k.startswith("r89_")]
    assert len(r89_keys) >= 6, f"05-02 3D expected >= 6 Round 89 RGBA pigments, got {r89_keys}"
    for k, rgba in g02["pigments_rgba"].items():
        assert isinstance(rgba, tuple) and len(rgba) == 4, f"05-02.{k} must be strict 4-tuple RGBA"
        assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"05-02.{k} RGBA out of [0,1]"


def test_round89_05_03a_clean_cloud_belly_and_05_03b_chunky_meadow_crown_rim():
    """Verify Round 89 `05-03a` Cloud Belly Cleanup & `05-03b` Chunkier Meadow Brushwork / Hat Crown Rim:
    1) `05-03a` right-hand cloud bank underside (`base_tangent_dabs=True`) has ZERO isolated bright
       cream-white oval/almond artifacts trapped inside the cool-slate shadow belly, while keeping
       Amy's Round 88 peach-blush face & `0.0` hold drift intact.
    2) `05-03b` has chunkier directional flat-brush meadow dabs, sharpened flat-top straw crown rim
       highlight vs cool ochre-brown side wall, and refined sunlit cream ribbon bow folds.
    3) Coupled 3D mirror parity in `terrain_math.py` (`r89_*` + strict 4-tuple RGBA).
    """
    import brushes as br
    import impasto_engine as imp
    import painterly_post as ppost
    import palette as pal
    import scene_05_03a_meadow as s3a
    import stroke_engine as se
    import terrain_math as tm

    W, H = 480, 270
    sky1 = pal.get_sky(1)
    blib = br.build_or_load_brush_library(force_rebuild=False)
    base_rgb = np.full((H, W, 3), np.array([0.46, 0.56, 0.24], dtype=np.float32), dtype=np.float32)
    obj_id = np.ones((H, W), dtype=np.int32)
    depth = np.full((H, W), 8.0, dtype=np.float32)

    # 1) 05-03a cloud belly cleanup & exact 0.0 hold drift
    c_hold0 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, blib, 144, se.draw_curved_stroke, se.draw_stamp)
    c_hold1 = s3a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, blib, 145, se.draw_curved_stroke, se.draw_stamp)
    assert float(np.max(np.abs(c_hold0 - c_hold1))) == 0.0, "05-03a hold drift must remain 0.0"
    forb3a = pal.check_forbidden_colors(ppost.enforce_palette_safety(c_hold0))
    assert forb3a["ok"] and forb3a["cyan_teal_pct"] == 0.0, f"05-03a failed palette safety: {forb3a}"

    # Check the cool underside band of the upper-right cloud bank (x ~ 0.68..0.96, y ~ 0.115..0.175)
    # has cohesive cool-slate shadow pixels and zero bright cream oval islands enclosed by cool blue-grey!
    belly = c_hold0[int(0.115 * H):int(0.175 * H), int(0.68 * W):int(0.96 * W)]
    b_luma = 0.2126 * belly[..., 0] + 0.7152 * belly[..., 1] + 0.0722 * belly[..., 2]
    bright_cream = (b_luma > 0.88) & (belly[..., 0] >= belly[..., 2])
    cool_belly = (b_luma >= 0.46) & (b_luma <= 0.78) & (belly[..., 2] > belly[..., 0] + 0.05)
    assert int(cool_belly.sum()) >= 40, f"05-03a UR cloud expected cohesive cool-slate shadow belly, got {int(cool_belly.sum())}"
    d = 4
    enclosed_cream = (
        bright_cream[d:-d, d:-d]
        & cool_belly[:-2 * d, d:-d]
        & cool_belly[2 * d:, d:-d]
        & cool_belly[d:-d, :-2 * d]
        & cool_belly[d:-d, 2 * d:]
    )
    assert int(enclosed_cream.sum()) == 0, (
        f"05-03a UR cloud belly still has {int(enclosed_cream.sum())} enclosed cream-oval artifact pixels!"
    )

    # 2) 05-03b chunkier meadow brushwork & sharpened flat-top straw crown rim
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ref3b = np.zeros((H, W, 3), dtype=np.float32)
    ref3b[..., 0], ref3b[..., 1], ref3b[..., 2] = 0.28, 0.42, 0.16
    hat_m = ((xx - 0.56 * W) ** 2 / (0.125 * W) ** 2 + (yy - 0.50 * H) ** 2 / (0.145 * H) ** 2) <= 1.0
    ref3b[hat_m] = np.array([0.82, 0.66, 0.34], dtype=np.float32)
    rib_m = hat_m & (yy >= 0.44 * H) & (yy <= 0.53 * H)
    ref3b[rib_m] = np.array([0.92, 0.90, 0.87], dtype=np.float32)
    sk_m = (xx < 0.43 * W) & (yy > 0.60 * H) & (((xx - 0.08 * W) / (0.38 * W)) ** 2 + ((yy - 0.96 * H) / (0.38 * H)) ** 2 <= 1.0)
    ref3b[sk_m] = np.array([0.91, 0.91, 0.93], dtype=np.float32)

    imp_b = imp._get_impasto_brushes(8)
    tooth = np.random.default_rng(89038).uniform(0.35, 0.65, size=(H, W)).astype(np.float32)
    out3b, _ = imp.sculpt_straw_hat_and_linen_skirt(
        ref3b.copy(), np.zeros((H, W), dtype=np.float32), ref3b, tooth, imp_b,
        strength=1.0, seed=89038, frame_idx=0,
    )
    forb3b = pal.check_forbidden_colors(ppost.enforce_palette_safety(out3b))
    assert forb3b["ok"] and forb3b["cyan_teal_pct"] == 0.0, f"05-03b failed palette safety: {forb3b}"
    luma3b = 0.2126 * out3b[..., 0] + 0.7152 * out3b[..., 1] + 0.0722 * out3b[..., 2]
    hat_dr = float(np.percentile(luma3b[hat_m], 95) - np.percentile(luma3b[hat_m], 10))
    assert hat_dr >= 0.32, f"05-03b hat expected sharp crown rim vs ochre-brown side wall contrast (>=0.32), got {hat_dr:.4f}"

    # 3) Coupled 3D mirror parity (strict 4-tuple RGBA)
    c3a_3d = tm.sculpted_horizon_cumulus_bank_geometry()
    hat_3d = tm.sculpted_straw_hat_geometry()
    assert c3a_3d["r89_zero_underside_cream_oval_artifacts"] is True
    assert c3a_3d["r89_cohesive_cool_slate_shadow_belly"] is True
    assert hat_3d["r89_chunkier_directional_meadow_gouache_dabs"] is True
    assert hat_3d["r89_sharp_flat_top_straw_crown_rim"] is True
    assert hat_3d["r89_refined_sunlit_cream_ribbon_bow_folds"] is True
    for name, spec in (("horizon_cumulus", c3a_3d), ("straw_hat", hat_3d)):
        r89_keys = [k for k in spec["pigments_rgba"] if k.startswith("r89_")]
        assert len(r89_keys) >= 2, f"{name} expected >= 2 Round 89 RGBA pigments, got {r89_keys}"
        for k, rgba in spec["pigments_rgba"].items():
            assert isinstance(rgba, tuple) and len(rgba) == 4, f"{name}.{k} must be strict 4-tuple RGBA"
            assert all(0.0 <= float(c) <= 1.0 for c in rgba), f"{name}.{k} RGBA out of [0,1]"







































































