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
