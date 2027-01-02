"""Unified Bold Painterly Upgrade (Track 1 + Track 3) 24fps Before-vs-After Verification Harness.

Compares TRUE `main` baseline (rendered from an isolated `main` worktree) against the Unified Bold 1+3
branch (bold camera/FOV/parallax/lighting/brushwork + Track 1 tactile gouache + bold Track 3 painterly_post)
across 4 dynamic 24fps sequences:
  1. 05-01a + 05-01b Opening Sky-to-Meadow Skim (66 frames @ 24fps, 33 unique drawings)
  2. 05-02 Rolling Sky + Backlit Curved Grass (44 frames @ 24fps, 22 unique drawings)
  3. Upward Backlit Grass (Sky 1) + White-Night Cobalt Ink Drops (Sky 5) (48 frames @ 24fps, 24 unique drawings)
  4. Real Footage Post-Compositor Showcase (48 frames @ 24fps from best/chorus1_meadow_selfiter_1280x720_24fps.mp4)

Exports under comparisons/unified_bold/:
  - Full 24fps H.264 MP4s (yuv420p, +faststart) via PyAV
  - Inline-playable 960px animated WebP & GIF previews
  - 4-keyframe side-by-side PNG filmstrips
  - unified_audit.json (100% frame forbidden-color audit, quantitative deltas, temporal stability)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.environ.get("PAINTERLY_ROOT") or str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, "painter_stage"))
sys.path.insert(0, os.path.join(ROOT, "blender_stage"))

import palette as pal
import brushes as br
import stroke_engine as se
import yuasa_opening as yo
import yuasa_rolling_sky as yrs
import upward_grass_and_props as ugp
import scene_05_03a_meadow as s03a
import impasto_engine as imp_eng
import painterly_post as ppost

OUT_DIR = os.path.join(ROOT, "comparisons", "unified_bold")

_WORKER_BRUSHES = None


def _get_worker_brushes():
    global _WORKER_BRUSHES
    if _WORKER_BRUSHES is None:
        _WORKER_BRUSHES = br.build_or_load_brush_library(force_rebuild=False)
    return _WORKER_BRUSHES


def _finish_frame(canvas, params, frame_idx, b_state, apply_post=True, sky_id=None, impasto_strength=0.0, shot_id=None, preserve_native_clouds=False):
    H, W, _ = canvas.shape
    img_u8, audit = se._finish_and_save_canvas(canvas.copy(), H, W, b_state, params, False, frame_idx, out_png=None)
    post_info = None
    if apply_post:
        preset_name = "white_night" if sky_id in (4, 5) else "daylight_meadow"
        cfg = ppost.get_preset(preset_name)
        overrides = {"paper_hold_cadence": 2}
        if sky_id in (1, 2, 3, 4, 5):
            overrides["sky_id"] = int(sky_id)
        if impasto_strength > 1e-4:
            overrides["impasto_strength"] = float(impasto_strength)
            overrides["impasto_brush_scale"] = 0.95
            overrides["impasto_ridge_strength"] = 0.56
            overrides["impasto_temp_split"] = 0.50
        if overrides:
            cfg = ppost.PainterlyPostParams(**{**cfg.to_dict(), **overrides})
        if shot_id:
            import compositor as comp_mod
            s_info = {"shot_id": str(shot_id)}
            if str(shot_id) == "05-01b":
                s_info["local_f24"] = max(0, int(frame_idx) - 22)
                s_info["shot_len_24"] = 44
            elif str(shot_id) == "05-02":
                s_info["local_f24"] = max(0, int(frame_idx) - 88)
                s_info["shot_len_24"] = 44
            elif str(shot_id) == "05-04a":
                s_info["local_f24"] = max(0, int(frame_idx) - 178)
                s_info["shot_len_24"] = 98
            cfg = comp_mod.compute_cut_aware_post_cfg(cfg, s_info, is_cut_start=False)
        if preserve_native_clouds:
            cfg = ppost.PainterlyPostParams(**{**cfg.to_dict(), "impasto_horizon_cumulus_sculpt": 0.0})
        img_u8, post_info = ppost.apply_painterly_post(img_u8, params=cfg, frame_idx=frame_idx, sky_id=sky_id)
        audit = post_info["palette_audit"]
    return img_u8, audit, post_info


def _render_sky1_upward_grass_bold(W, H, brush_lib, params, draw_idx, b_state):
    """Bold Sky 1 sunlit sky with upper-left sun glow, drifting sculpted cumulus, backlit grass, and airborne seeds."""
    sky1 = pal.get_sky(1)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    s = float(H) / 720.0
    u = float(draw_idx) / 11.0

    # Rich summer zenith-to-warm-horizon gradient + upper-left sunlit glow
    yt = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xt = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    c_zen = np.array([0.415, 0.598, 0.818], dtype=np.float32)
    c_hor = np.array([0.848, 0.882, 0.892], dtype=np.float32)
    c_sun = np.array([0.950, 0.925, 0.822], dtype=np.float32)
    sky_bg = c_zen[None, None, :] * (1.0 - yt[..., None]) + c_hor[None, None, :] * yt[..., None]
    sun_w = (0.34 * np.exp(-(((xt + 0.62) * 0.85) ** 2 + ((yt - 0.16) * 1.15) ** 2) / 0.48))[..., None].astype(np.float32)
    canvas[:] = sky_bg * (1.0 - sun_w) + c_sun[None, None, :] * sun_w

    flat_b = brush_lib["flat"]
    flat_v = brush_lib.get("flat_val")
    cloud_b = brush_lib.get("cloud", flat_b)
    cloud_v = brush_lib.get("cloud_val", flat_v)
    sweep_b = brush_lib["sweep"]
    b_pos_px = (params["breath_pos_frac"] * H) if params["enable_breathing"] else 0.0

    with se.paint_physics_context(params=params, paper_state=b_state):
        # Cohesive, overlapping full-sky diagonal gouache wash (matching 05-01a's seamless sky technique:
        # subtle value/temperature modulation around the local sky gradient + sun glow, wide overlapping sweeps)
        rng_s = np.random.default_rng(71001)
        drift_x = draw_idx * 3.6 * (W / 1280.0)
        for i in range(56):
            span_x = float(rng_s.uniform(0.36, 0.68)) * W
            xc = ((float(rng_s.uniform(-0.20, 1.35)) * W + drift_x + 0.25 * W) % (1.55 * W)) - 0.25 * W
            yc = float(rng_s.uniform(-0.02, 0.88)) * H
            diag_dy = float(rng_s.uniform(-0.11, -0.055)) * span_x
            tone_s = float(rng_s.uniform(-1.0, 1.0))
            nx_m = float(np.clip((xc / float(W)) * 2.0 - 1.0, -1.0, 1.0))
            ny_m = float(np.clip(yc / float(H), 0.0, 1.0))
            local_bg = c_zen * (1.0 - ny_m) + c_hor * ny_m
            local_sw = float(0.34 * math.exp(-(((nx_m + 0.62) * 0.85) ** 2 + ((ny_m - 0.16) * 1.15) ** 2) / 0.48))
            local_sky = (local_bg * (1.0 - local_sw) + c_sun * local_sw).astype(np.float32)
            col = pal.apply_painterly_temp_shift(
                local_sky, 0.068 * tone_s, temp_strength=0.35, min_val=0.08, max_val=0.95,
            )
            hw_s = float(rng_s.uniform(0.042, 0.086)) * H
            sag_s = float(rng_s.uniform(-10.0, 10.0)) * s
            alpha_s = float(rng_s.uniform(0.22, 0.28))
            bi = i % len(flat_b)
            se.draw_curved_stroke(
                canvas, xc - 0.5 * span_x, yc - 0.5 * diag_dy, xc + 0.5 * span_x, yc + 0.5 * diag_dy,
                sag_s, hw_s, flat_b[bi], col, None, alpha_s,
                val_mod_tex=(flat_v[bi] if flat_v is not None else None),
                val_strength=0.055, capillary_rim=0.0,
            )

        # Round 16: Superellipse (p=2.7) rounded-blocky warm-cream gouache cumulus puffs + flat periwinkle-slate undersides!
        clouds = [
            (0.26 + 0.07 * u, 0.24, 155.0 * s, 64.0 * s, 0.0),
            (0.73 + 0.08 * u, 0.20, 185.0 * s, 72.0 * s, 1.37),
        ]
        for (cxf, cyf, rx_c, ry_c, ph_c) in clouds:
            ugp.draw_rounded_blocky_cumulus_puff(
                canvas, cxf * W, cyf * H, rx_c, ry_c, phase=ph_c, strength=0.96,
            )

        # Round 16: Graceful multi-segment curved tapering organic gouache framing grass blades
        # (warm golden-ochre sunlit rims + deep olive-moss undersides, on-2s locked on terrain_math.terrain_height!)
        ugp.draw_organic_curved_framing_grass(
            canvas, W, H, sky1, brush_lib,
            frame_idx=(12 + draw_idx) * 2, shot="F5",
            shallow_rim=False, b_state=b_state,
            sample_bilinear_fn=se._sample_bilinear,
        )

        # Airborne sunlit dandelion seeds & warm petals drifting upward across the summer breeze!
        rng_p = np.random.default_rng(71903)
        c_p0 = np.array([0.948, 0.928, 0.835], dtype=np.float32)
        c_p1 = np.array([0.930, 0.832, 0.430], dtype=np.float32)
        for pi in range(18):
            x_p = ((float(rng_p.uniform(0.05, 0.95)) + 0.12 * u + 0.03 * math.sin(u * 4.0 + pi)) % 1.0) * W
            y_p = (float(rng_p.uniform(0.14, 0.84)) - 0.16 * u) * H
            if y_p < 12 * s:
                y_p += 0.72 * H
            ang_p = math.radians(-24.0 + float(rng_p.uniform(-18.0, 18.0)))
            lp = float(rng_p.uniform(11.0, 24.0)) * s
            se.draw_curved_stroke(
                canvas, x_p - 0.5 * lp * math.cos(ang_p), y_p - 0.5 * lp * math.sin(ang_p),
                x_p + 0.5 * lp * math.cos(ang_p), y_p + 0.5 * lp * math.sin(ang_p),
                2.5 * s, float(rng_p.uniform(2.2, 4.2)) * s, sweep_b[pi % len(sweep_b)],
                c_p0 if (pi % 3 != 0) else c_p1, c_p0, 0.90, capillary_rim=0.0,
            )
    return _finish_frame(canvas, params, frame_idx=12 + draw_idx, b_state=b_state, apply_post=True, sky_id=1)


def _render_sky5_night_ink_bold(W, H, brush_lib, params, draw_idx, b_state):
    """Bold Sky 5 White-Night DeepestBlue with moonlit atmospheric glow, nocturnal clouds, rim grass & multi-depth cobalt ink drops."""
    sky5 = pal.get_sky(5)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    s = float(H) / 720.0
    t = float(draw_idx) / 11.0

    # Rich velvet-indigo sky with luminous moonlit silver-blue upper-center atmospheric glow!
    yt = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xt = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    sky_bg = sky5["zenith"][None, None, :] * (1.0 - yt[..., None]) + sky5["horizon"][None, None, :] * yt[..., None]
    moon_r2 = ((xt - 0.04) * 0.95) ** 2 + ((yt - 0.34) * 1.15) ** 2
    moon_glow = (0.34 * np.exp(-moon_r2 / 0.42))[..., None].astype(np.float32)
    c_moon_atm = np.array([0.34, 0.50, 0.82], dtype=np.float32)
    canvas[:] = sky_bg * (1.0 - moon_glow) + c_moon_atm[None, None, :] * moon_glow

    broad_b = brush_lib.get("broad_drag", brush_lib["flat"])
    broad_v = brush_lib.get("broad_drag_val", brush_lib.get("flat_val"))
    sweep_b = brush_lib["sweep"]
    ink_a, ink_e, ink_v = brush_lib["ink_alpha"], brush_lib["ink_edge"], brush_lib["ink_var"]
    is_a, is_e, is_v = brush_lib["ink_streak_alpha"], brush_lib["ink_streak_edge"], brush_lib["ink_streak_var"]
    b_pos_px = (params["breath_pos_frac"] * H) if params["enable_breathing"] else 0.0

    # Multi-depth rising matte cobalt watercolor ink drops (far subtle + midground + hero foreground!)
    drops = [
        # (xf, yf, rad, rise, sway, ph, bi, alpha)
        (0.18, 0.72, 16.0, 0.18,  0.020, 0.40, 2, 0.62),
        (0.29, 0.46, 20.0, 0.20, -0.024, 1.10, 4, 0.68),
        (0.54, 0.38, 17.0, 0.17,  0.018, 2.20, 6, 0.64),
        (0.79, 0.44, 18.0, 0.19, -0.022, 3.80, 1, 0.66),
        (0.24, 0.58, 34.0, 0.25,  0.038, 0.15, 0, 0.92),
        (0.37, 0.68, 46.0, 0.31, -0.032, 0.72, 1, 0.94),
        (0.49, 0.52, 30.0, 0.26,  0.044, 1.30, 2, 0.92),
        (0.62, 0.70, 52.0, 0.34, -0.036, 2.05, 3, 0.95),
        (0.74, 0.56, 36.0, 0.27,  0.028, 2.80, 4, 0.92),
        (0.84, 0.64, 26.0, 0.22, -0.042, 3.40, 5, 0.88),
        (0.43, 0.36, 24.0, 0.20,  0.024, 4.10, 6, 0.86),
        (0.68, 0.38, 32.0, 0.24, -0.028, 4.90, 7, 0.90),
    ]
    streaks = [
        (0.28, 0.62, 58.0, 24.0, 0.28, -0.45, 0),
        (0.47, 0.66, 72.0, 30.0, 0.32, -0.32, 1),
        (0.66, 0.58, 64.0, 26.0, 0.29, -0.50, 2),
        (0.80, 0.52, 52.0, 22.0, 0.25, -0.38, 0),
    ]

    with se.paint_physics_context(params=params, paper_state=b_state):
        # Soft, wide, feathered multi-stroke nocturnal atmospheric veils catching the moonlight
        # (layered low-opacity broad_drag + tapered sweep ribbons close to local night-sky luminance)
        rng_nc = np.random.default_rng(75201)
        c_veil_hi = np.array([0.23, 0.37, 0.67], dtype=np.float32)
        veil_bands = [
            (0.22, 0.16, 0.56),
            (0.68, 0.23, 0.64),
            (0.38, 0.34, 0.68),
            (0.80, 0.44, 0.58),
            (0.18, 0.50, 0.60),
        ]
        for vi, (x_base, y_base, span_f) in enumerate(veil_bands):
            xc_band = ((x_base + 0.055 * t + 0.15) % 1.30 - 0.15) * W
            yc_band = y_base * H
            nx_v = float(np.clip((xc_band / float(W)) * 2.0 - 1.0, -1.0, 1.0))
            ny_v = float(np.clip(yc_band / float(H), 0.0, 1.0))
            local_n_bg = sky5["zenith"] * (1.0 - ny_v) + sky5["horizon"] * ny_v
            local_mg = float(0.34 * math.exp(-(((nx_v - 0.04) * 0.95) ** 2 + ((ny_v - 0.34) * 1.15) ** 2) / 0.42))
            local_n = (local_n_bg * (1.0 - local_mg) + c_moon_atm * local_mg).astype(np.float32)
            # 3 staggered wide feathered wisps + 2 tapered sweep highlights per veil band
            for wi in range(5):
                is_taper = wi >= 3
                ox = float(rng_nc.uniform(-0.14, 0.14)) * W
                oy = float(rng_nc.uniform(-0.028, 0.028)) * H
                half_l = 0.5 * span_f * float(rng_nc.uniform(0.75, 1.15)) * W
                tilt_y = float(rng_nc.uniform(-22.0, -8.0)) * s
                sag_v = float(rng_nc.uniform(-12.0, 14.0)) * s
                blend_k = 0.24 if not is_taper else 0.32
                col_v = (local_n * (1.0 - blend_k) + c_veil_hi * blend_k).astype(np.float32)
                if is_taper:
                    b_tex = sweep_b[(vi * 3 + wi) % len(sweep_b)]
                    v_tex = None
                    hw_v = float(rng_nc.uniform(14.0, 24.0)) * s
                    alp_v = float(rng_nc.uniform(0.12, 0.16))
                else:
                    bi_b = (vi * 2 + wi) % len(broad_b)
                    b_tex = broad_b[bi_b]
                    v_tex = broad_v[bi_b] if broad_v is not None else None
                    hw_v = float(rng_nc.uniform(22.0, 38.0)) * s
                    alp_v = float(rng_nc.uniform(0.11, 0.15))
                se.draw_curved_stroke(
                    canvas, xc_band + ox - half_l, yc_band + oy - 0.5 * tilt_y,
                    xc_band + ox + half_l, yc_band + oy + 0.5 * tilt_y,
                    sag_v, hw_v, b_tex, col_v, None, alp_v,
                    val_mod_tex=v_tex, val_strength=0.035, capillary_rim=0.0,
                )

        # Round 16: Graceful curved tapering Prussian-indigo organic gouache framing grass blades
        # with subtle pale-blue/periwinkle moonlight rim glints (matching 05-05a KF #08, on-2s locked!)
        ugp.draw_organic_curved_framing_grass(
            canvas, W, H, sky5, brush_lib,
            frame_idx=(24 + draw_idx) * 2, shot="F5",
            shallow_rim=True, b_state=b_state,
            sample_bilinear_fn=se._sample_bilinear,
        )

        # Round 16: Soft glowing pale-blue/periwinkle bokeh dabs + delicate curved luminous pollen drifts
        # + crisp floating cream-white curved petals (matching 05-06a, strictly 0 forbidden colors, on-2s locked!)
        ugp.draw_white_night_bokeh_pollen_and_petals(
            canvas, W, H, brush_lib,
            frame_idx=(24 + draw_idx) * 2,
            draw_curved_stroke_fn=se.draw_curved_stroke,
            strength=0.95,
        )
    return _finish_frame(canvas, params, frame_idx=24 + draw_idx, b_state=b_state, apply_post=True, sky_id=5)


def _render_after_job(job):
    seq_id, draw_slot, shot_id, f24_idx, content_f12, W, H = job
    brush_lib = _get_worker_brushes()
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    b_state = (content_f12 % 3) if params["enable_breathing"] else 0

    if shot_id in ("05-01a", "05-01b"):
        with se.paint_physics_context(params=params, paper_state=b_state):
            ca = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, shot_id, f24_idx, se.draw_curved_stroke, se.draw_stamp)
        img_a, aud_a, pinfo = _finish_frame(
            ca, params, frame_idx=f24_idx, b_state=b_state,
            apply_post=True, sky_id=1, impasto_strength=0.42, shot_id=shot_id,
            preserve_native_clouds=(shot_id in ("05-01a", "05-01b")),
        )
    elif shot_id == "05-02":
        with se.paint_physics_context(params=params, paper_state=b_state):
            ca = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, f24_idx, se.draw_curved_stroke, se._sample_bilinear)
        img_a, aud_a, pinfo = _finish_frame(
            ca, params, frame_idx=f24_idx, b_state=b_state,
            apply_post=True, sky_id=1, impasto_strength=0.46, shot_id="05-02",
        )
    elif shot_id == "sky1_grass":
        img_a, aud_a, pinfo = _render_sky1_upward_grass_bold(W, H, brush_lib, params, draw_slot, b_state)
    elif shot_id == "sky5_ink":
        img_a, aud_a, pinfo = _render_sky5_night_ink_bold(W, H, brush_lib, params, draw_slot - 12, b_state)
    else:
        raise ValueError(f"Unknown shot_id: {shot_id}")
    return (seq_id, draw_slot, shot_id, f24_idx, content_f12, img_a, aud_a, pinfo)


def _render_main_baseline_frames(main_dir: str, out_cache_dir: str, W: int, H: int, workers: int, only_seq3: bool = False, only_seq2: bool = False, only_seq1: bool = False, only_seq1_and_seq3: bool = False, only_seq1_and_seq2: bool = False):
    """Render TRUE unmodified `main` baseline frames in an isolated subprocess."""
    helper_code = f"""
import os, sys, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

MAIN_DIR = {main_dir!r}
OUT_DIR = {out_cache_dir!r}
os.environ["PAINTERLY_ROOT"] = MAIN_DIR
sys.path.insert(0, os.path.join(MAIN_DIR, "painter_stage"))
sys.path.insert(0, os.path.join(MAIN_DIR, "blender_stage"))

import palette as pal
import brushes as br
import stroke_engine as se
import yuasa_opening as yo
import yuasa_rolling_sky as yrs
import upward_grass_and_props as ugp

_BR = None
def _get_br():
    global _BR
    if _BR is None:
        br.ROOT = MAIN_DIR
        br.BRUSH_CACHE = os.path.join(MAIN_DIR, "painter_stage", "brushes_cache")
        _BR = br.build_or_load_brush_library(force_rebuild=False)
    return _BR

def _job(item):
    seq_id, draw_slot, shot_id, f24_idx, content_f12, W, H = item
    brush_lib = _get_br()
    sky1 = pal.get_sky(1)
    params = dict(se.DEFAULT_PARAMS)
    b_state = (content_f12 % 3) if params["enable_breathing"] else 0
    if shot_id in ("05-01a", "05-01b"):
        c = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, shot_id, f24_idx, se.draw_curved_stroke, se.draw_stamp)
        img, _ = se._finish_and_save_canvas(c.copy(), H, W, b_state, params, False, content_f12, out_png=None)
    elif shot_id == "05-02":
        c = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, f24_idx, se.draw_curved_stroke, se._sample_bilinear)
        img, _ = se._finish_and_save_canvas(c.copy(), H, W, b_state, params, False, content_f12, out_png=None)
    elif shot_id == "sky1_grass":
        canvas = np.zeros((H, W, 3), dtype=np.float32)
        yt = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
        canvas[:] = sky1["zenith"][None, None, :] * (1.0 - yt) + sky1["horizon"][None, None, :] * yt
        b_pos_px = (params["breath_pos_frac"] * H) if params["enable_breathing"] else 0.0
        ugp.draw_upward_framing_grass(canvas, W, H, sky1, brush_lib, frame_idx=12 + draw_slot, shot="F5",
                                      b_state=b_state, b_pos_px=b_pos_px, sample_bilinear_fn=se._sample_bilinear, shallow_rim=False)
        img, _ = se._finish_and_save_canvas(canvas.copy(), H, W, b_state, params, False, 12 + draw_slot, out_png=None)
    elif shot_id == "sky5_ink":
        sky5 = pal.get_sky(5)
        canvas = np.zeros((H, W, 3), dtype=np.float32)
        yt = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
        canvas[:] = sky5["zenith"][None, None, :] * (1.0 - yt) + sky5["horizon"][None, None, :] * yt
        b_pos_px = (params["breath_pos_frac"] * H) if params["enable_breathing"] else 0.0
        di = draw_slot - 12
        t = float(di) / 11.0
        s = H / 720.0
        ugp.draw_upward_framing_grass(canvas, W, H, sky5, brush_lib, frame_idx=24 + di, shot="F5",
                                      b_state=b_state, b_pos_px=b_pos_px, sample_bilinear_fn=se._sample_bilinear, shallow_rim=True)
        ink_a, ink_e, ink_v = brush_lib["ink_alpha"], brush_lib["ink_edge"], brush_lib["ink_var"]
        drops = [
            (0.24, 0.56, 30.0, 0.22,  0.035, 0.15, 0), (0.36, 0.64, 40.0, 0.28, -0.028, 0.72, 1),
            (0.49, 0.50, 26.0, 0.24,  0.042, 1.30, 2), (0.61, 0.66, 44.0, 0.30, -0.032, 2.05, 3),
            (0.73, 0.54, 32.0, 0.25,  0.025, 2.80, 4), (0.82, 0.62, 22.0, 0.20, -0.040, 3.40, 5),
            (0.43, 0.36, 20.0, 0.18,  0.022, 4.10, 6), (0.68, 0.38, 28.0, 0.22, -0.026, 4.90, 7),
            (0.30, 0.40, 18.0, 0.19,  0.030, 5.50, 0),
        ]
        for i, (xf, yf, rad, rise, sway, ph, bi) in enumerate(drops):
            cx = (xf + sway * math.sin(t * math.pi * 1.4 + ph)) * W
            cy = (yf - rise * t) * H
            ang = ph + 0.35 * t * (1.0 if i % 2 == 0 else -1.0)
            se.draw_stamp(canvas, cx, cy, rad * s, rad * 0.86 * s, ang, ink_a[bi % len(ink_a)], pal.INK_NIGHT_CORE,
                          edge_tex=ink_e[bi % len(ink_e)], col_edge=pal.INK_NIGHT_RIM, alpha_scale=0.92,
                          val_tex=ink_v[bi % len(ink_v)], val_strength=0.14)
        img, _ = se._finish_and_save_canvas(canvas.copy(), H, W, b_state, params, False, 24 + di, out_png=None)
    os.makedirs(OUT_DIR, exist_ok=True)
    Image.fromarray(img).save(os.path.join(OUT_DIR, f"{{seq_id}}_{{draw_slot:03d}}.png"))
    return (seq_id, draw_slot)

jobs = []
if {only_seq1!r}:
    for slot in range(11):
        jobs.append(("seq1", slot, "05-01a", slot * 2, slot, {W}, {H}))
    for slot in range(22):
        jobs.append(("seq1", 11 + slot, "05-01b", 22 + slot * 2, 11 + slot, {W}, {H}))
elif {only_seq1_and_seq3!r}:
    for slot in range(11):
        jobs.append(("seq1", slot, "05-01a", slot * 2, slot, {W}, {H}))
    for slot in range(22):
        jobs.append(("seq1", 11 + slot, "05-01b", 22 + slot * 2, 11 + slot, {W}, {H}))
    for slot in range(12):
        jobs.append(("seq3", slot, "sky1_grass", slot * 2, 12 + slot, {W}, {H}))
    for slot in range(12):
        jobs.append(("seq3", 12 + slot, "sky5_ink", 24 + slot * 2, 24 + slot, {W}, {H}))
elif {only_seq1_and_seq2!r}:
    for slot in range(11):
        jobs.append(("seq1", slot, "05-01a", slot * 2, slot, {W}, {H}))
    for slot in range(22):
        jobs.append(("seq1", 11 + slot, "05-01b", 22 + slot * 2, 11 + slot, {W}, {H}))
    for slot in range(22):
        jobs.append(("seq2", slot, "05-02", 88 + slot * 2, 44 + slot, {W}, {H}))
elif {only_seq2!r}:
    for slot in range(22):
        jobs.append(("seq2", slot, "05-02", 88 + slot * 2, 44 + slot, {W}, {H}))
else:
    if not {only_seq3!r}:
        for slot in range(11):
            jobs.append(("seq1", slot, "05-01a", slot * 2, slot, {W}, {H}))
        for slot in range(22):
            jobs.append(("seq1", 11 + slot, "05-01b", 22 + slot * 2, 11 + slot, {W}, {H}))
        for slot in range(22):
            jobs.append(("seq2", slot, "05-02", 88 + slot * 2, 44 + slot, {W}, {H}))
    for slot in range(12):
        jobs.append(("seq3", slot, "sky1_grass", slot * 2, 12 + slot, {W}, {H}))
    for slot in range(12):
        jobs.append(("seq3", 12 + slot, "sky5_ink", 24 + slot * 2, 24 + slot, {W}, {H}))

_get_br()
with ProcessPoolExecutor(max_workers={workers}) as ex:
    list(ex.map(_job, jobs))
print("Rendered", len(jobs), "true main baseline frames", flush=True)
"""
    subprocess.run([sys.executable, "-c", helper_code], check=True)


def _compose_sbs_frame(img_b, img_a, seq_label, shot_id, f24_num, total_f24, draw_num, panel_w=640, panel_h=360, header_h=46):
    b_res = np.array(Image.fromarray(img_b).resize((panel_w, panel_h), Image.LANCZOS))
    a_res = np.array(Image.fromarray(img_a).resize((panel_w, panel_h), Image.LANCZOS))
    total_w = panel_w * 2
    total_h = header_h + panel_h
    if total_h % 2 == 1:
        total_h += 1

    frame = Image.new("RGB", (total_w, total_h), (26, 40, 88))
    draw = ImageDraw.Draw(frame)
    top_h = header_h // 2
    draw.rectangle([0, 0, total_w, top_h], fill=(28, 46, 102))
    draw.rectangle([0, top_h, total_w, header_h], fill=(241, 237, 228))
    draw.text((12, 5), f"{seq_label}  |  Shot: {shot_id}", fill=(245, 242, 232))
    draw.text((total_w - 295, 5), f"24fps Frame {f24_num:03d}/{total_f24:03d}  (12fps draw #{draw_num:02d})", fill=(244, 230, 190))
    draw.text((12, top_h + 5), "BEFORE (main baseline)", fill=(62, 70, 86))
    draw.text((panel_w + 12, top_h + 5), "AFTER (Unified Bold 1+3: Camera + Lighting + Brushwork + Post)", fill=(28, 46, 102))

    frame.paste(Image.fromarray(b_res), (0, header_h))
    frame.paste(Image.fromarray(a_res), (panel_w, header_h))
    draw.rectangle([panel_w - 1, header_h, panel_w + 1, total_h], fill=(240, 236, 226))
    return np.array(frame, dtype=np.uint8)


def _encode_mp4_24fps(frames_24fps, out_mp4, crf="18"):
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    H, W, _ = frames_24fps[0].shape
    container = av.open(out_mp4, mode="w", options={"movflags": "faststart"})
    stream = container.add_stream("libx264", rate=24)
    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": str(crf), "preset": "medium"}
    for rgb in frames_24fps:
        vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def _encode_webp_and_gif(frames_12fps, out_webp, out_gif, target_w=960):
    os.makedirs(os.path.dirname(out_webp), exist_ok=True)
    H0, W0, _ = frames_12fps[0].shape
    target_h = int(round(H0 * (target_w / float(W0))))
    if target_h % 2 == 1:
        target_h += 1
    pil_frames = [Image.fromarray(rgb).resize((target_w, target_h), Image.LANCZOS) for rgb in frames_12fps]
    pil_frames[0].save(
        out_webp, save_all=True, append_images=pil_frames[1:],
        duration=83, loop=0, quality=86, method=4,
    )
    # High-clarity adaptive palette GIF
    gif_frames = [im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for im in pil_frames]
    gif_frames[0].save(
        out_gif, save_all=True, append_images=gif_frames[1:],
        duration=83, loop=0, optimize=True,
    )


def _save_macro200_sheet(pairs, seq_label, out_png, crop_centers=None):
    """Save a 200% macro-crop Before vs After sheet for tactile impasto brushwork inspection."""
    n = len(pairs)
    idxs = sorted(set(int(round(i * (n - 1) / 3.0)) for i in range(4)))
    cw, ch = 260, 150
    pw, ph = cw * 2, ch * 2
    pad, hdr = 10, 36
    row_h = ph + 24
    total_w = pw * 2 + pad * 3
    total_h = hdr + len(idxs) * row_h + pad
    sheet = Image.new("RGB", (total_w, total_h), (241, 237, 228))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, total_w, hdr], fill=(28, 46, 102))
    draw.text((14, 10), f"{seq_label}  -  200% MACRO BRUSHWORK CROP  (BEFORE vs. AFTER Impasto)", fill=(245, 242, 232))
    for r, idx in enumerate(idxs):
        shot_id, img_b, img_a = pairs[idx]
        H, W, _ = img_b.shape
        if crop_centers and r < len(crop_centers):
            cx_f, cy_f = crop_centers[r]
        else:
            cx_f, cy_f = 0.50, 0.58
        cx = int(np.clip(W * cx_f, cw // 2, W - cw // 2))
        cy = int(np.clip(H * cy_f, ch // 2, H - ch // 2))
        cb = img_b[cy - ch // 2 : cy + ch // 2, cx - cw // 2 : cx + cw // 2]
        ca = img_a[cy - ch // 2 : cy + ch // 2, cx - cw // 2 : cx + cw // 2]
        y0 = hdr + r * row_h + 6
        draw.text((pad, y0), f"Keyframe #{idx:02d} ({shot_id}) 200% - BEFORE (main)", fill=(62, 70, 86))
        draw.text((pw + pad * 2, y0), f"Keyframe #{idx:02d} ({shot_id}) 200% - AFTER (Thick-Paint Impasto)", fill=(28, 46, 102))
        sheet.paste(Image.fromarray(cb).resize((pw, ph), Image.NEAREST), (pad, y0 + 18))
        sheet.paste(Image.fromarray(ca).resize((pw, ph), Image.NEAREST), (pw + pad * 2, y0 + 18))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    sheet.save(out_png)


def _seq4_impasto_worker(job):
    idx, fb, cfg_dict, flow_uv = job
    cfg = ppost.PainterlyPostParams(**cfg_dict)
    fa, pinfo = ppost.apply_painterly_post(fb, params=cfg, frame_idx=idx * 2, flow_uv=flow_uv)
    return idx, fa, pinfo


def _make_synthetic_05_03a_buffers(W: int, H: int):
    """Build deterministic Amy lying silhouette mask, base_rgb, and depth for standalone 05-03a comparison."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / float(W)
    v = yy / float(H)
    # Lying figure torso (white shirt) + head/hair nestled in lower-center/right meadow hollow
    torso = (((u - 0.42) / 0.28) ** 2 + ((v - 0.84) / 0.17) ** 2) < 1.0
    head = (((u - 0.67) / 0.085) ** 2 + ((v - 0.77) / 0.115) ** 2) < 1.0
    char_mask = torso | head
    obj_id = np.where(char_mask, 9, 1).astype(np.int32)
    base_rgb = np.full((H, W, 3), 0.78, dtype=np.float32)
    # Shirt shading gradient (warm lit top -> cool shadow underside)
    base_rgb[torso] = np.stack([
        0.92 - 0.18 * np.clip((v[torso] - 0.68) / 0.32, 0.0, 1.0),
        0.91 - 0.16 * np.clip((v[torso] - 0.68) / 0.32, 0.0, 1.0),
        0.88 - 0.10 * np.clip((v[torso] - 0.68) / 0.32, 0.0, 1.0),
    ], axis=-1)
    # Warm skin + dark indigo hair on right side of head
    skin_m = head & (u < 0.71)
    hair_m = head & (u >= 0.71)
    base_rgb[skin_m] = np.array([0.88, 0.78, 0.72], dtype=np.float32)
    base_rgb[hair_m] = np.array([0.16, 0.19, 0.28], dtype=np.float32)
    depth = np.where(v < 0.45, 500.0, 3.0 + (1.0 - v) * 40.0).astype(np.float32)
    depth[char_mask] = 2.2
    return base_rgb, obj_id, depth


def _render_seq5_05_03a_main_baseline(main_dir: str, out_dir: str, W: int, H: int):
    """Render TRUE main-branch baseline frames for Shot 05-03a (8 unique 8fps drawings)."""
    helper_code = f"""
import os, sys, numpy as np
from PIL import Image
ROOT = {main_dir!r}
sys.path.insert(0, os.path.join(ROOT, "painter_stage"))
sys.path.insert(0, os.path.join(ROOT, "blender_stage"))
import palette as pal, brushes as br, stroke_engine as se, scene_05_03a_meadow as s03a
br.BRUSH_CACHE = os.path.join(ROOT, "painter_stage", "brushes_cache")

W, H = {W}, {H}
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
u, v = xx / float(W), yy / float(H)
torso = (((u - 0.42) / 0.28) ** 2 + ((v - 0.84) / 0.17) ** 2) < 1.0
head = (((u - 0.67) / 0.085) ** 2 + ((v - 0.77) / 0.115) ** 2) < 1.0
char_mask = torso | head
obj_id = np.where(char_mask, 9, 1).astype(np.int32)
base_rgb = np.full((H, W, 3), 0.78, dtype=np.float32)
base_rgb[torso] = np.stack([
    0.92 - 0.18 * np.clip((v[torso] - 0.68) / 0.32, 0.0, 1.0),
    0.91 - 0.16 * np.clip((v[torso] - 0.68) / 0.32, 0.0, 1.0),
    0.88 - 0.10 * np.clip((v[torso] - 0.68) / 0.32, 0.0, 1.0),
], axis=-1)
base_rgb[head & (u < 0.71)] = np.array([0.88, 0.78, 0.72], dtype=np.float32)
base_rgb[head & (u >= 0.71)] = np.array([0.16, 0.19, 0.28], dtype=np.float32)
depth = np.where(v < 0.45, 500.0, 3.0 + (1.0 - v) * 40.0).astype(np.float32)
depth[char_mask] = 2.2

brush_lib = br.build_or_load_brush_library(force_rebuild=False)
params = dict(se.DEFAULT_PARAMS)
sky1 = pal.get_sky(1)
os.makedirs({out_dir!r}, exist_ok=True)
for step in range(8):
    f24 = 132 + step * 3
    canvas = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, f24, se.draw_curved_stroke, se.draw_stamp)
    img, _ = se._finish_and_save_canvas(canvas.copy(), H, W, step % 3, params, False, f24 // 2, out_png=None)
    Image.fromarray(img).save(os.path.join({out_dir!r}, f"seq5_{{step:03d}}.png"))
"""
    subprocess.run([sys.executable, "-c", helper_code], check=True)


def _save_filmstrip(pairs, seq_label, out_png):
    """Save a 4-keyframe high-res Before vs After filmstrip PNG."""
    n = len(pairs)
    idxs = sorted(set(int(round(i * (n - 1) / 3.0)) for i in range(4)))
    pw, ph = 520, 292
    pad, hdr = 10, 36
    row_h = ph + 24
    total_w = pw * 2 + pad * 3
    total_h = hdr + len(idxs) * row_h + pad
    sheet = Image.new("RGB", (total_w, total_h), (241, 237, 228))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, total_w, hdr], fill=(28, 46, 102))
    draw.text((14, 10), f"{seq_label}  -  BEFORE (main baseline)  vs.  AFTER (Unified Bold 1+3)", fill=(245, 242, 232))
    for r, idx in enumerate(idxs):
        shot_id, img_b, img_a = pairs[idx]
        y0 = hdr + r * row_h + 6
        draw.text((pad, y0), f"Keyframe #{idx:02d} ({shot_id}) - BEFORE (main)", fill=(62, 70, 86))
        draw.text((pw + pad * 2, y0), f"Keyframe #{idx:02d} ({shot_id}) - AFTER (Unified Bold 1+3)", fill=(28, 46, 102))
        sheet.paste(Image.fromarray(img_b).resize((pw, ph), Image.LANCZOS), (pad, y0 + 18))
        sheet.paste(Image.fromarray(img_a).resize((pw, ph), Image.LANCZOS), (pw + pad * 2, y0 + 18))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    sheet.save(out_png)


def _compute_seq_metrics(before_list, after_list, audits_a, pinfos_a):
    maes = []
    dr_b, dr_a = [], []
    adj_b, adj_a = [], []
    modes, horizons = [], []
    for idx, (b, a) in enumerate(zip(before_list, after_list)):
        bf = b.astype(np.float32) / 255.0
        af = a.astype(np.float32) / 255.0
        maes.append(float(np.abs(af - bf).mean()))
        lb = 0.2126 * bf[..., 0] + 0.7152 * bf[..., 1] + 0.0722 * bf[..., 2]
        la = 0.2126 * af[..., 0] + 0.7152 * af[..., 1] + 0.0722 * af[..., 2]
        dr_b.append(float(np.percentile(lb, 95) - np.percentile(lb, 5)))
        dr_a.append(float(np.percentile(la, 95) - np.percentile(la, 5)))
        if idx > 0:
            bf_p = before_list[idx - 1].astype(np.float32) / 255.0
            af_p = after_list[idx - 1].astype(np.float32) / 255.0
            lb_p = 0.2126 * bf_p[..., 0] + 0.7152 * bf_p[..., 1] + 0.0722 * bf_p[..., 2]
            la_p = 0.2126 * af_p[..., 0] + 0.7152 * af_p[..., 1] + 0.0722 * af_p[..., 2]
            adj_b.append(float(np.abs(lb - lb_p).mean()))
            adj_a.append(float(np.abs(la - la_p).mean()))
        if pinfos_a[idx] is not None:
            modes.append(pinfos_a[idx]["scene_lighting_mode"])
            horizons.append(bool(pinfos_a[idx]["horizon_detected"]))

    warnings = sum(0 if aud["ok"] else 1 for aud in audits_a)
    mode_flips = sum(1 for i in range(1, len(modes)) if modes[i] != modes[i - 1])
    hor_flips = sum(1 for i in range(1, len(horizons)) if horizons[i] != horizons[i - 1])
    mean_dr_b = float(np.mean(dr_b))
    mean_dr_a = float(np.mean(dr_a))
    return {
        "num_unique_drawings": len(after_list),
        "num_24fps_frames": len(after_list) * 2,
        "forbidden_color_warnings": int(warnings),
        "all_palette_ok": bool(warnings == 0),
        "mean_before_vs_after_mae": round(float(np.mean(maes)), 5),
        "max_before_vs_after_mae": round(float(np.max(maes)), 5),
        "dynamic_range_before_p95_p05": round(mean_dr_b, 4),
        "dynamic_range_after_p95_p05": round(mean_dr_a, 4),
        "dynamic_range_gain_pct": round(100.0 * (mean_dr_a - mean_dr_b) / max(mean_dr_b, 1e-5), 2),
        "mean_adj_luma_delta_before": round(float(np.mean(adj_b)) if adj_b else 0.0, 5),
        "mean_adj_luma_delta_after": round(float(np.mean(adj_a)) if adj_a else 0.0, 5),
        "lighting_mode_flips": int(mode_flips),
        "horizon_flips": int(hor_flips),
    }


def _extract_video_frames(mp4_path: str, indices: list[int]) -> list[np.ndarray]:
    wanted = set(indices)
    max_idx = max(indices)
    out = {}
    container = av.open(mp4_path)
    for idx, frame in enumerate(container.decode(video=0)):
        if idx in wanted:
            out[idx] = frame.to_ndarray(format="rgb24")
        if idx >= max_idx:
            break
    container.close()
    return [out[i] for i in indices]


def _extract_sbs_panels_from_mp4(mp4_path: str, indices: list[int], header_h: int = 46) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract (before_panel, after_panel) RGB pairs from an existing side-by-side 24fps comparison MP4."""
    frames = _extract_video_frames(mp4_path, indices)
    panels = []
    for fr in frames:
        H_f, W_f, _ = fr.shape
        mid_x = W_f // 2
        y0 = min(header_h + 2, H_f - 2)
        b_p = fr[y0:, :mid_x - 2].copy()
        a_p = fr[y0:, mid_x + 2:].copy()
        panels.append((b_p, a_p))
    return panels


def _compose_master_reel_frame(
    img_b: np.ndarray,
    img_a: np.ndarray,
    seg_idx: int,
    total_segs: int,
    seg_code: str,
    seg_title: str,
    f24_num: int,
    total_f24: int,
    panel_w: int = 640,
    panel_h: int = 360,
    header_h: int = 48,
) -> np.ndarray:
    """Compose a unified Master Showcase Reel frame with clean shot-boundary badge & Before/After panels."""
    b_res = img_b if (img_b.shape[1] == panel_w and img_b.shape[0] == panel_h) else np.array(Image.fromarray(img_b).resize((panel_w, panel_h), Image.LANCZOS))
    a_res = img_a if (img_a.shape[1] == panel_w and img_a.shape[0] == panel_h) else np.array(Image.fromarray(img_a).resize((panel_w, panel_h), Image.LANCZOS))
    total_w = panel_w * 2
    total_h = header_h + panel_h
    if total_h % 2 == 1:
        total_h += 1

    frame = Image.new("RGB", (total_w, total_h), (26, 40, 88))
    draw = ImageDraw.Draw(frame)
    top_h = header_h // 2
    draw.rectangle([0, 0, total_w, top_h], fill=(24, 42, 96))
    draw.rectangle([0, top_h, total_w, header_h], fill=(241, 237, 228))
    draw.text(
        (12, 6),
        f"MASTER REEL 05-01 -> 05-06  |  [{seg_idx}/{total_segs}] {seg_code}: {seg_title}",
        fill=(245, 242, 232),
    )
    draw.text(
        (total_w - 230, 6),
        f"24fps Frame {f24_num:03d}/{total_f24:03d}",
        fill=(244, 228, 182),
    )
    draw.text((12, top_h + 6), "BEFORE (main baseline)", fill=(62, 70, 86))
    draw.text((panel_w + 12, top_h + 6), "AFTER (Unified Bold + Pure Hard-Cut Kinetic Sakuga & Broad-Brush Gouache)", fill=(24, 42, 96))

    frame.paste(Image.fromarray(b_res), (0, header_h))
    frame.paste(Image.fromarray(a_res), (panel_w, header_h))
    draw.rectangle([panel_w - 1, header_h, panel_w + 1, total_h], fill=(240, 236, 226))
    return np.array(frame, dtype=np.uint8)


def _save_master_contact_sheet(seg_rep_items: list[dict], out_png: str):
    """Save an 8-row cross-cut Before vs. After contact sheet across 05-01 -> 05-06 with tonal/exposure metrics."""
    pw, ph = 520, 292
    pad, hdr = 10, 40
    row_h = ph + 26
    total_w = pw * 2 + pad * 3
    total_h = hdr + len(seg_rep_items) * row_h + pad
    sheet = Image.new("RGB", (total_w, total_h), (241, 237, 228))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, total_w, hdr], fill=(24, 42, 96))
    draw.text(
        (14, 12),
        "MASTER SHOWCASE REEL CONTACT SHEET: 05-01 -> 05-06 Full Chorus Emotional Arc  (BEFORE main vs. AFTER Pure Hard-Cut Kinetic Sakuga)",
        fill=(245, 242, 232),
    )
    for r, item in enumerate(seg_rep_items):
        y0 = hdr + r * row_h + 6
        code = item["shot_code"]
        title = item["title"]
        luma_a = item["mean_luma_after"]
        dr_a = item["dynamic_range_after"]
        mae = item["mean_mae"]
        draw.text(
            (pad, y0),
            f"[{r + 1}/{len(seg_rep_items)}] {code} ({title}) - BEFORE (main)",
            fill=(62, 70, 86),
        )
        draw.text(
            (pw + pad * 2, y0),
            f"[{r + 1}/{len(seg_rep_items)}] {code} AFTER  |  Luma={luma_a:.3f}  DR={dr_a:.3f}  MAE={mae:.4f}  Warn={item['forbidden_color_warnings']}",
            fill=(24, 42, 96),
        )
        sheet.paste(Image.fromarray(item["rep_before"]).resize((pw, ph), Image.LANCZOS), (pad, y0 + 18))
        sheet.paste(Image.fromarray(item["rep_after"]).resize((pw, ph), Image.LANCZOS), (pw + pad * 2, y0 + 18))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    sheet.save(out_png)


def assemble_master_showcase_reel(out_dir: str = OUT_DIR) -> dict:
    """Round 4 (Pure Hard Cuts): Assemble the continuous `05-01 -> 05-06` Before (`main`) vs. After
    24fps Master Showcase Reel (112f / 4.67s @ 24fps) using pure hard cuts only (zero inserted
    abstract transition bridges), preserving full kinetic sakuga motion energy and readability across
    the entire emotional arc.
    """
    # Chronological full-chorus emotional arc (8 segments, pure hard cuts, 112 frames @ 24fps = 4.67s on-2s!)
    segment_specs = [
        ("05-01",  "Opening Sky-to-Meadow Skim",   "seq1_05_01ab_opening_skim_before_after_24fps.mp4",           [2, 10, 18, 26, 36, 46, 56, 62], "daylight"),
        ("05-02",  "Rolling Cloud-Sea (-188 deg)", "seq2_05_02_rolling_sky_before_after_24fps.mp4",              [0, 6, 12, 18, 24, 30, 36, 42],  "daylight"),
        ("05-03a", "Meadow Portrait (Amy)",        "seq5_05_03a_meadow_chorus_before_after_24fps.mp4",           [0, 6, 12, 18, 21, 21],          "daylight"),
        ("05-03b", "Straw Hat & Linen Skirt",      "seq7_05_03b_and_05_04a_overhead_pullback_before_after_24fps.mp4", [0, 4, 8, 12, 16, 20],      "daylight"),
        ("05-04a", "Overhead Meadow Ascent",       "seq7_05_03b_and_05_04a_overhead_pullback_before_after_24fps.mp4", [24, 28, 32, 36, 40, 44, 46], "daylight"),
        ("05-04b", "Backlit Hand & Cuff",          "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4",        [0, 4, 8, 12, 16, 20],           "daylight"),
        ("05-05",  "Twilight & Macro White Petal", "seq8_05_05_twilight_to_white_night.mp4",                     [0, 6, 12, 20, 26, 30, 32, 36],  "twilight"),
        ("05-06",  "White-Night Finale",           "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4",        [24, 28, 32, 36, 40, 44, 46],    "white_night"),
    ]

    # Pre-extract all 8 segment panels for pure hard-cut assembly
    extracted_segments = []
    for code, title, mp4_name, frame_idxs, arc_phase in segment_specs:
        mp4_path = os.path.join(out_dir, mp4_name)
        if not os.path.exists(mp4_path):
            raise FileNotFoundError(f"Master reel source MP4 missing: {mp4_path}")
        panels = _extract_sbs_panels_from_mp4(mp4_path, frame_idxs)
        cleaned_panels = []
        for b_p, a_p in panels:
            af = ppost.enforce_palette_safety(a_p.astype(np.float32) / 255.0, min_value=0.032, max_value=0.962)
            a_p_clean = np.clip(np.rint(af * 255.0), 0, 255).astype(np.uint8)
            cleaned_panels.append((b_p, a_p_clean, af))
        extracted_segments.append((code, title, arc_phase, cleaned_panels))

    total_drawings = sum(len(s[3]) for s in extracted_segments)
    total_24 = total_drawings * 2
    reel_24 = []
    reel_12 = []
    seg_audits = []
    seg_rep_items = []
    cut_transitions = []
    prev_seg_last_luma = None
    prev_seg_code = None
    f24_cursor = 0
    total_warnings = 0

    for seg_i, (code, title, arc_phase, cleaned_panels) in enumerate(extracted_segments, start=1):
        seg_maes, seg_lumas_b, seg_lumas_a, seg_drs_b, seg_drs_a = [], [], [], [], []
        seg_warns = 0
        first_luma_a = None
        last_luma_a = None
        for b_p, a_p_clean, af in cleaned_panels:
            bf = b_p.astype(np.float32) / 255.0
            aud = pal.check_forbidden_colors(af)
            if not aud["ok"]:
                seg_warns += 1
            lb = 0.2126 * bf[..., 0] + 0.7152 * bf[..., 1] + 0.0722 * bf[..., 2]
            la = 0.2126 * af[..., 0] + 0.7152 * af[..., 1] + 0.0722 * af[..., 2]
            ml_a = float(np.mean(la))
            if first_luma_a is None:
                first_luma_a = ml_a
            last_luma_a = ml_a
            seg_maes.append(float(np.abs(af - bf).mean()))
            seg_lumas_b.append(float(np.mean(lb)))
            seg_lumas_a.append(ml_a)
            seg_drs_b.append(float(np.percentile(lb, 95) - np.percentile(lb, 5)))
            seg_drs_a.append(float(np.percentile(la, 95) - np.percentile(la, 5)))

            f_even = _compose_master_reel_frame(b_p, a_p_clean, seg_i, len(extracted_segments), code, title, f24_cursor + 1, total_24)
            f_odd = _compose_master_reel_frame(b_p, a_p_clean, seg_i, len(extracted_segments), code, title, f24_cursor + 2, total_24)
            reel_12.append(f_even)
            reel_24.extend([f_even, f_odd])
            f24_cursor += 2

        total_warnings += seg_warns
        if prev_seg_last_luma is not None and first_luma_a is not None:
            cut_transitions.append({
                "from_shot": prev_seg_code,
                "to_shot": code,
                "cut_type": "hard_cut",
                "luma_delta": round(first_luma_a - prev_seg_last_luma, 4),
            })
        prev_seg_last_luma = last_luma_a
        prev_seg_code = code

        rep_idx = len(cleaned_panels) // 2
        if code == "05-05":
            # Show the iconic 05-05b macro white petal in the contact sheet (or twilight transition)
            rep_idx = min(5, len(cleaned_panels) - 1)
        seg_summary = {
            "shot_code": code,
            "title": title,
            "arc_phase": arc_phase,
            "num_24fps_frames": len(cleaned_panels) * 2,
            "mean_luma_before": round(float(np.mean(seg_lumas_b)), 4),
            "mean_luma_after": round(float(np.mean(seg_lumas_a)), 4),
            "dynamic_range_before": round(float(np.mean(seg_drs_b)), 4),
            "dynamic_range_after": round(float(np.mean(seg_drs_a)), 4),
            "mean_mae": round(float(np.mean(seg_maes)), 5),
            "forbidden_color_warnings": int(seg_warns),
        }
        seg_audits.append(seg_summary)
        seg_rep_items.append({
            **seg_summary,
            "rep_before": cleaned_panels[rep_idx][0],
            "rep_after": cleaned_panels[rep_idx][1],
        })

    stem_m = "master_reel_05_01_to_05_06"
    mp4_out = os.path.join(out_dir, f"{stem_m}_before_after.mp4")
    webp_out = os.path.join(out_dir, f"{stem_m}_before_after.webp")
    sheet_out = os.path.join(out_dir, f"{stem_m}_contact_sheet.png")
    _encode_mp4_24fps(reel_24, mp4_out, crf="19")

    # Compact inline WebP preview (960px wide, 12fps on-2s, quality=82)
    H0, W0, _ = reel_12[0].shape
    tw = 960
    th = int(round(H0 * (tw / float(W0))))
    if th % 2 == 1:
        th += 1
    pil_m = [Image.fromarray(fr).resize((tw, th), Image.LANCZOS) for fr in reel_12]
    pil_m[0].save(webp_out, save_all=True, append_images=pil_m[1:], duration=83, loop=0, quality=82, method=4)
    _save_master_contact_sheet(seg_rep_items, sheet_out)

    day_lumas = [s["mean_luma_after"] for s in seg_audits if s["arc_phase"] == "daylight"]
    twi_luma = next(s["mean_luma_after"] for s in seg_audits if s["arc_phase"] == "twilight")
    wn_luma = next(s["mean_luma_after"] for s in seg_audits if s["arc_phase"] == "white_night")
    day_mean = float(np.mean(day_lumas))
    return {
        "cut_mode": "pure_hard_cuts",
        "inserted_transition_frames": 0,
        "num_segments": len(seg_audits),
        "num_24fps_frames": total_24,
        "duration_sec": round(total_24 / 24.0, 2),
        "forbidden_color_warnings": int(total_warnings),
        "all_palette_ok": bool(total_warnings == 0),
        "daylight_arc_mean_luma": round(day_mean, 4),
        "daylight_arc_luma_std": round(float(np.std(day_lumas)), 4),
        "twilight_mean_luma": round(twi_luma, 4),
        "white_night_mean_luma": round(wn_luma, 4),
        "emotional_arc_luma_monotonic_day_to_night": bool(day_mean > twi_luma > wn_luma),
        "segments": seg_audits,
        "cut_transitions": cut_transitions,
        "artifacts": {
            "mp4": f"comparisons/unified_bold/{stem_m}_before_after.mp4",
            "webp": f"comparisons/unified_bold/{stem_m}_before_after.webp",
            "contact_sheet": f"comparisons/unified_bold/{stem_m}_contact_sheet.png",
        },
    }


def render_hard_cut_momentum_strip(
    out_dir: str = OUT_DIR,
    panel_w: int = 320,
    panel_h: int = 180,
    out_path: str = None,
) -> dict:
    """Round 6: Direct Hard-Cut Momentum Verification Strip (`hard_cut_momentum_strip.png`).

    Generates a compact 4-row x 4-column visual diagnostic grid for all 4 pure hard cuts:
      Row 1: 05-01b -> 05-02  (Lateral FOV Rush -> Whip-Roll)
      Row 2: 05-02  -> 05-03a (Rolling Sky -> Meadow Breeze)
      Row 3: 05-04a -> 05-04b (Overhead Ascent -> Backlit Hand)
      Row 4: 05-05b -> 05-06a (Macro Petal Vortex -> White-Night)
    Each row renders `[t-2, t-1 | HARD CUT | t+0, t+1]` side by side with frame-to-frame
    motion-energy (mean abs diff) and mean luminance (`luma`) metrics.
    """
    cuts = [
        (
            "Cut 1: 05-01b -> 05-02",
            "seq1_05_01ab_opening_skim_before_after_24fps.mp4", [62, 64],
            "seq2_05_02_rolling_sky_before_after_24fps.mp4", [0, 2],
        ),
        (
            "Cut 2: 05-02 -> 05-03a",
            "seq2_05_02_rolling_sky_before_after_24fps.mp4", [36, 38],
            "seq5_05_03a_meadow_chorus_before_after_24fps.mp4", [0, 2],
        ),
        (
            "Cut 3: 05-04a -> 05-04b",
            "seq7_05_03b_and_05_04a_overhead_pullback_before_after_24fps.mp4", [42, 44],
            "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4", [0, 2],
        ),
        (
            "Cut 4: 05-05b -> 05-06a",
            "seq8_05_05_twilight_to_white_night.mp4", [28, 30],
            "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4", [24, 26],
        ),
    ]

    def _fit(img: np.ndarray) -> np.ndarray:
        if img.shape[1] == panel_w and img.shape[0] == panel_h:
            return img
        return np.array(Image.fromarray(img).resize((panel_w, panel_h), Image.LANCZOS))

    def _luma(img_u8: np.ndarray) -> float:
        f = img_u8.astype(np.float32) / 255.0
        return float((0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]).mean())

    def _motion_energy(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
        return float(np.abs(b_u8.astype(np.float32) - a_u8.astype(np.float32)).mean() / 255.0)

    pad = 12
    cut_bar_w = 22
    header_h = 46
    row_lbl_h = 24
    col_lbl_h = 20
    n_rows = len(cuts)
    grid_w = pad * 5 + panel_w * 4 + cut_bar_w
    grid_h = header_h + pad + n_rows * (row_lbl_h + col_lbl_h + panel_h + pad)

    sheet = Image.new("RGB", (grid_w, grid_h), (242, 238, 228))
    draw = ImageDraw.Draw(sheet)

    draw.rectangle([(0, 0), (grid_w, header_h)], fill=(22, 34, 72))
    draw.text(
        (pad, 14),
        "Hard-Cut Momentum Verification Strip  |  [t-2, t-1  |  HARD CUT (0 Inserted Frames)  |  t+0, t+1]",
        fill=(244, 240, 230),
    )

    cut_metrics = []
    col_tags = ["t-2 (Lead-In)", "t-1 (Pre-Cut)", "t+0 (HARD CUT)", "t+1 (Arrival)"]
    for r_i, (cut_title, mp4_a, idxs_a, mp4_b, idxs_b) in enumerate(cuts):
        pa = _extract_sbs_panels_from_mp4(os.path.join(out_dir, mp4_a), idxs_a)
        pb = _extract_sbs_panels_from_mp4(os.path.join(out_dir, mp4_b), idxs_b)
        frames4 = [_fit(pa[0][1]), _fit(pa[1][1]), _fit(pb[0][1]), _fit(pb[1][1])]
        lumas = [round(_luma(fr), 4) for fr in frames4]
        me_lead = round(_motion_energy(frames4[0], frames4[1]), 4)
        me_cut = round(_motion_energy(frames4[1], frames4[2]), 4)
        me_arr = round(_motion_energy(frames4[2], frames4[3]), 4)

        y_row = header_h + pad + r_i * (row_lbl_h + col_lbl_h + panel_h + pad)
        draw.rectangle([(pad, y_row), (grid_w - pad, y_row + row_lbl_h - 2)], fill=(34, 48, 86))
        draw.text(
            (pad + 8, y_row + 5),
            f"{cut_title}   |   Motion Energy: lead={me_lead:.4f} -> CUT={me_cut:.4f} -> arrival={me_arr:.4f}   |   Luma: {lumas[0]:.3f} -> {lumas[1]:.3f} | {lumas[2]:.3f} -> {lumas[3]:.3f}",
            fill=(244, 240, 228),
        )

        y_col_lbl = y_row + row_lbl_h
        y_img = y_col_lbl + col_lbl_h
        xs_cols = [
            pad,
            pad * 2 + panel_w,
            pad * 3 + panel_w * 2 + cut_bar_w,
            pad * 4 + panel_w * 3 + cut_bar_w,
        ]
        for ci, (xc, fr, tag, lm) in enumerate(zip(xs_cols, frames4, col_tags, lumas)):
            draw.text((xc + 2, y_col_lbl + 3), f"{tag}  (luma={lm:.3f})", fill=(32, 42, 64))
            sheet.paste(Image.fromarray(fr), (xc, y_img))

        # Crisp vertical HARD CUT divider bar between t-1 and t+0
        x_bar = pad * 2 + panel_w * 2 + pad // 2
        draw.rectangle([(x_bar, y_img), (x_bar + cut_bar_w - 4, y_img + panel_h)], fill=(178, 52, 44))
        for ci_ch, ch in enumerate("CUT"):
            draw.text((x_bar + 5, y_img + 52 + ci_ch * 22), ch, fill=(248, 240, 220))

        cut_metrics.append({
            "cut": cut_title,
            "motion_energy_lead_in": me_lead,
            "motion_energy_hard_cut": me_cut,
            "motion_energy_arrival": me_arr,
            "luma_t_minus_2": lumas[0],
            "luma_t_minus_1": lumas[1],
            "luma_t_plus_0": lumas[2],
            "luma_t_plus_1": lumas[3],
        })

    if out_path is None:
        out_path = os.path.join(out_dir, "hard_cut_momentum_strip.png")
    sheet.save(out_path)
    return {
        "output_path": out_path,
        "grid_shape": [4, 4],
        "image_size": [grid_w, grid_h],
        "cuts": cut_metrics,
    }


def compute_temporal_stability_audit(
    out_dir: str = OUT_DIR,
    hard_cut_strip_info: dict = None,
) -> dict:
    """Round 7: Automated Temporal Stability & Zero-Boiling Audit recorded in `unified_audit.json`.

    Audits three invariants:
      1. Per-cut kinetic handoff metrics (`lead_energy`, `cut_energy`, `arrival_energy`) across all 4 pure hard cuts.
      2. High-frequency flicker / zero-boiling check across held/slow frames (on-2s paper-lock bit-exactness +
         MP4 held-pair consistency across rendered sequences).
      3. Exact `05-06e` stillness check (`max_abs_diff == 0.0` across final held frames).
    """
    if hard_cut_strip_info is None:
        hard_cut_strip_info = render_hard_cut_momentum_strip(out_dir=out_dir)

    # 1. Per-cut kinetic handoff metrics across all 4 pure hard cuts
    per_cut_handoffs = []
    for c in hard_cut_strip_info.get("cuts", []):
        lead_e = float(c["motion_energy_lead_in"])
        cut_e = float(c["motion_energy_hard_cut"])
        arr_e = float(c["motion_energy_arrival"])
        per_cut_handoffs.append({
            "cut": c["cut"],
            "lead_energy": round(lead_e, 4),
            "cut_energy": round(cut_e, 4),
            "arrival_energy": round(arr_e, 4),
            "lead_energy_active": bool(lead_e >= 0.015),
            "kinetic_arrival_active": bool(arr_e > 0.015),
        })
    all_4_cuts_lead_energy_ok = bool(
        len(per_cut_handoffs) == 4 and all(item["lead_energy_active"] for item in per_cut_handoffs)
    )
    all_4_cuts_kinetic_arrival_ok = bool(
        len(per_cut_handoffs) == 4 and all(item["kinetic_arrival_active"] for item in per_cut_handoffs)
    )

    # 2. High-frequency flicker / zero-boiling audit on on-2s paper-lock & held/slow frames
    #    2a) Direct deterministic on-2s paper-lock check (apply_painterly_post at f=0 vs f=1, cadence=2)
    h_chk, w_chk = 180, 320
    rng_chk = np.random.default_rng(70707)
    base_day_chk = np.clip(
        np.full((h_chk, w_chk, 3), np.array([0.52, 0.64, 0.34], dtype=np.float32), dtype=np.float32)
        + rng_chk.normal(0.0, 0.015, (h_chk, w_chk, 3)).astype(np.float32),
        0.10, 0.88,
    )
    cfg_lock = ppost.get_preset("impasto_daylight")
    cfg_lock_2s = ppost.PainterlyPostParams(**{**cfg_lock.to_dict(), "paper_hold_cadence": 2})
    post_f0, _ = ppost.apply_painterly_post(base_day_chk, cfg_lock_2s, frame_idx=0)
    post_f1, _ = ppost.apply_painterly_post(base_day_chk, cfg_lock_2s, frame_idx=1)
    on2s_paper_lock_max_abs_diff = float(np.max(np.abs(post_f1 - post_f0)))

    #    2b) Direct deterministic 05-03a hold-pair lock check (arrival on-2s 132==133, calm 8fps 138==139)
    brushes_chk = _get_worker_brushes()
    sky1_chk = pal.get_sky(1)
    b3a_rgb, b3a_obj, b3a_dep = _make_synthetic_05_03a_buffers(w_chk, h_chk)
    params_chk = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
    with se.paint_physics_context(params=params_chk, paper_state=0):
        c132 = s03a.render_05_03a_canvas(w_chk, h_chk, b3a_rgb, b3a_obj, b3a_dep, sky1_chk, brushes_chk, 132, se.draw_curved_stroke, se.draw_stamp)
        c133 = s03a.render_05_03a_canvas(w_chk, h_chk, b3a_rgb, b3a_obj, b3a_dep, sky1_chk, brushes_chk, 133, se.draw_curved_stroke, se.draw_stamp)
        c138 = s03a.render_05_03a_canvas(w_chk, h_chk, b3a_rgb, b3a_obj, b3a_dep, sky1_chk, brushes_chk, 138, se.draw_curved_stroke, se.draw_stamp)
        c139 = s03a.render_05_03a_canvas(w_chk, h_chk, b3a_rgb, b3a_obj, b3a_dep, sky1_chk, brushes_chk, 139, se.draw_curved_stroke, se.draw_stamp)
    s03a_hold_max_abs_diff = float(max(np.max(np.abs(c133 - c132)), np.max(np.abs(c139 - c138))))

    #    2c) Decoded MP4 held-pair high-frequency boiling check across rendered on-2s/on-3s sequences
    mp4_hold_checks = [
        ("seq1_05_01ab_opening_skim_before_after_24fps.mp4", [(0, 1), (20, 21), (62, 63)]),
        ("seq2_05_02_rolling_sky_before_after_24fps.mp4", [(0, 1), (20, 21), (42, 43)]),
        ("seq5_05_03a_meadow_chorus_before_after_24fps.mp4", [(0, 1), (2, 3), (6, 7), (12, 13)]),
        ("seq6_05_04b_and_05_06_finale_before_after_24fps.mp4", [(0, 1), (24, 25), (46, 47)]),
        ("seq7_05_03b_and_05_04a_overhead_pullback_before_after_24fps.mp4", [(0, 1), (24, 25), (46, 47)]),
        ("seq8_05_05_twilight_to_white_night.mp4", [(0, 1), (28, 29), (46, 47)]),
    ]
    mp4_hold_diffs = []
    for mp4_name, pair_list in mp4_hold_checks:
        mp4_path = os.path.join(out_dir, mp4_name)
        if not os.path.exists(mp4_path):
            continue
        uniq_idx = sorted(set(i for p in pair_list for i in p))
        ext = _extract_sbs_panels_from_mp4(mp4_path, uniq_idx)
        by_idx = {idx_v: ext[k][1].astype(np.float32) / 255.0 for k, idx_v in enumerate(uniq_idx)}
        for i0, i1 in pair_list:
            if i0 in by_idx and i1 in by_idx:
                mp4_hold_diffs.append(float(np.abs(by_idx[i1] - by_idx[i0]).mean()))

    mp4_mean_hold_diff = round(float(np.mean(mp4_hold_diffs)) if mp4_hold_diffs else 0.0, 5)
    mp4_max_hold_diff = round(float(np.max(mp4_hold_diffs)) if mp4_hold_diffs else 0.0, 5)
    zero_boiling_ok = bool(
        on2s_paper_lock_max_abs_diff == 0.0
        and s03a_hold_max_abs_diff == 0.0
        and mp4_max_hold_diff < 0.025
    )

    # 3. Exact 05-06e stillness check (max_abs_diff == 0.0 on final held frames)
    import compositor as comp_mod
    base_night_chk = np.full((h_chk, w_chk, 3), np.array([0.11, 0.18, 0.38], dtype=np.float32), dtype=np.float32)
    cfg_wn_base = ppost.get_preset("impasto_white_night")
    cfg_6e = comp_mod.compute_cut_aware_post_cfg(cfg_wn_base, {"shot_id": "05-06e", "shot": "F6"}, is_cut_start=False)
    cfg_6e_locked = ppost.PainterlyPostParams(**{**cfg_6e.to_dict(), "paper_hold_cadence": 0})
    f6e_frames = [
        ppost.apply_painterly_post(base_night_chk, cfg_6e_locked, frame_idx=f_hold)[0]
        for f_hold in (664, 668, 672, 707)
    ]
    max_abs_diff_05_06e = float(max(np.max(np.abs(fr - f6e_frames[0])) for fr in f6e_frames[1:]))
    exact_05_06e_stillness_ok = bool(max_abs_diff_05_06e == 0.0)

    # 4. Round 9: Per-Shot 24fps Motion-Readability Audit across ALL active shots
    #    Verifies every active shot has healthy, bounded inter-frame motion (neither dead-static
    #    nor boiling/strobing, with 05-03b showing clear gentle breeze life), while 05-06e stays 0.0.
    shot_motion_specs = [
        ("05-01a", "seq1_05_01ab_opening_skim_before_after_24fps.mp4", [list(range(0, 22, 2))]),
        ("05-01b", "seq1_05_01ab_opening_skim_before_after_24fps.mp4", [list(range(22, 66, 2))]),
        ("05-02", "seq2_05_02_rolling_sky_before_after_24fps.mp4", [list(range(0, 44, 2))]),
        ("05-03a", "seq5_05_03a_meadow_chorus_before_after_24fps.mp4", [[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]]),
        ("05-03b", "seq7_05_03b_and_05_04a_overhead_pullback_before_after_24fps.mp4", [list(range(0, 24, 2))]),
        ("05-04a", "seq7_05_03b_and_05_04a_overhead_pullback_before_after_24fps.mp4", [list(range(24, 48, 2))]),
        ("05-04b", "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4", [list(range(0, 24, 2))]),
        # Seq 8 slot 0->1 (f24=398->402) is the intentional dusk-to-blue-hour lighting_mode_flip;
        # audit continuous inter-frame motion across 05-05a slots 1..11 (frames 2..22) & 05-05b slots 12..15 (frames 24..30)!
        ("05-05a", "seq8_05_05_twilight_to_white_night.mp4", [list(range(2, 24, 2))]),
        ("05-05b", "seq8_05_05_twilight_to_white_night.mp4", [[24, 26, 28, 30]]),
        ("05-06a..d", "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4", [list(range(24, 40, 2))]),
    ]
    # Cache decoded panels per MP4 so each video is only read once
    mp4_needed = {}
    for _, mp4_name, seg_lists in shot_motion_specs:
        for idx_list in seg_lists:
            mp4_needed.setdefault(mp4_name, set()).update(idx_list)
    mp4_panels_cache = {}
    for mp4_name, idx_set in mp4_needed.items():
        mp4_path = os.path.join(out_dir, mp4_name)
        if not os.path.exists(mp4_path):
            continue
        sorted_idx = sorted(idx_set)
        ext_p = _extract_sbs_panels_from_mp4(mp4_path, sorted_idx)
        mp4_panels_cache[mp4_name] = {
            idx_v: ext_p[k][1].astype(np.float32) / 255.0
            for k, idx_v in enumerate(sorted_idx)
        }

    per_shot_motion = []
    for shot_code, mp4_name, seg_lists in shot_motion_specs:
        by_idx = mp4_panels_cache.get(mp4_name, {})
        diffs_s = []
        for idx_list in seg_lists:
            frames_s = [by_idx[i] for i in idx_list if i in by_idx]
            for k in range(len(frames_s) - 1):
                diffs_s.append(float(np.abs(frames_s[k + 1] - frames_s[k]).mean()))
        if not diffs_s:
            per_shot_motion.append({
                "shot": shot_code,
                "active_transitions": 0,
                "active_step_mean_mae": 0.0,
                "max_step_mae": 0.0,
                "readable_ok": False,
            })
            continue
        active_diffs = [d for d in diffs_s if d > 0.0020]
        active_mean = float(np.mean(active_diffs)) if active_diffs else 0.0
        max_step = float(np.max(diffs_s)) if diffs_s else 0.0
        readable_ok = bool(
            len(active_diffs) >= 1
            and 0.0040 <= active_mean <= 0.22
            and max_step <= 0.25
        )
        per_shot_motion.append({
            "shot": shot_code,
            "active_transitions": len(active_diffs),
            "active_step_mean_mae": round(active_mean, 5),
            "max_step_mae": round(max_step, 5),
            "readable_ok": readable_ok,
        })
    all_active_shots_readable_ok = bool(
        len(per_shot_motion) == len(shot_motion_specs)
        and all(item["readable_ok"] for item in per_shot_motion)
    )

    all_checks_ok = bool(
        all_4_cuts_lead_energy_ok
        and all_4_cuts_kinetic_arrival_ok
        and zero_boiling_ok
        and exact_05_06e_stillness_ok
        and all_active_shots_readable_ok
    )
    return {
        "per_cut_kinetic_handoffs": per_cut_handoffs,
        "all_4_cuts_lead_energy_ok": all_4_cuts_lead_energy_ok,
        "all_4_cuts_kinetic_arrival_ok": all_4_cuts_kinetic_arrival_ok,
        "zero_boiling_on2s_audit": {
            "on2s_paper_lock_max_abs_diff": on2s_paper_lock_max_abs_diff,
            "shot_05_03a_hold_max_abs_diff": s03a_hold_max_abs_diff,
            "mp4_held_pairs_checked": len(mp4_hold_diffs),
            "mp4_mean_hold_pair_diff": mp4_mean_hold_diff,
            "mp4_max_hold_pair_diff": mp4_max_hold_diff,
            "zero_boiling_ok": zero_boiling_ok,
        },
        "shot_05_06e_stillness": {
            "frames_checked": [664, 668, 672, 707],
            "max_abs_diff": max_abs_diff_05_06e,
            "exact_stillness_ok": exact_05_06e_stillness_ok,
        },
        "per_shot_motion_readability": {
            "shots": per_shot_motion,
            "all_active_shots_readable_ok": all_active_shots_readable_ok,
        },
        "all_checks_ok": all_checks_ok,
    }


def render_seq9_sakuga_showcase(out_dir: str = OUT_DIR, panel_w: int = 640, panel_h: int = 360) -> dict:
    """Seq 9: Dedicated 24fps Pure Hard-Cut Kinetic Sakuga & Camera Tension Showcase.

    Showcases pure hard-cut momentum matching & kinetic sakuga motion energy (wide-angle FOV rush,
    velocity-gated kinetic dry-brush smear, directional speed-lines, and wind/grass-whip momentum)
    leading cleanly into and out of 4 exact hard cuts (48 frames @ 24fps = 2.0s, ZERO inserted
    abstract transition frames).
    """
    beats = [
        (
            "05-01b -> 05-02 (Hard Cut: Lateral FOV Rush -> Whip-Roll)",
            "seq1_05_01ab_opening_skim_before_after_24fps.mp4", [54, 56, 58, 60, 62, 64],
            "seq2_05_02_rolling_sky_before_after_24fps.mp4", [0, 2, 4, 6, 8, 10],
            "lead_in", 4,
        ),
        (
            "05-02 -> 05-03a (Hard Cut: Rolling Sky -> Meadow Breeze)",
            "seq2_05_02_rolling_sky_before_after_24fps.mp4", [28, 30, 32, 34, 36, 38],
            "seq5_05_03a_meadow_chorus_before_after_24fps.mp4", [0, 2, 4, 6, 8, 10],
            "lead_in", 0,
        ),
        (
            "05-04a -> 05-04b (Hard Cut: Overhead Ascent -> Backlit Hand)",
            "seq7_05_03b_and_05_04a_overhead_pullback_before_after_24fps.mp4", [34, 36, 38, 40, 42, 44],
            "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4", [0, 2, 4, 6, 8, 10],
            "lead_in", 4,
        ),
        (
            "05-05 -> 05-06 (Hard Cut: Circular Petal Vortex -> White-Night)",
            "seq8_05_05_twilight_to_white_night.mp4", [24, 26, 28, 30, 32, 34],
            "seq6_05_04b_and_05_06_finale_before_after_24fps.mp4", [24, 26, 28, 30, 32, 34],
            "lead_in", 3,
        ),
    ]

    def _fit(img: np.ndarray) -> np.ndarray:
        if img.shape[1] == panel_w and img.shape[0] == panel_h:
            return img
        return np.array(Image.fromarray(img).resize((panel_w, panel_h), Image.LANCZOS))

    label9 = "Seq 9: Pure Hard-Cut Kinetic Sakuga & Camera Tension (0 Abstract Inserts)"
    sbs_24, sbs_12 = [], []
    b_list, a_list, aud_list, pi_list = [], [], [], []
    filmstrip_pairs = []
    total_24 = len(beats) * 12
    f_cursor = 0

    for beat_title, mp4_a, idxs_a, mp4_b, idxs_b, rep_side, rep_slot in beats:
        pa = _extract_sbs_panels_from_mp4(os.path.join(out_dir, mp4_a), idxs_a)
        pb = _extract_sbs_panels_from_mp4(os.path.join(out_dir, mp4_b), idxs_b)

        # 6 kinetic lead-in frames from shot A straight into the hard cut
        for i_a, (b_p, a_p) in enumerate(pa):
            b_r = _fit(b_p)
            af = ppost.enforce_palette_safety(_fit(a_p).astype(np.float32) / 255.0, min_value=0.032, max_value=0.962)
            a_r = np.clip(np.rint(af * 255.0), 0, 255).astype(np.uint8)
            aud = pal.check_forbidden_colors(af)
            b_list.append(b_r)
            a_list.append(a_r)
            aud_list.append(aud)
            pi_list.append(None)
            if rep_side == "lead_in" and i_a == rep_slot:
                filmstrip_pairs.append((beat_title, b_r, a_r))
            f_sbs = _compose_sbs_frame(b_r, a_r, label9, f"{beat_title} [LEAD-IN {i_a + 1}/6]", f_cursor + 1, total_24, (f_cursor // 2) + 1)
            sbs_24.append(f_sbs)
            if f_cursor % 2 == 0:
                sbs_12.append(f_sbs)
            f_cursor += 1

        # PURE HARD CUT (0 inserted abstract transition frames!) -> 6 kinetic arrival frames into shot B
        for i_b, (b_p, a_p) in enumerate(pb):
            b_r = _fit(b_p)
            af = ppost.enforce_palette_safety(_fit(a_p).astype(np.float32) / 255.0, min_value=0.032, max_value=0.962)
            a_r = np.clip(np.rint(af * 255.0), 0, 255).astype(np.uint8)
            aud = pal.check_forbidden_colors(af)
            b_list.append(b_r)
            a_list.append(a_r)
            aud_list.append(aud)
            pi_list.append(None)
            if rep_side == "arrival" and i_b == rep_slot:
                filmstrip_pairs.append((beat_title, b_r, a_r))
            cut_tag = "[HARD CUT -> ARRIVAL 1/6]" if i_b == 0 else f"[ARRIVAL {i_b + 1}/6]"
            f_sbs = _compose_sbs_frame(b_r, a_r, label9, f"{beat_title} {cut_tag}", f_cursor + 1, total_24, (f_cursor // 2) + 1)
            sbs_24.append(f_sbs)
            if f_cursor % 2 == 0:
                sbs_12.append(f_sbs)
            f_cursor += 1

    stem9 = "seq9_sakuga_kinetic_hard_cuts"
    _encode_mp4_24fps(sbs_24, os.path.join(out_dir, f"{stem9}_before_after_24fps.mp4"))
    _encode_webp_and_gif(sbs_12, os.path.join(out_dir, f"{stem9}_before_after.webp"), os.path.join(out_dir, f"{stem9}_before_after.gif"), target_w=960)
    _save_filmstrip(filmstrip_pairs, label9, os.path.join(out_dir, f"{stem9}_filmstrip.png"))
    _save_macro200_sheet(
        filmstrip_pairs, label9, os.path.join(out_dir, f"{stem9}_macro200.png"),
        crop_centers=[(0.50, 0.54), (0.50, 0.44), (0.50, 0.50), (0.50, 0.54)],
    )
    m9 = _compute_seq_metrics(b_list, a_list, aud_list, pi_list)
    m9["cut_mode"] = "pure_hard_cuts"
    m9["inserted_transition_frames"] = 0
    m9["num_24fps_frames"] = total_24
    m9["hard_cut_momentum_strip"] = render_hard_cut_momentum_strip(out_dir=out_dir)
    m9["note"] = "48f @ 24fps pure hard-cut kinetic sakuga showcase (6 lead-in -> HARD CUT -> 6 arrival across 05-01b->05-02, 05-02->05-03a, 05-04a->05-04b, 05-05->05-06; zero inserted abstract transition frames)"
    return m9


def compute_cross_shot_continuity_audit(audit_all: dict) -> dict:
    """Round 12: Consolidated top-level cross-shot continuity audit summary block for `unified_audit.json`.

    Aggregates pure hard-cut lead & arrival kinetic energy, all 10 active shots' motion readability,
    zero-boiling on-2s cadence lock, exact 05-06e stillness, monotonic daylight->twilight->white-night
    emotional luma arc, zero inserted transition frames, and zero forbidden colors.
    """
    tsa = audit_all.get("temporal_stability_audit", {})
    master = audit_all.get("master_reel_05_01_to_05_06", {})
    summary = audit_all.get("summary", {})
    seq9 = audit_all.get("sequences", {}).get("seq9_sakuga_kinetic_hard_cuts", {})

    all_4_cuts_lead_and_arrival_ok = bool(
        tsa.get("all_4_cuts_lead_energy_ok", False)
        and tsa.get("all_4_cuts_kinetic_arrival_ok", False)
    )
    psmr = tsa.get("per_shot_motion_readability", {})
    all_10_active_shots_readable_ok = bool(
        psmr.get("all_active_shots_readable_ok", False)
        and len(psmr.get("shots", [])) >= 10
    )
    zero_boiling_ok = bool(
        tsa.get("zero_boiling_on2s_audit", {}).get("zero_boiling_ok", False)
    )
    shot_05_06e_exact_stillness_ok = bool(
        tsa.get("shot_05_06e_stillness", {}).get("exact_stillness_ok", False)
        and float(tsa.get("shot_05_06e_stillness", {}).get("max_abs_diff", 1.0)) == 0.0
    )
    emotional_arc_luma_monotonic_day_to_night = bool(
        master.get("emotional_arc_luma_monotonic_day_to_night", False)
    )
    inserted_transition_frames = int(
        master.get("inserted_transition_frames", seq9.get("inserted_transition_frames", -1))
    )
    inserted_transition_frames_zero_ok = bool(
        inserted_transition_frames == 0
        and int(seq9.get("inserted_transition_frames", 0)) == 0
    )
    total_forbidden_color_warnings = int(summary.get("total_forbidden_color_warnings", -1))
    zero_forbidden_colors_ok = bool(total_forbidden_color_warnings == 0)

    # Round 17: Full 9-sequence + 112f Master Reel audit gate verifying zero forbidden colors & clean DR lift
    expected_9_seqs = (
        "seq1_05_01ab_opening_skim",
        "seq2_05_02_rolling_sky",
        "seq3_upward_grass_and_white_night",
        "seq4_real_footage_post_compositor",
        "seq5_05_03a_meadow_chorus",
        "seq6_05_04b_and_05_06_finale",
        "seq7_05_03b_and_05_04a_overhead_pullback",
        "seq8_05_05_twilight_to_white_night",
        "seq9_sakuga_kinetic_hard_cuts",
    )
    seqs = audit_all.get("sequences", {})
    all_9_present = all(k in seqs for k in expected_9_seqs)
    if all_9_present:
        seq_warns_ok = all(
            int(seqs[k].get("forbidden_color_warnings", -1)) == 0
            and bool(seqs[k].get("all_palette_ok", False))
            for k in expected_9_seqs
        )
        seq_dr_vals = [float(seqs[k].get("dynamic_range_after_p95_p05", 0.0)) for k in expected_9_seqs]
        seq_dr_gains = [float(seqs[k].get("dynamic_range_gain_pct", -999.0)) for k in expected_9_seqs]
        mean_dr_gain = sum(seq_dr_gains) / float(len(seq_dr_gains))
        positive_dr_count = sum(1 for g in seq_dr_gains if g > 0.0)
        seq_dr_ok = bool(
            all(v >= 0.28 for v in seq_dr_vals)
            and mean_dr_gain >= 10.0
            and positive_dr_count >= 8
        )
    else:
        seq_warns_ok = False
        seq_dr_ok = False
    master_112f_ok = bool(
        int(master.get("num_24fps_frames", 0)) == 112
        and int(master.get("forbidden_color_warnings", -1)) == 0
        and bool(master.get("all_palette_ok", False))
    )
    all_9_sequences_audit_ok = bool(all_9_present and seq_warns_ok and seq_dr_ok and master_112f_ok)

    all_continuity_checks_ok = bool(
        all_4_cuts_lead_and_arrival_ok
        and all_10_active_shots_readable_ok
        and zero_boiling_ok
        and shot_05_06e_exact_stillness_ok
        and emotional_arc_luma_monotonic_day_to_night
        and inserted_transition_frames_zero_ok
        and zero_forbidden_colors_ok
        and all_9_sequences_audit_ok
    )
    return {
        "all_4_cuts_lead_and_arrival_ok": all_4_cuts_lead_and_arrival_ok,
        "all_10_active_shots_readable_ok": all_10_active_shots_readable_ok,
        "zero_boiling_ok": zero_boiling_ok,
        "shot_05_06e_exact_stillness_ok": shot_05_06e_exact_stillness_ok,
        "emotional_arc_luma_monotonic_day_to_night": emotional_arc_luma_monotonic_day_to_night,
        "inserted_transition_frames": inserted_transition_frames,
        "total_forbidden_color_warnings": total_forbidden_color_warnings,
        "all_9_sequences_audit_ok": all_9_sequences_audit_ok,
        "all_continuity_checks_ok": all_continuity_checks_ok,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-dir", required=True, help="Path to isolated main git worktree")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only-seq3", action="store_true", help="Regenerate only Seq 3 and merge into unified_audit.json")
    ap.add_argument("--only-round3", action="store_true", help="Regenerate Seq 4 (refined) + Seq 5 (05-03a chorus) and merge into unified_audit.json")
    ap.add_argument("--only-round4", action="store_true", help="Regenerate Seq 5 (05-03a sculpted character) + Seq 6 (05-04b & 05-06 finale) and merge into unified_audit.json")
    ap.add_argument("--only-round5", action="store_true", help="Regenerate Seq 4 + Seq 5 (organic curved hairline) + Seq 6 (velocity-coupled impasto) and merge into unified_audit.json")
    ap.add_argument("--only-round6", action="store_true", help="Regenerate Seq 5 (clean rooted bangs) + Seq 7 (05-03b & 05-04a overhead/pull-back) and merge into unified_audit.json")
    ap.add_argument("--only-round7", action="store_true", help="Regenerate Seq 4 + Seq 6 + Seq 7 (Round 7 overhead figure/meadow integration & gouache highlight roll-off) and merge into unified_audit.json")
    ap.add_argument("--only-round8", action="store_true", help="Regenerate Seq 7 (05-04a shadow hollow brushwork) + Seq 8 (05-05 -> 05-06 twilight-to-white-night) and merge into unified_audit.json")
    ap.add_argument("--only-round9", action="store_true", help="Regenerate Seq 8 (05-05b botanical petal veining & twilight-to-white-night cohesion) and merge into unified_audit.json")
    ap.add_argument("--only-round10", action="store_true", help="Regenerate Seq 2 (05-02 rolling cloud-sea lighting drama + macro200) & assemble 05-01->05-06 Master Showcase Reel")
    ap.add_argument("--only-round11", action="store_true", help="Regenerate Seq 6 (05-04b volumetric cloud plume & backlit finger rim + macro200) & re-assemble 05-01->05-06 Master Showcase Reel")
    ap.add_argument("--only-round12", action="store_true", help="Regenerate Seq 6 (05-06 white-night particle edges & moonlit veils), Seq 7 (05-03b woven straw hat & linen skirt creases) & re-assemble 05-01->05-06 Master Showcase Reel")
    ap.add_argument("--only-round13", action="store_true", help="Regenerate Seq 1 (05-01ab volumetric cumulus), Seq 5 (05-03a volumetric cumulus + dress fold contrast & meadow bounce) & re-assemble 05-01->05-06 Master Showcase Reel")
    ap.add_argument("--only-round14", action="store_true", help="Regenerate Seq 1 (05-01ab hill-crest morning haze & backlit glints), Seq 5 (05-03a dry-brush silhouette feathering & backlit grass-tip overlap) & re-assemble 05-01->05-06 Master Showcase Reel")
    ap.add_argument("--only-round15", action="store_true", help="Regenerate Seq 4 (auto-routed cut-aware presets), Seq 8 (05-05a twilight backlit amber grass rims & petal micro-glow) & re-assemble 05-01->05-06 Master Showcase Reel")
    ap.add_argument("--only-round16", action="store_true", help="Regenerate Seq 1, Seq 3, Seq 4 (05-03a clean horizon sky), Seq 5 & re-assemble 05-01->05-06 Master Showcase Reel (R1-16)")
    ap.add_argument("--only-round17", action="store_true", help="Regenerate Seq 1 (05-01 grass wave hierarchy), Seq 2 (05-02 kinetic whip-pan wakes), Seq 7 (05-03b->05-04a ascent periphery), Seq 8 (05-05a->05-05b rack-focus) & Master Showcase Reel (R1-17)")
    ap.add_argument("--only-round18", action="store_true", help="Regenerate Seq 1 (05-01a/b horizontal lateral skimming grass motion + preserved volumetric clouds) & Master Showcase Reel (R1-18)")
    ap.add_argument("--only-round19", action="store_true", help="Regenerate Seq 1 (05-01a restored upright grass looking up + 05-01b horizontal lateral skimming grass) & Master Showcase Reel (R1-19)")
    ap.add_argument("--only-sakuga", action="store_true", help="Regenerate Seq 1, Seq 2, Seq 7 (sakuga camera tension), Seq 9 (sakuga + 4 abstract transitions) & Master Showcase Reel")
    ap.add_argument("--only-sakuga-r2", action="store_true", help="Regenerate Seq 5 (05-03a), Seq 6 (05-04b & 05-06), Seq 7 (05-03b & 05-04a), Seq 9 (asymmetrical abstract transitions) & Master Showcase Reel")
    ap.add_argument("--only-sakuga-r3", action="store_true", help="Regenerate Seq 1 (05-01a/b), Seq 2 (05-02), Seq 6 (05-04b ROI seam fix & 05-06 sky), Seq 8 (05-05a/b sky & petal) & Master Showcase Reel")
    ap.add_argument("--only-sakuga-r4", action="store_true", help="Regenerate Seq 9 (pure hard-cut kinetic sakuga showcase) & 112f pure hard-cut Master Showcase Reel")
    ap.add_argument("--only-sakuga-r5", action="store_true", help="Regenerate Seq 1, Seq 2, Seq 5, Seq 6, Seq 7, Seq 8, Seq 9 & 112f pure hard-cut Master Showcase Reel (Round 5)")
    ap.add_argument("--only-sakuga-r6", action="store_true", help="Regenerate Seq 1, Seq 5, Seq 6, Seq 7, Seq 8, Seq 9, hard_cut_momentum_strip.png & 112f pure hard-cut Master Showcase Reel (Round 6)")
    ap.add_argument("--only-sakuga-r7", action="store_true", help="Regenerate Seq 1, Seq 2, Seq 5, Seq 6, Seq 7, Seq 8, Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit & 112f pure hard-cut Master Showcase Reel (Round 7)")
    ap.add_argument("--only-sakuga-r8", action="store_true", help="Regenerate Seq 5, Seq 6, Seq 7, Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit & 112f pure hard-cut Master Showcase Reel (Round 8)")
    ap.add_argument("--only-sakuga-r9", action="store_true", help="Regenerate Seq 1, Seq 2, Seq 7, Seq 8, Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit (with per_shot_motion_readability) & 112f pure hard-cut Master Showcase Reel (Round 9)")
    ap.add_argument("--only-sakuga-r10", action="store_true", help="Regenerate Seq 7, Seq 8, Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit (with 05-05b >= 3 active transitions) & 112f pure hard-cut Master Showcase Reel (Round 10)")
    ap.add_argument("--only-sakuga-r11", action="store_true", help="Regenerate Seq 6, Seq 8, Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit (with all_4_cuts_lead_energy_ok) & 112f pure hard-cut Master Showcase Reel (Round 11)")
    ap.add_argument("--only-sakuga-r12", action="store_true", help="Regenerate Seq 2, Seq 5, Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 12)")
    ap.add_argument("--only-sakuga-r13", action="store_true", help="Regenerate Seq 1, Seq 8, Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 13)")
    ap.add_argument("--only-sakuga-r14", action="store_true", help="Regenerate Seq 2 (05-02 rounded-blocky clouds), Seq 6 (05-04b curved organic framing grass), Seq 8 (05-05a rounded-blocky lone twilight cloud), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 14)")
    ap.add_argument("--only-sakuga-r15", action="store_true", help="Regenerate Seq 4 (05-03a/b real-footage post-compositor parity), Seq 6 (05-04b clean lower-center sky inpaint & rounded-blocky upper-right corner cloud), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 15)")
    ap.add_argument("--only-sakuga-r16", action="store_true", help="Regenerate Seq 3 (unified Round 12-15 gouache craft for sky1_grass & sky5_ink), Seq 4 (tightened 05-03a top-left rounded-blocky cloud aspect ratio), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 16)")
    ap.add_argument("--only-sakuga-r17", action="store_true", help="Regenerate Seq 7 (05-04a trouser-edge emboss cleanup & broad-brush shadow hollow + 05-03b living-breeze cloud-dapple & ribbon flutter), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit (all_9_sequences_audit_ok) & 112f pure hard-cut Master Showcase Reel (Round 17)")
    ap.add_argument("--only-sakuga-r18", action="store_true", help="Regenerate Seq 4 (05-03b real-footage parity), Seq 7 (05-03b & 05-04a unmistakable 24fps travelling meadow wind-wave flow), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 18)")
    ap.add_argument("--only-sakuga-r19", action="store_true", help="Regenerate Seq 4, Seq 7 (organic non-periodic gust envelopes, flowing grass streamlines & 05-04a shadow-hollow protection), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 19)")
    ap.add_argument("--only-sakuga-r20", action="store_true", help="Regenerate Seq 4, Seq 5 (05-03a towering foreground grass, bold clouds & wildflowers), Seq 7 (05-03b & 05-04a full-opacity gouache rebuild, zero wire hooks, zero zebra stripes), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 20)")
    ap.add_argument("--only-sakuga-r21", action="store_true", help="Regenerate Seq 1 (05-01a/b), Seq 2 (05-02), Seq 6 (05-04b backlit hand/cuff/plume/grass), Seq 8 (05-05b Prussian-navy vortex & cupped petal), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 21)")
    ap.add_argument("--only-sakuga-r22", action="store_true", help="Regenerate Seq 4 (real-footage parity), Seq 6 (05-04b backlit palm glow & cohesive cloud plume + 05-06a..e white-night gouache overhaul), Seq 8 (05-05b continuous velvety vortex sweeps + 05-06a), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 22)")
    ap.add_argument("--r22-stage", choices=("all", "1", "2"), default="all", help="Optional split stage for --only-sakuga-r22: 1=Seq4+Seq6, 2=Seq8+Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r23", action="store_true", help="Regenerate Seq 5 (05-03a dedicated 3-tier botanical cantilever grass & 12fps wind physics), Seq 4 (05-03a real-footage parity), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 23)")
    ap.add_argument("--only-sakuga-r24", action="store_true", help="Regenerate Seq 5 (05-03a broad flat-brush foreground reeds, far-left drooping hero reeds & graceful anime reclining Amy silhouette), Seq 4 (05-03a real-footage parity), Seq 9, hard_cut_momentum_strip.png, temporal_stability_audit, cross_shot_continuity_audit & 112f pure hard-cut Master Showcase Reel (Round 24)")
    ap.add_argument("--only-sakuga-r25", action="store_true", help="Regenerate Seq 5 (05-03a serene upturned oval face & asymmetric crossing reeds), Seq 7 (05-03b + 05-04a relaxed grass-tucked lying boy), Seq 4 (05-03a real-footage parity), Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 25)")
    ap.add_argument("--r25-stage", choices=("all", "1", "2"), default="all", help="Optional split stage for --only-sakuga-r25: 1=Seq4+Seq5, 2=Seq7+Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r26", action="store_true", help="Regenerate Seq 5 (05-03a painterly hog-bristle gouache grass rebuild, branching left reed stalks, warm golden-olive tapestry, refined Amy neck/head & fuller cumulus clouds), Seq 4 (05-03a real-footage parity), Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 26)")
    ap.add_argument("--r26-stage", choices=("all", "1", "2"), default="all", help="Optional split stage for --only-sakuga-r26: 1=Seq4+Seq5, 2=Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r27", action="store_true", help="Regenerate Seq 5 (05-03a ~1.6x bolder branching reed leaves, luminous golden-ochre meadow & right bank, 14-deg reclining Amy posture with tucked neck & +20%% larger oval head), Seq 4 (05-03a real-footage parity), Seq 7 (05-04a relaxed outer forearm/hand silhouette), Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 27)")
    ap.add_argument("--r27-stage", choices=("all", "1", "2"), default="all", help="Optional split stage for --only-sakuga-r27: 1=Seq4+Seq5, 2=Seq7+Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r28", action="store_true", help="Regenerate Seq 1 (05-01a lush broad-brush framing grass & sculptural cumulus), Seq 2 (05-02 lush perimeter grass & sculptural cumulus), Seq 4 & Seq 5 (05-03a tucked curved neck macro polish), Seq 7 (05-04a earthy olive-ochre meadow, recognizable human shadow hollow & halo-free A-stance boy), Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 28)")
    ap.add_argument("--r28-stage", choices=("all", "1", "2", "3"), default="all", help="Optional split stage for --only-sakuga-r28: 1=Seq1+Seq2, 2=Seq4+Seq5, 3=Seq7+Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r29", action="store_true", help="Regenerate Seq 4 (05-03b real-footage parity), Seq 6 (05-04b broad-brush golden-olive arching reeds & fanning billowing cloud plume), Seq 7 (05-03b earthy olive-ochre meadow & softer periwinkle linen skirt), Seq 8 (05-05b tilted cupped crescent-teardrop petal & seamless velvety Prussian-navy vortex), Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 29)")
    ap.add_argument("--r29-stage", choices=("all", "1", "2", "3"), default="all", help="Optional split stage for --only-sakuga-r29: 1=Seq4+Seq6, 2=Seq7+Seq8, 3=Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r30", action="store_true", help="Regenerate Seq 4, Seq 6 (05-04b tall arching framing grass & seamless cloud plume), Seq 7 (05-03b chunky meadow slabs & warm cream-ochre hat crown), Seq 8 (05-05a broad-brush twilight grass & 05-05b ring-free vortex + silky S-curve petal), Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 30)")
    ap.add_argument("--r30-stage", choices=("all", "1", "2", "3"), default="all", help="Optional split stage for --only-sakuga-r30: 1=Seq4+Seq6, 2=Seq7+Seq8, 3=Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r31", action="store_true", help="Regenerate Seq 4, Seq 6 (05-04b seamless tapered dark-olive framing grass & sculptural cloud plume), Seq 8 (05-05a tapered pointed twilight grass + clean f=4 mid-twilight & 05-05b boat/crescent petal + tactile hog-bristle vortex), Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 31)")
    ap.add_argument("--r31-stage", choices=("all", "1", "2", "3"), default="all", help="Optional split stage for --only-sakuga-r31: 1=Seq4+Seq6, 2=Seq8, 3=Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r32", action="store_true", help="Regenerate Seq 1 (05-01a tall sweeping pointed flank framing grass & sculptural multi-tiered diagonally-banked gouache cumulus), Seq 6, Seq 8 (05-05a clean mid-twilight f=4 cloud underside & 05-05b silky zero-mottle crescent petal), Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 32)")
    ap.add_argument("--r32-stage", choices=("all", "1", "2", "3"), default="all", help="Optional split stage for --only-sakuga-r32: 1=Seq1, 2=Seq6+Seq8, 3=Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r33", action="store_true", help="Regenerate Seq 2 (05-02 earthy tapered grass parity & properly lit cumulus vortex), Seq 6 (05-04b painterly cuff & foreground grass depth overlap), Seq 7 (05-03b organic billowing linen skirt folds & chunky gouache meadow slabs), Seq 4, Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 33)")
    ap.add_argument("--r33-stage", choices=("all", "1", "2", "3"), default="all", help="Optional split stage for --only-sakuga-r33: 1=Seq2, 2=Seq6+Seq7, 3=Seq4+Seq9+MasterReel")
    ap.add_argument("--only-sakuga-r34", action="store_true", help="Regenerate Seq 6 (05-06b legacy center blue blob suppression), Seq 7 (05-03b broad flat-brush meadow slabs & crisp warm hat rim + 05-04a broad pullback patches & halo-free hollow edge), Seq 4, Seq 9, hard_cut_momentum_strip.png & 112f Master Showcase Reel (Round 34)")
    ap.add_argument("--r34-stage", choices=("all", "1", "2"), default="all", help="Optional split stage for --only-sakuga-r34: 1=Seq6+Seq7, 2=Seq4+Seq9+MasterReel")
    ap.add_argument("--only-seq7", action="store_true", help="Regenerate only Seq 7 (05-03b & 05-04a) and merge into unified_audit.json")
    ap.add_argument("--only-seq5", action="store_true", help="Regenerate only Seq 5 (05-03a) and merge into unified_audit.json")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    W, H = args.width, args.height

    audit_path = os.path.join(OUT_DIR, "unified_audit.json")
    if (args.only_seq3 or args.only_round3 or args.only_round4 or args.only_round5 or args.only_round6 or args.only_round7 or args.only_round8 or args.only_round9 or args.only_round10 or args.only_round11 or args.only_round12 or args.only_round13 or args.only_round14 or args.only_round15 or args.only_round16 or args.only_round17 or args.only_round18 or args.only_round19 or args.only_sakuga or args.only_sakuga_r2 or args.only_sakuga_r3 or args.only_sakuga_r4 or args.only_sakuga_r5 or args.only_sakuga_r6 or args.only_sakuga_r7 or args.only_sakuga_r8 or args.only_sakuga_r9 or args.only_sakuga_r10 or args.only_sakuga_r11 or args.only_sakuga_r12 or args.only_sakuga_r13 or args.only_sakuga_r14 or args.only_sakuga_r15 or args.only_sakuga_r16 or args.only_sakuga_r17 or args.only_sakuga_r18 or args.only_sakuga_r19 or args.only_sakuga_r20 or args.only_sakuga_r21 or args.only_sakuga_r22 or args.only_sakuga_r23 or args.only_sakuga_r24 or args.only_sakuga_r25 or args.only_sakuga_r26 or args.only_sakuga_r27 or args.only_sakuga_r28 or args.only_sakuga_r29 or args.only_sakuga_r30 or args.only_sakuga_r31 or args.only_sakuga_r32 or args.only_sakuga_r33 or args.only_sakuga_r34 or args.only_seq7 or args.only_seq5) and os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as f:
            audit_all = json.load(f)
    else:
        audit_all = {"resolution": [W, H], "sequences": {}}

    with tempfile.TemporaryDirectory(prefix="main_baseline_frames_") as tmp_before:
        if not (args.only_round3 or args.only_round4 or args.only_round5 or args.only_round6 or args.only_round7 or args.only_round8 or args.only_round9 or args.only_round11 or args.only_round12 or args.only_round15 or args.only_sakuga_r2 or args.only_sakuga_r4 or args.only_sakuga_r8 or args.only_sakuga_r10 or args.only_sakuga_r11 or args.only_sakuga_r15 or args.only_sakuga_r17 or args.only_sakuga_r18 or args.only_sakuga_r19 or args.only_sakuga_r20 or args.only_sakuga_r22 or args.only_sakuga_r23 or args.only_sakuga_r24 or args.only_sakuga_r25 or args.only_sakuga_r26 or args.only_sakuga_r27 or (args.only_sakuga_r28 and args.r28_stage in ("2", "3")) or args.only_sakuga_r29 or args.only_sakuga_r30 or args.only_sakuga_r31 or (args.only_sakuga_r32 and args.r32_stage in ("2", "3")) or (args.only_sakuga_r33 and args.r33_stage in ("2", "3")) or args.only_sakuga_r34 or args.only_seq7 or args.only_seq5):
            print(f"[1/4] Rendering TRUE main baseline frames ({W}x{H}) from {args.main_dir}...", flush=True)
            _render_main_baseline_frames(
                args.main_dir, tmp_before, W, H, args.workers,
                only_seq3=(args.only_seq3 or args.only_sakuga_r16), only_seq2=(args.only_round10 or args.only_sakuga_r12 or args.only_sakuga_r14 or args.only_sakuga_r33),
                only_seq1=(args.only_round13 or args.only_round14 or args.only_round18 or args.only_round19 or args.only_sakuga_r6 or args.only_sakuga_r13 or args.only_sakuga_r32),
                only_seq1_and_seq3=args.only_round16,
                only_seq1_and_seq2=(args.only_round17 or args.only_sakuga or args.only_sakuga_r3 or args.only_sakuga_r5 or args.only_sakuga_r7 or args.only_sakuga_r9 or args.only_sakuga_r21 or args.only_sakuga_r28),
            )

            print(f"[2/4] Rendering Unified Bold 1+3 frames ({W}x{H})...", flush=True)
            _get_worker_brushes()
            jobs = []
            if args.only_round13 or args.only_round14 or args.only_round18 or args.only_round19 or args.only_sakuga_r6 or args.only_sakuga_r13 or args.only_sakuga_r32:
                for slot in range(11):
                    jobs.append(("seq1", slot, "05-01a", slot * 2, slot, W, H))
                for slot in range(22):
                    jobs.append(("seq1", 11 + slot, "05-01b", 22 + slot * 2, 11 + slot, W, H))
            elif args.only_round16:
                for slot in range(11):
                    jobs.append(("seq1", slot, "05-01a", slot * 2, slot, W, H))
                for slot in range(22):
                    jobs.append(("seq1", 11 + slot, "05-01b", 22 + slot * 2, 11 + slot, W, H))
                for slot in range(12):
                    jobs.append(("seq3", slot, "sky1_grass", slot * 2, 12 + slot, W, H))
                for slot in range(12):
                    jobs.append(("seq3", 12 + slot, "sky5_ink", 24 + slot * 2, 24 + slot, W, H))
            elif args.only_round17 or args.only_sakuga or args.only_sakuga_r3 or args.only_sakuga_r5 or args.only_sakuga_r7 or args.only_sakuga_r9 or args.only_sakuga_r21 or args.only_sakuga_r28:
                for slot in range(11):
                    jobs.append(("seq1", slot, "05-01a", slot * 2, slot, W, H))
                for slot in range(22):
                    jobs.append(("seq1", 11 + slot, "05-01b", 22 + slot * 2, 11 + slot, W, H))
                for slot in range(22):
                    jobs.append(("seq2", slot, "05-02", 88 + slot * 2, 44 + slot, W, H))
            elif args.only_round10 or args.only_sakuga_r12 or args.only_sakuga_r14 or args.only_sakuga_r33:
                for slot in range(22):
                    jobs.append(("seq2", slot, "05-02", 88 + slot * 2, 44 + slot, W, H))
            else:
                if not (args.only_seq3 or args.only_sakuga_r16):
                    for slot in range(11):
                        jobs.append(("seq1", slot, "05-01a", slot * 2, slot, W, H))
                    for slot in range(22):
                        jobs.append(("seq1", 11 + slot, "05-01b", 22 + slot * 2, 11 + slot, W, H))
                    for slot in range(22):
                        jobs.append(("seq2", slot, "05-02", 88 + slot * 2, 44 + slot, W, H))
                for slot in range(12):
                    jobs.append(("seq3", slot, "sky1_grass", slot * 2, 12 + slot, W, H))
                for slot in range(12):
                    jobs.append(("seq3", 12 + slot, "sky5_ink", 24 + slot * 2, 24 + slot, W, H))

            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                results = list(ex.map(_render_after_job, jobs))

            by_seq = {"seq1": [], "seq2": [], "seq3": []}
            for r in results:
                by_seq[r[0]].append(r)
            for k in by_seq:
                by_seq[k].sort(key=lambda x: x[1])

            seq_meta = [
                ("seq1", "seq1_05_01ab_opening_skim", "Seq 1: 05-01a + 05-01b Opening Sky-to-Meadow Skim"),
                ("seq2", "seq2_05_02_rolling_sky", "Seq 2: 05-02 Rolling Cloud-Sea + Backlit Curved Grass"),
                ("seq3", "seq3_upward_grass_and_white_night", "Seq 3: Upward Backlit Grass (Sky 1) & White-Night Ink (Sky 5)"),
            ]
            if args.only_seq3 or args.only_sakuga_r16:
                seq_meta = [m for m in seq_meta if m[0] == "seq3"]
            elif args.only_round10 or args.only_sakuga_r12 or args.only_sakuga_r14:
                seq_meta = [m for m in seq_meta if m[0] == "seq2"]
            elif args.only_round13 or args.only_round14 or args.only_round18 or args.only_round19 or args.only_sakuga_r6 or args.only_sakuga_r13 or args.only_sakuga_r32:
                seq_meta = [m for m in seq_meta if m[0] == "seq1"]
            elif args.only_round16:
                seq_meta = [m for m in seq_meta if m[0] in ("seq1", "seq3")]
            elif args.only_round17 or args.only_sakuga or args.only_sakuga_r3 or args.only_sakuga_r5 or args.only_sakuga_r7 or args.only_sakuga_r9 or args.only_sakuga_r21 or args.only_sakuga_r28:
                seq_meta = [m for m in seq_meta if m[0] in ("seq1", "seq2")]

            print("[3/4] Encoding 24fps MP4s, 960px WebP/GIF previews & filmstrips...", flush=True)
            for seq_key, stem, label in seq_meta:
                items = by_seq[seq_key]
                if not items:
                    continue
                total_24 = len(items) * 2
                sbs_12 = []
                sbs_24 = []
                pairs = []
                b_list, a_list, aud_list, pi_list = [], [], [], []
                for idx, (sid, slot, shot_id, f24_idx, cf12, img_a, aud_a, pinfo) in enumerate(items):
                    img_b = np.array(Image.open(os.path.join(tmp_before, f"{sid}_{slot:03d}.png")).convert("RGB"))
                    b_list.append(img_b)
                    a_list.append(img_a)
                    aud_list.append(aud_a)
                    pi_list.append(pinfo)
                    pairs.append((shot_id, img_b, img_a))
                    f_even = _compose_sbs_frame(img_b, img_a, label, shot_id, idx * 2 + 1, total_24, idx + 1)
                    f_odd = _compose_sbs_frame(img_b, img_a, label, shot_id, idx * 2 + 2, total_24, idx + 1)
                    sbs_12.append(f_even)
                    sbs_24.extend([f_even, f_odd])

                mp4_p = os.path.join(OUT_DIR, f"{stem}_before_after_24fps.mp4")
                webp_p = os.path.join(OUT_DIR, f"{stem}_before_after.webp")
                gif_p = os.path.join(OUT_DIR, f"{stem}_before_after.gif")
                fs_p = os.path.join(OUT_DIR, f"{stem}_filmstrip.png")
                _encode_mp4_24fps(sbs_24, mp4_p)
                _encode_webp_and_gif(sbs_12, webp_p, gif_p, target_w=960)
                _save_filmstrip(pairs, label, fs_p)
                if seq_key == "seq1":
                    _save_macro200_sheet(
                        pairs, label, os.path.join(OUT_DIR, f"{stem}_macro200.png"),
                        crop_centers=[(0.52, 0.34), (0.64, 0.24), (0.52, 0.42), (0.50, 0.66)],
                    )
                elif seq_key == "seq2":
                    _save_macro200_sheet(
                        pairs, label, os.path.join(OUT_DIR, f"{stem}_macro200.png"),
                        crop_centers=[(0.62, 0.56), (0.56, 0.48), (0.48, 0.34), (0.52, 0.32)],
                    )

                m = _compute_seq_metrics(b_list, a_list, aud_list, pi_list)
                if seq_key == "seq3":
                    m["note"] = "Includes 1 intentional cut between Sky 1 daylight (slots 0..11) and Sky 5 white_night (slots 12..23)"
                audit_all["sequences"][stem] = m
                print(f"  -> {stem}: MAE={m['mean_before_vs_after_mae']} DR={m['dynamic_range_before_p95_p05']}->{m['dynamic_range_after_p95_p05']} (+{m['dynamic_range_gain_pct']}%) warnings={m['forbidden_color_warnings']}", flush=True)

        # Seq 4: Real footage TRUE Thick-Paint Impasto Brushwork Showcase (Round 15: Cut-Aware Auto-Routed Rounds 7-15 Presets!)
        real_mp4 = os.path.join(ROOT, "best", "chorus1_meadow_selfiter_1280x720_24fps.mp4")
        if (not args.only_seq3) and (not args.only_round4) and (not args.only_round6) and (not args.only_round8) and (not args.only_round9) and (not args.only_round10) and (not args.only_round11) and (not args.only_round12) and (not args.only_round13) and (not args.only_round14) and (not args.only_round17) and (not args.only_round18) and (not args.only_round19) and (not args.only_sakuga) and (not args.only_sakuga_r2) and (not args.only_sakuga_r3) and (not args.only_sakuga_r4) and (not args.only_sakuga_r5) and (not args.only_sakuga_r6) and (not args.only_sakuga_r7) and (not args.only_sakuga_r8) and (not args.only_sakuga_r9) and (not args.only_sakuga_r10) and (not args.only_sakuga_r11) and (not args.only_sakuga_r12) and (not args.only_sakuga_r13) and (not args.only_sakuga_r14) and (not args.only_sakuga_r17) and (not args.only_sakuga_r21) and (not (args.only_sakuga_r22 and args.r22_stage == "2")) and (not (args.only_sakuga_r25 and args.r25_stage == "2")) and (not (args.only_sakuga_r26 and args.r26_stage == "2")) and (not (args.only_sakuga_r27 and args.r27_stage == "2")) and (not (args.only_sakuga_r28 and args.r28_stage in ("1", "3"))) and (not (args.only_sakuga_r29 and args.r29_stage in ("2", "3"))) and (not (args.only_sakuga_r30 and args.r30_stage in ("2", "3"))) and (not (args.only_sakuga_r31 and args.r31_stage in ("2", "3"))) and (not args.only_sakuga_r32) and (not (args.only_sakuga_r33 and args.r33_stage in ("1", "2"))) and (not (args.only_sakuga_r34 and args.r34_stage == "1")) and (not args.only_seq7) and (not args.only_seq5) and os.path.exists(real_mp4):
            import compositor as comp_mod
            import timeline_24fps as tl24
            print("[4/5] Rendering Seq 4: Real Footage Thick-Paint Impasto (Cut-Aware Auto-Routed Presets + Optical-Flow Advection)...", flush=True)
            idx_day = list(range(140, 164, 2))
            idx_night = list(range(560, 584, 2))
            all_idx4 = idx_day + idx_night
            raw_frames = _extract_video_frames(real_mp4, all_idx4)

            # Precompute smooth cumulative optical-flow field per shot (auto-resets cleanly on shot cut!)
            H4, W4 = raw_frames[0].shape[:2]
            cum_u = np.zeros((H4, W4), dtype=np.float32)
            cum_v = np.zeros((H4, W4), dtype=np.float32)
            flow_list = [(cum_u.copy(), cum_v.copy())]
            for idx in range(1, len(raw_frames)):
                prev_f = raw_frames[idx - 1].astype(np.float32) / 255.0
                curr_f = raw_frames[idx].astype(np.float32) / 255.0
                du, dv, is_cut = imp_eng.estimate_coarse_optical_flow(prev_f, curr_f, max_disp_px=14.0)
                if is_cut:
                    cum_u[:] = 0.0
                    cum_v[:] = 0.0
                else:
                    # Gentle spring damping keeps accumulated displacement bounded and smooth
                    cum_u = cum_u * 0.88 + du
                    cum_v = cum_v * 0.88 + dv
                flow_list.append((cum_u.copy(), cum_v.copy()))

            cfg_base = ppost.get_preset("impasto_brushwork")
            jobs4 = []
            shot_tags4 = []
            prev_sid4 = None
            for idx, (f24_4, fb) in enumerate(zip(all_idx4, raw_frames)):
                rec4 = tl24.get_shot_record_24(f24_4)
                sid4, sgrp4, f0_4, f1_4, _, smode4, _, _ = rec4
                s_info4 = {
                    "shot_id": sid4,
                    "shot": sgrp4,
                    "special_mode": smode4,
                    "local_f24": f24_4 - f0_4,
                    "shot_len_24": max(1, f1_4 - f0_4),
                }
                is_cut4 = (prev_sid4 is not None and sid4 != prev_sid4) or (idx == 0)
                prev_sid4 = sid4
                cfg4 = comp_mod.compute_cut_aware_post_cfg(cfg_base, s_info4, is_cut_start=is_cut4)
                cfg4_dict = {**cfg4.to_dict(), "paper_hold_cadence": 2}
                shot_tags4.append(f"{sid4} ({'daylight_meadow' if idx < len(idx_day) else 'white_night'})")
                jobs4.append((idx, fb, cfg4_dict, flow_list[idx]))

            with ProcessPoolExecutor(max_workers=args.workers) as ex4:
                res4 = sorted(ex4.map(_seq4_impasto_worker, jobs4), key=lambda x: x[0])

            sbs_12, sbs_24, pairs = [], [], []
            b_list, a_list, aud_list, pi_list = [], [], [], []
            label4 = "Seq 4: Real Footage Thick-Paint Impasto (Cut-Aware Auto-Routed R7-15 Presets)"
            total_24 = len(raw_frames) * 2
            for idx, fa, pinfo in res4:
                fb = raw_frames[idx]
                shot_tag = shot_tags4[idx]
                b_list.append(fb)
                a_list.append(fa)
                aud_list.append(pinfo["palette_audit"])
                pi_list.append(pinfo)
                pairs.append((shot_tag, fb, fa))
                f_even = _compose_sbs_frame(fb, fa, label4, shot_tag, idx * 2 + 1, total_24, idx + 1)
                f_odd = _compose_sbs_frame(fb, fa, label4, shot_tag, idx * 2 + 2, total_24, idx + 1)
                sbs_12.append(f_even)
                sbs_24.extend([f_even, f_odd])

            stem4 = "seq4_real_footage_post_compositor"
            _encode_mp4_24fps(sbs_24, os.path.join(OUT_DIR, f"{stem4}_before_after_24fps.mp4"))
            _encode_webp_and_gif(sbs_12, os.path.join(OUT_DIR, f"{stem4}_before_after.webp"), os.path.join(OUT_DIR, f"{stem4}_before_after.gif"), target_w=960)
            _save_filmstrip(pairs, label4, os.path.join(OUT_DIR, f"{stem4}_filmstrip.png"))
            _save_macro200_sheet(
                pairs, label4, os.path.join(OUT_DIR, f"{stem4}_macro200.png"),
                crop_centers=[(0.50, 0.22), (0.42, 0.52), (0.50, 0.55), (0.50, 0.55)],
            )
            m4 = _compute_seq_metrics(b_list, a_list, aud_list, pi_list)
            m4["note"] = "Cut-aware auto-routed Rounds 7-15 presets across 05-03a (slots 0..7), 05-03b (slots 8..11), and 05-06a white_night (slots 12..23)"
            audit_all["sequences"][stem4] = m4
            print(f"  -> {stem4}: MAE={m4['mean_before_vs_after_mae']} DR={m4['dynamic_range_before_p95_p05']}->{m4['dynamic_range_after_p95_p05']} (+{m4['dynamic_range_gain_pct']}%) warnings={m4['forbidden_color_warnings']}", flush=True)

        # Seq 5: Shot 05-03a Chorus Meadow + Amy + Hero Petal (Round 3 Chorus Expansion, 24f @ 24fps on-3s!)
        if (not args.only_seq3) and (not args.only_round7) and (not args.only_round8) and (not args.only_round9) and (not args.only_round10) and (not args.only_round11) and (not args.only_round12) and (not args.only_round15) and (not args.only_round17) and (not args.only_round18) and (not args.only_round19) and (not args.only_sakuga) and (not args.only_sakuga_r3) and (not args.only_sakuga_r4) and (not args.only_sakuga_r9) and (not args.only_sakuga_r10) and (not args.only_sakuga_r11) and (not args.only_sakuga_r13) and (not args.only_sakuga_r14) and (not args.only_sakuga_r15) and (not args.only_sakuga_r16) and (not args.only_sakuga_r17) and (not args.only_sakuga_r18) and (not args.only_sakuga_r19) and (not args.only_sakuga_r21) and (not args.only_sakuga_r22) and (not (args.only_sakuga_r25 and args.r25_stage == "2")) and (not (args.only_sakuga_r26 and args.r26_stage == "2")) and (not (args.only_sakuga_r27 and args.r27_stage == "2")) and (not (args.only_sakuga_r28 and args.r28_stage in ("1", "3"))) and (not args.only_sakuga_r29) and (not args.only_sakuga_r30) and (not args.only_sakuga_r31) and (not args.only_sakuga_r32) and (not args.only_sakuga_r33) and (not args.only_sakuga_r34) and (not args.only_seq7):
            print("[5/5] Rendering Seq 5: Shot 05-03a Chorus Meadow Impasto & Multi-Harmonic Breeze...", flush=True)
            _render_seq5_05_03a_main_baseline(args.main_dir, tmp_before, W, H)
            brush_lib = _get_worker_brushes()
            base_rgb, obj_id, depth = _make_synthetic_05_03a_buffers(W, H)
            sky1 = pal.get_sky(1)
            params5 = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)
            sbs_8, sbs_24, pairs5 = [], [], []
            b5_list, a5_list, aud5_list, pi5_list = [], [], [], []
            label5 = "Seq 5: Shot 05-03a Chorus Meadow + Sculpted Painterly Character (Cloth/Hair/Rim-Light)"
            total5_24 = 24
            # Round 23: Smooth on-2s (12fps) cantilever wind-physics across the full 24f @ 24fps meadow chorus
            # (12 unique on-2s poses: f24=132, 134, 136, ..., 154, each held 2f -> clearly shows a full travelling gust!)
            seq5_schedule = [(132 + 2 * k, 2) for k in range(12)]
            f_cursor5 = 0
            for draw_i, (f24, hold_len) in enumerate(seq5_schedule):
                base_step = min(7, (f24 - 132) // 3)
                img_b = np.array(Image.open(os.path.join(tmp_before, f"seq5_{base_step:03d}.png")).convert("RGB"))
                with se.paint_physics_context(params=params5, paper_state=draw_i % 3):
                    canvas = s03a.render_05_03a_canvas(W, H, base_rgb, obj_id, depth, sky1, brush_lib, f24, se.draw_curved_stroke, se.draw_stamp)
                img_a, aud_a, pinfo = _finish_frame(
                    canvas, params5, frame_idx=f24, b_state=draw_i % 3,
                    apply_post=True, sky_id=1, impasto_strength=0.44, shot_id="05-03a",
                    preserve_native_clouds=True,
                )
                b5_list.append(img_b)
                a5_list.append(img_a)
                aud5_list.append(aud_a)
                pi5_list.append(pinfo)
                pairs5.append(("05-03a", img_b, img_a))
                for hold_i in range(hold_len):
                    f_cursor5 += 1
                    f_sbs = _compose_sbs_frame(img_b, img_a, label5, "05-03a", f_cursor5, total5_24, draw_i + 1)
                    sbs_24.append(f_sbs)
                    if hold_i == 0:
                        sbs_8.append(f_sbs)

            stem5 = "seq5_05_03a_meadow_chorus"
            _encode_mp4_24fps(sbs_24, os.path.join(OUT_DIR, f"{stem5}_before_after_24fps.mp4"))
            _encode_webp_and_gif(sbs_8, os.path.join(OUT_DIR, f"{stem5}_before_after.webp"), os.path.join(OUT_DIR, f"{stem5}_before_after.gif"), target_w=960)
            _save_filmstrip(pairs5, label5, os.path.join(OUT_DIR, f"{stem5}_filmstrip.png"))
            _save_macro200_sheet(
                pairs5, label5, os.path.join(OUT_DIR, f"{stem5}_macro200.png"),
                crop_centers=[(0.66, 0.76), (0.44, 0.78), (0.82, 0.16), (0.68, 0.75)],
            )
            m5 = _compute_seq_metrics(b5_list, a5_list, aud5_list, pi5_list)
            m5["num_24fps_frames"] = 24
            audit_all["sequences"][stem5] = m5
            print(f"  -> {stem5}: MAE={m5['mean_before_vs_after_mae']} DR={m5['dynamic_range_before_p95_p05']}->{m5['dynamic_range_after_p95_p05']} (+{m5['dynamic_range_gain_pct']}%) warnings={m5['forbidden_color_warnings']}", flush=True)

        # Seq 6: Shot 05-04b Backlit Hand + Shot 05-06a..e White-Night Finale Impasto Showcase (48f @ 24fps on-2s!)
        if (not args.only_seq3) and (not args.only_round3) and (not args.only_round6) and (not args.only_round8) and (not args.only_round9) and (not args.only_round10) and (not args.only_round13) and (not args.only_round14) and (not args.only_round15) and (not args.only_round16) and (not args.only_round17) and (not args.only_round18) and (not args.only_round19) and (not args.only_sakuga) and (not args.only_sakuga_r4) and (not args.only_sakuga_r9) and (not args.only_sakuga_r10) and (not args.only_sakuga_r12) and (not args.only_sakuga_r13) and (not args.only_sakuga_r16) and (not args.only_sakuga_r17) and (not args.only_sakuga_r18) and (not args.only_sakuga_r19) and (not args.only_sakuga_r20) and (not (args.only_sakuga_r22 and args.r22_stage == "2")) and (not args.only_sakuga_r23) and (not args.only_sakuga_r24) and (not args.only_sakuga_r25) and (not args.only_sakuga_r26) and (not args.only_sakuga_r27) and (not args.only_sakuga_r28) and (not (args.only_sakuga_r29 and args.r29_stage in ("2", "3"))) and (not (args.only_sakuga_r30 and args.r30_stage in ("2", "3"))) and (not (args.only_sakuga_r31 and args.r31_stage in ("2", "3"))) and (not (args.only_sakuga_r32 and args.r32_stage in ("1", "3"))) and (not (args.only_sakuga_r33 and args.r33_stage in ("1", "3"))) and (not (args.only_sakuga_r34 and args.r34_stage == "2")) and (not args.only_seq7) and (not args.only_seq5) and os.path.exists(real_mp4):
            print("[6/6] Rendering Seq 6: Shot 05-04b Backlit Hand & 05-06 White-Night Finale Impasto...", flush=True)
            idx_4b = list(range(292, 316, 2))                  # 12 unique on-2s drawings from 05-04b (arrival grass-parting + earlier backlit hand reach!)
            idx_6f = list(range(600, 616, 2)) + [648, 650, 668, 672]  # 12 unique on-2s drawings from 05-06a, 05-06b macro, 05-06e freeze
            raw_frames6 = _extract_video_frames(real_mp4, idx_4b + idx_6f)

            H6, W6 = raw_frames6[0].shape[:2]
            cum_u6 = np.zeros((H6, W6), dtype=np.float32)
            cum_v6 = np.zeros((H6, W6), dtype=np.float32)
            flow_list6 = [(cum_u6.copy(), cum_v6.copy())]
            for idx in range(1, len(raw_frames6)):
                prev_f = raw_frames6[idx - 1].astype(np.float32) / 255.0
                curr_f = raw_frames6[idx].astype(np.float32) / 255.0
                du, dv, is_cut = imp_eng.estimate_coarse_optical_flow(prev_f, curr_f, max_disp_px=14.0)
                if is_cut:
                    cum_u6[:] = 0.0
                    cum_v6[:] = 0.0
                else:
                    cum_u6 = cum_u6 * 0.88 + du
                    cum_v6 = cum_v6 * 0.88 + dv
                flow_list6.append((cum_u6.copy(), cum_v6.copy()))

            import compositor as comp_mod
            base_day6 = ppost.get_preset("impasto_daylight")
            base_night6 = ppost.get_preset("impasto_white_night")
            jobs6 = []
            for idx, fb in enumerate(raw_frames6):
                if idx < len(idx_4b):
                    s_info6 = {"shot_id": "05-04b", "special_mode": "f4b_hand_pov", "local_f24": idx * 2, "shot_len_24": 78}
                    cfg6 = comp_mod.compute_cut_aware_post_cfg(base_day6, s_info6, is_cut_start=(idx == 0))
                else:
                    loc_6 = (idx - len(idx_4b)) * 2
                    sid_6 = "05-06a" if idx < len(idx_4b) + 8 else "05-06e"
                    s_info6 = {"shot_id": sid_6, "shot": "F6", "local_f24": loc_6, "shot_len_24": 116}
                    cfg6 = comp_mod.compute_cut_aware_post_cfg(base_night6, s_info6, is_cut_start=(idx == len(idx_4b)))
                cfg6_dict = {**cfg6.to_dict(), "paper_hold_cadence": (0 if (idx >= len(idx_4b) + 8) else 2)}
                jobs6.append((idx, fb, cfg6_dict, flow_list6[idx]))
            with ProcessPoolExecutor(max_workers=args.workers) as ex6:
                res6 = sorted(ex6.map(_seq4_impasto_worker, jobs6), key=lambda x: x[0])

            sbs6_12, sbs6_24, pairs6 = [], [], []
            b6_list, a6_list, aud6_list, pi6_list = [], [], [], []
            label6 = "Seq 6: 05-04b Backlit Hand + 05-06a..e White-Night Finale (Cohesive Impasto)"
            total6_24 = len(raw_frames6) * 2
            for idx, fa, pinfo in res6:
                fb = raw_frames6[idx]
                if idx < len(idx_4b):
                    shot_tag = "05-04b"
                elif idx < len(idx_4b) + 8:
                    shot_tag = "05-06a"
                elif idx < len(idx_4b) + 10:
                    shot_tag = "05-06b"
                else:
                    shot_tag = "05-06e"
                b6_list.append(fb)
                a6_list.append(fa)
                aud6_list.append(pinfo["palette_audit"])
                pi6_list.append(pinfo)
                pairs6.append((shot_tag, fb, fa))
                f_even = _compose_sbs_frame(fb, fa, label6, shot_tag, idx * 2 + 1, total6_24, idx + 1)
                f_odd = _compose_sbs_frame(fb, fa, label6, shot_tag, idx * 2 + 2, total6_24, idx + 1)
                sbs6_12.append(f_even)
                sbs6_24.extend([f_even, f_odd])

            stem6 = "seq6_05_04b_and_05_06_finale"
            _encode_mp4_24fps(sbs6_24, os.path.join(OUT_DIR, f"{stem6}_before_after_24fps.mp4"))
            _encode_webp_and_gif(sbs6_12, os.path.join(OUT_DIR, f"{stem6}_before_after.webp"), os.path.join(OUT_DIR, f"{stem6}_before_after.gif"), target_w=960)
            _save_filmstrip(pairs6, label6, os.path.join(OUT_DIR, f"{stem6}_filmstrip.png"))
            _save_macro200_sheet(
                pairs6, label6, os.path.join(OUT_DIR, f"{stem6}_macro200.png"),
                crop_centers=[(0.42, 0.36), (0.50, 0.56), (0.50, 0.52), (0.50, 0.50)],
            )
            m6 = _compute_seq_metrics(b6_list, a6_list, aud6_list, pi6_list)
            m6["note"] = "Includes 1 intentional cut between 05-04b daylight_meadow (slots 0..11) and 05-06a/b/e white_night (slots 12..23)"
            audit_all["sequences"][stem6] = m6
            print(f"  -> {stem6}: MAE={m6['mean_before_vs_after_mae']} DR={m6['dynamic_range_before_p95_p05']}->{m6['dynamic_range_after_p95_p05']} (+{m6['dynamic_range_gain_pct']}%) warnings={m6['forbidden_color_warnings']}", flush=True)

        # Seq 7: Round 6 Overhead & Pull-Back Chorus Showcase: 05-03b (Straw Hat + Linen Skirt) + 05-04a (Vertical Ascent) (48f @ 24fps on-2s!)
        if (not args.only_seq3) and (not args.only_round3) and (not args.only_round4) and (not args.only_round9) and (not args.only_round10) and (not args.only_round11) and (not args.only_round13) and (not args.only_round14) and (not args.only_round15) and (not args.only_round16) and (not args.only_round18) and (not args.only_round19) and (not args.only_sakuga_r3) and (not args.only_sakuga_r4) and (not args.only_sakuga_r11) and (not args.only_sakuga_r12) and (not args.only_sakuga_r13) and (not args.only_sakuga_r14) and (not args.only_sakuga_r15) and (not args.only_sakuga_r16) and (not args.only_sakuga_r21) and (not args.only_sakuga_r22) and (not args.only_sakuga_r23) and (not args.only_sakuga_r24) and (not (args.only_sakuga_r25 and args.r25_stage == "1")) and (not args.only_sakuga_r26) and (not (args.only_sakuga_r27 and args.r27_stage == "1")) and (not (args.only_sakuga_r28 and args.r28_stage in ("1", "2"))) and (not (args.only_sakuga_r29 and args.r29_stage in ("1", "3"))) and (not (args.only_sakuga_r30 and args.r30_stage in ("1", "3"))) and (not args.only_sakuga_r31) and (not args.only_sakuga_r32) and (not (args.only_sakuga_r33 and args.r33_stage in ("1", "3"))) and (not (args.only_sakuga_r34 and args.r34_stage == "2")) and (not args.only_seq5) and os.path.exists(real_mp4):
            import compositor as comp_mod
            print("[7/7] Rendering Seq 7: Shot 05-03b Straw Hat/Skirt & 05-04a Overhead Ascent Impasto...", flush=True)
            idx_3b = [156, 158, 160, 162, 164, 166, 168, 170, 172, 174, 176, 176]  # 12 slots from 05-03b (straw hat + skirt + tufts)
            idx_4a = [180, 186, 192, 198, 204, 210, 216, 224, 236, 250, 264, 274]  # 12 slots reaching final-6f pullback acceleration of 05-04a
            raw_frames7 = _extract_video_frames(real_mp4, idx_3b + idx_4a)

            H7, W7 = raw_frames7[0].shape[:2]
            cum_u7 = np.zeros((H7, W7), dtype=np.float32)
            cum_v7 = np.zeros((H7, W7), dtype=np.float32)
            flow_list7 = [(cum_u7.copy(), cum_v7.copy())]
            for idx in range(1, len(raw_frames7)):
                prev_f = raw_frames7[idx - 1].astype(np.float32) / 255.0
                curr_f = raw_frames7[idx].astype(np.float32) / 255.0
                du, dv, is_cut = imp_eng.estimate_coarse_optical_flow(prev_f, curr_f, max_disp_px=14.0)
                if is_cut:
                    cum_u7[:] = 0.0
                    cum_v7[:] = 0.0
                else:
                    cum_u7 = cum_u7 * 0.88 + du
                    cum_v7 = cum_v7 * 0.88 + dv
                flow_list7.append((cum_u7.copy(), cum_v7.copy()))

            base_day7 = ppost.get_preset("impasto_daylight")
            jobs7 = []
            for idx, fb in enumerate(raw_frames7):
                if idx < len(idx_3b):
                    f_3b = idx_3b[idx]
                    s_info7 = {"shot_id": "05-03b", "special_mode": "f3b_hat_hold", "local_f24": f_3b - 156, "shot_len_24": 22}
                    is_cut7 = (idx == 0)
                else:
                    f_4a = idx_4a[idx - len(idx_3b)]
                    s_info7 = {"shot_id": "05-04a", "special_mode": "f4a_ascent", "local_f24": f_4a - 178, "shot_len_24": 98}
                    is_cut7 = (idx == len(idx_3b))
                cfg7 = comp_mod.compute_cut_aware_post_cfg(base_day7, s_info7, is_cut_start=is_cut7)
                cfg7_dict = {**cfg7.to_dict(), "paper_hold_cadence": 2}
                jobs7.append((idx, fb, cfg7_dict, flow_list7[idx]))

            with ProcessPoolExecutor(max_workers=args.workers) as ex7:
                res7 = sorted(ex7.map(_seq4_impasto_worker, jobs7), key=lambda x: x[0])

            sbs7_12, sbs7_24, pairs7 = [], [], []
            b7_list, a7_list, aud7_list, pi7_list = [], [], [], []
            label7 = "Seq 7: 05-03b Straw Hat/Skirt + 05-04a Overhead Ascent (Spatial Depth & Impasto)"
            total7_24 = len(raw_frames7) * 2
            for idx, fa, pinfo in res7:
                fb = raw_frames7[idx]
                shot_tag = "05-03b" if idx < len(idx_3b) else "05-04a"
                b7_list.append(fb)
                a7_list.append(fa)
                aud7_list.append(pinfo["palette_audit"])
                pi7_list.append(pinfo)
                pairs7.append((shot_tag, fb, fa))
                f_even = _compose_sbs_frame(fb, fa, label7, shot_tag, idx * 2 + 1, total7_24, idx + 1)
                f_odd = _compose_sbs_frame(fb, fa, label7, shot_tag, idx * 2 + 2, total7_24, idx + 1)
                sbs7_12.append(f_even)
                sbs7_24.extend([f_even, f_odd])

            stem7 = "seq7_05_03b_and_05_04a_overhead_pullback"
            _encode_mp4_24fps(sbs7_24, os.path.join(OUT_DIR, f"{stem7}_before_after_24fps.mp4"))
            _encode_webp_and_gif(sbs7_12, os.path.join(OUT_DIR, f"{stem7}_before_after.webp"), os.path.join(OUT_DIR, f"{stem7}_before_after.gif"), target_w=960)
            _save_filmstrip(pairs7, label7, os.path.join(OUT_DIR, f"{stem7}_filmstrip.png"))
            _save_macro200_sheet(
                pairs7, label7, os.path.join(OUT_DIR, f"{stem7}_macro200.png"),
                crop_centers=[(0.48, 0.42), (0.18, 0.78), (0.45, 0.54), (0.48, 0.52)],
            )
            m7 = _compute_seq_metrics(b7_list, a7_list, aud7_list, pi7_list)
            m7["note"] = "Includes 1 intentional cut between 05-03b straw hat/skirt (slots 0..11) and 05-04a overhead ascent (slots 12..23)"
            audit_all["sequences"][stem7] = m7
            print(f"  -> {stem7}: MAE={m7['mean_before_vs_after_mae']} DR={m7['dynamic_range_before_p95_p05']}->{m7['dynamic_range_after_p95_p05']} (+{m7['dynamic_range_gain_pct']}%) warnings={m7['forbidden_color_warnings']}", flush=True)

        # Seq 8: Round 8 Twilight-to-White-Night Emotional Transition Showcase (05-05a/b/d -> 05-06a, 48f @ 24fps on-2s!)
        if (not args.only_seq3) and (not args.only_round3) and (not args.only_round4) and (not args.only_round5) and (not args.only_round6) and (not args.only_round7) and (not args.only_round10) and (not args.only_round11) and (not args.only_round12) and (not args.only_round13) and (not args.only_round14) and (not args.only_round16) and (not args.only_round18) and (not args.only_round19) and (not args.only_sakuga) and (not args.only_sakuga_r2) and (not args.only_sakuga_r4) and (not args.only_sakuga_r8) and (not args.only_sakuga_r12) and (not args.only_sakuga_r15) and (not args.only_sakuga_r16) and (not args.only_sakuga_r17) and (not args.only_sakuga_r18) and (not args.only_sakuga_r19) and (not args.only_sakuga_r20) and (not (args.only_sakuga_r22 and args.r22_stage == "1")) and (not args.only_sakuga_r23) and (not args.only_sakuga_r24) and (not args.only_sakuga_r25) and (not args.only_sakuga_r26) and (not args.only_sakuga_r27) and (not args.only_sakuga_r28) and (not (args.only_sakuga_r29 and args.r29_stage in ("1", "3"))) and (not (args.only_sakuga_r30 and args.r30_stage in ("1", "3"))) and (not (args.only_sakuga_r31 and args.r31_stage in ("1", "3"))) and (not (args.only_sakuga_r32 and args.r32_stage in ("1", "3"))) and (not args.only_sakuga_r33) and (not args.only_sakuga_r34) and (not args.only_seq7) and (not args.only_seq5) and os.path.exists(real_mp4):
            import compositor as comp_mod
            print("[8/8] Rendering Seq 8: 05-05 -> 05-06 Twilight-to-White-Night Emotional Transition...", flush=True)
            idx_5a_twi = [398, 402, 406, 410, 416, 422, 428]        # 7 slots: warm amber dusk twilight -> blue hour
            idx_5a_wn  = [468, 476, 484, 494, 504]                  # 5 slots: white-night arrival & soft twilight pollen drifts (KF #08 = 476)
            idx_5b     = [516, 517, 518, 519]                       # 4 slots: 05-05b multi-step hypnotic macro petal breathing (3 transitions, KF #15 = 519)
            idx_5d     = [526, 530]                                 # 2 slots: 05-05d wide-open midnight sky tail
            idx_6a     = [532, 538, 544, 550, 556, 562]             # 6 slots: 05-06a white-night horizon tilt-up
            all_idx8 = idx_5a_twi + idx_5a_wn + idx_5b + idx_5d + idx_6a
            raw_frames8 = _extract_video_frames(real_mp4, all_idx8)

            H8, W8 = raw_frames8[0].shape[:2]
            cum_u8 = np.zeros((H8, W8), dtype=np.float32)
            cum_v8 = np.zeros((H8, W8), dtype=np.float32)
            flow_list8 = [(cum_u8.copy(), cum_v8.copy())]
            for idx in range(1, len(raw_frames8)):
                prev_f = raw_frames8[idx - 1].astype(np.float32) / 255.0
                curr_f = raw_frames8[idx].astype(np.float32) / 255.0
                du, dv, is_cut = imp_eng.estimate_coarse_optical_flow(prev_f, curr_f, max_disp_px=14.0)
                if is_cut:
                    cum_u8[:] = 0.0
                    cum_v8[:] = 0.0
                else:
                    cum_u8 = cum_u8 * 0.88 + du
                    cum_v8 = cum_v8 * 0.88 + dv
                flow_list8.append((cum_u8.copy(), cum_v8.copy()))

            base_twi8 = ppost.get_preset("twilight_to_white_night")
            jobs8 = []
            shot_tags8 = []
            for idx, (f24_8, fb) in enumerate(zip(all_idx8, raw_frames8)):
                if f24_8 < 516:
                    stag = "05-05a"
                    s_info8 = {"shot_id": "05-05a", "shot": "F5", "local_f24": f24_8 - 354, "shot_len_24": 162}
                    is_cut8 = (idx == 0)
                elif f24_8 < 520:
                    stag = "05-05b"
                    s_info8 = {"shot_id": "05-05b", "shot": "F5", "local_f24": f24_8 - 516, "shot_len_24": 4}
                    is_cut8 = (f24_8 == 516)
                elif f24_8 < 532:
                    stag = "05-05d"
                    s_info8 = {"shot_id": "05-05d", "shot": "F5", "local_f24": f24_8 - 526, "shot_len_24": 6}
                    is_cut8 = (f24_8 == 526)
                else:
                    stag = "05-06a"
                    s_info8 = {"shot_id": "05-06a", "shot": "F6", "local_f24": f24_8 - 532, "shot_len_24": 116}
                    is_cut8 = (f24_8 == 532)
                shot_tags8.append(stag)
                cfg8 = comp_mod.compute_cut_aware_post_cfg(base_twi8, s_info8, is_cut_start=is_cut8)
                cfg8_dict = {**cfg8.to_dict(), "paper_hold_cadence": 2}
                jobs8.append((idx, fb, cfg8_dict, flow_list8[idx]))

            with ProcessPoolExecutor(max_workers=args.workers) as ex8:
                res8 = sorted(ex8.map(_seq4_impasto_worker, jobs8), key=lambda x: x[0])

            sbs8_12, sbs8_24, pairs8 = [], [], []
            b8_list, a8_list, aud8_list, pi8_list = [], [], [], []
            label8 = "Seq 8: 05-05 -> 05-06 Twilight-to-White-Night Emotional Transition"
            total8_24 = len(raw_frames8) * 2
            for idx, fa, pinfo in res8:
                fb = raw_frames8[idx]
                shot_tag = shot_tags8[idx]
                b8_list.append(fb)
                a8_list.append(fa)
                aud8_list.append(pinfo["palette_audit"])
                pi8_list.append(pinfo)
                pairs8.append((shot_tag, fb, fa))
                f_even = _compose_sbs_frame(fb, fa, label8, shot_tag, idx * 2 + 1, total8_24, idx + 1)
                f_odd = _compose_sbs_frame(fb, fa, label8, shot_tag, idx * 2 + 2, total8_24, idx + 1)
                sbs8_12.append(f_even)
                sbs8_24.extend([f_even, f_odd])

            stem8 = "seq8_05_05_twilight_to_white_night"
            _encode_mp4_24fps(sbs8_24, os.path.join(OUT_DIR, f"{stem8}.mp4"))
            _encode_webp_and_gif(sbs8_12, os.path.join(OUT_DIR, f"{stem8}.webp"), os.path.join(OUT_DIR, f"{stem8}.gif"), target_w=960)
            _save_filmstrip(pairs8, label8, os.path.join(OUT_DIR, f"{stem8}_filmstrip.png"))
            _save_macro200_sheet(
                pairs8, label8, os.path.join(OUT_DIR, f"{stem8}_macro200.png"),
                crop_centers=[(0.74, 0.68), (0.70, 0.68), (0.50, 0.56), (0.50, 0.62)],
            )
            m8 = _compute_seq_metrics(b8_list, a8_list, aud8_list, pi8_list)
            m8["note"] = "Intentional twilight-to-white-night emotional arc across 05-05a (dusk -> amber backlit grass rims & petal micro-glow), 05-05b (macro petal), 05-05d (midnight sky), and 05-06a (tilt-up)"
            audit_all["sequences"][stem8] = m8
            print(f"  -> {stem8}: MAE={m8['mean_before_vs_after_mae']} DR={m8['dynamic_range_before_p95_p05']}->{m8['dynamic_range_after_p95_p05']} (+{m8['dynamic_range_gain_pct']}%) warnings={m8['forbidden_color_warnings']}", flush=True)

    # Seq 9: Pure Hard-Cut Kinetic Sakuga & Camera Tension Showcase (0 inserted abstract transitions)
    if args.only_sakuga or args.only_sakuga_r2 or args.only_sakuga_r4 or args.only_sakuga_r5 or args.only_sakuga_r6 or args.only_sakuga_r7 or args.only_sakuga_r8 or args.only_sakuga_r9 or args.only_sakuga_r10 or args.only_sakuga_r11 or args.only_sakuga_r12 or args.only_sakuga_r13 or args.only_sakuga_r14 or args.only_sakuga_r15 or args.only_sakuga_r16 or args.only_sakuga_r17 or args.only_sakuga_r18 or args.only_sakuga_r19 or args.only_sakuga_r20 or args.only_sakuga_r21 or (args.only_sakuga_r22 and args.r22_stage != "1") or args.only_sakuga_r23 or args.only_sakuga_r24 or (args.only_sakuga_r25 and args.r25_stage != "1") or (args.only_sakuga_r26 and args.r26_stage != "1") or (args.only_sakuga_r27 and args.r27_stage != "1") or (args.only_sakuga_r28 and args.r28_stage in ("all", "3")) or (args.only_sakuga_r29 and args.r29_stage in ("all", "3")) or (args.only_sakuga_r30 and args.r30_stage in ("all", "3")) or (args.only_sakuga_r31 and args.r31_stage in ("all", "3")) or (args.only_sakuga_r32 and args.r32_stage in ("all", "3")) or (args.only_sakuga_r33 and args.r33_stage in ("all", "3")) or (args.only_sakuga_r34 and args.r34_stage in ("all", "2")) or not (args.only_seq3 or args.only_round3 or args.only_round4 or args.only_round5 or args.only_round6 or args.only_round7 or args.only_round8 or args.only_round9 or args.only_round10 or args.only_round11 or args.only_round12 or args.only_round13 or args.only_round14 or args.only_round15 or args.only_round16 or args.only_round17 or args.only_round18 or args.only_round19 or args.only_sakuga_r3 or args.only_sakuga_r22 or args.only_sakuga_r25 or args.only_sakuga_r26 or args.only_sakuga_r27 or args.only_sakuga_r28 or args.only_sakuga_r29 or args.only_sakuga_r30 or args.only_sakuga_r31 or args.only_sakuga_r32 or args.only_sakuga_r33 or args.only_sakuga_r34 or args.only_seq7 or args.only_seq5):
        print("[Seq 9] Rendering Pure Hard-Cut Kinetic Sakuga & Camera Tension Showcase...", flush=True)
        m9 = render_seq9_sakuga_showcase(OUT_DIR)
        audit_all["sequences"].pop("seq9_sakuga_camera_tension_and_transitions", None)
        audit_all["sequences"]["seq9_sakuga_kinetic_hard_cuts"] = m9
        print(
            f"  -> seq9_sakuga_kinetic_hard_cuts: MAE={m9['mean_before_vs_after_mae']} "
            f"DR={m9['dynamic_range_before_p95_p05']}->{m9['dynamic_range_after_p95_p05']} "
            f"(+{m9['dynamic_range_gain_pct']}%) warnings={m9['forbidden_color_warnings']}",
            flush=True,
        )
        print("[Temporal Audit] Running Automated Temporal Stability & Zero-Boiling Audit...", flush=True)
        ts_audit = compute_temporal_stability_audit(OUT_DIR, hard_cut_strip_info=m9.get("hard_cut_momentum_strip"))
        audit_all["temporal_stability_audit"] = ts_audit
        print(
            f"  -> temporal_stability_audit: all_checks_ok={ts_audit['all_checks_ok']} "
            f"4cuts_lead_ok={ts_audit['all_4_cuts_lead_energy_ok']} "
            f"4cuts_arrival_ok={ts_audit['all_4_cuts_kinetic_arrival_ok']} "
            f"zero_boiling_ok={ts_audit['zero_boiling_on2s_audit']['zero_boiling_ok']} "
            f"per_shot_ok={ts_audit['per_shot_motion_readability']['all_active_shots_readable_ok']} "
            f"05-06e_max_diff={ts_audit['shot_05_06e_stillness']['max_abs_diff']}",
            flush=True,
        )

    # Round 10/11/12/13/14/15/16/17/18/19 + Sakuga: Assemble Full Chorus 05-01 -> 05-06 Continuous 24fps Master Showcase Reel (Pure Hard Cuts, 112f)
    if args.only_sakuga or args.only_sakuga_r2 or args.only_sakuga_r3 or args.only_sakuga_r4 or args.only_sakuga_r5 or args.only_sakuga_r6 or args.only_sakuga_r7 or args.only_sakuga_r8 or args.only_sakuga_r9 or args.only_sakuga_r10 or args.only_sakuga_r11 or args.only_sakuga_r12 or args.only_sakuga_r13 or args.only_sakuga_r14 or args.only_sakuga_r15 or args.only_sakuga_r16 or args.only_sakuga_r17 or args.only_sakuga_r18 or args.only_sakuga_r19 or args.only_sakuga_r20 or args.only_sakuga_r21 or (args.only_sakuga_r22 and args.r22_stage != "1") or args.only_sakuga_r23 or args.only_sakuga_r24 or (args.only_sakuga_r25 and args.r25_stage != "1") or (args.only_sakuga_r26 and args.r26_stage != "1") or (args.only_sakuga_r27 and args.r27_stage != "1") or (args.only_sakuga_r28 and args.r28_stage in ("all", "3")) or (args.only_sakuga_r29 and args.r29_stage in ("all", "3")) or (args.only_sakuga_r30 and args.r30_stage in ("all", "3")) or (args.only_sakuga_r31 and args.r31_stage in ("all", "3")) or (args.only_sakuga_r32 and args.r32_stage in ("all", "3")) or (args.only_sakuga_r33 and args.r33_stage in ("all", "3")) or (args.only_sakuga_r34 and args.r34_stage in ("all", "2")) or args.only_round10 or args.only_round11 or args.only_round12 or args.only_round13 or args.only_round14 or args.only_round15 or args.only_round16 or args.only_round17 or args.only_round18 or args.only_round19 or not (args.only_seq3 or args.only_round3 or args.only_round4 or args.only_round5 or args.only_round6 or args.only_round7 or args.only_round8 or args.only_round9 or args.only_sakuga_r22 or args.only_sakuga_r25 or args.only_sakuga_r26 or args.only_sakuga_r27 or args.only_sakuga_r28 or args.only_sakuga_r29 or args.only_sakuga_r30 or args.only_sakuga_r31 or args.only_sakuga_r32 or args.only_sakuga_r33 or args.only_sakuga_r34 or args.only_seq7 or args.only_seq5):
        print("[Master Reel] Assembling continuous 05-01 -> 05-06 Before vs. After 24fps Showcase Reel...", flush=True)
        master_audit = assemble_master_showcase_reel(OUT_DIR)
        audit_all["master_reel_05_01_to_05_06"] = master_audit
        print(
            f"  -> master_reel_05_01_to_05_06: {master_audit['num_24fps_frames']}f ({master_audit['duration_sec']}s @ 24fps) "
            f"day_luma={master_audit['daylight_arc_mean_luma']} twi={master_audit['twilight_mean_luma']} wn={master_audit['white_night_mean_luma']} "
            f"monotonic={master_audit['emotional_arc_luma_monotonic_day_to_night']} warnings={master_audit['forbidden_color_warnings']}",
            flush=True,
        )

    seq_warnings = sum(v["forbidden_color_warnings"] for v in audit_all["sequences"].values())
    master_warnings = int(audit_all.get("master_reel_05_01_to_05_06", {}).get("forbidden_color_warnings", 0))
    total_warnings = seq_warnings + master_warnings
    audit_all["summary"] = {
        "total_forbidden_color_warnings": int(total_warnings),
        "all_palette_ok": bool(total_warnings == 0),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    audit_all["cross_shot_continuity_audit"] = compute_cross_shot_continuity_audit(audit_all)
    csca = audit_all["cross_shot_continuity_audit"]
    print(
        f"  -> cross_shot_continuity_audit: all_continuity_checks_ok={csca['all_continuity_checks_ok']} "
        f"all9_ok={csca['all_9_sequences_audit_ok']} "
        f"4cuts_ok={csca['all_4_cuts_lead_and_arrival_ok']} "
        f"10shots_ok={csca['all_10_active_shots_readable_ok']} "
        f"zero_boil={csca['zero_boiling_ok']} "
        f"05-06e_still={csca['shot_05_06e_exact_stillness_ok']} "
        f"monotonic={csca['emotional_arc_luma_monotonic_day_to_night']} "
        f"inserted={csca['inserted_transition_frames']} warnings={csca['total_forbidden_color_warnings']}",
        flush=True,
    )
    audit_path = os.path.join(OUT_DIR, "unified_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_all, f, indent=2)
    print(f"DONE in {audit_all['summary']['elapsed_sec']}s | total_forbidden_color_warnings={total_warnings}", flush=True)
    return 0 if total_warnings == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
