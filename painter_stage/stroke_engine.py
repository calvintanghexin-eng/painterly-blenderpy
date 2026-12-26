"""Core Painterly Rendering Engine (Section 7):
Barbara Meier (1996) 3D-anchored strokes + Strassmann (1986) hairy brushes + Hertzmann (1998) multi-scale layering.
Pure Blender Python + NumPy (no 3D-filter shortcuts, no outlines, no Blender motion blur).
"""
import os
import sys
import math
import json
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.environ.get("PAINTERLY_ROOT") or str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, "blender_stage"))
sys.path.insert(0, os.path.join(ROOT, "painter_stage"))

import terrain_math as tm
import palette as pal
from brushes import build_or_load_brush_library
from wind_and_floaters import get_floaters_for_frame, get_floaters_for_info_24
from upward_grass_and_props import (
    draw_upward_framing_grass,
    draw_f3b_hat_and_skirt,
    draw_f6_bottom_grass_fringe,
)

DEFAULT_PARAMS = {
    # Stage control
    "enable_motion_stretch": True,
    "enable_floaters": True,
    "enable_breathing": True,

    # Underpainting & Sky/Cloud brushwork
    "sky_stroke_alpha": 0.62,
    "sky_stroke_scale": 1.05,
    "cloud_stroke_alpha": 0.92,
    "cloud_scale": 1.05,
    "ground_underpaint_alpha": 0.84,

    # Grass & Hollow brushwork
    "grass_width_scale": 1.25,
    "grass_length_scale": 1.15,
    "grass_alpha": 0.94,
    "grass_min_w_frac": 0.006,   # 0.6% of H (Section 7.5)
    "grass_max_w_frac": 0.042,   # 4.2% of H
    "hollow_contrast": 1.0,
    "wave_bright_strength": 0.72,
    "cloud_shadow_strength": 0.85,

    # Motion stretch (chorus1_revision_01_004.md P0 Item 1 REWRITE — ONE unified camera motion field!)
    "motion_thresh_low": 0.005,          # 0.5% of W -> camera-still threshold [待测]
    "motion_thresh_high": 0.065,         # 6.5% of W -> peak motion stretch
    "motion_tail_gain": 0.85,            # short controlled tail multiplier
    "motion_max_tail_w_frac": 0.04,      # Item 1.3 [待测]: max 4% of frame width (~51px @ 720p)
    "motion_max_obj_frac": 0.33,         # Item 1.3: tail NEVER exceeds 1/3 of object's screen size!
    "motion_secondary_cap": 0.30,        # Item 1.1 [待测]: secondary camera motion component <= 30% of dominant!
    "motion_temp_max_delta": 0.15,       # Item 1.2 [待测]: <=15% frame-to-frame speed change cap
    "motion_cam_still_w_frac": 0.005,    # Item 1.4 [待测]: <0.5% W/frame -> camera basically still -> particle own streak
    "motion_particle_max_diam_mul": 2.0, # Item 1.5 [待测]: particle own elongated stroke <= 2x diameter
    "motion_drag_blend_speed": 0.016,    # speed_w where brush switches to broad_drag (tail >= 68% head width!)
    "motion_sky_stretch_gain": 0.72,
    "motion_speed_abs_start": 0.018,     # Item 7: camera speed where wide-and-few abstraction starts
    "motion_speed_abs_full": 0.068,      # speed where Anchor 2 reaches 65-75% wide-and-few abstraction
    "motion_speed_abs_max": 0.76,

    # Breathing (Section 7.7)
    "breath_pos_frac": 0.0014,
    "breath_angle_deg": 1.8,

    # Finishing layer (Section 7.2 #7)
    "paper_strength": 0.032,
    "film_grain_strength": 0.012,
    "shadow_lift_blue": 0.035,
    "highlight_cap": 0.96,

    # Track 1: Tactile gouache & watercolor brushwork physics (all toggleable for backward compatibility)
    "enable_tactile_paint": True,
    "canvas_tooth_strength": 0.44,
    "capillary_rim_strength": 0.14,
    "impasto_ridge_strength": 0.34,
    "wet_mix": 0.18,
    "temp_shift_strength": 0.42,
    "anchor_cold_press_tooth": True,
}


# Active brushstroke physics config (mirrors DEFAULT_PARAMS; overridden cleanly via paint_physics_context)
_ACTIVE_PAINT_CFG = {
    "enabled": True,
    "canvas_tooth": DEFAULT_PARAMS["canvas_tooth_strength"],
    "capillary_rim": DEFAULT_PARAMS["capillary_rim_strength"],
    "impasto_ridge": DEFAULT_PARAMS["impasto_ridge_strength"],
    "wet_mix": DEFAULT_PARAMS["wet_mix"],
    "temp_shift": DEFAULT_PARAMS["temp_shift_strength"],
    "paper_state": 0,
}


def get_active_paint_physics() -> dict:
    """Return a copy of the active tactile paint physics settings."""
    return dict(_ACTIVE_PAINT_CFG)


def set_paint_physics_config(params=None, paper_state=0):
    """Configure module-level tactile paint physics from a params dict (respects enable_tactile_paint)."""
    p = DEFAULT_PARAMS if params is None else params
    enabled = bool(p.get("enable_tactile_paint", DEFAULT_PARAMS["enable_tactile_paint"]))
    anchor_tooth = bool(p.get("anchor_cold_press_tooth", DEFAULT_PARAMS["anchor_cold_press_tooth"]))
    _ACTIVE_PAINT_CFG["enabled"] = enabled
    _ACTIVE_PAINT_CFG["canvas_tooth"] = float(p.get("canvas_tooth_strength", DEFAULT_PARAMS["canvas_tooth_strength"])) if enabled else 0.0
    _ACTIVE_PAINT_CFG["capillary_rim"] = float(p.get("capillary_rim_strength", DEFAULT_PARAMS["capillary_rim_strength"])) if enabled else 0.0
    _ACTIVE_PAINT_CFG["impasto_ridge"] = float(p.get("impasto_ridge_strength", DEFAULT_PARAMS["impasto_ridge_strength"])) if enabled else 0.0
    _ACTIVE_PAINT_CFG["wet_mix"] = float(p.get("wet_mix", DEFAULT_PARAMS["wet_mix"])) if enabled else 0.0
    _ACTIVE_PAINT_CFG["temp_shift"] = float(p.get("temp_shift_strength", DEFAULT_PARAMS["temp_shift_strength"])) if enabled else 0.0
    _ACTIVE_PAINT_CFG["paper_state"] = 0 if anchor_tooth else int(paper_state)


@contextmanager
def paint_physics_context(params=None, paper_state=0):
    """Context manager to temporarily bind tactile paint physics settings and restore previous state on exit."""
    prev = dict(_ACTIVE_PAINT_CFG)
    set_paint_physics_config(params=params, paper_state=paper_state)
    try:
        yield _ACTIVE_PAINT_CFG
    finally:
        _ACTIVE_PAINT_CFG.update(prev)


# Precomputed subtle woven paper texture (tileable/screen-sized)
_PAPER_CACHE = {}
_COLD_PRESS_TOOTH_CACHE = {}
_MOTION_PROFILE_CACHE = {}


def get_cold_press_tooth(H, W, state=0):
    """Track 1 Round 2: Authentic Arches 300gsm cold-press watercolor paper tooth (~3-5px bump scale)
    for stroke/stamp dry-brush & granulation interaction (avoids harsh 1px digital noise at 200% macro!).
    """
    if H < 240 or W < 240:
        base = get_cold_press_tooth(720, 1280, state=state)
        return base[:min(H, 720), :min(W, 1280)] if (H <= 720 and W <= 1280) else np.tile(
            base, (int(math.ceil(H / 720.0)), int(math.ceil(W / 1280.0)))
        )[:H, :W]
    key = (H, W, state)
    if key in _COLD_PRESS_TOOTH_CACHE:
        return _COLD_PRESS_TOOTH_CACHE[key]
    rng = np.random.default_rng(9100 + state * 173)
    bh, bw = 720, 1280
    # Arches 300gsm cold-press bumps: ~6-8px macro tooth + ~3-4px secondary pits, bicubic smoothed (ZERO 1px grain!)
    g_macro = rng.normal(0.0, 1.0, (bh // 8, bw // 8)).astype(np.float32)
    g_mid = rng.normal(0.0, 1.0, (bh // 4, bw // 4)).astype(np.float32)
    p_macro = np.array(
        Image.fromarray(np.clip((g_macro * 0.26 + 0.5) * 255, 0, 255).astype(np.uint8))
        .resize((W, H), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0 - 0.5
    p_mid = np.array(
        Image.fromarray(np.clip((g_mid * 0.26 + 0.5) * 255, 0, 255).astype(np.uint8))
        .resize((W, H), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0 - 0.5
    tex = np.clip((0.58 * p_macro + 0.42 * p_mid) * 2.25, -1.0, 1.0).astype(np.float32)
    _COLD_PRESS_TOOTH_CACHE[key] = tex
    return tex


def get_paper_texture(H, W, state=0):
    # For small local sub-buffers (e.g. hat/skirt/petal local patches), slice the canonical 720p field
    # to preserve physical cold-press tooth scale without polluting _PAPER_CACHE.
    if H < 240 or W < 240:
        base = get_paper_texture(720, 1280, state=state)
        return base[:min(H, 720), :min(W, 1280)] if (H <= 720 and W <= 1280) else np.tile(
            base, (int(math.ceil(H / 720.0)), int(math.ceil(W / 1280.0)))
        )[:H, :W]
    key = (H, W, state)
    if key in _PAPER_CACHE:
        return _PAPER_CACHE[key]
    rng = np.random.default_rng(7700 + state * 137)
    bh, bw = 720, 1280
    g_lo = rng.normal(0.0, 1.0, (bh // 6, bw // 6)).astype(np.float32)
    g_hi = rng.normal(0.0, 1.0, (bh // 2, bw // 2)).astype(np.float32)
    p_lo = np.array(Image.fromarray(np.clip((g_lo * 0.25 + 0.5) * 255, 0, 255).astype(np.uint8))
                    .resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0 - 0.5
    p_hi = np.array(Image.fromarray(np.clip((g_hi * 0.25 + 0.5) * 255, 0, 255).astype(np.uint8))
                    .resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0 - 0.5
    fib_base = rng.normal(0.0, 0.35, (bh, 1)).astype(np.float32)
    if H == bh:
        fib_x = fib_base
    else:
        yi = np.linspace(0.0, bh - 1.0, H, dtype=np.float32)
        y0 = np.floor(yi).astype(np.int32)
        y1 = np.minimum(y0 + 1, bh - 1)
        fy = (yi - y0)[:, None]
        fib_x = fib_base[y0] * (1.0 - fy) + fib_base[y1] * fy
    tex = np.clip((0.55 * p_lo + 0.45 * p_hi + 0.08 * fib_x) * 2.0, -1.0, 1.0)
    _PAPER_CACHE[key] = tex
    return tex


def project_points(pts_world, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H):
    """Project (N,3) world points to screen (sx, sy, z_cam).
    Blender camera: +X right, +Y up, -Z forward.
    Screen: sx in [0, W] left->right, sy in [0, H] top->bottom.
    """
    rel = pts_world - cam_pos[None, :]
    p_cam = rel @ cam_R
    z_cam = -p_cam[:, 2]
    f_px = (focal_mm / sensor_w_mm) * float(W)
    inv_z = 1.0 / np.maximum(z_cam, 1e-4)
    sx = 0.5 * W + (p_cam[:, 0] * f_px) * inv_z
    sy = 0.5 * H - (p_cam[:, 1] * f_px) * inv_z
    return sx, sy, z_cam, f_px


def _sample_bilinear(tex, uf, vf):
    """Vectorized bilinear texture sampler (Item 12: eliminates ALL point-sampling staircases!)."""
    TH, TW = tex.shape
    x = np.clip(uf, 0.0, 1.0) * (TW - 1.0005)
    y = np.clip(vf, 0.0, 1.0) * (TH - 1.0005)
    x0 = x.astype(np.int32)
    y0 = y.astype(np.int32)
    x1 = np.minimum(x0 + 1, TW - 1)
    y1 = np.minimum(y0 + 1, TH - 1)
    fx = x - x0
    fy = y - y0
    return (
        (1.0 - fy) * ((1.0 - fx) * tex[y0, x0] + fx * tex[y0, x1])
        + fy * ((1.0 - fx) * tex[y1, x0] + fx * tex[y1, x1])
    )


def _fit_lowfreq_field(rx, ry, dx, dy, sec_cap=0.30):
    """Item 1.1: Fit exact 4-DOF low-frequency rigid camera screen field (NO depth parallax noise!):
        dx(rx, ry) = tx + zoom_s * rx + roll_r * ry
        dy(rx, ry) = ty + zoom_s * ry - roll_r * rx
    where (rx, ry) = (x - cx, y - cy).
    Then apply Dominant-Component Rule: dominant component = 100%, secondary components <= sec_cap (30%) of dominant!
    Returns (tx, ty, roll_r, zoom_s, rms_px).
    """
    tx = float(np.mean(dx))
    ty = float(np.mean(dy))
    dx_c = dx - tx
    dy_c = dy - ty
    r2_sum = float(np.sum(rx * rx + ry * ry)) + 1e-6
    zoom_s = float(np.sum(rx * dx_c + ry * dy_c) / r2_sum)
    roll_r = float(np.sum(ry * dx_c - rx * dy_c) / r2_sum)

    # RMS pixel speed of each pure component across the probe grid
    r_rms = math.sqrt(float(np.mean(rx * rx + ry * ry)) + 1e-6)
    mag_T = math.hypot(tx, ty)
    mag_R = abs(roll_r) * r_rms
    mag_Z = abs(zoom_s) * r_rms

    dom = max(mag_T, mag_R, mag_Z)
    if dom < 1e-4:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Clamp secondary components to <= sec_cap (30% [待测]) of dominant!
    cap = dom * sec_cap
    if mag_T < dom - 1e-6 and mag_T > cap:
        sc = cap / mag_T
        tx *= sc; ty *= sc
    if mag_R < dom - 1e-6 and mag_R > cap:
        roll_r *= (cap / mag_R)
    if mag_Z < dom - 1e-6 and mag_Z > cap:
        zoom_s *= (cap / mag_Z)

    rms_px = math.sqrt((tx * tx + ty * ty) + (roll_r * r_rms) ** 2 + (zoom_s * r_rms) ** 2)
    return tx, ty, roll_r, zoom_s, rms_px


def eval_camera_field_at(x, y, prof, W, H, is_sky=False):
    """Evaluate unified low-frequency camera motion trail vector (ux, uy, local_spd_px) at screen (x, y).
    Trail points strictly OPPOSITE to apparent image motion (-dx, -dy) so objects drag cleanly behind camera motion!
    """
    if is_sky:
        tx, ty, roll_r, zoom_s = prof["s_tx"], prof["s_ty"], prof["s_roll"], 0.0
    else:
        tx, ty, roll_r, zoom_s = prof["g_tx"], prof["g_ty"], prof["g_roll"], prof["g_zoom"]
    rx = x - 0.5 * W
    ry = y - 0.5 * H
    # Apparent image displacement of a static world point
    dx = tx + zoom_s * rx + roll_r * ry
    dy = ty + zoom_s * ry - roll_r * rx
    mag = math.hypot(dx, dy)
    if mag < 1e-4:
        return 1.0, 0.0, 0.0
    # Trail stretches opposite to apparent screen motion (-dx, -dy)
    return -dx / mag, -dy / mag, mag


def get_shot_motion_profile(frame_idx, W, H, params):
    """chorus1_revision_01_004.md P0 Item 1–3, 5, 7:
    Precomputed shot-level unified low-frequency 4-DOF camera motion field (T, R, Z)!
      - Uses M=4 arc substeps inside each 12fps _StepTime (1/12s) step.
      - Extracts pure rigid camera screen field (tx, ty, roll_rad, zoom_s) with ZERO depth parallax noise.
      - Enforces Dominant-Component Rule: secondary components <= 30% [待测] of dominant!
      - Temporal smoothing <= 15%/frame [待测], STRICT ZERO at every cut boundary & dead stop (<0.0035*W)!
    """
    info = tm.get_shot_info(frame_idx)
    shot = info["shot"]
    max_delta = float(params.get("motion_temp_max_delta", 0.15))
    sec_cap = float(params.get("motion_secondary_cap", 0.30))
    key = (shot, int(W), int(H), round(max_delta, 4), round(sec_cap, 3))

    if key not in _MOTION_PROFILE_CACHE:
        s0, s1 = tm.SHOT_RANGES[shot]
        n = s1 - s0
        raw_g = np.zeros((n, 5), dtype=np.float32)  # tx, ty, roll, zoom, rms_px
        raw_s = np.zeros((n, 5), dtype=np.float32)

        gx, gy = np.meshgrid(np.linspace(-0.34, 0.34, 5), np.linspace(-0.22, 0.22, 3))
        gx = gx.ravel(); gy = gy.ravel()
        rx_grid = gx * float(W)
        ry_grid = gy * float(H)

        M = 4  # 4 arc substeps per 12fps _StepTime!
        for k_loc in range(n):
            f = s0 + k_loc
            fi = tm.get_shot_info(f)
            sm = fi.get("special_mode")
            # Item 2: Strictly zero at cut boundaries, internal cuts (F3a->F3b f=77, F4 dissolve f=136), macros, freeze!
            if k_loc == 0 or fi.get("is_grey_placeholder") or sm in ("f5_petal_macro", "f5_sky_tail", "f6_ink_macro", "f6_tip_macro", "f6_freeze", "f4_dissolve"):
                continue
            prev_fi = tm.get_shot_info(f - 1)
            if prev_fi.get("special_mode") != sm:
                continue

            pose_curr = tm.get_camera_pose_at_float(float(f), shot_override=shot, special_mode=sm)
            cam_p = pose_curr["pos"]
            cam_R = pose_curr["R"]
            h_above = max(0.6, float(cam_p[2] - tm.terrain_height(cam_p[0], cam_p[1])))
            d_ground = float(np.clip(h_above * 2.2, 2.2, 16.0))
            f_px = (pose_curr["focal_mm"] / pose_curr["sensor_width_mm"]) * float(W)
            rx_c = gx * (float(W) / f_px)
            ry_c = -gy * (float(H) / f_px)
            rays_c = np.column_stack([rx_c, ry_c, -np.ones_like(rx_c)])
            rays_w = rays_c @ cam_R.T
            rays_w /= (np.linalg.norm(rays_w, axis=1, keepdims=True) + 1e-8)
            pts_g = cam_p[None, :] + rays_w * d_ground
            pts_s = cam_p[None, :] + rays_w * 4500.0

            poses = [tm.get_camera_pose_at_float(float(f - 1) + step / float(M), shot_override=shot, special_mode=sm) for step in range(M + 1)]
            dxg_tot = np.zeros_like(rx_grid, dtype=np.float64)
            dyg_tot = np.zeros_like(ry_grid, dtype=np.float64)
            dxs_tot = np.zeros_like(rx_grid, dtype=np.float64)
            dys_tot = np.zeros_like(ry_grid, dtype=np.float64)
            ok_g = np.ones(len(rx_grid), dtype=bool)
            ok_s = np.ones(len(rx_grid), dtype=bool)

            for st in range(M):
                pa, pb = poses[st], poses[st + 1]
                xga, yga, zga, _ = project_points(pts_g, pa["pos"], pa["R"], pa["focal_mm"], pa["sensor_width_mm"], W, H)
                xgb, ygb, zgb, _ = project_points(pts_g, pb["pos"], pb["R"], pb["focal_mm"], pb["sensor_width_mm"], W, H)
                ok_g &= (zga > 0.1) & (zgb > 0.1)
                dxg_tot += (xgb - xga)
                dyg_tot += (ygb - yga)

                xsa, ysa, zsa, _ = project_points(pts_s, pa["pos"], pa["R"], pa["focal_mm"], pa["sensor_width_mm"], W, H)
                xsb, ysb, zsb, _ = project_points(pts_s, pb["pos"], pb["R"], pb["focal_mm"], pb["sensor_width_mm"], W, H)
                ok_s &= (zsa > 1.0) & (zsb > 1.0)
                dxs_tot += (xsb - xsa)
                dys_tot += (ysb - ysa)

            if np.sum(ok_g) >= 6:
                raw_g[k_loc] = _fit_lowfreq_field(rx_grid[ok_g], ry_grid[ok_g], dxg_tot[ok_g], dyg_tot[ok_g], sec_cap=sec_cap)
            if np.sum(ok_s) >= 6:
                raw_s[k_loc] = _fit_lowfreq_field(rx_grid[ok_s], ry_grid[ok_s], dxs_tot[ok_s], dys_tot[ok_s], sec_cap=sec_cap)

        # Temporal smoothing with <= 15% [待测] slew cap on scalar magnitude, STRICT zero at stops (< 0.0035 * W)!
        def _smooth_field(raw_mat):
            spd_w = raw_mat[:, 4] / float(W)
            sm_spd = np.zeros(n, dtype=np.float32)
            # Mild 3-tap kernel only inside active motion
            tmp_s = spd_w.copy()
            for i in range(1, n - 1):
                if spd_w[i] >= 0.0032:
                    wp = 0.22 if spd_w[i - 1] >= 0.0032 else 0.0
                    wn = 0.22 if spd_w[i + 1] >= 0.0032 else 0.0
                    tmp_s[i] = wp * spd_w[i - 1] + (1.0 - wp - wn) * spd_w[i] + wn * spd_w[i + 1]
                else:
                    tmp_s[i] = 0.0
            for i in range(n):
                if spd_w[i] < 0.0032:
                    sm_spd[i] = 0.0
                    continue
                if i == 0 or sm_spd[i - 1] < 0.0035:
                    sm_spd[i] = min(tmp_s[i], max(0.008, tmp_s[i] * 0.72)) if i > 0 else 0.0
                else:
                    pv = sm_spd[i - 1]
                    sm_spd[i] = float(np.clip(tmp_s[i], pv * (1.0 - max_delta), pv * (1.0 + max_delta)))
            # Scale raw 4-DOF field smoothly to match rate-limited magnitude (preserves exact direction ratio!)
            out_mat = np.zeros_like(raw_mat)
            for i in range(n):
                if sm_spd[i] > 1e-5 and raw_mat[i, 4] > 1e-4:
                    sc = (sm_spd[i] * float(W)) / float(raw_mat[i, 4])
                    out_mat[i, :4] = raw_mat[i, :4] * sc
                    out_mat[i, 4] = sm_spd[i]  # stored as fraction of W!
            return out_mat

        sm_g = _smooth_field(raw_g)
        sm_s = _smooth_field(raw_s)
        _MOTION_PROFILE_CACHE[key] = (s0, sm_g, sm_s)

    s0, sm_g, sm_s = _MOTION_PROFILE_CACHE[key]
    idx = int(np.clip(frame_idx - s0, 0, len(sm_g) - 1))
    g_spd_w = float(sm_g[idx, 4])
    s_spd_w = float(sm_s[idx, 4])
    cam_spd_w = max(g_spd_w, s_spd_w)
    abs_s0 = float(params.get("motion_speed_abs_start", 0.018))
    abs_s1 = float(params.get("motion_speed_abs_full", 0.068))
    abs_max = float(params.get("motion_speed_abs_max", 0.76))
    speed_abs = float(np.clip((g_spd_w - abs_s0) / max(abs_s1 - abs_s0, 1e-4), 0.0, 1.0) * abs_max)
    return {
        "g_tx": float(sm_g[idx, 0]), "g_ty": float(sm_g[idx, 1]),
        "g_roll": float(sm_g[idx, 2]), "g_zoom": float(sm_g[idx, 3]),
        "spd_g_w": g_spd_w,
        "s_tx": float(sm_s[idx, 0]), "s_ty": float(sm_s[idx, 1]),
        "s_roll": float(sm_s[idx, 2]), "spd_s_w": s_spd_w,
        "cam_spd_w": cam_spd_w,
        "roll_rad": float(sm_s[idx, 2]) if abs(sm_s[idx, 2]) > abs(sm_g[idx, 2]) else float(sm_g[idx, 2]),
        "speed_abs": speed_abs,
    }


_MOTION_PROFILE_24_CACHE = {}


def get_shot_motion_profile_24(f24, W, H, params, cut_overrides=None):
    """24fps-native 4-DOF low-frequency camera motion field (chorus1_cuts_handoff_001.md):
      - Moving cameras evaluate on 1s (24fps) with 1.45x cinema shutter bridge so rapid moves stay fluid;
      - Static shots, cut start frames, and F6e freeze are STRICTLY 0.0 (zero camera smear on F6e freeze!).
    """
    import timeline_24fps as t24
    ov = cut_overrides or {}
    rec = t24.get_shot_record_24(f24)
    sid, sg, fs, fe, cam_on_ones, smode, b0, b1 = rec
    zero_prof = {
        "g_tx": 0.0, "g_ty": 0.0, "g_roll": 0.0, "g_zoom": 0.0, "spd_g_w": 0.0,
        "s_tx": 0.0, "s_ty": 0.0, "s_roll": 0.0, "spd_s_w": 0.0,
        "cam_spd_w": 0.0, "roll_rad": 0.0, "speed_abs": 0.0,
    }
    if (not cam_on_ones) or smode in ("f6_freeze", "grey_placeholder", "f5_petal_macro", "f6_ink_macro", "f6_tip_macro"):
        return zero_prof

    max_delta = float(params.get("motion_temp_max_delta", 0.15))
    sec_cap = float(params.get("motion_secondary_cap", 0.30))
    ov_key = tuple(sorted(ov.items()))
    key = (sid, int(W), int(H), round(max_delta, 4), round(sec_cap, 3), ov_key)

    if key not in _MOTION_PROFILE_24_CACHE:
        n = fe - fs
        raw_g = np.zeros((n, 5), dtype=np.float32)
        raw_s = np.zeros((n, 5), dtype=np.float32)
        gx, gy = np.meshgrid(np.linspace(-0.34, 0.34, 5), np.linspace(-0.22, 0.22, 3))
        gx = gx.ravel(); gy = gy.ravel()
        rx_grid = gx * float(W)
        ry_grid = gy * float(H)
        shutter_mul = 1.45  # smooth 24fps shutter scaling linking <=5 deg/frame steps cleanly

        for k_loc in range(n):
            ff = fs + k_loc
            fi = t24.get_shot_info_24(ff, cut_overrides=ov)
            # First frame of moving shot uses forward finite difference on constant/high-speed cuts (F1b) or zero at start
            if k_loc == 0:
                if sid in ("05-01a", "05-01b"):
                    pa = t24.get_camera_pose_24(ff, cut_overrides=ov)
                    pb = t24.get_camera_pose_24(min(fe - 1, ff + 1), cut_overrides=ov)
                else:
                    continue
            else:
                if fi.get("dissolve_east", False):
                    continue
                pa = t24.get_camera_pose_24(ff - 1, cut_overrides=ov)
                pb = t24.get_camera_pose_24(ff, cut_overrides=ov)

            cam_p, cam_R = pb["pos"], pb["R"]
            h_above = max(0.6, float(cam_p[2] - tm.terrain_height(cam_p[0], cam_p[1])))
            d_ground = float(np.clip(h_above * 2.2, 2.2, 16.0))
            f_px = (pb["focal_mm"] / pb["sensor_width_mm"]) * float(W)
            rx_c = gx * (float(W) / f_px)
            ry_c = -gy * (float(H) / f_px)
            rays_c = np.column_stack([rx_c, ry_c, -np.ones_like(rx_c)])
            rays_w = rays_c @ cam_R.T
            rays_w /= (np.linalg.norm(rays_w, axis=1, keepdims=True) + 1e-8)
            pts_g = cam_p[None, :] + rays_w * d_ground
            pts_s = cam_p[None, :] + rays_w * 4500.0

            xga, yga, zga, _ = project_points(pts_g, pa["pos"], pa["R"], pa["focal_mm"], pa["sensor_width_mm"], W, H)
            xgb, ygb, zgb, _ = project_points(pts_g, pb["pos"], pb["R"], pb["focal_mm"], pb["sensor_width_mm"], W, H)
            ok_g = (zga > 0.1) & (zgb > 0.1)
            if np.sum(ok_g) >= 6:
                raw_g[k_loc] = _fit_lowfreq_field(rx_grid[ok_g], ry_grid[ok_g], (xgb - xga)[ok_g] * shutter_mul, (ygb - yga)[ok_g] * shutter_mul, sec_cap=sec_cap)

            xsa, ysa, zsa, _ = project_points(pts_s, pa["pos"], pa["R"], pa["focal_mm"], pa["sensor_width_mm"], W, H)
            xsb, ysb, zsb, _ = project_points(pts_s, pb["pos"], pb["R"], pb["focal_mm"], pb["sensor_width_mm"], W, H)
            ok_s = (zsa > 1.0) & (zsb > 1.0)
            if np.sum(ok_s) >= 6:
                raw_s[k_loc] = _fit_lowfreq_field(rx_grid[ok_s], ry_grid[ok_s], (xsb - xsa)[ok_s] * shutter_mul, (ysb - ysa)[ok_s] * shutter_mul, sec_cap=sec_cap)

        def _sm24(raw_mat):
            spd_w = raw_mat[:, 4] / float(W)
            out_mat = np.zeros_like(raw_mat)
            prev_s = 0.0
            for i in range(n):
                if spd_w[i] < 0.0028:
                    prev_s = 0.0
                    continue
                if i == 0 or prev_s < 0.0030:
                    s_cur = float(spd_w[i])
                else:
                    s_cur = float(np.clip(spd_w[i], prev_s * (1.0 - max_delta), prev_s * (1.0 + max_delta)))
                prev_s = s_cur
                if raw_mat[i, 4] > 1e-4:
                    sc = (s_cur * float(W)) / float(raw_mat[i, 4])
                    out_mat[i, :4] = raw_mat[i, :4] * sc
                    out_mat[i, 4] = s_cur
            return out_mat

        _MOTION_PROFILE_24_CACHE[key] = (fs, _sm24(raw_g), _sm24(raw_s))

    fs0, sm_g, sm_s = _MOTION_PROFILE_24_CACHE[key]
    idx = int(np.clip(f24 - fs0, 0, len(sm_g) - 1))
    g_spd_w = float(sm_g[idx, 4])
    s_spd_w = float(sm_s[idx, 4])
    cam_spd_w = max(g_spd_w, s_spd_w)
    abs_s0 = float(params.get("motion_speed_abs_start", 0.018))
    abs_s1 = float(params.get("motion_speed_abs_full", 0.068))
    abs_max = float(params.get("motion_speed_abs_max", 0.76))
    speed_abs = float(np.clip((g_spd_w - abs_s0) / max(abs_s1 - abs_s0, 1e-4), 0.0, 1.0) * abs_max)
    return {
        "g_tx": float(sm_g[idx, 0]), "g_ty": float(sm_g[idx, 1]),
        "g_roll": float(sm_g[idx, 2]), "g_zoom": float(sm_g[idx, 3]),
        "spd_g_w": g_spd_w,
        "s_tx": float(sm_s[idx, 0]), "s_ty": float(sm_s[idx, 1]),
        "s_roll": float(sm_s[idx, 2]), "spd_s_w": s_spd_w,
        "cam_spd_w": cam_spd_w,
        "roll_rad": float(sm_s[idx, 2]) if abs(sm_s[idx, 2]) > abs(sm_g[idx, 2]) else float(sm_g[idx, 2]),
        "speed_abs": speed_abs,
    }


def draw_curved_stroke(canvas, x0, y0, x1, y1, sag_px, hw_px, brush_mask, col0, col1=None, alpha_scale=1.0,
                       val_mod_tex=None, val_strength=0.0, char_mask=None, stroke_z=0.0, depth_buf=None,
                       force_behind_char=False, canvas_tooth=None, capillary_rim=None,
                       impasto_ridge=None, wet_mix=None, temp_shift=None, paper_state=None):
    """High-speed vectorized quadratic curved ribbon rasterizer with BILINEAR Strassmann brush sampling
    (Item 12: zero stair-stepping!), optional character-blockout occlusion guard, and Track 1 tactile gouache physics:
      - Canvas-anchored cold-press paper tooth dry-brush break-up (unified across overlapping strokes)
      - Impasto bristle-ridge directional lighting along stroke normal
      - Capillary rim pigment pooling along drying stroke edges
      - Controlled wet-on-wet pigment pickup (with chromatic similarity guard -> zero cyan muddying)
      - Warm/cool painterly temperature shifting instead of flat scalar luminance scaling.
    """
    H, W, _ = canvas.shape
    dx = x1 - x0
    dy = y1 - y0
    L = math.hypot(dx, dy)
    if L < 1.8 or hw_px < 0.75 or alpha_scale < 0.025:
        return

    tx = dx / L
    ty = dy / L
    nx = -ty
    ny = tx

    mx = 0.5 * (x0 + x1) + sag_px * nx
    my = 0.5 * (y0 + y1) + sag_px * ny
    pad = hw_px + 1.5
    bx0 = max(0, int(math.floor(min(x0, x1, mx) - pad)))
    bx1 = min(W, int(math.ceil(max(x0, x1, mx) + pad)))
    by0 = max(0, int(math.floor(min(y0, y1, my) - pad)))
    by1 = min(H, int(math.ceil(max(y0, y1, my) + pad)))
    if bx1 <= bx0 or by1 <= by0:
        return

    xs = np.arange(bx0, bx1, dtype=np.float32) + (0.5 - x0)
    ys = np.arange(by0, by1, dtype=np.float32) + (0.5 - y0)

    inv_L = 1.0 / L
    u = xs[None, :] * (tx * inv_L) + ys[:, None] * (ty * inv_L)
    d = xs[None, :] * nx + ys[:, None] * ny

    if abs(sag_px) > 0.6:
        y_c = (4.0 * sag_px) * u * (1.0 - u)
        slope = (4.0 * sag_px * inv_L) * (1.0 - 2.0 * u)
        v = (d - y_c) / (hw_px * np.sqrt(1.0 + slope * slope))
    else:
        v = d * (1.0 / hw_px)

    mask = (u >= 0.0) & (u <= 1.0) & (v >= -1.0) & (v <= 1.0)
    # Protect closer grey-blockout character pixels (obj_id==9) from background ground/grass strokes!
    if char_mask is not None and depth_buf is not None:
        cm_p = char_mask[by0:by1, bx0:bx1]
        if cm_p.any():
            if force_behind_char:
                mask = mask & (~cm_p)
            else:
                db_p = depth_buf[by0:by1, bx0:bx1]
                mask = mask & (~(cm_p & (stroke_z > db_p + 0.03)))
    if not mask.any():
        return

    cfg = _ACTIVE_PAINT_CFG
    ct = cfg["canvas_tooth"] if canvas_tooth is None else float(canvas_tooth)
    cr = cfg["capillary_rim"] if capillary_rim is None else float(capillary_rim)
    ir = cfg["impasto_ridge"] if impasto_ridge is None else float(impasto_ridge)
    wm = cfg["wet_mix"] if wet_mix is None else float(wet_mix)
    ts = cfg["temp_shift"] if temp_shift is None else float(temp_shift)
    ps = cfg["paper_state"] if paper_state is None else int(paper_state)

    u_m = u[mask]
    v_m = 0.5 * v[mask] + 0.5
    a_raw = _sample_bilinear(brush_mask, u_m, v_m)

    # Gate paper-tooth break-up, impasto ridge micro-shading & capillary rim by stroke width so thin grass tips
    # stay crisp and fluid without speckling, while wide/medium gouache strokes retain rich tooth & impasto!
    width_factor = float(np.clip((hw_px - 4.0) / 10.0, 0.0, 1.0))
    ridge_width_factor = float(np.clip((hw_px - 6.0) / 10.0, 0.0, 1.0))
    ct_eff = ct * width_factor
    ir_eff = ir * ridge_width_factor
    # Attenuate default capillary rim on opaque gouache strokes (alpha_scale >= 0.85) so bright overlapping
    # gouache bodies never develop dirty internal seam lines while watercolor washes keep organic edge pooling.
    opaque_att = float(np.clip(1.35 - 0.85 * alpha_scale, 0.35, 1.0))
    cr_eff = cr * width_factor * opaque_att

    # 1) Canvas-anchored cold-press paper tooth dry-brush break-up (peaks catch paint, valleys reveal underpainting)
    p_m = None
    if ct_eff > 1e-4:
        paper = get_cold_press_tooth(H, W, state=ps)
        p_m = paper[by0:by1, bx0:bx1][mask]
        # Dry-brush transition zone peaks where brush deposit is partial (feibai tail, bristle splits, edges)
        dry_zone = 4.0 * a_raw * (1.0 - a_raw) * (0.72 + 0.56 * u_m)
        a_eff = np.clip(a_raw + ct_eff * dry_zone * p_m * 0.64, 0.0, 1.0)
    else:
        a_eff = a_raw
    a = a_eff * alpha_scale

    patch = canvas[by0:by1, bx0:bx1]
    dst = patch[mask]
    if col1 is not None:
        uk = u_m[:, None]
        col = col0[None, :] * (1.0 - uk) + col1[None, :] * uk
    else:
        col = np.broadcast_to(col0[None, :], (len(u_m), 3)).copy()

    # 2) Bristle value modulation + directional impasto bristle-ridge lighting + paper tooth micro-granulation
    vm_total = None
    if val_mod_tex is not None and val_strength > 1e-4:
        vm = _sample_bilinear(val_mod_tex, u_m, v_m) * float(val_strength)
        vm_total = vm
        if ir_eff > 1e-4:
            # Cross-ridge slope dotted with upper-left Swedish summer sunlight (-0.65, -0.76)
            light_dot = nx * (-0.65) + ny * (-0.76)
            if abs(light_dot) > 0.04:
                vm_p = _sample_bilinear(val_mod_tex, u_m, np.clip(v_m + 0.018, 0.0, 1.0))
                vm_n = _sample_bilinear(val_mod_tex, u_m, np.clip(v_m - 0.018, 0.0, 1.0))
                ridge_lit = (vm_p - vm_n) * (light_dot * ir_eff * 0.42)
                vm_total = vm_total + ridge_lit
    if p_m is not None and ct_eff > 1e-4:
        gran = p_m * (0.030 * ct_eff)
        vm_total = gran if vm_total is None else (vm_total + gran)

    if vm_total is not None:
        col = pal.apply_painterly_temp_shift(col, vm_total, temp_strength=ts, min_val=0.035, max_val=0.96)

    # 3) Capillary rim pigment pooling along drying stroke boundary & bristle splits
    if cr_eff > 1e-4:
        rim_w = np.clip(1.0 - np.abs(a_raw - 0.44) / 0.36, 0.0, 1.0) * (a_raw > 0.08)
        if np.any(rim_w > 0.02):
            col = pal.capillary_rim_darken(col, rim_w * (cr_eff * 0.62), temp_strength=ts)

    # 4) Controlled wet-on-wet pigment pickup (harmonizes overlapping washes without muddying complementary edges!)
    if wm > 1e-4:
        diff_sq = np.sum((col - dst) ** 2, axis=1)
        sim = np.exp(-3.2 * diff_sq)
        pickup = np.clip(wm * sim * (0.38 + 0.62 * u_m) * (1.0 - 0.42 * a_eff), 0.0, 0.42)
        col = col + (dst - col) * pickup[:, None]

    patch[mask] = dst + (col - dst) * a[:, None]


def draw_stamp(canvas, cx, cy, rx, ry, angle_rad, alpha_tex, col_base, edge_tex=None, col_edge=None,
               alpha_scale=1.0, val_tex=None, val_strength=0.0,
               canvas_tooth=None, capillary_rim=None, temp_shift=None, paper_state=None):
    """Fast rotated elliptical stamp with BILINEAR sampling, canvas-anchored paper tooth,
    capillary pigment pooling, and painterly warm/cool modulation (Item 12 + Track 1!)."""
    H, W, _ = canvas.shape
    rmax = max(rx, ry) + 1.5
    if rmax < 1.3 or alpha_scale < 0.02:
        return
    bx0 = max(0, int(math.floor(cx - rmax)))
    bx1 = min(W, int(math.ceil(cx + rmax)))
    by0 = max(0, int(math.floor(cy - rmax)))
    by1 = min(H, int(math.ceil(cy + rmax)))
    if bx1 <= bx0 or by1 <= by0:
        return

    xs = np.arange(bx0, bx1, dtype=np.float32) + (0.5 - cx)
    ys = np.arange(by0, by1, dtype=np.float32) + (0.5 - cy)
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    lx = (xs[None, :] * ca + ys[:, None] * sa) / max(rx, 0.8)
    ly = (-xs[None, :] * sa + ys[:, None] * ca) / max(ry, 0.8)

    mask = (lx >= -1.0) & (lx <= 1.0) & (ly >= -1.0) & (ly <= 1.0)
    if not mask.any():
        return

    cfg = _ACTIVE_PAINT_CFG
    ct = cfg["canvas_tooth"] if canvas_tooth is None else float(canvas_tooth)
    cr = cfg["capillary_rim"] if capillary_rim is None else float(capillary_rim)
    ts = cfg["temp_shift"] if temp_shift is None else float(temp_shift)
    ps = cfg["paper_state"] if paper_state is None else int(paper_state)

    uf = 0.5 * lx[mask] + 0.5
    vf = 0.5 * ly[mask] + 0.5
    a_raw = _sample_bilinear(alpha_tex, uf, vf)

    p_m = None
    has_wc_edge = (edge_tex is not None and col_edge is not None)
    if ct > 1e-4:
        paper = get_cold_press_tooth(H, W, state=ps)
        p_m = paper[by0:by1, bx0:bx1][mask]
        dry_zone = 4.0 * a_raw * (1.0 - a_raw)
        a_eff = np.clip(a_raw + ct * dry_zone * p_m * 0.56, 0.0, 1.0)
        if has_wc_edge:
            # Translucent watercolor body: cold-press paper peaks slightly thin the interior wash while valleys hold richer pigment
            body_mask = np.clip((a_raw - 0.55) / 0.45, 0.0, 1.0)
            a_eff = np.clip(a_eff * (1.0 - 0.22 * ct * body_mask * np.maximum(p_m, 0.0)), 0.0, 1.0)
    else:
        a_eff = a_raw
    a = a_eff * alpha_scale

    if has_wc_edge:
        e_raw = _sample_bilinear(edge_tex, uf, vf)
        if p_m is not None and (ct > 1e-4 or cr > 1e-4):
            # Organic watercolor capillary drying rim: pigment settles deeper into paper valleys along drying boundary
            e_eff = np.clip(e_raw * (1.28 + 0.85 * cr + 0.55 * ct * (-p_m)), 0.0, 0.96)
        else:
            e_eff = e_raw
        e = e_eff[:, None]
        col = col_base[None, :] * (1.0 - e) + col_edge[None, :] * e
    else:
        col = np.broadcast_to(col_base[None, :], (len(uf), 3)).copy()

    vm_total = None
    if val_tex is not None and val_strength > 1e-4:
        v_mul = float(val_strength) * (1.42 if (has_wc_edge and ct > 1e-4) else 1.0)
        vm_total = _sample_bilinear(val_tex, uf, vf) * v_mul
    if p_m is not None and ct > 1e-4:
        gran_k = (0.115 * ct) if has_wc_edge else (0.028 * ct)
        gran = p_m * gran_k
        vm_total = gran if vm_total is None else (vm_total + gran)

    if vm_total is not None:
        col = pal.apply_painterly_temp_shift(col, vm_total, temp_strength=ts, min_val=0.04, max_val=0.95)

    # Subtle capillary rim pooling along drying boundary (reinforces watercolor ink rim without glow/cyan)
    if cr > 1e-4:
        rim_scale = 0.88 if has_wc_edge else 0.52
        rim_w = np.clip(1.0 - np.abs(a_raw - 0.46) / 0.38, 0.0, 1.0) * (a_raw > 0.08)
        if np.any(rim_w > 0.02):
            col = pal.capillary_rim_darken(col, rim_w * (cr * rim_scale), temp_strength=ts)

    patch = canvas[by0:by1, bx0:bx1]
    dst = patch[mask]
    patch[mask] = dst + (col - dst) * a[:, None]


def draw_painterly_wildflower(canvas, cx, cy, rx, ry, angle_rad, brushes, fi,
                              col_petal, col_core, alpha_scale=0.92, col_shadow=None):
    """Track 1: Paint an organic, asymmetric wildflower gouache dab cluster grounded into surrounding grass
    with a subtle stem/nestle shadow dab, cupped warm/cool petal shading, and off-center warm pollen core.
    Falls back cleanly to legacy stamp when tactile paint is disabled.
    """
    flw_p = brushes["flower_petal"]
    flw_c = brushes["flower_core"]
    flw_v = brushes.get("flower_val")
    idx = int(fi) % len(flw_p)
    cfg = _ACTIVE_PAINT_CFG

    if not cfg["enabled"]:
        draw_stamp(canvas, cx, cy, rx, ry, angle_rad, flw_p[idx], col_petal, alpha_scale=alpha_scale)
        draw_stamp(canvas, cx, cy, rx, ry, angle_rad, flw_c[idx], col_core, alpha_scale=min(0.95, alpha_scale * 1.02))
        return

    # 1) Subtle grounded nestle shadow & short grass-stem tuck beneath bloom (anchors flower into meadow!)
    sh_c = col_shadow if col_shadow is not None else (pal.GRASS_DARK * 0.72 + pal.MOON_BLUE * 0.22).astype(np.float32)
    draw_stamp(
        canvas, cx + 0.16 * rx, cy + 0.24 * ry, rx * 0.88, ry * 0.76, angle_rad + 0.2,
        flw_p[idx], sh_c, alpha_scale=0.28 * alpha_scale, capillary_rim=0.0,
    )
    # 2) Organic asymmetric gouache petal cluster with warm/cool concave shading & canvas-tooth edges
    v_tex = flw_v[idx] if flw_v is not None else None
    draw_stamp(
        canvas, cx, cy, rx, ry, angle_rad, flw_p[idx], col_petal,
        alpha_scale=alpha_scale, val_tex=v_tex, val_strength=0.14,
    )
    # 3) Warm slightly-offset ochre-cream pollen core dab
    draw_stamp(
        canvas, cx - 0.04 * rx, cy - 0.03 * ry, rx * 0.92, ry * 0.90, angle_rad,
        flw_c[idx], col_core, alpha_scale=min(0.96, alpha_scale * 1.04),
        val_tex=v_tex, val_strength=0.08,
    )


def build_sky_background(H, W, cam_R, focal_mm, sensor_w_mm, sky):
    """Compute exact per-pixel analytical sky gradient from camera ray elevation (zero gaps ever!).
    Item 7 (Rev02_001): For Afternoon Warm Gold (Sky 2), add directional low-sun afternoon warmth glow
    toward the western horizon so overhead upward shots NEVER read as flat uniform sand!
    """
    f_px = (focal_mm / sensor_w_mm) * float(W)
    xs = (np.arange(W, dtype=np.float32) + 0.5 - 0.5 * W) / f_px
    ys = (0.5 * H - (np.arange(H, dtype=np.float32) + 0.5)) / f_px
    # World ray direction: d = x * R[:,0] + y * R[:,1] - R[:,2]
    r_len = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2 + 1.0)
    rx = (xs[None, :] * float(cam_R[0, 0]) + ys[:, None] * float(cam_R[0, 1]) - float(cam_R[0, 2])) / r_len
    ry = (xs[None, :] * float(cam_R[1, 0]) + ys[:, None] * float(cam_R[1, 1]) - float(cam_R[1, 2])) / r_len
    rz = (xs[None, :] * float(cam_R[2, 0]) + ys[:, None] * float(cam_R[2, 1]) - float(cam_R[2, 2])) / r_len
    elev = np.arcsin(np.clip(rz, -1.0, 1.0))
    bg = pal.sky_gradient_color(elev, sky).astype(np.float32)

    # Sky 2 Afternoon Warm Gold (grass_tint[0] > 1.03 and ambient_mix < 0.30): add clear sunlit directional gradient!
    g_r = float(sky["grass_tint"][0])
    amix = float(sky["ambient_mix"])
    if g_r > 1.02 and amix < 0.32:
        w2 = float(np.clip((g_r - 1.02) / 0.16, 0.0, 1.0))
        sd = sky["sun_dir"]
        sd = sd / (np.linalg.norm(sd) + 1e-8)
        sun_dot = np.clip(rx * float(sd[0]) + ry * float(sd[1]) + rz * float(sd[2]), -1.0, 1.0)
        # Round S4f: Radiant luminous Swedish afternoon gold (ZERO dusty khaki/grey from zenith blue mixing!)
        # Sweeps smoothly from sunlit pale gold (west/left) -> warm luminous cream-ivory (center) -> soft airy pale sky (far right)
        t_warm = np.clip((sun_dot + 0.80) / 1.15, 0.0, 1.0)
        t_warm = t_warm * t_warm * (3.0 - 2.0 * t_warm)
        c_cool_sky = np.array([0.705, 0.820, 0.925], dtype=np.float32)  # airy high pale sky blue at far-east corner
        c_mid_crm  = np.array([0.985, 0.955, 0.855], dtype=np.float32)  # clean sunlit cream-ivory bridge
        c_warm_sun = np.array([0.992, 0.892, 0.595], dtype=np.float32)  # radiant luminous pale golden sunlight
        t1 = np.clip(t_warm / 0.32, 0.0, 1.0)[..., None]
        t2 = np.clip((t_warm - 0.32) / 0.68, 0.0, 1.0)[..., None]
        seg1 = c_cool_sky[None, None, :] * (1.0 - t1) + c_mid_crm[None, None, :] * t1
        seg2 = c_mid_crm[None, None, :] * (1.0 - t2) + c_warm_sun[None, None, :] * t2
        dir_tint = np.where((t_warm < 0.32)[..., None], seg1, seg2)
        bg = bg * (1.0 - 0.95 * w2) + dir_tint * (0.95 * w2)

    return np.clip(bg, 0.035, 0.96).astype(np.float32)


def _paint_cel_character_pass(canvas, base_rgb, char_mask, brushes, sky, shot, info, frame_idx, b_state, b_pos_px,
                              cam_pos=None, cam_R=None, focal_mm=35.0, sensor_w_mm=36.0, override_info=None,
                              eff_abstraction=0.0):
    """chorus1_revision_03.md Item 2b + Rev02 Items 1 & 6:
    Authentic hand-painted Cel gouache strictly LOCKED to 3D object surface (ZERO texture swimming/bubbling!):
      1. Grounded contact shadow hugging Amy_Lying on pressed meadow grass.
      2. Clean 2-3 tier flat Cel color blocks per material zone (light cotton shirt, dark slate-navy trousers,
         pale skin, dark hair) — ZERO dark-blue speckles/blotches on F1 Anchor 1!
      3. 3D OBJECT-SPACE LOCKED surface brushstrokes anchored at fixed body coordinates on Amy's torso/arms/legs
         projected through current camera (ZERO random screen-pixel resampling -> when camera & person are still,
         texture stays 100% locked with ONLY Appendix 6.12 +-1px 3-state line boil!).
      4. On 05-03a (Anchor 3): crisp tailored light cotton shirt collar band, V-neck lapel, shoulder seam &
         clean 2-tier cloth-fold shadow planes so shoulder & shirt read unmistakably as fabric, NEVER grey stone!
      5. On lying-ground shots: 52 deterministic 3D world-locked edge grass blades overlapping Amy's outer rim.
    """
    H, W, _ = canvas.shape
    s = float(H) / 720.0
    ys_c, xs_c = np.where(char_mask)
    if len(xs_c) < 20:
        return
    bx0, bx1 = int(xs_c.min()), int(xs_c.max()) + 1
    by0, by1 = int(ys_c.min()), int(ys_c.max()) + 1
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    if shot == "F1" and eff_abstraction > 0.32 and max(bw, bh) < 95 * s:
        return
    sid_c = info.get("shot_id", "")
    is_f3a = (override_info is None and (sid_c == "05-03a" or (sid_c == "" and shot == "F3" and info.get("special_mode") != "f3b_hat_hold")))
    is_f4b_hand = (override_info is None and (sid_c == "05-04b" or (sid_c == "" and shot == "F4" and float(info.get("local_beat", 0.0)) >= 8.5)))
    is_f6c_tip = (override_info is None and shot == "F6")
    is_lying_ground = (
        (override_info is not None)
        or (shot == "F1")
        or (shot == "F4" and float(info.get("local_beat", 0.0)) < 8.5)
    )

    # 1) Grounded contact shadow directly beneath Amy_Lying on painted grass (F1, F4 overhead, turnaround/aerial!)
    if is_lying_ground and not is_f3a:
        sh_col = pal.grass_color_for_sky(pal.GRASS_DARK * 0.56 + pal.MOON_BLUE * 0.28, sky).astype(np.float32)
        rad_sh = max(int(round(3 * s)), min(int(round(16 * s)), int(round(0.062 * min(bw, bh)))))
        ox_s = max(int(round(2 * s)), rad_sh // 2)
        oy_s = max(int(round(2 * s)), rad_sh // 2)
        pad = rad_sh + int(round(6 * s))
        sy0, sy1 = max(0, by0 - pad), min(H, by1 + pad)
        sx0, sx1 = max(0, bx0 - pad), min(W, bx1 + pad)
        sub_m = char_mask[sy0:sy1, sx0:sx1]
        dil = np.zeros_like(sub_m, dtype=np.float32)
        for dy in (-rad_sh, -rad_sh // 2, 0, rad_sh // 2, rad_sh):
            for dx in (-rad_sh, -rad_sh // 2, 0, rad_sh // 2, rad_sh):
                sy_src0 = max(0, -dy - oy_s)
                sy_src1 = sub_m.shape[0] - max(0, dy + oy_s)
                sx_src0 = max(0, -dx - ox_s)
                sx_src1 = sub_m.shape[1] - max(0, dx + ox_s)
                sy_dst0 = max(0, dy + oy_s)
                sy_dst1 = sub_m.shape[0] - max(0, -dy - oy_s)
                sx_dst0 = max(0, dx + ox_s)
                sx_dst1 = sub_m.shape[1] - max(0, -dx - ox_s)
                if sy_src1 > sy_src0 and sx_src1 > sx_src0:
                    dil[sy_dst0:sy_dst1, sx_dst0:sx_dst1] += sub_m[sy_src0:sy_src1, sx_src0:sx_src1]
        dil = np.clip(dil / 11.0, 0.0, 1.0)
        sh_a = dil * (~sub_m).astype(np.float32) * 0.48
        if np.any(sh_a > 0.01):
            patch = canvas[sy0:sy1, sx0:sx1]
            patch[:] = patch * (1.0 - sh_a[..., None]) + sh_col[None, None, :] * sh_a[..., None]

    # 2) Clean 2-3 Tier Flat Cel Color Blocks (ZERO dark-blue blotches on F1, ZERO bubbling on F4!)
    sub_rgb = base_rgb[by0:by1, bx0:bx1].astype(np.float32)
    local_mask = char_mask[by0:by1, bx0:bx1]
    char_buf = sub_rgb.copy()

    if is_lying_ground or is_f3a:
        r_c, g_c, b_c = sub_rgb[..., 0], sub_rgb[..., 1], sub_rgb[..., 2]
        lum_c = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
        blue_exc = b_c - r_c
        warm_exc = r_c - b_c

        # Classify material zones cleanly (restrict hair strictly to head side on F1; absorb Y-Bot hip-joint sphere!)
        if shot == "F1" and not is_f3a:
            xx_l = np.arange(bw, dtype=np.float32)[None, :] / float(max(bw, 1))
            yy_l = np.arange(bh, dtype=np.float32)[:, None] / float(max(bh, 1))
            in_head_zone = (xx_l > 0.83) & (yy_l < 0.44)
            in_hand_zone = (xx_l > 0.67) & (xx_l < 0.85) & (yy_l > 0.46)
            in_hip_joint = (xx_l > 0.56) & (xx_l < 0.74) & (yy_l > 0.26) & (yy_l < 0.62)
            in_leg_zone = xx_l < 0.63
            is_hair = local_mask & in_head_zone & (lum_c < 0.28)
            is_trouser = local_mask & (~is_hair) & (
                (lum_c < 0.47)
                | ((blue_exc > 0.055) & (lum_c < 0.58))
                | (in_leg_zone & (lum_c < 0.68))
                | (in_hip_joint & (lum_c < 0.72))
            )
            # True Cycles skin has r > g > b (r - g > 0.022), whereas sunlit warm-ivory shirt has r ~= g!
            is_skin = local_mask & (~is_hair) & (~is_trouser) & (in_head_zone | in_hand_zone) & (
                ((r_c - g_c) > 0.022) & (warm_exc > 0.032) & (lum_c < 0.86)
            )
        else:
            is_hair = local_mask & (lum_c < 0.20)
            is_trouser = local_mask & (~is_hair) & ((lum_c < 0.47) | ((blue_exc > 0.055) & (lum_c < 0.58)))
            is_skin = local_mask & (~is_hair) & (~is_trouser) & ((r_c - g_c) > 0.022) & (warm_exc > 0.038) & (lum_c < 0.86)
            if override_info is None and sid_c == "05-04a":
                xx_4 = np.arange(bw, dtype=np.float32)[None, :] / float(max(bw, 1))
                yy_4 = np.arange(bh, dtype=np.float32)[:, None] / float(max(bh, 1))
                in_outer_hands = local_mask & ((xx_4 < 0.18) | (xx_4 > 0.82)) & (yy_4 > 0.44) & (yy_4 < 0.68)
                is_hair = is_hair & (~in_outer_hands)
                is_trouser = is_trouser & (~in_outer_hands)
                is_skin = is_skin | (in_outer_hands & (lum_c < 0.78))
        is_shirt = local_mask & (~is_hair) & (~is_trouser) & (~is_skin)

        # Round S3b: Crisp airy Moebius gouache Cel tones (warm ivory shirt, cool sky-shadow fold, harmonious slate trousers)
        shirt_lit = np.array([0.940, 0.926, 0.890], dtype=np.float32)
        shirt_mid = np.array([0.868, 0.874, 0.888], dtype=np.float32)
        shirt_shd = np.array([0.775, 0.798, 0.842], dtype=np.float32)
        trou_lit  = np.array([0.405, 0.452, 0.548], dtype=np.float32)
        trou_shd  = np.array([0.315, 0.362, 0.458], dtype=np.float32)
        skin_lit  = np.array([0.915, 0.835, 0.775], dtype=np.float32)
        skin_shd  = np.array([0.800, 0.718, 0.665], dtype=np.float32)
        hair_col  = np.array([0.205, 0.235, 0.320], dtype=np.float32)

        char_buf[is_shirt] = np.where(
            (lum_c[is_shirt] > 0.70)[:, None], shirt_lit,
            np.where((lum_c[is_shirt] > 0.54)[:, None], shirt_mid, shirt_shd)
        )
        char_buf[is_trouser] = np.where((lum_c[is_trouser] > 0.28)[:, None], trou_lit, trou_shd)
        char_buf[is_skin] = np.where((lum_c[is_skin] > 0.62)[:, None], skin_lit, skin_shd)
        char_buf[is_hair] = hair_col

        # Round 7 (05-04a overhead lying figure): Sculpted warm-cream/periwinkle shirt folds,
        # directional indigo-slate denim shading, and warm-to-cool painterly arm/head shading!
        if override_info is None and sid_c == "05-04a" and max(bw, bh) >= 36 * s:
            yy_o, xx_o = np.mgrid[0:bh, 0:bw].astype(np.float32)
            uf_o = xx_o / float(max(bw, 1))
            vf_o = yy_o / float(max(bh, 1))

            # 2a) Sculpted gouache shirt-fold shading (warm cream sunlit crests vs cool periwinkle fold hollows)
            if np.any(is_shirt):
                sh_fold_w = (
                    0.50 * np.sin((uf_o - 0.48) * 11.0 + (vf_o - 0.28) * 17.5)
                    + 0.32 * np.cos((uf_o - 0.35) * 15.0 - (vf_o - 0.32) * 10.5)
                )
                sh_grad = np.clip(0.56 - 0.40 * (uf_o - 0.46) - 0.28 * (vf_o - 0.25) + 0.26 * sh_fold_w, 0.0, 1.0)
                t_hi_s = np.clip((sh_grad - 0.56) / 0.24, 0.0, 1.0)[..., None]
                t_lo_s = np.clip((sh_grad - 0.28) / 0.26, 0.0, 1.0)[..., None]
                sh_sculpt = (
                    np.array([0.645, 0.695, 0.805], dtype=np.float32) * (1.0 - t_lo_s)
                    + shirt_mid * (t_lo_s * (1.0 - t_hi_s))
                    + np.array([0.955, 0.935, 0.870], dtype=np.float32) * (t_lo_s * t_hi_s)
                )
                char_buf[is_shirt] = char_buf[is_shirt] * 0.28 + sh_sculpt[is_shirt] * 0.72

            # 2b) Directional indigo/slate denim fabric planes on jeans
            if np.any(is_trouser):
                dn_wave = 0.50 * np.sin((uf_o - 0.50) * 18.0 + vf_o * 8.0)
                dn_t = np.clip(0.52 - 0.45 * (uf_o - 0.46) + 0.25 * dn_wave, 0.0, 1.0)[..., None]
                dn_sculpt = (
                    np.array([0.245, 0.288, 0.405], dtype=np.float32) * (1.0 - dn_t)
                    + np.array([0.435, 0.488, 0.602], dtype=np.float32) * dn_t
                )
                char_buf[is_trouser] = char_buf[is_trouser] * 0.45 + dn_sculpt[is_trouser] * 0.55

            # 2c) Warm-to-cool painterly arm/face shading & cool-indigo hair crown sheen
            if np.any(is_skin):
                sk_t = np.clip(0.60 - 0.55 * (uf_o - 0.48) - 0.20 * (vf_o - 0.35), 0.0, 1.0)[..., None]
                sk_sculpt = skin_shd * (1.0 - sk_t) + skin_lit * sk_t
                char_buf[is_skin] = char_buf[is_skin] * 0.48 + sk_sculpt[is_skin] * 0.52
            if np.any(is_hair):
                hr_t = np.clip(0.65 - 0.70 * (uf_o - 0.45) - 0.45 * vf_o, 0.0, 1.0)[..., None]
                hr_sculpt = np.array([0.165, 0.195, 0.295], dtype=np.float32) * (1.0 - hr_t) + np.array([0.285, 0.328, 0.455], dtype=np.float32) * hr_t
                char_buf[is_hair] = char_buf[is_hair] * 0.50 + hr_sculpt[is_hair] * 0.50

            # Directional screen-locked brush strokes on shirt folds & denim legs (works with or without cam_pos!)
            sw_4a = brushes["sweep"]
            sw_4av = brushes.get("sweep_val")
            fl_4a = brushes["flat"]
            fl_4av = brushes.get("flat_val")
            paint_4a = char_buf.copy()
            for k4, (u0, v0, u1, v1, sag4, hw4, col4, alp4, use_fl4) in enumerate([
                (0.28, 0.20, 0.64, 0.28, -2.5, 4.2, np.array([0.952, 0.934, 0.880], dtype=np.float32), 0.58, True),
                (0.32, 0.31, 0.68, 0.38,  2.2, 3.8, np.array([0.705, 0.748, 0.835], dtype=np.float32), 0.56, False),
                (0.28, 0.39, 0.66, 0.46, -2.0, 3.6, np.array([0.945, 0.928, 0.882], dtype=np.float32), 0.54, False),
                (0.34, 0.54, 0.38, 0.88, -1.8, 3.8, np.array([0.435, 0.488, 0.602], dtype=np.float32), 0.58, False),
                (0.62, 0.54, 0.66, 0.88,  1.8, 3.8, np.array([0.255, 0.300, 0.415], dtype=np.float32), 0.56, False),
            ]):
                b_a4 = fl_4a if use_fl4 else sw_4a
                v_a4 = fl_4av if use_fl4 else sw_4av
                bi4 = k4 % len(b_a4)
                draw_curved_stroke(
                    paint_4a, u0 * bw, v0 * bh, u1 * bw, v1 * bh,
                    sag4 * s, hw4 * s, b_a4[bi4], col4, None, alp4,
                    val_mod_tex=(v_a4[bi4] if v_a4 is not None else None), val_strength=0.048,
                    capillary_rim=0.0,
                )
            char_buf[is_shirt] = paint_4a[is_shirt]
            char_buf[is_trouser] = paint_4a[is_trouser]
    elif is_f4b_hand:
        # Round S8b (Kills anti_07 flat sticker hand AND r08 vertical stripes!):
        # Genuine backlit Moebius anime hand + tailored white cotton shirt cuff (100% locked to 3D silhouette!):
        #   - Soft warm translucent backlit sunlight wrapping fingers, finger-webs & thumb edge
        #   - Cool backlit shadowed dorsal palm core + sculpted metacarpal/knuckle value planes (ZERO vertical stripes!)
        #   - Smooth curved white cotton shirt cuff at wrist with clean periwinkle-slate linen fold shadows!
        lum_h = 0.299 * sub_rgb[..., 0] + 0.587 * sub_rgb[..., 1] + 0.114 * sub_rgb[..., 2]
        yy_h, xx_h = np.mgrid[0:bh, 0:bw].astype(np.float32)
        fy_h = yy_h / max(float(bh), 1.0)
        fx_h = xx_h / max(float(bw), 1.0)

        # Smooth interior distance field from SKY-ADJACENT silhouette boundary (keep bottom viewport crop solid!)
        dist_in = np.zeros((bh, bw), dtype=np.float32)
        cur_m = local_mask.copy()
        n_er_h = int(round(20 * s))
        for step_d in range(1, n_er_h):
            if not np.any(cur_m):
                break
            er = cur_m.copy()
            er[1:, :] &= cur_m[:-1, :]
            er[:-1, :] &= cur_m[1:, :]
            er[:, 1:] &= cur_m[:, :-1]
            er[:, :-1] &= cur_m[:, 1:]
            # Treat top/left/right box borders as open sky unless flush with viewport crop, NEVER bottom viewport crop!
            if by0 > 0:
                er[0, :] = False
            if by1 < H:
                er[-1, :] = False
            if bx0 > 0:
                er[:, 0] = False
            if bx1 < W:
                er[:, -1] = False
            dist_in[cur_m & (~er)] = float(step_d)
            cur_m = er
        dist_in[cur_m] = float(n_er_h)

        # Smooth box blur on lum_h -> 100% eliminates 1-sample Cycles stipple noise for razor-clean anime Cel bands!
        lum_sm = lum_h.copy()
        n_blur_h = int(round(7 * s * s))
        for _ in range(n_blur_h):
            pl = np.pad(lum_sm, 1, mode='edge')
            lum_sm = (
                pl[:-2, :-2] + pl[:-2, 1:-1] + pl[:-2, 2:]
                + pl[1:-1, :-2] + pl[1:-1, 1:-1] + pl[1:-1, 2:]
                + pl[2:, :-2] + pl[2:, 1:-1] + pl[2:, 2:]
            ) / 9.0

        # 100% 3D-LOCKED white cotton shirt cuff detected directly from live rig forearm material (B - R > 0.12)!
        # Fit a crisp tailored wrist cuff line across the top of raw_cuff to remove low-poly quad sawtooth edges!
        raw_cuff = local_mask & ((sub_rgb[..., 2] - sub_rgb[..., 0]) > 0.12)
        is_cuff = raw_cuff.copy()
        cuff_y_line = None
        if int(raw_cuff.sum()) > int(round(120 * s * s)):
            cols_c = np.where(np.any(raw_cuff, axis=0))[0]
            top_x, top_y = [], []
            min_y_skin = int(round(2 * s))
            look_skin = int(round(6 * s))
            for xc_col in cols_c:
                ys_col = np.where(raw_cuff[:, xc_col])[0]
                if len(ys_col) > 0:
                    y0_c = int(ys_col[0])
                    # Only include wrist seam columns that touch skin above (not outer diagonal forearm edges!)
                    if y0_c >= min_y_skin and np.any(local_mask[max(0, y0_c - look_skin):y0_c, xc_col] & (~raw_cuff[max(0, y0_c - look_skin):y0_c, xc_col])):
                        top_x.append(float(xc_col))
                        top_y.append(float(y0_c))
            if len(top_x) >= int(round(12 * s)):
                tx_a = np.array(top_x, dtype=np.float32)
                ty_a = np.array(top_y, dtype=np.float32)
                slope_c, int_c = np.polyfit(tx_a, ty_a, 1)
                slope_c = float(np.clip(slope_c, -0.55, 0.55))
                # Gentle natural curved cuff arch bowing 3*s px upward across the wrist center
                cx_seam = float(np.median(tx_a))
                hw_seam = max(float(tx_a.max() - tx_a.min()) * 0.5, 10.0 * s)
                arch_c = -3.0 * s * np.clip(1.0 - ((xx_h - cx_seam) / hw_seam) ** 2, 0.0, 1.0)
                cuff_y_line = slope_c * xx_h + int_c + arch_c
                # Restrict cleanly to forearm side (within +-14*s px of raw_cuff vertically so thumb NEVER gets touched!)
                y_cuff_min = float(np.percentile(ty_a, 10)) - 12.0 * s
                is_cuff = local_mask & (yy_h >= cuff_y_line) & (yy_h >= y_cuff_min)
        is_hand = local_mask & (~is_cuff)

        # Round 21 + 54: Sculptural backlit gouache hand (#F4C49C sunlit peach-apricot knuckle/metacarpal planes
        # vs #BD7052-#964F3A warm rose-terracotta palm hollow, tight directional #FFF4CC sunlit finger rim!)
        # + chiseled cream-white (#FAF6EC) & cool periwinkle-slate (#7E90B8-#9AAAD0) wrinkled shirt cuff!
        hand_deep = np.array([0.588, 0.310, 0.227], dtype=np.float32)  # #964F3A deep rose-sienna dorsal shadow hollow
        hand_shd  = np.array([0.741, 0.439, 0.322], dtype=np.float32)  # #BD7052 warm rose-terracotta palm hollow
        hand_mid  = np.array([0.957, 0.769, 0.612], dtype=np.float32)  # #F4C49C sunlit peach-apricot knuckle/metacarpal plane
        hand_rim  = np.array([0.960, 0.932, 0.784], dtype=np.float32)  # #FFF4CC crisp directional golden-cream sunlit rim
        hand_line = np.array([0.525, 0.340, 0.275], dtype=np.float32)  # delicate warm sienna contour line
        cuff_lit  = np.array([0.958, 0.946, 0.910], dtype=np.float32)  # #FAF6EC chiseled sunlit cream-white linen
        cuff_mid  = np.array([0.848, 0.870, 0.920], dtype=np.float32)  # mid white cotton linen
        cuff_shd  = np.array([0.545, 0.612, 0.768], dtype=np.float32)  # #7E90B8-#9AAAD0 deep periwinkle-slate linen fold
        cuff_line = np.array([0.465, 0.522, 0.668], dtype=np.float32)  # crisp Moebius cuff edge seam

        if np.any(is_hand):
            # Anatomical backlit hand model (100% locked to 3D silhouette -> ZERO swimming, ZERO stipple noise!):
            palm_cy, palm_cx = 0.58, 0.55
            d_palm = np.sqrt(((fx_h - palm_cx) / 0.28) ** 2 + ((fy_h - palm_cy) / 0.22) ** 2)
            dx_w = fx_h - 0.58
            dy_w = 0.80 - fy_h
            ang_w = np.arctan2(dx_w, np.maximum(dy_w, 0.04))
            in_dorsal = np.clip((fy_h - 0.28) / 0.14, 0.0, 1.0) * np.clip((0.76 - fy_h) / 0.14, 0.0, 1.0) * np.clip(1.0 - d_palm * 0.55, 0.0, 1.0)
            tendon_ridge = np.cos((ang_w + 0.06) * 9.5) * 0.08 * in_dorsal

            lh_vals = lum_sm[is_hand]
            q18 = float(np.percentile(lh_vals, 18))
            q78 = float(np.percentile(lh_vals, 78))
            lum_n = np.clip((lum_sm - q18) / max(q78 - q18, 0.05), 0.0, 1.0)
            thin_w = np.clip((16.0 * s - dist_in) / (15.0 * s), 0.0, 1.0)
            core_sh = np.clip(1.0 - d_palm, 0.0, 1.0) * 0.52
            dir_l = np.clip(0.56 - 0.50 * (fx_h - 0.48) - 0.38 * (fy_h - 0.46), 0.0, 1.0)
            shade_v = 0.26 * lum_n + 0.38 * thin_w + 0.32 * dir_l + tendon_ridge - core_sh

            # Crisp, noise-free 3-plane Moebius hand shading with sculpted peach-apricot vs rose-terracotta contrast
            t_hi = np.clip((shade_v - 0.46) / 0.06, 0.0, 1.0)
            t_lo = np.clip((shade_v - 0.25) / 0.07, 0.0, 1.0)
            base_hand_c = (
                hand_deep[None, None, :] * (1.0 - t_lo[..., None])
                + hand_shd[None, None, :] * (t_lo[..., None] * (1.0 - t_hi[..., None]))
                + hand_mid[None, None, :] * (t_lo[..., None] * t_hi[..., None])
            )
            char_buf[is_hand] = base_hand_c[is_hand]

            # Round 54: Tight directional sunlit golden-cream rim (brightest along sun-facing upper-left
            # finger & thumb ridges, tapering smoothly off along the lower shaded thumb underside!)
            rim_reach = np.where(fy_h < 0.58, 7.6 * s, 4.2 * s)
            rim_k = np.clip((rim_reach - dist_in) / np.maximum(rim_reach, 1.0), 0.0, 1.0) ** 1.75
            sky_bias = np.clip(0.84 + 0.32 * (0.58 - fy_h) - 0.22 * (fx_h - 0.42), 0.18, 1.0)
            rk = np.clip(rim_k * sky_bias * 0.80, 0.0, 0.84)
            char_buf[is_hand] = char_buf[is_hand] * (1.0 - rk[is_hand, None]) + hand_rim[None, :] * rk[is_hand, None]

            # Subtle cast shadow of crisp shirt cuff onto wrist skin (2..5*s px directly above cuff seam)
            if cuff_y_line is not None:
                d_above = cuff_y_line - yy_h
                wrist_sh = is_hand & (d_above >= 0.0) & (d_above < 4.5 * s)
                if np.any(wrist_sh):
                    ws_k = np.clip((4.5 * s - d_above[wrist_sh]) / (4.5 * s), 0.0, 1.0) * 0.30
                    char_buf[wrist_sh] = char_buf[wrist_sh] * (1.0 - ws_k[:, None]) + hand_deep[None, :] * ws_k[:, None]

            # Subtle organic hand-painted gouache warmth locked to normalized hand UV
            u_g = fx_h * 13.0
            v_g = fy_h * 17.0
            mottle = 0.016 * (np.sin(u_g + 0.7 * np.cos(v_g)) * np.cos(v_g * 0.8 - 0.5 * u_g))
            char_buf[is_hand] = np.clip(char_buf[is_hand] * (1.0 + mottle[is_hand, None]), 0.06, 0.96)

            # Round 4: Directional dorsal gouache brushwork & sunlit finger-rim strokes strictly masked inside is_hand!
            hand_paint = char_buf.copy()
            sw_h = brushes["sweep"]
            sw_hv = brushes.get("sweep_val")
            fl_h = brushes["flat"]
            fl_hv = brushes.get("flat_val")
            for hi, (hx0, hy0, hx1, hy1, hsag, hhw, hcol, halp, hflat) in enumerate([
                (0.24, 0.62, 0.42, 0.24, -6.0,  7.5, hand_mid,  0.52, True),
                (0.46, 0.68, 0.58, 0.26, -5.0,  8.5, hand_shd,  0.48, True),
                (0.56, 0.74, 0.74, 0.40,  6.0,  7.5, hand_deep, 0.44, False),
                (0.18, 0.50, 0.34, 0.16, -4.0,  4.2, hand_rim,  0.62, False),
                (0.36, 0.44, 0.48, 0.12, -3.0,  3.8, hand_rim,  0.58, False),
                (0.52, 0.46, 0.64, 0.18,  4.0,  3.6, hand_rim,  0.54, False),
            ]):
                b_a = fl_h if hflat else sw_h
                v_a = fl_hv if hflat else sw_hv
                bi_h = hi % len(b_a)
                draw_curved_stroke(
                    hand_paint, hx0 * bw, hy0 * bh, hx1 * bw, hy1 * bh,
                    hsag * s, hhw * s, b_a[bi_h], hcol, None, halp,
                    val_mod_tex=(v_a[bi_h] if v_a is not None else None), val_strength=0.052,
                )
            char_buf[is_hand] = np.clip(hand_paint[is_hand], 0.05, 0.955)

            # Delicate 1.5*s px Moebius outer hand contour
            edge_h = is_hand & (dist_in <= 1.5 * s) & (fy_h < 0.98)
            char_buf[edge_h] = char_buf[edge_h] * 0.66 + hand_line[None, :] * 0.34

        if np.any(is_cuff):
            # Tailored white cotton shirt sleeve cuff: smooth cylindrical linen lighting (ZERO polygonal triangles!)
            cuff_u = np.zeros((bh, bw), dtype=np.float32)
            rows_c = np.where(np.any(is_cuff, axis=1))[0]
            for yr in rows_c:
                xs_r = np.where(is_cuff[yr])[0]
                if len(xs_r) >= 2:
                    mid_r = 0.5 * (float(xs_r[0]) + float(xs_r[-1]))
                    hw_r = max(0.5 * float(xs_r[-1] - xs_r[0]), 6.0 * s)
                    cuff_u[yr, xs_r] = (xs_r.astype(np.float32) - mid_r) / hw_r
            # Cylindrical backlit cotton sleeve: crisp sunlit left highlight, clean mid cotton center, soft periwinkle drapery shadow right
            pleat_v = 0.14 * np.sin(cuff_u * 5.2 + 0.45)
            cu_val = cuff_u + pleat_v
            t_cl = np.clip((-0.18 - cu_val) / 0.14, 0.0, 1.0)
            t_cs = np.clip((cu_val - 0.24) / 0.16, 0.0, 1.0)
            cuff_col = (
                cuff_mid[None, None, :] * (1.0 - t_cl[..., None] - t_cs[..., None])
                + cuff_lit[None, None, :] * t_cl[..., None]
                + cuff_shd[None, None, :] * t_cs[..., None]
            )
            # Round 4: Directional impasto linen-fold strokes on cotton cuff (warm sunlit ridge vs cool periwinkle hollow!)
            cy_c, cx_c = np.where(is_cuff)
            cx0_c, cx1_c = float(cx_c.min()), float(cx_c.max())
            cy0_c, cy1_c = float(cy_c.min()), float(cy_c.max())
            cw_c = max(cx1_c - cx0_c, 6.0 * s)
            ch_c = max(cy1_c - cy0_c, 6.0 * s)
            sw_c = brushes["sweep"]
            sw_cv = brushes.get("sweep_val")
            for ci_f, (u0, v0, u1, v1, csag, chw, ccol, calp) in enumerate([
                (0.18, 0.10, 0.26, 0.94, -4.0, 5.5, cuff_lit,  0.76),
                (0.46, 0.12, 0.52, 0.94,  3.0, 5.0, cuff_mid,  0.64),
                (0.68, 0.10, 0.78, 0.96,  4.0, 6.5, cuff_shd,  0.78),
                (0.32, 0.18, 0.40, 0.90, -3.0, 3.8, cuff_shd,  0.54),
            ]):
                bi_c = ci_f % len(sw_c)
                draw_curved_stroke(
                    cuff_col,
                    cx0_c + u0 * cw_c, cy0_c + v0 * ch_c,
                    cx0_c + u1 * cw_c, cy0_c + v1 * ch_c,
                    csag * s, chw * s, sw_c[bi_c], ccol, None, calp,
                    val_mod_tex=(sw_cv[bi_c] if sw_cv is not None else None), val_strength=0.055,
                )
            # Soft warm sunlit rim along outer sleeve silhouette edges (strictly away from bottom viewport crop)
            c_rim = is_cuff & (dist_in <= 3.5 * s)
            char_buf[is_cuff] = np.clip(cuff_col[is_cuff], 0.05, 0.955)
            char_buf[c_rim] = char_buf[c_rim] * 0.45 + cuff_lit[None, :] * 0.55
            # Crisp 2*s px Moebius wrist cuff hem seam + tailored top band
            if cuff_y_line is not None:
                d_below = yy_h - cuff_y_line
                cuff_seam = is_cuff & (d_below >= 0.0) & (d_below <= 2.2 * s)
                char_buf[cuff_seam] = char_buf[cuff_seam] * 0.30 + cuff_line[None, :] * 0.70
                # Subtle cuff fold stitch band 15*s px below wrist edge
                stitch_m = is_cuff & (np.abs(d_below - 15.0 * s) < 1.2 * s)
                char_buf[stitch_m] = char_buf[stitch_m] * 0.75 + cuff_shd[None, :] * 0.25
    elif is_f6c_tip:
        # Round S9b: 17-bone slender male fingertips reaching up from bottom-right (rhyming directly with 05-04b!)
        # Clean silhouette-locked Yorushika cel-gouache nocturnal pale skin (ZERO burnt dark tips, ZERO patchy Cycles blobs!)
        # + true outward-normal directional cobalt-blue reflection rim kissing the fingertip edges facing the ink drop!
        yy_t, xx_t = np.mgrid[0:bh, 0:bw].astype(np.float32)
        fx_t = xx_t / max(float(bw), 1.0)
        fy_t = yy_t / max(float(bh), 1.0)
        gx_t = float(bx0) + xx_t
        gy_t = float(by0) + yy_t

        # Viewport-border-safe interior distance (NEVER draws a rim bar along bottom/right viewport crop!)
        cur_m = local_mask.copy()
        dist_t = np.zeros((bh, bw), dtype=np.float32)
        n_er_t = int(round(20 * s))
        for step_d in range(1, n_er_t):
            if not np.any(cur_m):
                break
            er = cur_m.copy()
            er[1:, :] &= cur_m[:-1, :]; er[:-1, :] &= cur_m[1:, :]
            er[:, 1:] &= cur_m[:, :-1]; er[:, :-1] &= cur_m[:, 1:]
            if by0 > 0:
                er[0, :] = False
            if by1 < H:
                er[-1, :] = False
            if bx0 > 0:
                er[:, 0] = False
            if bx1 < W:
                er[:, -1] = False
            dist_t[cur_m & (~er)] = float(step_d)
            cur_m = er
        dist_t[cur_m] = float(n_er_t)

        # Smooth silhouette field to compute clean outward 2D boundary normals for true directional cobalt rim lighting!
        sm_m = local_mask.astype(np.float32)
        n_sm_t = int(round(4 * s * s))
        for _ in range(n_sm_t):
            pm = np.pad(sm_m, 1, mode='edge')
            sm_m = (
                pm[:-2, :-2] + pm[:-2, 1:-1] + pm[:-2, 2:]
                + pm[1:-1, :-2] + pm[1:-1, 1:-1] + pm[1:-1, 2:]
                + pm[2:, :-2] + pm[2:, 1:-1] + pm[2:, 2:]
            ) / 9.0
        # Outward normal points from inside (1) -> outside (0), i.e., -grad(sm_m)
        gy_m, gx_m = np.gradient(sm_m)
        nx_out = -gx_m
        ny_out = -gy_m
        nlen = np.sqrt(nx_out * nx_out + ny_out * ny_out) + 1e-5
        nx_out /= nlen
        ny_out /= nlen

        # Direction from each pixel toward the hovering cobalt ink drop (~560/1280*W, ~235/720*H)
        to_ix = 560.0 * (float(W) / 1280.0) - gx_t
        to_iy = 235.0 * s - gy_t
        to_d = np.sqrt(to_ix * to_ix + to_iy * to_iy) + 1e-5
        to_ix /= to_d
        to_iy /= to_d
        # Positive ONLY on the upper-left fingertip edges & finger shafts physically facing the cobalt ink drop!
        facing_ink = np.clip(nx_out * to_ix + ny_out * to_iy, 0.0, 1.0)
        # Smooth proximity falloff (strongest on leading index/middle fingertips closest to ink drop, softer toward palm)
        prox_ink = np.clip(1.0 - (to_d - 140.0 * s) / (480.0 * s), 0.20, 1.0)

        # Heavily smoothed subtle anatomical hint ONLY (0.10 weight — ZERO harsh dark shadow patches on fingertips!)
        lum_t = 0.299 * sub_rgb[..., 0] + 0.587 * sub_rgb[..., 1] + 0.114 * sub_rgb[..., 2]
        lum_sm = lum_t.copy()
        n_lum_t = int(round(11 * s * s))
        for _ in range(n_lum_t):
            pl = np.pad(lum_sm, 1, mode='edge')
            lum_sm = (
                pl[:-2, :-2] + pl[:-2, 1:-1] + pl[:-2, 2:]
                + pl[1:-1, :-2] + pl[1:-1, 1:-1] + pl[1:-1, 2:]
                + pl[2:, :-2] + pl[2:, 1:-1] + pl[2:, 2:]
            ) / 9.0
        lt_vals = lum_sm[local_mask]
        q20, q82 = float(np.percentile(lt_vals, 20)), float(np.percentile(lt_vals, 82))
        ln_t = np.clip((lum_sm - q20) / max(q82 - q20, 0.05), 0.0, 1.0)

        # Warm-neutral moonlit pale male skin palette (unmistakably human hand under night sky + cobalt reflection!)
        tip_deep = np.array([0.172, 0.196, 0.302], dtype=np.float32)  # shadowed lower palm / right finger plane
        tip_mid  = np.array([0.298, 0.332, 0.448], dtype=np.float32)  # cool moonlit pale male skin midtone
        tip_lit  = np.array([0.422, 0.464, 0.582], dtype=np.float32)  # softly illuminated upper-left finger plane
        tip_rim  = np.array([0.445, 0.640, 0.945], dtype=np.float32)  # crisp painted cobalt ink reflection rim!
        tip_line = np.array([0.092, 0.122, 0.222], dtype=np.float32)  # delicate Moebius contour line

        # Clean smooth directional shading flowing organically down each slender finger (ZERO hard horizontal knuckle bands!)
        thin_t = np.clip((18.0 * s - dist_t) / (17.0 * s), 0.0, 1.0)
        sh_t = 0.52 * prox_ink + 0.28 * (1.0 - fy_t) + 0.12 * thin_t + 0.08 * ln_t
        t_lo = np.clip((sh_t - 0.24) / 0.34, 0.0, 1.0)[..., None]
        t_hi = np.clip((sh_t - 0.56) / 0.28, 0.0, 1.0)[..., None]
        base_tc = tip_deep * (1.0 - t_lo) + tip_mid * (t_lo * (1.0 - t_hi)) + tip_lit * (t_lo * t_hi)
        char_buf[local_mask] = base_tc[local_mask]

        # Smooth, luminous painterly cobalt-blue ink reflection rim strictly along the ink-facing upper-left edge of each finger!
        # (Softly feathered inward so ZERO dark crease behind the rim!)
        rim_w_px = (5.5 + 7.5 * (facing_ink ** 1.05) * prox_ink) * s
        rim_edge = np.clip((rim_w_px - dist_t) / np.maximum(rim_w_px, 1.0), 0.0, 1.0) ** 1.65
        rim_face = np.clip((facing_ink - 0.10) / 0.55, 0.0, 1.0)
        rk_t = np.clip(rim_edge * rim_face * (0.48 + 0.52 * prox_ink) * 0.88, 0.0, 0.88)
        rim_m = local_mask & (rk_t > 0.015)
        char_buf[rim_m] = char_buf[rim_m] * (1.0 - rk_t[rim_m, None]) + tip_rim[None, :] * rk_t[rim_m, None]

        # Subtle UV-locked gouache paper warmth (matches 05-04b craft, zero noisy stippling!)
        p_hand = get_paper_texture(H, W, state=b_state)[by0:by1, bx0:bx1]
        char_buf[local_mask] = np.clip(char_buf[local_mask] * (1.0 + 0.035 * p_hand[local_mask, None]), 0.06, 0.95)

        # Round 4: Subtle directional moonlit gouache brushwork & ultramarine catchlight accents along reaching fingers
        tip_paint = char_buf.copy()
        sw_t = brushes["sweep"]
        sw_tv = brushes.get("sweep_val")
        tip_ultra = np.array([0.525, 0.680, 0.945], dtype=np.float32)
        for ti_s, (tx0, ty0, tx1, ty1, tsag, thw, tcol, talp) in enumerate([
            (0.18, 0.45, 0.52, 0.16, -4.0, 4.5, tip_lit,   0.46),
            (0.32, 0.62, 0.68, 0.28, -3.0, 5.0, tip_mid,   0.42),
            (0.14, 0.36, 0.42, 0.10, -3.5, 3.0, tip_ultra, 0.52),
        ]):
            bi_t = ti_s % len(sw_t)
            draw_curved_stroke(
                tip_paint, tx0 * bw, ty0 * bh, tx1 * bw, ty1 * bh,
                tsag * s, thw * s, sw_t[bi_t], tcol, None, talp,
                val_mod_tex=(sw_tv[bi_t] if sw_tv is not None else None), val_strength=0.05,
            )
        char_buf[local_mask] = np.clip(tip_paint[local_mask], 0.06, 0.95)

        # Delicate 1.5*s px Moebius contour line along shadowed back/right edge of fingers (never overwrites lit cobalt rim!)
        shd_edge = local_mask & (dist_t <= 1.5 * s) & (facing_ink < 0.22)
        char_buf[shd_edge] = char_buf[shd_edge] * 0.52 + tip_line[None, :] * 0.48

    # 3) 3D OBJECT-SPACE LOCKED SURFACE BRUSHSTROKES (Appendix 6.12: ONLY +-1px 3-state boil, ZERO swimming!)
    flat_b = brushes["flat"]
    flat_v = brushes.get("flat_val", None)
    sweep_b = brushes["sweep"]
    sweep_v = brushes.get("sweep_val", None)

    # 3-state deterministic +-1px hand-drawn line boil offsets (Appendix 6.12)
    boil_table = [(-0.8, -0.5), (0.9, -0.4), (-0.2, 0.8)]
    boil_dx, boil_dy = boil_table[int(b_state) % 3]
    boil_dx *= s
    boil_dy *= s

    # Round S2: On F1 wide panorama keep clean Moebius Cel planes (no muddy grey blotches on tiny shirt);
    # apply subtle locked cloth strokes only on closer overhead F4!
    if is_lying_ground and (shot != "F1") and not is_f3a and cam_pos is not None and cam_R is not None and max(bw, bh) >= 64 * s:
        rng_obj = np.random.default_rng(20260404)
        obj_p0, obj_p1, obj_col, obj_hw, obj_bid = [], [], [], [], []
        shirt_tones = [
            np.array([0.940, 0.925, 0.890], dtype=np.float32),
            np.array([0.865, 0.870, 0.885], dtype=np.float32),
            np.array([0.785, 0.805, 0.845], dtype=np.float32),
        ]
        for k in range(18):
            cx_b = float(rng_obj.uniform(-0.17, 0.17))
            cy_b = 0.02 + float(rng_obj.uniform(0.08, 0.48))
            cz_b = float(tm.terrain_height(cx_b, cy_b)) + 0.14
            dx_b = float(rng_obj.uniform(-0.04, 0.04))
            dy_b = float(rng_obj.uniform(0.06, 0.14))
            obj_p0.append([cx_b - dx_b, cy_b - 0.5 * dy_b, cz_b])
            obj_p1.append([cx_b + dx_b, cy_b + 0.5 * dy_b, cz_b])
            obj_col.append(shirt_tones[k % 3])
            obj_hw.append(float(rng_obj.uniform(0.018, 0.032)))
            obj_bid.append(k)
        trou_tones = [
            np.array([0.405, 0.455, 0.555], dtype=np.float32),
            np.array([0.315, 0.360, 0.460], dtype=np.float32),
        ]
        for k in range(16):
            leg_s = -1.0 if (k % 2 == 0) else 1.0
            cx_b = leg_s * float(rng_obj.uniform(0.03, 0.12))
            cy_b = 0.02 + float(rng_obj.uniform(-0.78, 0.02))
            cz_b = float(tm.terrain_height(cx_b, cy_b)) + 0.11
            dx_b = float(rng_obj.uniform(-0.02, 0.02))
            dy_b = float(rng_obj.uniform(0.08, 0.16))
            obj_p0.append([cx_b - dx_b, cy_b - 0.5 * dy_b, cz_b])
            obj_p1.append([cx_b + dx_b, cy_b + 0.5 * dy_b, cz_b])
            obj_col.append(trou_tones[k % 2])
            obj_hw.append(float(rng_obj.uniform(0.015, 0.026)))
            obj_bid.append(k + 18)

        p0_o = np.array(obj_p0, dtype=np.float64)
        p1_o = np.array(obj_p1, dtype=np.float64)
        ox0, oy0, oz0, f_px_o = project_points(p0_o, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
        ox1, oy1, oz1, _ = project_points(p1_o, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
        for k in range(len(obj_p0)):
            if oz0[k] < 0.25 or oz1[k] < 0.25:
                continue
            sx0_l = float(ox0[k]) - bx0 + boil_dx
            sy0_l = float(oy0[k]) - by0 + boil_dy
            sx1_l = float(ox1[k]) - bx0 + boil_dx
            sy1_l = float(oy1[k]) - by0 + boil_dy
            hw_px = float(np.clip(obj_hw[k] * f_px_o / max(oz0[k], 0.5), 1.6 * s, 10.0 * s))
            bi = obj_bid[k] % len(flat_b)
            draw_curved_stroke(
                char_buf, sx0_l, sy0_l, sx1_l, sy1_l,
                (1.5 * s if k % 2 == 0 else -1.5 * s), hw_px, flat_b[bi], obj_col[k], None, 0.34,
                val_mod_tex=(flat_v[bi] if flat_v is not None else None), val_strength=0.04,
            )

    # 4) On 05-03a (Anchor 3, Round S7 + Round 13): UNMISTAKABLE crisp summer cotton dress/shirt folds matching 05-03b + warm meadow bounce!
    if is_f3a:
        # Clean tailored white cotton shirt/dress palette (warm sunlit cream-ivory ridges + rich slate-periwinkle hollows matching 05-03b!)
        sh_cream = np.array([0.956, 0.930, 0.838], dtype=np.float32)
        sh_lit   = np.array([0.938, 0.922, 0.874], dtype=np.float32)
        sh_mid   = np.array([0.825, 0.846, 0.888], dtype=np.float32)
        sh_fold  = np.array([0.585, 0.642, 0.774], dtype=np.float32)
        sh_deep  = np.array([0.440, 0.498, 0.662], dtype=np.float32)
        skin_c   = np.array([0.895, 0.815, 0.760], dtype=np.float32)
        skin_sh  = np.array([0.750, 0.665, 0.618], dtype=np.float32)

        # Crisp flat cotton planes + tailored seams/folds aligned strictly to char_mask (fx=0..0.72 shirt, 0.72..0.89 neck/jaw, 0.89..1.0 hair)
        for fi, (fx0, fy0, fx1, fy1, sag_f, hw_f, col_f, alp_f, use_fl) in enumerate([
            # Broad sunlit upper shoulder & sleeve cotton plane (kills stone/snowdrift shading!)
            (0.02, 0.66, 0.54, 0.44,  12.0, 28.0, sh_lit,   0.86, True),
            (0.10, 0.88, 0.64, 0.64,  10.0, 26.0, sh_mid,   0.82, True),
            # Rich slate-periwinkle & deep indigo cloth-fold shadow hollows along lower sleeve & side chest
            (0.20, 0.94, 0.66, 0.78,   8.0, 22.0, sh_fold,  0.86, True),
            (0.04, 0.76, 0.36, 0.54,   9.0,  7.5, sh_fold,  0.88, False),
            (0.06, 0.79, 0.37, 0.57,   9.0,  4.2, sh_deep,  0.74, False),
            (0.08, 0.92, 0.46, 0.68,  10.0,  8.0, sh_fold,  0.90, False),
            (0.11, 0.95, 0.48, 0.71,  10.0,  4.4, sh_deep,  0.78, False),
            (0.36, 0.80, 0.64, 0.58,   8.0,  6.8, sh_fold,  0.86, False),
            (0.39, 0.83, 0.66, 0.61,   8.0,  3.8, sh_deep,  0.74, False),
            # Crisp warm sunlit cream-ivory fold crests riding right beside shadow hollows
            (0.05, 0.67, 0.38, 0.45,   9.0, 10.5, sh_cream, 0.92, False),
            (0.13, 0.83, 0.50, 0.59,  10.0,  9.5, sh_cream, 0.90, False),
            (0.33, 0.72, 0.62, 0.50,   8.0,  8.5, sh_cream, 0.88, False),
            # Tailored SHOULDER SEAM line (Moebius delicate stitch + subtle shadow — immediately reads as shirt!)
            (0.29, 0.30, 0.45, 0.92, -12.0,  3.2, sh_deep,  0.88, False),
            (0.31, 0.30, 0.47, 0.92, -12.0,  5.6, sh_cream, 0.86, False),
            # FOLDED OPEN SHIRT COLLAR & V-LAPEL cleanly framing neck/collarbone transition (fx=0.60..0.75)
            (0.58, 0.24, 0.74, 0.86, -18.0, 14.0, sh_cream, 0.96, True),   # crisp standing white collar flap
            (0.55, 0.34, 0.70, 0.92, -16.0,  7.5, sh_mid,   0.88, False),  # inner collar turn
            (0.62, 0.22, 0.77, 0.84, -18.0,  3.8, sh_deep,  0.94, False),  # sharp Moebius collar edge & shadow!
            (0.64, 0.40, 0.79, 0.88, -12.0,  9.5, sh_fold,  0.80, False),  # cast shadow of collar onto collarbone
            # Clean sunlit pale neck / collarbone / jaw highlight (strictly inside neck fx=0.73..0.89!)
            (0.74, 0.24, 0.88, 0.58,  -8.0, 11.0, skin_c,   0.84, True),
            (0.76, 0.48, 0.89, 0.72,  -6.0,  4.2, skin_sh,  0.78, False),  # delicate collarbone hollow line
        ]):
            b_arr = flat_b if use_fl else sweep_b
            v_arr = flat_v if use_fl else sweep_v
            draw_curved_stroke(
                char_buf,
                fx0 * bw + boil_dx, fy0 * bh + boil_dy,
                fx1 * bw + boil_dx, fy1 * bh + boil_dy,
                sag_f * s, hw_f * s, b_arr[fi % len(b_arr)], col_f, None, alp_f,
                val_mod_tex=(v_arr[fi % len(v_arr)] if v_arr is not None else None), val_strength=0.052,
            )
        # Clean up small quantized cool-grey triangle at ear/cheek beside dark hair (strictly above shirt collar!)
        yy_f3, xx_f3 = np.mgrid[0:bh, 0:bw].astype(np.float32)
        fx_f3 = xx_f3 / max(float(bw), 1.0)
        fy_f3 = yy_f3 / max(float(bh), 1.0)
        lum_cb = 0.299 * char_buf[..., 0] + 0.587 * char_buf[..., 1] + 0.114 * char_buf[..., 2]
        ear_fix = local_mask & (fx_f3 > 0.875) & (fy_f3 < 0.72) & (lum_cb > 0.34) & (char_buf[..., 2] >= char_buf[..., 0] - 0.03)
        if np.any(ear_fix):
            char_buf[ear_fix] = skin_sh * 0.55 + skin_c * 0.45

        # Round 6: Cleanly rooted curved hair bangs/locks sweeping continuously across hairline + sunlit crown rim
        hair_deep_c = np.array([0.135, 0.165, 0.258], dtype=np.float32)
        hair_mid_c  = np.array([0.215, 0.255, 0.368], dtype=np.float32)
        hair_rim_c  = np.array([0.855, 0.805, 0.655], dtype=np.float32)
        hair_shn_c  = np.array([0.320, 0.372, 0.495], dtype=np.float32)
        for hi_3, (hx0, hy0, hx1, hy1, hsag, hhw, hcol, halp) in enumerate([
            # Curved bangs rooted strictly inside hair cap (fx >= 0.93) sweeping smoothly forward
            (0.94, 0.10, 0.82, 0.24, -4.0, 4.6, hair_deep_c, 0.90),
            (0.95, 0.18, 0.83, 0.36, -4.4, 4.8, hair_mid_c,  0.88),
            (0.94, 0.32, 0.85, 0.50, -3.5, 4.4, hair_deep_c, 0.86),
            (0.94, 0.48, 0.84, 0.66,  3.8, 4.2, hair_mid_c,  0.84),
            # Crown sheen & warm golden-cream sunlit rim rooted inside crown mass
            (0.92, 0.14, 0.98, 0.46,  4.2, 3.8, hair_shn_c,  0.68),
            (0.92, 0.10, 0.97, 0.28,  4.0, 3.2, hair_rim_c,  0.74),
            (0.93, 0.32, 0.99, 0.64,  4.2, 3.5, hair_shn_c,  0.60),
        ]):
            draw_curved_stroke(
                char_buf, hx0 * bw + boil_dx, hy0 * bh + boil_dy, hx1 * bw + boil_dx, hy1 * bh + boil_dy,
                hsag * s, hhw * s, sweep_b[hi_3 % len(sweep_b)], hcol, None, halp,
                val_mod_tex=(sweep_v[hi_3 % len(sweep_v)] if sweep_v is not None else None), val_strength=0.048,
                capillary_rim=0.0,
            )
        # Round 13: Warm sunlit olive-meadow bounce-light hugging lower shirt hem & grass-tucked folds
        b_k3 = np.clip((fy_f3 - 0.54) / 0.46, 0.0, 1.0) * 0.38
        g_b3 = np.array([0.695, 0.762, 0.388], dtype=np.float32)
        m_b3 = local_mask & (fx_f3 < 0.76) & (b_k3 > 0.01)
        if np.any(m_b3):
            char_buf[m_b3] = char_buf[m_b3] * (1.0 - b_k3[m_b3, None]) + g_b3[None, :] * b_k3[m_b3, None]

    patch_dst = canvas[by0:by1, bx0:bx1]
    if (shot == "F1" or sid_c == "05-04a") and not is_f3a:
        # Round 7: 2px dry-brush gouache contour softening on wide/overhead shots so Amy rests organically
        # inside the windswept meadow hollow with ZERO stair-stepped pixel edges!
        def _erode1(m_in):
            out_e = m_in.copy()
            for dy_e, dx_e in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                s_r0, s_r1 = max(0, -dy_e), bh - max(0, dy_e)
                s_c0, s_c1 = max(0, -dx_e), bw - max(0, dx_e)
                d_r0, d_r1 = max(0, dy_e), bh - max(0, -dy_e)
                d_c0, d_c1 = max(0, dx_e), bw - max(0, -dx_e)
                tmp = np.zeros_like(m_in, dtype=bool)
                tmp[d_r0:d_r1, d_c0:d_c1] = m_in[s_r0:s_r1, s_c0:s_c1]
                out_e &= tmp
            return out_e

        inner_1 = _erode1(local_mask)
        inner_2 = _erode1(inner_1)
        edge_1px = local_mask & (~inner_1)
        edge_2px = inner_1 & (~inner_2)
        p_tooth_loc = get_cold_press_tooth(H, W, state=b_state)[by0:by1, bx0:bx1]
        a_e1 = np.clip(0.56 + 0.18 * p_tooth_loc[edge_1px], 0.34, 0.78)[:, None]
        a_e2 = np.clip(0.84 + 0.10 * p_tooth_loc[edge_2px], 0.70, 0.95)[:, None]
        patch_dst[inner_2] = char_buf[inner_2]
        patch_dst[edge_2px] = patch_dst[edge_2px] * (1.0 - a_e2) + char_buf[edge_2px] * a_e2
        patch_dst[edge_1px] = patch_dst[edge_1px] * (1.0 - a_e1) + char_buf[edge_1px] * a_e1

        # Round 7: Weave soft painted grass tufts across 05-04a figure silhouette (shoulders, hem, arms & jeans;
        # keeps face clean above v=0.16) so the lying figure nests organically into the meadow hollow!
        if sid_c == "05-04a" and max(bw, bh) >= 36 * s:
            by_e, bx_e = np.where(edge_1px)
            if len(by_e) >= 10:
                keep_e = (by_e.astype(np.float32) / float(max(bh, 1))) >= 0.16
                by_k, bx_k = by_e[keep_e], bx_e[keep_e]
                if len(by_k) >= 8:
                    cx_e, cy_e = 0.5 * float(bw), 0.5 * float(bh)
                    ang_e = np.arctan2(by_k.astype(np.float32) - cy_e, bx_k.astype(np.float32) - cx_e)
                    ord_e = np.argsort(ang_e)
                    by_k, bx_k = by_k[ord_e], bx_k[ord_e]
                    n_ov_t = min(38, max(18, int(round(0.28 * min(bw, bh)))))
                    s_idx = np.linspace(0, len(by_k) - 1, n_ov_t, dtype=np.int32)
                    rng_ov = np.random.default_rng(70404 + int(b_state))
                    g_t_cols = [
                        pal.grass_color_for_sky(pal.GRASS_DARK * 0.90, sky).astype(np.float32),
                        pal.grass_color_for_sky(pal.GRASS_MID, sky).astype(np.float32),
                        pal.grass_color_for_sky(pal.GRASS_BRIGHT * 0.92, sky).astype(np.float32),
                    ]
                    for ti, ii in enumerate(s_idx):
                        px_g = float(bx0 + bx_k[ii])
                        py_g = float(by0 + by_k[ii])
                        vx_i = (bx0 + cx_e) - px_g
                        vy_i = (by0 + cy_e) - py_g
                        vl = max(math.hypot(vx_i, vy_i), 1e-4)
                        vx_i /= vl
                        vy_i /= vl
                        t_len = float(rng_ov.uniform(6.5, 13.0)) * s
                        t_hw = float(rng_ov.uniform(1.8, 3.2)) * s
                        x0_t = px_g - vx_i * (0.65 * t_len)
                        y0_t = py_g - vy_i * (0.65 * t_len)
                        x1_t = px_g + vx_i * (0.35 * t_len) + 0.25 * t_len
                        y1_t = py_g + vy_i * (0.35 * t_len) - 0.14 * t_len
                        bi_t = ti % len(sweep_b)
                        draw_curved_stroke(
                            canvas, x0_t, y0_t, x1_t, y1_t,
                            float(rng_ov.uniform(-2.0, 2.0)) * s, t_hw,
                            sweep_b[bi_t], g_t_cols[ti % 3], g_t_cols[(ti + 1) % 3],
                            float(rng_ov.uniform(0.55, 0.78)),
                            val_mod_tex=(sweep_v[bi_t] if sweep_v is not None else None),
                            val_strength=0.045, capillary_rim=0.0,
                        )
    elif is_f3a:
        # Round 14: Cold-press-tooth-modulated dry-brush contour feathering + delicate backlit golden-olive
        # grass-tip overlap along 05-03a head/cheek/shoulder-to-meadow silhouette (keeps bangs & face clean!)
        def _erode1_f3a(m_in):
            out_e = m_in.copy()
            for dy_e, dx_e in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                s_r0, s_r1 = max(0, -dy_e), bh - max(0, dy_e)
                s_c0, s_c1 = max(0, -dx_e), bw - max(0, dx_e)
                d_r0, d_r1 = max(0, dy_e), bh - max(0, -dy_e)
                d_c0, d_c1 = max(0, dx_e), bw - max(0, -dx_e)
                tmp = np.zeros_like(m_in, dtype=bool)
                tmp[d_r0:d_r1, d_c0:d_c1] = m_in[s_r0:s_r1, s_c0:s_c1]
                out_e &= tmp
            return out_e

        inner_1 = _erode1_f3a(local_mask)
        inner_2 = _erode1_f3a(inner_1)
        inner_3 = _erode1_f3a(inner_2)
        edge_1px = local_mask & (~inner_1)
        edge_2px = inner_1 & (~inner_2)
        edge_3px = inner_2 & (~inner_3)
        p_tooth_loc = get_cold_press_tooth(H, W, state=b_state)[by0:by1, bx0:bx1]
        a_e1 = np.clip(0.38 + 0.22 * p_tooth_loc[edge_1px], 0.18, 0.64)[:, None]
        a_e2 = np.clip(0.72 + 0.16 * p_tooth_loc[edge_2px], 0.54, 0.90)[:, None]
        a_e3 = np.clip(0.90 + 0.08 * p_tooth_loc[edge_3px], 0.80, 0.98)[:, None]
        patch_dst[inner_3] = char_buf[inner_3]
        patch_dst[edge_3px] = patch_dst[edge_3px] * (1.0 - a_e3) + char_buf[edge_3px] * a_e3
        patch_dst[edge_2px] = patch_dst[edge_2px] * (1.0 - a_e2) + char_buf[edge_2px] * a_e2
        patch_dst[edge_1px] = patch_dst[edge_1px] * (1.0 - a_e1) + char_buf[edge_1px] * a_e1

        # Delicate sunlit golden-olive backlit grass-tip blades gently overlapping upper-left head/shoulder perimeter
        if max(bw, bh) >= 32 * s:
            g_tip_b3 = np.array([0.592, 0.678, 0.292], dtype=np.float32)
            g_tip_g3 = np.array([0.896, 0.882, 0.492], dtype=np.float32)
            rng_p3 = np.random.default_rng(140309 + int(b_state))
            for pi3, u_p3 in enumerate((0.08, 0.18, 0.28, 0.39, 0.50, 0.60, 0.68, 0.74, 0.80)):
                col_i3 = int(np.clip(round(u_p3 * (bw - 1)), 0, bw - 1))
                col_m3 = local_mask[:, col_i3]
                if not np.any(col_m3):
                    continue
                top_ly3 = float(np.argmax(col_m3))
                gx3 = float(bx0 + col_i3)
                gy3 = float(by0) + top_ly3
                root_out3 = float(rng_p3.uniform(9.0, 18.0)) * s
                over_in3 = float(rng_p3.uniform(2.5, 6.0) if u_p3 >= 0.65 else rng_p3.uniform(4.0, 8.5)) * s
                tilt3 = float(rng_p3.uniform(-8.0, 7.0)) * s
                bi3 = (pi3 + 2) % len(sweep_b)
                draw_curved_stroke(
                    canvas,
                    gx3 - tilt3 * 0.6, gy3 - root_out3,
                    gx3 + tilt3 * 0.5 + boil_dx * 0.4, gy3 + over_in3,
                    float(rng_p3.uniform(-2.6, 2.6)) * s,
                    float(rng_p3.uniform(1.6, 2.8)) * s,
                    sweep_b[bi3], g_tip_b3, g_tip_g3,
                    float(rng_p3.uniform(0.70, 0.86)),
                    val_mod_tex=(sweep_v[bi3] if sweep_v is not None else None),
                    val_strength=0.052, capillary_rim=0.0, canvas_tooth=0.22,
                )
    else:
        patch_dst[local_mask] = char_buf[local_mask]

    # 5) Gentle grass integration around Amy's resting silhouette:
    #    - On F1 wide panorama: NEVER erode & slice through his thin legs/torso or cover his head!
    #      Only tuck a few short sunlit grass tips right along his bottom ground-contact edge!
    #    - On 05-04a overhead: Director prefers pure tonal/brush-thickness integration (ZERO pointed rim spikes!)
    if is_lying_ground and not is_f3a and sid_c != "05-04a" and cam_pos is not None and cam_R is not None and min(bw, bh) >= 24 * s:
        if shot == "F1":
            char_core = char_mask.copy()
            sub_c = char_mask[by0:by1, bx0:bx1]
            eroded = sub_c.copy()
            for dy_e in range(1, int(round(3 * s)) + 1):
                tmp = np.zeros_like(sub_c, dtype=bool)
                tmp[:-dy_e, :] = sub_c[dy_e:, :]
                eroded &= tmp
            xx_p = np.arange(bw, dtype=np.float32)[None, :] / float(max(bw, 1))
            eroded = eroded | (sub_c & (xx_p > 0.78))
            char_core[by0:by1, bx0:bx1] = eroded
            n_rim = 16
        else:
            rad_e = max(int(round(2 * s)), min(int(round(6 * s)), int(round(0.026 * min(bw, bh)))))
            char_core = char_mask.copy()
            sub_c = char_mask[by0:by1, bx0:bx1]
            eroded = sub_c.copy()
            for dy, dx in ((-rad_e, 0), (rad_e, 0), (0, -rad_e), (0, rad_e)):
                s_r0, s_r1 = max(0, -dy), sub_c.shape[0] - max(0, dy)
                s_c0, s_c1 = max(0, -dx), sub_c.shape[1] - max(0, dx)
                d_r0, d_r1 = max(0, dy), sub_c.shape[0] - max(0, -dy)
                d_c0, d_c1 = max(0, dx), sub_c.shape[1] - max(0, -dx)
                tmp = np.zeros_like(sub_c, dtype=bool)
                if s_r1 > s_r0 and s_c1 > s_c0:
                    tmp[d_r0:d_r1, d_c0:d_c1] = sub_c[s_r0:s_r1, s_c0:s_c1]
                eroded &= tmp
            char_core[by0:by1, bx0:bx1] = eroded
            n_rim = 36

        rng_g = np.random.default_rng(4402026)
        p0_list, p1_list = [], []
        for gi in range(n_rim):
            side = 1.0 if (shot == "F1") else (-1.0 if (gi % 2 == 0) else 1.0)
            ty_w = float(rng_g.uniform(-0.84, 0.36 if shot == "F1" else 0.58))
            half_w = 0.13 if ty_w > 0.54 else (0.21 if ty_w > 0.05 else 0.16)
            rx = side * (half_w + float(rng_g.uniform(0.08, 0.20)))
            ry = 0.02 + ty_w
            rz = float(tm.terrain_height(rx, ry)) + 0.03
            tx = side * (half_w - float(rng_g.uniform(0.01, 0.05))) + (0.06 if shot == "F1" else 0.0)
            ty_t = ry + float(rng_g.uniform(-0.04, 0.06))
            tz = rz + float(rng_g.uniform(0.06, 0.13))
            p0_list.append([rx, ry, rz])
            p1_list.append([tx, ty_t, tz])
        p0_arr = np.array(p0_list, dtype=np.float64)
        p1_arr = np.array(p1_list, dtype=np.float64)
        gx0, gy0, gz0, f_px_c = project_points(p0_arr, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
        gx1, gy1, gz1, _ = project_points(p1_arr, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
        g_cols = [
            pal.grass_color_for_sky(pal.GRASS_DARK * 0.92, sky).astype(np.float32),
            pal.grass_color_for_sky(pal.GRASS_MID, sky).astype(np.float32),
            pal.grass_color_for_sky(pal.GRASS_BRIGHT, sky).astype(np.float32),
        ]
        for gi in range(n_rim):
            if gz0[gi] < 0.20 or gz1[gi] < 0.20:
                continue
            L_g = math.hypot(float(gx1[gi] - gx0[gi]), float(gy1[gi] - gy0[gi]))
            if L_g < 4.0 * s or L_g > 0.14 * H:
                continue
            hw_g = float(np.clip(0.018 * f_px_c / max(gz1[gi], 0.3), 2.2 * s, 5.2 * s))
            sag_g = L_g * (0.10 if (gi % 2 == 0) else -0.10)
            c_g0 = g_cols[1]
            c_g1 = g_cols[2]
            draw_curved_stroke(
                canvas, float(gx0[gi]), float(gy0[gi]), float(gx1[gi]), float(gy1[gi]),
                sag_g, hw_g, sweep_b[gi % len(sweep_b)], c_g0, c_g1, 0.92,
                val_mod_tex=sweep_v[gi % len(sweep_v)] if sweep_v is not None else None, val_strength=0.045,
                char_mask=char_core, stroke_z=float(gz1[gi]), depth_buf=None, force_behind_char=True
            )


def _draw_hollow_sunlit_rim(canvas, cam_pos, cam_R, focal_mm, sensor_w_mm, sky, brushes,
                            W, H, eff_frame, wind_state, char_mask=None, down_amt=0.0):
    """Round S2: Restore static_01's unmistakable sunlit curled grass-nest rim around BOTH hollows!
    World-space 3D lush curved sweep grass tufts in bright #C9D46A / #AFC054 arching outward from
    both West (-0.90, 0.0) & East (0.0, 0.0) hollow perimeters + the sunlit central divider crest (-0.45, y),
    breaking up the concave olive shadow bed into a tactile 3D nest in grass (killing anti_10 flat oval puddle!).
    Always drawn strictly BEHIND char_mask so Amy's silhouette remains clean and crisp.
    """
    s = float(H) / 720.0
    rng = np.random.default_rng(20260501)
    sweep_b = brushes["sweep"]
    sweep_v = brushes.get("sweep_val")

    c_dark = pal.grass_color_for_sky(pal.GRASS_DARK * 0.92 + pal.GRASS_MID * 0.08, sky).astype(np.float32)
    c_mid  = pal.grass_color_for_sky(pal.GRASS_MID * 0.82 + pal.GRASS_BRIGHT * 0.18, sky).astype(np.float32)
    c_lit  = pal.grass_color_for_sky(
        np.clip(pal.GRASS_BRIGHT * 1.05 + np.array([0.045, 0.032, -0.020], dtype=np.float32), 0.06, 0.93), sky
    ).astype(np.float32)

    # Round S8c (Director feedback: "0180, 0224的草太刻意了，不提倡用尖尖的草，用颜色深浅和笔触粗细表示即可"!
    #   05-04a overhead ONLY, down_amt > 0.65 -> 100% bit-exact zero change to locked 05-01c!):
    #   Express BOTH sunken hollows purely through layered gouache VALUE DEPTH & BRUSH THICKNESS (broad cloud_b & flat_b
    #   washes — ZERO pointed sweep_b spikes, ZERO contrived starburst tufts!):
    #   - Deep sunken shaded olive washes defining West empty resting imprint & East hollow under Amy
    #   - Subtle raised sunlit broad gouache planes along the sunlit lip & central divider crest
    #   - Soft grounded ambient-occlusion body contact shadow beneath Amy!
    if down_amt > 0.65:
        flat_b_h = brushes["flat"]
        flat_v_h = brushes.get("flat_val")
        cloud_b_h = brushes.get("cloud", flat_b_h)
        cloud_v_h = brushes.get("cloud_val", flat_v_h)

        c_nest_deep = pal.grass_color_for_sky(pal.GRASS_DARK * 0.72 + pal.MOON_BLUE * 0.16, sky).astype(np.float32)
        c_nest_slate = pal.grass_color_for_sky(pal.GRASS_DARK * 0.58 + pal.MOON_BLUE * 0.28, sky).astype(np.float32)
        c_nest_mid  = pal.grass_color_for_sky(pal.GRASS_DARK * 0.88 + pal.GRASS_MID * 0.12, sky).astype(np.float32)
        c_meadow_m  = pal.grass_color_for_sky(pal.GRASS_MID * 0.82 + pal.GRASS_BRIGHT * 0.18, sky).astype(np.float32)
        c_rim_soft  = pal.grass_color_for_sky(pal.GRASS_MID * 0.56 + pal.GRASS_BRIGHT * 0.44, sky).astype(np.float32)
        c_rim_lit   = pal.grass_color_for_sky(pal.GRASS_MID * 0.28 + pal.GRASS_BRIGHT * 0.72, sky).astype(np.float32)
        c_dapple_w  = pal.grass_color_for_sky(
            np.clip(pal.GRASS_BRIGHT * 1.02 + np.array([0.055, 0.030, -0.015], dtype=np.float32), 0.06, 0.92), sky
        ).astype(np.float32)
        rng_ov = np.random.default_rng(20260809)

        # 1) Soft broad tonal concave depression washes for BOTH West (-0.90, 0.0) & East (0.0, 0.0) hollows!
        #    Layered coarse-to-medium (wide soft cloud_b shadow wash -> medium directional flat_b pressed strokes)
        #    Pure color depth & brush weight — ZERO pointed grass spikes!
        for h_i, (hx_o, hy_o) in enumerate([(-0.90, 0.0), (0.0, 0.0)]):
            # 1a) Broad soft recessed olive base plane shaping the resting body depression (head/shoulders/waist/legs)
            n_broad = 26 if h_i == 0 else 24
            for bk in range(n_broad):
                u_y = float(rng_ov.uniform(-0.88, 0.88))
                if u_y > 0.56:
                    half_w = 0.21 + 0.10 * max(0.0, 1.0 - ((u_y - 0.70) / 0.26) ** 2)
                elif u_y > 0.08:
                    half_w = 0.36
                else:
                    half_w = 0.30 - 0.08 * max(0.0, (-0.08 - u_y) / 0.82)
                u_x = float(rng_ov.uniform(-0.92, 0.92)) * half_w
                px_o = hx_o + u_x
                py_o = hy_o + u_y * 0.94
                pz_o = float(tm.terrain_height(px_o, py_o)) + 0.01
                # Gentle longitudinal & slightly outward impression direction (harmonious with surrounding meadow washes!)
                ang_o = math.pi * 0.5 + u_x * 0.55 + float(rng_ov.uniform(-0.24, 0.24))
                L_o = float(rng_ov.uniform(0.42, 0.72))
                p_a = np.array([[px_o - 0.5 * L_o * math.cos(ang_o), py_o - 0.5 * L_o * math.sin(ang_o), pz_o],
                                [px_o + 0.5 * L_o * math.cos(ang_o), py_o + 0.5 * L_o * math.sin(ang_o), pz_o + 0.02]], dtype=np.float64)
                sx_o, sy_o, sz_o, f_px_o = project_points(p_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
                if sz_o[0] < 0.3 or sz_o[1] < 0.3:
                    continue
                L_px_o = math.hypot(sx_o[1] - sx_o[0], sy_o[1] - sy_o[0])
                if L_px_o < 6.0 * s:
                    continue
                hw_o = float(np.clip(0.115 * f_px_o / max(float(sz_o[0]), 0.5), 10.0 * s, 30.0 * s))
                # Deeper cool-olive shadow along left (West-facing concave wall) & central spine; softer toward right rise
                is_deep_w = (u_x < 0.02)
                col_o = c_nest_deep if is_deep_w else c_nest_mid
                bi_c = (bk + h_i * 13) % len(cloud_b_h)
                draw_curved_stroke(
                    canvas, float(sx_o[0]), float(sy_o[0]), float(sx_o[1]), float(sy_o[1]),
                    0.06 * L_px_o * (1.0 if u_x >= 0 else -1.0), hw_o,
                    cloud_b_h[bi_c], col_o, None,
                    0.56 if is_deep_w else 0.46,
                    val_mod_tex=(cloud_v_h[bi_c] if cloud_v_h is not None else None), val_strength=0.045,
                    char_mask=char_mask, stroke_z=float(sz_o[0]), depth_buf=None, force_behind_char=(char_mask is not None),
                )

            # 1b) Medium-weight painterly flat_b strokes inside depression giving subtle pressed-bed texture (NO pointed tips!)
            n_med = 30 if h_i == 0 else 24
            for mk in range(n_med):
                u_y = float(rng_ov.uniform(-0.84, 0.84))
                half_w = 0.28 if u_y > 0.05 else 0.24
                u_x = float(rng_ov.uniform(-1.0, 1.0)) * half_w
                px_o = hx_o + u_x
                py_o = hy_o + u_y * 0.90
                pz_o = float(tm.terrain_height(px_o, py_o)) + 0.01
                ang_o = math.atan2(u_y * 0.65, u_x * 1.1 + 0.15) + float(rng_ov.uniform(-0.28, 0.28))
                L_o = float(rng_ov.uniform(0.28, 0.52))
                p_a = np.array([[px_o - 0.5 * L_o * math.cos(ang_o), py_o - 0.5 * L_o * math.sin(ang_o), pz_o],
                                [px_o + 0.5 * L_o * math.cos(ang_o), py_o + 0.5 * L_o * math.sin(ang_o), pz_o + 0.02]], dtype=np.float64)
                sx_o, sy_o, sz_o, f_px_o = project_points(p_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
                if sz_o[0] < 0.3 or sz_o[1] < 0.3:
                    continue
                L_px_o = math.hypot(sx_o[1] - sx_o[0], sy_o[1] - sy_o[0])
                if L_px_o < 5.0 * s:
                    continue
                hw_m = float(np.clip(0.048 * f_px_o / max(float(sz_o[0]), 0.5), 4.5 * s, 13.0 * s))
                if h_i == 0 and u_x < -0.06 and (mk % 3 != 2):
                    col_m = c_nest_slate
                elif u_x < -0.05:
                    col_m = c_nest_deep
                else:
                    col_m = c_nest_mid if (mk % 3 != 0) else c_meadow_m
                bi_f = (mk + h_i * 17) % len(flat_b_h)
                draw_curved_stroke(
                    canvas, float(sx_o[0]), float(sy_o[0]), float(sx_o[1]), float(sy_o[1]),
                    0.07 * L_px_o, hw_m, flat_b_h[bi_f], col_m, None, 0.52,
                    val_mod_tex=(flat_v_h[bi_f] if flat_v_h is not None else None), val_strength=0.048,
                    char_mask=char_mask, stroke_z=float(sz_o[0]), depth_buf=None, force_behind_char=(char_mask is not None),
                )

            # 1c) Round 8 (West shadow hollow h_i == 0): Directional wind-swept grass-blade brushwork &
            #     warm dappled sunlit-edge wisps integrating the empty resting hollow organically into the meadow!
            if h_i == 0:
                t_w8 = float(eff_frame) / 12.0
                for wk in range(22):
                    ang_w = (2.0 * math.pi * wk) / 22.0 + float(rng_ov.uniform(-0.10, 0.10))
                    ca_w, sa_w = math.cos(ang_w), math.sin(ang_w)
                    r_w = float(rng_ov.uniform(0.86, 1.08))
                    px_w = hx_o + ca_w * 0.40 * r_w
                    py_w = hy_o + sa_w * 0.92 * r_w
                    pz_w = float(tm.terrain_height(px_w, py_w)) + 0.018
                    # Wind-swept ENE tangential flow along hollow rim
                    sw_w = 0.08 * math.sin(t_w8 * 1.15 + wk * 0.55)
                    dir_ang = math.atan2(-0.28 + 0.45 * ca_w, 0.72 - 0.35 * sa_w) + sw_w
                    L_w = float(rng_ov.uniform(0.24, 0.42))
                    p_w = np.array([
                        [px_w - 0.35 * L_w * math.cos(dir_ang), py_w - 0.35 * L_w * math.sin(dir_ang), pz_w],
                        [px_w + 0.65 * L_w * math.cos(dir_ang), py_w + 0.65 * L_w * math.sin(dir_ang), pz_w + 0.02],
                    ], dtype=np.float64)
                    sx_w, sy_w, sz_w, f_px_w = project_points(p_w, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
                    if sz_w[0] < 0.3 or sz_w[1] < 0.3:
                        continue
                    L_px_w = math.hypot(sx_w[1] - sx_w[0], sy_w[1] - sy_w[0])
                    if L_px_w < 4.5 * s:
                        continue
                    hw_w = float(np.clip(0.036 * f_px_w / max(float(sz_w[0]), 0.5), 3.2 * s, 9.5 * s))
                    is_sun_w = (ca_w > -0.10)
                    col_w0 = c_rim_soft if is_sun_w else c_nest_mid
                    col_w1 = c_dapple_w if (is_sun_w and wk % 2 == 0) else c_meadow_m
                    bi_w = (wk + 5) % len(flat_b_h)
                    draw_curved_stroke(
                        canvas, float(sx_w[0]), float(sy_w[0]), float(sx_w[1]), float(sy_w[1]),
                        0.08 * L_px_w, hw_w, flat_b_h[bi_w], col_w0, col_w1,
                        0.46 if is_sun_w else 0.42,
                        val_mod_tex=(flat_v_h[bi_w] if flat_v_h is not None else None), val_strength=0.052,
                        char_mask=char_mask, stroke_z=float(sz_w[0]), depth_buf=None, force_behind_char=(char_mask is not None),
                    )

        # 2) Broad, effortless sunlit gouache value planes along the raised hollow rim & central grass ridge divider
        #    (Pure warm value lift & broad cloud_b/flat_b thickness — blends seamlessly into meadow, ZERO sharp blades!)
        for h_i, (hx_o, hy_o) in enumerate([(-0.90, 0.0), (0.0, 0.0)]):
            rx_h, ry_h = 0.42, 0.94
            n_lip = 22
            for k in range(n_lip):
                ang = (2.0 * math.pi * k) / float(n_lip) + float(rng_ov.uniform(-0.10, 0.10))
                ca, sa_a = math.cos(ang), math.sin(ang)
                r_jit = float(rng_ov.uniform(0.95, 1.12))
                px = hx_o + ca * rx_h * r_jit
                py = hy_o + sa_a * ry_h * r_jit
                pz = float(tm.terrain_height(px, py)) + 0.02
                # Smooth tangential wash hugging the sunken contour
                tx, ty = -sa_a, ca
                L_lip = float(rng_ov.uniform(0.42, 0.68))
                p_a = np.array([[px - 0.5 * L_lip * tx, py - 0.5 * L_lip * ty, pz],
                                [px + 0.5 * L_lip * tx, py + 0.5 * L_lip * ty, pz + 0.02]], dtype=np.float64)
                sx_l, sy_l, sz_l, f_px_l = project_points(p_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
                if sz_l[0] < 0.3 or sz_l[1] < 0.3:
                    continue
                L_px_l = math.hypot(sx_l[1] - sx_l[0], sy_l[1] - sy_l[0])
                if L_px_l < 6.0 * s:
                    continue
                hw_l = float(np.clip(0.088 * f_px_l / max(float(sz_l[0]), 0.5), 8.0 * s, 24.0 * s))
                # Gentle sunlit catch ONLY on right/east raised edge; soft shadow-olive lip on left/west edge!
                is_sun_lip = (ca > 0.18)
                col_l = c_rim_lit if (is_sun_lip and k % 2 == 0) else (c_rim_soft if is_sun_lip else c_nest_mid)
                bi_l = (k + h_i * 11) % len(cloud_b_h)
                draw_curved_stroke(
                    canvas, float(sx_l[0]), float(sy_l[0]), float(sx_l[1]), float(sy_l[1]),
                    0.07 * L_px_l, hw_l, cloud_b_h[bi_l], col_l, None,
                    0.46 if is_sun_lip else 0.38,
                    val_mod_tex=(cloud_v_h[bi_l] if cloud_v_h is not None else None), val_strength=0.04,
                    char_mask=char_mask, stroke_z=float(sz_l[0]), depth_buf=None, force_behind_char=(char_mask is not None),
                )

        # Soft sunlit central divider ridge wash between empty West hollow & Amy's East hollow
        for k in range(14):
            px = -0.45 + float(rng_ov.uniform(-0.10, 0.10))
            py = float(rng_ov.uniform(-0.80, 0.80))
            pz = float(tm.terrain_height(px, py)) + 0.03
            L_d = float(rng_ov.uniform(0.38, 0.64))
            p_a = np.array([[px - 0.04, py - 0.5 * L_d, pz], [px + 0.06, py + 0.5 * L_d, pz + 0.03]], dtype=np.float64)
            sx_d, sy_d, sz_d, f_px_d = project_points(p_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
            if sz_d[0] < 0.3 or sz_d[1] < 0.3:
                continue
            L_px_d = math.hypot(sx_d[1] - sx_d[0], sy_d[1] - sy_d[0])
            hw_d = float(np.clip(0.082 * f_px_d / max(float(sz_d[0]), 0.5), 7.5 * s, 22.0 * s))
            bi_d = (k + 3) % len(cloud_b_h)
            draw_curved_stroke(
                canvas, float(sx_d[0]), float(sy_d[0]), float(sx_d[1]), float(sy_d[1]),
                0.05 * L_px_d, hw_d, cloud_b_h[bi_d],
                c_rim_soft if (k % 2 == 0) else c_rim_lit, None, 0.48,
                val_mod_tex=(cloud_v_h[bi_d] if cloud_v_h is not None else None), val_strength=0.04,
                char_mask=char_mask, stroke_z=float(sz_d[0]), depth_buf=None, force_behind_char=(char_mask is not None),
            )

        # 3) Grounded ambient-occlusion body contact shadow hugging Amy's lying silhouette (shifted slightly down-right)
        #    Strictly behind char_mask -> immediately anchors Amy FLAT inside the tall grass (NEVER standing!)
        if char_mask is not None and np.any(char_mask):
            ys_c, xs_c = np.where(char_mask)
            sh_ox, sh_oy = int(round(7 * s)), int(round(5 * s))
            pad_ao_lo = int(round(20 * s))
            pad_ao_hi = int(round(28 * s))
            x_min = max(0, int(xs_c.min()) - pad_ao_lo)
            x_max = min(W, int(xs_c.max()) + pad_ao_hi)
            y_min = max(0, int(ys_c.min()) - pad_ao_lo)
            y_max = min(H, int(ys_c.max()) + pad_ao_hi)
            sub_m = np.zeros((y_max - y_min, x_max - x_min), dtype=np.float32)
            src_y0 = max(0, y_min - sh_oy); src_y1 = min(H, y_max - sh_oy)
            src_x0 = max(0, x_min - sh_ox); src_x1 = min(W, x_max - sh_ox)
            dst_y0 = src_y0 + sh_oy - y_min; dst_y1 = src_y1 + sh_oy - y_min
            dst_x0 = src_x0 + sh_ox - x_min; dst_x1 = src_x1 + sh_ox - x_min
            sub_m[dst_y0:dst_y1, dst_x0:dst_x1] = char_mask[src_y0:src_y1, src_x0:src_x1].astype(np.float32)
            sub_m = np.maximum(sub_m, char_mask[y_min:y_max, x_min:x_max].astype(np.float32) * 0.90)
            for _ in range(int(round(4 * s * s))):
                p_m = np.pad(sub_m, 2, mode='edge')
                sub_m = (
                    p_m[0:-4, 2:-2] + p_m[1:-3, 2:-2] + p_m[2:-2, 2:-2] + p_m[3:-1, 2:-2] + p_m[4:, 2:-2]
                    + p_m[2:-2, 0:-4] + p_m[2:-2, 1:-3] + p_m[2:-2, 3:-1] + p_m[2:-2, 4:]
                ) / 9.0
            ao_a = np.clip(sub_m * 0.66, 0.0, 0.64) * (~char_mask[y_min:y_max, x_min:x_max]).astype(np.float32)
            ao_col = pal.grass_color_for_sky(pal.GRASS_DARK * 0.58 + pal.MOON_BLUE * 0.24, sky).astype(np.float32)
            patch_ao = canvas[y_min:y_max, x_min:x_max]
            patch_ao[:] = patch_ao * (1.0 - ao_a[..., None]) + ao_col[None, None, :] * ao_a[..., None]
        return

    p0_l, p1_l, w_l, kind_l, bid_l = [], [], [], [], []

    # 1) Sunlit curled perimeter grass rings around West hollow (-0.90, 0.0) & East hollow (0.0, 0.0)
    for h_idx, (hx, hy) in enumerate([(-0.90, 0.0), (0.0, 0.0)]):
        rx_h, ry_h = 0.37, 0.88
        n_ring = 72
        for k in range(n_ring):
            ang = (2.0 * math.pi * k) / float(n_ring) + float(rng.uniform(-0.06, 0.06))
            ca, sa_a = math.cos(ang), math.sin(ang)
            r_jit = float(rng.uniform(0.88, 1.16))
            px = hx + ca * rx_h * r_jit
            py = hy + sa_a * ry_h * r_jit
            pz = float(tm.terrain_height(px, py)) + 0.02
            be, bn, _, _ = tm.grass_wave_at(np.array([px]), np.array([py]), eff_frame, wind_state)
            # Outward + downwind sunlit tuft arch (tallest & brightest on rims so hollow reads with real 3D depth!)
            tuft_len = float(rng.uniform(0.32, 0.54))
            ox = ca * 0.60 + (0.50 if wind_state == "gale" else 0.18) + 0.25 * float(be[0])
            oy = sa_a * 0.60 + 0.18 * float(bn[0])
            on = math.hypot(ox, oy) + 1e-6
            ox /= on; oy /= on
            # In overhead view (down_amt ~ 1), lay rim tufts slightly flatter radially; in side view, arch up!
            dz_t = tuft_len * (0.62 * (1.0 - 0.55 * down_amt) + 0.14)
            horiz_t = tuft_len * (0.78 + 0.24 * down_amt)
            p0_l.append([px, py, pz])
            p1_l.append([px + ox * horiz_t, py + oy * horiz_t, pz + dz_t])
            w_l.append(float(rng.uniform(0.062, 0.118)))
            # Front/sunlit rim & outer halo get bright #D4DF74; occasional mid tufts weave organic texture
            kind_l.append(2 if (k % 6 != 0) else 1)
            bid_l.append(h_idx * 79 + k)

    # 2) Lush sunlit central grass divider crest between West (-0.90) & East (0.0) hollows!
    for k in range(44):
        px = -0.45 + float(rng.uniform(-0.15, 0.15))
        py = float(rng.uniform(-0.84, 0.80))
        pz = float(tm.terrain_height(px, py)) + 0.03
        be, bn, _, _ = tm.grass_wave_at(np.array([px]), np.array([py]), eff_frame, wind_state)
        tuft_len = float(rng.uniform(0.35, 0.54))
        lean_x = (0.55 if wind_state == "gale" else 0.20) + 0.28 * float(be[0])
        lean_y = float(rng.uniform(-0.22, 0.22)) + 0.15 * float(bn[0])
        dz_t = tuft_len * (0.60 * (1.0 - 0.55 * down_amt) + 0.14)
        p0_l.append([px, py, pz])
        p1_l.append([px + lean_x * tuft_len, py + lean_y * tuft_len, pz + dz_t])
        w_l.append(float(rng.uniform(0.070, 0.125)))
        kind_l.append(2)
        bid_l.append(200 + k)

    # 3) Inner pressed-stem grass texture strokes inside EMPTY West hollow (-0.90, 0.0) so it NEVER looks like flat paint!
    for k in range(42):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = math.sqrt(float(rng.uniform(0.02, 0.85)))
        px = -0.90 + math.cos(ang) * 0.30 * rad
        py = math.sin(ang) * 0.72 * rad
        pz = float(tm.terrain_height(px, py)) + 0.02
        # Pressed flat outward from hollow center -> reads clearly as combed grass blades inside depression!
        ox = math.cos(ang) * 0.75 + 0.35
        oy = math.sin(ang) * 0.75
        on = math.hypot(ox, oy) + 1e-6
        ox /= on; oy /= on
        slen = float(rng.uniform(0.22, 0.36))
        p0_l.append([px - ox * 0.25 * slen, py - oy * 0.25 * slen, pz])
        p1_l.append([px + ox * 0.75 * slen, py + oy * 0.75 * slen, pz + 0.04])
        w_l.append(float(rng.uniform(0.045, 0.080)))
        kind_l.append(0 if (k % 3 != 0) else 1)
        bid_l.append(300 + k)

    p0_a = np.array(p0_l, dtype=np.float64)
    p1_a = np.array(p1_l, dtype=np.float64)
    x0, y0, z0, f_px = project_points(p0_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
    x1, y1, z1, _ = project_points(p1_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
    zm = 0.5 * (z0 + z1)
    # Paint inner pressed bed strokes slightly before bright curled rim tufts within depth order
    z_order = zm + np.where(np.array(kind_l) == 0, 0.35, 0.0)

    for i in np.argsort(-z_order):
        if z0[i] < 0.25 or z1[i] < 0.25:
            continue
        sx0, sy0, sx1, sy1 = float(x0[i]), float(y0[i]), float(x1[i]), float(y1[i])
        if max(sx0, sx1) < -80 * s or min(sx0, sx1) > W + 80 * s or max(sy0, sy1) < -80 * s or min(sy0, sy1) > H + 80 * s:
            continue
        L_px = math.hypot(sx1 - sx0, sy1 - sy0)
        if L_px < 4.0 * s or L_px > 0.26 * H:
            continue
        hw_px = float(np.clip(0.5 * w_l[i] * f_px / max(float(zm[i]), 0.4), 3.0 * s, 15.0 * s))
        bi = bid_l[i] % len(sweep_b)
        kd = kind_l[i]
        if kd == 0:
            col0, col1, alp = c_dark, c_mid, 0.88
        elif kd == 1:
            col0, col1, alp = c_mid, c_lit, 0.90
        else:
            col0, col1, alp = c_mid * 0.55 + c_lit * 0.45, c_lit, 0.94
        sag = 0.13 * L_px * (1.0 if (sx1 >= sx0) else -1.0)
        draw_curved_stroke(
            canvas, sx0, sy0, sx1, sy1, sag, hw_px, sweep_b[bi], col0, col1, alp,
            val_mod_tex=(sweep_v[bi] if sweep_v is not None else None), val_strength=0.055,
            char_mask=char_mask, stroke_z=float(zm[i]), depth_buf=None, force_behind_char=(char_mask is not None),
        )


def _draw_opening_b_finite_clouds(sky_canvas, cam_pos, cam_R, focal_mm, sensor_w_mm, sky, brushes, W, H, shot_id, f24_idx=0):
    """Round S5e (Director kinetic abstraction — static_03 sky & brush energy, readable yet speed-warped!):
      - Aligned with swooping downward-tilt corridor (x=-46..-10, y=-12.8..-5.6, yaw 74..85 deg).
      - Expressive, bold, velocity-sheared hand-painted cumulus (20-26 wide cloud_b strokes + 5-7 windswept
        dry-brush trailing speed pulls streaming diagonally backward-left along opposite flight vector!).
      - Grounded flush cool-periwinkle inner undersides (zero sky seam, zero Lego 90-deg blocks, zero rigid 0-deg bars).
      - 05-01a: 4 sweeping varied clouds across 3 depths sweeping diagonally UP-LEFT as camera dives +54->+41 deg!
      - 05-01b: 3 expressive sunlit clouds gliding smoothly above rising rolling hills as camera dives +7->-4.5 deg!
    """
    cloud_b = brushes.get("cloud", brushes["flat"])
    cloud_v = brushes.get("cloud_val", brushes.get("flat_val"))
    broad_b = brushes.get("broad_drag", cloud_b)
    broad_v = brushes.get("broad_drag_val", cloud_v)
    rng = np.random.default_rng(10102097)

    yaw_ref = math.radians(76.5 if shot_id == "05-01a" else 80.5)
    f_vec = np.array([math.cos(yaw_ref), math.sin(yaw_ref), 0.0], dtype=np.float64)
    r_vec = np.array([math.sin(yaw_ref), -math.cos(yaw_ref), 0.0], dtype=np.float64)

    # (center_xyz, span_m, thick_m, d_fwd, tilt_deg, peak_u, sub_u, n_strokes, shear_deg)
    banks = []
    if shot_id == "05-01a":
        # Corridor midpoint at f=10 is (-40.5, -11.7), pitch dives +54 -> +41 deg (FOV spans ~18..77 deg!)
        mid_a = np.array([-40.5, -11.7, 0.8], dtype=np.float64)
        specs_a = [
            # FAR HIGH DECK (d_fwd=115m -> slow stately drift in upper sky)
            (115.0, -54.0, 60.5, 96.0, 15.0, -8.5, -0.20, +0.16, 26, -7.0),  # sweeping upper-left sunlit cumulus
            (112.0,  58.0, 62.5, 68.0,  9.5, +6.0, +0.14, -0.20, 18, -5.0),  # airy windswept high right streak
            # MID-ALTITUDE DECK (d_fwd=62m -> bold mid-speed upward-left sweep)
            ( 62.0,  -4.0, 53.5, 58.0, 10.2, -6.5, +0.18, -0.18, 24, -9.0),  # expressive kinetic hero mid-cloud
            # NEAR SWIFT LOWER DECK (d_fwd=28m -> thrilling close-up diagonal rush!)
            ( 28.0, -22.0, 38.0, 29.0,  5.2, -9.5, -0.16, +0.20, 22, -12.0), # rushing near-left cloud sweeping up-left
            ( 28.0,  26.0, 39.0, 34.0,  6.0, -7.5, -0.22, +0.14, 24, -11.0), # grand foreground cloud diving past center!
            ( 29.0,  64.0, 37.5, 28.0,  5.0, -8.5, +0.16, -0.16, 22, -11.0), # whipping in from lower-right!
        ]
        for df, sr, el_d, sp, th, tdeg, pu, su, ns, shd in specs_a:
            cz_p = mid_a + df * f_vec + sr * r_vec
            cz_p[2] = mid_a[2] + df * math.tan(math.radians(el_d))
            banks.append((cz_p, sp, th, df, tdeg, pu, su, ns, shd))
    else:
        # 05-01b: camera midpoint at f=44 is (-21.6, -7.9), pitch dives +7 -> -4.5 deg
        mid_b = np.array([-21.6, -7.9, 1.0], dtype=np.float64)
        specs_b = [
            (180.0, -144.0, 14.2, 104.0, 15.0, -7.5, -0.14, +0.20, 26, -5.0), # windswept left cumulus gliding out
            (172.0,  -12.0, 11.4, 122.0, 17.5, -3.5, -0.22, +0.16, 30, -6.0), # expressive tilted hero cumulus (static_03!)
            (184.0,  124.0, 15.8, 104.0, 14.5, +6.5, +0.18, -0.16, 26, -4.5), # entering sunlit right cumulus
        ]
        for df, sr, el_d, sp, th, tdeg, pu, su, ns, shd in specs_b:
            cz_p = mid_b + df * f_vec + sr * r_vec
            cz_p[2] = mid_b[2] + df * math.tan(math.radians(el_d))
            banks.append((cz_p, sp, th, df, tdeg, pu, su, ns, shd))

    strokes = []
    for ci, (c_xyz, sp, th, df, tdeg, pu, su, n_st, sh_deg) in enumerate(banks):
        t_rad = math.radians(tdeg)
        u_dir = r_vec * math.cos(t_rad) + np.array([0.0, 0.0, math.sin(t_rad)], dtype=np.float64)
        z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        sh_rad = math.radians(sh_deg)
        # Velocity-warped speed-pull tangent (sweeps slightly upward-left opposite the downward-right dive!)
        wisp_dir = r_vec * math.cos(sh_rad) + np.array([0.0, 0.0, -math.sin(sh_rad)], dtype=np.float64)

        def _env_top(u_val):
            edge_t = max(0.0, 1.0 - (u_val / 0.50) ** 3)
            dome1 = 0.78 * math.exp(-((u_val - pu) / 0.25) ** 2)
            dome2 = 0.44 * math.exp(-((u_val - su) / 0.22) ** 2)
            return th * edge_t * (0.24 + dome1 + dome2)

        # 1) Grounded substantial cool-periwinkle inner underside (30% of strokes, flush & sculptural!)
        n_shd = max(7, int(round(n_st * 0.30)))
        for si in range(n_shd):
            u_c = float(rng.uniform(-0.36, 0.34))
            z_c = float(rng.uniform(-0.04, 0.16)) * th
            hl = 0.5 * sp * float(rng.uniform(0.26, 0.42))
            dt_l = float(rng.uniform(-0.10, 0.10))
            ud = u_dir * math.cos(dt_l) + z_up * math.sin(dt_l)
            pc = c_xyz + u_dir * (u_c * sp) + z_up * z_c
            hw_m = th * float(rng.uniform(0.28, 0.42))
            strokes.append((0, df, pc - ud * hl, pc + ud * hl, hw_m,
                            (ci * 7 + si) % len(cloud_b), float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-1.0, 1.0)), False))

        # 2) Bold expressive sunlit cumulus body (fewer, wider, looser strokes -> hand-painted gouache abstraction!)
        n_lit = n_st - n_shd
        for li in range(n_lit):
            u_c = float(rng.uniform(-0.42, 0.40))
            z_max = max(0.16 * th, _env_top(u_c))
            z_c = float(rng.uniform(0.01, 0.94) ** 1.18) * z_max
            # Dynamic shear: upper cloud crowns lean slightly backward-left with flight velocity!
            u_shear = u_c - 0.14 * (z_c / max(th, 1e-3))
            len_f = float(rng.uniform(0.28, 0.50)) * (1.0 - 0.34 * (z_c / max(th, 1e-3)))
            hl = 0.5 * sp * max(0.18, len_f)
            dt_l = float(rng.uniform(-0.11, 0.11))
            ud = u_dir * math.cos(dt_l) + z_up * math.sin(dt_l)
            pc = c_xyz + u_dir * (u_shear * sp) + z_up * z_c
            pa, pb = pc - ud * hl, pc + ud * hl
            if (li % 3) == 0:
                pa, pb = pb, pa
            hw_m = th * float(rng.uniform(0.28, 0.46))
            strokes.append((1, df, pa, pb, hw_m,
                            (ci * 11 + li) % len(cloud_b), float(rng.uniform(-0.13, 0.13)), float(rng.uniform(-1.0, 1.0)), False))

        # 3) Sweeping windswept dry-brush kinetic speed-pull wisps trailing backward-left off cloud edge (static_03 energy!)
        n_wisp = 5 if shot_id == "05-01a" else 4
        for wi in range(n_wisp):
            u_w = float(rng.uniform(-0.56, -0.26))
            z_w = float(rng.uniform(0.04, 0.65)) * th
            hl_w = 0.5 * sp * float(rng.uniform(0.28, 0.52))
            pc_w = c_xyz + u_dir * (u_w * sp) + z_up * z_w
            hw_w = th * float(rng.uniform(0.10, 0.22))
            strokes.append((1, df, pc_w - wisp_dir * hl_w, pc_w + wisp_dir * hl_w, hw_w,
                            (ci * 5 + wi) % len(broad_b), float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.6, 0.8)), True))

    strokes.sort(key=lambda s: (-s[1], s[0]))
    p0_a = np.array([s[2] for s in strokes], dtype=np.float64)
    p1_a = np.array([s[3] for s in strokes], dtype=np.float64)
    x0, y0, z0, f_px = project_points(p0_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
    x1, y1, z1, _ = project_points(p1_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)

    for k, s in enumerate(strokes):
        if z0[k] < 10.0 or z1[k] < 10.0:
            continue
        sx0, sy0, sx1, sy1 = float(x0[k]), float(y0[k]), float(x1[k]), float(y1[k])
        if max(sx0, sx1) < -0.55 * W or min(sx0, sx1) > 1.55 * W or max(sy0, sy1) < -0.50 * H or min(sy0, sy1) > 1.50 * H:
            continue
        zm_k = 0.5 * (float(z0[k]) + float(z1[k]))
        is_wisp = bool(s[8])
        hw_px = float(np.clip(s[4] * f_px / max(zm_k, 12.0), 7.0 if is_wisp else 16.0, 0.075 * H))
        tier = s[0]
        if tier == 0:
            sy0 += hw_px * 0.16
            sy1 += hw_px * 0.16
            sx0 += hw_px * 0.14
            sx1 += hw_px * 0.14
            hw_px *= 1.08
        b_idx = s[5]
        if is_wisp:
            b_tex = broad_b[b_idx % len(broad_b)]
            v_tex = broad_v[b_idx % len(broad_v)] if broad_v is not None else None
        else:
            b_tex = cloud_b[b_idx % len(cloud_b)]
            v_tex = cloud_v[b_idx % len(cloud_v)] if cloud_v is not None else None
        base_c = sky["cloud_light"] if tier == 1 else sky["cloud_dark"]
        col = np.clip(base_c * (1.0 + 0.025 * s[7]), 0.04, 0.96).astype(np.float32)
        orig_l = max(math.hypot(sx1 - sx0, sy1 - sy0), 1.0)
        sag = s[6] * orig_l * (0.18 if is_wisp else 0.14)
        alp = (0.64 if is_wisp else 0.95) if tier == 1 else 0.92
        draw_curved_stroke(
            sky_canvas, sx0, sy0, sx1, sy1, sag, hw_px,
            b_tex, col, None, alp,
            val_mod_tex=v_tex, val_strength=0.030, capillary_rim=0.0,
        )


def _draw_opening_b_corridor_grass_and_flowers(canvas, cam_pos, cam_R, focal_mm, sensor_w_mm, sky, brushes,
                                               W, H, eff_frame, shot_id, m_prof, params,
                                               obj_id=None, depth=None, f24_idx=0):
    """Round S5e (Director kinetic abstraction — slightly velocity-warped, expressive & readable, static_03 rush!):
      - 05-01a: Tapered wild whipping grass blades & windswept lime dry-brush arcs surging upward as camera dives +54->+41 deg!
      - 05-01b:
          1) Soft world-locked undulating rolling hills rising smoothly as camera dives +7->-4.5 deg (zero dark seam!)
          2) Luminous bright summer yellow-green sunlit swells (always cheerful & harmonious with 05-01c!)
          3) TRUE 2D optical-flow-warped perspective-fanning dry-brush meadow currents (flat_b + broad_drag ONLY ->
             ZERO sweep_b tadpoles!) + exhilarating static_03 multi-bristle sunlit lime & cream-white speed flashes!
          4) Full-meadow 0%-trail loose painterly 5-petal wildflowers gliding smoothly 11-45 frames across FULL screen
             (ZERO mid-screen pop-in, ZERO strobe, true near-big to far-small perspective readability!)
    """
    import timeline_24fps as t24
    rng = np.random.default_rng(10152089)
    fwd_xy = np.array([math.cos(math.radians(78.0)), math.sin(math.radians(78.0))], dtype=np.float64)
    sweep_b = brushes["sweep"]
    sweep_v = brushes.get("sweep_val")
    flat_b = brushes["flat"]
    flat_v = brushes.get("flat_val")
    cloud_b = brushes.get("cloud", flat_b)
    cloud_v = brushes.get("cloud_val", flat_v)
    broad_b = brushes.get("broad_drag", flat_b)
    broad_v = brushes.get("broad_drag_val", flat_v)
    flw_p = brushes["flower_petal"]
    flw_c_b = brushes["flower_core"]

    # Luminous sunlit summer meadow palette strictly matching 05-01c & static_01/03 (NEVER dark muddy grey!)
    c_shd = pal.grass_color_for_sky(pal.GRASS_DARK * 0.44 + pal.GRASS_MID * 0.56, sky).astype(np.float32)
    c_dk  = pal.grass_color_for_sky(pal.GRASS_DARK * 0.20 + pal.GRASS_MID * 0.80, sky).astype(np.float32)
    c_mid = pal.grass_color_for_sky(pal.GRASS_MID * 0.56 + pal.GRASS_BRIGHT * 0.44, sky).astype(np.float32)
    c_lit = pal.grass_color_for_sky(pal.GRASS_MID * 0.06 + pal.GRASS_BRIGHT * 0.94, sky).astype(np.float32)
    c_glint = np.clip(c_lit * 0.42 + pal.FLOWER_WHITE.astype(np.float32) * 0.58, 0.10, 0.94).astype(np.float32)
    for gc in (c_shd, c_dk, c_mid, c_lit):
        gc[0] = min(0.91, max(gc[0] * 1.07, gc[1] * 0.93))
        gc[2] = min(gc[2] * 0.44, gc[1] * 0.44)
    g_cols = [c_shd, c_dk, c_mid, c_lit]

    if shot_id == "05-01a":
        # Wild, tapered, velocity-warped gestural grass tips rushing left & surging up as camera dives +54 -> +41 deg!
        n_clumps = 820
        blades_per_clump = 3
        p_mid_l, p_tip_l, hw_l, tier_l, bid_l, lean_l = [], [], [], [], [], []
        for ci in range(n_clumps):
            s_u = -0.12 + 0.62 * ((ci + float(rng.uniform(-0.30, 0.30))) / float(n_clumps))
            if math.sin(s_u * 38.0 + 0.6) < -0.58 and (ci % 3 != 0):
                continue
            px_c = -46.0 + 36.0 * s_u
            py_c = -12.8 + 7.2 * s_u
            d_c = float(rng.uniform(1.15, 2.25))
            clump_tier = 0 if (d_c < 1.45) else (1 if d_c < 1.85 else 2)
            hero_crest = 1.28 if ((ci % 5) == 0) else (0.84 if ((ci % 3) == 1) else 1.02)
            clump_h_mul = hero_crest * (0.86 + 0.22 * math.sin(s_u * 26.0 + ci * 0.19))
            gz_c = float(tm.terrain_height(px_c, py_c))
            for bi in range(blades_per_clump):
                d_a = d_c + float(rng.uniform(-0.08, 0.08))
                wx = px_c + fwd_xy[0] * d_a + float(rng.uniform(-0.14, 0.14))
                wy = py_c + fwd_xy[1] * d_a + float(rng.uniform(-0.06, 0.06))
                # Tall expressive grass crests reaching nicely into bottom 12%..28% as pitch dives +54->+41 deg!
                gh = (0.95 + d_a * float(rng.uniform(0.56, 0.78))) * clump_h_mul
                lean_x = -(0.52 + float(rng.uniform(-0.14, 0.28))) * gh
                lean_y = float(rng.uniform(-0.06, 0.06)) * gh
                p_mid_l.append([wx + 0.44 * lean_x, wy + 0.44 * lean_y, gz_c + 0.60 * gh])
                p_tip_l.append([wx + lean_x, wy + lean_y, gz_c + gh])
                hw_l.append(float(rng.uniform(0.032, 0.068)) * (1.25 if clump_tier == 0 else 0.90))
                tier_l.append(min(3, clump_tier + (1 if (bi == 2 and clump_tier > 0) else 0)))
                bid_l.append(ci * 5 + bi)
                lean_l.append(-1.0 if ((ci + bi) % 5 != 0) else 1.0)

        pm_a = np.array(p_mid_l, dtype=np.float64)
        pt_a = np.array(p_tip_l, dtype=np.float64)
        xm, ym, zm_v, f_px = project_points(pm_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
        xt, yt, zt_v, _ = project_points(pt_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)

        for idx in np.argsort(-zt_v):
            if zt_v[idx] < 0.35 or zm_v[idx] < 0.25:
                continue
            tx, ty = float(xt[idx]), float(yt[idx])
            if tx < -0.18 * W or tx > 1.18 * W:
                continue
            if ty < 0.64 * H or ty > 1.06 * H:
                continue
            mx, my = float(xm[idx]), float(ym[idx])
            vx, vy = mx - tx, my - ty
            if vy < 12.0:
                vx, vy = 42.0, 105.0
            scale_bot = (H + 64.0 - ty) / max(vy, 14.0)
            bx = tx + vx * scale_bot
            by = H + 64.0
            # Expressive velocity-warped left-sweeping whip!
            whip_px = float(np.clip(0.085 * W / max(float(zt_v[idx]), 0.90), 36.0, 0.115 * W))
            tx_s = tx - whip_px
            hw_px = float(np.clip(hw_l[idx] * f_px / max(float(zt_v[idx]), 0.55), 8.0, 26.0))
            bi = bid_l[idx] % len(sweep_b)
            col = g_cols[tier_l[idx]]
            L_b = math.hypot(tx_s - bx, ty - by)
            sag = lean_l[idx] * 0.135 * L_b
            # Tapered sweep_b pointed grass tips (ZERO blunt square cutoffs!) + airy dry-brush broad streaks!
            use_drag = ((idx % 4) == 0)
            b_tex = broad_b[bi % len(broad_b)] if use_drag else sweep_b[bi]
            v_tex = (broad_v[bi % len(broad_v)] if broad_v is not None else None) if use_drag else (sweep_v[bi] if sweep_v is not None else None)
            draw_curved_stroke(
                canvas, bx, by, tx_s, ty, sag, hw_px,
                b_tex, col, None, 0.92 if use_drag else 0.98,
                val_mod_tex=v_tex, val_strength=0.065,
            )
        return

    # =========================================================================
    # 05-01b: SWOOPING VELOCITY-WARPED ABSTRACT GOUACHE MEADOW SEA (static_03 ENERGY + FULL-DEPTH READABILITY!)
    # =========================================================================
    f_px = (focal_mm / sensor_w_mm) * float(W)
    s_cam = float(cam_pos[0]) * 0.980 + float(cam_pos[1]) * 0.196
    # Previous frame camera for exact per-stroke 3D -> 2D perspective optical-flow warping!
    prev_pose = t24.get_camera_pose_24(max(22, int(f24_idx) - 1))
    prev_pos = prev_pose["pos"]
    prev_R = prev_pose["R"]
    # Dive progress (0.0 at f24=22 -> 1.0 at f24=65): speed energy & expressive abstraction swell as camera dives closer!
    u_dive = float(np.clip((int(f24_idx) - 22) / 43.0, 0.0, 1.0))

    # 1) SOFT 3D-WORLD-LOCKED UNDULATING DOUBLE-HILL PASTORAL HORIZON (ZERO dark seam, ZERO ruler line!)
    if obj_id is not None:
        is_g1 = (obj_id == 1)
        has_g1 = np.any(is_g1, axis=0)
        y_mesh = np.where(has_g1, np.argmax(is_g1, axis=0), int(0.45 * H)).astype(np.float32)
        xs_c = np.arange(W, dtype=np.float32)
        s_far = s_cam + (xs_c - 0.5 * W) * (210.0 / f_px)
        s_mid = s_cam + (xs_c - 0.5 * W) * ( 78.0 / f_px)
        y_far_hill = y_mesh - (
            16.0
            + 15.0 * np.sin(s_far * 0.021 + 0.5)
            +  9.5 * np.cos(s_far * 0.044 - 1.0)
            +  4.0 * np.sin(s_far * 0.082 + 1.8)
        )
        y_mid_hill = y_mesh - (
            7.0
            + 9.0 * np.sin(s_mid * 0.038 - 0.8)
            + 5.0 * np.cos(s_mid * 0.075 + 0.6)
        )
        yy_grid = np.arange(H, dtype=np.float32)[:, None]

        # 1a) Airy misty distant hill (aerial perspective matching 05-01c!)
        c_far_hill = pal.apply_aerial_perspective(
            c_mid * 0.74 + c_dk * 0.26, 300.0, sky, near_start=50.0, far_scale=950.0, max_fade=0.88
        ).astype(np.float32)
        a_far = np.clip((yy_grid - y_far_hill[None, :]) / 2.6, 0.0, 1.0) * np.clip((y_mesh[None, :] + 14.0 - yy_grid) / 8.0, 0.0, 1.0)
        if np.any(a_far > 0.01):
            canvas[:] = canvas * (1.0 - a_far[..., None]) + c_far_hill[None, None, :] * a_far[..., None]

        # 1b) Luminous sunlit warm-olive rolling main crest smoothly covering raw Blender horizon seam (+28px downward!)
        c_ridge = pal.apply_aerial_perspective(
            c_mid * 0.72 + c_lit * 0.28, 75.0, sky, near_start=50.0, far_scale=950.0, max_fade=0.72
        ).astype(np.float32)
        a_mid = np.clip((yy_grid - y_mid_hill[None, :]) / 2.6, 0.0, 1.0) * np.clip((y_mesh[None, :] + 30.0 - yy_grid) / 22.0, 0.0, 1.0)
        if np.any(a_mid > 0.01):
            canvas[:] = canvas * (1.0 - a_mid[..., None]) + c_ridge[None, None, :] * a_mid[..., None]

        # Expressive hand-painted curved ridge strokes along the rolling hill
        s_step = 15.0
        s0_h = math.floor((s_cam - 110.0) / s_step) * s_step
        for ki in range(18):
            sw = s0_h + ki * s_step
            xc_h = 0.5 * W + (sw - s_cam) * (f_px / 78.0)
            if xc_h < -0.22 * W or xc_h > 1.22 * W:
                continue
            span_h = 0.18 * W
            ix_l = int(np.clip(round(xc_h - 0.5 * span_h), 0, W - 1))
            ix_r = int(np.clip(round(xc_h + 0.5 * span_h), 0, W - 1))
            yl_h = float(y_mid_hill[ix_l]) + 6.0
            yr_h = float(y_mid_hill[ix_r]) + 6.0
            h_hash_i = int(round(sw / s_step)) & 0xFF
            col_h = np.clip(c_ridge * (0.95 + 0.10 * ((h_hash_i * 37) % 11) / 10.0), 0.08, 0.93).astype(np.float32)
            draw_curved_stroke(
                canvas, xc_h - 0.5 * span_h, yl_h, xc_h + 0.5 * span_h, yr_h,
                -3.5, 11.0, cloud_b[h_hash_i % len(cloud_b)], col_h, None, 0.76,
                val_mod_tex=(cloud_v[h_hash_i % len(cloud_v)] if cloud_v is not None else None), val_strength=0.045,
            )

    # 2) VIBRANT SUNLIT 3D MEADOW COLOR FIELD (luminous warm olive + breezy dappled cloud shadows — ALWAYS bright into 05-01c!)
    if obj_id is not None and depth is not None:
        g_mask = (obj_id == 1) & (depth > 0.35) & (depth < 42.0)
        if np.any(g_mask):
            ys_g, xs_g = np.where(g_mask)
            d_g = depth[ys_g, xs_g].astype(np.float64)
            nx_c = (xs_g.astype(np.float64) + 0.5 - 0.5 * W) / f_px
            ny_c = (0.5 * H - (ys_g.astype(np.float64) + 0.5)) / f_px
            wx_p = cam_pos[0] + d_g * (nx_c * cam_R[0, 0] + ny_c * cam_R[0, 1] - cam_R[0, 2])
            wy_p = cam_pos[1] + d_g * (nx_c * cam_R[1, 0] + ny_c * cam_R[1, 1] - cam_R[1, 2])

            s_along = wx_p * 0.980 + wy_p * 0.196
            s_cross = -wx_p * 0.196 + wy_p * 0.980
            # Diagonal sunlit/cloud-shadow meadow dapples (lively contrast, NEVER plunging whole meadow dark muddy olive!)
            w_shd = (
                0.62
                + 0.28 * np.sin(s_along * 0.165 + s_cross * 0.135 + 0.4)
                + 0.14 * np.cos(s_along * 0.105 - s_cross * 0.195 - 0.5)
            )
            dep_w = np.clip((34.0 - d_g) / 18.0, 0.0, 1.0).astype(np.float32)
            dep_w = dep_w * dep_w * (3.0 - 2.0 * dep_w)

            t_s = np.clip((w_shd - 0.18) / 0.78, 0.0, 1.0).astype(np.float32)
            t1 = np.clip(t_s / 0.42, 0.0, 1.0)[:, None]
            t2 = np.clip((t_s - 0.42) / 0.58, 0.0, 1.0)[:, None]
            wash_c = np.where(
                (t_s < 0.42)[:, None],
                c_shd[None, :] * (1.0 - t1) + c_mid[None, :] * t1,
                c_mid[None, :] * (1.0 - t2) + c_lit[None, :] * t2,
            )
            cur_g = canvas[ys_g, xs_g]
            blend_k = (0.88 * dep_w)[:, None]
            canvas[ys_g, xs_g] = cur_g * (1.0 - blend_k) + wash_c * blend_k

    # 3) VELOCITY-WARPED PERSPECTIVE-FANNING ABSTRACT GOUACHE CURRENTS (static_03 KINETIC RUSH, ZERO sweep_b TADPOLES!)
    # Every 3D world brushstroke projects through BOTH current & prev camera so its orientation & slight kinetic curve
    # follow the TRUE swooping optical flow field (fanning diagonally as the camera dives +7 -> -4.5 deg)!
    n_sweeps = 2400
    s_u_b = rng.uniform(-0.18, 1.24, size=n_sweeps)
    d_a_b = np.exp(rng.uniform(math.log(1.60), math.log(24.0), size=n_sweeps))
    wx_b = -46.0 + 36.0 * s_u_b + fwd_xy[0] * d_a_b + rng.uniform(-0.90, 0.90, size=n_sweeps)
    wy_b = -12.8 + 7.2 * s_u_b + fwd_xy[1] * d_a_b + rng.uniform(-0.45, 0.45, size=n_sweeps)
    gz_b = tm.terrain_height(wx_b, wy_b) + rng.uniform(0.04, 0.25, size=n_sweeps)
    bp_a = np.stack([wx_b, wy_b, gz_b], axis=1)
    bx_s, by_s, bz_cam, _ = project_points(bp_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
    px_s, py_s, pz_cam, _ = project_points(bp_a, prev_pos, prev_R, focal_mm, sensor_w_mm, W, H)

    b_vis = np.where(
        (bz_cam >= 1.30) & (bz_cam <= 26.0) & (pz_cam >= 0.80)
        & (bx_s >= -0.35 * W) & (bx_s <= 1.35 * W)
        & (by_s >= 0.34 * H) & (by_s <= 1.08 * H)
    )[0]
    snap_g = canvas.copy()
    for idx in b_vis[np.argsort(-bz_cam[b_vis])]:
        z_v = float(bz_cam[idx])
        xv, yv = float(bx_s[idx]), float(by_s[idx])
        ix_c = int(np.clip(round(xv), 0, W - 1))
        iy_c = int(np.clip(round(yv), 0, H - 1))
        if obj_id is not None and obj_id[iy_c, ix_c] != 1:
            continue
        # Smooth distance & horizon fades so ZERO strokes ever pop in/out mid-screen!
        z_fade = float(np.clip((z_v - 1.30) / 0.85, 0.0, 1.0) * np.clip((26.0 - z_v) / 6.0, 0.0, 1.0))
        if z_fade < 0.04:
            continue

        # TRUE 2D optical flow vector (vx_f, vy_f) at this exact 3D meadow coordinate!
        vx_f = xv - float(px_s[idx])
        vy_f = yv - float(py_s[idx])
        v_mag = math.hypot(vx_f, vy_f)
        if v_mag < 1.5:
            ux_v, uy_v = -1.0, 0.08
            v_mag = 12.0
        else:
            ux_v, uy_v = vx_f / v_mag, vy_f / v_mag
        # Expressive kinetic deformation: slightly exaggerate downward-fanning perspective warp near foreground!
        near_k = float(np.clip((8.0 - z_v) / 6.2, 0.0, 1.0))
        warp_ang = (0.12 * near_k * (0.5 + 0.5 * u_dive)) * ((xv / float(W) - 0.5) * 1.4) + (((idx % 7) - 3) * 0.025)
        cw_a, sw_a = math.cos(warp_ang), math.sin(warp_ang)
        ux_d = ux_v * cw_a - uy_v * sw_a
        uy_d = ux_v * sw_a + uy_v * cw_a

        # Stroke length scales naturally with TRUE optical flow + expressive abstraction (20%..56% W -> silky 24fps rush!)
        base_span = (0.16 + 0.14 * near_k + 0.09 * u_dive) * W + v_mag * (1.85 + 0.80 * near_k)
        span_px = float(np.clip(base_span * (0.78 + 0.44 * (((idx * 17) % 11) / 10.0)), 0.14 * W, 0.56 * W))
        hw_px = float(np.clip((0.008 + 0.024 * near_k) * H * (0.70 + 0.55 * (((idx * 13) % 9) / 8.0)), 4.5, 0.042 * H))

        u_tone = ((idx * 29) % 19) / 18.0
        local_c = snap_g[iy_c, ix_c]
        bi = int(idx)
        # STRICTLY flat_b + broad_drag (symmetric dry-brush gouache bristles -> ZERO sweep_b tadpoles/fish!)
        if u_tone > 0.88 and near_k > 0.22:
            # Iconic static_03 airy sunlit cream-white dry-brush speed gleam flashing through foreground grass!
            col_b = c_glint
            b_tex = broad_b[bi % len(broad_b)]
            v_tex = broad_v[bi % len(broad_v)] if broad_v is not None else None
            hw_px *= 0.46
            span_px *= 1.18
            alp = float((0.36 + 0.32 * near_k) * z_fade)
        elif u_tone > 0.56:
            # Vibrant sunlit golden-chartreuse sweeping gouache crest!
            col_b = np.clip(local_c * 0.44 + c_lit * 0.56, 0.08, 0.94).astype(np.float32)
            b_tex = broad_b[bi % len(broad_b)] if (bi % 2 == 0) else flat_b[bi % len(flat_b)]
            v_tex = (broad_v[bi % len(broad_v)] if broad_v is not None else None) if (bi % 2 == 0) else (flat_v[bi % len(flat_v)] if flat_v is not None else None)
            alp = float((0.40 + 0.34 * near_k) * z_fade)
        elif u_tone < 0.28:
            # Expressive olive-green wind-trough ribbon (bold gouache depth, never harsh dark bricks!)
            col_b = np.clip(local_c * 0.52 + c_shd * 0.48, 0.07, 0.90).astype(np.float32)
            b_tex = flat_b[bi % len(flat_b)] if (bi % 3 != 0) else broad_b[bi % len(broad_b)]
            v_tex = (flat_v[bi % len(flat_v)] if flat_v is not None else None) if (bi % 3 != 0) else (broad_v[bi % len(broad_v)] if broad_v is not None else None)
            alp = float((0.36 + 0.28 * near_k) * z_fade)
        else:
            # Broad abstracted wet-on-wet mid-meadow gouache plane merging colors along flight current!
            col_b = np.clip(local_c * (0.88 + 0.24 * u_tone), 0.08, 0.93).astype(np.float32)
            b_tex = flat_b[bi % len(flat_b)] if (bi % 2 == 0) else broad_b[bi % len(broad_b)]
            v_tex = (flat_v[bi % len(flat_v)] if flat_v is not None else None) if (bi % 2 == 0) else (broad_v[bi % len(broad_v)] if broad_v is not None else None)
            alp = float((0.36 + 0.24 * near_k) * z_fade)

        # Expressive curved hand-brushed kinetic arc (subtle bow following the swoop!)
        sag = (0.048 * span_px * (1.0 if ((idx % 3) != 0) else -0.65)) * (0.55 + 0.65 * near_k)
        draw_curved_stroke(
            canvas,
            xv - 0.46 * span_px * ux_d, yv - 0.46 * span_px * uy_d,
            xv + 0.54 * span_px * ux_d, yv + 0.54 * span_px * uy_d,
            sag, hw_px, b_tex, col_b, None, alp,
            val_mod_tex=v_tex, val_strength=0.085,
        )

    # 4) FULL-MEADOW ZERO-STROBE 0%-TRAIL LOOSE PAINTERLY WILDFLOWERS (花不画拖尾!)
    # Airy, uncluttered clusters across full width & depth (d=2.6..11.5m -> ZERO tiny distant salt-dots, 12-35f smooth glide!)
    n_flw = 270
    n_patch = 78
    p_su = np.linspace(-0.14, 1.24, n_patch) + rng.uniform(-0.008, 0.008, size=n_patch)
    p_da = np.exp(rng.uniform(math.log(2.60), math.log(11.2), size=n_patch))
    p_idx = np.arange(n_flw) % n_patch
    s_u_f = p_su[p_idx] + rng.normal(0.0, 0.013, size=n_flw)
    d_a_f = np.clip(p_da[p_idx] + rng.normal(0.0, 0.45, size=n_flw), 2.40, 12.2)
    wx_f = -46.0 + 36.0 * s_u_f + fwd_xy[0] * d_a_f + rng.uniform(-0.26, 0.26, size=n_flw)
    wy_f = -12.8 + 7.2 * s_u_f + fwd_xy[1] * d_a_f + rng.uniform(-0.16, 0.16, size=n_flw)
    gz_f = tm.terrain_height(wx_f, wy_f) + rng.uniform(0.09, 0.24, size=n_flw)
    fp_a = np.stack([wx_f, wy_f, gz_f], axis=1)
    fx, fy, fz_cam, _ = project_points(fp_a, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
    f_sz = rng.uniform(0.056, 0.094, size=n_flw)
    f_rot = rng.uniform(0.0, 2.0 * math.pi, size=n_flw)

    f_vis = np.where(
        (fz_cam >= 1.90) & (fz_cam <= 13.5)
        & (fx >= -0.04 * W) & (fx <= 1.04 * W)
        & (fy >= 0.42 * H) & (fy <= 0.96 * H)
    )[0]

    flw_w = pal.FLOWER_WHITE.astype(np.float32)
    flw_c = pal.FLOWER_CORE.astype(np.float32)
    for idx in f_vis[np.argsort(-fz_cam[f_vis])]:
        x_v, y_v, z_v = float(fx[idx]), float(fy[idx]), float(fz_cam[idx])
        ix_f = int(np.clip(round(x_v), 0, W - 1))
        iy_f = int(np.clip(round(y_v), 0, H - 1))
        if obj_id is not None and obj_id[iy_f, ix_f] != 1:
            continue
        f_fade = float(np.clip((z_v - 1.90) / 0.65, 0.0, 1.0) * np.clip((13.5 - z_v) / 2.2, 0.0, 1.0))
        if f_fade < 0.05:
            continue
        rad_f = float(np.clip(float(f_sz[idx]) * f_px / max(z_v, 1.90), 5.0, 18.0))
        bi = int(idx) % len(flw_p)
        rot_f = float(f_rot[idx])
        flw_sh = pal.grass_color_for_sky(pal.GRASS_DARK * 0.72 + pal.MOON_BLUE * 0.20, sky).astype(np.float32)
        draw_painterly_wildflower(
            canvas, x_v, y_v, rad_f * 1.10, rad_f * 0.78, rot_f,
            brushes, bi, flw_w, flw_c, alpha_scale=0.88 * f_fade, col_shadow=flw_sh,
        )



def compute_underpaint_ground_strokes(H, W, base_rgb, depth, obj_id, cam_pos, cam_R, focal_mm, sensor_w_mm,
                                      sky, frame_idx, info, params, brushes, prev_cam=None):
    pass


def _compute_world_stroke_endpoints(anchors, frame_idx, wind_state, cloud_shift_rad=0.0, down_amt=0.0, shot="F1"):
    """Compute 3D world-space (p_root, p_tip) for every anchor at a given frame & wind state."""
    pos = anchors["pos"].astype(np.float64)
    typ = anchors["type"]
    h = anchors["height"].astype(np.float64)
    bend = anchors["bend"].astype(np.float64)
    dxy = anchors["dir_xy"].astype(np.float64)
    aux = anchors["aux"].astype(np.float64)
    N = len(typ)

    p_root = pos.copy()
    p_tip = pos.copy()
    bright_wave = np.zeros(N, dtype=np.float32)

    # 1. Meadow grass & hierarchical ground blocks (type=0)
    lod_arr = anchors["lod"]
    w_lag = anchors["wind_lag"].astype(np.float64) if "wind_lag" in anchors else np.zeros(N, dtype=np.float64)
    w_stiff = anchors["wind_stiff"].astype(np.float64) if "wind_stiff" in anchors else np.ones(N, dtype=np.float64)

    # 1a) Large ground gouache blocks (lod=3 near-large, lod=4 macro-large) & mid-ring boundary strokes (lod=1, aux>0.5):
    m0_broad = (typ == 0) & ((lod_arr >= 3) | ((lod_arr == 1) & (aux > 0.5)))
    if np.any(m0_broad):
        xs, ys = pos[m0_broad, 0], pos[m0_broad, 1]
        hh = h[m0_broad]
        dx_b, dy_b = dxy[m0_broad, 0].copy(), dxy[m0_broad, 1].copy()
        _, _, bw, _ = tm.grass_wave_at(xs, ys, frame_idx, wind_state)
        is_l3 = (lod_arr[m0_broad] == 3)
        if np.any(is_l3):
            if wind_state in ("gale", "aftermath"):
                # Item 1: Grass strokes ALWAYS flow predominantly East (+X, world wind)!
                # In aftermath (F4), concentric bright/dark ripple waves show in color (bw) while brushstrokes stay Eastward (ZERO vortex swirl!)
                r3 = np.sqrt(xs[is_l3] ** 2 + ys[is_l3] ** 2)
                w_keep = tm.smoothstep(22.0, 42.0, r3) if wind_state == "gale" else np.zeros_like(r3)
                wx_l3 = (1.0 - w_keep) * 1.0 + w_keep * dx_b[is_l3]
                wy_l3 = (1.0 - w_keep) * (0.12 * np.sin(xs[is_l3] * 0.14 + ys[is_l3] * 0.11)) + w_keep * dy_b[is_l3]
                wn = np.sqrt(wx_l3 * wx_l3 + wy_l3 * wy_l3 + 1e-6)
                dx_b[is_l3] = wx_l3 / wn
                dy_b[is_l3] = wy_l3 / wn
        x_a = xs - 0.5 * hh * dx_b
        y_a = ys - 0.5 * hh * dy_b
        x_b = xs + 0.5 * hh * dx_b
        y_b = ys + 0.5 * hh * dy_b
        z_lift = np.where(lod_arr[m0_broad] == 4, 0.35, 0.24)
        p_root[m0_broad, 0] = x_a
        p_root[m0_broad, 1] = y_a
        p_root[m0_broad, 2] = tm.terrain_height(x_a, y_a) + z_lift
        p_tip[m0_broad, 0] = x_b
        p_tip[m0_broad, 1] = y_b
        p_tip[m0_broad, 2] = tm.terrain_height(x_b, y_b) + z_lift
        bright_wave[m0_broad] = bw.astype(np.float32)

    # 1b) Upright fine & near-medium grass tufts (lod=0, or lod=1 with aux<=0.5)
    m0 = (typ == 0) & (~m0_broad)
    if np.any(m0):
        xs, ys, zs = pos[m0, 0], pos[m0, 1], pos[m0, 2]
        hh = h[m0].copy()
        aux_m0 = aux[m0]
        # Gate tall edge-framing rings strictly to their intended upward shots so stray blades never cross F6/F4!
        is_sky_ring = (aux_m0 > 2.25) & (aux_m0 < 2.75)   # aux=2.5 (F2/F5)
        is_f6_fringe = (aux_m0 > 2.75)                    # aux=3.0 (F6 bottom edge at 60 deg)
        if shot not in ("F2", "F5"):
            hh = np.where(is_sky_ring, np.minimum(hh, 0.46), hh)
        if shot != "F6":
            hh = np.where(is_f6_fringe, np.minimum(hh, 0.46), hh)
        else:
            # Keep F6 bottom-edge grass fringe cleanly along bottom 12-20% at 60 deg tilt (Rev02 Item 8) without poking into mid-sky!
            hh = np.where(is_f6_fringe, np.minimum(hh, 0.94), hh)

        bb = bend[m0]
        is_med = (lod_arr[m0] == 1)
        be, bn, bw, up_sc = tm.grass_wave_at(xs, ys, frame_idx, wind_state, lag_sec=w_lag[m0], stiff=w_stiff[m0])

        fan_x = dxy[m0, 0] * 0.20 * hh
        fan_y = dxy[m0, 1] * 0.20 * hh

        if wind_state == "gale":
            eff_h = np.where(is_med, np.minimum(hh, 0.58), hh)
            lean_x = np.maximum(0.28 * eff_h, (0.48 + 0.30 * bb + 0.68 * be) * eff_h) + fan_x
            lean_y = (bn * 1.15) * eff_h + fan_y
            horiz = np.sqrt(lean_x * lean_x + lean_y * lean_y)
            dz = np.sqrt(np.maximum(0.08 * eff_h * eff_h, (eff_h * 1.05) ** 2 - 0.52 * horiz * horiz))
        elif wind_state == "aftermath":
            eff_h = np.minimum(hh, 0.48)
            lean_x = (0.32 + 0.40 * be + 0.10 * bb) * eff_h + fan_x * 0.55
            lean_y = (0.28 * bn + 0.05 * np.sin(xs * 1.1 + ys * 0.9)) * eff_h + fan_y * 0.55
            dz = eff_h * (0.65 * (1.0 - 0.58 * down_amt) + 0.14)
        else:
            eff_h = np.where(is_med, np.minimum(hh, 0.56), hh)
            lean_x = (be * (0.85 + 0.45 * bb)) * eff_h + fan_x
            lean_y = bn * eff_h + fan_y
            if shot == "F6":
                lean_x = np.where(is_f6_fringe, 0.0, lean_x)
                lean_y = np.where(is_f6_fringe, 0.0, lean_y)
            dz = np.sqrt(np.maximum(0.25 * eff_h * eff_h, (eff_h * up_sc) ** 2 - 0.45 * (lean_x ** 2 + lean_y ** 2)))

        p_tip[m0, 0] = xs + lean_x
        p_tip[m0, 1] = ys + lean_y
        p_tip[m0, 2] = zs + dz
        bright_wave[m0] = bw.astype(np.float32)

    # 2. Hollow grass (type=1): pressed flat outward from hollow center!
    # Center bed (aux < -0.5) draws across root so dead center has ZERO donut hole!
    # Pressed flat grass is unaffected by wind; rim grass (aux > 0.5) trembles gently in wind (Section 7.8.2)!
    m1 = (typ == 1)
    if np.any(m1):
        xs, ys, zs = pos[m1, 0], pos[m1, 1], pos[m1, 2]
        hh = h[m1]
        ox, oy = dxy[m1, 0], dxy[m1, 1]
        is_center = aux[m1] < -0.5
        is_rim = aux[m1] > 0.5
        be, _, bw, _ = tm.grass_wave_at(xs, ys, frame_idx, wind_state, lag_sec=w_lag[m1], stiff=w_stiff[m1])
        # Center-bed strokes span [-0.35*h .. +0.65*h] around root so r=0 is 100% solid & natural!
        p_root[m1, 0] = np.where(is_center, xs - ox * hh * 0.35, xs)
        p_root[m1, 1] = np.where(is_center, ys - oy * hh * 0.35, ys)
        p_root[m1, 2] = zs + 0.02
        rim_trem = np.where(is_rim, be * 0.14, 0.0)
        p_tip[m1, 0] = xs + ox * hh * np.where(is_rim, 0.68, np.where(is_center, 0.65, 0.85)) + rim_trem
        p_tip[m1, 1] = ys + oy * hh * np.where(is_rim, 0.68, np.where(is_center, 0.65, 0.85))
        p_tip[m1, 2] = zs + hh * np.where(is_rim, 0.38, 0.05)
        bright_wave[m1] = (bw * 0.18).astype(np.float32)

    # 3. Far ground (type=2): broad horizontal sweeping strokes synced with exact same Section 7.8 wind map!
    m2 = (typ == 2)
    if np.any(m2):
        hh = h[m2]
        dx_f = dxy[m2, 0]
        dy_f = dxy[m2, 1]
        zero_d = (dx_f * dx_f + dy_f * dy_f) < 1e-4
        dx_f = np.where(zero_d, 1.0, dx_f)
        dy_f = np.where(zero_d, 0.0, dy_f)
        x_a = pos[m2, 0] - 0.5 * hh * dx_f
        y_a = pos[m2, 1] - 0.5 * hh * dy_f
        x_b = pos[m2, 0] + 0.5 * hh * dx_f
        y_b = pos[m2, 1] + 0.5 * hh * dy_f
        p_root[m2, 0] = x_a
        p_root[m2, 1] = y_a
        p_root[m2, 2] = tm.terrain_height(x_a, y_a) + 0.45
        p_tip[m2, 0] = x_b
        p_tip[m2, 1] = y_b
        p_tip[m2, 2] = tm.terrain_height(x_b, y_b) + 0.45
        _, _, bw_f, _ = tm.grass_wave_at(pos[m2, 0], pos[m2, 1], frame_idx, wind_state)
        bright_wave[m2] = bw_f.astype(np.float32)

    # 4. Wildflowers (type=3): sway gently with grass wind!
    m3 = (typ == 3)
    if np.any(m3):
        be, bn, _, _ = tm.grass_wave_at(pos[m3, 0], pos[m3, 1], frame_idx, wind_state, lag_sec=w_lag[m3], stiff=w_stiff[m3])
        p_root[m3, 0] = pos[m3, 0] + be * 0.36
        p_root[m3, 1] = pos[m3, 1] + bn * 0.36
        p_tip[m3] = p_root[m3] + np.array([0.0, 0.0, 0.05])

    # 5. Lone tree trunk (type=4): vertical brush strokes
    m4 = (typ == 4)
    if np.any(m4):
        p_root[m4, 2] = pos[m4, 2] - 0.5 * h[m4]
        p_tip[m4, 2] = pos[m4, 2] + 0.5 * h[m4]

    # 6. Lone tree canopy (type=5): horizontal-tilted painterly clusters
    m5 = (typ == 5)
    if np.any(m5):
        ang = anchors["rand_angle"][m5] * 0.6
        p_root[m5, 0] = pos[m5, 0] - 0.5 * h[m5] * np.cos(ang)
        p_tip[m5, 0] = pos[m5, 0] + 0.5 * h[m5] * np.cos(ang)
        p_root[m5, 2] = pos[m5, 2] - 0.35 * h[m5] * np.sin(ang)
        p_tip[m5, 2] = pos[m5, 2] + 0.35 * h[m5] * np.sin(ang)

    # 7. Sky dome (type=6) & Clouds (type=7) & Sea Line (type=8):
    # Section 7.3 Zenith Rule: Below ~45 deg align horizontally along azimuth; smoothly transition 45->70 deg;
    # ABOVE 70 deg align STRICTLY along world wind direction (+X West->East via Gram-Schmidt on sky sphere)!
    # Completely eliminates the zenith vortex singularity in F2 (+78 deg), F5 (+68-74 deg), and Turnaround 17!
    for m_sky, is_cloud, is_sea in ((typ == 6, False, False), (typ == 7, True, False), (typ == 8, False, True)):
        if not np.any(m_sky):
            continue
        rad_s = np.linalg.norm(pos[m_sky], axis=1)
        if is_cloud and abs(cloud_shift_rad) > 1e-6:
            if shot == "F5":
                # Item 2c: Planar pure World East (+X) drift with smooth wrap in [-1.05..+1.05]*R
                # so upward North-facing F5 camera sees 100% HORIZONTAL West->East cloud flow (|dy|/|dx| < 0.05)!
                u_x = (pos[m_sky, 0] / (rad_s + 1e-6)) + cloud_shift_rad
                u_x = ((u_x + 1.05) % 2.10) - 1.05
                cx = u_x * rad_s
                cy = pos[m_sky, 1]
                cz = pos[m_sky, 2]
                p_mid = np.column_stack([cx, cy, cz])
            else:
                cx = pos[m_sky, 0] + cloud_shift_rad * rad_s
                cy = pos[m_sky, 1]
                cz = pos[m_sky, 2]
                inv_n = rad_s / np.sqrt(cx * cx + cy * cy + cz * cz + 1e-6)
                p_mid = np.column_stack([cx * inv_n, cy * inv_n, cz * inv_n])
        else:
            p_mid = pos[m_sky]

        nx_s = p_mid[:, 0] / (rad_s + 1e-6)
        ny_s = p_mid[:, 1] / (rad_s + 1e-6)
        nz_s = p_mid[:, 2] / (rad_s + 1e-6)
        az = np.arctan2(ny_s, nx_s)
        el_deg = np.degrees(np.arcsin(np.clip(nz_s, -1.0, 1.0)))

        # Horizontal azimuth tangent
        taz_x, taz_y, taz_z = -np.sin(az), np.cos(az), np.zeros_like(az)

        if is_sea:
            tx, ty, tz = taz_x, taz_y, taz_z
            tilt = np.zeros_like(az)
        else:
            # World wind (+1, 0, 0) projected onto sphere tangent plane: W - (W·N)N
            tw_x = 1.0 - nx_s * nx_s
            tw_y = -nx_s * ny_s
            tw_z = -nx_s * nz_s
            tw_n = np.sqrt(tw_x * tw_x + tw_y * tw_y + tw_z * tw_z + 1e-8)
            tw_x /= tw_n; tw_y /= tw_n; tw_z /= tw_n

            # Smooth transition 45° -> 70° elevation -> 100% West->East wind above 70°!
            # For drifting clouds (is_cloud), use the cluster's birth elevation so fast F5 timelapse shift
            # NEVER flips high-cloud strokes perpendicular to their cluster spine!
            el_for_zen = np.degrees(anchors["dir_xy"][m_sky, 1]) if is_cloud else el_deg
            w_zen = tm.smoothstep(45.0, 70.0, el_for_zen)
            # Align azimuth tangent sign with wind tangent during blend so vectors never cancel
            dot_tw = taz_x * tw_x + taz_y * tw_y
            sgn = np.where(dot_tw < 0.0, -1.0, 1.0)
            tx = (1.0 - w_zen) * (taz_x * sgn) + w_zen * tw_x
            ty = (1.0 - w_zen) * (taz_y * sgn) + w_zen * tw_y
            tz = (1.0 - w_zen) * taz_z + w_zen * tw_z
            tn = np.sqrt(tx * tx + ty * ty + tz * tz + 1e-8)
            tx /= tn; ty /= tn; tz /= tn
            tilt = anchors["rand_angle"][m_sky] * 0.12

        # Slight tangent-plane artistic tilt (orthogonal to N and T)
        bx_s = ny_s * tz - nz_s * ty
        by_s = nz_s * tx - nx_s * tz
        bz_s = nx_s * ty - ny_s * tx
        ct, st = np.cos(tilt), np.sin(tilt)
        half_l = 0.5 * h[m_sky]
        dx_s = (tx * ct + bx_s * st) * half_l
        dy_s = (ty * ct + by_s * st) * half_l
        dz_s = (tz * ct + bz_s * st) * half_l

        p_root[m_sky, 0] = p_mid[:, 0] - dx_s
        p_root[m_sky, 1] = p_mid[:, 1] - dy_s
        p_root[m_sky, 2] = p_mid[:, 2] - dz_s
        p_tip[m_sky, 0] = p_mid[:, 0] + dx_s
        p_tip[m_sky, 1] = p_mid[:, 1] + dy_s
        p_tip[m_sky, 2] = p_mid[:, 2] + dz_s

    return p_root, p_tip, bright_wave


def _paint_backlit_cloud_plume_procedural(
    sky_canvas: np.ndarray,
    W: int,
    H: int,
    brushes: dict,
    b_state: int = 0,
    seed: int = 11048,
) -> None:
    """Round 11: Paint a sculpted volumetric diagonal-vertical cumulus cloud plume for `05-04b`.

    Replaces flat near-white zenith cloud streaks with 4 volumetric impasto gouache tiers:
      1) Cool slate-periwinkle & muted periwinkle-indigo volumetric billow shadows on the right/lower belly
      2) Soft pearlescent periwinkle-cream halftone body
      3) Warm-cream & pale-ochre sunlit cumulus crowns along the sunward upper-left edge
      4) Sweeping upward hog-bristle / palette-knife impasto strokes along the plume's diagonal ascent.
    Strictly palette-safe (zero pure white/black, zero pink/magenta or cyan/teal) and deterministic on-2s.
    """
    s = float(H) / 720.0
    rng = np.random.default_rng((int(seed) + int(b_state) * 31) & 0xFFFFFFFF)
    flat_b = brushes.get("flat", brushes.get("cloud"))
    flat_v = brushes.get("flat_val", brushes.get("cloud_val"))
    sweep_b = brushes.get("sweep", flat_b)
    sweep_v = brushes.get("sweep_val", flat_v)

    # Round 2 (Sakuga R2): Bold, blocky warm-cream gouache cumulus mass with subtle flat periwinkle shadow planes
    c_slate = np.array([0.468, 0.532, 0.722], dtype=np.float32)
    c_peri = np.array([0.592, 0.654, 0.812], dtype=np.float32)
    c_half = np.array([0.798, 0.822, 0.884], dtype=np.float32)
    c_cream = np.array([0.940, 0.916, 0.836], dtype=np.float32)
    c_ochre = np.array([0.928, 0.884, 0.742], dtype=np.float32)
    c_rim = np.array([0.958, 0.926, 0.784], dtype=np.float32)

    # Round 51: Mirror deeper sweeping cerulean-azure dry-brush sky strokes behind the diagonal cumulus plume
    c_sky_cer_dp = np.array([0.238, 0.452, 0.798], dtype=np.float32)
    c_sky_cer_md = np.array([0.332, 0.556, 0.862], dtype=np.float32)
    for si_sky in range(12):
        su0 = float(rng.uniform(-0.08, 0.72)) * float(W)
        sv0 = float(rng.uniform(0.06, 0.82)) * float(H)
        slen = float(rng.uniform(0.28, 0.52)) * float(W)
        sang = math.radians(-18.0 + float(rng.uniform(-14.0, 14.0)))
        bi_sk = si_sky % len(flat_b)
        draw_curved_stroke(
            sky_canvas,
            su0, sv0,
            su0 + slen * math.cos(sang), sv0 + slen * math.sin(sang),
            float(rng.uniform(-0.03, 0.03)) * float(W),
            float(rng.uniform(0.030, 0.056)) * float(H),
            flat_b[bi_sk], c_sky_cer_dp if (si_sky % 2 == 0) else c_sky_cer_md, None, 0.28,
            val_mod_tex=(flat_v[bi_sk] if flat_v is not None else None),
            val_strength=0.042, capillary_rim=0.0,
        )

    # Round 48 + 49 + 50 + 66: Chunky faceted broad-brush diagonal upper-left cumulus bank descending from upper-left
    # (0.10*W, 0.06*H) toward the reaching fingertips (0.45*W, 0.56*H) — #FDF8EA sunlit crowns + #8FA4C8 cool
    # periwinkle-slate undersides, plus 3 delicate wispy trailing puffs!
    c_peri_soft = np.array([0.561, 0.643, 0.784], dtype=np.float32)  # #8FA4C8 cool periwinkle-slate underside
    c_peri_hi = np.array([0.652, 0.728, 0.852], dtype=np.float32)    # #A6BAD9 periwinkle-slate facet transition
    c_cream = np.array([0.960, 0.948, 0.892], dtype=np.float32)      # #FDF8EA sunlit warm-cream crown (palette-safe)
    x_bot, y_bot = 0.45 * float(W), 0.56 * float(H)
    x_top, y_top = 0.10 * float(W), 0.06 * float(H)
    dx_sp, dy_sp = x_top - x_bot, y_top - y_bot
    L_sp = max(math.hypot(dx_sp, dy_sp), 1.0)
    ux_sp, uy_sp = dx_sp / L_sp, dy_sp / L_sp
    # Perpendicular pointing toward anti-sun RIGHT/LOWER side (+x)
    nx_sp, ny_sp = -uy_sp, ux_sp
    if nx_sp < 0.0:
        nx_sp, ny_sp = -nx_sp, -ny_sp

    n_lobes = 18
    for li in range(n_lobes):
        u = float(li) / float(max(n_lobes - 1, 1))
        # Round 50: Full billowing diagonal cumulus bank with closed upper-left underside arch
        tail_taper = float(np.clip(u / 0.24, 0.30, 1.0))
        ul_taper = float(np.clip((1.28 - u) / 0.48, 0.70, 1.0)) if u > 0.76 else 1.0
        env_w = (1.02 + 0.58 * math.sin(math.pi * (0.14 + 0.78 * u))) * (0.084 * float(W)) * tail_taper * ul_taper
        wob = float(rng.uniform(-0.10, 0.10)) * env_w
        cx = x_bot + u * dx_sp + wob * nx_sp
        cy = y_bot + u * dy_sp + wob * ny_sp
        seg_l = (0.135 + 0.035 * math.sin(u * math.pi)) * L_sp * (0.65 + 0.35 * ul_taper)
        sag = float(rng.uniform(-0.05, 0.05)) * seg_l
        bi = li % len(flat_b)
        b_tex = flat_b[bi]
        v_tex = flat_v[bi] if flat_v is not None else None
        tail_alp = float(np.clip((0.30 + 0.70 * tail_taper) * (0.62 + 0.38 * ul_taper), 0.30, 1.0))

        # 1) Soft cool periwinkle-slate underside shadow plane (#A8BEDC-#BCCCE2) closing the upper-left belly
        sh_x = cx + nx_sp * (0.34 * env_w)
        sh_y = cy + ny_sp * (0.34 * env_w) + 3.0 * s
        c_sh = c_peri_soft if (li % 3 != 0) else c_peri_hi
        draw_curved_stroke(
            sky_canvas,
            sh_x - 0.50 * seg_l * ux_sp, sh_y - 0.50 * seg_l * uy_sp,
            sh_x + 0.50 * seg_l * ux_sp, sh_y + 0.50 * seg_l * uy_sp,
            sag, env_w * 0.92, b_tex, c_sh, None, 0.84 * tail_alp,
            val_mod_tex=v_tex, val_strength=0.028, capillary_rim=0.0,
        )

        # 2) Bold cohesive warm-cream gouache mid-body plane
        draw_curved_stroke(
            sky_canvas,
            cx - 0.50 * seg_l * ux_sp, cy - 0.50 * seg_l * uy_sp,
            cx + 0.50 * seg_l * ux_sp, cy + 0.50 * seg_l * uy_sp,
            sag * 0.4, env_w * 0.96, b_tex, c_cream if (li % 3 != 2) else c_half, None, 0.90 * tail_alp,
            val_mod_tex=v_tex, val_strength=0.026, capillary_rim=0.0,
        )

        # 3) Rounded-blocky warm-cream sunlit cumulus crown block along sunward upper-left edge
        cr_x = cx - nx_sp * (0.24 * env_w)
        cr_y = cy - ny_sp * (0.24 * env_w) - 2.0 * s
        c_cr = c_ochre if (li % 2 == 1) else c_cream
        draw_curved_stroke(
            sky_canvas,
            cr_x - 0.46 * seg_l * ux_sp, cr_y - 0.46 * seg_l * uy_sp,
            cr_x + 0.46 * seg_l * ux_sp, cr_y + 0.46 * seg_l * uy_sp,
            -sag * 0.35, env_w * 0.78, b_tex, c_cr, None, 0.92 * tail_alp,
            val_mod_tex=v_tex, val_strength=0.028, capillary_rim=0.0,
        )

        # 4) Rounded sunlit cream-gold rim catchlight plane (no upward-spiking wisps at top tip!)
        if li % 2 == 0 or u > 0.42:
            rm_x = cx - nx_sp * (0.38 * env_w)
            rm_y = cy - ny_sp * (0.38 * env_w) - 2.5 * s
            draw_curved_stroke(
                sky_canvas,
                rm_x - 0.38 * seg_l * ux_sp, rm_y - 0.38 * seg_l * uy_sp,
                rm_x + 0.40 * seg_l * ux_sp, rm_y + 0.40 * seg_l * uy_sp,
                sag * 0.25, max(6.5 * s, env_w * 0.46),
                b_tex, c_rim, None, 0.86,
                val_mod_tex=v_tex,
                val_strength=0.028, capillary_rim=0.0,
            )

    # Round 47: Organic asymmetrical billowing upper-right cumulus cluster matching REF 1797447375823.jpg
    # (1 primary irregular multi-lobed sunlit warm-cream puff + 2 smaller varied companion wisps, zero parallel bars!)
    ur_cluster_specs = [
        # (u0, v0, u1, v1, sag_f, hw_f, c_col, alpha)
        (0.79, 0.19, 0.96, 0.17,  0.035, 0.032, c_peri,  0.58),  # Primary soft periwinkle-slate cloud base
        (0.77, 0.16, 0.95, 0.12, -0.045, 0.036, c_cream, 0.84),  # Primary billowing warm-cream cumulus dome
        (0.82, 0.12, 0.93, 0.10, -0.030, 0.026, c_rim,   0.78),  # Sunlit asymmetrical upper-crown puff
        (0.70, 0.09, 0.77, 0.07,  0.018, 0.012, c_rim,   0.56),  # Detached airy upper-left feathered wisp
        (0.86, 0.26, 0.96, 0.25, -0.012, 0.010, c_half,  0.48),  # Small trailing lower-right companion tuft
    ]
    for si_u, (u0_s, v0_s, u1_s, v1_s, sag_f, hw_f, c_us, alp_us) in enumerate(ur_cluster_specs):
        bi_u = si_u % len(flat_b)
        draw_curved_stroke(
            sky_canvas,
            u0_s * float(W), v0_s * float(H),
            u1_s * float(W), v1_s * float(H),
            sag_f * float(W), hw_f * float(W),
            flat_b[bi_u], c_us, None, alp_us,
            val_mod_tex=(flat_v[bi_u] if flat_v is not None else None),
            val_strength=0.028, capillary_rim=0.0,
        )


def _paint_macro_white_petal_procedural(
    canvas: np.ndarray,
    fx: float,
    fy: float,
    L_mp: float,
    W_mp: float,
    th_m: float,
    brushes: dict,
    s: float,
    b_state: int = 0,
) -> None:
    """Round 9: Authentic hand-painted gouache macro white wildflower petal on `05-05b`.

    Features:
      - Curved, radiating warm-cream / pale-ochre / cool-periwinkle-indigo botanical petal veins
        following the petal's natural organic arc from base to tip.
      - Translucent gouache thickness gradients (warm pale-ochre base & raised mid-rib, pearlescent
        ivory body, cool periwinkle upper concave cup, subtle cool moonlit-indigo underside shading).
      - Soft tooth-modulated dry-brush edge feathering integrating the petal silhouette organically
        with the midnight ultramarine sky (strictly palette-safe, deterministic, on-2s locked).
    """
    H, W, _ = canvas.shape
    flat_brushes = brushes["flat"]
    sweep_brushes = brushes["sweep"]
    flat_vals = brushes.get("flat_val", None)
    sweep_vals = brushes.get("sweep_val", None)

    ca_m, sa_m = math.cos(th_m), math.sin(th_m)
    pbox = int(math.ceil(L_mp * 1.45)) + int(round(12 * s))
    px0 = max(0, int(math.floor(fx)) - pbox)
    px1 = min(W, int(math.ceil(fx)) + pbox)
    py0 = max(0, int(math.floor(fy)) - pbox)
    py1 = min(H, int(math.ceil(fy)) + pbox)
    if px1 <= px0 or py1 <= py0:
        return

    pyy, pxx = np.mgrid[py0:py1, px0:px1].astype(np.float32)
    dxp = pxx - fx
    dyp = pyy - fy
    # Round 56 + Round 88: More compact, deeply cupped botanical petal with gently pinched upturned left tip,
    # distinctly curled/ruffled sunlit upper-right lip (#FFF8E6), and warm-cream (#FFF6E2) vs #A6B2C4 cup ridges
    L_boat_mp = L_mp * 1.08
    u_r = (dxp * ca_m + dyp * sa_m) / L_boat_mp
    v_r = (-dxp * sa_m + dyp * ca_m) / W_mp
    v_c = v_r - (0.31 * (u_r * u_r - 0.34) + 0.05 * u_r)
    u01 = (u_r + 1.0) * 0.5
    u_s = np.clip(u01, 0.0, 1.0)
    left_pinch_p = 1.0 - 0.25 * np.exp(-(((u_s - 0.09) / 0.13) ** 2))
    ur_scallop_p = 1.0 + 0.068 * np.sin((u_s - 0.40) * 5.8) * np.clip((u_s - 0.34) / 0.32, 0.0, 1.0)
    asym = (1.0 + 0.16 * np.where(v_c >= 0, 1.0, -1.0) * (u_s ** 0.75)) * left_pinch_p * np.where(v_c < 0, ur_scallop_p, 1.0)
    hw_p = (np.maximum(u_s, 0.0) ** 0.66) * (np.maximum(1.0 - u_s, 0.0) ** 0.46) * 2.48 * asym
    paper_pt = get_paper_texture(H, W, state=b_state)[py0:py1, px0:px1]
    in_p = (u01 > 0.0) & (u01 < 1.0)
    # Soft tooth-modulated dry-brush edge feathering (dissolves crisp digital cutout edge)
    sdf_p = (np.abs(v_c) - hw_p) * W_mp + paper_pt * (2.2 * s)
    a_p = np.where(in_p, np.clip((1.15 * s - sdf_p) / (2.85 * s), 0.0, 1.0), 0.0).astype(np.float32)
    a_p *= np.clip(u01 / 0.032, 0.0, 1.0) * np.clip((1.0 - u01) / 0.036, 0.0, 1.0)

    # Round 48 + Round 53 + Round 88: Warm-lit botanical petal (#FFF8E6 curled upper-right lip, #FFF6E2 crests)
    # vs cool dove-periwinkle inner cup shadows (#A6B2C4) matching REF 1797447251436.jpg
    p_lit   = np.array([0.962, 0.946, 0.858], dtype=np.float32)  # #FFF8E6 warm sunlit curled upper-right lip
    p_ochre = np.array([0.962, 0.938, 0.840], dtype=np.float32)  # #FFF6E2 warm-cream curving longitudinal ridge crest
    p_mid   = np.array([0.934, 0.902, 0.824], dtype=np.float32)  # warm pearlescent cream-ivory halftone
    p_cup   = np.array([0.651, 0.698, 0.769], dtype=np.float32)  # #A6B2C4 cool dove-periwinkle inner cup shadow
    p_under = np.array([0.456, 0.504, 0.608], dtype=np.float32)  # deeper cool dove-periwinkle cupped underside

    # Normalized local cross-petal coordinate v_n in [-1, 1] (-1 = upper rim, +1 = lower curved underside)
    v_n = np.clip(v_c / np.maximum(hw_p, 0.12), -1.2, 1.2)
    # Round 3: Sculpted curved botanical petal modeling (warm cream crown + crisp periwinkle-lavender underside)
    crown_arch = np.exp(-(((v_n + 0.08) / 0.52) ** 2)) * (0.45 + 0.55 * np.maximum(np.sin(math.pi * u_s), 0.0) ** 0.72)
    upper_cup = np.clip((-v_n - 0.40) / 0.58, 0.0, 1.0) ** 1.35
    lower_under = np.clip((v_n - 0.36) / 0.54, 0.0, 1.0) ** 1.25 * (0.68 + 0.32 * u_s)
    bt = (np.clip(1.0 - u_s / 0.32, 0.0, 1.0) ** 1.60 * 0.30)[..., None]

    pet_buf = (p_mid * (1.0 - 0.66 * crown_arch[..., None]) + p_lit * (0.66 * crown_arch[..., None])).astype(np.float32)
    pet_buf = (pet_buf * (1.0 - bt) + p_ochre * bt).astype(np.float32)
    pet_buf = (pet_buf * (1.0 - (0.32 * upper_cup)[..., None]) + p_cup * (0.32 * upper_cup)[..., None]).astype(np.float32)
    pet_buf = (pet_buf * (1.0 - (0.58 * lower_under)[..., None]) + p_under * (0.58 * lower_under)[..., None]).astype(np.float32)

    # Round 3 + Round 57: 4 graceful sweeping curved parabolic botanical rib/vein ridges + longitudinal silk crease folds
    arch_u = np.sin(math.pi * u_s)
    rib_0 = np.exp(-(((v_n - (-0.04 + 0.10 * arch_u)) / 0.13) ** 2))
    rib_u1 = np.exp(-(((v_n - (-0.10 - 0.34 * (u_s ** 0.72) * (1.0 - 0.18 * u_s))) / 0.11) ** 2))
    rib_l1 = np.exp(-(((v_n - ( 0.06 + 0.32 * (u_s ** 0.76) * (1.0 - 0.15 * u_s))) / 0.11) ** 2))
    rib_l2 = np.exp(-(((v_n - ( 0.18 + 0.48 * (u_s ** 0.80))) / 0.12) ** 2))
    silk_fan_p = (v_n + 0.08 * np.sin(u_s * 3.8 - 0.35)) / (0.44 + 0.56 * (u_s ** 0.70))
    silk_w_p = np.sin(silk_fan_p * 9.8 + 0.80 * np.sin(u_s * 3.2 + 0.4))
    vein_p = np.clip(np.maximum(np.maximum(rib_0, 0.78 * np.maximum(rib_u1, rib_l1)), 0.72 * np.clip(silk_w_p, 0.0, 1.0)), 0.0, 1.0)
    vein_f = np.clip(np.maximum(np.maximum(rib_l2, 0.55 * rib_u1 * upper_cup), 0.68 * np.clip(-silk_w_p, 0.0, 1.0)), 0.0, 1.0)
    t_mod = np.clip(0.74 + 0.36 * paper_pt, 0.36, 1.18)
    v_env = np.clip(u_s / 0.10, 0.0, 1.0) * np.clip((1.0 - u_s) / 0.09, 0.0, 1.0)
    w_warm = np.clip(vein_p * v_env * t_mod * 0.30, 0.0, 0.32)[..., None]
    w_cool = np.clip(vein_f * v_env * t_mod * 0.26, 0.0, 0.28)[..., None]
    p_dove_p = np.array([0.632, 0.694, 0.834], dtype=np.float32)
    vein_warm = p_ochre * (0.48 - 0.20 * u_s[..., None]) + p_lit * (0.52 + 0.20 * u_s[..., None])
    pet_buf = pet_buf * (1.0 - w_warm) + vein_warm * w_warm
    pet_buf = pet_buf * (1.0 - w_cool) + (0.55 * p_dove_p + 0.45 * p_cup)[None, None, :] * w_cool

    # Overlay 11 directional dry-brush gouache vein & thickness strokes following the petal curvature!
    def _pt_local(u_loc, v_loc):
        vx_l = u_loc * L_mp
        vy_l = (v_loc + 0.34 * (u_loc * u_loc - 0.34) + 0.06 * u_loc) * W_mp
        return (fx - px0) + vx_l * ca_m - vy_l * sa_m, (fy - py0) + vx_l * sa_m + vy_l * ca_m

    for si_p, (ua, va, ub, vb, sg_m, hw_m, col_s, alp_s, use_fl_p) in enumerate([
        (-0.92,  0.14,  0.86,  0.28,  14.0, 22.0, p_lit,   0.68, True),
        (-0.86, -0.24,  0.88, -0.22,  12.0, 20.0, p_cup,   0.64, True),
        (-0.80,  0.00,  0.90,  0.04,  10.0, 15.0, p_ochre, 0.56, True),
        (-0.62,  0.34,  0.82,  0.48,  10.0, 10.0, p_lit,   0.72, False),
        (-0.58, -0.34,  0.80, -0.38,   9.0,  9.5, p_cup,   0.60, False),
        (-0.92, -0.04, -0.18,  0.06,   5.0, 14.0, p_ochre, 0.58, False),
        (-0.46,  0.10,  0.82,  0.18,   8.0,  7.5, p_ochre, 0.52, False),
        (-0.74,  0.22,  0.78,  0.42,  11.0,  8.5, p_cup,   0.50, False),
        (-0.66,  0.48,  0.76,  0.64,  10.0, 11.0, p_under, 0.58, False),
        (-0.70, -0.12,  0.84, -0.08,   9.0,  7.0, p_mid,   0.52, False),
        (-0.32, -0.44,  0.72, -0.52,   8.0,  8.0, p_under, 0.44, False),
    ]):
        sx0_p, sy0_p = _pt_local(ua, va)
        sx1_p, sy1_p = _pt_local(ub, vb)
        b_idx = (si_p + b_state) % len(flat_brushes)
        bt_p = flat_brushes[b_idx] if use_fl_p else sweep_brushes[b_idx]
        vt_p = (flat_vals[b_idx] if flat_vals is not None else None) if use_fl_p else (sweep_vals[b_idx] if sweep_vals is not None else None)
        draw_curved_stroke(pet_buf, sx0_p, sy0_p, sx1_p, sy1_p, sg_m * s, hw_m * s, bt_p, col_s, None, alp_s,
                           val_mod_tex=vt_p, val_strength=0.075)

    pet_buf = np.clip(pet_buf * (1.0 + 0.058 * paper_pt[..., None]), 0.06, 0.945)
    dst_p = canvas[py0:py1, px0:px1]
    dst_p[:] = dst_p * (1.0 - a_p[..., None]) + pet_buf * a_p[..., None]


def render_painterly_frame(cache_npz_path, anchors, brushes, params=None,
                           frame_idx=40, prev_cam=None, prev2_cam=None,
                           override_info=None, out_png=None,
                           info_24=None, m_prof_24=None, floaters_24=None,
                           target_res=None):
    """Render one complete hand-painted frame from Blender info cache + world anchors!"""
    if params is None:
        params = DEFAULT_PARAMS
    else:
        merged = dict(DEFAULT_PARAMS)
        merged.update(params)
        params = merged

    # Ensure anchors is an in-memory dict (NEVER index compressed NpzFile inside per-stroke loop -> 25x faster!)
    if anchors is not None and not isinstance(anchors, dict):
        anchors = {k: anchors[k] for k in anchors.files}

    if info_24 is not None:
        info = dict(info_24)
    else:
        info = dict(tm.get_shot_info(frame_idx)) if override_info is None else dict(override_info)

    # Handle neutral slate-grey placeholder frames (#525763 low-flash) cleanly
    if info.get("is_grey_placeholder", False):
        if target_res is not None:
            W, H = int(target_res[0]), int(target_res[1])
        else:
            cache = np.load(cache_npz_path) if cache_npz_path and os.path.exists(cache_npz_path) else None
            H, W = (cache["base_rgb"].shape[:2]) if cache is not None else (720, 1280)
        img_u8 = np.zeros((H, W, 3), dtype=np.uint8)
        img_u8[:, :, 0] = 82; img_u8[:, :, 1] = 87; img_u8[:, :, 2] = 99
        if out_png:
            os.makedirs(os.path.dirname(out_png), exist_ok=True)
            Image.fromarray(img_u8).save(out_png)
        return img_u8, {"ok": True, "placeholder": True}

    # Current sky palette
    sa, sb, sbl = info.get("sky_a", 1), info.get("sky_b", 1), info.get("sky_blend", 0.0)
    sky = pal.get_sky(sa) if sbl <= 1e-4 else pal.blend_skies(sa, sb, sbl)
    wind_state = info.get("wind_state", "gale")
    abstraction = float(info.get("abstraction", 0.0))
    cloud_speed = float(info.get("cloud_speed", 1.0))

    # Bind Track 1 tactile paint physics config for this frame (respects params["enable_tactile_paint"])
    _b_state_init = int(info.get("content_f12", frame_idx)) % 3 if params["enable_breathing"] else 0
    set_paint_physics_config(params=params, paper_state=_b_state_init)

    # ------------------------------------------------------------------
    # PURE-2D WIDE-ANGLE YUASA BG ANIMATION (05-01a, 05-01b, 05-02 strictly on 12fps twos!)
    # Needs NO Blender cache when target_res=(W, H) is passed; flows straight into Pass D finishing & audit!
    # ------------------------------------------------------------------
    if override_info is None and info.get("shot_id") in ("05-01a", "05-01b", "05-02"):
        if target_res is not None:
            W, H = int(target_res[0]), int(target_res[1])
        elif cache_npz_path and os.path.exists(cache_npz_path):
            cache = np.load(cache_npz_path)
            H, W = cache["base_rgb"].shape[:2]
        else:
            W, H = 1280, 720
        f24_curr_y = int(info.get("frame_idx_24", frame_idx * 2))
        if info.get("shot_id") in ("05-01a", "05-01b"):
            import yuasa_opening as yo
            canvas = yo.render_yuasa_opening_canvas(
                W, H, sky, brushes, info["shot_id"], f24_curr_y,
                draw_curved_stroke, draw_stamp,
            )
        else:
            import yuasa_rolling_sky as yrs
            canvas = yrs.render_rolling_sky_canvas(
                W, H, sky, brushes, f24_curr_y, draw_curved_stroke, _sample_bilinear,
            )
        b_state_y = int(info.get("content_f12", frame_idx)) % 3
        return _finish_and_save_canvas(canvas, H, W, b_state_y, params, False, int(info.get("content_f12", frame_idx)), out_png)

    cache = np.load(cache_npz_path)
    base_rgb = cache["base_rgb"].astype(np.float32) / 255.0
    depth = cache["depth"].astype(np.float32)
    obj_id = cache["obj_id"]
    cam_pos = cache["cam_pos"].astype(np.float64)
    cam_R = cache["cam_R"].astype(np.float64)
    focal_mm = float(cache["focal_mm"])
    sensor_w_mm = float(cache["sensor_width_mm"])
    H, W = base_rgb.shape[:2]
    s = float(H) / 720.0

    # Content frame stays strictly on 12fps TWOS (content_f12 = f24 // 2) even when camera moves on 1s @ 24fps!
    shot = info.get("shot", "F1")
    if info_24 is not None:
        eff_frame = info.get("freeze_ref_frame") if info.get("freeze_ref_frame") is not None else int(info.get("content_f12", frame_idx))
    else:
        eff_frame = info.get("freeze_ref_frame") if info.get("freeze_ref_frame") is not None else frame_idx
        if info.get("special_mode") == "f6_freeze":
            prev_cam = tm.get_camera_pose(322)

    if override_info is None and info.get("shot_id") == "05-03a":
        import scene_05_03a_meadow as s3a
        f24_curr_3a = int(info.get("frame_idx_24", frame_idx * 2))
        canvas = s3a.render_05_03a_canvas(
            W, H, base_rgb, obj_id, depth, sky, brushes, f24_curr_3a,
            draw_curved_stroke, draw_stamp,
        )
        # Unified serene 8fps (on 3s) cadence for breathing grass, gently drifting clouds, petal & paper grain!
        step_8fps_3a = max(0, (f24_curr_3a - 132) // 3)
        return _finish_and_save_canvas(canvas, H, W, step_8fps_3a % 3, params, False, step_8fps_3a, out_png)

    # ------------------------------------------------------------------
    # LAYER 0: CANVAS BASE & CHARACTER BLOCKOUT MASK (obj_id == 9, Item 6)
    # ------------------------------------------------------------------
    sky_bg = build_sky_background(H, W, cam_R, focal_mm, sensor_w_mm, sky)
    if override_info is None and info.get("shot_id") == "05-01a":
        # Match 05-01c / static_03 airy luminous pastel summer blue so 05-01a -> 05-01b -> 05-01c cuts seamlessly!
        sky_bg = np.clip(
            sky_bg * 0.56 + sky["mid_sky"][None, None, :] * 0.24 + sky["horizon"][None, None, :] * 0.20,
            0.04, 0.96
        ).astype(np.float32)
    is_sky_pix = ((obj_id == 0) | (obj_id == 2) | (obj_id == 3)) if (override_info is None and info.get("shot_id") in ("05-01a", "05-01b")) else (obj_id == 0)
    char_mask = (obj_id == 9)
    has_char = bool(np.any(char_mask))
    ground_base = base_rgb
    if sa == 1 and sbl < 0.5:
        is_ground_pix = (obj_id == 1)
        if np.any(is_ground_pix):
            ground_base = base_rgb.copy()
            gb = ground_base[is_ground_pix]
            # Round S3b: Pull pale Cycles yellow toward mellow olive AND softly blur raw hard Cycles shadow polygons
            # strictly inside obj_id==1 (normalized convolution -> zero sky bleed across horizon!)
            ground_base[is_ground_pix] = np.clip(
                gb * np.array([0.862, 0.878, 0.812], dtype=np.float32), 0.04, 0.94
            )
            g_m = is_ground_pix.astype(np.float32)
            w4, h4 = max(16, W // 4), max(16, H // 4)
            m_sm = np.array(
                Image.fromarray((g_m * 255.0).astype(np.uint8)).resize((w4, h4), Image.BILINEAR)
                .filter(ImageFilter.GaussianBlur(radius=9.5 * s)).resize((W, H), Image.BILINEAR),
                dtype=np.float32
            ) / 255.0
            rgb_m = np.clip(ground_base * g_m[..., None] * 255.0, 0, 255).astype(np.uint8)
            rgb_sm = np.array(
                Image.fromarray(rgb_m).resize((w4, h4), Image.BILINEAR)
                .filter(ImageFilter.GaussianBlur(radius=9.5 * s)).resize((W, H), Image.BILINEAR),
                dtype=np.float32
            ) / 255.0
            soft_g = np.clip(rgb_sm / np.maximum(m_sm[..., None], 1e-3), 0.04, 0.94)
            ground_base[is_ground_pix] = ground_base[is_ground_pix] * 0.14 + soft_g[is_ground_pix] * 0.86
    canvas = np.where(is_sky_pix[..., None], sky_bg, ground_base).astype(np.float32)

    # ------------------------------------------------------------------
    # SHOT-LEVEL UNIFIED LOW-FREQUENCY CAMERA MOTION FIELD (chorus1_revision_01_004.md Item 1 & cuts_handoff!)
    # ------------------------------------------------------------------
    if m_prof_24 is None and info_24 is not None and override_info is None:
        m_prof_24 = get_shot_motion_profile_24(int(info_24["frame_idx_24"]), W, H, params)
    if m_prof_24 is not None:
        m_prof = m_prof_24 if params["enable_motion_stretch"] else {
            "g_tx": 0.0, "g_ty": 0.0, "g_roll": 0.0, "g_zoom": 0.0, "spd_g_w": 0.0,
            "s_tx": 0.0, "s_ty": 0.0, "s_roll": 0.0, "spd_s_w": 0.0,
            "cam_spd_w": 0.0, "roll_rad": 0.0, "speed_abs": 0.0,
        }
    elif params["enable_motion_stretch"] and override_info is None:
        m_prof = get_shot_motion_profile(eff_frame, W, H, params)
    else:
        m_prof = {
            "g_tx": 0.0, "g_ty": 0.0, "g_roll": 0.0, "g_zoom": 0.0, "spd_g_w": 0.0,
            "s_tx": 0.0, "s_ty": 0.0, "s_roll": 0.0, "spd_s_w": 0.0,
            "cam_spd_w": 0.0, "roll_rad": 0.0, "speed_abs": 0.0,
        }
    spd_g_w = float(m_prof["spd_g_w"])
    spd_s_w = float(m_prof["spd_s_w"])
    cam_spd_w = float(m_prof["cam_spd_w"])
    roll_rate = float(m_prof["roll_rad"])
    eff_abstraction = max(abstraction, float(m_prof["speed_abs"]))

    # Uniform orthographic screen-projected World East (+X) used ONLY for explicit eastward brushstroke dissolves!
    wx_s = float(cam_R[0, 0])
    wy_s = -float(cam_R[0, 1])
    wn = math.hypot(wx_s, wy_s)
    wind_2d = np.array([wx_s / wn, wy_s / wn], dtype=np.float32) if wn > 0.08 else np.array([1.0, 0.0], dtype=np.float32)

    # ------------------------------------------------------------------
    # PROJECT ALL WORLD ANCHORS (Wind expressed ONLY via grass posture & bright/dark wave!)
    # ------------------------------------------------------------------
    t_sec = eff_frame / tm.FPS
    if info.get("cloud_shift_rad_override") is not None:
        cloud_shift_curr = float(info["cloud_shift_rad_override"])
    else:
        cloud_shift_curr = (t_sec * 0.0085 * cloud_speed) % 1.4 - 0.3
    down_amt = float(np.clip((float(cam_R[2, 2]) - 0.30) / 0.65, 0.0, 1.0))
    up_amt = float(np.clip((-float(cam_R[2, 2]) - 0.50) / 0.35, 0.0, 1.0))

    p_root, p_tip, bright_wave = _compute_world_stroke_endpoints(
        anchors, eff_frame, wind_state, cloud_shift_curr, down_amt=down_amt, shot=shot
    )
    p_mid = 0.5 * (p_root + p_tip)

    typ = anchors["type"]
    lod = anchors["lod"]

    sx0, sy0, z0, f_px = project_points(p_root, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
    sx1, sy1, z1, _ = project_points(p_tip, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)

    # 3D near-plane clipping for foreground upright grass whose roots sit below upward cameras
    z_near = 0.14
    clip_up = (typ == 0) & (lod == 0) & (z1 > z_near + 0.02) & (z0 <= z_near)
    if np.any(clip_up):
        t_clip = np.clip((z_near - z0[clip_up]) / np.maximum(z1[clip_up] - z0[clip_up], 1e-4), 0.0, 0.90)
        p_rc = p_root[clip_up] + t_clip[:, None] * (p_tip[clip_up] - p_root[clip_up])
        cx0, cy0, cz0, _ = project_points(p_rc, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
        tx1, ty1 = sx1[clip_up], sy1[clip_up]
        dx_c, dy_c = cx0 - tx1, np.maximum(cy0 - ty1, 18.0 * s)
        t_bot = np.clip((float(H) + 52.0 * s - ty1) / dy_c, 0.01, 4.5)
        sx0[clip_up] = tx1 + dx_c * t_bot
        sy0[clip_up] = ty1 + dy_c * t_bot
        z0[clip_up] = np.maximum(cz0, 0.22)

    sxm = 0.5 * (sx0 + sx1)
    sym = 0.5 * (sy0 + sy1)
    zm = 0.5 * (z0 + z1)

    # Frustum + near-clip culling (Section 7.5: never draw closer than 0.08m!)
    margin_px = 0.38 * W
    in_front = (z0 > 0.08) & (z1 > 0.08)
    in_view = (
        (np.maximum(sx0, sx1) >= -margin_px) & (np.minimum(sx0, sx1) <= W + margin_px) &
        (np.maximum(sy0, sy1) >= -margin_px) & (np.minimum(sy0, sy1) <= H + margin_px)
    )
    vis = in_front & in_view

    # Item 16.2 & Urgent A3: Dedicated upward-gaze shots (F2, F5a, F5d)
    use_upward_frame_grass = (
        override_info is None and
        (shot == "F2" or (shot == "F5" and info.get("special_mode") in (None, "f5_sky_tail")))
    )
    if use_upward_frame_grass:
        is_old_ring = (typ == 0) & (anchors["aux"] > 2.25) & (anchors["aux"] < 2.75)
        vis = vis & (~is_old_ring) & (~clip_up)

    # Round S9: Keep 05-05b macro petal against pure clean transparent deep-blue night sky (zero stray bottom grass spikes!)
    if override_info is None and info.get("special_mode") == "f5_petal_macro":
        vis = vis & (typ >= 6)

    # Item 2d + Round S9d: On F6 filter artificial sky-ring/clip_up rods, near-lens lod<=1 vertical bars,
    # AND bright daytime meadow ground flowers (typ==3 — Director: white ground flowers should not glow at night!)
    if override_info is None and shot == "F6":
        is_artif_f6 = (typ == 3) | ((typ == 0) & ((anchors["aux"] > 2.25) | clip_up | ((lod <= 1) & (zm < 5.5))))
        vis = vis & (~is_artif_f6)

    # Round S5d: On 05-01a/05-01b all hills, meadow currents & flowers render cleanly in _draw_opening_b_corridor_grass_and_flowers!
    if override_info is None and info.get("shot_id") in ("05-01a", "05-01b"):
        is_stray_open = clip_up | (typ <= 5)
        vis = vis & (~is_stray_open)

    # Round S7: On 05-03a suppress evenly-spaced vertical jail-bar foreground grass (replaced by graceful L/R framing tufts);
    #           on 05-03b suppress vertical rods & 60-deg crossed ladder grass (anti_09)!
    if override_info is None and info.get("shot_id") == "05-03a":
        is_jail_bar = clip_up | ((typ == 0) & (lod == 0) & (zm < 3.6))
        vis = vis & (~is_jail_bar)
    elif override_info is None and info.get("shot_id") == "05-03b":
        is_ladder_fg = clip_up | ((typ == 0) & (lod == 0) & (zm < 4.5))
        vis = vis & (~is_ladder_fg)
    elif override_info is None and info.get("shot_id") == "05-04a":
        # Round S8d (Director: zero pointy/scattered flecks on 05-04a — pure tonal depth & broad/medium brushwork!)
        is_messy_dash = (typ == 1) | ((typ == 0) & (lod == 0))
        vis = vis & (~is_messy_dash)
    elif override_info is None and info.get("shot_id") == "05-04b":
        # Round S8: Subjective upward POV matching 05-05a -> clean upward framing grass drawn behind backlit hand!
        is_old_ring_4b = ((typ == 0) & (anchors["aux"] > 2.25) & (anchors["aux"] < 2.75)) | clip_up
        vis = vis & (~is_old_ring_4b)

    # Breathing state strictly locked to 12fps twos content cycle!
    b_state = (int(info.get("content_f12", frame_idx)) // 2) % 3
    b_pos_px = (params["breath_pos_frac"] * H) if params["enable_breathing"] else 0.0
    b_ang_rad = math.radians(params["breath_angle_deg"]) if params["enable_breathing"] else 0.0

    vis_idx = np.where(vis)[0]
    occ_sx = np.where(clip_up[vis_idx], sx1[vis_idx], sxm[vis_idx])
    occ_sy = np.where(clip_up[vis_idx], sy1[vis_idx], sym[vis_idx])
    sxm_v = np.clip(np.rint(occ_sx).astype(np.int32), 0, W - 1)
    sym_v = np.clip(np.rint(occ_sy).astype(np.int32), 0, H - 1)
    z_buf = depth[sym_v, sxm_v]
    z_anc = zm[vis_idx]
    t_anc = typ[vis_idx]

    is_sky_anc = (t_anc >= 6)
    l_anc = lod[vis_idx]
    tol = np.where(t_anc == 2, 42.0 + 0.09 * z_anc,
          np.where((t_anc == 4) | (t_anc == 5), 14.0,
          np.where(l_anc == 4, 8.5 + 0.08 * z_anc,
          np.where(l_anc == 3, 3.6 + 0.055 * z_anc,
          np.where(l_anc == 2, 3.2 + 0.05 * z_anc, 0.78 + 0.038 * z_anc)))))
    if has_char:
        on_char = (obj_id[sym_v, sxm_v] == 9)
        tol = np.where(on_char, 0.03, tol)
    occ_diff = (z_buf + tol) - z_anc
    occ_vis = np.where(is_sky_anc, 1.0, np.clip(occ_diff / np.maximum(0.45, 0.025 * z_anc), 0.0, 1.0))

    keep_occ = occ_vis > 0.04
    vis_idx = vis_idx[keep_occ]
    occ_vis = occ_vis[keep_occ]

    t_vis = typ[vis_idx]
    sky_mask = (t_vis == 6)
    sea_mask = (t_vis == 8)
    cld_mask = (t_vis == 7)
    wld_mask = (t_vis <= 5)

    abs_thin = 1.0 - 0.72 * eff_abstraction
    max_tail_px = float(params.get("motion_max_tail_w_frac", 0.04)) * W  # Item 1.3: <= 4% W (~51px @ 720p!)
    max_obj_frac = float(params.get("motion_max_obj_frac", 0.33))       # Item 1.3: <= 1/3 object screen size!

    # ==================================================================
    # PASS A: SKY + SEA LINE + CLOUDS (painted on sky_bg!)
    # Item 1: Unified camera field (is_sky=True -> only rotates/drags when camera turns, Item 14.2!)
    # Item 1.3: Uses wide non-tapering broad_drag brush, short straight segments <= 4% W!
    # ==================================================================
    sky_canvas = sky_bg.copy()
    flat_brushes = brushes["flat"]
    flat_vals = brushes.get("flat_val", None)
    cloud_brushes = brushes.get("cloud", flat_brushes)
    cloud_vals = brushes.get("cloud_val", flat_vals)
    sweep_brushes = brushes["sweep"]
    sweep_vals = brushes.get("sweep_val", None)
    broad_drag = brushes.get("broad_drag", flat_brushes)
    broad_drag_vals = brushes.get("broad_drag_val", flat_vals)

    is_f2_roll = (shot == "F2" and abs(roll_rate) > 0.008 and params["enable_motion_stretch"])

    # A1. Sky dome broad gouache strokes (type=6)
    sky_ids = vis_idx[sky_mask]
    if len(sky_ids) > 0:
        sky_ids = sky_ids[(anchors["id"][sky_ids] % 5) < 2]
        order = np.argsort(-anchors["width"][sky_ids])
        sky_ids = sky_ids[order]
        for idx in sky_ids:
            if eff_abstraction > 0.18 and ((anchors["id"][idx] * 2654435761) % 100) / 100.0 > (1.0 - 0.42 * eff_abstraction):
                continue
            x0, y0 = float(sx0[idx]), float(sy0[idx])
            x1, y1 = float(sx1[idx]), float(sy1[idx])
            bx = float(anchors["breath_dx"][idx, b_state]) * b_pos_px
            by = float(anchors["breath_dy"][idx, b_state]) * b_pos_px
            x0 += bx; x1 += bx; y0 += by; y1 += by

            z_d = max(float(zm[idx]), 10.0)
            hw = 0.5 * (float(anchors["width"][idx]) * f_px / z_d) * params["sky_stroke_scale"] * (1.0 + 0.55 * eff_abstraction)
            hw = float(np.clip(hw, 0.025 * H, 0.088 * H))

            b_idx = int(anchors["brush_id"][idx]) % len(flat_brushes)
            b_tex = flat_brushes[b_idx]
            v_tex = flat_vals[b_idx] if flat_vals is not None else None
            v_str = 0.024
            orig_l = max(math.hypot(x1 - x0, y1 - y0), 1e-4)
            sag = float(anchors["bend"][idx]) * orig_l * 0.14

            # Round S4f: On upward zenith shots (05-05a/05-04b), orient sky brushstrokes radially/diagonally toward
            # upper zenith dome (matching static_04 upward-vault perspective instead of flat horizontal horizon bands!)
            if (shot == "F5" or info.get("shot_id") == "05-04b") and not is_f2_roll:
                cx_m, cy_m = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                rx_z = cx_m - 0.50 * W
                ry_z = cy_m - 0.24 * H
                rn_z = math.hypot(rx_z, ry_z) + 1e-4
                if rn_z > 0.06 * H:
                    ux_z, uy_z = rx_z / rn_z, ry_z / rn_z
                    # Blend 58% radial zenith convergence with gentle organic diagonal sweep
                    ang_s = math.atan2(uy_z, ux_z) + 0.26 * math.sin(float(anchors["id"][idx]) * 0.37)
                    ux_f, uy_f = math.cos(ang_s), math.sin(ang_s)
                    l_z = max(orig_l, 0.20 * W)
                    x0 = cx_m - 0.50 * l_z * ux_f
                    y0 = cy_m - 0.50 * l_z * uy_f
                    x1 = cx_m + 0.50 * l_z * ux_f
                    y1 = cy_m + 0.50 * l_z * uy_f
                    sag = float(anchors["bend"][idx]) * l_z * 0.08

            if is_f2_roll:
                # Item 13: Preserve F2 rotating sky along unified rotational camera field (short straight wide strokes!)
                cx_m, cy_m = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                ux, uy, loc_px = eval_camera_field_at(cx_m, cy_m, m_prof, W, H, is_sky=True)
                if loc_px > 1.5:
                    t_roll = min(max_tail_px * 1.5, loc_px * 0.72 + abstraction * max_tail_px)
                    l_use = max(orig_l, 0.12 * W)
                    x0 = cx_m - 0.35 * l_use * ux
                    y0 = cy_m - 0.35 * l_use * uy
                    x1 = cx_m + (0.65 * l_use + t_roll) * ux
                    y1 = cy_m + (0.65 * l_use + t_roll) * uy
                    sag = 0.0
                    if abs(roll_rate) > 0.06 or abstraction > 0.40:
                        b_tex = broad_drag[b_idx]; v_tex = None
            elif (params["enable_motion_stretch"] and spd_s_w > params["motion_thresh_low"]) or abstraction > 0.10:
                # Item 14.2: Sky smears ONLY when camera rotates/tilts (spd_s_w > thresh) or during explicit shot dissolves (abstraction > 0.10)!
                use_s_spd = spd_s_w if spd_s_w > params["motion_thresh_low"] else 0.0
                m_sky = max(abstraction, float(np.clip((use_s_spd - 0.010) / 0.050, 0.0, 0.65)))
                if m_sky > 0.02:
                    cx_m, cy_m = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    if use_s_spd > params["motion_thresh_low"]:
                        tx_t, ty_t, loc_px = eval_camera_field_at(cx_m, cy_m, m_prof, W, H, is_sky=True)
                    else:
                        tx_t, ty_t, loc_px = float(wind_2d[0]), float(wind_2d[1]), 0.0
                    tail_len = min(max_tail_px, loc_px * params["motion_sky_stretch_gain"] + abstraction * max_tail_px)
                    ox_n, oy_n = (x1 - x0) / orig_l, (y1 - y0) / orig_l
                    if ox_n * tx_t + oy_n * ty_t < 0.0:
                        ox_n, oy_n = -ox_n, -oy_n
                    ux = ox_n * (1.0 - m_sky) + tx_t * m_sky
                    uy = oy_n * (1.0 - m_sky) + ty_t * m_sky
                    un = math.hypot(ux, uy) + 1e-6
                    ux /= un; uy /= un
                    l_use = max(orig_l, 0.14 * W)
                    x0 = cx_m - 0.30 * l_use * ux
                    y0 = cy_m - 0.30 * l_use * uy
                    x1 = cx_m + (0.70 * l_use + tail_len * m_sky) * ux
                    y1 = cy_m + (0.70 * l_use + tail_len * m_sky) * uy
                    sag = float(anchors["bend"][idx]) * l_use * 0.06
                    if (use_s_spd > 0.036 or abstraction > 0.38) and (b_idx % 2 == 0):
                        b_tex = broad_drag[b_idx]; v_tex = None

            rc = float(anchors["rand_color"][idx])
            is_sky2_gold = (float(sky["grass_tint"][0]) > 1.02 and float(sky["ambient_mix"]) < 0.32)
            sky_alp_use = params["sky_stroke_alpha"]
            if is_sky2_gold:
                # Round S4f: Luminous sunlit watercolor sky brushwork (ZERO dusty beige/grey!)
                mx_i = int(np.clip(round(0.5 * (x0 + x1)), 0, W - 1))
                my_i = int(np.clip(round(0.5 * (y0 + y1)), 0, H - 1))
                base_c = sky_bg[my_i, mx_i]
                if rc >= 0.0:
                    col = np.clip(base_c * (1.0 + 0.028 * rc) + np.array([0.022, 0.020, 0.010], dtype=np.float32) * rc, 0.06, 0.96).astype(np.float32)
                else:
                    col = np.clip(base_c * (1.0 + 0.020 * rc) + np.array([0.018, 0.008, -0.018], dtype=np.float32) * (-rc), 0.06, 0.96).astype(np.float32)
                v_str = 0.036
                sky_alp_use = min(sky_alp_use, 0.56)
            elif override_info is None and info.get("shot_id") == "05-01a":
                # Round S5c: Bold luminous pastel-blue painterly washes matching 05-01c / static_03!
                mx_i = int(np.clip(round(0.5 * (x0 + x1)), 0, W - 1))
                my_i = int(np.clip(round(0.5 * (y0 + y1)), 0, H - 1))
                base_c = sky_bg[my_i, mx_i]
                col = np.clip(base_c * (1.0 + 0.042 * rc) + (sky["horizon"] - sky["zenith"]) * (0.055 * rc), 0.04, 0.96).astype(np.float32)
                v_str = 0.034
                sky_alp_use = min(params["sky_stroke_alpha"] * 0.95, 0.72)
            else:
                el_rad = float(anchors["aux"][idx])
                base_c = pal.sky_gradient_color(el_rad, sky)
                col = np.clip(base_c * (1.0 + 0.036 * rc) + (sky["horizon"] - sky["zenith"]) * (0.045 * rc), 0.03, 0.96).astype(np.float32)
            draw_curved_stroke(sky_canvas, x0, y0, x1, y1, sag, min(hw, 0.062 * H), b_tex, col, None, sky_alp_use,
                               val_mod_tex=v_tex, val_strength=v_str)

    # A2. Western Sea Line (type=8)
    sea_ids = vis_idx[sea_mask]
    for idx in sea_ids:
        x0, y0 = float(sx0[idx]), float(sy0[idx])
        x1, y1 = float(sx1[idx]), float(sy1[idx])
        hw = float(np.clip(0.008 * H, 4.0 * s, 10.0 * s))
        b_tex = flat_brushes[int(anchors["brush_id"][idx]) % len(flat_brushes)]
        col = sky["sea_line"].astype(np.float32)
        draw_curved_stroke(sky_canvas, x0, y0, x1, y1, 0.0, hw, b_tex, col, None, 0.72)

    # A3. Bold Sculptural 2-Tone Clouds (type=7): smooth cumulus brush (ZERO staircase steps, ZERO hair tails!)
    # Opening Scheme B (Item 1): On 05-01a & 05-01b use finite-distance 3D clouds (D=160-240m) so linear translation
    # produces unmistakable right-to-left cloud parallax matching 05-01b's grass flow!
    sid_curr = info.get("shot_id", "")
    f24_curr = int(info.get("frame_idx_24", frame_idx * 2))
    if override_info is None and sid_curr in ("05-01a", "05-01b"):
        _draw_opening_b_finite_clouds(sky_canvas, cam_pos, cam_R, focal_mm, sensor_w_mm, sky, brushes, W, H, sid_curr, f24_idx=f24_curr)
        cld_ids = np.array([], dtype=np.int64)
    else:
        cld_ids = vis_idx[cld_mask]
    if len(cld_ids) > 0:
        sort_key = anchors["color_tier"][cld_ids].astype(np.int32) * 2 + (anchors["aux"][cld_ids] > 0.5).astype(np.int32)
        cld_ids = cld_ids[np.argsort(sort_key)]
        for idx in cld_ids:
            x0, y0 = float(sx0[idx]), float(sy0[idx])
            x1, y1 = float(sx1[idx]), float(sy1[idx])
            bx = float(anchors["breath_dx"][idx, b_state]) * b_pos_px
            by = float(anchors["breath_dy"][idx, b_state]) * b_pos_px
            x0 += bx; x1 += bx; y0 += by; y1 += by

            z_d = max(float(zm[idx]), 10.0)
            is_fly = float(anchors["aux"][idx]) > 0.5
            is_dark_cld = int(anchors["color_tier"][idx]) < 1
            anc_c_id = int(anchors["id"][idx])
            # Round S4f: On F5 upward gaze, skip stiff protruding forked fishtail flyaways & softly blend broad gouache clouds!
            if shot == "F5" and is_fly:
                continue
            hw = 0.5 * (float(anchors["width"][idx]) * f_px / z_d) * params["cloud_scale"]
            hw = float(np.clip(hw, 0.014 * H if is_fly else 0.024 * H, 0.090 * H))
            if is_fly:
                hw *= 0.74
            b_idx = int(anchors["brush_id"][idx]) % len(cloud_brushes)
            # Use Strassmann broad flat gouache on F5 zenith clouds (eliminates fine-hair anti_02 ends like static_04!)
            if shot == "F5":
                b_tex = flat_brushes[b_idx % len(flat_brushes)]
                v_tex = flat_vals[b_idx % len(flat_vals)] if flat_vals is not None else None
            else:
                b_tex = cloud_brushes[b_idx]
                v_tex = cloud_vals[b_idx] if cloud_vals is not None else None
            # Round S3b/S4f: Wrap cool periwinkle/warm-cream shadow snugly into cloud volume (zero flat sticker bar!)
            if is_dark_cld and not is_fly:
                if shot == "F5":
                    y0 += hw * 0.08
                    y1 += hw * 0.08
                    x0 += hw * 0.12
                    x1 += hw * 0.12
                    hw *= 1.12
                else:
                    y0 += hw * 0.14
                    y1 += hw * 0.14
                    x0 += hw * 0.21
                    x1 += hw * 0.21
                    hw *= 1.04
            # Organic left/right flyaway variation (matches static_01!)
            if not is_f2_roll:
                cx_norm = 0.5 * (x0 + x1) / float(W)
                flip_dir = (is_fly and cx_norm > 0.30) or ((not is_fly) and ((anc_c_id % 3) == 0))
                if flip_dir:
                    x0, y0, x1, y1 = x1, y1, x0, y0
            orig_l = max(math.hypot(x1 - x0, y1 - y0), 1e-4)
            sag = float(anchors["bend"][idx]) * orig_l * 0.15

            if is_f2_roll:
                cx_m, cy_m = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                ux, uy, loc_px = eval_camera_field_at(cx_m, cy_m, m_prof, W, H, is_sky=True)
                if loc_px > 1.5:
                    t_roll = min(max_tail_px, orig_l * max_obj_frac, loc_px * 0.55 + abstraction * max_tail_px * 0.65)
                    ox_n, oy_n = (x1 - x0) / orig_l, (y1 - y0) / orig_l
                    if ox_n * ux + oy_n * uy < 0.0:
                        ox_n, oy_n = -ox_n, -oy_n
                    r_blend = float(np.clip(abs(roll_rate) / 0.14, 0.25, 0.78))
                    bx = ox_n * (1.0 - r_blend) + ux * r_blend
                    by = oy_n * (1.0 - r_blend) + uy * r_blend
                    bn = math.hypot(bx, by) + 1e-6
                    bx /= bn; by /= bn
                    x0 = cx_m - 0.42 * orig_l * bx
                    y0 = cy_m - 0.42 * orig_l * by
                    x1 = cx_m + (0.58 * orig_l + t_roll) * bx
                    y1 = cy_m + (0.58 * orig_l + t_roll) * by
                    hw *= (1.0 + 0.22 * r_blend)
                    sag = 0.0
                    if abs(roll_rate) > 0.08 or abstraction > 0.45:
                        b_tex = broad_drag[b_idx]; v_tex = None
            elif shot != "F6" and ((params["enable_motion_stretch"] and spd_s_w > params["motion_thresh_low"]) or abstraction > 0.10):
                use_s_spd = spd_s_w if spd_s_w > params["motion_thresh_low"] else 0.0
                # Preserve horizontal painterly cumulus silhouette during gentle pitch tilts (F6a)!
                m_cld = max(abstraction, float(np.clip((use_s_spd - 0.022) / 0.060, 0.0, 0.25)))
                if m_cld > 0.02:
                    cx_m, cy_m = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    if use_s_spd > params["motion_thresh_low"]:
                        tx_t, ty_t, loc_px = eval_camera_field_at(cx_m, cy_m, m_prof, W, H, is_sky=True)
                    else:
                        tx_t, ty_t, loc_px = float(wind_2d[0]), float(wind_2d[1]), 0.0
                    tail_len = min(max_tail_px, orig_l * max_obj_frac, loc_px * 0.72 + abstraction * max_tail_px)
                    ox_n, oy_n = (x1 - x0) / orig_l, (y1 - y0) / orig_l
                    if ox_n * tx_t + oy_n * ty_t < 0.0:
                        ox_n, oy_n = -ox_n, -oy_n
                    ux = ox_n * (1.0 - m_cld) + tx_t * m_cld
                    uy = oy_n * (1.0 - m_cld) + ty_t * m_cld
                    un = math.hypot(ux, uy) + 1e-6
                    ux /= un; uy /= un
                    x0 = cx_m - 0.28 * orig_l * ux
                    y0 = cy_m - 0.28 * orig_l * uy
                    x1 = cx_m + (0.72 * orig_l + tail_len * m_cld) * ux
                    y1 = cy_m + (0.72 * orig_l + tail_len * m_cld) * uy
                    sag = 0.0
                    if use_s_spd > 0.048 or abstraction > 0.35:
                        b_tex = broad_drag[b_idx]; v_tex = None

            rc = float(anchors["rand_color"][idx])
            if anchors["color_tier"][idx] >= 1:
                base_c = sky["cloud_light"]
            elif shot == "F6":
                # Round S9: Keep F6 night clouds quiet luminous midnight-cobalt (never dark charcoal smudges against horizon!)
                base_c = sky["cloud_dark"] * 0.28 + sky["cloud_light"] * 0.72
            else:
                base_c = sky["cloud_dark"]
            col = np.clip(base_c * (1.0 + 0.025 * rc), 0.03, 0.96).astype(np.float32)
            # Item 16.1: In night skies (Sky 4 & 5), keep clouds softly subtle so bright blue ink drops own the scene!
            night_cld_fade = 0.72 if sa >= 4 else 1.0
            alp = (0.76 if is_fly else params["cloud_stroke_alpha"]) * (1.0 - 0.20 * eff_abstraction) * night_cld_fade
            draw_curved_stroke(sky_canvas, x0, y0, x1, y1, sag, hw, b_tex, col, None, alp,
                               val_mod_tex=v_tex, val_strength=0.028, capillary_rim=0.0)

    # Round 11: Sculpted volumetric cumulus impasto cloud plume on 05-04b (behind backlit raised hand!)
    if override_info is None and sid_curr == "05-04b":
        _paint_backlit_cloud_plume_procedural(sky_canvas, W, H, brushes, b_state=b_state)

    # Composite painted sky onto canvas strictly behind terrain!
    canvas = np.where(is_sky_pix[..., None], sky_canvas, canvas)

    # ==================================================================
    # PASS B: GROUND, LONE TREE, GRASS SEA, HOLLOWS, WILDFLOWERS (Coarse-to-Fine Back-to-Front!)
    # Section 7.5: ~60% Large Blocks (lod 3/4, type 2) -> ~30% Boundary/Edge Mid (lod 1) -> ~10% Focal Fine (lod 0)
    # ==================================================================
    wld_ids = vis_idx[wld_mask]
    wld_occ = occ_vis[wld_mask]

    if len(wld_ids) > 0:
        z_sort = zm[wld_ids].copy()
        t_w = typ[wld_ids]
        l_w = lod[wld_ids]
        w_w = anchors["width"][wld_ids]
        # True Hertzmann coarse-to-fine ordering within depth neighborhood:
        # Large ground masses ALWAYS paint underneath medium boundary strokes and fine focal tufts!
        z_sort += np.where(t_w == 2, 24.0,
                  np.where(l_w == 4, 14.0 + 0.08 * w_w,
                  np.where(l_w == 3, 6.5 + 0.12 * w_w,
                  np.where(l_w == 2, 3.0,
                  np.where(l_w == 1, 0.85, 0.0)))))
        # Lone tree sits cleanly atop its hilltop ground strokes; wildflowers sit at true depth so grass blades overlap them (Section 7.3)!
        z_sort -= np.where((t_w == 4) | (t_w == 5), 48.0, 0.0)
        order = np.argsort(-z_sort)
        wld_ids = wld_ids[order]
        wld_occ = wld_occ[order]

        # Precompute sky-adjusted grass & canopy 3-tier colors
        g_tiers = [
            pal.grass_color_for_sky(pal.GRASS_DARK * 0.86 + pal.MOON_BLUE * 0.14, sky),
            pal.grass_color_for_sky(pal.GRASS_MID, sky),
            pal.grass_color_for_sky(pal.GRASS_BRIGHT, sky),
        ]
        c_tiers = [
            pal.grass_color_for_sky(pal.CANOPY_DARK, sky),
            pal.grass_color_for_sky(pal.CANOPY_MID, sky),
            pal.grass_color_for_sky(pal.CANOPY_BRIGHT, sky),
        ]
        trunk_col = pal.grass_color_for_sky(pal.TREE_TRUNK, sky) if sky["ambient_mix"] > 0.2 else pal.TREE_TRUNK
        flower_w = pal.FLOWER_WHITE * (1.0 - 0.52 * sky["ambient_mix"]) + sky["horizon"] * (0.52 * sky["ambient_mix"])
        flower_c = pal.FLOWER_CORE * (1.0 - 0.52 * sky["ambient_mix"]) + sky["horizon"] * (0.52 * sky["ambient_mix"])

        # Precompute cloud shadow for all visible world anchors in one vectorized call!
        w_pos = p_mid[wld_ids]
        has_cl_sh = (sa == 1 and sbl < 0.5)
        w_sh = tm.cloud_shadow_at(w_pos[:, 0], w_pos[:, 1], eff_frame, sky_id=1) if has_cl_sh else np.zeros(len(wld_ids))

        # Section 7.5 Anti-Sesame-Dot Zone-Boundary Detector
        w_edge_score = np.ones(len(wld_ids), dtype=np.float32)
        m_l1 = (typ[wld_ids] == 0) & (lod[wld_ids] == 1)
        if np.any(m_l1):
            p1x = w_pos[m_l1, 0]
            p1y = w_pos[m_l1, 1]
            r1 = np.sqrt(p1x * p1x + p1y * p1y)
            step = np.clip(0.065 * r1, 1.8, 12.0)
            if has_cl_sh:
                s0 = w_sh[m_l1]
                s_xp = tm.cloud_shadow_at(p1x + step, p1y, eff_frame, sky_id=1)
                s_xm = tm.cloud_shadow_at(p1x - step, p1y, eff_frame, sky_id=1)
                s_yp = tm.cloud_shadow_at(p1x, p1y + step, eff_frame, sky_id=1)
                s_ym = tm.cloud_shadow_at(p1x, p1y - step, eff_frame, sky_id=1)
                s_max = np.maximum.reduce([s0, s_xp, s_xm, s_yp, s_ym])
                s_min = np.minimum.reduce([s0, s_xp, s_xm, s_yp, s_ym])
                sh_edge = np.clip((s_max - s_min) * 2.4, 0.0, 1.0)
            else:
                sh_edge = np.zeros_like(p1x)

            n1 = anchors["normal"][wld_ids[m_l1]]
            sun1 = pal.SKIES[1]["sun_dir"]
            sun1 = sun1 / np.linalg.norm(sun1)
            nd1 = n1[:, 0] * sun1[0] + n1[:, 1] * sun1[1] + n1[:, 2] * sun1[2]
            d_tier = np.minimum(np.abs(nd1 - 0.558), np.abs(nd1 - 0.602))
            slope_edge = np.clip(1.0 - d_tier / 0.024, 0.0, 1.0)

            bw1 = np.abs(bright_wave[wld_ids[m_l1]])
            wave_edge = np.clip((bw1 - 0.30) / 0.40, 0.0, 1.0)
            r_hol = np.sqrt((p1x + 0.45) ** 2 + p1y ** 2)
            focal_edge = np.clip(1.0 - r_hol / 6.5, 0.0, 1.0)

            w_edge_score[m_l1] = np.maximum.reduce([sh_edge, slope_edge, wave_edge * 0.85, focal_edge]).astype(np.float32)

        min_w_px = params["grass_min_w_frac"] * H
        max_w_px = params["grass_max_w_frac"] * H
        c_mask_arg = char_mask if has_char else None
        d_buf_arg = depth if has_char else None

        petal_tex = brushes["petal"]

        for k_i in range(len(wld_ids)):
            idx = wld_ids[k_i]
            t = int(typ[idx])
            l_id = int(lod[idx])
            z_d = float(zm[idx])
            vis_a = float(wld_occ[k_i])
            anc_id = int(anchors["id"][idx])
            h_hash = ((anc_id * 2654435761) & 0xFFFF) / 65536.0

            if eff_abstraction > 0.12 and t in (0, 1, 3):
                # Item 1.3 "Wide & Few": At high speed aggressively thin fine detail so wide bold strokes dominate!
                keep_p = abs_thin * (1.35 if l_id >= 3 else (0.78 if l_id == 1 else 0.36))
                if h_hash > keep_p:
                    continue

            r_sz = float(anchors["rand_size"][idx])
            world_w = float(anchors["width"][idx]) * r_sz
            raw_px_w = (world_w * f_px / max(z_d, 0.14))

            lod_alpha = 1.0
            is_large_tier = (t == 2) or (t == 0 and l_id >= 3)
            if t == 0:
                if l_id == 0:
                    if z_d > 9.8:
                        continue
                    if z_d > 6.0:
                        lod_alpha = max(0.0, 1.0 - (z_d - 6.0) / 3.8)
                elif l_id == 1:
                    is_mid_edge = float(anchors["aux"][idx]) > 0.5
                    if raw_px_w < 0.0055 * H:
                        continue
                    if raw_px_w < 0.0105 * H:
                        lod_alpha *= (raw_px_w - 0.0055 * H) / (0.0050 * H)
                    if not is_mid_edge:
                        if z_d > 34.0:
                            continue
                        if z_d < 2.6 and down_amt < 0.35:
                            lod_alpha *= np.clip((z_d - 1.1) / 1.5, 0.30, 1.0)
                        elif z_d > 19.0:
                            lod_alpha *= max(0.0, 1.0 - (z_d - 19.0) / 15.0)
                    else:
                        if z_d < 15.0 or z_d > 340.0:
                            continue
                        if z_d < 26.0:
                            lod_alpha *= (z_d - 15.0) / 11.0
                        elif z_d > 210.0:
                            lod_alpha *= max(0.0, 1.0 - (z_d - 210.0) / 130.0)
                    if z_d > 5.8:
                        mid_t = min(1.0, (z_d - 5.8) / 4.2)
                        far_t = float(np.clip((z_d - 14.0) / 10.0, 0.0, 1.0))
                        base_floor = 0.44 * (1.0 - far_t) + 0.12 * far_t
                        p_edge = base_floor + (1.0 - base_floor) * float(w_edge_score[k_i])
                        p_keep = (1.0 - mid_t) * 1.0 + mid_t * p_edge
                        if h_hash > p_keep:
                            continue
                elif l_id == 2:
                    if z_d < 10.0:
                        continue
                    if z_d < 20.0:
                        lod_alpha = (z_d - 10.0) / 10.0
                elif l_id == 3:
                    if z_d > 46.0:
                        continue
                    if z_d < 2.4 and down_amt < 0.35:
                        lod_alpha *= np.clip((z_d - 0.9) / 1.5, 0.0, 1.0)
                    elif z_d > 25.0:
                        lod_alpha *= max(0.0, 1.0 - (z_d - 25.0) / 21.0)
                elif l_id == 4:
                    if z_d < 16.0:
                        continue
                    if z_d < 32.0:
                        lod_alpha *= (z_d - 16.0) / 16.0
            elif t == 2:
                if z_d < 190.0:
                    continue
                if z_d < 310.0:
                    lod_alpha *= (z_d - 190.0) / 120.0

            if lod_alpha < 0.04:
                continue

            # Screen coords + Section 7.7 3-state breathing jitter
            bx = float(anchors["breath_dx"][idx, b_state]) * b_pos_px
            by = float(anchors["breath_dy"][idx, b_state]) * b_pos_px
            x0 = float(sx0[idx]) + bx
            y0 = float(sy0[idx]) + by
            x1 = float(sx1[idx]) + bx
            y1 = float(sy1[idx]) + by

            if b_ang_rad > 0.0 and t in (0, 1, 3) and not is_large_tier:
                ba = math.radians(float(anchors["breath_da"][idx, b_state])) * (params["breath_angle_deg"] / 2.0)
                ca_b, sa_b = math.cos(ba), math.sin(ba)
                rx_b, ry_b = x1 - x0, y1 - y0
                x1 = x0 + rx_b * ca_b - ry_b * sa_b
                y1 = y0 + rx_b * sa_b + ry_b * ca_b

            # Wildflowers (type=3) — Round S2: static_01 delicate 4-5 petal gouache blooms (ZERO motion tails!)
            if t == 3:
                size_mul = 0.72 + 0.62 * (((anc_id * 1103515245) & 0xFF) / 255.0)
                rad_px = float(anchors["width"][idx]) * f_px / max(z_d, 0.25) * 1.48 * size_mul
                if rad_px < 2.2 * s:
                    continue
                rad_px = min(rad_px, 0.038 * H)
                rc_f = float(anchors["rand_color"][idx])
                fw = pal.apply_aerial_perspective(
                    np.clip(flower_w * (0.97 + 0.03 * rc_f), 0.04, 0.95), z_d, sky, near_start=18.0, far_scale=175.0, max_fade=0.72
                ).astype(np.float32)
                fc = pal.apply_aerial_perspective(flower_c, z_d, sky, near_start=18.0, far_scale=175.0, max_fade=0.72).astype(np.float32)
                fi = int(anchors["brush_id"][idx]) % len(brushes["flower_petal"])
                ang_f = float(anchors["rand_angle"][idx]) * 3.14159
                ry_f = rad_px * (0.78 + 0.22 * (((anc_id * 1664525) & 0xFF) / 255.0))
                if not (has_char and char_mask[int(np.clip(round(y0), 0, H - 1)), int(np.clip(round(x0), 0, W - 1))]):
                    flw_sh = pal.grass_color_for_sky(pal.GRASS_DARK * 0.72 + pal.MOON_BLUE * 0.20, sky).astype(np.float32)
                    draw_painterly_wildflower(
                        canvas, x0, y0, rad_px, ry_f, ang_f,
                        brushes, fi, fw, fc, alpha_scale=0.94 * vis_a, col_shadow=flw_sh,
                    )
                continue

            # Compute stroke width & length in screen pixels per Section 7.5 hierarchy!
            px_w = raw_px_w

            if is_large_tier:
                px_w *= (1.15 + 0.45 * abstraction)
                if t == 2:
                    px_w = float(np.clip(px_w, 0.045 * H, 0.135 * H))
                elif l_id == 4:
                    px_w = float(np.clip(px_w, 0.044 * H, 0.150 * H))
                else:
                    px_w = float(np.clip(px_w, 0.032 * H, 0.115 * H))
                dx_l, dy_l = x1 - x0, y1 - y0
                cur_l = math.hypot(dx_l, dy_l)
                min_large_l = px_w * 2.55
                max_large_l = 0.42 * W
                if cur_l < 1.5:
                    dx_l, dy_l, cur_l = 1.0, 0.0, 1.0
                target_l = float(np.clip(cur_l, min_large_l, max_large_l))
                if abs(target_l - cur_l) > 0.5:
                    cx_l, cy_l = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    ux_l, uy_l = dx_l / cur_l, dy_l / cur_l
                    x0 = cx_l - 0.5 * target_l * ux_l
                    y0 = cy_l - 0.5 * target_l * uy_l
                    x1 = cx_l + 0.5 * target_l * ux_l
                    y1 = cy_l + 0.5 * target_l * uy_l
            elif t in (0, 1):
                ov_boost = (1.0 + 0.65 * down_amt) if (t == 0 and l_id >= 1) else (1.0 + 0.30 * down_amt)
                px_w *= params["grass_width_scale"] * ov_boost * (1.0 + 0.55 * abstraction)
                if t == 1:
                    px_w *= 0.88
                elif t == 0 and l_id == 0 and shot == "F1":
                    # Round S2: Slightly broader, softer near-hollow grass tufts (prevents stiff dark spiky wires to right of Amy!)
                    px_w *= 1.18
                is_mid_edge = (t == 0 and l_id == 1 and float(anchors["aux"][idx]) > 0.5)
                if clip_up[idx]:
                    px_w = float(np.clip(px_w * 0.46, 0.006 * H, 0.019 * H))
                else:
                    l_sc = params["grass_length_scale"] * (1.18 if (is_mid_edge or t == 1) else (0.86 if (t == 0 and l_id == 0 and shot == "F1") else (1.12 if (down_amt > 0.4 and t == 0) else 1.0)))
                    x1 = x0 + (x1 - x0) * l_sc
                    y1 = y0 + (y1 - y0) * l_sc

                    if z_d < 0.75:
                        dx_g, dy_g = x1 - x0, y1 - y0
                        gl = math.hypot(dx_g, dy_g)
                        max_near_l = (0.32 if z_d < 0.40 else 0.42) * H
                        if gl > max_near_l:
                            sc_g = max_near_l / gl
                            x1 = x0 + dx_g * sc_g
                            y1 = y0 + dy_g * sc_g
                        px_w = float(np.clip(px_w, 0.010 * H, 0.052 * H))
                    else:
                        px_w = float(np.clip(px_w, min_w_px, max_w_px * (1.45 if (is_mid_edge or down_amt > 0.4) else 1.0)))
            elif t in (4, 5):
                px_w = float(np.clip(px_w, 0.008 * H, 0.048 * H))

            hw = 0.5 * px_w

            # Compute stroke color: Section 3 palette + Section 7.8.3 Paired Bright-Front / Dark-Back Waves + Cloud Shadow!
            tier = int(anchors["color_tier"][idx])
            rc = float(anchors["rand_color"][idx])
            sh_v = float(w_sh[k_i]) * params["cloud_shadow_strength"]
            if shot == "F1" and sa == 1 and sbl < 0.5:
                # Round S3b: Keep daytime cloud shadows gentle & painterly (like static_01), NEVER hard mud patches!
                sh_v *= 0.54
                if t == 0 and l_id == 0 and z_d > 5.0 and sh_v > 0.16:
                    continue
            elif override_info is None and sid_curr in ("05-03a", "05-03b"):
                # Round S7: Soft luminous sunlit meadow on 05-03a/05-03b (eliminates clunky dark green shadow strips!)
                sh_v *= 0.22
            wt = float(bright_wave[idx]) * params["wave_bright_strength"]  # signed in [-1, +1]!

            if t in (0, 1):
                base_c = g_tiers[tier].copy()
                if wind_state == "aftermath" and t == 0:
                    if wt >= 0.0:
                        base_c = g_tiers[1] * (1.0 - min(1.0, wt * 1.15)) + g_tiers[2] * min(1.0, wt * 1.15)
                    else:
                        dk = min(0.36, -wt * 0.34) if (down_amt > 0.45 and l_id == 0) else min(1.0, -wt * 0.75)
                        base_c = g_tiers[1] * (1.0 - dk) + g_tiers[0] * dk
                elif wind_state == "gale" and t == 0:
                    # Round S2: static_01 mellow olive meadow harmony (GRASS_MID body + selective #C9D46A crests;
                    # soften lod=0 near-hollow dark blades so they never read as spiky dark wires!)
                    if tier >= 2:
                        base_c = g_tiers[1] * 0.60 + g_tiers[2] * 0.40
                    elif tier == 1:
                        base_c = g_tiers[1] * 0.86 + g_tiers[0] * 0.14
                    else:
                        base_c = (g_tiers[0] * 0.55 + g_tiers[1] * 0.45) if (l_id == 0 and shot == "F1") else (g_tiers[0] * 0.80 + g_tiers[1] * 0.20)
                    if wt > 0.08:
                        up_t = min(1.0, (wt - 0.08) * 1.15)
                        tgt_up = g_tiers[2] if tier >= 1 else g_tiers[1]
                        base_c = base_c * (1.0 - 0.62 * up_t) + tgt_up * (0.62 * up_t)
                    elif wt < -0.06:
                        dn_t = min(1.0, (-wt - 0.06) * 1.15)
                        tgt_dn = g_tiers[0] if tier <= 1 else (g_tiers[1] * 0.58 + g_tiers[0] * 0.42)
                        base_c = base_c * (1.0 - 0.68 * dn_t) + tgt_dn * (0.68 * dn_t)

                # Round S2: Feathery concave hollow interior (deep olive shadow bed; sunlit rim reinforced by _draw_hollow_sunlit_rim!)
                if t == 1:
                    h_aux = float(anchors["aux"][idx])
                    hc = params["hollow_contrast"]
                    px_w_x = float(w_pos[k_i, 0])
                    is_divider = (-0.60 < px_w_x < -0.30)
                    if is_divider and h_aux > 0.20:
                        base_c = g_tiers[2] * 0.94 + g_tiers[1] * 0.06
                    elif h_aux < -0.10:
                        # Deep shaded olive concave nest bed (textured by feathery sweep blades, NEVER flat paint!)
                        shade_k = 0.78 if h_aux >= -0.75 else 0.66
                        base_c = g_tiers[0] * (shade_k * hc) + g_tiers[1] * (1.0 - shade_k * hc)
                    elif h_aux > 0.50:
                        base_c = g_tiers[2] * 0.92 + g_tiers[1] * 0.08
                    else:
                        base_c = g_tiers[1] * 0.65 + g_tiers[2] * 0.35

                # Cloud shadow stacks INDEPENDENTLY stepping DOWN 1 palette tier toward moonlit blue
                if sh_v > 0.02:
                    if tier >= 2 or (wind_state == "aftermath" and wt > 0.35):
                        sh_target = pal.grass_color_for_sky(pal.GRASS_MID * 0.78 + pal.GRASS_DARK * 0.14 + pal.MOON_BLUE * 0.08, sky)
                    elif tier == 1:
                        sh_target = pal.grass_color_for_sky(pal.GRASS_DARK * 0.84 + pal.MOON_BLUE * 0.16, sky)
                    else:
                        sh_target = pal.grass_color_for_sky(pal.GRASS_DARK * 0.72 + pal.MOON_BLUE * 0.28, sky)
                    base_c = base_c * (1.0 - sh_v) + sh_target * sh_v

                j_amt = rc * (0.68 if l_id == 3 else (0.52 if l_id == 4 else 0.95))
                base_c = pal.jitter_green_yellow_only(base_c, np.float32(j_amt))
                if is_large_tier:
                    col0 = pal.apply_aerial_perspective(base_c * 0.96, z_d, sky, near_start=50.0, far_scale=950.0, max_fade=0.975)
                    col1 = pal.apply_aerial_perspective(np.clip(base_c * 1.04, 0.03, 0.96), z_d, sky, near_start=50.0, far_scale=950.0, max_fade=0.975) if l_id == 3 else None
                else:
                    if clip_up[idx] and sa == 1 and sbl < 0.4:
                        base_c = np.clip(base_c * np.array([1.06, 1.01, 0.78], dtype=np.float32), 0.04, 0.95)
                    col0 = pal.apply_aerial_perspective(base_c * 0.92, z_d, sky, near_start=45.0, far_scale=950.0, max_fade=0.96)
                    col1 = pal.apply_aerial_perspective(np.clip(base_c * 1.07, 0.03, 0.96), z_d, sky, near_start=45.0, far_scale=950.0, max_fade=0.96)
            elif t == 2:
                base_c = g_tiers[1] * 0.65 + g_tiers[tier] * 0.35 if (wind_state == "gale" and tier >= 2) else g_tiers[tier].copy()
                if wind_state == "gale":
                    if wt > 0.05:
                        up_t = min(1.0, wt * 0.65)
                        base_c = base_c * (1.0 - up_t) + g_tiers[2] * up_t
                    elif wt < -0.05:
                        dn_t = min(1.0, -wt * 0.65)
                        tgt_dn = g_tiers[1] if tier >= 2 else g_tiers[0]
                        base_c = base_c * (1.0 - dn_t) + tgt_dn * dn_t
                if sh_v > 0.02:
                    sh_target = pal.grass_color_for_sky(pal.GRASS_MID * 0.84 + pal.MOON_BLUE * 0.16, sky) if tier >= 2 else pal.grass_color_for_sky(pal.GRASS_DARK * 0.84 + pal.MOON_BLUE * 0.16, sky)
                    base_c = base_c * (1.0 - sh_v) + sh_target * sh_v
                base_c = pal.jitter_green_yellow_only(base_c, np.float32(rc * 0.45))
                col0 = pal.apply_aerial_perspective(base_c, z_d, sky, near_start=55.0, far_scale=950.0, max_fade=0.985)
                col1 = None
            elif t == 4:
                col0 = pal.apply_aerial_perspective(trunk_col * (1.0 + 0.03 * rc), z_d, sky, near_start=40.0, far_scale=520.0, max_fade=0.65)
                col1 = None
            else:  # t == 5 canopy
                base_c = pal.jitter_green_yellow_only(c_tiers[tier], np.float32(rc))
                col0 = pal.apply_aerial_perspective(base_c, z_d, sky, near_start=40.0, far_scale=520.0, max_fade=0.65)
                col1 = None

            # Pick brush family, val_mod pigment ridges & bend curvature
            b_idx = int(anchors["brush_id"][idx]) % len(sweep_brushes)
            is_4a_ov = (override_info is None and sid_curr == "05-04a")
            use_flat = is_large_tier or (t == 5) or (t == 0 and l_id == 2) or (down_amt > 0.45 and t == 0 and l_id == 1)
            if is_4a_ov and t == 0:
                # Round S8c (Director: zero pointy grass on 05-04a — pure tone depth & brush thickness!)
                use_cld_4a = (l_id >= 3) or ((anc_id % 3) == 0)
                b_tex = cloud_brushes[b_idx % len(cloud_brushes)] if use_cld_4a else flat_brushes[b_idx]
                v_tex = (cloud_vals[b_idx % len(cloud_vals)] if cloud_vals is not None else None) if use_cld_4a else (flat_vals[b_idx] if flat_vals is not None else None)
                v_str = 0.052 if is_large_tier else 0.044
            elif use_flat:
                b_tex = flat_brushes[b_idx]
                v_tex = flat_vals[b_idx] if flat_vals is not None else None
                v_str = 0.068 if is_large_tier else 0.048
            else:
                b_tex = sweep_brushes[b_idx]
                v_tex = sweep_vals[b_idx] if sweep_vals is not None else None
                v_str = 0.045

            # Round S8 + Round 6 (05-04a overhead ascent):
            #   Altitude-responsive painterly meadow patch scale, sweeping wind-ripple directional
            #   brushwork across the hill contour, dappled cloud-shadow sweeps, and smooth aerial lift!
            if is_4a_ov and t == 0:
                cx_4a, cy_4a = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                cam_alt_4a = float(cam_pos[2]) - float(tm.terrain_height(-0.45, 0.0))
                ascent_f = tm.compute_overhead_ascent_field(
                    np.array([float(anchors["pos"][idx, 0])]),
                    np.array([float(anchors["pos"][idx, 1])]),
                    cam_altitude_m=cam_alt_4a,
                    frame_idx=eff_frame,
                    sky_id=int(info.get("sky_a", 1)),
                )
                patch_sc = ascent_f["patch_scale"]
                ripple_ang = float(ascent_f["ripple_angle_rad"][0])
                w_tone_4a = float(ascent_f["wave_tone"][0])
                c_sh_4a = float(ascent_f["cloud_shadow"][0])
                aerial_4a = ascent_f["aerial_lift"]

                hw = min(hw * (0.85 + 0.32 * patch_sc), (0.056 if is_large_tier else 0.026) * H)
                L_cur4 = math.hypot(x1 - x0, y1 - y0)
                min_L4 = (2.0 * hw) * (3.2 if is_large_tier else 3.6) * (0.94 + 0.14 * patch_sc)
                L_4a = max(L_cur4, min_L4)
                # Blend hill-contour wind-ripple tangent with concentric aftermath flow around twin hollows
                rx_4, ry_4 = cx_4a - 0.50 * W, cy_4a - 0.50 * H
                r_4 = math.hypot(rx_4, ry_4)
                if r_4 > 35.0 * s:
                    ang_tan = math.atan2(ry_4, rx_4) + 0.5 * math.pi
                    ux_c = 0.42 * math.cos(ang_tan) + 0.38 * math.cos(ripple_ang) + 0.20 * 0.94
                    uy_c = 0.42 * math.sin(ang_tan) + 0.38 * math.sin(ripple_ang) + 0.20 * (-0.34)
                    ang_4a = math.atan2(uy_c, ux_c) + (h_hash - 0.5) * 0.24
                else:
                    ang_4a = 0.55 * ripple_ang + 0.45 * (-0.25) + (h_hash - 0.5) * 0.30
                ux_4a, uy_4a = math.cos(ang_4a), math.sin(ang_4a)
                x0 = cx_4a - 0.5 * L_4a * ux_4a
                y0 = cy_4a - 0.5 * L_4a * uy_4a
                x1 = cx_4a + 0.5 * L_4a * ux_4a
                y1 = cy_4a + 0.5 * L_4a * uy_4a

                # Wind-ripple warm sunlit crest vs. cool shadow rebound + dappled cloud-shadow sweep
                if abs(w_tone_4a) > 0.04:
                    col0 = pal.apply_painterly_temp_shift(col0, w_tone_4a * 0.065, temp_strength=0.45, min_val=0.04, max_val=0.95)
                if c_sh_4a > 0.05:
                    sh_4a_col = pal.grass_color_for_sky(pal.GRASS_DARK * 0.78 + pal.MOON_BLUE * 0.20, sky).astype(np.float32)
                    sh_w4 = float(np.clip(c_sh_4a * 0.32, 0.0, 0.34))
                    col0 = (col0 * (1.0 - sh_w4) + sh_4a_col * sh_w4).astype(np.float32)

                # Smooth altitude-coupled atmospheric depth lift as camera rises
                haze_4a = float(np.clip(aerial_4a + max(0.0, (z_d - 5.0) / 18.0) * 0.08, 0.0, 0.18))
                if haze_4a > 0.005:
                    col0 = (col0 * (1.0 - haze_4a) + sky["horizon"].astype(np.float32) * haze_4a).astype(np.float32)

            # Round S7 + Round 6 (05-03b): Unify ALL 05-03b meadow ground strokes along ONE harmonious
            # laid-down sunlit summer breeze + dappled cloud-shadow sweeps + sunlit grass-tip impasto highlights!
            if override_info is None and sid_curr == "05-03b" and t in (0, 1):
                cx_3b, cy_3b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                L_3b = max(math.hypot(x1 - x0, y1 - y0), hw * 3.3)
                ang_3b = -0.26 + (h_hash - 0.5) * 0.24
                ux_3b, uy_3b = math.cos(ang_3b), math.sin(ang_3b)
                x0 = cx_3b - 0.5 * L_3b * ux_3b
                y0 = cy_3b - 0.5 * L_3b * uy_3b
                x1 = cx_3b + 0.5 * L_3b * ux_3b
                y1 = cy_3b + 0.5 * L_3b * uy_3b
                # Keep ground strokes soft & sunlit (never harsh dark cross-stripes!)
                if tier == 0:
                    col0 = (g_tiers[0] * 0.42 + g_tiers[1] * 0.58).astype(np.float32)
                    if col1 is not None:
                        col1 = (g_tiers[1] * 0.72 + g_tiers[2] * 0.28).astype(np.float32)
                # Round 6: Dappled cloud-shadow sweep vs. warm sunlit grass-tip impasto lift
                u_3b_x = cx_3b / max(float(W), 1.0)
                u_3b_y = cy_3b / max(float(H), 1.0)
                dapple_3b = math.exp(-(((u_3b_x - 0.72) / 0.26) ** 2 + ((u_3b_y - 0.32) / 0.28) ** 2))
                sun_patch_3b = math.exp(-(((u_3b_x - 0.38) / 0.30) ** 2 + ((u_3b_y - 0.62) / 0.26) ** 2))
                if dapple_3b > 0.12:
                    sh_3b = pal.grass_color_for_sky(pal.GRASS_DARK * 0.78 + pal.MOON_BLUE * 0.22, sky).astype(np.float32)
                    dw = float(np.clip(dapple_3b * 0.30, 0.0, 0.30))
                    col0 = (col0 * (1.0 - dw) + sh_3b * dw).astype(np.float32)
                elif sun_patch_3b > 0.20 and tier >= 1:
                    col0 = pal.apply_painterly_temp_shift(col0, 0.055 * sun_patch_3b, temp_strength=0.48, min_val=0.04, max_val=0.95)
                    if col1 is not None:
                        col1 = pal.apply_painterly_temp_shift(col1, 0.075 * sun_patch_3b, temp_strength=0.52, min_val=0.04, max_val=0.955)
                # Gentle foreground/midground atmospheric separation so Elma's skirt/hat pop crisply
                if z_d > 4.0:
                    haze_3b = float(np.clip((z_d - 4.0) / 18.0, 0.0, 0.16))
                    col0 = (col0 * (1.0 - haze_3b) + sky["horizon"].astype(np.float32) * haze_3b).astype(np.float32)
                    if col1 is not None:
                        col1 = (col1 * (1.0 - haze_3b) + sky["horizon"].astype(np.float32) * haze_3b).astype(np.float32)

            elif override_info is None and sid_curr == "05-03a" and t == 0 and l_id == 1:
                # Round S7b: Soften repetitive vertical U-arcs on sunlit background hillside into gentle swaying gouache slope
                cx_3a, cy_3a = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                L_3a = max(math.hypot(x1 - x0, y1 - y0), hw * 2.8)
                ang_3a = -0.35 + (h_hash - 0.5) * 0.42
                ux_3a, uy_3a = math.cos(ang_3a), math.sin(ang_3a)
                x0 = cx_3a - 0.5 * L_3a * ux_3a
                y0 = cy_3a - 0.5 * L_3a * uy_3a
                x1 = cx_3a + 0.5 * L_3a * ux_3a
                y1 = cy_3a + 0.5 * L_3a * uy_3a

            L_nat = math.hypot(x1 - x0, y1 - y0)
            if is_4a_ov and t == 0:
                sag = (0.09 if not is_large_tier else 0.06) * L_nat * (1.0 if h_hash >= 0.5 else -1.0)
            elif is_large_tier:
                sag = float(anchors["bend"][idx]) * 0.36 * L_nat
            elif override_info is None and sid_curr in ("05-03a", "05-03b") and t in (0, 1):
                sag = -0.08 * L_nat
            elif t == 5 or (down_amt > 0.45 and t == 0):
                sag = float(anchors["rand_angle"][idx]) * 0.042 * L_nat
            elif t == 1:
                sag = 0.12 * L_nat * (1.0 if (x1 >= x0) else -1.0)
            else:
                sag = (0.11 if t == 0 else 0.06) * L_nat * (1.0 if (x1 >= x0) else -1.0)

            alp = (0.96 if clip_up[idx] else (0.93 if is_large_tier else params["grass_alpha"])) * vis_a * lod_alpha
            if info_24 is not None:
                is_east_dissolve = bool(info.get("dissolve_east", False))
            else:
                is_east_dissolve = (
                    (shot == "F1" and float(info.get("local_beat", 0.0)) >= 7.2)
                    or (info.get("special_mode") == "f4_dissolve")
                )

            m_low = 0.014 if wind_state == "aftermath" else params["motion_thresh_low"]
            m_high = max(params["motion_thresh_high"], m_low + 0.032)
            # Round S5/S8/S9: Keep 05-01a, 05-01b distant ridge (>24m), 05-04a vertical ascent, AND 05-06a tilt-up at 0% trail!
            allow_b_motion = not (sid_curr in ("05-01a", "05-04a", "05-06a") or (sid_curr == "05-01b" and z_d > 24.0))
            use_motion = allow_b_motion and ((params["enable_motion_stretch"] and spd_g_w > m_low) or (eff_abstraction > 0.10))

            if use_motion:
                m_frac = float(np.clip((spd_g_w - m_low) / (m_high - m_low), 0.0, 1.0))
                m_frac = max(m_frac, eff_abstraction)
                head_x = 0.5 * (x0 + x1)
                head_y = 0.5 * (y0 + y1)

                if is_east_dissolve and eff_abstraction > 0.12:
                    ux_m, uy_m = float(wind_2d[0]), float(wind_2d[1])
                    loc_px = eff_abstraction * max_tail_px
                else:
                    ux_m, uy_m, loc_px = eval_camera_field_at(head_x, head_y, m_prof, W, H, is_sky=False)

                if loc_px > 1.2 or (is_east_dissolve and eff_abstraction > 0.12):
                    if L_nat > 1.0:
                        ux_n, uy_n = (x1 - x0) / L_nat, (y1 - y0) / L_nat
                    else:
                        ux_n, uy_n = ux_m, uy_m
                    if ux_n * ux_m + uy_n * uy_m < 0.0:
                        ux_n, uy_n = -ux_n, -uy_n
                    bx_dir = ux_n * (1.0 - m_frac) + ux_m * m_frac
                    by_dir = uy_n * (1.0 - m_frac) + uy_m * m_frac
                    b_norm = math.hypot(bx_dir, by_dir) + 1e-5
                    bx_dir /= b_norm
                    by_dir /= b_norm

                    obj_sz = max(L_nat, px_w, 0.035 * W if eff_abstraction > 0.35 else 0.0)
                    tail_cap = min(max_tail_px, max(4.0 * s, obj_sz * max_obj_frac))
                    raw_tail = loc_px * params["motion_tail_gain"] + eff_abstraction * max_tail_px * 0.85
                    tail_len = min(tail_cap, raw_tail)
                    total_len = L_nat + tail_len

                    x0 = head_x - 0.35 * L_nat * bx_dir
                    y0 = head_y - 0.35 * L_nat * by_dir
                    x1 = x0 + total_len * bx_dir
                    y1 = y0 + total_len * by_dir

                    if spd_g_w > params["motion_drag_blend_speed"] or eff_abstraction > 0.28:
                        use_bd_m = ((anc_id % 3) != 0)
                        b_tex = broad_drag[b_idx] if use_bd_m else flat_brushes[b_idx]
                        v_tex = (broad_drag_vals[b_idx] if broad_drag_vals is not None else None) if use_bd_m else (flat_vals[b_idx] if flat_vals is not None else None)
                        col1 = None
                        ang_j = (h_hash - 0.5) * 0.155
                        ca_j, sa_j = math.cos(ang_j), math.sin(ang_j)
                        jbx = bx_dir * ca_j - by_dir * sa_j
                        jby = bx_dir * sa_j + by_dir * ca_j
                        x0 = head_x - 0.35 * L_nat * jbx
                        y0 = head_y - 0.35 * L_nat * jby
                        x1 = x0 + total_len * jbx
                        y1 = y0 + total_len * jby
                        sag = (h_hash - 0.5) * 0.095 * total_len
                        hw_tier_cap = (0.042 if is_large_tier else 0.028) * H
                        hw = min(max(hw * (1.0 + 0.52 * m_frac), 0.010 * H), hw_tier_cap, max(0.010 * H, 0.165 * total_len))

            # Round S5c: On 05-01b keep gentle horizontal distant rolling hill strokes (typ==2 & lod==4) for soft
            # undulating double-hill pastoral horizon, filtering ONLY steep/vertical outliers (ramps/spikes) & near lod==3!
            if override_info is None and sid_curr == "05-01b":
                if (l_id == 3 and z_d < 36.0) or (abs(y1 - y0) > 0.22 * max(abs(x1 - x0), 1.0)) or (min(y0, y1) - hw < 0.37 * H):
                    continue

            protect_char_now = not (shot == "F1" and eff_abstraction > 0.32 and not is_east_dissolve)
            draw_curved_stroke(canvas, x0, y0, x1, y1, sag, hw, b_tex,
                               col0.astype(np.float32),
                               col1.astype(np.float32) if col1 is not None else None,
                               alp, val_mod_tex=v_tex, val_strength=v_str,
                               char_mask=(c_mask_arg if protect_char_now else None), stroke_z=z_d,
                               depth_buf=(d_buf_arg if protect_char_now else None),
                               force_behind_char=protect_char_now)

    # Round S2: Sculptural sunlit curled hollow-rim grass & central divider crest (matching static_01!)
    if (sid_curr in ("05-01c", "05-04a") or (override_info is not None and sa == 1)) and eff_abstraction < 0.25:
        _draw_hollow_sunlit_rim(
            canvas, cam_pos, cam_R, focal_mm, sensor_w_mm, sky, brushes,
            W, H, eff_frame, wind_state, char_mask=(char_mask if has_char else None), down_amt=down_amt,
        )

    # Round S8 + Round 5 (Cut 3): On 05-04b (subjective lying-down upward POV matching 05-05a!), draw lush backlit
    # meadow framing grass strictly BEHIND Amy's raised hand, with a crisp arrival foreground grass-parting gust
    # across the opening 6 frames (strictly on-2s locked) carrying 05-04a's upward ascent momentum!
    if override_info is None and sid_curr == "05-04b":
        lf_4b = int(info.get("local_f24", 99))
        hold_4b = lf_4b // 2
        parting_gust = 0.96 if hold_4b == 0 else (0.56 if hold_4b == 1 else (0.22 if hold_4b == 2 else 0.0))
        draw_upward_framing_grass(
            canvas, W, H, sky, brushes, int(info.get("content_f12", frame_idx)), "F4",
            roll_deg=0.0, cam_field=m_prof, abstraction=0.0,
            b_state=b_state, b_pos_px=b_pos_px, sample_bilinear_fn=_sample_bilinear,
            sakuga_tension=parting_gust,
        )

    # ==================================================================
    # PASS B1.5: HAND-PAINTED CEL CHARACTER PASS (Rev02_001 Items 1 & 6!)
    # ==================================================================
    if has_char:
        _paint_cel_character_pass(
            canvas, base_rgb, char_mask, brushes, sky, shot, info, frame_idx, b_state, b_pos_px,
            cam_pos=cam_pos, cam_R=cam_R, focal_mm=focal_mm, sensor_w_mm=sensor_w_mm, override_info=override_info,
            eff_abstraction=eff_abstraction,
        )

    # ==================================================================
    # PASS B2: "WIDE & FEW" HIGH-SPEED ABSTRACTION / EASTWARD DISSOLVE
    # Organic curved gouache / broad_drag strokes (short <= 4% W, slender <= 0.16 L)
    # Strictly preserves horizon line & large readable masses with ZERO mosaic blocks!
    # ==================================================================
    if info_24 is not None:
        is_east_dissolve_frame = bool(info.get("dissolve_east", False))
    else:
        is_east_dissolve_frame = (
            (shot == "F1" and float(info.get("local_beat", 0.0)) >= 7.2)
            or (info.get("special_mode") == "f4_dissolve")
        )
    if eff_abstraction > 0.25 and not is_f2_roll and shot in ("F1", "F4") and sid_curr not in ("05-01a", "05-01b"):
        abs_k = float(np.clip((eff_abstraction - 0.25) / 0.65, 0.0, 1.0))
        # Genuine eastward brushstroke dissolve ("抽象度溶解") sweeps bold wind-blown strokes across whole frame!
        n_abs = int(round((460 if is_east_dissolve_frame else 125) * abs_k))
        rng_a = np.random.default_rng(701001 + int(info.get("content_f12", frame_idx)) * 97)
        snap = canvas.copy()
        c_mask_b2 = char_mask if (has_char and not is_east_dissolve_frame) else None
        d_buf_b2 = depth if (has_char and not is_east_dissolve_frame) else None
        for ai in range(n_abs):
            cx_a = float(rng_a.uniform(0.02 * W, 0.98 * W))
            cy_a = float(rng_a.uniform(0.03 * H, 0.97 * H))
            ix_a = int(np.clip(round(cx_a), 0, W - 1))
            iy_a = int(np.clip(round(cy_a), 0, H - 1))
            if has_char and (not is_east_dissolve_frame) and char_mask[iy_a, ix_a]:
                continue
            on_sky = bool(is_sky_pix[iy_a, ix_a])
            if is_east_dissolve_frame:
                ux_a, uy_a = float(wind_2d[0]), float(wind_2d[1])
            else:
                ux_a, uy_a, loc_a = eval_camera_field_at(cx_a, cy_a, m_prof, W, H, is_sky=on_sky)
                if loc_a < 1.2:
                    continue
            L_a = float(rng_a.uniform(0.032, 0.040) if not is_east_dissolve_frame else rng_a.uniform(0.065, 0.135)) * W
            hw_a = min(0.18 * L_a, float(rng_a.uniform(0.010, 0.017 if not on_sky else 0.022)) * H * (0.95 + 0.55 * abs_k))
            ang_ja = float(rng_a.uniform(-0.08, 0.08))
            cja, sja = math.cos(ang_ja), math.sin(ang_ja)
            ux_j, uy_j = ux_a * cja - uy_a * sja, ux_a * sja + uy_a * cja
            ex0, ey0 = cx_a - 0.35 * L_a * ux_j, cy_a - 0.35 * L_a * uy_j
            ex1, ey1 = cx_a + 0.65 * L_a * ux_j, cy_a + 0.65 * L_a * uy_j
            ix0 = int(np.clip(round(ex0), 0, W - 1))
            iy0 = int(np.clip(round(ey0), 0, H - 1))
            ix1 = int(np.clip(round(ex1), 0, W - 1))
            iy1 = int(np.clip(round(ey1), 0, H - 1))
            if (not is_east_dissolve_frame) and (bool(is_sky_pix[iy0, ix0]) != on_sky or bool(is_sky_pix[iy1, ix1]) != on_sky):
                continue
            col_a = snap[iy_a, ix_a].copy()
            col_a = np.clip(col_a * float(rng_a.uniform(0.95, 1.05)), 0.04, 0.95)
            b_pick = ai % len(broad_drag)
            use_bd = (ai % 2 == 0)
            b_tex_a = broad_drag[b_pick] if use_bd else flat_brushes[b_pick]
            v_tex_a = (broad_drag_vals[b_pick] if broad_drag_vals is not None else None) if use_bd else (flat_vals[b_pick] if flat_vals is not None else None)
            alp_a = (0.92 if is_east_dissolve_frame else (0.80 if use_bd else 0.72)) * (0.60 + 0.40 * abs_k)
            sag_a = float(rng_a.uniform(-0.065, 0.065)) * L_a
            draw_curved_stroke(canvas, ex0, ey0, ex1, ey1, sag_a, hw_a, b_tex_a, col_a, None, alp_a,
                               val_mod_tex=v_tex_a, val_strength=0.055,
                               char_mask=c_mask_b2, stroke_z=999.0, depth_buf=d_buf_b2,
                               force_behind_char=(not is_east_dissolve_frame))

    # ==================================================================
    # PASS B3 + PASS C: FOREGROUND ART LAYERS & GRASS-EMERGING FLOATERS
    # ==================================================================
    if override_info is None and sid_curr in ("05-01a", "05-01b"):
        _draw_opening_b_corridor_grass_and_flowers(
            canvas, cam_pos, cam_R, focal_mm, sensor_w_mm, sky, brushes,
            W, H, eff_frame, sid_curr, m_prof, params, obj_id=obj_id, depth=depth, f24_idx=f24_curr,
        )

    if override_info is None and sid_curr == "05-03a":
        # Round S7: Serene asymmetric left/right sunlit meadow framing tufts (kills vertical jail-bar grass!)
        # Leaves wide, calm open space (x = 18%..80%) around Amy's cotton collar & hovering white petal!
        g_dk_3a  = pal.grass_color_for_sky(pal.GRASS_DARK * 0.88 + pal.MOON_BLUE * 0.12, sky)
        g_mid_3a = pal.grass_color_for_sky(pal.GRASS_MID, sky)
        g_lit_3a = pal.grass_color_for_sky(pal.GRASS_BRIGHT, sky)
        rng_3a = np.random.default_rng(30307)
        sw_3a = brushes["sweep"]
        swv_3a = brushes.get("sweep_val")
        # Left tuft (x = 0..17%, lush supple curves!) + Right lush sunlit cluster (x = 81..100%)
        tuft_3a = [
            # Left graceful sunlit curved tuft (10 blades, pronounced supple C-curve!)
            (-0.01, 1.05, 0.10, 0.42,  68.0, 11.2, 0),
            ( 0.02, 1.06, 0.14, 0.50,  62.0,  9.5, 1),
            ( 0.05, 1.05, 0.17, 0.58,  54.0,  7.8, 2),
            (-0.02, 0.96, 0.07, 0.34,  58.0, 10.6, 0),
            ( 0.03, 1.04, 0.12, 0.38,  66.0,  7.4, 2),
            ( 0.07, 1.06, 0.18, 0.66,  48.0,  8.0, 1),
            (-0.01, 0.88, 0.09, 0.28,  56.0,  8.6, 1),
            ( 0.01, 1.06, 0.06, 0.54,  48.0,  9.6, 0),
            ( 0.09, 1.06, 0.19, 0.74,  42.0,  6.8, 2),
            ( 0.04, 1.06, 0.13, 0.60,  52.0,  8.4, 2),
            # Right lush curved sunlit meadow tuft framing Amy's dark hair & sky (16 blades, strictly x >= 81%!)
            (0.86, 1.06, 0.80, 0.60, -56.0, 10.4, 0),
            (0.89, 1.06, 0.82, 0.44, -74.0, 11.8, 0),
            (0.92, 1.05, 0.84, 0.30, -82.0, 10.6, 1),
            (0.95, 1.06, 0.87, 0.20, -86.0, 12.0, 0),
            (0.98, 1.05, 0.90, 0.14, -84.0, 10.8, 1),
            (1.01, 1.04, 0.94, 0.10, -76.0, 12.6, 0),
            (0.88, 1.05, 0.85, 0.48, -62.0,  8.2, 2),
            (0.91, 1.06, 0.89, 0.36, -68.0,  9.0, 1),
            (0.94, 1.05, 0.93, 0.26, -72.0,  7.8, 2),
            (0.97, 1.05, 0.97, 0.18, -66.0,  9.4, 1),
            (1.00, 1.04, 1.01, 0.28, -58.0,  8.4, 2),
            (0.84, 1.06, 0.79, 0.72, -44.0,  7.6, 2),
            (0.93, 1.06, 0.84, 0.50, -64.0,  8.8, 2),
            (0.96, 1.05, 0.88, 0.36, -70.0,  7.6, 2),
            (1.02, 0.96, 0.93, 0.22, -70.0,  9.2, 1),
            (0.99, 1.06, 0.91, 0.44, -66.0,  8.0, 2),
        ]
        g_pal_3a = [(g_dk_3a, g_mid_3a), (g_mid_3a, g_lit_3a), (g_lit_3a, np.clip(g_lit_3a * 1.08, 0.05, 0.94))]
        for gi, (gx0f, gy0f, gx1f, gy1f, gsag, ghw, gtier) in enumerate(tuft_3a):
            c0_3, c1_3 = g_pal_3a[gtier]
            # Subtle 3-state paper boil only (scene is completely still!)
            b_jx = float(rng_3a.uniform(-0.8, 0.8)) * (b_state - 1) * 0.45
            b_jy = float(rng_3a.uniform(-0.8, 0.8)) * (b_state - 1) * 0.45
            bi_3 = gi % len(sw_3a)
            draw_curved_stroke(
                canvas,
                gx0f * W + b_jx, gy0f * H + b_jy,
                gx1f * W + b_jx, gy1f * H + b_jy,
                gsag, ghw, sw_3a[bi_3], c0_3.astype(np.float32), c1_3.astype(np.float32),
                0.94, val_mod_tex=(swv_3a[bi_3] if swv_3a is not None else None), val_strength=0.055,
            )

    if override_info is None and shot == "F3" and info.get("special_mode") == "f3b_hat_hold":
        draw_f3b_hat_and_skirt(
            canvas, W, H, cam_pos, cam_R, focal_mm, sensor_w_mm,
            sky, brushes, float(info.get("local_beat", 2.0)), b_state, b_pos_px,
            project_points, draw_curved_stroke, draw_stamp,
        )

    is_macro_frame = info.get("special_mode") in ("f5_petal_macro", "f6_ink_macro")
    all_floaters = []
    if params["enable_floaters"] and override_info is None:
        if floaters_24 is None and info_24 is not None:
            floaters_24 = get_floaters_for_info_24(info_24)
        all_floaters = (floaters_24 if floaters_24 is not None else get_floaters_for_frame(frame_idx)) or []

    def _draw_floater_list(fl_list):
        if not fl_list:
            return
        f_records = []
        for fl in fl_list:
            pc = fl["pos_curr"][None, :]
            pp = fl["pos_prev"][None, :]
            fx, fy, fz, _ = project_points(pc, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
            if fz[0] < 0.06:
                continue
            if fx[0] < -0.25 * W or fx[0] > 1.25 * W or fy[0] < -0.25 * H or fy[0] > 1.25 * H:
                continue
            ix = int(np.clip(round(float(fx[0])), 0, W - 1))
            iy = int(np.clip(round(float(fy[0])), 0, H - 1))
            if not fl.get("is_macro", False) and float(fz[0]) > float(depth[iy, ix]) + 0.25:
                continue

            px_f, py_f, pz_f, _ = project_points(pp, cam_pos, cam_R, focal_mm, sensor_w_mm, W, H)
            dvx = float(fx[0] - px_f[0]) if pz_f[0] > 0.05 else 0.0
            dvy = float(fy[0] - py_f[0]) if pz_f[0] > 0.05 else 0.0
            vboost = float(fl.get("vel_boost", 1.0))
            dvx *= vboost
            dvy *= vboost
            f_records.append((float(fz[0]), fl, float(fx[0]), float(fy[0]), dvx, dvy))

        f_records.sort(key=lambda r: (1 if r[1]["kind"] == "petal" else 0, -r[0]))

        night_k = float(np.clip((float(sky["ambient_mix"]) - 0.32) / 0.48, 0.0, 1.0))
        if sa >= 4:
            night_k = 1.0
        day_body = pal.MOON_BLUE.astype(np.float32)
        day_rim = (pal.MOON_BLUE * 0.65).astype(np.float32)
        ink_body = (day_body * (1.0 - night_k) + pal.INK_NIGHT_CORE * night_k).astype(np.float32)
        ink_rim = (day_rim * (1.0 - night_k) + pal.INK_NIGHT_RIM * night_k).astype(np.float32)
        ink_fade_max = 0.14 if night_k > 0.5 else 0.36

        # Round S4c/S9d: Crisp warm paper-white petals on F5; subtly cooled moonlit ivory on deep-night F6!
        pet_tint_k = (0.22 if shot == "F6" else 0.10) * sky["ambient_mix"]
        pet_col = (pal.FLOWER_WHITE * (1.0 - pet_tint_k) + sky["cloud_light"] * pet_tint_k).astype(np.float32)
        pet_shad = (pal.FLOWER_CORE * (1.0 - 0.14 * sky["ambient_mix"]) + sky["cloud_dark"] * (0.14 * sky["ambient_mix"])).astype(np.float32)

        ink_vars = brushes.get("ink_var", None)
        pet_vars = brushes.get("petal_var", None)
        has_ink_streak = ("ink_streak_alpha" in brushes)

        still_thresh = float(params.get("motion_cam_still_w_frac", 0.005))
        p_max_diam = float(params.get("motion_particle_max_diam_mul", 2.0))
        if info.get("special_mode") == "f6_freeze":
            still_w = 1.0
        else:
            still_w = float(1.0 - tm.smoothstep(still_thresh * 0.50, still_thresh * 2.60, cam_spd_w))

        for fz, fl, fx, fy, dvx, dvy in f_records:
            fid_h = int(fl["id"])
            rng_fl = np.random.default_rng(fid_h + b_state * 997)
            if params["enable_breathing"]:
                fx += float(rng_fl.uniform(-1.0, 1.0)) * b_pos_px * 1.15
                fy += float(rng_fl.uniform(-1.0, 1.0)) * b_pos_px * 1.15

            is_mac = bool(fl.get("is_macro", False))
            rad_px = float(fl["size_m"]) * f_px / max(fz, 0.08)
            if is_mac:
                rad_px = float(np.clip(rad_px, 0.10 * H, 0.26 * H))
            elif shot == "F6" and fl["kind"] == "ink":
                # Round S9d (Kills anti_08_starfield): bold painterly watercolor blot hierarchy (~11*s px far -> ~50*s px foreground!)
                rad_px = float(np.clip(rad_px * 1.18, 7.6 * s, 0.052 * H))
            elif shot == "F6" and fl["kind"] == "petal":
                rad_px = float(np.clip(rad_px, 6.5 * s, 0.036 * H))
            else:
                rad_px = float(np.clip(rad_px, 2.2 * s, 0.046 * H))

            bi = int(fl["brush_id"]) % 10
            vel_px = math.hypot(dvx, dvy)

            if fl["kind"] == "ink":
                c_b = pal.apply_aerial_perspective(ink_body, fz, sky, near_start=12.0, far_scale=65.0, max_fade=ink_fade_max).astype(np.float32)
                c_r = pal.apply_aerial_perspective(ink_rim, fz, sky, near_start=12.0, far_scale=65.0, max_fade=ink_fade_max).astype(np.float32)

                if is_mac and shot == "F6":
                    # Round S9b: Authentic crisp wet-on-dry bottled-ink watercolor macro blotch on cold-press paper (05-06b & 05-06c)!
                    # ZERO Gaussian outer glow/halo, ZERO symmetric bullseye spotlight — matches 05-05a / 05-06a brush DNA!
                    r_mac = rad_px * (1.02 if info.get("special_mode") == "f6_ink_macro" else 0.72)
                    pad_m = int(math.ceil(r_mac * 1.45)) + int(round(6 * s))
                    mx0 = max(0, int(math.floor(fx)) - pad_m)
                    mx1 = min(W, int(math.ceil(fx)) + pad_m)
                    my0 = max(0, int(math.floor(fy)) - pad_m)
                    my1 = min(H, int(math.ceil(fy)) + pad_m)
                    if mx1 > mx0 and my1 > my0:
                        myy, mxx = np.mgrid[my0:my1, mx0:mx1].astype(np.float32)
                        ca_i, sa_i = math.cos(fl["rot_rad"]), math.sin(fl["rot_rad"])
                        lx_m = ((mxx - fx) * ca_i + (myy - fy) * sa_i) / max(r_mac * 1.06, 1.0)
                        ly_m = (-(mxx - fx) * sa_i + (myy - fy) * ca_i) / max(r_mac * 0.96, 1.0)
                        ang_m = np.arctan2(ly_m, lx_m)
                        # Painterly faceted superellipse contour (matching house generate_ink_drop DNA, zero rubber amoeba!)
                        p_sup = 2.45
                        rad_sup = np.power(np.power(np.abs(lx_m), p_sup) + np.power(np.abs(ly_m), p_sup) + 1e-8, 1.0 / p_sup)
                        wob = (
                            1.0
                            + 0.072 * np.cos(ang_m * 2.0 + 0.4)
                            + 0.052 * np.sin(ang_m * 3.0 - 0.8 + b_state * 0.03)
                            + 0.036 * np.cos(ang_m * 4.0 + 1.2)
                            + 0.022 * np.sin(ang_m * 5.0 - 0.3)
                        )
                        # Real cold-press paper texture + real house ink_var watercolor swirl & granulation!
                        paper_p = get_paper_texture(H, W, state=b_state)[my0:my1, mx0:mx1]
                        uf_i = np.clip(0.5 * lx_m * 0.82 + 0.5, 0.0, 1.0)
                        vf_i = np.clip(0.5 * ly_m * 0.82 + 0.5, 0.0, 1.0)
                        swirl_v = _sample_bilinear(ink_vars[bi], uf_i, vf_i) if ink_vars is not None else np.zeros_like(lx_m)
                        # Crisp ~2.2*s px wet-on-dry paper-tooth edge (broken naturally by paper valleys — ZERO 13px halo!)
                        edge_tooth = 0.036 * paper_p + 0.028 * swirl_v
                        rm_px = (rad_sup / wob + edge_tooth - 0.96) * r_mac
                        a_m = np.clip((0.8 * s - rm_px) / (2.2 * s), 0.0, 1.0).astype(np.float32)

                        # Asymmetric bottled-ink pigment pooling: lighter translucent wash upper-left -> rich settled ultramarine lower-right!
                        r_n = np.clip(rad_sup / wob, 0.0, 1.15)
                        pool_grad = np.clip(0.50 + 0.42 * lx_m + 0.36 * ly_m + 0.24 * swirl_v, 0.0, 1.0)
                        # Crisp irregular capillary drying tide-line strictly INSIDE the wet-on-dry perimeter!
                        cap_bias = np.clip(0.45 + 0.55 * np.cos(ang_m - 0.9) + 0.30 * swirl_v, 0.12, 1.0)
                        cap_ring = np.exp(-(((r_n - 0.90) / 0.055) ** 2)) * cap_bias * 0.82
                        col_wash = np.array([0.440, 0.600, 0.915], dtype=np.float32)  # translucent pale cobalt showing paper tooth
                        col_mid  = np.array([0.275, 0.435, 0.820], dtype=np.float32)  # bottled cobalt body
                        col_pool = np.array([0.145, 0.270, 0.655], dtype=np.float32)  # dense settled ultramarine ink lobe
                        col_edge = np.array([0.095, 0.195, 0.515], dtype=np.float32)  # crisp capillary drying edge!
                        col_moon = np.array([0.555, 0.695, 0.945], dtype=np.float32)  # luminous moonlit ultramarine rim accent!

                        w_lo = np.clip((pool_grad - 0.22) / 0.48, 0.0, 1.0)[..., None]
                        w_hi = np.clip((pool_grad - 0.58) / 0.36, 0.0, 1.0)[..., None]
                        m_col = col_wash * (1.0 - w_lo) + col_mid * (w_lo * (1.0 - w_hi)) + col_pool * (w_lo * w_hi)
                        m_col = m_col * (1.0 - cap_ring[..., None]) + col_edge * cap_ring[..., None]
                        # Round 4: Subtle luminous moonlit ultramarine crescent along upper-left interior rim (zero outer halo!)
                        moon_dir = np.clip(np.cos(ang_m + 2.35), 0.0, 1.0)
                        moon_cres = np.exp(-(((r_n - 0.84) / 0.075) ** 2)) * (moon_dir ** 1.4) * 0.58
                        m_col = m_col * (1.0 - moon_cres[..., None]) + col_moon * moon_cres[..., None]
                        # Visible watercolor pigment granulation + cold-press paper valleys (ZERO uniform airbrush!)
                        gran_mod = 0.16 * swirl_v + 0.14 * paper_p * (1.0 - 0.45 * pool_grad)
                        m_col = np.clip(m_col * (1.0 + gran_mod[..., None]), 0.05, 0.94)
                        dst_m = canvas[my0:my1, mx0:mx1]
                        dst_m[:] = dst_m * (1.0 - a_m[..., None]) + m_col * a_m[..., None]
                    continue

                # Round S9d: Unified house-brush two-step painter for 05-06a & 05-06e:
                #   1) Individual speed-scaled, tilted dry-brush paint stroke tail via house broad_drag
                #      (slow hovering drifters get tiny subtle dabs; brisker weaving drops pull graceful tilted strokes!)
                #   2) Irregular rotated organic watercolor ink blot via house ink_alpha right at leading head
                use_streak = (
                    not is_mac and shot == "F6" and vel_px > 0.4 * s
                )
                if use_streak:
                    ux_b, uy_b = -dvx / (vel_px + 1e-5), -dvy / (vel_px + 1e-5)
                    ang_s = math.atan2(uy_b, ux_b)
                    v_boost_s = float(fl.get("vel_boost", 1.0))
                    rx_s = float(np.clip(rad_px * (0.42 + 0.64 * v_boost_s) + vel_px * 0.05, rad_px * 0.44, rad_px * 1.24))
                    ry_s = rad_px * 0.60
                    cx_s = fx + 0.66 * rx_s * ux_b
                    cy_s = fy + 0.66 * rx_s * uy_b
                    # Round 12: Soft moonlit-indigo atmospheric halo & feathered trailing ink bloom behind droplet
                    c_moon_halo = np.array([0.245, 0.380, 0.725], dtype=np.float32)
                    c_ult_bloom = np.array([0.330, 0.480, 0.845], dtype=np.float32)
                    draw_stamp(canvas, fx + 0.38 * rx_s * ux_b, fy + 0.38 * rx_s * uy_b,
                               rad_px * 1.55, rad_px * 1.18, ang_s,
                               broad_drag[bi], c_moon_halo,
                               edge_tex=None, col_edge=None, alpha_scale=0.22,
                               val_tex=None, val_strength=0.14)
                    tail_col = (0.72 * c_b + 0.16 * c_r + 0.12 * c_ult_bloom).astype(np.float32)
                    bd_v = broad_drag_vals[bi] if broad_drag_vals is not None else None
                    alp_t = float(np.clip((0.40 + 0.28 * v_boost_s) * (1.0 if rad_px >= 12.0 * s else 0.86), 0.34, 0.68))
                    draw_stamp(canvas, cx_s, cy_s, rx_s, ry_s, ang_s,
                               broad_drag[bi], tail_col,
                               edge_tex=None, col_edge=None, alpha_scale=alp_t,
                               val_tex=bd_v, val_strength=0.30)
                    # 2) Leading irregular organic watercolor ink blotch (matching 05-05a / static_05 hand-dabbed DNA!)
                    i_rng = np.random.default_rng(fid_h * 19 + 3)
                    asp_i = float(i_rng.uniform(0.90, 1.12))
                    v_t = ink_vars[bi] if ink_vars is not None else None
                    alp_d = 0.96 if rad_px >= 12.0 * s else 0.91
                    draw_stamp(canvas, fx, fy, rad_px * asp_i, rad_px / asp_i, fl["rot_rad"],
                               brushes["ink_alpha"][bi], c_b,
                               edge_tex=brushes["ink_edge"][bi], col_edge=c_r, alpha_scale=alp_d,
                               val_tex=v_t, val_strength=0.36)
                    # Round 4/12: Luminous moonlit ultramarine rim catchlight on upper-left crown of hero white-night drops
                    if rad_px >= 10.0 * s:
                        c_moon_rim = np.array([0.620, 0.740, 0.945], dtype=np.float32)
                        draw_stamp(
                            canvas,
                            fx - 0.22 * rad_px, fy - 0.22 * rad_px,
                            rad_px * 0.46, rad_px * 0.30, fl["rot_rad"] - 0.35,
                            brushes["ink_alpha"][bi], c_moon_rim,
                            alpha_scale=0.44, val_tex=v_t, val_strength=0.22,
                        )
                else:
                    if shot == "F5" and not is_mac:
                        rad_use = float(np.clip(rad_px * (1.40 if rad_px >= 9.0 * s else 1.18), 2.4 * s, 0.052 * H))
                    else:
                        rad_use = rad_px
                    rx_d, ry_d, ang_d = rad_use, rad_use, fl["rot_rad"]
                    if not is_mac and shot != "F6" and cam_spd_w > 0.015 and params["enable_motion_stretch"]:
                        cu, cv, cloc = eval_camera_field_at(fx, fy, m_prof, W, H, is_sky=False)
                        if cloc > 2.0 * s:
                            extra = min(max_tail_px * 0.45, rad_use * max_obj_frac * 0.65, cloc * 0.12)
                            rx_d = rad_use + extra
                            ry_d = rad_use * 0.94
                            ang_d = math.atan2(cv, cu)
                    v_t = ink_vars[bi] if ink_vars is not None else None
                    alp_d = 0.95 if (is_mac or rad_use >= 14.0 * s) else 0.88
                    draw_stamp(canvas, fx, fy, rx_d, ry_d, ang_d,
                               brushes["ink_alpha"][bi], c_b,
                               edge_tex=brushes["ink_edge"][bi], col_edge=c_r, alpha_scale=alp_d,
                               val_tex=v_t, val_strength=(0.40 if is_mac else 0.34))
            else:
                if is_mac and info.get("special_mode") == "f5_petal_macro":
                    # Round 9 + Round 45 (Cut 4): Sculpted botanical gouache macro white wildflower petal on 05-05b
                    # oriented as a broader graceful floating boat (~21.5 deg upward-right tilt, ~26% wider span)
                    # with gentle, hypnotic on-2s rotational drift + subtle macro push leading into 05-06a!
                    lf_5b = int(info.get("local_f24", 0))
                    hold_5b = float(lf_5b // 2)
                    push_5b = 1.0 + 0.028 * min(3.0, hold_5b)
                    drift_rot_5b = 0.032 * min(3.0, hold_5b)
                    L_mp = 0.320 * H * push_5b  # ~26% broader horizontal floating-boat span
                    W_mp = L_mp * 0.34
                    boat_ang_5b = math.radians(-21.5) + drift_rot_5b
                    _paint_macro_white_petal_procedural(
                        canvas, fx, fy, L_mp, W_mp, boat_ang_5b, brushes, s, b_state=b_state
                    )
                    continue

                v_t = pet_vars[bi] if pet_vars is not None else None
                # Round S4d/S9: Organic near-to-far size & slenderness variety per petal (ZERO trails on flowers!)
                p_rng = np.random.default_rng(fid_h * 31 + 7)
                p_len_mul = float(p_rng.uniform(1.18, 2.05))
                p_wid_mul = float(p_rng.uniform(0.62, 0.96))
                p_sz_jit = float(p_rng.uniform(0.76, 1.38)) if (shot in ("F5", "F6") and not is_mac) else 1.0
                rx_p = rad_px * p_len_mul * p_sz_jit
                ry_p = rad_px * p_wid_mul * p_sz_jit
                ang_p = fl["rot_rad"]
                if shot == "F6" and not is_mac:
                    # Round 12: Whisper-soft moonlit-periwinkle feathered halo around drifting white-night petals
                    c_pet_halo = np.array([0.305, 0.435, 0.760], dtype=np.float32)
                    draw_stamp(canvas, fx, fy, rx_p * 1.48, ry_p * 1.55, ang_p,
                               brushes["petal"][bi], c_pet_halo,
                               edge_tex=None, col_edge=None, alpha_scale=0.22,
                               val_tex=None, val_strength=0.10)
                elif shot == "F5" and not is_mac:
                    # Round 15: Delicate feathered twilight-ivory / pale-amber micro-glow around floating 05-05a petals
                    c_twi_outer = np.array([0.855, 0.745, 0.515], dtype=np.float32)
                    c_twi_inner = np.array([0.935, 0.885, 0.745], dtype=np.float32)
                    draw_stamp(canvas, fx, fy, rx_p * 1.85, ry_p * 1.95, ang_p,
                               brushes["petal"][bi], c_twi_outer,
                               edge_tex=None, col_edge=None, alpha_scale=0.18,
                               val_tex=None, val_strength=0.08)
                    draw_stamp(canvas, fx, fy, rx_p * 1.38, ry_p * 1.45, ang_p,
                               brushes["petal"][bi], c_twi_inner,
                               edge_tex=None, col_edge=None, alpha_scale=0.28,
                               val_tex=None, val_strength=0.10)
                draw_stamp(canvas, fx, fy, rx_p, ry_p, ang_p,
                           brushes["petal"][bi], pet_col,
                           edge_tex=None, col_edge=pet_shad, alpha_scale=0.98,
                           val_tex=v_t, val_strength=(0.24 if is_mac else 0.08))

    # Item 2: Draw F5a/F5d behind_grass drops/petals BEFORE upward framing grass so they visibly emerge from behind dark grass!
    behind_fl = [fl for fl in all_floaters if fl.get("behind_grass", False)]
    front_fl = [fl for fl in all_floaters if not fl.get("behind_grass", False)]
    _draw_floater_list(behind_fl)

    if use_upward_frame_grass:
        f2_roll_deg = 0.0
        if shot == "F2":
            if info.get("special_mode") == "f2_roll_accel":
                u_f2 = float(info.get("local_f24", 0)) / max(float(info.get("shot_len_24", 44)) - 1.0, 1.0)
                f2_roll_deg = 120.0 * (0.45 * u_f2 + 0.55 * u_f2 * u_f2)
            else:
                b_f2 = float(info.get("local_beat", 0.0))
                if b_f2 <= 3.0:
                    f2_roll_deg = 30.0 * (b_f2 / 3.0)
                else:
                    t_f2 = float(np.clip((b_f2 - 3.0) / 1.0, 0.0, 1.0))
                    f2_roll_deg = 30.0 + 90.0 * (t_f2 ** 1.85)
        draw_upward_framing_grass(
            canvas, W, H, sky, brushes, int(info.get("content_f12", frame_idx)), shot,
            roll_deg=f2_roll_deg, cam_field=m_prof, abstraction=eff_abstraction,
            b_state=b_state, b_pos_px=b_pos_px, sample_bilinear_fn=_sample_bilinear,
            shallow_rim=(info.get("special_mode") == "f5_sky_tail"),
        )

    _draw_floater_list(front_fl)

    # ==================================================================
    # PASS D: FINISHING LAYER (Paper texture + Unified Film Look, Section 7.2 #7)
    # ==================================================================
    return _finish_and_save_canvas(canvas, H, W, b_state, params, is_macro_frame, frame_idx, out_png)


def _finish_and_save_canvas(canvas, H, W, b_state, params, is_macro_frame, frame_idx, out_png):
    """Shared Pass D finishing pass: cold-press paper tooth, film look, cyan-AA guard & forbidden-color audit."""
    paper = get_paper_texture(H, W, state=b_state if params["enable_breathing"] else 0)
    p_str = params["paper_strength"] * (1.75 if is_macro_frame else 1.0)
    canvas = canvas * (1.0 + p_str * paper[..., None])
    canvas = canvas * (1.0 - 0.015) + pal.PAPER_COLOR[None, None, :] * 0.015

    lift = params["shadow_lift_blue"]
    moon_tint = (pal.MOON_BLUE * 0.38)[None, None, :]
    dark_w = np.clip(1.0 - np.max(canvas, axis=2, keepdims=True) * 2.2, 0.0, 1.0)
    canvas = canvas + dark_w * moon_tint * lift

    cap = params["highlight_cap"]
    canvas = np.where(canvas > 0.88, 0.88 + (cap - 0.88) * np.tanh((canvas - 0.88) / max(cap - 0.88, 0.04)), canvas)

    if params["film_grain_strength"] > 0.0:
        rng_g = np.random.default_rng(100003 + frame_idx * 7919)
        grain = rng_g.normal(0.0, params["film_grain_strength"], (H, W, 1)).astype(np.float32)
        canvas = canvas + grain

    canvas = np.clip(canvas, 0.035, 0.965)
    # Micro-guard: softly neutralize ONLY true forbidden cyan/teal AA pixels (hue in [144, 200] deg,
    # strictly matching palette.check_forbidden_colors — NEVER touching cobalt blue ink drops at hue ~223 deg!)
    _r, _g, _b = canvas[..., 0], canvas[..., 1], canvas[..., 2]
    _cmax = np.maximum(np.maximum(_r, _g), _b)
    _cmin = np.minimum(np.minimum(_r, _g), _b)
    _del = _cmax - _cmin
    _sat = np.where(_cmax > 1e-6, _del / (_cmax + 1e-6), 0.0)
    _hue = np.zeros_like(_cmax)
    _hm = _del > 1e-5
    _mr = _hm & (_cmax == _r)
    _mg = _hm & (_cmax == _g) & (~_mr)
    _mb = _hm & (~_mr) & (~_mg)
    _hue[_mr] = 60.0 * (((_g[_mr] - _b[_mr]) / _del[_mr]) % 6.0)
    _hue[_mg] = 60.0 * (((_b[_mg] - _r[_mg]) / _del[_mg]) + 2.0)
    _hue[_mb] = 60.0 * (((_r[_mb] - _g[_mb]) / _del[_mb]) + 4.0)
    _cyan_aa = (_sat > 0.15) & (_hue >= 144.0) & (_hue <= 200.0)
    if np.any(_cyan_aa):
        _lum = (0.299 * _r + 0.587 * _g + 0.114 * _b)[..., None]
        canvas[_cyan_aa] = canvas[_cyan_aa] * 0.45 + _lum[_cyan_aa] * 0.55
    audit = pal.check_forbidden_colors(canvas)

    img_u8 = np.clip(np.rint(canvas * 255.0), 0, 255).astype(np.uint8)
    if out_png:
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        Image.fromarray(img_u8).save(out_png)
    return img_u8, audit


def draw_flat_brush_cloud_slab(
    canvas,
    cx,
    cy,
    half_len,
    half_width,
    angle_rad,
    color_a,
    color_b=None,
    alpha=0.96,
    bevel_left=0.22,
    bevel_right=-0.22,
    rake_left=0.0,
    rake_right=0.0,
    taper_left=0.0,
    taper_right=0.0,
    aa_px=0.68,
    seed=1,
    mask=None,
    height_buf=None,
    height_add=0.0,
    alpha_out=None,
):
    """Round 84: Crisp flat-brush / chisel-tip gouache cloud slab with directional hog-bristle
    dry-brush rake terminations (笔锋) and minimal subpixel AA (<= 0.68px, ZERO Gaussian blur!).

    Models an authentic opaque flat-brush gouache stroke matching the reference paintings:
      - Straight/beveled parallelogram or trapezoid body with razor-crisp edges
      - Parallel 1D hog-bristle drag teeth along the stroke axis at dragged terminations
      - Subtle longitudinal bristle striation + cold-press paper tooth inside the stroke
      - Strictly deterministic in stroke-local coordinates (0.0 temporal boiling)
    """
    H, W = canvas.shape[:2]
    hl = max(float(half_len), 2.0)
    hw = max(float(half_width), 1.5)
    rl = max(float(rake_left), 0.0)
    rr = max(float(rake_right), 0.0)
    max_ext_u = hl * (1.0 + 0.75 * max(rl, rr)) + abs(float(bevel_left)) * hw + abs(float(bevel_right)) * hw + 4.0
    max_ext_v = hw * 1.18 + 4.0
    ca = math.cos(float(angle_rad))
    sa = math.sin(float(angle_rad))
    rad_x = abs(ca) * max_ext_u + abs(sa) * max_ext_v
    rad_y = abs(sa) * max_ext_u + abs(ca) * max_ext_v
    bx0 = max(0, int(math.floor(float(cx) - rad_x)))
    bx1 = min(W, int(math.ceil(float(cx) + rad_x)) + 1)
    by0 = max(0, int(math.floor(float(cy) - rad_y)))
    by1 = min(H, int(math.ceil(float(cy) + rad_y)) + 1)
    if bx1 <= bx0 + 1 or by1 <= by0 + 1:
        return

    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    dx = xx - float(cx)
    dy = yy - float(cy)
    u_px = dx * float(ca) + dy * float(sa)
    v_px = -dx * float(sa) + dy * float(ca)

    u_norm = u_px / hl
    v_norm = v_px / hw
    seed_f = float(seed) * 0.37 + 1.13

    # Subtle hand-drawn straightness variation along the brush sides (strictly <= 1.2% of width)
    hw_loc = hw * (
        1.0
        - float(taper_left) * np.clip(-u_norm, 0.0, 1.0)
        - float(taper_right) * np.clip(u_norm, 0.0, 1.0)
    )
    hw_loc = np.maximum(hw_loc, 1.2)
    v_wob = (0.011 * np.sin(u_norm * 4.1 + seed_f) + 0.007 * np.cos(u_norm * 8.3 - seed_f * 1.3)) * hw
    d_v_px = np.abs(v_px + v_wob) - hw_loc

    # Multi-scale organic hog-bristle clumps across brush width v_norm (coarse clumps + fine hairs, tapering at edges)
    edge_env = np.clip(1.0 - 0.55 * (v_norm * v_norm), 0.28, 1.0)
    b_r_wave = (
        0.44 * np.sin(v_norm * 7.5 + seed_f * 1.7)
        + 0.30 * np.cos(v_norm * 17.0 - seed_f * 2.3)
        + 0.16 * np.sin(v_norm * 33.0 + seed_f * 0.9)
        + 0.10 * np.cos(v_norm * 61.0 - seed_f * 1.4)
    ).astype(np.float32)
    bristle_r = np.clip((0.48 + 0.56 * b_r_wave) * edge_env, 0.0, 1.0)
    b_l_wave = (
        0.44 * np.sin(v_norm * 8.5 - seed_f * 1.3)
        + 0.30 * np.cos(v_norm * 19.0 + seed_f * 1.9)
        + 0.16 * np.sin(v_norm * 37.0 - seed_f * 0.7)
        + 0.10 * np.cos(v_norm * 59.0 + seed_f * 2.1)
    ).astype(np.float32)
    bristle_l = np.clip((0.48 + 0.56 * b_l_wave) * edge_env, 0.0, 1.0)

    # Chisel-tip beveled ends + directional dry-brush hog-bristle rake teeth
    u_end_r = hl + float(bevel_right) * v_px
    if rr > 1e-4:
        u_end_r = u_end_r + (rr * hl) * (np.power(bristle_r, 1.55) - 0.26)
    u_end_l = -hl + float(bevel_left) * v_px
    if rl > 1e-4:
        u_end_l = u_end_l - (rl * hl) * (np.power(bristle_l, 1.55) - 0.26)

    d_u_px = np.maximum(u_px - u_end_r, u_end_l - u_px)
    d_px = np.maximum(d_u_px, d_v_px)

    aa = max(float(aa_px), 0.35)
    a_slab = np.clip(0.5 - d_px / aa, 0.0, 1.0).astype(np.float32)

    # Crisp dry-brush thinning strictly in the bristle-rake tips (NO blur!)
    if rr > 1e-4:
        tip_r = np.clip((u_px - (hl * (1.0 - 0.28 * rr))) / max(rr * hl * 0.92, 2.0), 0.0, 1.0)
        a_slab = a_slab * np.clip(1.0 - 0.42 * tip_r * (1.0 - bristle_r), 0.18, 1.0)
    if rl > 1e-4:
        tip_l = np.clip(((-hl * (1.0 - 0.28 * rl)) - u_px) / max(rl * hl * 0.92, 2.0), 0.0, 1.0)
        a_slab = a_slab * np.clip(1.0 - 0.42 * tip_l * (1.0 - bristle_l), 0.18, 1.0)

    a_eff = (a_slab * float(alpha)).astype(np.float32)
    if mask is not None:
        a_eff = a_eff * mask[by0:by1, bx0:bx1].astype(np.float32)
    if not np.any(a_eff > 0.004):
        return

    ca_col = np.asarray(color_a, dtype=np.float32)
    if color_b is not None:
        cb_col = np.asarray(color_b, dtype=np.float32)
        t_v = np.clip(0.5 + 0.5 * v_norm, 0.0, 1.0)[..., None]
        col = ca_col[None, None, :] * (1.0 - t_v) + cb_col[None, None, :] * t_v
    else:
        col = np.broadcast_to(ca_col[None, None, :], (by1 - by0, bx1 - bx0, 3)).copy()

    # Subtle opaque gouache longitudinal bristle striation + cold-press paper tooth
    paper_t = (
        0.60 * np.sin(u_px * 0.42 + v_px * 0.31 + seed_f)
        + 0.40 * np.cos(u_px * 0.85 - v_px * 0.67 - seed_f * 0.7)
    ).astype(np.float32)
    tex_mod = (1.0 + 0.013 * b_r_wave + 0.011 * paper_t)[..., None]
    col = np.clip(col * tex_mod, 0.038, 0.962).astype(np.float32)

    roi = canvas[by0:by1, bx0:bx1]
    a3 = a_eff[..., None]
    roi[:] = roi * (1.0 - a3) + col * a3

    if height_buf is not None and height_add > 0.0:
        h_roi = height_buf[by0:by1, bx0:bx1]
        h_roi[:] = h_roi * (1.0 - 0.35 * a_eff) + float(height_add) * a_eff * (0.85 + 0.15 * bristle_r)
    if alpha_out is not None:
        alpha_out[by0:by1, bx0:bx1] = np.maximum(alpha_out[by0:by1, bx0:bx1], a_eff)


def draw_flat_brush_cloud_arc(
    canvas,
    ctr_x,
    ctr_y,
    r_mid,
    th_c,
    half_arc,
    half_width,
    color_a,
    color_b=None,
    alpha=0.96,
    bevel_left=0.22,
    bevel_right=-0.22,
    rake_left=0.28,
    rake_right=0.34,
    aa_px=0.68,
    seed=1,
):
    """Round 84: Curved-arc flat-brush gouache cloud slab for rolling sky (`05-02`).

    Follows a circular arc around `(ctr_x, ctr_y)` with razor-crisp subpixel AA (`<= 0.68px`),
    angular chisel-tip bevels, and tangential dry-brush hog-bristle rake terminations (笔锋),
    matching `reference/static_02_rolling_sky.jpg` with ZERO temporal boiling.
    """
    H, W = canvas.shape[:2]
    rm = max(float(r_mid), 8.0)
    hw = max(float(half_width), 2.0)
    ha = max(float(half_arc), 0.06)
    rl = max(float(rake_left), 0.0)
    rr = max(float(rake_right), 0.0)

    r_min_b = max(2.0, rm - hw * 1.25 - 4.0)
    r_max_b = rm + hw * 1.25 + 4.0
    ang_pad = ha * (1.0 + 0.72 * max(rl, rr)) + (abs(bevel_left) + abs(bevel_right)) * (hw / rm) + 0.08
    sample_angs = np.linspace(float(th_c) - ang_pad, float(th_c) + ang_pad, 13)
    pts_x, pts_y = [], []
    for sa_v in sample_angs:
        cv, sv = math.cos(float(sa_v)), math.sin(float(sa_v))
        pts_x.extend((ctr_x + r_min_b * cv, ctr_x + r_max_b * cv))
        pts_y.extend((ctr_y + r_min_b * sv, ctr_y + r_max_b * sv))
    bx0 = max(0, int(math.floor(min(pts_x))) - 2)
    bx1 = min(W, int(math.ceil(max(pts_x))) + 2)
    by0 = max(0, int(math.floor(min(pts_y))) - 2)
    by1 = min(H, int(math.ceil(max(pts_y))) + 2)
    if bx1 <= bx0 + 1 or by1 <= by0 + 1:
        return

    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    dx = xx - float(ctr_x)
    dy = yy - float(ctr_y)
    r_pix = np.sqrt(dx * dx + dy * dy + 1e-4)
    th_pix = np.arctan2(dy, dx)
    dth = np.arctan2(np.sin(th_pix - float(th_c)), np.cos(th_pix - float(th_c)))

    u_px = dth * rm
    v_px = r_pix - rm
    hl = ha * rm
    u_norm = u_px / max(hl, 2.0)
    v_norm = v_px / hw
    seed_f = float(seed) * 0.41 + 0.73

    v_wob = (0.012 * np.sin(u_norm * 4.5 + seed_f) + 0.008 * np.cos(u_norm * 8.9 - seed_f * 1.1)) * hw
    d_v_px = np.abs(v_px + v_wob) - hw

    edge_env = np.clip(1.0 - 0.55 * (v_norm * v_norm), 0.28, 1.0)
    b_r_wave = (
        0.44 * np.sin(v_norm * 7.5 + seed_f * 1.7)
        + 0.30 * np.cos(v_norm * 17.0 - seed_f * 2.3)
        + 0.16 * np.sin(v_norm * 33.0 + seed_f * 0.9)
        + 0.10 * np.cos(v_norm * 61.0 - seed_f * 1.4)
    ).astype(np.float32)
    bristle_r = np.clip((0.48 + 0.56 * b_r_wave) * edge_env, 0.0, 1.0)
    b_l_wave = (
        0.44 * np.sin(v_norm * 8.5 - seed_f * 1.3)
        + 0.30 * np.cos(v_norm * 19.0 + seed_f * 1.9)
        + 0.16 * np.sin(v_norm * 37.0 - seed_f * 0.7)
        + 0.10 * np.cos(v_norm * 59.0 + seed_f * 2.1)
    ).astype(np.float32)
    bristle_l = np.clip((0.48 + 0.56 * b_l_wave) * edge_env, 0.0, 1.0)

    u_end_r = hl + float(bevel_right) * v_px
    if rr > 1e-4:
        u_end_r = u_end_r + (rr * hl) * (np.power(bristle_r, 1.55) - 0.26)
    u_end_l = -hl + float(bevel_left) * v_px
    if rl > 1e-4:
        u_end_l = u_end_l - (rl * hl) * (np.power(bristle_l, 1.55) - 0.26)

    d_u_px = np.maximum(u_px - u_end_r, u_end_l - u_px)
    d_px = np.maximum(d_u_px, d_v_px)

    aa = max(float(aa_px), 0.35)
    a_slab = np.clip(0.5 - d_px / aa, 0.0, 1.0).astype(np.float32)
    if rr > 1e-4:
        tip_r = np.clip((u_px - (hl * (1.0 - 0.28 * rr))) / max(rr * hl * 0.92, 2.0), 0.0, 1.0)
        a_slab = a_slab * np.clip(1.0 - 0.40 * tip_r * (1.0 - bristle_r), 0.20, 1.0)
    if rl > 1e-4:
        tip_l = np.clip(((-hl * (1.0 - 0.28 * rl)) - u_px) / max(rl * hl * 0.92, 2.0), 0.0, 1.0)
        a_slab = a_slab * np.clip(1.0 - 0.40 * tip_l * (1.0 - bristle_l), 0.20, 1.0)

    a_eff = (a_slab * float(alpha)).astype(np.float32)
    if not np.any(a_eff > 0.004):
        return

    ca_col = np.asarray(color_a, dtype=np.float32)
    if color_b is not None:
        cb_col = np.asarray(color_b, dtype=np.float32)
        t_v = np.clip(0.5 + 0.5 * v_norm, 0.0, 1.0)[..., None]
        col = ca_col[None, None, :] * (1.0 - t_v) + cb_col[None, None, :] * t_v
    else:
        col = np.broadcast_to(ca_col[None, None, :], (by1 - by0, bx1 - bx0, 3)).copy()

    paper_t = (
        0.60 * np.sin(u_px * 0.42 + v_px * 0.31 + seed_f)
        + 0.40 * np.cos(u_px * 0.85 - v_px * 0.67 - seed_f * 0.7)
    ).astype(np.float32)
    tex_mod = (1.0 + 0.013 * b_r_wave + 0.011 * paper_t)[..., None]
    col = np.clip(col * tex_mod, 0.038, 0.962).astype(np.float32)

    roi = canvas[by0:by1, bx0:bx1]
    a3 = a_eff[..., None]
    roi[:] = roi * (1.0 - a3) + col * a3


def _draw_tapered_gouache_dab(
    canvas,
    cx,
    cy,
    half_len,
    half_width,
    angle_rad,
    color_a,
    color_b=None,
    alpha=0.92,
    curve_sag=0.14,
    taper_left=0.35,
    taper_right=0.45,
    rake_left=0.22,
    rake_right=0.36,
    aa_px=0.74,
    seed=1,
    mask=None,
    height_buf=None,
    height_add=0.0,
    alpha_out=None,
):
    """Round 85: Curved, organically tapered flat-brush gouache dab with directional hog-bristle
    dry-brush drag terminations (笔锋) and crisp subpixel AA (<= 0.85px, ZERO Gaussian blur,
    ZERO straight rectangular plank edges!).
    """
    H, W = canvas.shape[:2]
    hl = max(float(half_len), 2.5)
    hw = max(float(half_width), 1.6)
    rl = max(float(rake_left), 0.0)
    rr = max(float(rake_right), 0.0)
    sag_px = float(curve_sag) * hl
    max_ext_u = hl * (1.0 + 0.65 * max(rl, rr)) + 4.0
    max_ext_v = hw * 1.35 + abs(sag_px) + 4.0
    ca = math.cos(float(angle_rad))
    sa = math.sin(float(angle_rad))
    rad_x = abs(ca) * max_ext_u + abs(sa) * max_ext_v
    rad_y = abs(sa) * max_ext_u + abs(ca) * max_ext_v
    bx0 = max(0, int(math.floor(float(cx) - rad_x)))
    bx1 = min(W, int(math.ceil(float(cx) + rad_x)) + 1)
    by0 = max(0, int(math.floor(float(cy) - rad_y)))
    by1 = min(H, int(math.ceil(float(cy) + rad_y)) + 1)
    if bx1 <= bx0 + 1 or by1 <= by0 + 1:
        return

    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    dx = xx - float(cx)
    dy = yy - float(cy)
    u_px = dx * float(ca) + dy * float(sa)
    v_px = -dx * float(sa) + dy * float(ca)

    u_norm = u_px / hl
    # Smooth quadratic arc bend along stroke length so dabs wrap organically around cumulus domes
    u_cl = np.clip(u_norm, -1.25, 1.25)
    v_curved = v_px - sag_px * (1.0 - u_cl * u_cl)
    seed_f = float(seed) * 0.43 + 1.37

    # Rounded, organically tapering brush profile (full belly tapering smoothly toward ends — zero 90-deg corners!)
    u_sq = np.clip(u_norm * u_norm, 0.0, 1.4)
    belly_env = np.sqrt(np.clip(1.0 - 0.58 * u_sq, 0.08, 1.0))
    taper_asym = (
        1.0
        - float(taper_left) * np.clip(-u_norm, 0.0, 1.0) ** 1.35
        - float(taper_right) * np.clip(u_norm, 0.0, 1.0) ** 1.35
    )
    hw_loc = np.maximum(hw * belly_env * np.clip(taper_asym, 0.22, 1.15), 1.0)
    v_wob = (
        0.045 * np.sin(u_norm * 4.8 + seed_f)
        + 0.025 * np.cos(u_norm * 9.7 - seed_f * 1.4)
    ) * hw
    v_norm = (v_curved + v_wob) / np.maximum(hw_loc, 1.0)

    # Hog-bristle rake clumps across brush width
    edge_env = np.clip(1.0 - 0.48 * (v_norm * v_norm), 0.25, 1.0)
    b_wave = (
        0.44 * np.sin(v_norm * 8.2 + seed_f * 1.9)
        + 0.30 * np.cos(v_norm * 17.5 - seed_f * 2.1)
        + 0.16 * np.sin(v_norm * 31.0 + seed_f * 0.8)
        + 0.10 * np.cos(v_norm * 53.0 - seed_f * 1.3)
    ).astype(np.float32)
    bristle = np.clip((0.50 + 0.54 * b_wave) * edge_env, 0.0, 1.0)

    # Smooth rounded chisel-tip ends + directional dry-brush hog-bristle drag teeth
    v_round = 0.24 * (v_norm * v_norm)
    u_end_r = hl * (1.0 - v_round) + (rr * hl) * (np.power(bristle, 1.50) - 0.28)
    u_end_l = -hl * (1.0 - v_round) - (rl * hl) * (np.power(bristle, 1.50) - 0.28)

    d_v_px = np.abs(v_curved + v_wob) - hw_loc
    d_u_px = np.maximum(u_px - u_end_r, u_end_l - u_px)
    # Smooth-max corner rounding (eliminates 90-degree rectangular corners while staying crisp!)
    k_c = max(1.8, min(hw * 0.34, 6.0))
    h_c = np.clip(0.5 + 0.5 * (d_u_px - d_v_px) / k_c, 0.0, 1.0)
    d_px = d_u_px * h_c + d_v_px * (1.0 - h_c) + k_c * h_c * (1.0 - h_c)

    aa = max(float(aa_px), 0.40)
    a_dab = np.clip(0.5 - d_px / aa, 0.0, 1.0).astype(np.float32)

    # Dry-brush bristle break-up near dragged terminations (zero blur)
    if rr > 1e-4:
        tip_r = np.clip((u_px - (hl * (1.0 - 0.32 * rr))) / max(rr * hl * 0.95, 2.0), 0.0, 1.0)
        a_dab = a_dab * np.clip(1.0 - 0.46 * tip_r * (1.0 - bristle), 0.14, 1.0)
    if rl > 1e-4:
        tip_l = np.clip(((-hl * (1.0 - 0.32 * rl)) - u_px) / max(rl * hl * 0.95, 2.0), 0.0, 1.0)
        a_dab = a_dab * np.clip(1.0 - 0.46 * tip_l * (1.0 - bristle), 0.14, 1.0)

    a_eff = (a_dab * float(alpha)).astype(np.float32)
    if mask is not None:
        a_eff = a_eff * mask[by0:by1, bx0:bx1].astype(np.float32)
    if not np.any(a_eff > 0.004):
        return

    ca_col = np.asarray(color_a, dtype=np.float32)
    if color_b is not None:
        cb_col = np.asarray(color_b, dtype=np.float32)
        t_v = np.clip(0.5 + 0.48 * v_norm, 0.0, 1.0)[..., None]
        col = ca_col[None, None, :] * (1.0 - t_v) + cb_col[None, None, :] * t_v
    else:
        col = np.broadcast_to(ca_col[None, None, :], (by1 - by0, bx1 - bx0, 3)).copy()

    paper_t = (
        0.58 * np.sin(u_px * 0.38 + v_px * 0.29 + seed_f)
        + 0.42 * np.cos(u_px * 0.79 - v_px * 0.63 - seed_f * 0.7)
    ).astype(np.float32)
    tex_mod = (1.0 + 0.014 * b_wave + 0.011 * paper_t)[..., None]
    col = np.clip(col * tex_mod, 0.038, 0.962).astype(np.float32)

    roi = canvas[by0:by1, bx0:bx1]
    a3 = a_eff[..., None]
    roi[:] = roi * (1.0 - a3) + col * a3

    if height_buf is not None and height_add > 0.0:
        h_roi = height_buf[by0:by1, bx0:bx1]
        h_roi[:] = h_roi * (1.0 - 0.32 * a_eff) + float(height_add) * a_eff * (0.84 + 0.16 * bristle)
    if alpha_out is not None:
        alpha_out[by0:by1, bx0:bx1] = np.maximum(alpha_out[by0:by1, bx0:bx1], a_eff)


def draw_sculpted_gouache_cumulus_mass(
    canvas,
    lobes,
    sun_dir=(-0.62, -0.78),
    c_shadow_deep=(0.486, 0.576, 0.710),
    c_halftone=(0.735, 0.788, 0.868),
    c_body_cream=(0.945, 0.928, 0.876),
    c_rim_ivory=(0.962, 0.952, 0.888),
    aa_px=0.72,
    alpha=0.97,
    base_y=None,
    base_slope=0.0,
    base_undulate_px=6.0,
    wisp_tails=None,
    seed=1,
    mask=None,
    height_buf=None,
    height_add=0.0,
    alpha_out=None,
    contour_dabs=True,
    internal_dabs=True,
    stroke_scale=1.0,
    crevice_ao_strength=0.22,
    shadow_facet_contrast=1.0,
    base_tangent_dabs=False,
    shadow_bias=0.0,
    shadow_safe_contour_dabs=False,
):
    """Round 85: Volumetric Painterly Cumulus Gouache Engine (ZERO Gaussian blur, ZERO straight planks!).

    Renders coherent, billowing 3D cumulus formations in 4 authentic gouache passes:
      1. Organic Multi-Lobe Cumulus Silhouette: Smooth-min merged billowing domes with organic
         angular lobe faceting and optional undulating condensation-level base.
      2. 4-Tier Internal Volumetric Value Modeling:
           - Tier 1: Deep cool periwinkle-slate core shadow (`#7C93B5`-`#8A9FC0`) in shadow
             undersides and inner crevices between domes.
           - Tier 2: Mid cool lavender-grey halftone (`#B6C5DB`-`#C5D0E1`) on curved transition planes.
           - Tier 3: Warm pale-cream gouache midtone (`#EFECE0`-`#F5F0DF`) forming the main lit body.
           - Tier 4: Bright sunlit warm ivory-gold rim crests (`#FFFBE8`-`#FFF5D6`) capping upper crowns.
      3. Varied-Angle Contour-Following Gouache Brushstrokes (`笔锋`): Overlapping tilted, slightly
         curved/tapered flat-brush dabs along both internal plane breaks and outer dome contours
         (angles varying organically +-15-45 deg with dry-brush hog-bristle drag terminations).
      4. Crisp Painterly Edge Discipline: Subpixel AA (`<= 0.85px`, zero Gaussian mist-blur) +
         optional tapered dry-brush wisps with subtle sky bleed.

    Each entry in `lobes` is a tuple:
      `(cx, cy, rx, ry, angle_rad)` or `(cx, cy, rx, ry, angle_rad, sun_bias)`.
    """
    if not lobes:
        return
    H, W = canvas.shape[:2]

    # Normalize sun vector (points TOWARD sun in screen space)
    sdx, sdy = float(sun_dir[0]), float(sun_dir[1])
    sd_len = math.hypot(sdx, sdy)
    if sd_len < 1e-6:
        sdx, sdy = -0.62, -0.78
    else:
        sdx, sdy = sdx / sd_len, sdy / sd_len

    parsed_lobes = []
    min_x, max_x = 1e9, -1e9
    min_y, max_y = 1e9, -1e9
    sum_r = 0.0
    for li, lob in enumerate(lobes):
        cx_l = float(lob[0])
        cy_l = float(lob[1])
        rx_l = max(float(lob[2]), 4.0)
        ry_l = max(float(lob[3]), 4.0)
        ang_l = float(lob[4]) if len(lob) >= 5 else 0.0
        sb_l = float(lob[5]) if len(lob) >= 6 else 0.0
        parsed_lobes.append((cx_l, cy_l, rx_l, ry_l, ang_l, sb_l))
        rmax_l = max(rx_l, ry_l) * 1.24 + 8.0
        min_x = min(min_x, cx_l - rmax_l)
        max_x = max(max_x, cx_l + rmax_l)
        min_y = min(min_y, cy_l - rmax_l)
        max_y = max(max_y, cy_l + rmax_l)
        sum_r += 0.5 * (rx_l + ry_l)

    avg_r = sum_r / float(len(parsed_lobes))
    bx0 = max(0, int(math.floor(min_x)))
    bx1 = min(W, int(math.ceil(max_x)) + 1)
    by0 = max(0, int(math.floor(min_y)))
    by1 = min(H, int(math.ceil(max_y)) + 1)
    if bx1 <= bx0 + 2 or by1 <= by0 + 2:
        return

    bh = by1 - by0
    bw = bx1 - bx0
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)

    # Pass 1: Smooth-min organic multi-lobe cumulus SDF + 3D dome volumetric shading field
    k_smin = max(4.0, min(avg_r * 0.34, 24.0))
    sdf = np.full((bh, bw), 1e5, dtype=np.float32)
    h_max = np.zeros((bh, bw), dtype=np.float32)
    h_sum = np.zeros((bh, bw), dtype=np.float32)
    lit_num = np.zeros((bh, bw), dtype=np.float32)
    lit_den = np.full((bh, bw), 1e-4, dtype=np.float32)

    cx_mean = sum(p[0] for p in parsed_lobes) / float(len(parsed_lobes))
    cy_mean = sum(p[1] for p in parsed_lobes) / float(len(parsed_lobes))
    seed_f = float(seed) * 0.53 + 2.11

    for li, (cx_l, cy_l, rx_l, ry_l, ang_l, sb_l) in enumerate(parsed_lobes):
        ca_l = math.cos(ang_l)
        sa_l = math.sin(ang_l)
        dx = xx - cx_l
        dy = yy - cy_l
        lx = (dx * ca_l + dy * sa_l) / rx_l
        ly = (-dx * sa_l + dy * ca_l) / ry_l

        # Organic billowing cumulus lobe faceting (never a mechanical circle or straight box!)
        phi = np.arctan2(ly, lx)
        ph_s = seed_f + li * 2.37
        rad_mod = (
            1.0
            + 0.085 * np.sin(3.0 * phi + ph_s)
            + 0.052 * np.cos(5.0 * phi - ph_s * 1.3)
            + 0.026 * np.sin(7.0 * phi + ph_s * 0.7)
        ).astype(np.float32)
        rho = np.sqrt(lx * lx + ly * ly + 1e-5) / rad_mod
        r_eff = math.sqrt(rx_l * ry_l)
        d_i = (rho - 1.0) * r_eff

        # Polynomial smooth-min union merges adjacent domes seamlessly while keeping billowing silhouette
        h_sm = np.clip(0.5 + 0.5 * (sdf - d_i) / k_smin, 0.0, 1.0)
        sdf = sdf * (1.0 - h_sm) + d_i * h_sm - k_smin * h_sm * (1.0 - h_sm)

        # Volumetric hemisphere dome contribution for 4-tier internal shading & crevice occlusion
        dome_h = np.sqrt(np.clip(1.0 - np.minimum(rho * rho, 1.0), 0.0, 1.0)).astype(np.float32)
        w_l = np.exp(-1.45 * np.minimum(rho * rho, 4.0)).astype(np.float32) * (r_eff / max(avg_r, 1.0))

        # Per-lobe sun-facing dot product (upper/sun-side crowns bright, lower/anti-sun undersides shaded)
        nx_l = dx / max(rx_l, 1.0)
        ny_l = dy / max(ry_l, 1.0)
        sun_dot = (nx_l * sdx + ny_l * sdy) * 0.56 + 0.24 * dome_h + sb_l
        lit_l = np.clip(0.54 + 0.44 * sun_dot, 0.0, 1.0)

        h_max = np.maximum(h_max, dome_h)
        h_sum = h_sum + dome_h
        lit_num = lit_num + lit_l * w_l
        lit_den = lit_den + w_l

    # Optional undulating slightly flattened cumulus condensation base (never a straight ruler!)
    if base_y is not None:
        bx_rel = xx - cx_mean
        undul = (
            float(base_undulate_px) * 0.62 * np.sin(bx_rel * 0.028 + seed_f)
            + float(base_undulate_px) * 0.38 * np.cos(bx_rel * 0.064 - seed_f * 1.2)
        ).astype(np.float32)
        y_base_loc = float(base_y) + float(base_slope) * bx_rel + undul
        d_base = yy - y_base_loc
        k_b = max(4.0, min(avg_r * 0.24, 14.0))
        hb = np.clip(0.5 + 0.5 * (d_base - sdf) / k_b, 0.0, 1.0)
        sdf = d_base * hb + sdf * (1.0 - hb) + k_b * hb * (1.0 - hb)

    # Organic cold-press paper & hog-bristle micro-undulation at the silhouette edge (<= 1.4px, zero blur)
    edge_tooth = (
        0.55 * np.sin(xx * 0.26 + yy * 0.19 + seed_f)
        + 0.45 * np.cos(xx * 0.53 - yy * 0.41 - seed_f * 0.9)
    ).astype(np.float32)
    sdf_textured = sdf + edge_tooth * 0.72

    aa = max(float(aa_px), 0.40)
    a_sil = np.clip(0.5 - sdf_textured / aa, 0.0, 1.0).astype(np.float32)
    a_base = (a_sil * float(alpha)).astype(np.float32)
    if mask is not None:
        a_base = a_base * mask[by0:by1, bx0:bx1].astype(np.float32)
    if not np.any(a_base > 0.005):
        return

    # Pass 2: 4-Tier Volumetric Value Modeling across the coherent cumulus mass
    # Combine per-lobe illumination + global cloud sun-gradient + inner dome-crevice ambient occlusion
    global_sun = ((xx - cx_mean) * sdx + (yy - cy_mean) * sdy) / max(avg_r * 2.6, 12.0)
    crevice_ao = np.clip((h_sum - h_max) * float(crevice_ao_strength), 0.0, 0.26)
    # Sunlit outer crown rim boost strictly on sun-facing exterior edge
    rim_band = np.clip((-sdf) / max(avg_r * 0.36, 6.0), 0.0, 1.0)
    rim_boost = (1.0 - rim_band) * np.clip(global_sun + 0.42, 0.0, 1.0) * 0.20
    # Painterly gouache brushwork plane texture inside the volume (breaks up any flat digital gradient!)
    brush_plane_mod = (
        0.048 * np.sin((xx * 0.055 - yy * 0.038) + seed_f * 1.4)
        + 0.034 * np.cos((xx * 0.095 + yy * 0.072) - seed_f * 0.8)
    ).astype(np.float32)

    lit_val = np.clip(
        (lit_num / lit_den) * 0.66
        + (0.52 + 0.36 * global_sun) * 0.34
        + rim_boost
        - crevice_ao
        + brush_plane_mod,
        0.0,
        1.0,
    ).astype(np.float32)

    # Extra shadow darkening along the lower/base underside of the cumulus cloud
    if base_y is not None:
        bx_rel = xx - cx_mean
        y_base_loc = float(base_y) + float(base_slope) * bx_rel
        near_base = np.clip(1.0 - np.maximum(y_base_loc - yy, 0.0) / max(avg_r * 0.65, 10.0), 0.0, 1.0)
        lit_val = np.clip(lit_val - 0.30 * near_base, 0.0, 1.0)

    # Round 86/87 opt-in directional shadow facet contrast & bias (defaults 1.0 / 0.0 = exact Round 85 baseline!)
    sb_shift = float(shadow_bias)
    if abs(sb_shift) > 1e-4:
        lit_val = np.clip(lit_val - sb_shift, 0.0, 1.0).astype(np.float32)
    sfc = float(shadow_facet_contrast)
    if abs(sfc - 1.0) > 1e-4:
        lit_val = np.clip(0.56 + (lit_val - 0.56) * sfc, 0.0, 1.0).astype(np.float32)

    c0 = np.asarray(c_shadow_deep, dtype=np.float32)
    c1 = np.asarray(c_halftone, dtype=np.float32)
    c2 = np.asarray(c_body_cream, dtype=np.float32)
    c3 = np.asarray(c_rim_ivory, dtype=np.float32)

    # Smooth-stepped 4-tier gouache value planes (crisp painterly plane breaks, zero muddy airbrush!)
    def _sstep(v, e0, e1):
        t = np.clip((v - e0) / max(e1 - e0, 1e-4), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    t1 = _sstep(lit_val, 0.22, 0.36)[..., None]
    t2 = _sstep(lit_val, 0.44, 0.58)[..., None]
    t3 = _sstep(lit_val, 0.72, 0.84)[..., None]

    col_vol = c0[None, None, :] * (1.0 - t1) + c1[None, None, :] * t1
    col_vol = col_vol * (1.0 - t2) + c2[None, None, :] * t2
    col_vol = col_vol * (1.0 - t3) + c3[None, None, :] * t3

    # Subtle cold-press gouache paper tooth inside the base volume
    col_vol = np.clip(col_vol * (1.0 + 0.012 * edge_tooth)[..., None], 0.038, 0.962).astype(np.float32)

    roi = canvas[by0:by1, bx0:bx1]
    a3 = a_base[..., None]
    roi[:] = roi * (1.0 - a3) + col_vol * a3

    if height_buf is not None and height_add > 0.0:
        h_roi = height_buf[by0:by1, bx0:bx1]
        h_roi[:] = h_roi * (1.0 - 0.35 * a_base) + float(height_add) * a_base * (0.72 + 0.28 * lit_val)
    if alpha_out is not None:
        alpha_out[by0:by1, bx0:bx1] = np.maximum(alpha_out[by0:by1, bx0:bx1], a_base)

    # Pass 3: Varied-Angle Contour-Following Gouache Brushstrokes (笔锋)
    # Sculpt BOTH internal light/shadow plane transitions AND outer dome contours with tilted,
    # slightly curved/tapered flat-brush gouache dabs (angles varying organically +-15-45 deg!).
    rng = np.random.default_rng(int(seed) * 131 + 8501)
    ss = float(stroke_scale)

    # Restrict internal sculpting dabs cleanly inside the coherent silhouette (+ slight organic edge overlap)
    sil_inner_mask = np.zeros((H, W), dtype=np.float32)
    sil_inner_mask[by0:by1, bx0:bx1] = np.clip(0.5 - (sdf_textured - 1.5) / max(aa * 1.4, 0.8), 0.0, 1.0)
    if mask is not None:
        sil_inner_mask[by0:by1, bx0:bx1] *= mask[by0:by1, bx0:bx1].astype(np.float32)

    # Round 86 opt-in base-tangent dab orientation & clean shelf clipping (eliminates downward white teeth!)
    use_base_tan = bool(base_tangent_dabs) and (base_y is not None)
    base_ang = math.atan(float(base_slope)) if use_base_tan else 0.0
    crown_mask = mask
    if use_base_tan:
        base_shelf_mask = np.zeros((H, W), dtype=np.float32)
        bx_rel_m = xx - cx_mean
        undul_m = (
            float(base_undulate_px) * 0.62 * np.sin(bx_rel_m * 0.028 + seed_f)
            + float(base_undulate_px) * 0.38 * np.cos(bx_rel_m * 0.064 - seed_f * 1.2)
        ).astype(np.float32)
        y_base_m = float(base_y) + float(base_slope) * bx_rel_m + undul_m
        above_base = np.clip((y_base_m - 1.5 - yy) / max(aa * 2.2, 1.5), 0.0, 1.0).astype(np.float32)
        base_shelf_mask[by0:by1, bx0:bx1] = above_base
        if mask is not None:
            base_shelf_mask[by0:by1, bx0:bx1] *= mask[by0:by1, bx0:bx1].astype(np.float32)
        crown_mask = base_shelf_mask

    sh_alpha_boost = 0.84 if sfc > 1.15 else 0.72
    sh_sb_thresh = 0.10 if sfc > 1.15 else 0.05

    if internal_dabs:
        for li, (cx_l, cy_l, rx_l, ry_l, ang_l, sb_l) in enumerate(parsed_lobes):
            r_l = 0.5 * (rx_l + ry_l)
            y_base_l = (float(base_y) + float(base_slope) * (cx_l - cx_mean)) if use_base_tan else 1e9
            near_shelf_l = use_base_tan and (cy_l > y_base_l - max(avg_r * 0.58, 16.0))

            # 3a) Shadow-side crevice & underside sculpting dab (deep periwinkle + halftone)
            if near_shelf_l:
                sh_ang = base_ang + float(rng.uniform(-0.16, 0.16))
            else:
                sh_ang = math.atan2(-sdy, -sdx) + math.pi * 0.5 + float(rng.uniform(-0.52, 0.52))
            sh_x = cx_l - sdx * rx_l * float(rng.uniform(0.32, 0.56))
            sh_y = cy_l - sdy * ry_l * float(rng.uniform(0.32, 0.56))
            _draw_tapered_gouache_dab(
                canvas, sh_x, sh_y,
                r_l * float(rng.uniform(0.42, 0.64)) * ss,
                r_l * float(rng.uniform(0.18, 0.28)) * ss,
                sh_ang,
                c0 if sb_l <= sh_sb_thresh else c1, c1,
                alpha=sh_alpha_boost * float(alpha),
                curve_sag=float(rng.uniform(-0.08, 0.08)) if near_shelf_l else float(rng.uniform(-0.20, 0.20)),
                taper_left=0.35, taper_right=0.42,
                rake_left=0.22, rake_right=0.34,
                aa_px=aa_px, seed=seed * 37 + li * 11 + 1,
                mask=sil_inner_mask,
                height_buf=height_buf, height_add=height_add * 0.35,
                alpha_out=alpha_out,
            )
            # 3b) Curved halftone terminator dab bridging cool shadow and warm lit body
            if near_shelf_l:
                ht_ang = base_ang + float(rng.uniform(-0.16, 0.16))
            else:
                ht_ang = math.atan2(-sdy, -sdx) + math.pi * 0.5 + float(rng.uniform(-0.62, 0.62))
            ht_x = cx_l - sdx * rx_l * float(rng.uniform(0.06, 0.26))
            ht_y = cy_l - sdy * ry_l * float(rng.uniform(0.06, 0.26))
            _draw_tapered_gouache_dab(
                canvas, ht_x, ht_y,
                r_l * float(rng.uniform(0.38, 0.58)) * ss,
                r_l * float(rng.uniform(0.16, 0.26)) * ss,
                ht_ang,
                (c0 if (shadow_safe_contour_dabs and sb_l < -0.10) else c1),
                (c1 if ((use_base_tan or shadow_safe_contour_dabs) and sb_l < -0.10) else c2),
                alpha=0.66 * float(alpha),
                curve_sag=float(rng.uniform(-0.08, 0.08)) if near_shelf_l else float(rng.uniform(-0.22, 0.22)),
                taper_left=0.38, taper_right=0.38,
                rake_left=(0.0 if ((use_base_tan or shadow_safe_contour_dabs) and sb_l < -0.10) else 0.28),
                rake_right=(0.0 if ((use_base_tan or shadow_safe_contour_dabs) and sb_l < -0.10) else 0.30),
                aa_px=aa_px, seed=seed * 41 + li * 13 + 3,
                mask=sil_inner_mask,
                height_buf=height_buf, height_add=height_add * 0.45,
                alpha_out=alpha_out,
            )
            # 3c) Sunlit warm-cream body sculpting stroke sweeping across dome belly
            # (When base_tangent_dabs=True, orient underside-adjacent dabs horizontally along base_ang
            #  and clip cleanly to base_shelf_mask so zero downward white tooth dabs protrude!
            #  Round 89: For underside shadow lobes (sb_l < -0.10) under base_tangent_dabs=True,
            #  paint a smooth zero-rake horizontal cool-slate shadow dab (c0, c1) instead of warm cream
            #  so zero isolated bright cream ovals appear inside the underside AND zero rake notches occur!)
            if near_shelf_l:
                bd_ang = base_ang + float(rng.uniform(-0.14, 0.14))
                bd_sag = float(rng.uniform(-0.06, 0.06))
                bd_mask = crown_mask if use_base_tan else sil_inner_mask
            else:
                bd_ang = ang_l + float(rng.uniform(-0.65, 0.65))
                bd_sag = float(rng.uniform(-0.18, 0.18))
                bd_mask = sil_inner_mask
            bd_x = cx_l + sdx * rx_l * float(rng.uniform(0.08, 0.28))
            bd_y = cy_l + sdy * ry_l * float(rng.uniform(0.08, 0.28))
            bd_len = r_l * float(rng.uniform(0.40, 0.62)) * ss
            bd_wid = r_l * float(rng.uniform(0.18, 0.30)) * ss
            if (use_base_tan or shadow_safe_contour_dabs) and sb_l < -0.10:
                _draw_tapered_gouache_dab(
                    canvas, cx_l, bd_y,
                    rx_l * 0.92 * ss, bd_wid * 1.18,
                    (base_ang if use_base_tan else sh_ang),
                    c0, c1,
                    alpha=0.84 * float(alpha),
                    curve_sag=0.0,
                    taper_left=0.35, taper_right=0.35,
                    rake_left=0.0, rake_right=0.0,
                    aa_px=aa_px, seed=seed * 43 + li * 17 + 5,
                    mask=sil_inner_mask,
                    height_buf=height_buf, height_add=height_add * 0.35,
                    alpha_out=alpha_out,
                )
            else:
                _draw_tapered_gouache_dab(
                    canvas, bd_x, bd_y,
                    bd_len, bd_wid,
                    bd_ang,
                    c2, c3,
                    alpha=0.76 * float(alpha),
                    curve_sag=bd_sag,
                    taper_left=0.32, taper_right=0.40,
                    rake_left=0.20, rake_right=0.32,
                    aa_px=aa_px, seed=seed * 43 + li * 17 + 5,
                    mask=bd_mask,
                    height_buf=height_buf, height_add=height_add * 0.65,
                    alpha_out=alpha_out,
                )

    if contour_dabs:
        sun_ang_base = math.atan2(sdy, sdx)
        for li, (cx_l, cy_l, rx_l, ry_l, ang_l, sb_l) in enumerate(parsed_lobes):
            if use_base_tan and sb_l < -0.10:
                continue
            r_l = 0.5 * (rx_l + ry_l)
            # Round 90: When shadow_safe_contour_dabs=True, shadow-side lobes (sb_l < -0.10) paint a smooth
            # cool periwinkle-slate underside dab instead of bright warm-cream crest dabs (eliminates bright
            # cream "bowtie/mustache" flecks inside cool shadow bellies on 05-02 & 05-01a!).
            if shadow_safe_contour_dabs and sb_l < -0.10:
                anti_ang = math.atan2(-sdy, -sdx)
                px_u = cx_l + math.cos(anti_ang) * rx_l * 0.42
                py_u = cy_l + math.sin(anti_ang) * ry_l * 0.42
                tan_u = anti_ang + 0.5 * math.pi + float(rng.uniform(-0.14, 0.14))
                _draw_tapered_gouache_dab(
                    canvas, px_u, py_u,
                    r_l * float(rng.uniform(0.36, 0.52)) * ss,
                    r_l * float(rng.uniform(0.16, 0.24)) * ss,
                    tan_u,
                    c0, c1,
                    alpha=0.60 * float(alpha),
                    curve_sag=0.0,
                    taper_left=0.34, taper_right=0.34,
                    rake_left=0.0, rake_right=0.0,
                    aa_px=aa_px, seed=seed * 53 + li * 19 + 1,
                    mask=sil_inner_mask,
                    height_buf=height_buf, height_add=height_add * 0.35,
                    alpha_out=alpha_out,
                )
                continue
            # 2-3 sunlit crown contour-following dabs wrapping around the sun-facing dome arc
            for ci_d, d_phi in enumerate((-0.58, 0.0, +0.58)):
                phi_c = sun_ang_base + d_phi + float(rng.uniform(-0.18, 0.18))
                px_c = cx_l + math.cos(phi_c) * rx_l * 0.72
                py_c = cy_l + math.sin(phi_c) * ry_l * 0.72
                # Skip crown dab if it falls below (or too close to) the flattened cloud base
                if base_y is not None:
                    y_base_c = float(base_y) + float(base_slope) * (px_c - cx_mean)
                    margin_c = 6.0 if use_base_tan else 3.0
                    if py_c > y_base_c - margin_c:
                        continue
                tan_ang = phi_c + 0.5 * math.pi + float(rng.uniform(-0.26, 0.26))
                # Round 90: Guard against any contour dab landing inside a shadowed underside region
                if shadow_safe_contour_dabs:
                    ix_lv = int(np.clip(round(px_c) - bx0, 0, lit_val.shape[1] - 1))
                    iy_lv = int(np.clip(round(py_c) - by0, 0, lit_val.shape[0] - 1))
                    if float(lit_val[iy_lv, ix_lv]) < 0.60:
                        _draw_tapered_gouache_dab(
                            canvas, px_c, py_c,
                            r_l * float(rng.uniform(0.30, 0.44)) * ss,
                            r_l * float(rng.uniform(0.14, 0.22)) * ss,
                            tan_ang,
                            c0, c1,
                            alpha=0.52 * float(alpha),
                            curve_sag=0.0,
                            taper_left=0.34, taper_right=0.34,
                            rake_left=0.0, rake_right=0.0,
                            aa_px=aa_px, seed=seed * 53 + li * 19 + ci_d * 7,
                            mask=sil_inner_mask,
                            height_buf=height_buf, height_add=height_add * 0.30,
                            alpha_out=alpha_out,
                        )
                        continue
                _draw_tapered_gouache_dab(
                    canvas, px_c, py_c,
                    r_l * float(rng.uniform(0.32, 0.48)) * ss,
                    r_l * float(rng.uniform(0.13, 0.21)) * ss,
                    tan_ang,
                    c3, c2,
                    alpha=(0.86 if ci_d == 1 else 0.78) * float(alpha),
                    curve_sag=float(rng.uniform(0.10, 0.24)),
                    taper_left=0.36, taper_right=0.44,
                    rake_left=0.26, rake_right=0.42,
                    aa_px=aa_px, seed=seed * 53 + li * 19 + ci_d * 7,
                    mask=crown_mask,
                    height_buf=height_buf, height_add=height_add * 0.85,
                    alpha_out=alpha_out,
                )

    # Pass 4: Optional tapered dry-brush wisps with subtle sky bleed at tips
    if wisp_tails:
        for wi, wspec in enumerate(wisp_tails):
            wx0, wy0, wx1, wy1, whw = float(wspec[0]), float(wspec[1]), float(wspec[2]), float(wspec[3]), float(wspec[4])
            is_lit_w = bool(wspec[5]) if len(wspec) >= 6 else True
            walp = float(wspec[6]) if len(wspec) >= 7 else (0.80 if is_lit_w else 0.72)
            wcx = 0.5 * (wx0 + wx1)
            wcy = 0.5 * (wy0 + wy1)
            wlen = 0.5 * math.hypot(wx1 - wx0, wy1 - wy0)
            wang = math.atan2(wy1 - wy0, wx1 - wx0)
            _draw_tapered_gouache_dab(
                canvas, wcx, wcy,
                max(wlen, 6.0), max(whw, 2.5),
                wang,
                c3 if is_lit_w else c1,
                c2 if is_lit_w else c0,
                alpha=walp * float(alpha),
                curve_sag=float(rng.uniform(-0.18, 0.18)),
                taper_left=0.22, taper_right=0.68,
                rake_left=0.22, rake_right=0.62,
                aa_px=aa_px, seed=seed * 71 + wi * 13 + 9,
                mask=mask,
                height_buf=height_buf, height_add=height_add * 0.40,
                alpha_out=alpha_out,
            )

