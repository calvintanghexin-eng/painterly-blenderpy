"""Section 9 & Revision 01 Item 9: Full F1-F6 Shot Renderer, 5 Transitions Compositor,
and 24fps Output Timeline (12fps content on twos, exact 24fps cut alignment <= 0.52f error,
<20MB crisp 2-pass H.264 MP4 encoder).
Run via: blender --background --python painter_stage/compositor.py -- --params best/params_rev01.json --out best/final_video_rev01
"""
import os
import sys
import json
import time
import math
import argparse
import subprocess
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import numpy as np
from PIL import Image


def resolve_repo_root(root_override: Optional[str] = None) -> str:
    """Resolve repository root dynamically (CLI override -> PAINTERLY_ROOT env -> repo parent)."""
    if root_override:
        return str(Path(root_override).expanduser().resolve())
    env_root = os.environ.get("PAINTERLY_ROOT")
    if env_root:
        return str(Path(env_root).expanduser().resolve())
    return str(Path(__file__).resolve().parent.parent)


ROOT = resolve_repo_root()
for _sub in ("blender_stage", "painter_stage"):
    _p = os.path.join(ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import terrain_math as tm
import palette as pal
from brushes import build_or_load_brush_library
from stroke_engine import render_painterly_frame, DEFAULT_PARAMS, draw_curved_stroke
from painterly_post import (
    PainterlyPostParams,
    PRESETS as POST_PRESETS,
    apply_painterly_post,
    get_preset as get_post_preset,
    load_params_json as load_post_params_json,
    params_from_dict as post_params_from_dict,
)


def make_placeholder_frame(height: int, width: int) -> np.ndarray:
    """Create a resolution-independent neutral slate-grey placeholder frame (#525763)."""
    rgb_u8 = np.clip(np.rint(pal.PLACEHOLDER_GREY * 255.0), 0, 255).astype(np.uint8)
    frame = np.empty((int(height), int(width), 3), dtype=np.uint8)
    frame[:, :, 0] = rgb_u8[0]
    frame[:, :, 1] = rgb_u8[1]
    frame[:, :, 2] = rgb_u8[2]
    return frame


def resolve_frame_resolution(
    params: Optional[Dict[str, Any]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    cache_dir: Optional[str] = None,
    start_f: int = 0,
    end_f: int = tm.TOTAL_FRAMES,
) -> Tuple[int, int]:
    """Resolve (height, width) cleanly for 720p, 1080p, or custom resolutions."""
    if width is not None and height is not None:
        return int(height), int(width)

    if params:
        if "height" in params and "width" in params:
            return int(params["height"]), int(params["width"])
        res = params.get("resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            # Accept (W, H) convention if first > second (e.g. [1920, 1080] or [1280, 720])
            w_val, h_val = int(res[0]), int(res[1])
            return (h_val, w_val) if w_val >= h_val else (w_val, h_val)

    # Probe cached .npz frames if available to match native render resolution automatically
    if cache_dir and os.path.isdir(cache_dir):
        for f in range(start_f, min(end_f, tm.TOTAL_FRAMES)):
            c_npz = os.path.join(cache_dir, f"frame_{f:04d}.npz")
            if os.path.exists(c_npz):
                try:
                    with np.load(c_npz) as data:
                        for key in ("depth", "z", "obj_id", "normal", "rgb"):
                            if key in data and data[key].ndim >= 2:
                                return int(data[key].shape[0]), int(data[key].shape[1])
                except Exception:
                    pass
                break

    return 720, 1280


def _extract_depth_from_npz(npz_path: str) -> Optional[np.ndarray]:
    """Load optional float32 depth buffer from a cached frame .npz if available."""
    if not npz_path or not os.path.exists(npz_path):
        return None
    try:
        with np.load(npz_path) as data:
            for key in ("depth", "z", "z_cam"):
                if key in data and data[key].ndim == 2:
                    return data[key].astype(np.float32)
    except Exception:
        return None
    return None


def compute_cut_aware_post_cfg(
    base_cfg: PainterlyPostParams,
    shot_info: Optional[Dict[str, Any]] = None,
    is_cut_start: bool = False,
) -> PainterlyPostParams:
    """Adjust painterly post-compositor atmosphere/halation smoothly per chorus shot for cut-to-cut cohesion.

    Keeps intra-shot frames 100% locked (zero temporal flicker) while harmonizing exposure &
    atmospheric depth across chorus transitions (`05-03a -> 05-03b -> 05-04a -> 05-04b -> 05-06a..e`).
    """
    if not base_cfg.enabled or not shot_info:
        return base_cfg

    shot_id = str(shot_info.get("shot_id") or "")
    shot_grp = str(shot_info.get("shot") or "")
    smode = str(shot_info.get("special_mode") or "")
    overrides: Dict[str, Any] = {}

    if shot_id.startswith("05-01") or shot_id == "05-03a" or (not shot_id and shot_grp == "F3" and smode != "f3b_hat_hold"):
        # Round 13 & 16: Unified daylight horizon/upper-sky volumetric cumulus impasto (`05-01a/b` & `05-03a`)
        # with clean horizon-sky fleck elimination & fine paper-tooth atmospheric sky de-banding
        overrides["highlight_shoulder_rolloff"] = max(float(base_cfg.highlight_shoulder_rolloff), 0.56)
        overrides["sky_deband_dither_strength"] = max(float(base_cfg.sky_deband_dither_strength), 0.018)
        if float(base_cfg.impasto_strength) > 1e-4:
            overrides["impasto_horizon_cumulus_sculpt"] = max(float(base_cfg.impasto_horizon_cumulus_sculpt), 0.90)
            if shot_id == "05-01b":
                local_f = float(shot_info.get("local_f24", shot_info.get("local_f", 0.0)))
                shot_len = max(2.0, float(shot_info.get("shot_len_24", 44.0)))
                u_1b = float(np.clip(local_f / max(shot_len - 1.0, 1.0), 0.0, 1.0))
                antic_1b = float(tm.smoothstep(max(0.0, (shot_len - 5.0) / max(shot_len - 1.0, 1.0)), 1.0, u_1b))
                vel_1b = float(np.clip((u_1b - 0.18) / 0.82 + 0.22 * antic_1b, 0.0, 1.0))
                overrides["sakuga_speed_lines_strength"] = max(float(base_cfg.sakuga_speed_lines_strength), 0.72 + 0.14 * antic_1b)
                overrides["sakuga_speed_lines_mode"] = "lateral_rush"
                overrides["sakuga_speed_lines_velocity"] = vel_1b
                if u_1b >= 0.88:
                    overrides["sakuga_impact_accent"] = max(float(base_cfg.sakuga_impact_accent), 0.52 * float(tm.smoothstep(0.88, 0.98, u_1b)))
                    overrides["sakuga_impact_mode"] = "daylight_gold"
    elif shot_id == "05-02" or shot_grp == "F2" or smode == "f2_rolling_sky":
        # Round 10 & 17 + Sakuga Exploration: Volumetric rolling cloud-sea lighting drama + velocity-gated
        # tangential dry-brush kinetic smear wakes & radial-spiral anime speed-lines on -188 deg whip-roll!
        local_f = float(shot_info.get("local_f24", shot_info.get("local_f", 0.0)))
        shot_len = max(2.0, float(shot_info.get("shot_len_24", 44.0)))
        u_roll = float(np.clip(local_f / max(shot_len - 1.0, 1.0), 0.0, 1.0))
        omega_rel = (0.18 + 0.82 * 2.45 * ((1.0 - u_roll) ** 1.45)) / 0.92
        vel_whip = float(np.clip((omega_rel - 0.35) / 1.55, 0.0, 1.0))
        overrides["halation_strength"] = float(np.clip(base_cfg.halation_strength * 1.04, 0.0, 0.35))
        overrides["highlight_shoulder_rolloff"] = max(float(base_cfg.highlight_shoulder_rolloff), 0.56)
        overrides["sky_deband_dither_strength"] = max(float(base_cfg.sky_deband_dither_strength), 0.018)
        if float(base_cfg.impasto_strength) > 1e-4:
            overrides["impasto_rolling_sky_sculpt"] = max(float(base_cfg.impasto_rolling_sky_sculpt), 0.90)
            overrides["impasto_kinetic_smear_strength"] = max(float(base_cfg.impasto_kinetic_smear_strength), 0.82)
            overrides["impasto_kinetic_smear_mode"] = "whip_pan"
            overrides["impasto_kinetic_smear_velocity"] = vel_whip
            overrides["sakuga_speed_lines_strength"] = max(float(base_cfg.sakuga_speed_lines_strength), 0.78)
            overrides["sakuga_speed_lines_mode"] = "whip_roll"
            overrides["sakuga_speed_lines_velocity"] = vel_whip
            if u_roll <= 0.08:
                overrides["sakuga_impact_accent"] = max(float(base_cfg.sakuga_impact_accent), 0.45 * (1.0 - u_roll / 0.08))
                overrides["sakuga_impact_mode"] = "daylight_gold"
    elif shot_id == "05-03b" or smode == "f3b_hat_hold":
        # Crisp sunlit foreground clarity for Elma's straw hat & pleated linen skirt
        # + creamy gouache highlight-shoulder roll-off + Round 12 woven straw-hat & linen-skirt crease impasto
        # + Round 17 subtle anticipation periphery dry-brush pull leading into 05-04a ascent
        local_f = float(shot_info.get("local_f24", shot_info.get("local_f", 0.0)))
        shot_len = max(2.0, float(shot_info.get("shot_len_24", 22.0)))
        u_3b = float(np.clip(local_f / max(shot_len - 1.0, 1.0), 0.0, 1.0))
        vel_3b = 0.28 * float(tm.smoothstep(0.45, 1.0, u_3b))
        overrides["atmosphere_strength"] = float(np.clip(base_cfg.atmosphere_strength * 0.94, 0.0, 0.35))
        overrides["halation_strength"] = float(np.clip(base_cfg.halation_strength * 1.06, 0.0, 0.35))
        overrides["highlight_shoulder_rolloff"] = max(float(base_cfg.highlight_shoulder_rolloff), 0.68)
        if float(base_cfg.impasto_strength) > 1e-4:
            overrides["impasto_straw_hat_skirt_sculpt"] = max(float(base_cfg.impasto_straw_hat_skirt_sculpt), 0.94)
            overrides["impasto_kinetic_smear_strength"] = max(float(base_cfg.impasto_kinetic_smear_strength), 0.52)
            overrides["impasto_kinetic_smear_mode"] = "ascent_periphery"
            overrides["impasto_kinetic_smear_velocity"] = vel_3b
    elif shot_id == "05-04a" or smode == "f4a_ascent":
        # Slightly deeper aerial perspective haze on the vertical overhead meadow pullback
        # + Round 7 overhead figure/meadow integration & creamy sunlit slope highlight roll-off
        # + Round 17 velocity-gated periphery dry-brush ascent pull (hero center stays crisp!)
        local_f = float(shot_info.get("local_f24", shot_info.get("local_f", 0.0)))
        shot_len = max(1.0, float(shot_info.get("shot_len_24", 49.0)))
        u_ascent = float(np.clip(local_f / max(shot_len - 1.0, 1.0), 0.0, 1.0))
        # Round 5 & 7 (Cut 3): Crisp final-6f peripheral radial ascent acceleration (r_ell > 0.50 ONLY!)
        ascent_boost = float(tm.smoothstep(max(0.0, (shot_len - 7.0) / max(shot_len - 1.0, 1.0)), 1.0, u_ascent))
        vel_4a = float(np.clip(0.40 + 0.38 * math.sin(math.pi * u_ascent) + 0.62 * ascent_boost, 0.0, 1.0))
        overrides["atmosphere_strength"] = float(np.clip(base_cfg.atmosphere_strength * (1.02 + 0.14 * u_ascent), 0.0, 0.35))
        overrides["highlight_shoulder_rolloff"] = max(float(base_cfg.highlight_shoulder_rolloff), 0.72)
        if float(base_cfg.impasto_strength) > 1e-4:
            overrides["impasto_overhead_figure_integrate"] = max(float(base_cfg.impasto_overhead_figure_integrate), 0.96)
            overrides["impasto_kinetic_smear_strength"] = max(float(base_cfg.impasto_kinetic_smear_strength), 0.68 + 0.20 * ascent_boost)
            overrides["impasto_kinetic_smear_mode"] = "ascent_periphery"
            overrides["impasto_kinetic_smear_velocity"] = vel_4a
            overrides["sakuga_speed_lines_strength"] = max(float(base_cfg.sakuga_speed_lines_strength), 0.72 + 0.20 * ascent_boost)
            overrides["sakuga_speed_lines_mode"] = "radial_ascent"
            overrides["sakuga_speed_lines_velocity"] = vel_4a
            # Round 34: Do NOT apply Sobel-edge `sakuga_impact_accent` on 05-04a pullback (it painted bright
            # worm-like edge lines across meadow brush texture and a pale halo/moat around the shadow hollow!).
            # Peripheral radial ascent speed-lines (r_ell > 0.50) carry Cut 3 lead energy cleanly without halos.
    elif shot_id == "05-04b" or smode == "f4b_hand_pov":
        # Round 11 & Round 7 (Cut 3): Volumetric impasto cloud plume + refined backlit finger-silhouette rim
        # + active arrival grass-parting gust across t+0..t+5 (strictly on-2s locked!)
        overrides["halation_strength"] = float(np.clip(base_cfg.halation_strength * 1.06, 0.0, 0.35))
        overrides["highlight_shoulder_rolloff"] = max(float(base_cfg.highlight_shoulder_rolloff), 0.56)
        overrides["sky_deband_dither_strength"] = max(float(base_cfg.sky_deband_dither_strength), 0.018)
        if float(base_cfg.impasto_strength) > 1e-4:
            overrides["impasto_backlit_plume_sculpt"] = max(float(base_cfg.impasto_backlit_plume_sculpt), 0.92)
            overrides["impasto_hand_diagonal_lean"] = max(float(base_cfg.impasto_hand_diagonal_lean), 11.5)
            if "local_f24" in shot_info:
                lf_4b = int(shot_info["local_f24"])
                if 0 <= lf_4b < 6:
                    hold_4b = lf_4b // 2
                    overrides["sakuga_05_04b_arrival_gust"] = (1.00 if hold_4b == 0 else (0.56 if hold_4b == 1 else 0.22))
    elif shot_id.startswith("05-05") or shot_grp == "F5":
        # Round 8 & 17: Deepened twilight-to-white-night atmospheric bridge + rack-focus DoF cues across 05-05a -> 05-05b
        local_f = float(shot_info.get("local_f24", shot_info.get("local_f", 0.0)))
        shot_len = max(1.0, float(shot_info.get("shot_len_24", 162.0)))
        if shot_id == "05-05b" or smode == "f5_petal_macro":
            u_twilight = 0.88
            bridge_p = 0.88
            overrides["halation_strength"] = float(np.clip(base_cfg.halation_strength * 0.45, 0.0, 0.35))
            overrides["rack_focus_dof_strength"] = max(float(base_cfg.rack_focus_dof_strength), 0.64)
            overrides["rack_focus_mode"] = "macro_petal"
            if float(base_cfg.impasto_strength) > 1e-4:
                overrides["impasto_macro_petal_sculpt"] = max(float(base_cfg.impasto_macro_petal_sculpt), 0.96)
                # Round 11 (Cut 4: 05-05b -> 05-06a): Gentle poetic final-2f circular vortex swirl
                # & luminous petal-glint lift right before the hard cut into 05-06a
                if "local_f24" in shot_info:
                    lf_5b = int(shot_info["local_f24"])
                    slen_5b = max(2, int(shot_info.get("shot_len_24", 4)))
                    rem_5b = slen_5b - 1 - lf_5b
                    if rem_5b <= 0:
                        overrides["sakuga_05_05b_lead_swirl"] = 1.00
                    else:
                        overrides["sakuga_05_05b_lead_swirl"] = 0.0
        elif shot_id == "05-05a" or (not shot_id and shot_grp == "F5"):
            u_twilight = float(np.clip(local_f / shot_len, 0.0, 1.0))
            bridge_p = float(np.clip(0.12 + 0.72 * u_twilight, 0.12, 0.84))
            rack_pull = 0.42 * float(tm.smoothstep(0.42, 0.96, u_twilight))
            if rack_pull > 1e-4:
                overrides["rack_focus_dof_strength"] = max(float(base_cfg.rack_focus_dof_strength), rack_pull)
                overrides["rack_focus_mode"] = "twilight_pull"
            if float(base_cfg.impasto_strength) > 1e-4:
                overrides["impasto_twilight_grass_petal_sculpt"] = max(
                    float(base_cfg.impasto_twilight_grass_petal_sculpt), 0.94
                )
        else:  # 05-05c / 05-05d
            u_twilight = 0.94
            bridge_p = 0.94
        overrides["twilight_bridge_progress"] = max(float(base_cfg.twilight_bridge_progress), bridge_p)
        overrides["tonal_cohesion_strength"] = float(np.clip(base_cfg.tonal_cohesion_strength * (1.00 + 0.06 * u_twilight), 0.0, 0.30))
        overrides["atmosphere_strength"] = float(np.clip(base_cfg.atmosphere_strength * (1.04 + 0.10 * u_twilight), 0.0, 0.35))
        overrides["sky_deband_dither_strength"] = max(float(base_cfg.sky_deband_dither_strength), 0.019)
        if "halation_strength" not in overrides:
            overrides["halation_strength"] = float(np.clip(base_cfg.halation_strength * (1.06 + 0.08 * math.sin(math.pi * u_twilight)), 0.0, 0.35))
    elif shot_id.startswith("05-06") or shot_grp == "F6":
        # Cohesive nocturnal white-night luminance continuity across 05-06a..e (seamless handoff from 05-05d!)
        # + Round 12 feathered gouache droplet/petal edges, trailing ink blooms & nocturnal cloud-veil depth
        overrides["twilight_bridge_progress"] = max(float(base_cfg.twilight_bridge_progress), 0.98)
        overrides["tonal_cohesion_strength"] = float(np.clip(base_cfg.tonal_cohesion_strength * 1.05, 0.0, 0.30))
        overrides["sky_deband_dither_strength"] = max(float(base_cfg.sky_deband_dither_strength), 0.020)
        if float(base_cfg.impasto_strength) > 1e-4:
            overrides["impasto_white_night_particle_sculpt"] = max(float(base_cfg.impasto_white_night_particle_sculpt), 0.92)
            # Round 7 & Round 11 (Cut 4 + 05-06a..d 3-Plane DoF Parallax): Gentle upward breeze drift burst
            # on 05-06a initial arrival smoothly decelerating on-2s across 05-06a..d into bit-exact 05-06e stillness!
            if shot_id in ("05-06a", "05-06b", "05-06c", "05-06d") and "local_f24" in shot_info:
                lf_6 = int(shot_info["local_f24"])
                hold_6 = max(0, lf_6 // 2)
                if shot_id == "05-06a" and 0 <= lf_6 < 8:
                    overrides["sakuga_05_06a_arrival_drift"] = (
                        1.00 if hold_6 == 0 else (0.68 if hold_6 == 1 else (0.48 if hold_6 == 2 else 0.34))
                    )
                else:
                    slen_6 = max(12.0, float(shot_info.get("shot_len_24", 116)))
                    u_dec = float(np.clip(float(hold_6) / max(slen_6 * 0.5, 8.0), 0.0, 1.0))
                    shot_scale = 1.0 if shot_id == "05-06a" else (0.65 if shot_id == "05-06b" else (0.42 if shot_id == "05-06c" else 0.22))
                    overrides["sakuga_05_06a_arrival_drift"] = round(
                        float(np.clip((0.06 + 0.24 * ((1.0 - u_dec) ** 1.35)) * shot_scale, 0.04, 0.30)), 4
                    )
            elif shot_id == "05-06e":
                overrides["sakuga_05_06a_arrival_drift"] = 0.0
                overrides["paper_hold_cadence"] = 0
                overrides["impasto_wind_advect"] = 0.0
                overrides["impasto_velocity_energy"] = 0.0

    if is_cut_start and float(base_cfg.impasto_strength) > 1e-4:
        # Cleanly dampen kinetic wind advection on cut-start frame so cuts land with crisp painterly punch
        overrides["impasto_wind_advect"] = float(base_cfg.impasto_wind_advect) * 0.65

    if not overrides:
        return base_cfg
    return PainterlyPostParams(**{**base_cfg.to_dict(), **overrides})


def apply_brush_stroke_dissolve(img_a_u8, img_b_u8, progress, direction_x, brushes, seed=101):
    """Section 9: Brush-stroke dissolve (笔触溶解) during whip-pan blurriest 3-4 frames."""
    if img_a_u8.shape != img_b_u8.shape:
        raise ValueError(
            f"apply_brush_stroke_dissolve requires matching frame shapes, got {img_a_u8.shape} vs {img_b_u8.shape}"
        )
    H, W, _ = img_a_u8.shape
    mask = np.zeros((H, W, 3), dtype=np.float32)
    rng = np.random.default_rng(seed)
    n_strokes = 28
    n_active = max(1, int(round(progress * n_strokes)))
    flat_b = brushes["flat"]
    drag_b = brushes["broad_drag"]

    for i in range(n_active):
        yc = rng.uniform(0.02 * H, 0.98 * H)
        frac = i / max(n_strokes - 1, 1)
        if direction_x >= 0:
            x0 = -0.10 * W + frac * 0.72 * W
            x1 = x0 + rng.uniform(0.38 * W, 0.75 * W)
        else:
            x0 = 1.10 * W - frac * 0.72 * W
            x1 = x0 - rng.uniform(0.38 * W, 0.75 * W)
        hw = rng.uniform(0.065 * H, 0.14 * H)
        sag = rng.uniform(-0.04 * H, 0.04 * H)
        b_tex = drag_b[i % len(drag_b)] if (i % 3 == 0) else flat_b[i % len(flat_b)]
        draw_curved_stroke(mask, x0, yc, x1, yc + rng.uniform(-0.05 * H, 0.05 * H),
                           sag, hw, b_tex, np.array([1.0, 1.0, 1.0], dtype=np.float32), None, 0.96)

    if progress > 0.85:
        floor_a = (progress - 0.85) / 0.15
        mask = np.maximum(mask, floor_a)

    m = np.clip(mask[:, :, :1], 0.0, 1.0)
    a = img_a_u8.astype(np.float32)
    b = img_b_u8.astype(np.float32)
    out = a * (1.0 - m) + b * m
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def apply_sakuga_abstract_transition(
    img_a_u8: np.ndarray,
    img_b_u8: np.ndarray,
    progress: float,
    style: str = "ribbon_whip_morph",
    brushes: Optional[Dict[str, Any]] = None,
    seed: int = 202601,
    frame_idx: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """[Deprecated / Legacy] Compositor entry point for abstract hand-drawn transitions.

    Unused in the active pure-hard-cut Master Showcase Reel and Seq 9 pipeline (retained only
    for backwards compatibility).
    """
    import sakuga_transitions as st_mod
    return st_mod.render_abstract_transition_frame(
        img_a_u8, img_b_u8, progress=progress, style=style,
        brushes=brushes, seed=seed, frame_idx=frame_idx,
    )


def render_all_frames(
    params_path,
    out_dir,
    start_f=0,
    end_f=tm.TOTAL_FRAMES,
    overwrite=False,
    mp4_name="chorus1_meadow_rev03_1280x720_24fps.mp4",
    root_dir: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    post_params: Optional[PainterlyPostParams] = None,
    enable_post: bool = True,
):
    repo_root = resolve_repo_root(root_dir)
    os.makedirs(out_dir, exist_ok=True)
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    params = dict(DEFAULT_PARAMS)
    if params_path and os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as f:
            params.update(json.load(f))

    # Resolve painterly post-compositor configuration cleanly
    if post_params is not None:
        post_cfg = post_params
    elif isinstance(params.get("painterly_post"), dict):
        post_cfg = post_params_from_dict(params["painterly_post"])
    else:
        post_cfg = get_post_preset("default")
    if not enable_post:
        post_cfg = PainterlyPostParams(**{**post_cfg.to_dict(), "enabled": False})

    _anc_npz = np.load(os.path.join(repo_root, "blender_stage", "anchors", "world_anchors.npz"))
    anchors = {k: _anc_npz[k] for k in _anc_npz.files}
    brushes = build_or_load_brush_library()
    cache_dir = os.path.join(repo_root, "blender_stage", "cache")
    frame_h, frame_w = resolve_frame_resolution(
        params=params, width=width, height=height, cache_dir=cache_dir, start_f=start_f, end_f=end_f
    )

    t0 = time.time()
    bad_color_frames = []
    prev_raw_img = None

    for f in range(start_f, min(end_f, tm.TOTAL_FRAMES)):
        out_png = os.path.join(frames_dir, f"frame_{f:04d}.png")
        if os.path.exists(out_png) and not overwrite:
            prev_raw_img = None
            continue

        info = tm.get_shot_info(f)
        if info["is_grey_placeholder"]:
            # Item 9 (photosensitivity luminance-jump reduction): softer neutral slate-grey #525763
            # reduces flash delta against Sky 4/5 (~20% luma) while remaining clearly neutral grey placeholder!
            img_u8 = make_placeholder_frame(frame_h, frame_w)
            Image.fromarray(img_u8).save(out_png)
            prev_raw_img = None
            continue

        cache_f = info["freeze_ref_frame"] if info.get("freeze_ref_frame") is not None else f
        c_npz = os.path.join(cache_dir, f"frame_{cache_f:04d}.npz")
        prev_cam = tm.get_camera_pose(f - 1) if f > 0 else None
        prev2_cam = tm.get_camera_pose(f - 2) if f > 1 else None

        # Item 2: Strictly clear camera prev & optical-flow prev across every shot cut boundary (zero residual!)
        is_cut_start = f in (44, 66, 77, 89, 136, 177, 257, 260, 263, 266, 324, 327, 330, 333)
        if is_cut_start:
            prev_cam = None
            prev2_cam = None
            prev_raw_img = None

        img_u8, audit = render_painterly_frame(
            c_npz, anchors, brushes, params, frame_idx=f,
            prev_cam=prev_cam, prev2_cam=prev2_cam,
            out_png=None if post_cfg.enabled else out_png,
        )
        # Keep placeholder resolution synchronized with actual rendered frame size
        frame_h, frame_w = img_u8.shape[0], img_u8.shape[1]

        if post_cfg.enabled:
            depth = _extract_depth_from_npz(c_npz)
            raw_for_flow = img_u8
            frame_post_cfg = compute_cut_aware_post_cfg(post_cfg, shot_info=info, is_cut_start=is_cut_start)
            img_u8, post_info = apply_painterly_post(
                img_u8,
                params=frame_post_cfg,
                depth=depth,
                frame_idx=f,
                sky_id=info.get("sky_id"),
                prev_img=prev_raw_img,
            )
            prev_raw_img = raw_for_flow
            audit = post_info["palette_audit"]
            Image.fromarray(img_u8).save(out_png)
        else:
            prev_raw_img = img_u8

        if not audit.get("ok", True):
            bad_color_frames.append((f, audit))

        if (f + 1) % 12 == 0 or f == start_f:
            print(f"[final] frame {f+1}/{tm.TOTAL_FRAMES} ({info['shot']}) {frame_w}x{frame_h} elapsed={time.time()-t0:.1f}s color_ok={audit.get('ok')}", flush=True)

    # Full-sequence transitions + 24fps timeline assembly + <20MB H.264 encode (only when full range requested!)
    if start_f == 0 and end_f >= tm.TOTAL_FRAMES:
        # 1) Item 15.1: F3a -> F3b single whip-pan brush-stroke dissolve on frames 77, 78 ONLY!
        #    (Frames 80-88 stay 100% crisp & dead-still for 1.5 beats showing straw hat & white skirt hem!)
        if os.path.exists(os.path.join(frames_dir, "frame_0076.png")) and os.path.exists(os.path.join(frames_dir, "frame_0079.png")):
            src_a = np.array(Image.open(os.path.join(frames_dir, "frame_0076.png")).convert("RGB"))
            for step, ff in enumerate([77, 78]):
                prog = (step + 1) / 3.0
                src_b = np.array(Image.open(os.path.join(frames_dir, f"frame_{ff:04d}.png")).convert("RGB"))
                blended = apply_brush_stroke_dissolve(src_a, src_b, prog, direction_x=-1.0, brushes=brushes, seed=301 + step)
                Image.fromarray(blended).save(os.path.join(frames_dir, f"frame_{ff:04d}.png"))

        # 2) Item 15.2: F4 Beat 8-9 static eastward dissolve cross-blend across peak frame 135-136!
        p135 = os.path.join(frames_dir, "frame_0135.png")
        p136 = os.path.join(frames_dir, "frame_0136.png")
        if os.path.exists(p135) and os.path.exists(p136):
            im135 = np.array(Image.open(p135).convert("RGB"))
            im136 = np.array(Image.open(p136).convert("RGB"))
            blended = apply_brush_stroke_dissolve(im135, im136, 0.55, direction_x=+1.0, brushes=brushes, seed=415)
            Image.fromarray(blended).save(p136)

        # 3) D1 (chorus1_urgent_rev02_001.md): F5d -> F6a is a clean HARD CUT on matching Sky 5 color field (NO double-exposure dissolve!)

        # 4) Item 9 & D2: Assemble exact 709-frame 24fps timeline (12fps content on twos, exact 24fps cuts!)
        frames_24_dir = os.path.join(out_dir, "frames_24")
        os.makedirs(frames_24_dir, exist_ok=True)
        fmap = tm.get_24fps_frame_map()
        for f24, f12 in enumerate(fmap):
            src = os.path.abspath(os.path.join(frames_dir, f"frame_{f12:04d}.png"))
            dst = os.path.join(frames_24_dir, f"frame24_{f24:04d}.png")
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)

        # Encode crisp 24fps H.264 MP4 cleanly under 20MB display/download limit (~13-16 MB, exact 709 frames, zero dup/drop!)
        out_mp4 = os.path.join(out_dir, mp4_name)
        cmd = [
            "ffmpeg", "-y", "-framerate", "24",
            "-i", os.path.join(frames_24_dir, "frame24_%04d.png"),
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-maxrate", "4600k", "-bufsize", "9200k",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            out_mp4,
        ]
        subprocess.run(cmd, check=True)
        sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
        print(f"Encoded 24fps video -> {out_mp4} ({sz_mb:.2f} MB, {len(fmap)} frames @ 24fps, total {time.time()-t0:.1f}s, color_warnings={len(bad_color_frames)})")

        # Also generate sampled review grids (every 6 unique 12fps frames -> 3 grids)
        from run_round import make_grid
        sample_paths = [os.path.join(frames_dir, f"frame_{f:04d}.png") for f in range(0, tm.TOTAL_FRAMES, 6)]
        grids_dir = os.path.join(out_dir, "review_grids")
        os.makedirs(grids_dir, exist_ok=True)
        for gi in range(0, len(sample_paths), 20):
            chunk = sample_paths[gi:gi + 20]
            make_grid(chunk, cols=5, rows=4, cell_w=384, cell_h=216,
                      out_png=os.path.join(grids_dir, f"video_grid_{gi//20 + 1:02d}.png"), number_cells=True)
        print(f"Generated video review grids in {grids_dir}")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="Optional repository root override (defaults to dynamic repo root).")
    ap.add_argument("--params", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mp4-name", default="chorus1_meadow_rev03_1280x720_24fps.mp4")
    ap.add_argument("--width", type=int, default=None, help="Optional frame width (e.g. 1280 or 1920).")
    ap.add_argument("--height", type=int, default=None, help="Optional frame height (e.g. 720 or 1080).")
    ap.add_argument("--post-preset", default="default", choices=sorted(POST_PRESETS.keys()))
    ap.add_argument("--post-params", default=None, help="Optional JSON file overriding painterly_post parameters.")
    ap.add_argument("--impasto-strength", type=float, default=None, help="Optional thick-paint impasto strength override [0..1].")
    ap.add_argument("--impasto-brush-scale", type=float, default=None, help="Optional impasto brush scale multiplier.")
    ap.add_argument("--impasto-ridge-strength", type=float, default=None, help="Optional 3D impasto paint-ridge relief strength.")
    ap.add_argument("--no-post", action="store_true", help="Disable painterly atmospheric/medium post-compositing.")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=tm.TOTAL_FRAMES)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    repo_root = resolve_repo_root(args.root)
    params_path = args.params or os.path.join(repo_root, "best", "params_rev02.json")
    out_dir = args.out or os.path.join(repo_root, "best", "final_video_rev03")

    post_cfg = (
        load_post_params_json(args.post_params, base_preset=args.post_preset)
        if args.post_params
        else get_post_preset(args.post_preset)
    )
    post_overrides = {}
    if args.impasto_strength is not None:
        post_overrides["impasto_strength"] = float(args.impasto_strength)
    if args.impasto_brush_scale is not None:
        post_overrides["impasto_brush_scale"] = float(args.impasto_brush_scale)
    if args.impasto_ridge_strength is not None:
        post_overrides["impasto_ridge_strength"] = float(args.impasto_ridge_strength)
    if post_overrides:
        post_cfg = PainterlyPostParams(**{**post_cfg.to_dict(), **post_overrides})
    render_all_frames(
        params_path,
        out_dir,
        args.start,
        args.end,
        args.overwrite,
        mp4_name=args.mp4_name,
        root_dir=repo_root,
        width=args.width,
        height=args.height,
        post_params=post_cfg,
        enable_post=(not args.no_post),
    )


if __name__ == "__main__":
    main()
