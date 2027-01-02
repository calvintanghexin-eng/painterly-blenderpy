"""Modular Painterly Atmospheric & Medium Post-Compositor (Track 3).

Elevates rendered frames toward authentic hand-painted gouache/watercolor animation
aligned with `docs/aesthetic_plan.md` and `painter_stage/palette.py`:
  1. Cold-press watercolor / gouache paper tooth (luminance/saturation-modulated to
     avoid dirtying bright skies, temporally locked to a deterministic seed or
     on-2s / on-3s painterly hold cadence so consecutive frames never flicker).
  2. Atmospheric depth & sunlit lighting cohesion (float32 depth-guided aerial
     perspective when available, with a clean horizon/luminance-guided fallback
     for standalone frames; gentle warm sunlit halation on bright sky/rim
     highlights; subtle warm-highlight / cool-shadow tonal cohesion using
     `palette.MOON_BLUE` and `palette.PAPER_COLOR`).
  3. Gouache pigment edge richness (clamped soft Difference-of-Gaussians edge
     micro-contrast / pigment pooling along brush transitions without digital
     ringing, plastic smoothness, or harsh sharpening halos).
  4. Strict palette boundary safety guaranteeing 0 forbidden-color warnings
     per `palette.check_forbidden_colors`.

Pure NumPy + Pillow (zero external CV/SciPy dependencies; works identically in
standalone Python and Blender's bundled Python).
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, asdict
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import palette as pal


# ---------------------------------------------------------------------------
# Parameters & Presets
# ---------------------------------------------------------------------------

@dataclass
class PainterlyPostParams:
    """Tunable parameters for the painterly atmospheric & medium post-compositor."""

    enabled: bool = True

    # 1. Cold-press paper / gouache canvas tooth
    paper_tooth_strength: float = 0.036
    paper_scale: float = 1.0
    paper_sky_protection: float = 0.70
    paper_edge_protection: float = 0.84
    paper_hold_cadence: int = 2  # 0 = static lock, 1 = per-frame, 2 = on-2s, 3 = on-3s
    seed: int = 20250501

    # 2. Atmospheric depth & sunlit lighting cohesion
    atmosphere_strength: float = 0.115
    atmosphere_near: float = 30.0
    atmosphere_far: float = 260.0
    atmosphere_horizon_y: float = 0.48
    atmosphere_band_width: float = 0.15
    halation_strength: float = 0.145
    halation_threshold: float = 0.73
    halation_radius_frac: float = 0.022
    tonal_cohesion_strength: float = 0.130
    sky_id: int = 0  # 0 = auto-detect from frame mood; 1..5 = palette.SKIES[sky_id]

    # 3. Gouache pigment edge richness
    pigment_edge_strength: float = 0.115
    pigment_edge_radius_frac: float = 0.0042
    pigment_edge_clamp: float = 0.075

    # 3b. Structure-tensor guided thick-paint impasto brushwork synthesis (opt-in or via impasto presets)
    impasto_strength: float = 0.0
    impasto_brush_scale: float = 1.0
    impasto_ridge_strength: float = 0.58
    impasto_temp_split: float = 0.54
    impasto_wind_advect: float = 0.85
    impasto_velocity_energy: float = 0.55
    impasto_overhead_figure_integrate: float = 0.0
    impasto_macro_petal_sculpt: float = 0.0
    impasto_rolling_sky_sculpt: float = 0.0
    impasto_backlit_plume_sculpt: float = 0.0
    impasto_hand_diagonal_lean: float = 0.0
    impasto_white_night_particle_sculpt: float = 0.0
    impasto_straw_hat_skirt_sculpt: float = 0.0
    impasto_horizon_cumulus_sculpt: float = 0.0
    impasto_twilight_grass_petal_sculpt: float = 0.0
    impasto_kinetic_smear_strength: float = 0.0
    impasto_kinetic_smear_mode: str = "whip_pan"
    impasto_kinetic_smear_velocity: float = 0.0

    # 3c. Filmic gouache highlight-shoulder roll-off (tames hot yellow-green sunlit peaks into creamy olive-ochre)
    highlight_shoulder_rolloff: float = 0.38

    # 3d. Round 8: Twilight-to-white-night emotional atmospheric color-temperature bridge (0.0 = off, (0..1] = progress)
    twilight_bridge_progress: float = 0.0

    # 3e. Round 16: Cross-cut sky-gradient de-banding & temporally locked paper-tooth atmospheric dithering
    sky_deband_dither_strength: float = 0.016

    # 3f. Round 17: Rack-focus painterly depth-of-field cues (`05-05a -> 05-05b` bokeh-wash & focal breathing)
    rack_focus_dof_strength: float = 0.0
    rack_focus_mode: str = "twilight_pull"

    # 3g. Sakuga Exploration: Velocity-coupled directional speed-lines & cut-climax impact-frame accent
    sakuga_speed_lines_strength: float = 0.0
    sakuga_speed_lines_mode: str = "whip_roll"
    sakuga_speed_lines_velocity: float = 0.0
    sakuga_impact_accent: float = 0.0
    sakuga_impact_mode: str = "daylight_gold"
    # Round 7 + Round 11: Active arrival/lead-in kinetic cues (0.0 by default; strictly 0.0 on 05-06e)
    sakuga_05_04b_arrival_gust: float = 0.0
    sakuga_05_05b_lead_swirl: float = 0.0
    sakuga_05_06a_arrival_drift: float = 0.0

    # 4. Palette & gamut safety
    min_value: float = 0.032
    max_value: float = 0.962
    enforce_palette_safety: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {},
    "daylight_meadow": {
        "paper_tooth_strength": 0.038,
        "paper_sky_protection": 0.72,
        "atmosphere_strength": 0.155,
        "halation_strength": 0.185,
        "halation_threshold": 0.67,
        "tonal_cohesion_strength": 0.135,
        "pigment_edge_strength": 0.120,
        "sky_id": 1,
    },
    "golden_afternoon": {
        "paper_tooth_strength": 0.038,
        "paper_sky_protection": 0.64,
        "atmosphere_strength": 0.175,
        "halation_strength": 0.215,
        "halation_threshold": 0.64,
        "tonal_cohesion_strength": 0.145,
        "pigment_edge_strength": 0.115,
        "sky_id": 2,
    },
    "white_night": {
        "paper_tooth_strength": 0.030,
        "paper_sky_protection": 0.52,
        "atmosphere_strength": 0.110,
        "halation_strength": 0.160,
        "halation_threshold": 0.48,
        "tonal_cohesion_strength": 0.125,
        "pigment_edge_strength": 0.105,
        "sky_id": 4,
    },
    "subtle": {
        "paper_tooth_strength": 0.020,
        "atmosphere_strength": 0.055,
        "halation_strength": 0.065,
        "tonal_cohesion_strength": 0.042,
        "pigment_edge_strength": 0.050,
    },
    "impasto_brushwork": {
        "paper_tooth_strength": 0.044,
        "paper_sky_protection": 0.58,
        "atmosphere_strength": 0.130,
        "halation_strength": 0.175,
        "halation_threshold": 0.66,
        "tonal_cohesion_strength": 0.145,
        "pigment_edge_strength": 0.135,
        "impasto_strength": 0.94,
        "impasto_brush_scale": 1.0,
        "impasto_ridge_strength": 0.66,
        "impasto_temp_split": 0.58,
        "highlight_shoulder_rolloff": 0.62,
    },
    "impasto_daylight": {
        "paper_tooth_strength": 0.045,
        "paper_sky_protection": 0.62,
        "atmosphere_strength": 0.145,
        "halation_strength": 0.195,
        "halation_threshold": 0.65,
        "tonal_cohesion_strength": 0.145,
        "pigment_edge_strength": 0.135,
        "impasto_strength": 0.95,
        "impasto_brush_scale": 1.0,
        "impasto_ridge_strength": 0.68,
        "impasto_temp_split": 0.60,
        "highlight_shoulder_rolloff": 0.64,
        "sky_id": 1,
    },
    "impasto_white_night": {
        "paper_tooth_strength": 0.036,
        "paper_sky_protection": 0.45,
        "atmosphere_strength": 0.110,
        "halation_strength": 0.175,
        "halation_threshold": 0.46,
        "tonal_cohesion_strength": 0.135,
        "pigment_edge_strength": 0.120,
        "impasto_strength": 0.92,
        "impasto_brush_scale": 1.05,
        "impasto_ridge_strength": 0.62,
        "impasto_temp_split": 0.52,
        "sky_id": 4,
    },
    "twilight_to_white_night": {
        "paper_tooth_strength": 0.040,
        "paper_sky_protection": 0.50,
        "atmosphere_strength": 0.135,
        "halation_strength": 0.185,
        "halation_threshold": 0.54,
        "tonal_cohesion_strength": 0.145,
        "pigment_edge_strength": 0.125,
        "impasto_strength": 0.92,
        "impasto_brush_scale": 1.02,
        "impasto_ridge_strength": 0.62,
        "impasto_temp_split": 0.56,
        "highlight_shoulder_rolloff": 0.52,
        "twilight_bridge_progress": 0.50,
    },
}


def get_preset(name: str = "default") -> PainterlyPostParams:
    """Return a PainterlyPostParams instance for a named preset."""
    key = (name or "default").strip().lower()
    if key not in PRESETS:
        valid = ", ".join(sorted(PRESETS.keys()))
        raise ValueError(f"Unknown painterly_post preset '{name}'. Valid presets: {valid}")
    return PainterlyPostParams(**PRESETS[key])


def params_from_dict(data: Optional[Dict[str, Any]], base_preset: str = "default") -> PainterlyPostParams:
    """Build PainterlyPostParams from a dict, ignoring unknown keys safely."""
    base = get_preset(base_preset)
    if not data:
        return base
    valid_fields = {f.name for f in dataclasses.fields(PainterlyPostParams)}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return dataclasses.replace(base, **filtered)


def load_params_json(path: str, base_preset: str = "default") -> PainterlyPostParams:
    """Load PainterlyPostParams from a JSON file (either flat or nested under 'painterly_post')."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and isinstance(raw.get("painterly_post"), dict):
        raw = raw["painterly_post"]
    preset_name = raw.get("preset", base_preset) if isinstance(raw, dict) else base_preset
    return params_from_dict(raw if isinstance(raw, dict) else {}, base_preset=preset_name)


# ---------------------------------------------------------------------------
# Fast Float32 Separable Gaussian Approximation (Pure NumPy)
# ---------------------------------------------------------------------------

def _box_blur_1d(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """O(N) separable 1D box blur using cumulative sums with edge-replicate padding."""
    if radius <= 0:
        return arr
    pad_spec = [(0, 0)] * arr.ndim
    pad_spec[axis] = (radius, radius)
    padded = np.pad(arr, pad_spec, mode="edge")

    # Prepend a zero slice along `axis` so cumsum difference yields exact window sums
    zero_shape = list(padded.shape)
    zero_shape[axis] = 1
    zeros = np.zeros(zero_shape, dtype=np.float32)
    cs = np.cumsum(np.concatenate([zeros, padded], axis=axis), axis=axis, dtype=np.float64)

    win = 2 * radius + 1
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(win, None)
    sl_lo[axis] = slice(0, padded.shape[axis] - win + 1)
    out = (cs[tuple(sl_hi)] - cs[tuple(sl_lo)]) / float(win)
    return out.astype(np.float32)


def gaussian_blur_f32(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast 3-pass separable box-blur approximation of a 2D Gaussian in float32.

    Supports both (H, W) and (H, W, C) float32 arrays with zero uint8 quantization.
    """
    if sigma <= 0.25:
        return arr.astype(np.float32, copy=True)
    # Standard 3-pass box radius for Gaussian sigma: r = round(sqrt((12*sigma^2/3 + 1) - 1)/2)
    # Using exact 3-pass ideal width w = sqrt(12*sigma^2/3 + 1) = sqrt(4*sigma^2 + 1)
    w_ideal = math.sqrt(4.0 * sigma * sigma + 1.0)
    r = max(1, int(round((w_ideal - 1.0) * 0.5)))
    out = arr.astype(np.float32, copy=False)
    for _ in range(3):
        out = _box_blur_1d(out, r, axis=0)
        out = _box_blur_1d(out, r, axis=1)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Cold-Press Paper / Gouache Canvas Tooth (Temporally Locked)
# ---------------------------------------------------------------------------

_PAPER_TOOTH_CACHE: Dict[Tuple[int, int, int, int], np.ndarray] = {}


def compute_paper_state(frame_idx: int, hold_cadence: int) -> int:
    """Map frame_idx to deterministic temporal paper state respecting hold cadence."""
    if hold_cadence <= 0:
        return 0
    return int(frame_idx) // int(hold_cadence)


def _sobel_grad_mag(luma: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy Sobel gradient magnitude on a 2D float32 luminance array."""
    p = np.pad(luma, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -1.0 * p[:-2, :-2] + 1.0 * p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - 1.0 * p[2:, :-2] + 1.0 * p[2:, 2:]
    ) * 0.25
    gy = (
        -1.0 * p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - 1.0 * p[:-2, 2:]
        + 1.0 * p[2:, :-2] + 2.0 * p[2:, 1:-1] + 1.0 * p[2:, 2:]
    ) * 0.25
    return np.sqrt(gx * gx + gy * gy + 1e-12).astype(np.float32)


def generate_cold_press_paper(
    height: int,
    width: int,
    seed: int = 20250501,
    scale: float = 1.0,
    frame_idx: int = 0,
    hold_cadence: int = 2,
) -> np.ndarray:
    """Generate resolution-independent cold-press watercolor/gouache paper tooth in [-1, 1].

    Uses a canonical 720p reference grid scaled smoothly to (height, width) so the
    physical grain size looks identical at 720p and 1080p, with a fine organic
    cotton-rag weave and gentle woven fiber directionality (free of chunky speckle).
    Locked deterministically by `(seed, compute_paper_state(frame_idx, hold_cadence))`.
    """
    state = compute_paper_state(frame_idx, hold_cadence)
    scale_q = int(round(max(0.25, float(scale)) * 100))
    cache_key = (height, width, int(seed) + state * 9973, scale_q)
    if cache_key in _PAPER_TOOTH_CACHE:
        return _PAPER_TOOTH_CACHE[cache_key]

    rng = np.random.default_rng((int(seed) + state * 9973) & 0xFFFFFFFF)
    eff_scale = max(0.25, float(scale))

    # Canonical reference grid proportional to aspect ratio at 720p baseline
    aspect = float(width) / max(float(height), 1.0)
    ref_h = max(64, int(round(720.0 / eff_scale)))
    ref_w = max(64, int(round(ref_h * aspect)))

    def _upsample_noise(gh: int, gw: int) -> np.ndarray:
        g = rng.normal(0.0, 1.0, (max(4, gh), max(4, gw))).astype(np.float32)
        u8 = np.clip((g * 0.22 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
        up = np.asarray(Image.fromarray(u8).resize((width, height), Image.BILINEAR), dtype=np.float32)
        return (up / 255.0) - 0.5

    # Fine, organic cold-press cotton-rag weave + subtle woven horizontal/vertical fibers
    n_mid = _upsample_noise(int(ref_h * 0.42), int(ref_w * 0.42))
    n_fine = _upsample_noise(int(ref_h * 0.78), int(ref_w * 0.78))
    fib_h = _upsample_noise(int(ref_h * 0.58), max(8, ref_w // 26))
    fib_v = _upsample_noise(max(8, ref_h // 26), int(ref_w * 0.58))

    tooth = (
        0.26 * n_mid
        + 0.40 * n_fine
        + 0.18 * fib_h
        + 0.16 * fib_v
    ).astype(np.float32)
    # Gentle organic softening so grain reads as woven cold-press paper, not digital speckle
    tooth = gaussian_blur_f32(tooth, sigma=0.55)

    # Normalize to zero-mean unit-ish range [-1, 1]
    tooth = tooth - float(tooth.mean())
    std = float(tooth.std())
    if std > 1e-6:
        tooth = np.clip(tooth / (2.5 * std), -1.0, 1.0)
    tooth = tooth.astype(np.float32)

    if len(_PAPER_TOOTH_CACHE) > 24:
        _PAPER_TOOTH_CACHE.clear()
    _PAPER_TOOTH_CACHE[cache_key] = tooth
    return tooth


# ---------------------------------------------------------------------------
# Stage 2: Scene Lighting & Horizon Detection, Atmospheric Veil, Halation & Tonal Cohesion
# ---------------------------------------------------------------------------

def detect_scene_lighting_and_horizon(img: np.ndarray) -> Dict[str, Any]:
    """Detect scene lighting mode and whether a real sky-to-ground horizon is present.

    Compares upper-third vs lower-third luminance, coolness (B - R), and foliage
    greenness (G - 0.5*(R+B)) so:
      - Daylight meadow shots with sky + grass -> `daylight`, `horizon_detected=True`
      - Top-down nadir meadow hollows (all grass, no sky) -> `daylight`, `horizon_detected=False`
      - Upward/sky `white_night` shots (low luma + cool indigo) -> `white_night`, `horizon_detected=False`
      - Golden afternoon / dusk horizon shots -> `golden_afternoon` / `dusk_twilight`
    """
    img_f32 = (img.astype(np.float32) / 255.0) if img.dtype == np.uint8 else np.clip(img.astype(np.float32), 0.0, 1.0)
    H = img_f32.shape[0]
    third = max(1, H // 3)

    r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    mean_luma = float(luma.mean())
    mean_cool = float((b - r).mean())

    top = img_f32[:third, :, :]
    bot = img_f32[H - third :, :, :]

    top_r, top_g, top_b = float(top[..., 0].mean()), float(top[..., 1].mean()), float(top[..., 2].mean())
    bot_r, bot_g, bot_b = float(bot[..., 0].mean()), float(bot[..., 1].mean()), float(bot[..., 2].mean())

    top_luma = 0.2126 * top_r + 0.7152 * top_g + 0.0722 * top_b
    bot_luma = 0.2126 * bot_r + 0.7152 * bot_g + 0.0722 * bot_b
    top_cool = top_b - top_r
    bot_cool = bot_b - bot_r
    top_green = top_g - 0.5 * (top_r + top_b)
    bot_green = bot_g - 0.5 * (bot_r + bot_b)

    # 1. Classify scene lighting mode & closest palette sky
    top_is_foliage = (top_green > 0.08) and (top_cool < -0.05)
    both_foliage = top_is_foliage and (bot_green > 0.08) and (bot_cool < -0.05)

    if mean_luma < 0.38 and (mean_cool > 0.05 or top_cool > 0.06 or mean_luma < 0.22):
        scene_lighting_mode = "white_night"
        inferred_sky_id = 5 if mean_luma < 0.22 else 4
    elif mean_luma < 0.50 and not both_foliage:
        scene_lighting_mode = "dusk_twilight"
        inferred_sky_id = 3
    elif (not top_is_foliage) and (top_r - top_b > 0.06) and (mean_luma >= 0.50):
        scene_lighting_mode = "golden_afternoon"
        inferred_sky_id = 2
    else:
        scene_lighting_mode = "daylight"
        inferred_sky_id = 1

    # 2. Detect genuine sky-to-ground horizon transition (upper third vs lower third)
    cool_contrast = top_cool - bot_cool
    green_contrast = bot_green - top_green
    luma_contrast = top_luma - bot_luma

    sky_ground_color_split = (cool_contrast > 0.14) and (bot_green > 0.04 or luma_contrast > 0.06)
    dusk_gold_split = (not top_is_foliage) and (
        green_contrast > 0.10
        or (luma_contrast > 0.14 and abs(cool_contrast) > 0.08)
    )
    if scene_lighting_mode == "white_night":
        # Upward white-night sky shots framed by dark ink-grass silhouettes have no
        # sunlit sky-to-ground horizon unless genuine green ground foliage is present.
        horizon_detected = bool((not top_is_foliage) and (bot_green > 0.04) and sky_ground_color_split)
    else:
        horizon_detected = bool((not top_is_foliage) and (sky_ground_color_split or dusk_gold_split))

    return {
        "scene_lighting_mode": scene_lighting_mode,
        "horizon_detected": horizon_detected,
        "inferred_sky_id": int(inferred_sky_id),
        "mean_luma": round(mean_luma, 5),
        "top_cool": round(top_cool, 5),
        "bot_cool": round(bot_cool, 5),
        "top_green": round(top_green, 5),
        "bot_green": round(bot_green, 5),
    }


def infer_sky_id(img_f32: np.ndarray) -> int:
    """Heuristically infer closest `palette.SKIES` id (1..5) from frame luma & color."""
    return int(detect_scene_lighting_and_horizon(img_f32)["inferred_sky_id"])


def _compute_luma_and_sat(img_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / (cmax + 1e-6), 0.0).astype(np.float32)
    return luma, sat


def apply_atmospheric_veil(
    img_f32: np.ndarray,
    sky: Dict[str, Any],
    params: PainterlyPostParams,
    depth: Optional[np.ndarray] = None,
    horizon_detected: bool = True,
) -> np.ndarray:
    """Apply soft aerial perspective / atmospheric veil.

    When float32 `depth` (H, W) in meters is available, uses exponential depth
    attenuation aligned with `palette.apply_aerial_perspective` while keeping
    sky pixels (depth >= 1e4 or non-finite) clean.
    For standalone frames without depth:
      - If `horizon_detected` is False (e.g. top-down nadir meadow or upward night sky),
        attenuates the horizontal horizon atmospheric band to 0.0 so it never washes
        out grass hollows or night skies.
      - If `horizon_detected` is True, applies a focused, restrained horizon mist band
        that unifies distant ridges without lifting foreground shadows.
    """
    strength = float(params.atmosphere_strength)
    if strength <= 1e-6:
        return img_f32

    H, W, _ = img_f32.shape
    horizon_col = sky["horizon"].astype(np.float32)

    if depth is not None and depth.shape[:2] == (H, W):
        d = np.asarray(depth, dtype=np.float32)
        finite_scene = np.isfinite(d) & (d > 0.0) & (d < 1e4)
        d_clean = np.where(finite_scene, d, 0.0)
        fade = np.clip((d_clean - params.atmosphere_near) / max(params.atmosphere_far, 1.0), 0.0, 1.0)
        fade = (1.0 - np.exp(-2.0 * fade)) * strength
        fade = np.where(finite_scene, fade, 0.0).astype(np.float32)
    else:
        if not horizon_detected:
            return img_f32
        # Focused horizon-guided fallback for standalone frames with a real sky/ground horizon
        y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        band_w = max(0.06, min(0.18, float(params.atmosphere_band_width)))
        horizon_band = np.exp(-0.5 * ((y - params.atmosphere_horizon_y) / band_w) ** 2)
        luma, _ = _compute_luma_and_sat(img_f32)
        # Keep foreground shadows & rich meadow hollows completely untouched
        luma_gate = np.clip((luma - 0.50) / 0.34, 0.0, 1.0)
        fade = (horizon_band * luma_gate * strength * 0.60).astype(np.float32)

    return img_f32 * (1.0 - fade[..., None]) + horizon_col[None, None, :] * fade[..., None]


def apply_sunlit_halation(
    img_f32: np.ndarray,
    sky: Dict[str, Any],
    params: PainterlyPostParams,
    scene_lighting_mode: str = "daylight",
) -> np.ndarray:
    """Apply authentic sunlit cream/gold halation in daylight or moonlit silver-blue bloom at night."""
    strength = float(params.halation_strength)
    if strength <= 1e-6:
        return img_f32

    H, _, _ = img_f32.shape
    luma, _ = _compute_luma_and_sat(img_f32)
    is_night = (scene_lighting_mode == "white_night") or (float(sky.get("ambient_mix", 0.0)) >= 0.55)

    if is_night:
        # Adapt threshold to moonlit clouds, white petals, and glowing blue floaters/raindrops
        r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]
        p80 = float(np.percentile(luma, 80))
        p995 = float(np.percentile(luma, 99.5))
        thresh = min(float(params.halation_threshold), max(0.18, p80))
        luma_span = max(p995 - thresh, 0.20)
        luma_excess = np.clip((luma - thresh) / luma_span, 0.0, 1.0)
        if float(params.impasto_macro_petal_sculpt) > 1e-4:
            # Round 9: Protect sculpted macro white petal interior from halation wash-out
            # while allowing soft moonlit bloom around petal rim and floating ink drops!
            petal_guard = np.clip((0.76 - luma) / 0.22, 0.14, 1.0)
            luma_excess = luma_excess * petal_guard

        # Capture luminous blue floaters/raindrops whose Rec.709 luma is modest
        # but whose blue channel and blue-chroma stand out against the indigo sky
        blue_chroma = b - 0.5 * (r + g)
        bc_thresh = max(0.195, float(np.percentile(blue_chroma, 88)))
        bc_excess = np.clip((blue_chroma - bc_thresh) / 0.13, 0.0, 1.0)
        b_gate = np.clip((b - float(np.percentile(b, 72))) / 0.16, 0.0, 1.0)
        floater_excess = bc_excess * b_gate

        excess = np.maximum(luma_excess, floater_excess)
        excess = excess * excess * (3.0 - 2.0 * excess)

        if float(excess.max()) < 1e-4:
            return img_f32

        # Luminous silver-blue moonlit tint
        glow_tint = (
            0.62 * np.array([0.74, 0.86, 1.00], dtype=np.float32)
            + 0.38 * sky["horizon"].astype(np.float32)
        )
        # Boost blue-floater source energy slightly so dark-sky raindrops bloom softly
        bright_src = (img_f32 + 0.16 * floater_excess[..., None] * glow_tint[None, None, :]) * excess[..., None]
        sigma_base = max(1.0, float(params.halation_radius_frac) * float(H))
        bloom_tight = gaussian_blur_f32(bright_src, sigma=max(1.0, sigma_base * 0.65))
        bloom_broad = gaussian_blur_f32(bright_src, sigma=max(2.0, sigma_base * 1.55))
        bloom = 0.52 * bloom_tight + 0.48 * bloom_broad

        eff_strength = strength * 2.55
        halo = bloom * glow_tint[None, None, :] * eff_strength
        return img_f32 + halo * (1.0 - img_f32 * 0.52)

    thresh = float(params.halation_threshold)
    # Warm sunlit cream-gold luminosity aligned with hand-painted gouache sunlight
    glow_tint = (
        0.65 * np.array([1.00, 0.92, 0.72], dtype=np.float32)
        + 0.35 * pal.PAPER_COLOR.astype(np.float32)
    )
    eff_strength = strength * 1.15

    excess = np.clip((luma - thresh) / max(1.0 - thresh, 0.08), 0.0, 1.0)
    excess = excess * excess * (3.0 - 2.0 * excess)

    if float(excess.max()) < 1e-4:
        return img_f32

    bright_src = img_f32 * excess[..., None]
    sigma_base = max(1.0, float(params.halation_radius_frac) * float(H))
    bloom_tight = gaussian_blur_f32(bright_src, sigma=max(1.0, sigma_base * 0.60))
    bloom_broad = gaussian_blur_f32(bright_src, sigma=max(2.0, sigma_base * 1.65))
    bloom = 0.55 * bloom_tight + 0.45 * bloom_broad

    # Soft screen-like luminous bloom that glows over highlights/midtones without fogging deep shadow hollows
    shadow_protect = np.clip((luma - 0.34) / 0.32, 0.18, 1.0)[..., None]
    halo = bloom * glow_tint[None, None, :] * eff_strength * shadow_protect
    return img_f32 + halo * (1.0 - img_f32 * 0.58)


def apply_tonal_cohesion(
    img_f32: np.ndarray,
    sky: Dict[str, Any],
    params: PainterlyPostParams,
    scene_lighting_mode: str = "daylight",
) -> np.ndarray:
    """Luminous gouache tonal cohesion preserving rich saturation and anchored shadows.

    - Daylight / Golden Afternoon: warms highlights toward sunlit cream/gold,
      anchors shadow depth without milky lift, and preserves/enriches gouache midtone chroma.
    - White Night: velvety indigo-navy shadow grounding (no pure-black clipping),
      clean ink-grass silhouette contrast, and subtle moonlit highlight clarity.
    """
    strength = float(params.tonal_cohesion_strength)
    if strength <= 1e-6:
        return img_f32

    luma, sat = _compute_luma_and_sat(img_f32)
    is_night = (scene_lighting_mode == "white_night") or (float(sky.get("ambient_mix", 0.0)) >= 0.55)
    out = img_f32.copy()

    if is_night:
        H, W, _ = img_f32.shape
        r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]

        # 1. Velvety indigo-navy shadow grounding (clean silhouette contrast, zero milky lift)
        p35 = max(0.14, float(np.percentile(luma, 35)))
        shadow_w = np.clip((p35 - luma) / max(p35, 0.08), 0.0, 1.0)
        shadow_w = shadow_w * shadow_w
        # Velvety cool-indigo deepening on dark silhouettes without crushing to pure black
        out[..., 0] *= 1.0 - 0.58 * strength * shadow_w
        out[..., 1] *= 1.0 - 0.48 * strength * shadow_w
        out[..., 2] *= 1.0 - 0.20 * strength * shadow_w

        # 2. Expressive moonlit silver-blue clarity on clouds, white petals & luminous blue floaters
        p78 = max(0.18, float(np.percentile(luma, 78)))
        p995 = float(np.percentile(luma, 99.5))
        hi_luma = np.clip((luma - p78) / max(p995 - p78, 0.18), 0.0, 1.0)
        if float(params.impasto_macro_petal_sculpt) > 1e-4:
            # Round 9: Bell-curve cap on bright macro white petal so tonal cohesion never flattens
            # its sculpted warm-cream / pale-ochre / cool-periwinkle botanical veining into near-white!
            hi_luma = hi_luma * np.clip((0.74 - luma) / 0.22, 0.0, 1.0)
        blue_chroma = b - 0.5 * (r + g)
        bc_thresh = max(0.195, float(np.percentile(blue_chroma, 88)))
        hi_blue = np.clip((blue_chroma - bc_thresh) / 0.14, 0.0, 1.0)
        hi_w = np.maximum(hi_luma, hi_blue * 0.85)
        hi_w = hi_w * hi_w * (3.0 - 2.0 * hi_w)
        out[..., 0] *= 1.0 + 0.55 * strength * hi_w
        out[..., 1] *= 1.0 + 0.72 * strength * hi_w
        out[..., 2] *= 1.0 + 0.92 * strength * hi_w

        # 3. Subtle velvety radial corner/edge framing around the dark ink-grass perimeter
        # (protects bright moonlit clouds, petals & floaters so they glow against the velvety frame)
        yy = np.linspace(-0.92, 1.08, H, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
        r2 = xx * xx + yy * yy
        vignette = np.clip((r2 - 0.42) / 1.38, 0.0, 1.0)
        vignette = vignette * vignette * (3.0 - 2.0 * vignette)
        perim_w = vignette * (1.0 - 0.85 * hi_w)
        out[..., 0] *= 1.0 - 1.55 * strength * perim_w
        out[..., 1] *= 1.0 - 1.35 * strength * perim_w
        out[..., 2] *= 1.0 - 0.65 * strength * perim_w

        # 4. Preserve deep velvety ultramarine saturation in the night sky
        luma_out = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        chroma_gain = 1.0 + 0.45 * strength * (1.0 - 0.45 * hi_w)[..., None]
        out = luma_out + (out - luma_out) * chroma_gain
    else:
        # 1. Authentic warm sunlit cream/gold highlight luminosity (shifts highlight_warmth warmer
        # while keeping airy blue sky saturation intact)
        hi_w = np.clip((luma - 0.64) / 0.30, 0.0, 1.0)
        hi_w = hi_w * hi_w * (3.0 - 2.0 * hi_w)
        warm_scale = 1.18 if scene_lighting_mode == "golden_afternoon" else 1.0
        out[..., 0] *= 1.0 + 0.56 * strength * warm_scale * hi_w
        out[..., 1] *= 1.0 + 0.25 * strength * warm_scale * hi_w
        out[..., 2] *= 1.0 - 0.24 * strength * warm_scale * hi_w

        # 2. Anchor shadow depth (no milky shadow lift; preserve lush meadow hollow contrast)
        p05 = float(np.percentile(luma, 5))
        p35 = float(np.percentile(luma, 35))
        shadow_w = np.clip((p35 - luma) / max(p35 - p05, 0.06), 0.0, 1.0)
        shadow_w = shadow_w * shadow_w
        anchor_scale = 1.0 - 0.58 * strength * shadow_w
        out = out * anchor_scale[..., None]

        # 3. Rich gouache midtone/shadow chroma vibrance (prevents desaturation wash-out)
        luma_out = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        # Concentrate vibrance in midtone/meadow washes while keeping clouds clean
        vibrance_w = np.clip(1.0 - sat * 0.42, 0.38, 1.0) * (1.0 - 0.35 * hi_w)
        chroma_gain = 1.0 + (1.25 * strength * vibrance_w)[..., None]
        out = luma_out + (out - luma_out) * chroma_gain

    return out


def apply_gouache_highlight_rolloff(
    img_f32: np.ndarray,
    strength: float = 0.58,
    scene_lighting_mode: str = "daylight",
) -> np.ndarray:
    """Filmic gouache highlight-shoulder roll-off (Round 7).

    Gently tames extreme yellow-green / lime sunlit highlight peaks into warm,
    creamy sunlit olive-ochre gouache tones while keeping midtone grass vibrance,
    shadow anchoring, blue skies, and white-night frames 100% untouched.
    Pure pixelwise deterministic transform -> preserves bit-exact on-2s cadence lock.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-5 or scene_lighting_mode == "white_night":
        return img_f32

    r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]
    luma, sat = _compute_luma_and_sat(img_f32)

    # Identify hot yellow-green sunlit highlight shoulder (high luma + strong green/yellow excess over blue)
    yg_excess = np.clip((g - b - 0.14) / 0.28, 0.0, 1.0) * np.clip((r - b - 0.08) / 0.26, 0.0, 1.0)
    lime_bias = np.clip((g - r + 0.06) / 0.16, 0.0, 1.0)
    hi_knee = 0.64
    hi_w = np.clip((luma - hi_knee) / 0.24, 0.0, 1.0)
    hi_w = hi_w * hi_w * (3.0 - 2.0 * hi_w)
    sat_w = np.clip((sat - 0.28) / 0.30, 0.0, 1.0)

    # Weight peaks exclusively on bright, hot yellow-green sunlit slopes (zero effect on shadows/midtones/skies!)
    roll_w = hi_w * yg_excess * (0.45 + 0.55 * lime_bias) * (0.35 + 0.65 * sat_w) * strength
    if float(roll_w.max()) < 1e-4:
        return img_f32

    out = img_f32.copy()

    # 1) Soft filmic luminance shoulder compression on hot peaks (prevents harsh blown-out lime slopes)
    luma_span = 0.18
    luma_soft = np.where(
        luma > hi_knee,
        hi_knee + luma_span * np.tanh((luma - hi_knee) / luma_span),
        luma,
    )
    luma_ratio = np.where(luma > 1e-4, luma_soft / np.maximum(luma, 1e-4), 1.0)
    eff_luma_scale = 1.0 - roll_w * (1.0 - luma_ratio) * 0.72
    out = out * eff_luma_scale[..., None]

    # 2) Gently shift hot lime-green peaks toward warm creamy sunlit olive-ochre gouache
    #    (softly eases excess G, warms R slightly, and lifts B slightly to calm neon yellow-green chroma)
    cream_ochre = np.array([0.855, 0.805, 0.545], dtype=np.float32)[None, None, :]
    out_luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
    ochre_luma = 0.2126 * 0.855 + 0.7152 * 0.805 + 0.0722 * 0.545
    target_ochre = np.clip(cream_ochre * (out_luma / ochre_luma), 0.04, 0.94)

    tint_w = (roll_w * 0.44)[..., None]
    out = out * (1.0 - tint_w) + target_ochre * tint_w
    return out.astype(np.float32)


def apply_twilight_to_white_night_bridge(
    img_f32: np.ndarray,
    progress: float,
    sky: Dict[str, Any],
    scene_lighting_mode: str = "dusk_twilight",
) -> np.ndarray:
    """Round 8: Expressive twilight-to-white-night emotional color-temperature bridge (`05-05 -> 05-06`).

    - During golden/dusk twilight (`progress` in (0, 0.55]): deepens the warm amber/ochre twilight
      horizon & backlit cloud/grass rim glow against a rich muted slate-indigo zenith wash.
    - Transitioning into white-night (`progress` in [0.55, 1.0]): smoothly fades amber twilight into
      luminous ultramarine/slate white-night depth with crisp moonlit cloud & floating ink-drop clarity.
    Strictly deterministic, palette-safe (no pure black/white, no pink/magenta or cyan/teal),
    and preserves bit-exact on-2s cadence lock.
    """
    p = float(np.clip(progress, 0.0, 1.0))
    if p <= 1e-4:
        return img_f32

    H, W, _ = img_f32.shape
    r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]
    luma, sat = _compute_luma_and_sat(img_f32)

    # Vertical sky-to-horizon coordinate (0 = zenith top, 1 = lower horizon/grass opening)
    y_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    # Smooth twilight warmth envelope peaks during dusk (p ~ 0.25..0.50), fading cleanly to 0 by p >= 0.72
    if scene_lighting_mode == "white_night":
        warm_env = float(np.clip((0.68 - p) / 0.30, 0.0, 1.0)) * 0.45
        night_env = float(np.clip((p - 0.35) / 0.45, 0.28, 1.0))
    else:
        warm_env = float(np.sin(math.pi * np.clip(p / 0.72, 0.0, 1.0))) * 0.85
        night_env = float(np.clip((p - 0.38) / 0.48, 0.0, 1.0))

    out = img_f32.copy()

    # 1) Warm amber/ochre twilight horizon & sunlit cloud-edge glow vs cool slate-indigo zenith depth
    if warm_env > 1e-4:
        # Horizon/mid-sky warmth (strongest in lower-mid sky & backlit clouds, zero pure white clipping)
        hor_band = np.exp(-0.5 * ((y_norm - 0.58) / 0.28) ** 2)
        zen_band = np.clip((0.52 - y_norm) / 0.52, 0.0, 1.0) ** 1.25
        # Protect dark foreground grass silhouettes from getting washed out by horizon glow
        sky_luma_gate = np.clip((luma - 0.22) / 0.36, 0.0, 1.0)
        amber_col = np.array([0.92, 0.75, 0.40], dtype=np.float32)[None, None, :]
        slate_zen = np.array([0.21, 0.28, 0.47], dtype=np.float32)[None, None, :]

        w_hor = (hor_band * sky_luma_gate * (0.20 * warm_env))[..., None]
        w_zen = (zen_band * sky_luma_gate * (0.16 * warm_env))[..., None]
        out = out * (1.0 - w_hor) + amber_col * w_hor
        out = out * (1.0 - w_zen) + slate_zen * w_zen

    # 2) Luminous ultramarine/slate white-night atmospheric depth & moonlit cloud/floater clarity
    if night_env > 1e-4:
        # Deepen upper sky toward luminous ultramarine-slate while keeping lower horizon airy
        zen_n = np.clip((0.72 - y_norm) / 0.72, 0.0, 1.0)
        ultra_col = np.array([0.13, 0.22, 0.50], dtype=np.float32)[None, None, :]
        # Protect bright white petals, moonlit clouds, and bright cobalt ink drops from darkening
        mid_sky_gate = np.clip((luma - 0.10) / 0.24, 0.0, 1.0) * np.clip((0.68 - luma) / 0.34, 0.0, 1.0)
        w_ultra = (zen_n * mid_sky_gate * (0.18 * night_env))[..., None]
        out = out * (1.0 - w_ultra) + ultra_col * w_ultra

        # Crisp moonlit silver-blue luminance lift on clouds & cobalt ink drops
        # (bell-curve capped below luma=0.78 so bright macro white petals keep their internal gouache brushwork!)
        blue_exc = np.clip((b - 0.5 * (r + g) - 0.16) / 0.20, 0.0, 1.0)
        hi_cloud = np.clip((luma - 0.34) / 0.24, 0.0, 1.0) * np.clip((0.78 - luma) / 0.24, 0.0, 1.0)
        luminous_w = np.maximum(hi_cloud, blue_exc * 0.72) * (0.12 * night_env)
        moon_tint = np.array([0.74, 0.84, 0.96], dtype=np.float32)[None, None, :]
        out = out + (moon_tint - out * 0.35) * luminous_w[..., None]

    return np.clip(out, 0.032, 0.962).astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 3: Gouache Pigment Edge Richness (No Ringing / Halos)
# ---------------------------------------------------------------------------

def apply_pigment_edge_richness(
    img_f32: np.ndarray,
    params: PainterlyPostParams,
) -> np.ndarray:
    """Subtle watercolor/gouache pigment edge pooling along natural brush boundaries.

    Uses an edge-gated, strictly clamped Difference-of-Gaussians combined with
    gentle local chroma concentration so natural brush boundaries gain tactile
    pigment richness and preserve/improve directional edge coherence without
    ringing, white sharpening halos, or flat-sky noise amplification.
    """
    strength = float(params.pigment_edge_strength)
    if strength <= 1e-6:
        return img_f32

    H, _, _ = img_f32.shape
    luma, _ = _compute_luma_and_sat(img_f32)
    grad_mag = _sobel_grad_mag(luma)

    # Gate pooling to real brush/silhouette transitions so smooth washes stay serene
    g_ref = float(np.percentile(grad_mag, 80)) + 1e-5
    edge_gate = np.clip(grad_mag / g_ref, 0.0, 1.0)
    edge_gate = edge_gate * (0.45 + 0.55 * edge_gate)

    sigma_fine = max(0.85, float(params.pigment_edge_radius_frac) * float(H) * 0.50)
    sigma_broad = max(2.2, float(params.pigment_edge_radius_frac) * float(H) * 1.55)

    blur_fine = gaussian_blur_f32(luma, sigma=sigma_fine)
    blur_broad = gaussian_blur_f32(luma, sigma=sigma_broad)
    detail = blur_fine - blur_broad

    # Asymmetric gouache pigment pooling: gently concentrates pigment along dark
    # brush rims while keeping bright edge overshoot strictly restrained
    pos_detail = np.maximum(detail, 0.0) * 0.55
    neg_detail = np.minimum(detail, 0.0) * 1.25
    pooled = (pos_detail + neg_detail) * (strength * 2.5) * edge_gate

    clamp_lim = float(params.pigment_edge_clamp)
    pooled = np.clip(pooled, -clamp_lim, clamp_lim * 0.65)

    # Protect near-white highlights and near-black depths from ringing
    mid_gate = np.clip(1.0 - np.abs(luma - 0.48) * 1.35, 0.28, 1.0)
    luma_delta = (pooled * mid_gate)

    out = img_f32 + luma_delta[..., None]

    # Subtle watercolor/gouache chroma pooling where pigment settles along edges
    pool_mag = np.clip(np.abs(luma_delta) * 2.6, 0.0, 0.12)
    luma_out = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
    out = luma_out + (out - luma_out) * (1.0 + pool_mag[..., None])
    return out


def apply_sky_gradient_debanding_and_dither(
    img_f32: np.ndarray,
    params: PainterlyPostParams,
    frame_idx: int = 0,
    scene_lighting_mode: str = "daylight",
) -> np.ndarray:
    """Round 16: Eliminate subtle 8-bit sky-gradient banding & enrich paper-tooth atmospheric dithering.

    Operates strictly in smooth, low-gradient atmospheric sky washes across daylight, twilight,
    and white-night cuts:
      1. Smooth multi-stop tonal micro-smoothing dissolves subtle 8-bit contour steps without
         softening clouds, petals, ink drops, silhouettes, or grass edges (strictly residual-gated).
      2. Fine, zero-mean, temporally locked cold-press paper-tooth atmospheric dithering (honoring
         `paper_hold_cadence`, e.g. bit-exact on-2s lock when `paper_hold_cadence=2` or static lock
         when `0`) breaks up quantization bands across daylight, dusk/twilight, and white-night skies
         with zero shimmer/boil while preserving mean exposure, shadow anchoring, and edge coherence.
    """
    strength = float(np.clip(params.sky_deband_dither_strength, 0.0, 0.08))
    if strength <= 1e-6:
        return img_f32

    H, W, _ = img_f32.shape
    r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]
    luma, sat = _compute_luma_and_sat(img_f32)
    grad_mag = _sobel_grad_mag(luma)

    # Smooth low-gradient atmospheric wash gate (zero effect on crisp brush/character/grass edges!)
    flat_gate = np.clip(1.0 - grad_mag / 0.024, 0.0, 1.0)
    flat_gate = flat_gate * flat_gate * (3.0 - 2.0 * flat_gate)

    is_night = scene_lighting_mode == "white_night"
    is_twilight = scene_lighting_mode in ("dusk_twilight", "golden_afternoon")
    if is_night:
        # Smooth ultramarine/indigo night sky washes (protects dark ink silhouettes & bright petals/drops)
        sky_gate = (
            np.clip((b - r - 0.04) / 0.12, 0.0, 1.0)
            * np.clip((luma - 0.06) / 0.14, 0.0, 1.0)
            * np.clip((0.62 - luma) / 0.24, 0.0, 1.0)
        )
        chroma_bias = np.array([0.86, 0.96, 1.14], dtype=np.float32)
    elif is_twilight:
        # Smooth amber-horizon to cool-slate twilight sky washes (protects dark backlit grass)
        sky_gate = (
            np.clip((luma - 0.16) / 0.22, 0.0, 1.0)
            * np.clip((0.92 - luma) / 0.18, 0.25, 1.0)
            * np.clip(1.0 - np.clip((g - np.maximum(r, b) - 0.03) / 0.10, 0.0, 1.0), 0.0, 1.0)
        )
        chroma_bias = np.array([1.06, 1.00, 0.94], dtype=np.float32)
    else:
        # Smooth daylight blue/horizon sky washes (strictly excludes green meadow grass!)
        not_grass = np.clip((b - g * 0.88 + 0.04) / 0.12, 0.0, 1.0)
        sky_gate = not_grass * np.clip((luma - 0.42) / 0.24, 0.0, 1.0)
        chroma_bias = np.array([0.96, 1.00, 1.06], dtype=np.float32)

    eff_mask = (flat_gate * sky_gate).astype(np.float32)
    if float(eff_mask.max()) < 1e-4:
        return img_f32

    # 1) Residual-gated smooth multi-stop tonal de-banding (dissolves faint 1-3 LSB gradient steps only)
    sigma_db = max(1.6, 0.0040 * float(H))
    blurred = gaussian_blur_f32(img_f32, sigma=sigma_db)
    diff = blurred - img_f32
    max_abs_diff = np.max(np.abs(diff), axis=2)
    # Only smooth tiny quantization steps (< 0.022); real cloud edges & details stay 100% crisp!
    step_gate = np.clip(1.0 - max_abs_diff / 0.022, 0.0, 1.0)
    deband_w = (eff_mask * step_gate * 0.32)[..., None]
    out = img_f32 + diff * deband_w

    # 2) Fine, zero-mean, temporally locked cold-press paper-tooth atmospheric dithering
    tooth = generate_cold_press_paper(
        H, W,
        seed=int(params.seed) + 16021,
        scale=max(0.65, float(params.paper_scale) * 0.82),
        frame_idx=frame_idx,
        hold_cadence=params.paper_hold_cadence,
    )
    tooth_fine = tooth - gaussian_blur_f32(tooth, sigma=1.45)
    tooth_fine = tooth_fine - float(tooth_fine.mean())
    tf_std = float(tooth_fine.std())
    if tf_std > 1e-6:
        tooth_fine = np.clip(tooth_fine / (2.6 * tf_std), -1.0, 1.0).astype(np.float32)

    dither = (tooth_fine * eff_mask * strength)[..., None] * chroma_bias[None, None, :]
    out = out + dither
    return out.astype(np.float32)


def apply_rack_focus_painterly_dof(
    img_f32: np.ndarray,
    params: PainterlyPostParams,
    frame_idx: int = 0,
    scene_lighting_mode: str = "white_night",
) -> np.ndarray:
    """Round 17: Subtle rack-focus depth-of-field cues (painterly bokeh-wash modulation +
    focal breathing) bridging `05-05a` twilight meadow into `05-05b` veined macro white petal.

    Strictly deterministic, temporally locked on-2s (`paper_hold_cadence=2`), preserving
    zero forbidden colors and keeping Round 9's veined macro white petal razor-crisp.
    """
    strength = float(np.clip(params.rack_focus_dof_strength, 0.0, 1.0))
    if strength <= 1e-4:
        return img_f32

    H, W, _ = img_f32.shape
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    luma, sat = _compute_luma_and_sat(img_f32)

    # Spatially locked cold-press tooth gives the out-of-focus wash a painterly watercolor/gouache feel
    tooth = generate_cold_press_paper(
        H, W,
        seed=int(params.seed) + 17055,
        scale=max(0.85, float(params.paper_scale)),
        frame_idx=frame_idx,
        hold_cadence=params.paper_hold_cadence,
    )
    tooth_mod = np.clip(0.82 + 0.36 * tooth, 0.55, 1.15).astype(np.float32)

    if str(params.rack_focus_mode) == "macro_petal":
        # `05-05b` macro white petal: keep bright veined petal 100% crisp while softening the
        # surrounding midnight-indigo sky into a creamy painterly bokeh-wash!
        petal_core = np.clip((luma - 0.36) / 0.24, 0.0, 1.0) * np.clip(1.0 - sat * 1.45, 0.15, 1.0)
        petal_protect = np.clip(gaussian_blur_f32(petal_core.astype(np.float32), sigma=max(2.0, 0.009 * float(H))) * 1.65, 0.0, 1.0)
        r_ctr = np.sqrt(((xx - 0.50) * 1.05) ** 2 + ((yy - 0.54) * 1.15) ** 2)
        bg_mask = (1.0 - petal_protect) * np.clip(0.55 + 0.65 * r_ctr, 0.0, 1.0)
        sigma_bokeh = max(2.2, 0.0085 * float(H) * (0.70 + 0.45 * strength))
        bokeh_wash = gaussian_blur_f32(img_f32, sigma=sigma_bokeh)
        # Subtle luminous moonlit-indigo bokeh bloom in soft background sky
        bokeh_tint = np.array([0.145, 0.228, 0.465], dtype=np.float32)[None, None, :]
        bokeh_wash = bokeh_wash * 0.92 + bokeh_tint * 0.08
        blend_w = np.clip(bg_mask * (0.52 * strength) * tooth_mod, 0.0, 0.62)[..., None]
        out = img_f32 * (1.0 - blend_w) + bokeh_wash * blend_w
        # Gentle peripheral focal-breathing framing (never lifts shadows or darkens petal)
        vig = np.clip((r_ctr - 0.42) / 0.52, 0.0, 1.0) * (1.0 - petal_protect)
        out = out * (1.0 - (0.065 * strength * vig)[..., None])
        return out.astype(np.float32)

    # Default: `"twilight_pull"` (`05-05a` twilight meadow pulling focus forward toward floating petals & foreground rims)
    # Keep foreground grass rims (bottom band) & bright floating petals sharp; soften upper distant sky & outer corners
    petal_bright = np.clip((luma - 0.52) / 0.22, 0.0, 1.0)
    petal_protect = np.clip(gaussian_blur_f32(petal_bright.astype(np.float32), sigma=max(1.5, 0.006 * float(H))) * 1.5, 0.0, 1.0)
    fg_grass_protect = np.clip((yy - 0.62) / 0.22, 0.0, 1.0)
    r_edge = np.sqrt(((xx - 0.50) * 1.10) ** 2 + ((yy - 0.56) * 1.10) ** 2)
    sky_bg = np.clip((0.68 - yy) / 0.42, 0.0, 1.0)
    dof_mask = np.clip((0.65 * sky_bg + 0.45 * np.clip((r_edge - 0.34) / 0.48, 0.0, 1.0)), 0.0, 1.0)
    dof_mask = dof_mask * (1.0 - 0.85 * petal_protect) * (1.0 - 0.72 * fg_grass_protect)

    sigma_twi = max(1.6, 0.0055 * float(H) * (0.75 + 0.50 * strength))
    soft_bg = gaussian_blur_f32(img_f32, sigma=sigma_twi)
    blend_w = np.clip(dof_mask * (0.44 * strength) * tooth_mod, 0.0, 0.50)[..., None]
    out = img_f32 * (1.0 - blend_w) + soft_bg * blend_w
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 4: Strict Palette Safety Guard
# ---------------------------------------------------------------------------

def enforce_palette_safety(
    img_f32: np.ndarray,
    min_value: float = 0.032,
    max_value: float = 0.962,
) -> np.ndarray:
    """Softly guard against all 4 `palette.check_forbidden_colors` violations.

    - Prevents pure black (<0.02) and pure white (>0.985) via soft rolloff + clamp.
    - Softly neutralizes any accidental cyan/teal (hue in [144, 200], sat > 0.15)
      or pink/magenta (hue in [290, 356], sat > 0.17) drift while leaving valid
      cobalt/ultramarine/grass/gold hues completely untouched.
    """
    out = img_f32.copy()
    # Soft highlight rolloff above 0.90 to avoid flat digital clipping
    hi_knee = 0.90
    span = max(max_value - hi_knee, 0.02)
    out = np.where(
        out > hi_knee,
        hi_knee + span * np.tanh((out - hi_knee) / span),
        out,
    )
    out = np.clip(out, min_value, max_value)

    r, g, b = out[..., 0], out[..., 1], out[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / (cmax + 1e-6), 0.0)

    hue = np.zeros_like(cmax)
    mask = delta > 1e-5
    mr = mask & (cmax == r)
    mg = mask & (cmax == g) & (~mr)
    mb = mask & (~mr) & (~mg)
    hue[mr] = 60.0 * (((g[mr] - b[mr]) / delta[mr]) % 6.0)
    hue[mg] = 60.0 * (((b[mg] - r[mg]) / delta[mg]) + 2.0)
    hue[mb] = 60.0 * (((r[mb] - g[mb]) / delta[mb]) + 4.0)

    cyan_bad = (sat > 0.15) & (hue >= 144.0) & (hue <= 200.0)
    pink_bad = (sat > 0.17) & (hue >= 290.0) & (hue <= 356.0)
    bad = cyan_bad | pink_bad
    if np.any(bad):
        # Exact blend factor toward neutral luminance L so resulting HSV saturation == target_sat:
        # (k * delta) / (k * cmax + (1 - k) * L) = target_sat
        lum_b = (0.2126 * r[bad] + 0.7152 * g[bad] + 0.0722 * b[bad])
        cmax_b = cmax[bad]
        delta_b = delta[bad]
        target_sat = 0.12
        denom = np.maximum(delta_b - target_sat * (cmax_b - lum_b), 1e-5)
        keep = np.clip((target_sat * lum_b) / denom, 0.0, 0.85).astype(np.float32)[:, None]
        out[bad] = out[bad] * keep + lum_b[:, None] * (1.0 - keep)

    return np.clip(out, min_value, max_value).astype(np.float32)


# ---------------------------------------------------------------------------
# Main Pipeline Entry Point
# ---------------------------------------------------------------------------

def apply_painterly_post(
    img: np.ndarray,
    params: Optional[PainterlyPostParams | Dict[str, Any]] = None,
    depth: Optional[np.ndarray] = None,
    frame_idx: int = 0,
    sky_id: Optional[int] = None,
    prev_img: Optional[np.ndarray] = None,
    flow_uv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run the full painterly atmospheric & medium post-compositing pipeline.

    Args:
        img: RGB image array of shape (H, W, 3), either uint8 [0..255] or float32 [0..1].
        params: PainterlyPostParams, dict of overrides, or None for default preset.
        depth: Optional float32 depth map of shape (H, W) in meters.
        frame_idx: Frame index used for deterministic temporal paper cadence locking.
        sky_id: Optional override for `palette.SKIES` id (1..5). If None/0, uses
            `params.sky_id` or auto-infers from frame mood.

    Returns:
        (processed_img, info_dict) where `processed_img` matches input dtype and
        `info_dict` contains `palette_audit`, `resolved_sky_id`, `paper_state`,
        and `used_depth`.
    """
    if params is None:
        cfg = PainterlyPostParams()
    elif isinstance(params, dict):
        cfg = params_from_dict(params)
    else:
        cfg = params

    is_u8 = img.dtype == np.uint8
    img_f32 = (img.astype(np.float32) / 255.0) if is_u8 else np.clip(img.astype(np.float32), 0.0, 1.0)

    scene_info = detect_scene_lighting_and_horizon(img_f32)
    horizon_detected = bool(scene_info["horizon_detected"])
    scene_lighting_mode = str(scene_info["scene_lighting_mode"])

    if not cfg.enabled:
        audit = pal.check_forbidden_colors(img_f32)
        out = img.copy()
        return out, {
            "enabled": False,
            "resolved_sky_id": int(sky_id or cfg.sky_id or scene_info["inferred_sky_id"]),
            "scene_lighting_mode": scene_lighting_mode,
            "horizon_detected": horizon_detected,
            "paper_state": compute_paper_state(frame_idx, cfg.paper_hold_cadence),
            "used_depth": False,
            "palette_audit": audit,
        }

    H, W, _ = img_f32.shape
    resolved_sky_id = int(sky_id) if (sky_id is not None and int(sky_id) in pal.SKIES) else (
        int(cfg.sky_id) if int(cfg.sky_id) in pal.SKIES else int(scene_info["inferred_sky_id"])
    )
    sky = pal.get_sky(resolved_sky_id)
    # If caller explicitly forced a night/gold sky preset, honor its lighting mode
    explicit_sky = (sky_id is not None and int(sky_id) in pal.SKIES) or (int(cfg.sky_id) in pal.SKIES)
    if explicit_sky:
        if resolved_sky_id in (4, 5):
            scene_lighting_mode = "white_night"
        elif resolved_sky_id == 3:
            scene_lighting_mode = "dusk_twilight"
        elif resolved_sky_id == 2:
            scene_lighting_mode = "golden_afternoon"
    elif scene_lighting_mode == "white_night":
        # Smoothly blend night sky horizon tint between SKIES[5] (mean_luma <= 0.19)
        # and SKIES[4] (mean_luma >= 0.25) so continuous night shots never pop when
        # mean_luma drifts across 0.22.
        t_night = float(np.clip((scene_info["mean_luma"] - 0.19) / 0.06, 0.0, 1.0))
        sky = dict(sky)
        sky["horizon"] = (
            (1.0 - t_night) * pal.get_sky(5)["horizon"].astype(np.float32)
            + t_night * pal.get_sky(4)["horizon"].astype(np.float32)
        )

    # 0. Structure-tensor guided thick-paint impasto brushwork synthesis (when enabled)
    used_impasto = False
    if float(cfg.impasto_strength) > 1e-4:
        import impasto_engine as imp_eng
        tooth_imp = generate_cold_press_paper(
            H, W,
            seed=cfg.seed,
            scale=cfg.paper_scale,
            frame_idx=0,  # Spatially locked tooth for stroke interaction (zero temporal boil!)
            hold_cadence=0,
        )
        imp_frame_idx = 0 if int(cfg.paper_hold_cadence) <= 0 else int(frame_idx)
        img_f32 = imp_eng.apply_impasto_brushwork(
            img_f32,
            tooth_buf=tooth_imp,
            strength=float(cfg.impasto_strength),
            brush_scale=float(cfg.impasto_brush_scale),
            ridge_strength=float(cfg.impasto_ridge_strength),
            temp_split=float(cfg.impasto_temp_split),
            scene_lighting_mode=scene_lighting_mode,
            seed=cfg.seed,
            frame_idx=imp_frame_idx,
            prev_img=prev_img,
            flow_uv=flow_uv,
            wind_advect_strength=float(cfg.impasto_wind_advect),
            depth=depth,
            velocity_energy=float(cfg.impasto_velocity_energy),
            overhead_figure_integrate=float(cfg.impasto_overhead_figure_integrate),
            macro_petal_sculpt=float(cfg.impasto_macro_petal_sculpt),
            rolling_sky_sculpt=float(cfg.impasto_rolling_sky_sculpt),
            backlit_plume_sculpt=float(cfg.impasto_backlit_plume_sculpt),
            hand_diagonal_lean=float(cfg.impasto_hand_diagonal_lean),
            white_night_particle_sculpt=float(cfg.impasto_white_night_particle_sculpt),
            straw_hat_skirt_sculpt=float(cfg.impasto_straw_hat_skirt_sculpt),
            horizon_cumulus_sculpt=float(cfg.impasto_horizon_cumulus_sculpt),
            twilight_grass_petal_sculpt=float(cfg.impasto_twilight_grass_petal_sculpt),
            kinetic_smear_strength=float(cfg.impasto_kinetic_smear_strength),
            kinetic_smear_mode=str(cfg.impasto_kinetic_smear_mode),
            kinetic_smear_velocity=float(cfg.impasto_kinetic_smear_velocity),
            sakuga_speed_lines_strength=float(cfg.sakuga_speed_lines_strength),
            sakuga_speed_lines_mode=str(cfg.sakuga_speed_lines_mode),
            sakuga_speed_lines_velocity=float(cfg.sakuga_speed_lines_velocity),
            sakuga_05_04b_arrival_gust=float(cfg.sakuga_05_04b_arrival_gust),
            sakuga_05_05b_lead_swirl=float(cfg.sakuga_05_05b_lead_swirl),
            sakuga_05_06a_arrival_drift=float(cfg.sakuga_05_06a_arrival_drift),
        )
        used_impasto = True

    # 1. Atmospheric depth veil (depth-guided or horizon-aware fallback)
    used_depth = bool(depth is not None and depth.shape[:2] == (H, W))
    out = apply_atmospheric_veil(img_f32, sky, cfg, depth=depth, horizon_detected=horizon_detected)

    # 2. Warm sunlit cream/gold halation (daylight) or moonlit silver-blue bloom (night)
    out = apply_sunlit_halation(out, sky, cfg, scene_lighting_mode=scene_lighting_mode)

    # 3. Luminous gouache tonal cohesion (anchored shadows, preserved saturation)
    out = apply_tonal_cohesion(out, sky, cfg, scene_lighting_mode=scene_lighting_mode)

    # 3b. Round 7: Filmic gouache highlight-shoulder roll-off (creamy sunlit olive-ochre peaks)
    if float(cfg.highlight_shoulder_rolloff) > 1e-5:
        out = apply_gouache_highlight_rolloff(
            out,
            strength=float(cfg.highlight_shoulder_rolloff),
            scene_lighting_mode=scene_lighting_mode,
        )

    # 3c. Round 8: Twilight-to-white-night emotional atmospheric color-temperature bridge (`05-05 -> 05-06`)
    if float(cfg.twilight_bridge_progress) > 1e-4:
        out = apply_twilight_to_white_night_bridge(
            out,
            progress=float(cfg.twilight_bridge_progress),
            sky=sky,
            scene_lighting_mode=scene_lighting_mode,
        )

    # 3d. Round 17: Subtle rack-focus depth-of-field painterly bokeh-wash cues (`05-05a -> 05-05b`)
    if float(cfg.rack_focus_dof_strength) > 1e-4:
        out = apply_rack_focus_painterly_dof(
            out,
            cfg,
            frame_idx=frame_idx,
            scene_lighting_mode=scene_lighting_mode,
        )

    # 4. Watercolor/gouache pigment edge pooling (edge-gated, clamped, zero ringing)
    out = apply_pigment_edge_richness(out, cfg)

    # 5. Edge-aware cold-press paper / gouache canvas tooth (temporally locked)
    paper_state = compute_paper_state(frame_idx, cfg.paper_hold_cadence)
    if cfg.paper_tooth_strength > 1e-6:
        tooth = generate_cold_press_paper(
            H, W,
            seed=cfg.seed,
            scale=cfg.paper_scale,
            frame_idx=frame_idx,
            hold_cadence=cfg.paper_hold_cadence,
        )
        luma, sat = _compute_luma_and_sat(out)
        # Protect bright, airy low-saturation skies from getting dirtied by paper troughs
        bright_sky_mask = np.clip((luma - 0.68) / 0.28, 0.0, 1.0) * np.clip(1.0 - sat * 1.8, 0.2, 1.0)
        sky_mod = 1.0 - cfg.paper_sky_protection * bright_sky_mask

        # Edge-attenuation mask: full subtle weave in broad gouache washes/midtones,
        # smoothly attenuated across crisp brush/ink edges so edge_coherence stays high
        grad_mag = _sobel_grad_mag(luma)
        g_ref = float(np.percentile(grad_mag, 85)) + 1e-5
        edge_norm = np.clip(grad_mag / g_ref, 0.0, 1.0)
        edge_mod = 1.0 - float(cfg.paper_edge_protection) * np.power(edge_norm, 0.75)

        mod_w = sky_mod * edge_mod
        tooth_eff = np.where(tooth < 0.0, tooth * mod_w, tooth * (0.55 + 0.45 * mod_w))
        out = out * (1.0 + (cfg.paper_tooth_strength * tooth_eff)[..., None])

    # 5b. Round 16: Cross-cut sky-gradient de-banding & temporally locked paper-tooth atmospheric dithering
    if float(cfg.sky_deband_dither_strength) > 1e-6:
        out = apply_sky_gradient_debanding_and_dither(
            out,
            cfg,
            frame_idx=frame_idx,
            scene_lighting_mode=scene_lighting_mode,
        )

    # 5c. Sakuga Exploration: Optional cut-climax high-contrast tonal snap & rim-light impact accent
    if float(cfg.sakuga_impact_accent) > 1e-4:
        import impasto_engine as imp_eng
        out = imp_eng.apply_sakuga_impact_frame_accent(
            out,
            strength=float(cfg.sakuga_impact_accent),
            mode=str(cfg.sakuga_impact_mode),
            frame_idx=frame_idx,
        )

    # 6. Strict palette boundary safety
    if cfg.enforce_palette_safety:
        out = enforce_palette_safety(out, min_value=cfg.min_value, max_value=cfg.max_value)
    else:
        out = np.clip(out, 0.0, 1.0)

    audit = pal.check_forbidden_colors(out)
    out_img = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8) if is_u8 else out

    return out_img, {
        "enabled": True,
        "resolved_sky_id": resolved_sky_id,
        "sky_name": sky["name"],
        "scene_lighting_mode": scene_lighting_mode,
        "horizon_detected": horizon_detected,
        "paper_state": paper_state,
        "used_depth": used_depth,
        "used_impasto": used_impasto,
        "palette_audit": audit,
    }


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Apply painterly atmospheric & medium post-compositing to a frame or directory."
    )
    ap.add_argument("--input", required=True, help="Input image file or directory of PNG/JPG frames.")
    ap.add_argument("--output", required=True, help="Output image file or directory.")
    ap.add_argument("--preset", default="default", choices=sorted(PRESETS.keys()))
    ap.add_argument("--params", default=None, help="Optional JSON file overriding post-compositor parameters.")
    ap.add_argument("--sky-id", type=int, default=None, help="Optional explicit sky id (1..5).")
    ap.add_argument("--frame-idx", type=int, default=0, help="Starting frame index for temporal paper lock.")
    args = ap.parse_args(argv)

    cfg = load_params_json(args.params, base_preset=args.preset) if args.params else get_preset(args.preset)

    in_path = Path(args.input)
    out_path = Path(args.output)

    if in_path.is_file():
        img = np.asarray(Image.open(in_path).convert("RGB"))
        processed, info = apply_painterly_post(img, cfg, frame_idx=args.frame_idx, sky_id=args.sky_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(processed).save(out_path)
        print(json.dumps({"input": str(in_path), "output": str(out_path), **info}, indent=2))
        return 0

    if in_path.is_dir():
        out_path.mkdir(parents=True, exist_ok=True)
        exts = {".png", ".jpg", ".jpeg"}
        files = sorted(p for p in in_path.iterdir() if p.suffix.lower() in exts)
        warnings = 0
        prev_frame = None
        for idx, fp in enumerate(files):
            img = np.asarray(Image.open(fp).convert("RGB"))
            processed, info = apply_painterly_post(
                img, cfg, frame_idx=args.frame_idx + idx, sky_id=args.sky_id, prev_img=prev_frame
            )
            prev_frame = img
            Image.fromarray(processed).save(out_path / fp.name)
            if not info["palette_audit"]["ok"]:
                warnings += 1
        print(f"Processed {len(files)} frames -> {out_path} (forbidden_color_warnings={warnings})")
        return 0

    raise FileNotFoundError(f"Input path not found: {in_path}")


if __name__ == "__main__":
    raise SystemExit(main())
