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
    paper_tooth_strength: float = 0.028
    paper_scale: float = 1.0
    paper_sky_protection: float = 0.65
    paper_hold_cadence: int = 2  # 0 = static lock, 1 = per-frame, 2 = on-2s, 3 = on-3s
    seed: int = 20250501

    # 2. Atmospheric depth & sunlit lighting cohesion
    atmosphere_strength: float = 0.080
    atmosphere_near: float = 35.0
    atmosphere_far: float = 280.0
    atmosphere_horizon_y: float = 0.48
    atmosphere_band_width: float = 0.24
    halation_strength: float = 0.070
    halation_threshold: float = 0.78
    halation_radius_frac: float = 0.018
    tonal_cohesion_strength: float = 0.045
    sky_id: int = 0  # 0 = auto-detect from frame mood; 1..5 = palette.SKIES[sky_id]

    # 3. Gouache pigment edge richness
    pigment_edge_strength: float = 0.055
    pigment_edge_radius_frac: float = 0.0042
    pigment_edge_clamp: float = 0.055

    # 4. Palette & gamut safety
    min_value: float = 0.032
    max_value: float = 0.962
    enforce_palette_safety: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {},
    "daylight_meadow": {
        "paper_tooth_strength": 0.030,
        "paper_sky_protection": 0.68,
        "atmosphere_strength": 0.085,
        "halation_strength": 0.075,
        "tonal_cohesion_strength": 0.048,
        "pigment_edge_strength": 0.058,
        "sky_id": 1,
    },
    "golden_afternoon": {
        "paper_tooth_strength": 0.030,
        "paper_sky_protection": 0.60,
        "atmosphere_strength": 0.095,
        "halation_strength": 0.090,
        "halation_threshold": 0.74,
        "tonal_cohesion_strength": 0.055,
        "pigment_edge_strength": 0.055,
        "sky_id": 2,
    },
    "white_night": {
        "paper_tooth_strength": 0.024,
        "paper_sky_protection": 0.50,
        "atmosphere_strength": 0.055,
        "halation_strength": 0.040,
        "halation_threshold": 0.68,
        "tonal_cohesion_strength": 0.040,
        "pigment_edge_strength": 0.050,
        "sky_id": 4,
    },
    "subtle": {
        "paper_tooth_strength": 0.018,
        "atmosphere_strength": 0.045,
        "halation_strength": 0.040,
        "tonal_cohesion_strength": 0.025,
        "pigment_edge_strength": 0.032,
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
    physical grain size looks identical at 720p and 1080p, with multi-scale dimples
    and subtle woven cotton fiber directionality. Locked deterministically by
    `(seed, compute_paper_state(frame_idx, hold_cadence))`.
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

    # Three octaves of organic cold-press dimples (coarse valley, medium tooth, fine fiber)
    def _upsample_noise(gh: int, gw: int) -> np.ndarray:
        g = rng.normal(0.0, 1.0, (max(4, gh), max(4, gw))).astype(np.float32)
        u8 = np.clip((g * 0.22 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
        up = np.asarray(Image.fromarray(u8).resize((width, height), Image.BILINEAR), dtype=np.float32)
        return (up / 255.0) - 0.5

    n_coarse = _upsample_noise(ref_h // 8, ref_w // 8)
    n_mid = _upsample_noise(ref_h // 3, ref_w // 3)
    n_fine = _upsample_noise(int(ref_h * 0.65), int(ref_w * 0.65))

    # Subtle anisotropic woven paper fibers (gentle horizontal & vertical weave)
    fib_h = _upsample_noise(ref_h // 2, max(6, ref_w // 36))
    fib_v = _upsample_noise(max(6, ref_h // 36), ref_w // 2)

    tooth = (
        0.38 * n_coarse
        + 0.36 * n_mid
        + 0.16 * n_fine
        + 0.06 * fib_h
        + 0.04 * fib_v
    )
    # Normalize to zero-mean unit-ish range [-1, 1]
    tooth = tooth - float(tooth.mean())
    std = float(tooth.std())
    if std > 1e-6:
        tooth = np.clip(tooth / (2.4 * std), -1.0, 1.0)
    tooth = tooth.astype(np.float32)

    if len(_PAPER_TOOTH_CACHE) > 24:
        _PAPER_TOOTH_CACHE.clear()
    _PAPER_TOOTH_CACHE[cache_key] = tooth
    return tooth


# ---------------------------------------------------------------------------
# Stage 2: Sky Mood Auto-Inference, Atmospheric Veil, Halation & Tonal Cohesion
# ---------------------------------------------------------------------------

def infer_sky_id(img_f32: np.ndarray) -> int:
    """Heuristically infer closest `palette.SKIES` id (1..5) from frame luma & color."""
    r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    mean_luma = float(luma.mean())
    top_slice = img_f32[: max(1, img_f32.shape[0] // 3), :, :]
    top_r = float(top_slice[..., 0].mean())
    top_b = float(top_slice[..., 2].mean())

    if mean_luma < 0.24:
        return 5
    if mean_luma < 0.38 and top_b > top_r + 0.04:
        return 4
    if mean_luma < 0.50 and top_r > top_b - 0.02:
        return 3
    if top_r > top_b + 0.06 and mean_luma > 0.55:
        return 2
    return 1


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
) -> np.ndarray:
    """Apply soft aerial perspective / atmospheric veil.

    When float32 `depth` (H, W) in meters is available, uses exponential depth
    attenuation aligned with `palette.apply_aerial_perspective` while keeping
    sky pixels (depth >= 1e4 or non-finite) clean.
    For standalone frames without depth, computes a soft horizon & low-detail
    atmospheric mist band that gently unifies distant ridges and sky boundary.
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
        # Clean horizon/luminance-guided fallback for standalone frames
        y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        band_w = max(0.05, float(params.atmosphere_band_width))
        horizon_band = np.exp(-0.5 * ((y - params.atmosphere_horizon_y) / band_w) ** 2)
        # Keep foreground bottom crisp; lift softly near horizon & upper distance
        luma, sat = _compute_luma_and_sat(img_f32)
        # Slightly stronger mist on bright/cool mid-distant regions, never muddying deep shadows
        luma_gate = np.clip((luma - 0.14) / 0.55, 0.25, 1.0)
        fade = (horizon_band * luma_gate * strength * 0.72).astype(np.float32)

    return img_f32 * (1.0 - fade[..., None]) + horizon_col[None, None, :] * fade[..., None]


def apply_sunlit_halation(
    img_f32: np.ndarray,
    sky: Dict[str, Any],
    params: PainterlyPostParams,
) -> np.ndarray:
    """Apply gentle warm sunlit halation/bloom on bright sky/rim highlights."""
    strength = float(params.halation_strength)
    if strength <= 1e-6:
        return img_f32

    H, _, _ = img_f32.shape
    luma, _ = _compute_luma_and_sat(img_f32)
    thresh = float(params.halation_threshold)
    excess = np.clip((luma - thresh) / max(1.0 - thresh, 0.05), 0.0, 1.0)
    # Smooth knee so highlights bloom gently without harsh rings
    excess = excess * excess * (3.0 - 2.0 * excess)

    if float(excess.max()) < 1e-4:
        return img_f32

    # Warm cream tint in daylight/gold skies, restrained cool-cream in night skies
    ambient_mix = float(sky.get("ambient_mix", 0.0))
    if ambient_mix >= 0.55:
        glow_tint = (0.55 * sky["cloud_light"] + 0.45 * pal.PAPER_COLOR).astype(np.float32)
    else:
        glow_tint = (0.65 * pal.PAPER_COLOR + 0.35 * sky["cloud_light"]).astype(np.float32)

    bright_src = img_f32 * excess[..., None]
    sigma = max(1.0, float(params.halation_radius_frac) * float(H))
    bloom = gaussian_blur_f32(bright_src, sigma=sigma)

    # Soft screen-like blend weighted by glow_tint (never clips to pure white)
    halo = bloom * glow_tint[None, None, :] * strength
    return img_f32 + halo * (1.0 - img_f32 * 0.72)


def apply_tonal_cohesion(
    img_f32: np.ndarray,
    sky: Dict[str, Any],
    params: PainterlyPostParams,
) -> np.ndarray:
    """Subtle warm-highlight / cool-shadow tonal cohesion aligned with `palette.py`."""
    strength = float(params.tonal_cohesion_strength)
    if strength <= 1e-6:
        return img_f32

    luma, _ = _compute_luma_and_sat(img_f32)
    # Cool shadow lift toward MOON_BLUE (never black/grey)
    shadow_w = np.clip((0.42 - luma) / 0.42, 0.0, 1.0)
    shadow_w = shadow_w * shadow_w
    cool_target = (0.55 * pal.MOON_BLUE + 0.45 * sky["zenith"]).astype(np.float32)

    # Warm sunlit cream kiss on highlights (restrained for night skies)
    ambient_mix = float(sky.get("ambient_mix", 0.0))
    warm_scale = 0.35 if ambient_mix >= 0.55 else 1.0
    hi_w = np.clip((luma - 0.58) / 0.42, 0.0, 1.0)
    hi_w = hi_w * hi_w
    warm_target = (0.70 * pal.PAPER_COLOR + 0.30 * sky["cloud_light"]).astype(np.float32)

    out = img_f32 * (1.0 - (shadow_w * strength * 0.55)[..., None]) + cool_target[None, None, :] * (shadow_w * strength * 0.55)[..., None]
    out = out * (1.0 - (hi_w * strength * 0.45 * warm_scale)[..., None]) + warm_target[None, None, :] * (hi_w * strength * 0.45 * warm_scale)[..., None]
    return out


# ---------------------------------------------------------------------------
# Stage 3: Gouache Pigment Edge Richness (No Ringing / Halos)
# ---------------------------------------------------------------------------

def apply_pigment_edge_richness(
    img_f32: np.ndarray,
    params: PainterlyPostParams,
) -> np.ndarray:
    """Subtle gouache pigment pooling / edge micro-contrast along brush transitions.

    Uses a gentle, strictly clamped Difference-of-Gaussians on luminance so
    painterly brush boundaries gain tactile pigment density without creating
    digital ringing, white sharpening halos, or amplifying pixel noise.
    """
    strength = float(params.pigment_edge_strength)
    if strength <= 1e-6:
        return img_f32

    H, _, _ = img_f32.shape
    luma, _ = _compute_luma_and_sat(img_f32)
    sigma_fine = max(0.75, float(params.pigment_edge_radius_frac) * float(H) * 0.45)
    sigma_broad = max(1.8, float(params.pigment_edge_radius_frac) * float(H) * 1.35)

    blur_fine = gaussian_blur_f32(luma, sigma=sigma_fine)
    blur_broad = gaussian_blur_f32(luma, sigma=sigma_broad)
    detail = blur_fine - blur_broad

    # Asymmetric gouache pigment pooling: slightly favors subtle dark pigment
    # settling along stroke rims while keeping bright halo overshoot extra gentle
    pos_detail = np.maximum(detail, 0.0) * 0.65
    neg_detail = np.minimum(detail, 0.0) * 1.15
    pooled = (pos_detail + neg_detail) * (strength * 2.2)

    clamp_lim = float(params.pigment_edge_clamp)
    pooled = np.clip(pooled, -clamp_lim, clamp_lim * 0.70)

    # Protect near-white clouds/highlights and near-black depths from ringing
    mid_gate = np.clip(1.0 - np.abs(luma - 0.50) * 1.45, 0.25, 1.0)
    delta = (pooled * mid_gate)[..., None]
    return img_f32 + delta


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

    if not cfg.enabled:
        audit = pal.check_forbidden_colors(img_f32)
        out = img.copy()
        return out, {
            "enabled": False,
            "resolved_sky_id": int(sky_id or cfg.sky_id or infer_sky_id(img_f32)),
            "paper_state": compute_paper_state(frame_idx, cfg.paper_hold_cadence),
            "used_depth": False,
            "palette_audit": audit,
        }

    H, W, _ = img_f32.shape
    resolved_sky_id = int(sky_id) if (sky_id is not None and int(sky_id) in pal.SKIES) else (
        int(cfg.sky_id) if int(cfg.sky_id) in pal.SKIES else infer_sky_id(img_f32)
    )
    sky = pal.get_sky(resolved_sky_id)

    # 1. Atmospheric depth veil
    used_depth = bool(depth is not None and depth.shape[:2] == (H, W))
    out = apply_atmospheric_veil(img_f32, sky, cfg, depth=depth)

    # 2. Gentle warm sunlit halation on bright sky/rim highlights
    out = apply_sunlit_halation(out, sky, cfg)

    # 3. Subtle warm-highlight / cool-shadow tonal cohesion
    out = apply_tonal_cohesion(out, sky, cfg)

    # 4. Gouache pigment edge richness (clamped, zero digital ringing)
    out = apply_pigment_edge_richness(out, cfg)

    # 5. Cold-press paper / gouache canvas tooth (sky-protected, temporally locked)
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
        mod_w = 1.0 - cfg.paper_sky_protection * bright_sky_mask
        # Slightly gentler darkening in sky valleys while keeping tactile midtone tooth
        tooth_eff = np.where(tooth < 0.0, tooth * mod_w, tooth * (0.65 + 0.35 * mod_w))
        out = out * (1.0 + (cfg.paper_tooth_strength * tooth_eff)[..., None])
        # Subtle warm paper-ground unification kiss
        out = out * 0.992 + pal.PAPER_COLOR[None, None, :] * 0.008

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
        "paper_state": paper_state,
        "used_depth": used_depth,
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
        for idx, fp in enumerate(files):
            img = np.asarray(Image.open(fp).convert("RGB"))
            processed, info = apply_painterly_post(img, cfg, frame_idx=args.frame_idx + idx, sky_id=args.sky_id)
            Image.fromarray(processed).save(out_path / fp.name)
            if not info["palette_audit"]["ok"]:
                warnings += 1
        print(f"Processed {len(files)} frames -> {out_path} (forbidden_color_warnings={warnings})")
        return 0

    raise FileNotFoundError(f"Input path not found: {in_path}")


if __name__ == "__main__":
    raise SystemExit(main())
