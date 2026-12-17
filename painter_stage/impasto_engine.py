"""Structure-Tensor Guided Thick-Paint Impasto Brushwork Engine (Pure NumPy + Pillow).

Transforms smooth 3D renders or clean digital footage into authentic hand-painted
thick-paint impasto gouache/oil brushwork with:
  1. Multi-scale Sobel structure-tensor edge-tangent orientation field blended with
     an organic painterly swirl field in low-coherence regions (skies, linen panels).
  2. Edge-preserving anisotropic streamline underpainting that converts smooth 3D
     gradients into coherent directional paint planes.
  3. 3-tier physical hog-bristle / palette-knife impasto stroke painting
     (coarse underpainting -> medium directional gouache dabs -> hero impasto ridges)
     using temporally locked stratified anchors (ZERO per-frame boil or flicker!).
  4. Accumulated 3D paint-thickness heightfield shaded with directional top-left
     impasto relief lighting (warm cream/gold catchlights on paint ridges vs. cool
     olive/cobalt-indigo micro-shadows in troughs) + wet-on-wet color-temperature
     shifts + Arches 300gsm cold-press tooth breakup.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

import palette as pal

_BLENDER_STAGE_DIR = str(Path(__file__).resolve().parent.parent / "blender_stage")
if _BLENDER_STAGE_DIR not in sys.path:
    sys.path.insert(0, _BLENDER_STAGE_DIR)
import terrain_math as _tm_wind


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Gaussian & Derivative Helpers
# ---------------------------------------------------------------------------

def _box_blur_1d(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    if radius <= 0:
        return arr
    pad_spec = [(0, 0)] * arr.ndim
    pad_spec[axis] = (radius, radius)
    padded = np.pad(arr, pad_spec, mode="edge")
    zero_shape = list(padded.shape)
    zero_shape[axis] = 1
    zeros = np.zeros(zero_shape, dtype=np.float32)
    cs = np.cumsum(np.concatenate([zeros, padded], axis=axis), axis=axis, dtype=np.float64)
    win = 2 * radius + 1
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(win, None)
    sl_lo[axis] = slice(0, padded.shape[axis] - win + 1)
    return ((cs[tuple(sl_hi)] - cs[tuple(sl_lo)]) / float(win)).astype(np.float32)


def _gauss_f32(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.25:
        return arr.astype(np.float32, copy=True)
    r = max(1, int(round((math.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) * 0.5)))
    out = arr.astype(np.float32, copy=False)
    for _ in range(3):
        out = _box_blur_1d(out, r, axis=0)
        out = _box_blur_1d(out, r, axis=1)
    return out


def _sobel_xy(luma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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
    return gx.astype(np.float32), gy.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Multi-Scale Structure Tensor & Coherent Edge-Tangent Orientation Field
# ---------------------------------------------------------------------------

def compute_structure_orientation(
    img_f32: np.ndarray,
    is_night: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute smoothed edge-tangent orientation field (theta, tx, ty, coherence, grad_mag)."""
    H, W, _ = img_f32.shape
    s = float(H) / 540.0
    luma = (0.2126 * img_f32[..., 0] + 0.7152 * img_f32[..., 1] + 0.0722 * img_f32[..., 2]).astype(np.float32)

    luma_s = _gauss_f32(luma, sigma=max(0.8, 1.3 * s))
    gx, gy = _sobel_xy(luma_s)
    grad_mag = np.sqrt(gx * gx + gy * gy + 1e-10).astype(np.float32)

    rho = max(2.2, 4.2 * s)
    jxx = _gauss_f32(gx * gx, sigma=rho)
    jxy = _gauss_f32(gx * gy, sigma=rho)
    jyy = _gauss_f32(gy * gy, sigma=rho)

    # Principal edge-tangent angle (perpendicular to gradient)
    diff = jxx - jyy
    disc = np.sqrt(diff * diff + 4.0 * jxy * jxy + 1e-12)
    # Gradient angle = 0.5 * atan2(2*jxy, jxx - jyy); tangent = grad + pi/2
    theta_edge = (0.5 * np.arctan2(2.0 * jxy, diff) + 0.5 * math.pi).astype(np.float32)

    trace = jxx + jyy + 1e-6
    coherence = np.clip(disc / trace, 0.0, 1.0).astype(np.float32)
    energy = np.clip(trace / (float(np.percentile(trace, 82)) + 1e-5), 0.0, 1.0).astype(np.float32)
    trust = np.clip(coherence * (0.28 + 0.72 * energy), 0.0, 1.0).astype(np.float32)

    # Smooth organic painterly swirl fallback for low-coherence flat fills (skies, white linen, night sky)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    if is_night:
        # Expressive swirling nocturnal Van Gogh / gouache sky current
        theta_swirl = (
            -0.18
            + 0.34 * np.sin(xx * 4.2 + yy * 2.8 + 0.4)
            + 0.22 * np.cos(yy * 5.2 - xx * 2.1 - 0.7)
        ).astype(np.float32)
    else:
        # Sweeping diagonal Swedish summer breeze (-13 deg base + gentle meadow/sky undulation)
        theta_swirl = (
            -0.23
            + 0.16 * np.sin(xx * 3.1 + yy * 2.2)
            + 0.10 * np.cos(yy * 4.0 - xx * 1.9 + 0.6)
        ).astype(np.float32)

    # Circular orientation interpolation in doubled-angle space (zero pi-wrap branch cuts!)
    c2 = trust * np.cos(2.0 * theta_edge) + (1.0 - trust) * np.cos(2.0 * theta_swirl)
    s2 = trust * np.sin(2.0 * theta_edge) + (1.0 - trust) * np.sin(2.0 * theta_swirl)
    theta = (0.5 * np.arctan2(s2, c2)).astype(np.float32)
    tx = np.cos(theta).astype(np.float32)
    ty = np.sin(theta).astype(np.float32)

    return {
        "theta": theta,
        "tx": tx,
        "ty": ty,
        "coherence": coherence,
        "grad_mag": grad_mag,
        "luma": luma,
    }


# ---------------------------------------------------------------------------
# 1b. Pure-NumPy Coarse Optical Flow & Multi-Scale Depth/Focal Salience Map
# ---------------------------------------------------------------------------

def _bilinear_sample_2d(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    H, W = arr.shape
    xc = np.clip(x, 0.0, float(W - 1) - 1e-4)
    yc = np.clip(y, 0.0, float(H - 1) - 1e-4)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = xc - x0
    fy = yc - y0
    return (
        (arr[y0, x0] * (1.0 - fx) + arr[y0, x1] * fx) * (1.0 - fy)
        + (arr[y1, x0] * (1.0 - fx) + arr[y1, x1] * fx) * fy
    ).astype(np.float32)


def estimate_coarse_optical_flow(
    prev_f32: np.ndarray,
    curr_f32: np.ndarray,
    max_disp_px: float = 18.0,
    cut_threshold: float = 0.14,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Fast pure-NumPy regularized Lucas-Kanade coarse optical flow `(u, v, is_cut)`.

    Computes a heavily smoothed, noise-free motion field on an 8x downsampled luminance grid
    so impasto stroke anchors ride physically with moving grass, camera drift, and rising floaters
    instead of sitting on a static screen grid ("shower-door effect").
    Automatically resets to zero flow across shot cuts (`mean(|curr - prev|) > cut_threshold`).
    """
    H, W = curr_f32.shape[:2]
    if prev_f32 is None or prev_f32.shape[:2] != (H, W):
        z = np.zeros((H, W), dtype=np.float32)
        return z, z, False

    mean_diff = float(np.mean(np.abs(curr_f32 - prev_f32)))
    if mean_diff > float(cut_threshold):
        z = np.zeros((H, W), dtype=np.float32)
        return z, z, True
    if mean_diff < 1e-5:
        z = np.zeros((H, W), dtype=np.float32)
        return z, z, False

    l_prev = (0.2126 * prev_f32[..., 0] + 0.7152 * prev_f32[..., 1] + 0.0722 * prev_f32[..., 2]).astype(np.float32)
    l_curr = (0.2126 * curr_f32[..., 0] + 0.7152 * curr_f32[..., 1] + 0.0722 * curr_f32[..., 2]).astype(np.float32)

    ds = max(4, int(round(min(H, W) / 90.0)))
    hs = max(12, H // ds)
    ws = max(16, W // ds)
    ys_ds = np.linspace(0.0, H - 1.0, hs, dtype=np.float32)[:, None]
    xs_ds = np.linspace(0.0, W - 1.0, ws, dtype=np.float32)[None, :]
    p_ds = _gauss_f32(_bilinear_sample_2d(l_prev, xs_ds, ys_ds), sigma=1.1)
    c_ds = _gauss_f32(_bilinear_sample_2d(l_curr, xs_ds, ys_ds), sigma=1.1)

    ix, iy = _sobel_xy(0.5 * (p_ds + c_ds))
    it = (c_ds - p_ds).astype(np.float32)

    win_sig = 2.4
    sxx = _gauss_f32(ix * ix, sigma=win_sig)
    syy = _gauss_f32(iy * iy, sigma=win_sig)
    sxy = _gauss_f32(ix * iy, sigma=win_sig)
    sxt = _gauss_f32(ix * it, sigma=win_sig)
    syt = _gauss_f32(iy * it, sigma=win_sig)

    # Adaptive Tikhonov-regularized 2x2 Lucas-Kanade solve:
    # flat skies safely decay to 0 without noise spikes, while textured meadow/hat/clouds recover accurate motion!
    grad_energy = sxx + syy
    lam = max(2.5e-4, 0.06 * float(np.percentile(grad_energy, 75)))
    a11 = sxx + lam
    a22 = syy + lam
    det = np.maximum(a11 * a22 - sxy * sxy, 1e-8)
    u_ds = (-(a22 * sxt - sxy * syt) / det) * float(ds)
    v_ds = (-(-sxy * sxt + a11 * syt) / det) * float(ds)

    mag = np.sqrt(u_ds * u_ds + v_ds * v_ds + 1e-8)
    scale_cap = np.minimum(1.0, float(max_disp_px) / np.maximum(mag, 1e-5))
    u_ds = _gauss_f32(u_ds * scale_cap, sigma=1.8)
    v_ds = _gauss_f32(v_ds * scale_cap, sigma=1.8)

    yy_up = np.linspace(0.0, hs - 1.0, H, dtype=np.float32)[:, None]
    xx_up = np.linspace(0.0, ws - 1.0, W, dtype=np.float32)[None, :]
    u_full = _bilinear_sample_2d(u_ds, xx_up, yy_up)
    v_full = _bilinear_sample_2d(v_ds, xx_up, yy_up)
    return u_full, v_full, False


def compute_focal_depth_map(
    img_f32: np.ndarray,
    detail_map: np.ndarray,
    luma: np.ndarray,
    is_night: bool = False,
    depth: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute smooth foreground-vs-background focal weight `fg_weight` in [0, 1].

    - Distant sky / open background -> low fg_weight (~0.08..0.28): broader, creamier, calmer washes.
    - Foreground grass, straw hat, linen skirt, glowing night floaters -> high fg_weight (~0.65..1.0):
      bolder, thicker impasto strokes and crisp catchlight ridges.
    """
    H, W = luma.shape
    s = float(H) / 540.0
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]

    if depth is not None and depth.shape == (H, W):
        d = np.asarray(depth, dtype=np.float32)
        valid = np.isfinite(d) & (d > 0.0) & (d < 900.0)
        if np.any(valid):
            d_near = float(np.percentile(d[valid], 12))
            d_far = max(d_near + 2.0, float(np.percentile(d[valid], 85)))
            prox = np.where(valid, 1.0 - np.clip((d - d_near) / (d_far - d_near), 0.0, 1.0), 0.10)
            fg_raw = np.clip(0.68 * prox + 0.32 * detail_map, 0.06, 1.0).astype(np.float32)
            return np.clip(_gauss_f32(fg_raw, sigma=max(5.0, 9.0 * s)), 0.06, 1.0)

    r, g, b = img_f32[..., 0], img_f32[..., 1], img_f32[..., 2]
    if is_night:
        # Open night sky stays dreamy & broad; glowing lanterns/petals & bottom horizon ground pop!
        luma_hi = float(np.percentile(luma, 86))
        glow_sal = np.clip((luma - luma_hi) / max(0.18, 0.92 - luma_hi), 0.0, 1.0)
        ground_band = np.clip((yy - 0.78) / 0.22, 0.0, 1.0) * 0.45
        fg_raw = np.clip(0.18 + 0.65 * detail_map + 0.75 * glow_sal + ground_band, 0.14, 1.0).astype(np.float32)
        return np.clip(_gauss_f32(fg_raw, sigma=max(5.5, 9.5 * s)), 0.14, 1.0)

    # Daylight: identify calm open sky (upper region, cool/blue-dominant or bright low-detail)
    # vs. active foreground/midground meadow, hat, and linen skirt.
    sky_blue_like = np.clip((b - r * 0.90) * 3.8 + 0.25, 0.0, 1.0)
    upper_bias = np.clip((0.56 - yy) / 0.36, 0.0, 1.0)
    calm_sky = upper_bias * np.clip(1.0 - detail_map * 1.9, 0.0, 1.0) * np.clip(0.45 + 0.55 * sky_blue_like, 0.0, 1.0)

    # Lower foreground boost (grass/skirt/hat occupy mid-to-bottom frame) + detail salience
    lower_fg = np.clip((yy - 0.34) / 0.52, 0.0, 1.0)
    fg_raw = np.clip(0.28 + 0.48 * lower_fg + 0.46 * detail_map - 0.58 * calm_sky, 0.08, 1.0).astype(np.float32)
    return np.clip(_gauss_f32(fg_raw, sigma=max(6.0, 10.5 * s)), 0.08, 1.0)


# ---------------------------------------------------------------------------
# 2. Edge-Preserving Anisotropic Streamline Underpainting
# ---------------------------------------------------------------------------

def _bilinear_sample_rgb(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    H, W, _ = img.shape
    xc = np.clip(x, 0.0, float(W - 1) - 1e-4)
    yc = np.clip(y, 0.0, float(H - 1) - 1e-4)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (xc - x0)[..., None]
    fy = (yc - y0)[..., None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return ((c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy).astype(np.float32)


def _anisotropic_underpaint(
    img_f32: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    step_px: float = 2.0,
    n_steps: int = 3,
    edge_sigma: float = 0.13,
) -> np.ndarray:
    """Edge-preserving directional streamline smoothing along tangent field (tx, ty).

    Converts flat 3D gradients into coherent directional gouache paint planes
    while keeping object boundaries (hat brim, skirt pleats, floaters) razor-sharp.
    """
    H, W, _ = img_f32.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    acc = img_f32.copy()
    w_sum = np.ones((H, W, 1), dtype=np.float32)
    inv_2sig2 = 1.0 / max(2.0 * edge_sigma * edge_sigma, 1e-5)

    for sign in (-1.0, 1.0):
        px, py = xx.copy(), yy.copy()
        for k in range(1, n_steps + 1):
            # Sample local tangent at current streamline point
            ix = np.clip(np.rint(px).astype(np.int32), 0, W - 1)
            iy = np.clip(np.rint(py).astype(np.int32), 0, H - 1)
            px = px + sign * step_px * tx[iy, ix]
            py = py + sign * step_px * ty[iy, ix]
            sample = _bilinear_sample_rgb(img_f32, px, py)
            diff2 = np.sum((sample - img_f32) ** 2, axis=-1, keepdims=True)
            w = np.exp(-diff2 * inv_2sig2) * (1.0 - 0.18 * (k - 1) / max(n_steps, 1))
            acc += sample * w
            w_sum += w

    return (acc / np.maximum(w_sum, 1e-5)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Procedural Hog-Bristle / Palette-Knife Impasto Brush Library
# ---------------------------------------------------------------------------

_IMPASTO_BRUSH_CACHE: Dict[int, list] = {}


def _get_impasto_brushes(n_variants: int = 8) -> list:
    """Precompute procedural hog-bristle / palette-knife impasto brush templates.

    Each template is a tuple `(alpha, height, bristle_val)` of shape (24, 56) float32:
      - `alpha`: organic bristle-tip opacity with ragged dry-brush start/end
      - `height`: 3D impasto paint thickness (piled-up paint ridges along brush sides + bristle grooves!)
      - `bristle_val`: zero-mean bristle luminance/pigment-load modulation along the stroke
    """
    if n_variants in _IMPASTO_BRUSH_CACHE:
        return _IMPASTO_BRUSH_CACHE[n_variants]

    bh, bw = 24, 56
    u = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :]  # along stroke
    v = np.linspace(-1.0, 1.0, bh, dtype=np.float32)[:, None]  # across stroke

    brushes = []
    for k in range(n_variants):
        rng = np.random.default_rng(44100 + k * 7919)
        is_knife = (k % 4 == 3)  # 25% palette-knife flat ridges, 75% loaded hog-bristle brushes

        # 1. Bristle tracks across v (distinct physical hog-bristle grooves!)
        n_bristles = int(rng.integers(7, 13))
        b_freqs = rng.uniform(0.8, 1.8, n_bristles)
        b_ph = rng.uniform(0.0, 2.0 * math.pi, n_bristles)
        b_amp = rng.uniform(0.18, 0.45, n_bristles)
        bristle_profile = np.zeros((bh, 1), dtype=np.float32)
        for fi, ph, am in zip(b_freqs, b_ph, b_amp):
            bristle_profile += am * np.sin((v * 0.5 + 0.5) * math.pi * n_bristles * fi + ph)
        bristle_profile = bristle_profile / max(float(np.abs(bristle_profile).max()), 1e-4)

        # Subtle per-bristle start/end stagger (authentic loaded hog-bristle heel & dry-brush tip!)
        u_start = 0.04 + 0.09 * np.clip(bristle_profile, -1.0, 1.0) + rng.uniform(-0.02, 0.02, (bh, 1))
        u_end = 0.94 - 0.14 * np.clip(-bristle_profile, 0.0, 1.0) + rng.uniform(-0.02, 0.02, (bh, 1))
        if is_knife:
            u_start = 0.05 + 0.03 * np.abs(v)
            u_end = 0.95 - 0.04 * np.abs(v)

        head_env = np.clip((u - u_start) / 0.14, 0.0, 1.0)
        tail_env = np.clip((u_end - u) / (0.18 if is_knife else 0.28), 0.0, 1.0)

        # Lateral soft-crisp edge with slight organic hand wobble
        v_wob = 0.06 * np.sin(u * math.pi * 2.5 + float(rng.uniform(0.0, 6.28)))
        v_dist = np.abs(v + v_wob)
        lat_env = np.clip((0.96 - v_dist) / (0.14 if is_knife else 0.24), 0.0, 1.0)

        # Bristle groove modulation inside alpha (creates authentic dry-brush streaks near tail!)
        dry_tail = np.clip((u - 0.58) / 0.42, 0.0, 1.0)
        bristle_a = 1.0 - (0.14 if is_knife else 0.34) * dry_tail * np.clip(-bristle_profile, 0.0, 1.0)
        alpha = np.clip(head_env * tail_env * lat_env * bristle_a, 0.0, 1.0).astype(np.float32)

        # 2. 3D Impasto paint-thickness heightfield:
        # Real thick oil/gouache paint builds raised ridges along the lateral edges (|v| ~ 0.68..0.90),
        # along the bristle tracks, and at the loaded paint-deposit heel/end!
        edge_bead = np.exp(-(((v_dist - 0.76) / 0.16) ** 2)) * (0.90 if is_knife else 0.68)
        end_bead = np.exp(-(((u - 0.84) / 0.11) ** 2)) * (0.55 if is_knife else 0.38)
        bristle_grooves = (0.16 if is_knife else 0.48) * (0.5 + 0.5 * bristle_profile) * (1.0 - 0.25 * dry_tail)
        core_body = 0.42 * np.sqrt(np.maximum(1.0 - v_dist * v_dist, 0.0))
        height = np.clip((core_body + edge_bead + end_bead + bristle_grooves) * alpha, 0.0, 1.5).astype(np.float32)

        # 3. Bristle pigment-load value variation
        b_val = (bristle_profile * (0.35 if is_knife else 0.85) + 0.18 * (0.5 - u)).astype(np.float32)
        brushes.append((alpha, height, b_val))

    _IMPASTO_BRUSH_CACHE[n_variants] = brushes
    return brushes


# ---------------------------------------------------------------------------
# 4. Physical Oriented Impasto Stroke Painter (Temporally Locked)
# ---------------------------------------------------------------------------

def _stamp_impasto_dab(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    cx: float,
    cy: float,
    length_px: float,
    width_px: float,
    angle: float,
    col0: np.ndarray,
    col1: np.ndarray,
    alpha_scale: float,
    height_scale: float,
    b_alpha: np.ndarray,
    b_height: np.ndarray,
    b_val: np.ndarray,
    edge_tol: float,
    tooth_strength: float,
) -> None:
    """Stamp a single oriented hog-bristle / palette-knife impasto stroke with edge-preserving color guard."""
    H, W, _ = canvas.shape
    hl = 0.5 * length_px
    hw = 0.5 * width_px
    ca, sa = math.cos(angle), math.sin(angle)

    ext_x = abs(ca) * hl + abs(sa) * hw + 2.0
    ext_y = abs(sa) * hl + abs(ca) * hw + 2.0
    x0 = max(0, int(math.floor(cx - ext_x)))
    x1 = min(W, int(math.ceil(cx + ext_x)))
    y0 = max(0, int(math.floor(cy - ext_y)))
    y1 = min(H, int(math.ceil(cy + ext_y)))
    if x1 <= x0 or y1 <= y0:
        return

    xs = (np.arange(x0, x1, dtype=np.float32) + 0.5 - cx)[None, :]
    ys = (np.arange(y0, y1, dtype=np.float32) + 0.5 - cy)[:, None]

    # Local brush coordinates u in [0, 1], v in [0, 1]
    u = (xs * ca + ys * sa) / max(length_px, 1.0) + 0.5
    v = (-xs * sa + ys * ca) / max(width_px, 1.0) + 0.5

    mask = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    if not mask.any():
        return

    bh, bw = b_alpha.shape
    ui = np.clip((u[mask] * (bw - 1)).astype(np.int32), 0, bw - 1)
    vi = np.clip((v[mask] * (bh - 1)).astype(np.int32), 0, bh - 1)

    a_raw = b_alpha[vi, ui] * alpha_scale
    if tooth_strength > 1e-4:
        # Cold-press paper tooth dry-brush breakup at medium/low stroke alpha
        p_t = tooth_buf[y0:y1, x0:x1][mask]
        a_raw = np.clip(a_raw * (1.0 + tooth_strength * p_t * (1.15 - 0.65 * a_raw)), 0.0, 1.0)

    # Edge-preserving silhouette guard: softly prevent coarse strokes from smearing across sharp object edges
    ref_patch = ref_img[y0:y1, x0:x1][mask]
    col_mid = 0.5 * (col0 + col1)
    cdist = np.sqrt(np.sum((ref_patch - col_mid[None, :]) ** 2, axis=-1))
    edge_w = np.clip(1.0 - (cdist - edge_tol) / max(edge_tol * 0.9, 0.04), 0.08, 1.0)
    a = a_raw * edge_w

    keep = a > 0.025
    if not np.any(keep):
        return

    a = a[keep]
    my, mx = np.where(mask)
    my = my[keep]
    mx = mx[keep]
    u_k = u[mask][keep]
    bv_k = b_val[vi, ui][keep]
    bh_k = b_height[vi, ui][keep] * height_scale * edge_w[keep]

    # Along-stroke wet-on-wet color gradient + bristle pigment-load variation
    col_k = col0[None, :] * (1.0 - u_k[:, None]) + col1[None, :] * u_k[:, None]
    col_k = np.clip(col_k * (1.0 + 0.075 * bv_k[:, None]), 0.032, 0.962)

    patch = canvas[y0:y1, x0:x1]
    dst = patch[my, mx]
    patch[my, mx] = dst + (col_k - dst) * a[:, None]

    # Accumulate 3D paint thickness into heightfield (new wet paint ridges sit atop prior strokes!)
    h_patch = height_buf[y0:y1, x0:x1]
    h_patch[my, mx] = h_patch[my, mx] * (1.0 - 0.45 * a) + bh_k


# ---------------------------------------------------------------------------
# 4b. Overhead Lying Figure & Meadow Hollow Integration (05-04a)
# ---------------------------------------------------------------------------

def _largest_component_mask(mask: np.ndarray, ds: int = 2) -> np.ndarray:
    """Fast pure-NumPy largest connected component on a downsampled binary mask."""
    H, W = mask.shape
    ds = max(1, int(ds))
    small = mask[::ds, ::ds]
    sh, sw = small.shape
    visited = np.zeros((sh, sw), dtype=bool)
    ys_all, xs_all = np.where(small)
    if len(ys_all) == 0:
        return np.zeros_like(mask, dtype=bool)

    best_comp = []
    for y0, x0 in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        comp = []
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx] and small[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(comp) > len(best_comp):
            best_comp = comp

    if not best_comp:
        return np.zeros_like(mask, dtype=bool)

    out_small = np.zeros((sh, sw), dtype=np.uint8)
    cy_idx = np.array([p[0] for p in best_comp], dtype=np.int32)
    cx_idx = np.array([p[1] for p in best_comp], dtype=np.int32)
    out_small[cy_idx, cx_idx] = 255
    if ds == 1:
        return out_small > 0
    up = np.asarray(Image.fromarray(out_small).resize((W, H), Image.BILINEAR), dtype=np.float32)
    return (up > 96.0) & mask


def _connected_from_seed(mask: np.ndarray, seed_mask: np.ndarray, ds: int = 2) -> np.ndarray:
    """Fast pure-NumPy flood-fill of `mask` starting strictly from pixels in `seed_mask`."""
    H, W = mask.shape
    ds = max(1, int(ds))
    small = mask[::ds, ::ds]
    seed_s = (seed_mask[::ds, ::ds]) & small
    sh, sw = small.shape
    sy_all, sx_all = np.where(seed_s)
    if len(sy_all) == 0:
        return np.zeros_like(mask, dtype=bool)

    visited = np.zeros((sh, sw), dtype=bool)
    stack = list(zip(sy_all.tolist(), sx_all.tolist()))
    for y0, x0 in stack:
        visited[y0, x0] = True
    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx] and small[ny, nx]:
                visited[ny, nx] = True
                stack.append((ny, nx))

    if ds == 1:
        return visited & mask
    out_small = (visited.astype(np.uint8) * 255)
    up = np.asarray(Image.fromarray(out_small).resize((W, H), Image.BILINEAR), dtype=np.float32)
    return (up > 64.0) & mask


def integrate_overhead_figure_and_meadow(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 1.0,
    seed: int = 20250501,
    frame_idx: int = 0,
    emboss_suppress_out: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dissolve stair-stepped pixel cutouts on the overhead lying figure (`05-04a`) into
    hand-painted meadow-hollow integration:
      1. Ground-contact shadow occlusion nesting the figure recessed inside the grass hollow.
      2. Sculpted gouache shirt-fold brushwork (warm-cream impasto ridges + cool periwinkle/slate
         fold shadows), directional indigo/slate denim strokes on jeans, and warm-to-cool arm/head shading.
      3. Dry-brush silhouette contour softening + figure-locked overlapping painted grass tufts
         weaving organically across shoulders, shirt hem, arms, and jeans edges (protecting the face).
    Strictly deterministic and locked on-2s (`frame_idx // 2`) for zero temporal flicker.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    r, g, b = ref_img[..., 0], ref_img[..., 1], ref_img[..., 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / (cmax + 1e-6), 0.0).astype(np.float32)

    # Identify non-grass figure pixels: white/ivory shirt, indigo/slate jeans, pale skin, dark hair/shoes
    green_exc = g - 0.5 * (r + b)
    is_meadow = (green_exc > 0.045) & (g > b + 0.075)
    shirt_raw = (~is_meadow) & (luma > 0.68) & (sat < 0.24) & ((g - b) < 0.13)
    jeans_raw = (~is_meadow) & (b >= g + 0.004) & (b >= r + 0.004) & (luma < 0.70)
    skin_raw = (~is_meadow) & (~shirt_raw) & (~jeans_raw) & (r > b + 0.025) & (r >= g - 0.01) & (luma > 0.48)
    hair_raw = (~is_meadow) & (luma < 0.36) & (b >= r - 0.03) & ((g - b) < 0.065)

    # Keep only the primary connected figure (filters out scattered tiny wildflowers in the meadow!)
    core_raw = shirt_raw | jeans_raw | skin_raw | hair_raw
    core_bridge = (_gauss_f32(core_raw.astype(np.float32), sigma=max(1.2, 1.8 * s)) > 0.18) | core_raw
    fig_comp = _largest_component_mask(core_bridge, ds=2 if H >= 360 else 1)
    fig_mask = fig_comp & core_raw

    # Guard: require a genuine overhead figure (shirt + jeans/skin mass, >= 0.12% of frame area)
    fig_area = int(fig_mask.sum())
    if fig_area < max(40, int(0.0012 * H * W)):
        return canvas, height_buf

    ys_f, xs_f = np.where(fig_mask)
    y0_f, y1_f = int(ys_f.min()), int(ys_f.max()) + 1
    x0_f, x1_f = int(xs_f.min()), int(xs_f.max()) + 1
    bw_f = max(1, x1_f - x0_f)
    bh_f = max(1, y1_f - y0_f)
    if int((shirt_raw & fig_mask).sum()) < 16:
        return canvas, height_buf

    shirt_m = fig_mask & shirt_raw
    jeans_m = fig_mask & jeans_raw
    skin_m = fig_mask & skin_raw
    hair_m = fig_mask & hair_raw

    # Normalized figure-local coordinates (u_f, v_f) in [0, 1] for figure-locked brushwork
    yy_all, xx_all = np.mgrid[y0_f:y1_f, x0_f:x1_f].astype(np.float32)
    u_f = (xx_all - float(x0_f)) / float(bw_f)
    v_f = (yy_all - float(y0_f)) / float(bh_f)
    fig_s = float(np.clip(min(bw_f, bh_f) / 72.0, 0.42, 1.65))

    out = canvas.copy()
    h_out = height_buf.copy()

    # 0) Round 2 + Round 10 + Round 18 + Round 19: Replace fine noisy hatching on the overhead meadow with
    #    BROAD flat-brush gouache patches + directional grass-streamline flow strokes driven by WORLD-ANCHORED
    #    organic travelling gust envelopes (`eval_meadow_wind_wave_field`).
    #    Round 19: Detect the recessed empty shadow hollow BEFORE Step 0 so bright positive sunlit wave crests
    #    NEVER wash out the hollow core, and soften dark trough contrast slightly at pullback scale (`KF #19..#23`)!
    #    Strictly on-2s locked (`frame_idx // 2`) with ZERO RNG desync and strict `fig_mask` protection!
    fig_aa_fringe = (_gauss_f32(fig_mask.astype(np.float32), sigma=max(1.4, 2.2 * s)) > 0.06) & (~fig_mask)
    meadow_bg = (is_meadow | fig_aa_fringe) & (~fig_mask)

    hol_mask_pre, hol_bbox_pre = _detect_overhead_shadow_hollow_mask(
        ref_img, fig_mask, (y0_f, y1_f, x0_f, x1_f), is_meadow, luma
    )
    if hol_mask_pre is not None:
        hol_soft_0 = _gauss_f32(hol_mask_pre.astype(np.float32), sigma=max(2.0, 3.6 * s * fig_s))
        hol_core_protect = np.clip((hol_soft_0 - 0.16) / 0.50, 0.0, 1.0).astype(np.float32)
    else:
        hol_core_protect = np.zeros((H, W), dtype=np.float32)

    # Smooth pullback factor (0.0 close at KF #15 -> 1.0 at max pullback KF #23)
    pullback_t = float(np.clip((0.92 - fig_s) / 0.42, 0.0, 1.0))

    # Round 20: World-anchored overhead meadow coordinates with smooth pullback scale damping
    # so KF #23 sees 1-2 broad organic curved gust patches/ribbons — NEVER repetitive diagonal zebra bars!
    cx_f_w = float(x0_f) + 0.5 * float(bw_f)
    cy_f_w = float(y0_f) + 0.5 * float(bh_f)
    px_per_m_raw = max(float(bh_f) / 1.70, 14.0 * s)
    px_per_m_eff = float(px_per_m_raw ** 0.72 * (76.0 * s) ** 0.28)
    world_scale_4a = float(0.68 * (1.0 - 0.34 * pullback_t))
    yy_4a, xx_4a = np.mgrid[0:H, 0:W].astype(np.float32)
    wx_4a = ((xx_4a - cx_f_w) / px_per_m_eff * world_scale_4a).astype(np.float32)
    wy_4a = ((cy_f_w - yy_4a) / px_per_m_eff * world_scale_4a).astype(np.float32)
    wc_4a, lean_4a, sdx_4a, sdy_4a = _tm_wind.eval_meadow_wind_wave_field(wx_4a, wy_4a, frame_idx)

    if int(meadow_bg.sum()) >= max(200, int(0.05 * H * W)):
        # Masked normalized meadow-only blur so white shirt & dark jeans NEVER bleed outward into meadow_bg!
        m_pure = (is_meadow & (~fig_mask)).astype(np.float32)
        m_num_s = _gauss_f32(np.where(m_pure[..., None] > 0.5, ref_img, 0.0).astype(np.float32), sigma=max(2.0, 3.2 * s))
        m_den_s = np.maximum(_gauss_f32(m_pure, sigma=max(2.0, 3.2 * s)), 1e-4)
        smooth_m = (m_num_s / m_den_s[..., None]).astype(np.float32)
        out[meadow_bg] = out[meadow_bg] * (1.0 - 0.90 * strength) + smooth_m[meadow_bg] * (0.90 * strength)
        h_out[meadow_bg] *= (1.0 - 0.84 * strength)

        rng_m = np.random.default_rng((int(seed) + 40421) & 0xFFFFFFFF)
        c_m_sun_hi   = np.array([0.878, 0.875, 0.358], dtype=np.float32)  # blazing sunlit yellow-olive gust crest
        c_m_gold     = np.array([0.785, 0.818, 0.305], dtype=np.float32)  # warm ochre-olive sunlit meadow
        c_m_sage     = np.array([0.488, 0.605, 0.258], dtype=np.float32)  # rich lush meadow sage midtone
        # Lush non-striped moss tones (gentle at pullback so NO dark zebra stripes ever appear!)
        c_m_moss_near = np.array([0.215, 0.345, 0.145], dtype=np.float32)
        c_m_moss_far  = np.array([0.335, 0.458, 0.205], dtype=np.float32)
        c_m_moss = (c_m_moss_near * (1.0 - pullback_t) + c_m_moss_far * pullback_t).astype(np.float32)
        c_m_hol_dark = np.array([0.149, 0.251, 0.118], dtype=np.float32)  # #26401E crisp dark-olive hollow core

        # Round 20: Bold, FULL-OPACITY overlapping MULTI-DIRECTIONAL chunky flat-brush gouache meadow patches!
        stride_m = max(14, int(round(22.0 * s)))
        ys_m = np.arange(stride_m // 2, H, stride_m)
        xs_m = np.arange(stride_m // 2, W, stride_m)
        gy_m, gx_m = np.meshgrid(ys_m, xs_m, indexing="ij")
        py_m = gy_m.ravel().astype(np.float32)
        px_m = gx_m.ravel().astype(np.float32)
        ord_m = rng_m.permutation(len(px_m))
        py_m, px_m = py_m[ord_m], px_m[ord_m]
        flat_ids = (3, 7, 0, 4)

        m_canvas = out.copy()
        m_h = h_out.copy()
        adv_px_4a = 96.0 * s * float(np.clip(fig_s, 0.62, 1.15))
        for mi in range(len(px_m)):
            # Draw ALL RNG parameters unconditionally BEFORE any mask continue (ZERO RNG desync / boiling!)
            rx_off = float(rng_m.uniform(-0.44 * stride_m, 0.44 * stride_m))
            ry_off = float(rng_m.uniform(-0.44 * stride_m, 0.44 * stride_m))
            # Multi-directional organic gouache patch angles (breaks up any diagonal stripe alignment!)
            ang_base_deg = float(rng_m.choice([-44.0, -28.0, -14.0, 4.0, 18.0]))
            ang_jit_deg = float(rng_m.uniform(-14.0, 14.0))
            dab_len_base = float(rng_m.uniform(46.0, 88.0)) * s
            dab_wid_base = float(rng_m.uniform(18.0, 32.0)) * s
            dab_alp_base = float(rng_m.uniform(0.80, 0.94)) * strength
            patch_tone_jit = float(rng_m.uniform(-0.08, 0.08))

            jx0 = float(np.clip(px_m[mi] + rx_off, 1.0, W - 2.0))
            jy0 = float(np.clip(py_m[mi] + ry_off, 1.0, H - 2.0))
            ix0, iy0 = int(round(jx0)), int(round(jy0))
            if not meadow_bg[iy0, ix0]:
                continue

            wc_i = float(wc_4a[iy0, ix0])
            lean_i = float(lean_4a[iy0, ix0])
            sdx_i = float(sdx_4a[iy0, ix0])
            sdy_i = float(sdy_4a[iy0, ix0])

            # Coherent directional advection along ENE wind vector (+sdx, -sdy in screen coords)
            jx = float(np.clip(jx0 + sdx_i * adv_px_4a, 1.0, W - 2.0))
            jy = float(np.clip(jy0 - sdy_i * adv_px_4a, 1.0, H - 2.0))
            ix_m, iy_m = int(round(jx)), int(round(jy))
            if not meadow_bg[iy_m, ix_m]:
                jx, jy, ix_m, iy_m = jx0, jy0, ix0, iy0

            hp_i = float(hol_core_protect[iy_m, ix_m])
            wc_eff = wc_i * (1.0 - 0.92 * hp_i) + 0.25 * (0.92 * hp_i)

            lm_v = float(luma[iy_m, ix_m]) + 0.20 * (wc_eff - 0.50) + patch_tone_jit
            ref_c = smooth_m[iy_m, ix_m]
            ang_m = math.radians(ang_base_deg + ang_jit_deg) + lean_i * 0.98
            len_mul = 1.0 + 0.24 * (wc_eff - 0.50)
            if hp_i > 0.32:
                c0 = c_m_hol_dark
                c1 = (0.35 * ref_c + 0.65 * c_m_hol_dark).astype(np.float32)
            elif wc_eff > 0.62 or lm_v > 0.58:
                crest_k = float(np.clip((wc_eff - 0.50) / 0.42, 0.0, 1.0))
                c0 = (c_m_gold * (1.0 - 0.65 * crest_k) + c_m_sun_hi * (0.65 * crest_k)).astype(np.float32)
                c1 = (0.30 * ref_c + 0.70 * c_m_gold).astype(np.float32)
            elif wc_eff < 0.34 or lm_v < 0.34:
                trough_k = float(np.clip((0.50 - wc_eff) / 0.42, 0.0, 1.0))
                w_moss = (0.58 - 0.16 * pullback_t) + (0.22 - 0.08 * pullback_t) * trough_k
                c0 = ((1.0 - w_moss) * c_m_sage + w_moss * c_m_moss).astype(np.float32)
                c1 = (0.35 * ref_c + 0.65 * c_m_sage).astype(np.float32)
            else:
                c0 = (0.28 * ref_c + 0.72 * c_m_sage).astype(np.float32)
                c1 = (0.32 * ref_c + 0.68 * (c_m_gold if wc_eff >= 0.50 else c_m_moss)).astype(np.float32)
            b_a, b_h, b_v = brushes[flat_ids[mi % len(flat_ids)]]
            _stamp_impasto_dab(
                m_canvas, m_h, smooth_m, tooth_buf,
                jx, jy,
                dab_len_base * len_mul,
                dab_wid_base,
                ang_m, c0, c1,
                alpha_scale=dab_alp_base,
                height_scale=0.34,
                b_alpha=b_a, b_height=b_h, b_val=b_v,
                edge_tol=0.62, tooth_strength=0.18,
            )

        # Round 20: Localized travelling golden-ochre sunlit gust ribbons (ZERO dark zebra bars at pullback!)
        fig_protect_4a = np.clip(
            1.0 - _gauss_f32(fig_mask.astype(np.float32), sigma=max(3.6, 5.8 * s)) * 1.95,
            0.0, 1.0,
        ) * meadow_bg.astype(np.float32)
        hollow_sun_damp = np.clip((luma - 0.28) / 0.16, 0.24, 1.0).astype(np.float32) * (1.0 - 0.94 * hol_core_protect)
        sun_crest_4a = (np.clip((wc_4a - 0.48) / 0.44, 0.0, 1.0) ** 1.08) * hollow_sun_damp
        moss_trough_4a = np.clip((0.40 - wc_4a) / 0.40, 0.0, 1.0) ** 1.25
        c_wave_gold_4a = np.array([0.892, 0.882, 0.372], dtype=np.float32)[None, None, :]
        c_wave_moss_4a = c_m_moss[None, None, :]
        w_sun_4a = (sun_crest_4a * fig_protect_4a * ((0.36 - 0.04 * pullback_t) * strength))[..., None]
        # Keep trough darkening very subtle at pullback so KF #23 NEVER looks darkly striped!
        w_shd_4a = (moss_trough_4a * fig_protect_4a * ((0.16 - 0.10 * pullback_t) * strength))[..., None]
        m_canvas = m_canvas * (1.0 - w_sun_4a) + c_wave_gold_4a * w_sun_4a
        m_canvas = m_canvas * (1.0 - w_shd_4a) + c_wave_moss_4a * w_shd_4a

        # Round 19: Directional grass-streamline flow layer along active gust crests (`wave_crest > 0.25`).
        # Longer, sweeping, wind-bent curved golden-ochre / warm-olive strokes surge and lean dramatically
        # in the ENE wind direction as a gust sweeps past, while relaxing upright in the wake of the gust!
        # All RNG draws are strictly unconditional before any mask/threshold continue (zero boiling!).
        rng_fl4 = np.random.default_rng((int(seed) + 41904) & 0xFFFFFFFF)
        c_fl4_gold = np.array([0.878, 0.868, 0.372], dtype=np.float32)
        c_fl4_oliv = np.array([0.635, 0.722, 0.302], dtype=np.float32)
        stride_fl4 = max(18, int(round(30.0 * s)))
        ys_fl4 = np.arange(stride_fl4 // 2, H, stride_fl4)
        xs_fl4 = np.arange(stride_fl4 // 2, W, stride_fl4)
        gy_fl4, gx_fl4 = np.meshgrid(ys_fl4, xs_fl4, indexing="ij")
        py_fl4 = gy_fl4.ravel().astype(np.float32)
        px_fl4 = gx_fl4.ravel().astype(np.float32)
        ord_fl4 = rng_fl4.permutation(len(px_fl4))
        py_fl4, px_fl4 = py_fl4[ord_fl4], px_fl4[ord_fl4]
        bristle_ids_fl4 = (0, 4, 1, 5)
        m_h_fl4 = m_h.copy()
        for fi4 in range(len(px_fl4)):
            # Unconditional RNG draws BEFORE any mask/threshold continue!
            frx = float(rng_fl4.uniform(-0.45 * stride_fl4, 0.45 * stride_fl4))
            fry = float(rng_fl4.uniform(-0.45 * stride_fl4, 0.45 * stride_fl4))
            f_ang_jit = float(rng_fl4.uniform(-0.14, 0.14))
            f_len_base = float(rng_fl4.uniform(34.0, 58.0)) * s * float(np.clip(0.75 + 0.25 * fig_s, 0.72, 1.08))
            f_wid_base = float(rng_fl4.uniform(4.2, 7.6)) * s
            f_alp_jit = float(rng_fl4.uniform(0.82, 1.12))
            f_curve_sgn = 1.0 if float(rng_fl4.uniform(0.0, 1.0)) >= 0.35 else -1.0

            fx0 = float(np.clip(px_fl4[fi4] + frx, 2.0, W - 3.0))
            fy0 = float(np.clip(py_fl4[fi4] + fry, 2.0, H - 3.0))
            ifx0, ify0 = int(round(fx0)), int(round(fy0))
            if not meadow_bg[ify0, ifx0] or float(fig_protect_4a[ify0, ifx0]) < 0.55:
                continue
            if float(hol_core_protect[ify0, ifx0]) > 0.28:
                continue

            wc_f = float(wc_4a[ify0, ifx0])
            if wc_f <= 0.25:
                continue

            gust_surge = float(np.clip((wc_f - 0.25) / 0.65, 0.0, 1.0))
            lean_f = float(lean_4a[ify0, ifx0])
            sdx_f = float(sdx_4a[ify0, ifx0])
            sdy_f = float(sdy_4a[ify0, ifx0])

            # Surge forward along ENE wind vector as gust crests; relax upright (-46 deg -> -21 deg ENE)
            fx1 = float(np.clip(fx0 + sdx_f * (adv_px_4a * 1.18), 2.0, W - 3.0))
            fy1 = float(np.clip(fy0 - sdy_f * (adv_px_4a * 1.18), 2.0, H - 3.0))
            ifx1, ify1 = int(round(fx1)), int(round(fy1))
            if not meadow_bg[ify1, ifx1] or float(fig_protect_4a[ify1, ifx1]) < 0.55 or float(hol_core_protect[ify1, ifx1]) > 0.28:
                continue

            ang_upright = math.radians(-46.0)
            ang_ene = math.radians(-21.0)
            ang_root = ang_upright * (1.0 - gust_surge) + ang_ene * gust_surge + lean_f * 0.85 + f_ang_jit
            ang_tip = ang_root + f_curve_sgn * (0.14 + 0.12 * gust_surge)
            seg_len = f_len_base * (0.72 + 0.58 * gust_surge)
            alp_fl = float(np.clip((0.24 + 0.34 * gust_surge) * f_alp_jit * strength, 0.0, 0.62))

            ref_fl = smooth_m[ify1, ifx1]
            c_root = (0.42 * ref_fl + 0.58 * c_fl4_oliv).astype(np.float32)
            c_tip = ((0.35 - 0.15 * gust_surge) * ref_fl + (0.65 + 0.15 * gust_surge) * c_fl4_gold).astype(np.float32)
            b_a, b_h, b_v = brushes[bristle_ids_fl4[fi4 % len(bristle_ids_fl4)] % len(brushes)]

            # 2-segment curved sweeping bristle streamline (root -> wind-bent golden-ochre tip)
            _stamp_impasto_dab(
                m_canvas, m_h_fl4, smooth_m, tooth_buf,
                fx1, fy1, seg_len * 0.72, f_wid_base, ang_root,
                c_root, c_tip, alpha_scale=alp_fl * 0.88, height_scale=0.05,
                b_alpha=b_a, b_height=b_h, b_val=b_v, edge_tol=0.45, tooth_strength=0.14,
            )
            tip_x = float(np.clip(fx1 + math.cos(ang_root) * seg_len * 0.42, 2.0, W - 3.0))
            tip_y = float(np.clip(fy1 + math.sin(ang_root) * seg_len * 0.42, 2.0, H - 3.0))
            itx, ity = int(round(tip_x)), int(round(tip_y))
            if meadow_bg[ity, itx] and float(fig_protect_4a[ity, itx]) >= 0.55 and float(hol_core_protect[ity, itx]) <= 0.28:
                _stamp_impasto_dab(
                    m_canvas, m_h_fl4, smooth_m, tooth_buf,
                    tip_x, tip_y, seg_len * 0.62, f_wid_base * 0.72, ang_tip,
                    c_tip, c_fl4_gold, alpha_scale=alp_fl, height_scale=0.06,
                    b_alpha=b_a, b_height=b_h, b_val=b_v, edge_tol=0.45, tooth_strength=0.14,
                )

        out[meadow_bg] = m_canvas[meadow_bg]
        h_out[meadow_bg] = m_h[meadow_bg]

        # Round 20: Crisp tiny white 4-petal wildflower clusters scattered organically across the overhead meadow!
        c_fl_w = np.array([0.952, 0.940, 0.882], dtype=np.float32)
        c_fl_c = np.array([0.918, 0.795, 0.325], dtype=np.float32)
        n_wf = 42
        for wi_f in range(n_wf):
            fx_w = float(rng_m.uniform(0.05, 0.95)) * float(W)
            fy_w = float(rng_m.uniform(0.05, 0.95)) * float(H)
            rad_w = max(2, int(round(float(rng_m.uniform(2.6, 4.4)) * s)))
            rot_w = float(rng_m.uniform(0.0, math.pi * 0.5))
            ix_w = int(np.clip(round(fx_w), 4, W - 5))
            iy_w = int(np.clip(round(fy_w), 4, H - 5))
            if not meadow_bg[iy_w, ix_w] or float(luma[iy_w, ix_w]) < 0.36 or float(hol_core_protect[iy_w, ix_w]) > 0.25 or float(fig_protect_4a[iy_w, ix_w]) < 0.88:
                continue
            ix_w = int(np.clip(round(fx_w + float(sdx_4a[iy_w, ix_w]) * 18.0 * s), 4, W - 5))
            iy_w = int(np.clip(round(fy_w - float(sdy_4a[iy_w, ix_w]) * 18.0 * s), 4, H - 5))
            if not meadow_bg[iy_w, ix_w] or float(hol_core_protect[iy_w, ix_w]) > 0.25 or float(fig_protect_4a[iy_w, ix_w]) < 0.88:
                continue
            y0_w, y1_w = max(0, iy_w - rad_w - 1), min(H, iy_w + rad_w + 2)
            x0_w, x1_w = max(0, ix_w - rad_w - 1), min(W, ix_w + rad_w + 2)
            dy_w, dx_w = np.mgrid[y0_w:y1_w, x0_w:x1_w].astype(np.float32)
            ddx = dx_w - float(ix_w)
            ddy = dy_w - float(iy_w)
            rr_w = np.sqrt(ddx * ddx + ddy * ddy + 1e-6)
            ang_w = np.arctan2(ddy, ddx) + rot_w
            # 4-petal botanical silhouette (looks like real tiny daisies, not round dots!)
            r_petal = float(rad_w) * (0.68 + 0.34 * np.cos(4.0 * ang_w))
            pet_a = np.clip((r_petal - rr_w) / 1.05, 0.0, 1.0) * 0.94 * strength
            core_a = np.clip((float(rad_w) * 0.36 - rr_w) / 0.75, 0.0, 1.0) * 0.95 * strength
            patch_w = out[y0_w:y1_w, x0_w:x1_w]
            patch_w[:] = patch_w * (1.0 - pet_a[..., None]) + c_fl_w[None, None, :] * pet_a[..., None]
            patch_w[:] = patch_w * (1.0 - core_a[..., None]) + c_fl_c[None, None, :] * core_a[..., None]

    # 1) Grounded dark-olive cast shadow tucked cleanly beneath the lying boy (offset down-right!)
    pad_sh = max(14, int(round(20.0 * max(fig_s, 0.75) * s)))
    sy0, sy1 = max(0, y0_f - pad_sh), min(H, y1_f + pad_sh)
    sx0, sx1 = max(0, x0_f - pad_sh), min(W, x1_f + pad_sh)
    sub_fig = fig_mask[sy0:sy1, sx0:sx1].astype(np.float32)
    dark_limb_m = jeans_m | skin_m | hair_m
    sub_dark_limb = dark_limb_m[sy0:sy1, sx0:sx1].astype(np.float32)
    ox_sh = max(2, int(round(3.6 * s * fig_s)))
    oy_sh = max(2, int(round(3.0 * s * fig_s)))
    shifted = np.zeros_like(sub_fig)
    shifted[oy_sh:, ox_sh:] = sub_fig[:-oy_sh, :-ox_sh]
    sh_halo = _gauss_f32(shifted, sigma=max(1.8, 3.0 * s * fig_s))
    sh_alpha = np.clip((sh_halo * 1.15) * (1.0 - sub_fig) * (0.52 * strength), 0.0, 0.56)
    sh_col = np.array([0.135, 0.228, 0.105], dtype=np.float32)[None, None, :]
    out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] * (1.0 - sh_alpha[..., None]) + sh_col * sh_alpha[..., None]

    # Round 17: Smooth dilated figure collar around dark-denim/skin silhouette to suppress bright
    # pale-greenish/cream edge chatter where meadow emboss/highlights meet narrow trouser legs & arms.
    limb_collar = np.clip(_gauss_f32(sub_dark_limb, sigma=max(3.8, 5.2 * s)) * 2.65, 0.0, 1.0)
    limb_outer = np.clip(limb_collar * (1.0 - sub_fig), 0.0, 1.0)
    sub_out_l = out[sy0:sy1, sx0:sx1]
    sub_luma_l = (0.2126 * sub_out_l[..., 0] + 0.7152 * sub_out_l[..., 1] + 0.0722 * sub_out_l[..., 2])
    bright_chatter = np.clip((sub_luma_l - 0.42) / 0.18, 0.0, 1.0) * limb_outer * (0.86 * strength)
    mid_olive_collar = np.array([0.385, 0.485, 0.215], dtype=np.float32)[None, None, :]
    out[sy0:sy1, sx0:sx1] = sub_out_l * (1.0 - bright_chatter[..., None]) + mid_olive_collar * bright_chatter[..., None]

    # 2) Round 2 + Round 6 + Round 10 + Round 17: Clean, simplified gouache clothing planes inside the lying figure
    #    (off-white tee, slate-indigo trousers, warm skin, dark hair) — removes blotchy impasto noise &
    #    dampens heightfield relief UNIFORMLY inside the figure (including thin legs/arms at max pullback!)
    #    and across a wide smooth transition collar outside the silhouette (ZERO Sobel height cliff / wavy halo,
    #    ZERO hard rectangular ROI box seam!).
    fig_canvas = out[y0_f:y1_f, x0_f:x1_f].copy()
    fig_h_collar = np.clip(_gauss_f32(sub_fig, sigma=max(5.2, 8.2 * s)) * 2.15, 0.0, 1.0)
    fig_h_soft = np.maximum(sub_fig, np.maximum(fig_h_collar, limb_collar))
    h_out[sy0:sy1, sx0:sx1] = h_out[sy0:sy1, sx0:sx1] * (1.0 - 0.96 * strength * fig_h_soft)
    if emboss_suppress_out is not None:
        # Suppress bright emboss/spec highlights inside the smooth dilated figure & dark-limb collar
        emb_collar = np.clip(np.maximum(sub_fig, np.maximum(fig_h_collar * 0.92, limb_collar * 1.0)), 0.0, 1.0) * strength
        emboss_suppress_out[sy0:sy1, sx0:sx1] = np.maximum(emboss_suppress_out[sy0:sy1, sx0:sx1], emb_collar)
    fig_ref = ref_img[y0_f:y1_f, x0_f:x1_f]
    fig_tooth = tooth_buf[y0_f:y1_f, x0_f:x1_f]

    # 2a) Round 25: Relaxed painterly sunlit cream-white tee (#FAF6EC) with soft cool periwinkle-slate
    #     crease folds (#B4C2DC), organic shoulder/shirt-hem contour softening, warm peach skin (#E8B28E)
    #     with soft rose-ochre neck/forearm shadow, and natural slate-indigo denim (#3D5478 / #263858)!
    sh_lit = np.array([0.956, 0.942, 0.902], dtype=np.float32)  # #FAF6EC sunlit cream-white tee (clamped <0.96)
    sh_mid = np.array([0.858, 0.872, 0.910], dtype=np.float32)  # sky-lit cream midtone
    sh_shd = np.array([0.706, 0.761, 0.863], dtype=np.float32)  # #B4C2DC cool periwinkle-slate crease fold
    sh_dp  = np.array([0.568, 0.635, 0.772], dtype=np.float32)  # deeper under-arm / shirt-hem fold valley
    sk_lit = np.array([0.910, 0.698, 0.557], dtype=np.float32)  # #E8B28E warm sunlit peach skin!
    sk_shd = np.array([0.765, 0.525, 0.415], dtype=np.float32)  # soft rose-ochre neck/forearm shadow
    sub_shirt = shirt_m[y0_f:y1_f, x0_f:x1_f]
    sub_skin = skin_m[y0_f:y1_f, x0_f:x1_f]
    # Reclassify pale mannequin face/neck (top v_f < 0.165) and lower forearms/hands (v_f in 0.34..0.58, |u_f-0.5| > 0.27)
    # as warm natural peach skin so the boy never looks like a pale white mannequin!
    inferred_head_skin = sub_shirt & (v_f < 0.165)
    inferred_arm_skin = sub_shirt & (v_f > 0.34) & (v_f < 0.58) & (np.abs(u_f - 0.50) > 0.27)
    sub_skin_full = sub_skin | inferred_head_skin | inferred_arm_skin
    sub_shirt_clean = sub_shirt & (~sub_skin_full)

    if np.any(sub_shirt_clean):
        # Relaxed diagonal linen folds across chest, relaxed shoulders, and loose shirt hem
        hem_fold = 0.22 * np.exp(-(((v_f - 0.48) / 0.055) ** 2)) * (0.55 + 0.45 * np.sin(u_f * 14.0))
        shdr_soft = 0.14 * np.exp(-(((v_f - 0.21) / 0.060) ** 2)) * np.clip((np.abs(u_f - 0.50) - 0.16) / 0.22, 0.0, 1.0)
        sun_plane = np.clip(
            0.58 - 0.86 * (u_f - 0.45) - 0.22 * (v_f - 0.32)
            + 0.17 * np.sin(u_f * 10.5 + v_f * 7.2 - 0.4)
            - hem_fold - shdr_soft,
            0.0, 1.0,
        )
        t_hi = np.clip((sun_plane - 0.58) / 0.16, 0.0, 1.0)[..., None]
        t_mid = np.clip((sun_plane - 0.36) / 0.18, 0.0, 1.0)[..., None]
        t_dp = np.clip((0.28 - sun_plane) / 0.22, 0.0, 1.0)[..., None]
        shirt_plane = sh_shd * (1.0 - t_mid) + sh_mid * (t_mid * (1.0 - t_hi)) + sh_lit * (t_mid * t_hi)
        shirt_plane = shirt_plane * (1.0 - 0.55 * t_dp) + sh_dp * (0.55 * t_dp)
        blend_s = 0.96 * strength
        fig_canvas[sub_shirt_clean] = fig_canvas[sub_shirt_clean] * (1.0 - blend_s) + shirt_plane[sub_shirt_clean] * blend_s

    # 2b) Natural slate-indigo denim trousers (#3D5478 lit / #263858 shadow) at full opacity (zero blotchy pixels!)
    dn_lit = np.array([0.275, 0.368, 0.518], dtype=np.float32)  # sunlit slate-indigo denim highlight
    dn_mid = np.array([0.239, 0.329, 0.471], dtype=np.float32)  # #3D5478 natural slate-indigo denim
    dn_shd = np.array([0.149, 0.220, 0.345], dtype=np.float32)  # #263858 deep denim fold shadow
    sub_jeans = jeans_m[y0_f:y1_f, x0_f:x1_f]
    if np.any(sub_jeans):
        knee_crease = 0.14 * np.sin(v_f * 16.0 - u_f * 4.5)
        dn_plane = np.clip(0.62 - 0.60 * (u_f - 0.45) - 0.14 * (v_f - 0.65) + knee_crease, 0.0, 1.0)
        tj_hi = np.clip((dn_plane - 0.56) / 0.18, 0.0, 1.0)[..., None]
        tj_lo = np.clip((dn_plane - 0.28) / 0.18, 0.0, 1.0)[..., None]
        jeans_plane = dn_shd * (1.0 - tj_lo) + dn_mid * (tj_lo * (1.0 - tj_hi)) + dn_lit * (tj_lo * tj_hi)
        blend_j = 0.96 * strength
        fig_canvas[sub_jeans] = fig_canvas[sub_jeans] * (1.0 - blend_j) + jeans_plane[sub_jeans] * blend_j

    # 2c) Warm sunlit peach skin (#E8B28E) with soft rose-ochre shadow on neck & forearms!
    if np.any(sub_skin_full):
        neck_shd_b = 0.32 * np.exp(-(((v_f - 0.145) / 0.032) ** 2))
        forearm_shd_b = 0.22 * np.clip((v_f - 0.38) / 0.16, 0.0, 1.0) * np.clip((np.abs(u_f - 0.50) - 0.24) / 0.20, 0.0, 1.0)
        sk_t = np.clip(0.68 - 0.56 * (u_f - 0.46) - 0.20 * (v_f - 0.32) - neck_shd_b - forearm_shd_b, 0.0, 1.0)[..., None]
        sk_grad = sk_shd * (1.0 - sk_t) + sk_lit * sk_t
        fig_canvas[sub_skin_full] = fig_canvas[sub_skin_full] * (1.0 - 0.94 * strength) + sk_grad[sub_skin_full] * (0.94 * strength)

    sub_hair = hair_m[y0_f:y1_f, x0_f:x1_f]
    if np.any(sub_hair):
        hr_lit = np.array([0.245, 0.238, 0.335], dtype=np.float32)  # sunlit dark indigo-brown hair
        hr_shd = np.array([0.135, 0.128, 0.198], dtype=np.float32)  # deep indigo-brown shadow
        hr_t = np.clip(0.65 - 0.70 * (u_f - 0.45) - 0.50 * v_f, 0.0, 1.0)[..., None]
        hr_grad = hr_shd * (1.0 - hr_t) + hr_lit * hr_t
        fig_canvas[sub_hair] = fig_canvas[sub_hair] * (1.0 - 0.92 * strength) + hr_grad[sub_hair] * (0.92 * strength)

    sub_fig_box = fig_mask[y0_f:y1_f, x0_f:x1_f]
    out_box = out[y0_f:y1_f, x0_f:x1_f]
    out_box[sub_fig_box] = fig_canvas[sub_fig_box]

    # 2d) Round 27: Slightly more relaxed supine outer forearm/hand silhouette (05-04a)!
    #     Softens the rigid straight-down forearm/hand contour subtly outward (2-4.5px scaled by fig_s)
    #     with a natural grass-tucked relaxation while keeping emboss_suppress_out 100% halo-free!
    if bw_f >= 14 and bh_f >= 32:
        arm_shift_px = max(1, int(round(3.0 * s * max(fig_s, 0.65))))
        arm_zone_sub = np.zeros_like(sub_fig, dtype=np.float32)
        yy_sub_n = (np.arange(sy0, sy1, dtype=np.float32)[:, None] - float(y0_f)) / max(float(bh_f), 1.0)
        xx_sub_n = (np.arange(sx0, sx1, dtype=np.float32)[None, :] - float(x0_f)) / max(float(bw_f), 1.0)
        # Tapered relaxation profile peaking around lower forearms/hands (v in 0.36..0.56)
        v_arm_w = np.exp(-(((yy_sub_n - 0.47) / 0.095) ** 2)).astype(np.float32)
        left_outer_src = sub_fig * (xx_sub_n < 0.34).astype(np.float32) * v_arm_w
        right_outer_src = sub_fig * (xx_sub_n > 0.66).astype(np.float32) * v_arm_w
        if arm_shift_px < sub_fig.shape[1] - 2:
            arm_zone_sub[:, :-arm_shift_px] = np.maximum(arm_zone_sub[:, :-arm_shift_px], left_outer_src[:, arm_shift_px:])
            arm_zone_sub[:, arm_shift_px:] = np.maximum(arm_zone_sub[:, arm_shift_px:], right_outer_src[:, :-arm_shift_px])
        relax_soft = np.clip(_gauss_f32(arm_zone_sub, sigma=max(0.85, 1.3 * s)) * 1.45, 0.0, 1.0)
        relax_ext = np.clip(relax_soft * (1.0 - sub_fig), 0.0, 1.0)
        if np.any(relax_ext > 0.04):
            # Warm sunlit peach forearm/hand outer contour with soft rose-ochre underside grounding
            sk_relax = (sk_lit * 0.62 + sk_shd * 0.38).astype(np.float32)[None, None, :]
            a_rel = (relax_ext * (0.76 * strength))[..., None]
            out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] * (1.0 - a_rel) + sk_relax * a_rel
            # Keep emboss_suppress_out & heightfield dampening 100% halo-free over the relaxed outer forearm/hand!
            rel_collar = np.clip(_gauss_f32(relax_ext, sigma=max(2.6, 4.0 * s)) * 2.1, 0.0, 1.0)
            h_out[sy0:sy1, sx0:sx1] = h_out[sy0:sy1, sx0:sx1] * (1.0 - 0.92 * strength * rel_collar)
            if emboss_suppress_out is not None:
                emboss_suppress_out[sy0:sy1, sx0:sx1] = np.maximum(
                    emboss_suppress_out[sy0:sy1, sx0:sx1],
                    np.clip(rel_collar * strength, 0.0, 1.0),
                )

    # 3) Subtle dry-brush contour softening along the figure silhouette (crisp edge, zero blurry halo ring!)
    fig_f = fig_mask[sy0:sy1, sx0:sx1].astype(np.float32)
    soft_m = _gauss_f32(fig_f, sigma=max(0.65, 0.90 * s))
    edge_band = np.clip(4.0 * soft_m * (1.0 - soft_m), 0.0, 1.0)
    # Modulate edge softness slightly with cold-press tooth so silhouette reads as crisp gouache, not halo blur
    edge_tooth = np.clip(0.72 + 0.32 * tooth_buf[sy0:sy1, sx0:sx1], 0.40, 1.10)
    edge_w = np.clip(edge_band * edge_tooth * (0.42 * strength), 0.0, 0.45)
    if np.any(edge_w > 0.02):
        sub_out = out[sy0:sy1, sx0:sx1]
        sub_blur = _gauss_f32(sub_out, sigma=max(0.75, 1.05 * s))
        out[sy0:sy1, sx0:sx1] = sub_out * (1.0 - edge_w[..., None]) + sub_blur * edge_w[..., None]

    # 4) Figure-locked overlapping painted grass tufts weaving across shoulders, shirt hem, arms & jeans edges!
    # Compute boundary pixels of fig_mask strictly below the face (v_f >= 0.14) so face stays clean
    eroded = fig_mask.copy()
    eroded[1:, :] &= fig_mask[:-1, :]
    eroded[:-1, :] &= fig_mask[1:, :]
    eroded[:, 1:] &= fig_mask[:, :-1]
    eroded[:, :-1] &= fig_mask[:, 1:]
    bdy_mask = fig_mask & (~eroded)
    by_all, bx_all = np.where(bdy_mask)
    if len(by_all) >= 12:
        # Filter out top head/face crown (keep shoulders, arms, shirt hem, jeans & ankles!)
        v_bdy = (by_all.astype(np.float32) - float(y0_f)) / float(bh_f)
        keep_b = v_bdy >= 0.15
        by_k = by_all[keep_b]
        bx_k = bx_all[keep_b]
        if len(by_k) >= 8:
            # Sort boundary pixels angularly around the figure centroid for deterministic even spacing!
            cx_c = float(x0_f) + 0.5 * float(bw_f)
            cy_c = float(y0_f) + 0.5 * float(bh_f)
            ang_b = np.arctan2(by_k.astype(np.float32) - cy_c, bx_k.astype(np.float32) - cx_c)
            ord_b = np.argsort(ang_b)
            by_k = by_k[ord_b]
            bx_k = bx_k[ord_b]

            # Round 10: Scale tuft count, opacity & height cleanly with fig_s so scaled-down pullback
            # figures never develop a wavy scalloped halo ring hugging thin legs and torso!
            pullback_scale = float(np.clip((fig_s - 0.35) / 0.55, 0.25, 1.0))
            n_tufts = min(40, max(14, int(round(32 * fig_s * pullback_scale))))
            sample_idx = np.linspace(0, len(by_k) - 1, n_tufts, dtype=np.int32)
            rng_t = np.random.default_rng((int(seed) + 70404) & 0xFFFFFFFF)
            hold_step = int(frame_idx) // 2
            t_wind = float(hold_step) / 12.0

            # Precompute soft blurred meadow color outside fig_mask for natural local color sampling
            meadow_only = np.where(fig_mask[..., None], 0.0, out).astype(np.float32)
            meadow_w = (~fig_mask).astype(np.float32)
            m_num = _gauss_f32(meadow_only, sigma=max(2.5, 4.5 * s))
            m_den = np.maximum(_gauss_f32(meadow_w, sigma=max(2.5, 4.5 * s)), 1e-4)
            local_meadow = (m_num / m_den[..., None]).astype(np.float32)

            for ti, bi_idx in enumerate(sample_idx):
                bx_p = float(bx_k[bi_idx])
                by_p = float(by_k[bi_idx])
                # Inward vector from boundary toward figure center + gentle windswept breeze angle
                vx_in = cx_c - bx_p
                vy_in = cy_c - by_p
                vlen = max(math.hypot(vx_in, vy_in), 1e-4)
                vx_in /= vlen
                vy_in /= vlen

                # Verify this boundary point faces genuine outer meadow (skip narrow inner arm-to-torso gaps!)
                ox_chk = int(np.clip(round(bx_p - vx_in * 5.5 * s), 0, W - 1))
                oy_chk = int(np.clip(round(by_p - vy_in * 5.5 * s), 0, H - 1))
                if fig_mask[oy_chk, ox_chk]:
                    continue

                # Gentle on-2s locked wind sway
                sway = 0.12 * math.sin(t_wind * 1.25 + ti * 0.65)
                # Sweep mostly tangential/diagonal along the meadow breeze so tips feather the edge organically
                # rather than slicing perpendicularly across thin arms!
                tx_tan = -vy_in
                ty_tan = vx_in
                # Pick tangent sign aligned with the rightward/upward breeze
                if tx_tan * 0.85 + ty_tan * (-0.35) < 0.0:
                    tx_tan, ty_tan = -tx_tan, -ty_tan
                dir_x = 0.36 * vx_in + 0.64 * tx_tan
                dir_y = 0.36 * vy_in + 0.64 * ty_tan
                tuft_ang = math.atan2(dir_y, dir_x) + sway + float(rng_t.uniform(-0.18, 0.18))

                # Sample local meadow color just outside the silhouette
                sx_m = int(np.clip(round(bx_p - vx_in * 4.5 * s), 0, W - 1))
                sy_m = int(np.clip(round(by_p - vy_in * 4.5 * s), 0, H - 1))
                base_g = local_meadow[sy_m, sx_m]
                if float(base_g[1]) < float(base_g[2]) + 0.04:
                    base_g = np.array([0.46, 0.56, 0.27], dtype=np.float32)

                dv_t = float(rng_t.uniform(-0.045, 0.055))
                # Round 17: Along dark-denim trousers and thin arms, keep perimeter grass tufts
                # harmoniously subdued (never bright pale-greenish/cream highlights hugging dark jeans!)
                is_near_dark_limb = bool(dark_limb_m[int(np.clip(round(by_p), 0, H - 1)), int(np.clip(round(bx_p), 0, W - 1))])
                if is_near_dark_limb:
                    base_g = np.minimum(base_g, np.array([0.46, 0.56, 0.26], dtype=np.float32))
                    col0 = pal.apply_painterly_temp_shift(base_g * 0.90, dv_t - 0.02, temp_strength=0.28, min_val=0.06, max_val=0.68)
                    col1 = pal.apply_painterly_temp_shift(base_g * 0.96, dv_t, temp_strength=0.28, min_val=0.06, max_val=0.72)
                    tuft_alp_mul = 0.55 * pullback_scale
                    tuft_h_mul = 0.02 * fig_s
                else:
                    col0 = pal.apply_painterly_temp_shift(base_g * 0.96, dv_t - 0.02, temp_strength=0.36, min_val=0.06, max_val=0.88)
                    col1 = pal.apply_painterly_temp_shift(base_g * 1.06, dv_t + 0.04, temp_strength=0.36, min_val=0.08, max_val=0.90)
                    tuft_alp_mul = pullback_scale
                    tuft_h_mul = 0.08 * fig_s

                tuft_len = float(rng_t.uniform(5.5, 9.5)) * s * fig_s
                tuft_wid = float(rng_t.uniform(1.8, 3.0)) * s * fig_s
                # Round 25: Delicate sunlit/olive grass blades softly tucking over the outer edges of
                # shoes/ankles (v_f >= 0.82), cuffs/hem (v_f in 0.46..0.58), and sleeves/shoulders (v_f in 0.19..0.44)
                # so the lying boy feels genuinely nestled inside the swaying meadow rather than pasted on top!
                v_p_norm = (by_p - float(y0_f)) / float(bh_f)
                is_tuck_zone = (v_p_norm >= 0.82) or (0.46 <= v_p_norm <= 0.58) or (0.19 <= v_p_norm <= 0.44)
                if is_tuck_zone:
                    # Shift slightly further inward so delicate blade tips tuck naturally over shoes, cuffs & sleeves
                    tuck_reach = 0.14 if v_p_norm >= 0.82 else 0.24
                    tcx = bx_p - vx_in * (tuck_reach * tuft_len)
                    tcy = by_p - vy_in * (tuck_reach * tuft_len)
                    tuft_len_eff = tuft_len * (1.28 if v_p_norm >= 0.82 else 1.15)
                    tuft_alp_eff = float(rng_t.uniform(0.46, 0.68)) * strength * max(0.45, tuft_alp_mul)
                else:
                    tcx = bx_p - vx_in * (0.46 * tuft_len)
                    tcy = by_p - vy_in * (0.46 * tuft_len)
                    tuft_len_eff = tuft_len
                    tuft_alp_eff = float(rng_t.uniform(0.30, 0.48)) * strength * tuft_alp_mul

                b_a, b_h, b_v = brushes[ti % len(brushes)]
                _stamp_impasto_dab(
                    out, h_out, ref_img, tooth_buf,
                    tcx, tcy, tuft_len_eff, tuft_wid, tuft_ang,
                    col0, col1,
                    alpha_scale=tuft_alp_eff,
                    height_scale=tuft_h_mul * 0.45,  # zero halo/emboss ridge chatter!
                    b_alpha=b_a, b_height=b_h, b_val=b_v,
                    edge_tol=1.8,  # Intentionally feather across the grass-to-figure silhouette!
                    tooth_strength=0.26,
                )

    # Round 10 + Round 17: Re-dampen heightfield smoothly across the figure silhouette collar after Step 4 tufts
    # so the downstream 3D impasto relief pass NEVER produces a wavy vertical halo/ripple around legs/torso!
    h_out[sy0:sy1, sx0:sx1] = h_out[sy0:sy1, sx0:sx1] * (1.0 - 0.96 * strength * fig_h_soft)

    # 5) Round 8 + Round 17 + Round 19: Enrich the dark human-shaped meadow shadow hollow next to the lying figure
    #    with broad, cohesive flat-brush dark-olive/moss gouache planes inside the hollow and subtle
    #    low-contrast curved grass tufts restricted primarily to the outer rim!
    out, h_out = _enrich_overhead_shadow_hollow(
        out, h_out, ref_img, tooth_buf, brushes,
        fig_mask=fig_mask,
        fig_bbox=(y0_f, y1_f, x0_f, x1_f),
        is_meadow=is_meadow,
        luma=luma,
        strength=strength,
        seed=seed,
        frame_idx=frame_idx,
        emboss_suppress_out=emboss_suppress_out,
        precomputed_hol=(hol_mask_pre, hol_bbox_pre),
    )

    return out.astype(np.float32), h_out.astype(np.float32)


def _detect_overhead_shadow_hollow_mask(
    ref_img: np.ndarray,
    fig_mask: np.ndarray,
    fig_bbox: Tuple[int, int, int, int],
    is_meadow: np.ndarray,
    luma: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Round 19 helper: Isolate the recessed empty human-shaped meadow shadow hollow to the left of `fig_mask`."""
    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    y0_f, y1_f, x0_f, x1_f = fig_bbox
    bw_f = max(1, x1_f - x0_f)
    bh_f = max(1, y1_f - y0_f)

    rx0 = max(0, x0_f - int(round(2.55 * bw_f)))
    rx1 = min(W, x0_f + int(round(0.06 * bw_f)))
    ry0 = max(0, y0_f - int(round(0.18 * bh_f)))
    ry1 = min(H, y1_f + int(round(0.18 * bh_f)))
    if rx1 - rx0 < 12 or ry1 - ry0 < 16:
        return None, None

    roi_meadow = is_meadow[ry0:ry1, rx0:rx1] & (~fig_mask[ry0:ry1, rx0:rx1])
    if int(roi_meadow.sum()) < 64:
        return None, None

    roi_luma = luma[ry0:ry1, rx0:rx1]
    med_luma = float(np.median(roi_luma[roi_meadow]))
    dark_cand = roi_meadow & (roi_luma < (med_luma - 0.058))
    if int(dark_cand.sum()) < max(36, int(0.0007 * H * W)):
        return None, None

    cand_bridge = (_gauss_f32(dark_cand.astype(np.float32), sigma=max(1.4, 2.2 * s)) > 0.24) | dark_cand
    hol_roi = _largest_component_mask(cand_bridge, ds=2 if H >= 360 else 1) & (~fig_mask[ry0:ry1, rx0:rx1])
    hol_area = int(hol_roi.sum())
    if hol_area < max(40, int(0.0008 * H * W)):
        return None, None

    hy_r, hx_r = np.where(hol_roi)
    hy0, hy1 = ry0 + int(hy_r.min()), ry0 + int(hy_r.max()) + 1
    hx0, hx1 = rx0 + int(hx_r.min()), rx0 + int(hx_r.max()) + 1
    hol_mask = np.zeros((H, W), dtype=bool)
    hol_mask[ry0:ry1, rx0:rx1] = hol_roi
    return hol_mask, (hy0, hy1, hx0, hx1)


def _enrich_overhead_shadow_hollow(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    fig_mask: np.ndarray,
    fig_bbox: Tuple[int, int, int, int],
    is_meadow: np.ndarray,
    luma: np.ndarray,
    strength: float = 1.0,
    seed: int = 20250501,
    frame_idx: int = 0,
    emboss_suppress_out: Optional[np.ndarray] = None,
    precomputed_hol: Optional[Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 8 + Round 19: Enrich the empty human-shaped meadow shadow hollow next to the lying figure in `05-04a`.

      1. Isolates the recessed shadow hollow to the left of the lying figure (strictly excluding `fig_mask`).
      2. Paints directional wind-swept grass-blade gouache brushwork inside the hollow with subtle
         cool-olive / muted slate-indigo shadow-core tonal variation (zero cyan/teal, zero pure black),
         preserving cohesive dark-olive silhouette readability even when a bright sunlit wind wave passes over it.
      3. Adds warm dappled sunlit-edge modulation and feathered dry-brush grass wisps along the
         shadow hollow's outer perimeter so it integrates organically with the surrounding sunlit meadow.
    Strictly deterministic and locked on-2s (`frame_idx // 2`) for zero temporal flicker.
    """
    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    y0_f, y1_f, x0_f, x1_f = fig_bbox
    bw_f = max(1, x1_f - x0_f)
    bh_f = max(1, y1_f - y0_f)
    fig_s = float(np.clip(min(bw_f, bh_f) / 72.0, 0.42, 1.65))

    if precomputed_hol is not None:
        hol_mask, hol_bbox = precomputed_hol
    else:
        hol_mask, hol_bbox = _detect_overhead_shadow_hollow_mask(ref_img, fig_mask, fig_bbox, is_meadow, luma)
    if hol_mask is None or hol_bbox is None:
        return canvas, height_buf

    hy0, hy1, hx0, hx1 = hol_bbox
    hw_h = max(1, hx1 - hx0)
    hh_h = max(1, hy1 - hy0)

    out = canvas.copy()
    h_out = height_buf.copy()

    # Round 20: Crisp, unmistakable dark-olive grass-pressed human shadow hollow (#26401E-#1B3016)
    # bordered by feathery inward-leaning sunlit golden-olive grass tips (like static_01_meadow_hollow.jpg)!
    c_slate_core  = np.array([0.106, 0.188, 0.086], dtype=np.float32)  # #1B3016 deep pressed-grass shadow core
    c_cool_olive  = np.array([0.149, 0.251, 0.118], dtype=np.float32)  # #26401E crisp dark-olive hollow plane
    c_mid_olive   = np.array([0.275, 0.402, 0.168], dtype=np.float32)  # lush olive inner-wall transition
    c_dapple_warm = np.array([0.825, 0.842, 0.352], dtype=np.float32)  # sunlit golden-olive rim catchlight
    c_rim_sun     = np.array([0.865, 0.862, 0.365], dtype=np.float32)  # feathery inward-leaning sunlit grass tips

    hold_step = int(frame_idx) // 2
    t_wind = float(hold_step) / 12.0
    rng_h = np.random.default_rng((int(seed) + 80404) & 0xFFFFFFFF)

    # 1) Crisp, unmistakable dark-olive grass-pressed human shadow hollow silhouette (zero blurry washout!)
    pad_h = max(14, int(round(22.0 * s * fig_s)))
    py0, py1 = max(0, hy0 - pad_h), min(H, hy1 + pad_h)
    px0, px1 = max(0, hx0 - pad_h), min(W, hx1 + pad_h)
    sub_hol = hol_mask[py0:py1, px0:px1].astype(np.float32)
    fig_prox_blur = _gauss_f32(fig_mask[py0:py1, px0:px1].astype(np.float32), sigma=max(2.2, 4.0 * s))
    sub_fig_excl = np.clip(1.0 - fig_prox_blur * 1.35, 0.0, 1.0) * (~fig_mask[py0:py1, px0:px1]).astype(np.float32)

    # Tighter crisp edge (sigma ~1.6-2.8px) so the human-shaped hollow reads sharply from KF #15 through KF #23!
    soft_hol = _gauss_f32(sub_hol, sigma=max(1.4, 2.6 * s * fig_s))
    core_w = np.clip((soft_hol - 0.22) / 0.44, 0.0, 1.0) * sub_fig_excl

    yy_p, xx_p = np.mgrid[py0:py1, px0:px1].astype(np.float32)
    u_h = (xx_p - float(hx0)) / float(hw_h)
    v_h = (yy_p - float(hy0)) / float(hh_h)
    core_wave = 0.5 + 0.5 * np.sin(u_h * 8.5 - v_h * 14.5 + 0.4 * math.sin(t_wind * 0.8))
    core_wave2 = 0.5 + 0.5 * np.cos(u_h * 15.0 + v_h * 9.5 - 0.3 * math.cos(t_wind * 0.7))
    slate_bias = np.clip(0.76 - 0.82 * u_h + 0.34 * (core_wave - 0.5), 0.0, 1.0)[..., None]
    olive_lift = np.clip((core_wave * 0.62 + core_wave2 * 0.38 - 0.36) / 0.58, 0.0, 1.0)[..., None]
    core_tint = c_cool_olive[None, None, :] * (1.0 - slate_bias) + c_slate_core[None, None, :] * slate_bias
    core_tint = core_tint * (1.0 - 0.62 * olive_lift) + c_mid_olive[None, None, :] * (0.62 * olive_lift)
    # Strong opaque dark-olive core cohesion so it stays unmistakable from KF #15 all the way to KF #23!
    core_blend = (core_w * (0.82 * strength))[..., None]
    out[py0:py1, px0:px1] = out[py0:py1, px0:px1] * (1.0 - core_blend) + core_tint * core_blend

    # 2) Subtle warm dappled sunlit-edge modulation around the hollow outer rim (never lifting interior core!)
    soft_hol_rim = _gauss_f32(sub_hol, sigma=max(3.8, 6.8 * s * fig_s))
    rim_band = np.clip(4.0 * soft_hol_rim * (1.0 - soft_hol_rim), 0.0, 1.0) * (1.0 - 0.85 * core_w) * sub_fig_excl
    dapple_pat = (
        0.52
        + 0.30 * np.sin(u_h * 9.5 - v_h * 13.5 + 0.35 * t_wind)
        + 0.18 * np.cos(u_h * 15.0 + v_h * 8.5 - 0.25 * t_wind)
    )
    sun_side = np.clip(0.35 + 0.65 * u_h, 0.15, 1.0)
    dapple_w = np.clip(rim_band * np.clip((dapple_pat - 0.42) / 0.50, 0.0, 1.0) * sun_side * (0.12 * strength), 0.0, 0.13)
    dapple_tooth = np.clip(0.78 + 0.32 * tooth_buf[py0:py1, px0:px1], 0.42, 1.15)
    dapple_eff = (dapple_w * dapple_tooth)[..., None]
    out[py0:py1, px0:px1] = out[py0:py1, px0:px1] * (1.0 - dapple_eff) + c_dapple_warm[None, None, :] * dapple_eff

    # 3) Round 10 + Round 17: Broad, cohesive, confident FLAT-BRUSH dark-olive/moss gouache planes
    #    INSIDE the shadow hollow (eliminating busy bright micro-relief squiggles at 200% macro!).
    #    Flatten residual heightfield & suppress bright emboss catchlights inside the recessed hollow core.
    h_out[py0:py1, px0:px1] = h_out[py0:py1, px0:px1] * (1.0 - 0.86 * strength * core_w)
    if emboss_suppress_out is not None:
        hol_emb_w = np.clip(soft_hol * 0.92, 0.0, 0.90) * sub_fig_excl * strength
        emboss_suppress_out[py0:py1, px0:px1] = np.maximum(emboss_suppress_out[py0:py1, px0:px1], hol_emb_w)

    hol_ys, hol_xs = np.where(hol_mask)
    n_inner = min(30, max(16, int(round(24 * fig_s))))
    flat_ids_h = (3, 7, 0, 4)
    if len(hol_ys) >= 16:
        # Softly unify underlying noise inside hollow core before laying broad flat-brush gouache planes
        sub_h_sm = _gauss_f32(out[py0:py1, px0:px1], sigma=max(1.8, 3.0 * s))
        sm_blend = (core_w * (0.48 * strength))[..., None]
        out[py0:py1, px0:px1] = out[py0:py1, px0:px1] * (1.0 - sm_blend) + sub_h_sm * sm_blend

        inner_canvas = out.copy()
        inner_h = h_out.copy()
        # Stratified vertical sampling along the human-shaped hollow so head, torso, and legs get broad cohesive planes
        ord_y = np.argsort(hol_ys * W + hol_xs)
        pick_idx = np.linspace(0, len(ord_y) - 1, n_inner, dtype=np.int32)
        for ki, pi_idx in enumerate(pick_idx):
            idx_p = ord_y[pi_idx]
            px_i = float(hol_xs[idx_p]) + float(rng_h.uniform(-2.0, 2.0)) * s
            py_i = float(hol_ys[idx_p]) + float(rng_h.uniform(-2.0, 2.0)) * s
            uf_i = (px_i - float(hx0)) / float(hw_h)
            vf_i = (py_i - float(hy0)) / float(hh_h)

            # Broad, confident flat-brush dark-olive/moss gouache planes sweeping ENE across the pressed hollow
            sway_i = 0.08 * math.sin(t_wind * 1.15 + uf_i * 2.8 + vf_i * 3.4)
            base_ang = math.radians(-24.0 + 22.0 * (vf_i - 0.5) - 12.0 * (uf_i - 0.5)) + sway_i + float(rng_h.uniform(-0.16, 0.16))
            st_len = float(rng_h.uniform(24.0, 42.0)) * s * fig_s
            st_wid = float(rng_h.uniform(10.0, 18.0)) * s * fig_s

            # Cohesive dark-olive / moss / muted slate-olive tones with lively pressed-grass brushwork texture
            if uf_i < 0.44 and (ki % 3 == 0):
                c0 = np.array([0.088, 0.158, 0.082], dtype=np.float32)
                c1 = c_cool_olive
            elif ki % 3 == 1:
                c0 = c_cool_olive
                c1 = np.array([0.278, 0.412, 0.182], dtype=np.float32)
            else:
                c0 = np.array([0.118, 0.212, 0.105], dtype=np.float32)
                c1 = np.array([0.245, 0.372, 0.165], dtype=np.float32)

            dv_h = float(rng_h.uniform(-0.065, 0.075))
            c0 = pal.apply_painterly_temp_shift(c0, dv_h - 0.025, temp_strength=0.38, min_val=0.052, max_val=0.72)
            c1 = pal.apply_painterly_temp_shift(c1, dv_h + 0.032, temp_strength=0.38, min_val=0.052, max_val=0.74)

            b_a, b_h, b_v = brushes[flat_ids_h[ki % len(flat_ids_h)] % len(brushes)]
            _stamp_impasto_dab(
                inner_canvas, inner_h, ref_img, tooth_buf,
                px_i, py_i, st_len, st_wid, base_ang,
                c0, c1,
                alpha_scale=float(rng_h.uniform(0.64, 0.84)) * strength,
                height_scale=0.08 * fig_s,
                b_alpha=b_a, b_height=b_h, b_val=b_v,
                edge_tol=0.52,
                tooth_strength=0.25,
            )
        # Keep interior gouache planes seamlessly feathered inside the recessed hollow
        contain_w = np.clip(soft_hol * 1.15, 0.0, 1.0) * sub_fig_excl
        out[py0:py1, px0:px1] = out[py0:py1, px0:px1] * (1.0 - contain_w[..., None]) + inner_canvas[py0:py1, px0:px1] * contain_w[..., None]
        h_out[py0:py1, px0:px1] = h_out[py0:py1, px0:px1] * (1.0 - contain_w) + inner_h[py0:py1, px0:px1] * contain_w

    # 4) Round 10 + Round 17: Subtle, subdued curved gouache grass tufts restricted primarily to the
    #    OUTER RIM of the shadow hollow with lower rim-light contrast (so it reads as lush pressed-down
    #    shadow grass rather than busy bright squiggles inside the hollow!).
    er_h = hol_mask.copy()
    er_h[1:, :] &= hol_mask[:-1, :]
    er_h[:-1, :] &= hol_mask[1:, :]
    er_h[:, 1:] &= hol_mask[:, :-1]
    er_h[:, :-1] &= hol_mask[:, 1:]
    bdy_h = hol_mask & (~er_h)
    by_h, bx_h = np.where(bdy_h)
    if len(by_h) >= 12:
        cx_h = float(hx0) + 0.5 * float(hw_h)
        cy_h = float(hy0) + 0.5 * float(hh_h)
        ang_h = np.arctan2(by_h.astype(np.float32) - cy_h, bx_h.astype(np.float32) - cx_h)
        ord_h = np.argsort(ang_h)
        by_h, bx_h = by_h[ord_h], bx_h[ord_h]

        n_wisps = min(30, max(16, int(round(24 * fig_s))))
        w_idx = np.linspace(0, len(by_h) - 1, n_wisps, dtype=np.int32)
        for wi, bi_h in enumerate(w_idx):
            bx_p = float(bx_h[bi_h])
            by_p = float(by_h[bi_h])
            # Never paint over the lying figure
            if fig_mask[int(np.clip(round(by_p), 0, H - 1)), int(np.clip(round(bx_p), 0, W - 1))]:
                continue
            vx_out = bx_p - cx_h
            vy_out = by_p - cy_h
            vlen = max(math.hypot(vx_out, vy_out), 1e-4)
            vx_out /= vlen
            vy_out /= vlen

            # Sweep primarily tangentially & outward along the outer hollow rim, coupled to the
            # same world-anchored travelling wind wave so the hollow's grass rim breathes with the wind!
            cx_f_h = float(x0_f) + 0.5 * float(bw_f)
            cy_f_h = float(y0_f) + 0.5 * float(bh_f)
            px_per_m_h = float((max(float(bh_f) / 1.70, 14.0 * s) ** 0.72) * ((76.0 * s) ** 0.28))
            wx_w = (bx_p - cx_f_h) / px_per_m_h * 0.68
            wy_w = (cy_f_h - by_p) / px_per_m_h * 0.68
            wc_w, lean_w, sdx_w, sdy_w = _tm_wind.eval_meadow_wind_wave_field(wx_w, wy_w, frame_idx)
            tx_w, ty_w = -vy_out, vx_out
            if tx_w * 0.85 + ty_w * (-0.35) < 0.0:
                tx_w, ty_w = -tx_w, -ty_w
            sway_w = lean_w * 0.95
            is_moss_tuft = (wi % 2 == 0)
            if is_moss_tuft:
                # Deep olive-moss curved tuft feathering outward from the hollow rim into the meadow
                base_ang = math.atan2(0.56 * vy_out + 0.44 * ty_w, 0.56 * vx_out + 0.44 * tx_w) + sway_w + float(rng_h.uniform(-0.26, 0.26))
                c_root = (c_cool_olive * 0.72 + c_mid_olive * 0.28).astype(np.float32)
                c_tip = (c_mid_olive * (0.86 - 0.16 * wc_w) + c_rim_sun * (0.14 + 0.16 * wc_w)).astype(np.float32)
                tuft_len = float(rng_h.uniform(16.0, 26.0)) * s * fig_s
                tuft_wid = float(rng_h.uniform(4.2, 6.8)) * s * fig_s
                alp_base = float(rng_h.uniform(0.26, 0.38)) * strength
                rx_0 = bx_p + vx_out * (0.04 * tuft_len) + sdx_w * 14.0 * s * fig_s
                ry_0 = by_p + vy_out * (0.04 * tuft_len) - sdy_w * 14.0 * s * fig_s
            else:
                # Low-contrast olive-sage rim tuft curving tangentially along the outer perimeter
                base_ang = math.atan2(0.24 * vy_out + 0.76 * ty_w, 0.24 * vx_out + 0.76 * tx_w) + sway_w + float(rng_h.uniform(-0.24, 0.24))
                c_root = (c_cool_olive * 0.45 + c_mid_olive * 0.55).astype(np.float32)
                c_tip = (c_mid_olive * (0.76 - 0.18 * wc_w) + c_rim_sun * (0.24 + 0.18 * wc_w)).astype(np.float32)
                tuft_len = float(rng_h.uniform(15.0, 24.0)) * s * fig_s
                tuft_wid = float(rng_h.uniform(3.8, 6.2)) * s * fig_s
                alp_base = float(rng_h.uniform(0.24, 0.36)) * strength
                rx_0 = bx_p + vx_out * (0.14 * tuft_len) + sdx_w * 14.0 * s * fig_s
                ry_0 = by_p + vy_out * (0.14 * tuft_len) - sdy_w * 14.0 * s * fig_s

            curve_bend = float(rng_h.uniform(-0.42, 0.42))
            b_a, b_h, b_v = brushes[flat_ids_h[(wi + 2) % len(flat_ids_h)] % len(brushes)]
            n_tseg = 4
            seg_step = tuft_len / float(n_tseg)
            cx_cur, cy_cur = rx_0, ry_0
            for si_t in range(n_tseg):
                t_s = (float(si_t) + 0.5) / float(n_tseg)
                ang_s = base_ang + curve_bend * (t_s - 0.25)
                nx_cur = cx_cur + math.cos(ang_s) * seg_step
                ny_cur = cy_cur + math.sin(ang_s) * seg_step
                mx_s = 0.5 * (cx_cur + nx_cur)
                my_s = 0.5 * (cy_cur + ny_cur)
                ix_s = int(np.clip(round(mx_s), 0, W - 1))
                iy_s = int(np.clip(round(my_s), 0, H - 1))
                if fig_mask[iy_s, ix_s]:
                    break
                # Smooth taper from fuller root to fine painted tip + soft root/tip alpha envelope
                w_taper = max(0.30, (1.0 - 0.68 * t_s) ** 0.85)
                a_taper = math.sin(math.pi * (0.15 + 0.78 * t_s)) ** 0.80
                c_s0 = (c_root * (1.0 - t_s) + c_tip * t_s).astype(np.float32)
                c_s1 = (c_root * (1.0 - min(1.0, t_s + 0.25)) + c_tip * min(1.0, t_s + 0.25)).astype(np.float32)
                _stamp_impasto_dab(
                    out, h_out, ref_img, tooth_buf,
                    mx_s, my_s,
                    seg_step * 1.50,
                    max(1.8 * s, tuft_wid * w_taper),
                    ang_s,
                    c_s0, c_s1,
                    alpha_scale=alp_base * a_taper,
                    height_scale=0.05 * fig_s * w_taper,
                    b_alpha=b_a, b_height=b_h, b_val=b_v,
                    edge_tol=1.65,
                    tooth_strength=0.20,
                )
                cx_cur, cy_cur = nx_cur, ny_cur

    return out.astype(np.float32), h_out.astype(np.float32)


# ---------------------------------------------------------------------------
# 4c. Round 9: Botanical Petal Veining & Sculpted Impasto Gouache (05-05b)
# ---------------------------------------------------------------------------

def sculpt_macro_white_petal(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 1.0,
    seed: int = 20250501,
    frame_idx: int = 0,
    lead_swirl: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 9: Sculpt rich, tactile botanical gouache brushwork inside the `05-05b` macro white petal.

      1. Isolates the macro white petal against the midnight-blue sky (largest bright low-sat component,
         area >= 0.8% of frame so tiny floating petals/ink drops are untouched) and fits its curved
         organic base-to-tip coordinate frame `(u_p, v_p)`.
      2. Paints translucent gouache thickness gradients (warm pale-ochre/cream base & raised mid-rib,
         cool pearlescent ivory body, cool periwinkle-indigo upper cup, and subtle cool moonlit-indigo
         underside shading along the lower curved edge).
      3. Paints curved, radiating warm-cream / pale-ochre / cool-periwinkle-indigo botanical petal veins
         following the petal's natural organic arc from base to tip, accumulating 3D paint ridges in
         `height_buf` so the downstream relief pass catches physical impasto gouache texture.
      4. Adds soft tooth-modulated dry-brush edge feathering and fine tangential perimeter wisps so the
         petal integrates organically with the midnight ultramarine sky brushwork.
    Strictly palette-safe (zero pure black/white, zero pink/magenta or cyan/teal) and locked on-2s.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    r, g, b = ref_img[..., 0], ref_img[..., 1], ref_img[..., 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / (cmax + 1e-6), 0.0).astype(np.float32)

    # Identify bright low-to-moderate saturation macro petal pixels against dark night sky
    pet_cand = (luma > 0.44) & (sat < 0.36)
    if int(pet_cand.sum()) < max(120, int(0.008 * H * W)):
        return canvas, height_buf

    pet_bridge = (_gauss_f32(pet_cand.astype(np.float32), sigma=max(1.0, 1.5 * s)) > 0.25) | pet_cand
    pet_mask = _largest_component_mask(pet_bridge, ds=2 if H >= 360 else 1) & pet_cand
    pet_area = int(pet_mask.sum())
    if pet_area < max(120, int(0.008 * H * W)):
        return canvas, height_buf

    ys_p, xs_p = np.where(pet_mask)
    y0_p, y1_p = int(ys_p.min()), int(ys_p.max()) + 1
    x0_p, x1_p = int(xs_p.min()), int(xs_p.max()) + 1
    bw_p = max(1, x1_p - x0_p)
    bh_p = max(1, y1_p - y0_p)
    pet_s = float(np.clip(math.hypot(bw_p, bh_p) / 360.0, 0.38, 1.65))

    # Principal axis (base -> tip) via 2D PCA on petal mask pixels
    cx_p = float(xs_p.mean())
    cy_p = float(ys_p.mean())
    dx_m = xs_p.astype(np.float64) - cx_p
    dy_m = ys_p.astype(np.float64) - cy_p
    cxx = float(np.mean(dx_m * dx_m))
    cxy = float(np.mean(dx_m * dy_m))
    cyy = float(np.mean(dy_m * dy_m))
    ang_pca = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    ex, ey = math.cos(ang_pca), math.sin(ang_pca)
    if ex < 0.0:
        ex, ey = -ex, -ey
    # Perpendicular axis pointing downward in image space (+v = lower curved underside edge)
    nx, ny = -ey, ex
    if ny < 0.0:
        nx, ny = -nx, -ny

    s_along_m = dx_m * ex + dy_m * ey
    s_across_m = dx_m * nx + dy_m * ny
    s_min = float(s_along_m.min())
    s_max = float(s_along_m.max())
    L_span = max(s_max - s_min, 12.0)

    # Fit smooth curved organic centerline c_across(u) and local half-width hw(u) across 32 bins
    n_bins = 32
    u_m = np.clip((s_along_m - s_min) / L_span, 0.0, 1.0 - 1e-6)
    bin_idx = np.floor(u_m * n_bins).astype(np.int32)
    c_bins = np.zeros(n_bins, dtype=np.float32)
    hw_bins = np.zeros(n_bins, dtype=np.float32)
    valid_b = np.zeros(n_bins, dtype=bool)
    for bi in range(n_bins):
        mb = (bin_idx == bi)
        if int(mb.sum()) >= 4:
            vals = s_across_m[mb]
            lo_v, hi_v = float(vals.min()), float(vals.max())
            c_bins[bi] = 0.5 * (lo_v + hi_v)
            hw_bins[bi] = max(4.0, 0.5 * (hi_v - lo_v))
            valid_b[bi] = True
    if not np.any(valid_b):
        return canvas, height_buf
    bin_grid = np.arange(n_bins, dtype=np.float32)
    c_bins = np.interp(bin_grid, bin_grid[valid_b], c_bins[valid_b]).astype(np.float32)
    hw_bins = np.interp(bin_grid, bin_grid[valid_b], hw_bins[valid_b]).astype(np.float32)
    # Gentle 3-tap smoothing on centerline & half-width
    k3 = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    for _ in range(2):
        c_bins = np.convolve(np.pad(c_bins, (1, 1), mode="edge"), k3, mode="valid").astype(np.float32)
        hw_bins = np.convolve(np.pad(hw_bins, (1, 1), mode="edge"), k3, mode="valid").astype(np.float32)
    W_mid = max(8.0, float(np.percentile(hw_bins, 75)))

    pad_p = max(10, int(round(16.0 * s * pet_s)))
    py0, py1 = max(0, y0_p - pad_p), min(H, y1_p + pad_p)
    px0, px1 = max(0, x0_p - pad_p), min(W, x1_p + pad_p)

    yy_b, xx_b = np.mgrid[py0:py1, px0:px1].astype(np.float32)
    dx_b = xx_b - float(cx_p)
    dy_b = yy_b - float(cy_p)
    s_along_b = dx_b * float(ex) + dy_b * float(ey)
    s_across_b = dx_b * float(nx) + dy_b * float(ny)
    u_p = np.clip((s_along_b - float(s_min)) / float(L_span), 0.0, 1.0)
    u_bin_f = u_p * float(n_bins - 1)
    c_loc = np.interp(u_bin_f, bin_grid, c_bins).astype(np.float32)
    hw_loc = np.maximum(np.interp(u_bin_f, bin_grid, hw_bins).astype(np.float32), 4.0)
    # v_p in [-1, +1]: -1 = upper concave rim, 0 = organic curved mid-rib, +1 = lower curved underside edge
    v_p = np.clip((s_across_b - c_loc) / hw_loc, -1.35, 1.35)

    sub_pet = pet_mask[py0:py1, px0:px1]
    sub_pet_f = sub_pet.astype(np.float32)
    sub_tooth = tooth_buf[py0:py1, px0:px1]

    out = canvas.copy()
    h_out = height_buf.copy()

    # 0) Round 21: Rich, velvety full-frame swirling Prussian-navy (#0E1C3D-#162A56) & muted slate-indigo
    #    (#264072-#36568E) dry-brush hog-bristle gouache vortex + soft luminous periwinkle-indigo center halo
    #    (#42629C) radiating softly around the floating cupped teardrop petal (strictly on-2s locked!).
    yy_all, xx_all = np.mgrid[0:H, 0:W].astype(np.float32)

    # Round 21: Resculpt stiff horizontal oval silhouette into an organic, gracefully cupped teardrop botanical petal!
    # Tapered delicate stem base on the left (u_p -> 0), swelling gracefully into a cupped arched upper crown &
    # fuller rounded-cupped lower belly (u_p ~ 0.56), tapering smoothly to an organic botanical tip (u_p -> 1.0).
    u_raw_b = (s_along_b - float(s_min)) / float(L_span)
    u_cl = np.clip(u_raw_b, 0.0, 1.0)
    # Gentle organic arch along the petal spine so it reads as gracefully cupped, never a stiff horizontal bar
    spine_arch = -0.16 * W_mid * (np.maximum(np.sin(math.pi * u_cl), 0.0) ** 1.15)
    # Teardrop half-width envelope: slender tapered base -> full cupped upper-middle belly -> graceful rounded tip
    td_top_w = W_mid * (1.16 * (u_cl ** 0.62) * ((1.0 - u_cl) ** 0.40) * 1.92 + 0.06 * np.sin(math.pi * u_cl))
    td_bot_w = W_mid * (1.28 * (u_cl ** 0.72) * ((1.0 - u_cl) ** 0.36) * 1.98 + 0.08 * np.sin(math.pi * u_cl))
    # Subtle organic rim wave along the cupped upper and lower margins
    rim_wob = 0.045 * W_mid * np.sin(u_cl * 7.8 + 0.65) + 0.025 * W_mid * np.cos(u_cl * 13.5 - 0.4)
    y_rel_td = (s_across_b - c_loc) - spine_arch
    v_td = np.where(
        y_rel_td < 0.0,
        y_rel_td / np.maximum(td_top_w + rim_wob, 2.5),
        y_rel_td / np.maximum(td_bot_w - rim_wob * 0.6, 2.5),
    ).astype(np.float32)
    in_u_span = (u_raw_b >= -0.015) & (u_raw_b <= 1.025)
    # Soft anti-aliased cupped teardrop mask (~2px smooth botanical edge)
    edge_px_td = max(0.032, 2.0 / max(W_mid, 12.0))
    sdf_td = np.maximum(np.abs(v_td) - 1.0, np.maximum(-u_raw_b - 0.01, u_raw_b - 1.02) * 3.8)
    td_alpha_sub = np.clip((0.0 - sdf_td) / edge_px_td + 0.5, 0.0, 1.0)
    td_alpha_sub = (td_alpha_sub * td_alpha_sub * (3.0 - 2.0 * td_alpha_sub)).astype(np.float32)
    td_alpha_sub = np.where(in_u_span, td_alpha_sub, 0.0).astype(np.float32)
    td_mask_sub = td_alpha_sub > 0.35

    # Full-frame teardrop mask (used for vortex backdrop painting so old stiff oval corners cleanly become navy sky!)
    td_mask_full = np.zeros((H, W), dtype=bool)
    td_mask_full[py0:py1, px0:px1] = td_mask_sub
    td_alpha_full = np.zeros((H, W), dtype=np.float32)
    td_alpha_full[py0:py1, px0:px1] = td_alpha_sub

    # Recompute v_p inside the organic cupped teardrop frame so crown, underside cup & veins follow the teardrop!
    v_p = np.clip(v_td, -1.35, 1.35)
    sub_pet = td_mask_sub
    sub_pet_f = td_alpha_sub

    # Paint full-frame velvety Prussian-navy vortex across the ENTIRE background (including old stiff oval slivers!)
    bg_weight = np.clip(1.0 - td_alpha_full * 0.96, 0.0, 1.0).astype(np.float32)

    # Dissolve fine Pass 1-2 diagonal hatching & dampen fine diagonal relief in the nocturnal background
    bg_smooth = _gauss_f32(ref_img, sigma=max(3.0, 4.8 * s))
    dissolve_w = (0.90 * strength * bg_weight)[..., None]
    out = out * (1.0 - dissolve_w) + bg_smooth * dissolve_w
    h_out = h_out * (1.0 - 0.90 * strength * bg_weight)

    # Soft luminous periwinkle-indigo center halo (#42629C) radiating softly around floating petal -> deep Prussian corners
    # Round 10 + Round 11 + Round 21 (Cut 4): Gentle hypnotic on-2s macro breathing + poetic final-2f circular vortex swirl
    hold_step_bg = int(frame_idx) // 2
    breath_phase = math.sin(float(hold_step_bg) * 0.78)
    ls = float(np.clip(lead_swirl, 0.0, 1.0))
    rx_n = (xx_all - float(cx_p)) / max(0.45 * float(W), 1.0)
    ry_n = (yy_all - float(cy_p)) / max(0.54 * float(H), 1.0)
    rad_n = np.sqrt(rx_n * rx_n + ry_n * ry_n + 1e-6).astype(np.float32)
    halo_rad = 0.78 * (1.0 + 0.075 * breath_phase + 0.24 * ls)
    halo_w = np.exp(-((rad_n / halo_rad) ** 2)).astype(np.float32)
    corner_w = np.clip((rad_n - 0.56) / 0.82, 0.0, 1.0).astype(np.float32)

    c_pruss_velvet = np.array([0.055, 0.110, 0.239], dtype=np.float32)  # #0E1C3D deep velvety Prussian-navy
    c_pruss_deep   = np.array([0.068, 0.132, 0.282], dtype=np.float32)  # deep Prussian-navy corners
    c_pruss_mid    = np.array([0.086, 0.165, 0.337], dtype=np.float32)  # #162A56 rich Prussian-indigo mid-field
    c_slate_indigo = np.array([0.149, 0.251, 0.447], dtype=np.float32)  # #264072 sweeping muted slate-indigo
    c_slate_lit    = np.array([0.212, 0.337, 0.557], dtype=np.float32)  # #36568E dry-brush slate-indigo streak
    c_slate_halo   = np.array([0.259, 0.384, 0.612], dtype=np.float32)  # #42629C soft luminous periwinkle-indigo center halo
    c_arc_lit      = np.array([0.248, 0.372, 0.602], dtype=np.float32)  # dry-brush bristle arc highlight

    bg_grad = (
        c_pruss_mid[None, None, :] * (1.0 - 0.62 * corner_w[..., None])
        + c_pruss_velvet[None, None, :] * (0.62 * corner_w[..., None])
    )
    halo_gain = float(0.68 + 0.065 * breath_phase + 0.26 * ls)
    bg_grad = bg_grad * (1.0 - halo_gain * halo_w[..., None]) + c_slate_halo[None, None, :] * (halo_gain * halo_w[..., None])
    w_bg_grad = (0.90 * strength * bg_weight)[..., None]
    out = out * (1.0 - w_bg_grad) + bg_grad * w_bg_grad

    # Round 22: Continuous, velvety multi-bristle analytical spiral ribbon sweeps covering the ENTIRE
    # nocturnal backdrop (zero discrete stamped-circle dots under the petal, softened interlocking
    # Prussian-navy #0E1C3D-#162A56 & muted slate-indigo #203766-#2E4C82 dry-brush gouache contrast,
    # feathered tapered ends, soft luminous #42629C center halo — strictly on-2s locked, zero neon/cyan!).
    rng_bg = np.random.default_rng((int(seed) + 30552) & 0xFFFFFFFF)
    bg_arc_canvas = out.copy()
    bg_arc_h = h_out.copy()

    # Gentle, hypnotic on-2s rotational drift + subtle macro breathing push + Cut 4 poetic vortex swirl acceleration
    local_drift_step = float(hold_step_bg % 12)
    vortex_drift_rad = 0.115 * local_drift_step + 0.92 * ls
    macro_push_scale = 1.0 + 0.020 * min(5.0, local_drift_step) + 0.012 * breath_phase + 0.105 * ls

    # Softened interlocking velvety palette (avoids stark bullseye banding while preserving rich DR)
    c_slate_velv   = np.array([0.125, 0.216, 0.400], dtype=np.float32)  # #203766 velvety slate-indigo
    c_slate_soft   = np.array([0.180, 0.298, 0.510], dtype=np.float32)  # #2E4C82 soft slate-indigo sweep
    c_pruss_inter  = np.array([0.072, 0.142, 0.302], dtype=np.float32)  # rich Prussian mid-dark

    # Precompute elliptical polar coordinates centered on the floating petal for continuous ribbon rasterization
    dx_v = (xx_all - float(cx_p)) / 1.07
    dy_v = (yy_all - float(cy_p)) / 0.94
    rad_v = np.sqrt(dx_v * dx_v + dy_v * dy_v + 1e-6).astype(np.float32)
    ang_v = np.arctan2(dy_v, dx_v).astype(np.float32)

    # 9 organically jittered interlocking spiral layers covering center halo all the way to outer frame corners!
    max_rad_px = math.hypot(max(cx_p, W - cx_p), max(cy_p, H - cy_p))
    ring_fracs = (0.16, 0.25, 0.35, 0.46, 0.58, 0.71, 0.85, 1.00, 1.15)
    flat_ids_bg = (0, 3, 4, 7)
    for r_i, rf in enumerate(ring_fracs):
        r_ring = max(0.12 * H, rf * max_rad_px * macro_push_scale)
        n_sweeps = 6 + r_i
        layer_rot = vortex_drift_rad * (1.08 - 0.05 * r_i) + r_i * 0.61
        for ai in range(n_sweeps):
            th_start = layer_rot + (2.0 * math.pi * (ai + float(rng_bg.uniform(-0.42, 0.42)))) / float(n_sweeps)
            arc_span = math.radians(float(rng_bg.uniform(46.0, 96.0)))
            r_base = r_ring * float(rng_bg.uniform(0.80, 1.20))
            spiral_dr = float(rng_bg.uniform(-0.18, 0.18)) * r_base
            half_w = float(rng_bg.uniform(14.0, 32.0)) * s
            is_inner_halo = (rf <= 0.48)
            tone_pick = (ai + r_i * 2) % 5
            if is_inner_halo and tone_pick in (0, 1):
                c0_a = c_slate_halo if (tone_pick == 0) else c_slate_soft
                c1_a = c_slate_velv
            elif tone_pick == 2:
                c0_a = c_pruss_velvet
                c1_a = c_slate_velv
            elif tone_pick == 3:
                c0_a = c_slate_soft if (rf < 0.80) else c_slate_velv
                c1_a = c_pruss_mid
            elif tone_pick == 4:
                c0_a = c_pruss_inter
                c1_a = c_pruss_velvet
            else:
                c0_a = c_pruss_mid
                c1_a = c_slate_soft if (rf < 0.76) else c_slate_velv

            # Tight bounding box for this continuous curved ribbon
            r_min_b = max(0.0, r_base - 0.55 * abs(spiral_dr) - half_w * 2.2)
            r_max_b = r_base + 0.55 * abs(spiral_dr) + half_w * 2.2
            bx0 = max(0, int(math.floor(float(cx_p) - r_max_b * 1.07)) - 2)
            bx1 = min(W, int(math.ceil(float(cx_p) + r_max_b * 1.07)) + 2)
            by0 = max(0, int(math.floor(float(cy_p) - r_max_b * 0.94)) - 2)
            by1 = min(H, int(math.ceil(float(cy_p) + r_max_b * 0.94)) + 2)
            if bx1 <= bx0 or by1 <= by0:
                continue

            r_sub = rad_v[by0:by1, bx0:bx1]
            a_sub = ang_v[by0:by1, bx0:bx1]
            # Wrap angular offset cleanly into [0, 2*pi) relative to th_start
            d_ang = np.mod(a_sub - float(th_start), 2.0 * math.pi)
            in_arc = (d_ang <= float(arc_span)) & (r_sub >= r_min_b) & (r_sub <= r_max_b)
            if not np.any(in_arc):
                continue

            t_arc = np.clip(d_ang / max(float(arc_span), 1e-4), 0.0, 1.0)
            r_curve = float(r_base) + float(spiral_dr) * (t_arc - 0.5)
            # Smooth feathered tapered ribbon width (wide velvety belly, soft tapered ends)
            taper_end = np.maximum(np.sin(math.pi * t_arc), 0.0) ** 0.85
            w_loc = np.maximum(3.5 * s, float(half_w) * (0.36 + 0.64 * taper_end))
            d_perp = (r_sub - r_curve) / w_loc
            w_cross = np.exp(-2.15 * (d_perp * d_perp))

            # Continuous multi-bristle hog-hair striations along the spiral ribbon (zero beaded dots!)
            br_phase = float(ai * 1.73 + r_i * 2.41)
            bristle_stri = (
                0.76
                + 0.14 * np.sin(d_perp * 9.5 + br_phase + 0.35 * np.sin(t_arc * 4.5 + br_phase))
                + 0.10 * np.cos(d_perp * 17.0 - br_phase * 0.7 + 0.25 * t_arc * 6.0)
            )
            tooth_sub = tooth_buf[by0:by1, bx0:bx1]
            tooth_v = np.clip(0.84 + 0.28 * (tooth_sub - 0.5), 0.66, 1.05)

            base_alpha = float(rng_bg.uniform(0.28, 0.50)) * strength
            rib_a = np.where(
                in_arc,
                np.clip(base_alpha * taper_end * w_cross * bristle_stri * tooth_v, 0.0, 0.68),
                0.0,
            ).astype(np.float32)

            # Exclude petal core cleanly
            rib_a = np.where(td_mask_full[by0:by1, bx0:bx1], 0.0, rib_a)
            if float(rib_a.max()) < 0.01:
                continue

            # Subtle cross-ribbon tonal gradation + along-arc pigment sweep
            c_mix = np.clip(t_arc * 0.72 + 0.28 * np.clip(0.5 + 0.5 * d_perp, 0.0, 1.0), 0.0, 1.0)[..., None]
            rib_col = (c0_a[None, None, :] * (1.0 - c_mix) + c1_a[None, None, :] * c_mix).astype(np.float32)
            patch_bg = bg_arc_canvas[by0:by1, bx0:bx1]
            patch_bg[:] = patch_bg * (1.0 - rib_a[..., None]) + rib_col * rib_a[..., None]
            bg_arc_h[by0:by1, bx0:bx1] = bg_arc_h[by0:by1, bx0:bx1] + rib_a * (0.34 * strength)

    out = out * (1.0 - bg_weight[..., None]) + bg_arc_canvas * bg_weight[..., None]
    h_out = h_out * (1.0 - bg_weight) + bg_arc_h * bg_weight

    # Palette-safe botanical gouache pigments (zero pure white/black, zero pink/magenta or cyan/teal!)
    # Round 21: Warm cream-ivory sunlit crown (#FAF5E8-#FFFDF6 clamped <= 0.960) + rich sculpted
    # cool periwinkle-lavender cupped underside shadow (#8F9EC4-#6C7CA8)!
    p_cream_hi   = np.array([0.960, 0.952, 0.916], dtype=np.float32)  # #FFFDF6 luminous cream-ivory crown highlight
    p_cream_lit  = np.array([0.954, 0.936, 0.878], dtype=np.float32)  # #FAF5E8 warm cream-ivory sunlit crown
    p_ochre_vein = np.array([0.876, 0.812, 0.652], dtype=np.float32)  # warm pale-ochre botanical base & primary rib
    p_mid_ivory  = np.array([0.848, 0.862, 0.906], dtype=np.float32)  # cool pearlescent ivory halftone
    p_periwinkle = np.array([0.561, 0.620, 0.769], dtype=np.float32)  # #8F9EC4 sculpted cool periwinkle-lavender cup
    p_moon_under = np.array([0.424, 0.486, 0.659], dtype=np.float32)  # #6C7CA8 deep cupped periwinkle-lavender underside

    # 1) Sculpted organic cupped teardrop botanical petal modeling:
    #    - Warm cream-ivory sunlit crown across upper-middle convex arch (v_p in [-0.72, +0.12])
    #    - Warm pale-ochre botanical throat at tapered stem base (u_p < 0.28)
    #    - Rich sculpted cool periwinkle-lavender cupped underside shadow wrapping the lower belly (v_p > 0.22)
    #      and a soft concave inner cup shadow along the upper rim fold (v_p < -0.58)
    base_warm = np.clip(1.0 - u_p / 0.28, 0.0, 1.0) ** 1.55
    crown_arch = np.exp(-(((v_p + 0.22) / 0.46) ** 2)) * (0.42 + 0.58 * np.maximum(np.sin(math.pi * np.clip(u_p, 0.0, 1.0)), 0.0) ** 0.68)
    crown_crest = np.exp(-(((v_p + 0.32) / 0.26) ** 2)) * np.maximum(np.sin(math.pi * np.clip(u_p, 0.0, 1.0)), 0.0) ** 0.85
    upper_rim = np.clip((-v_p - 0.56) / 0.44, 0.0, 1.0) ** 1.30
    lower_under = np.clip((v_p - 0.16) / 0.58, 0.0, 1.0) ** 1.18 * (0.72 + 0.28 * u_p)
    deep_cup_under = np.clip((v_p - 0.46) / 0.48, 0.0, 1.0) ** 1.25 * (0.78 + 0.22 * u_p)
    tip_trans = np.clip((u_p - 0.78) / 0.22, 0.0, 1.0) * 0.18

    pet_col = (
        p_mid_ivory[None, None, :] * (1.0 - 0.78 * crown_arch[..., None])
        + p_cream_lit[None, None, :] * (0.78 * crown_arch[..., None])
    )
    pet_col = pet_col * (1.0 - (0.58 * crown_crest)[..., None]) + p_cream_hi[None, None, :] * (0.58 * crown_crest[..., None])
    pet_col = pet_col * (1.0 - (0.34 * base_warm)[..., None]) + p_ochre_vein[None, None, :] * (0.34 * base_warm[..., None])
    pet_col = pet_col * (1.0 - (0.38 * upper_rim)[..., None]) + p_periwinkle[None, None, :] * (0.38 * upper_rim[..., None])
    pet_col = pet_col * (1.0 - (0.64 * lower_under)[..., None]) + p_periwinkle[None, None, :] * (0.64 * lower_under[..., None])
    pet_col = pet_col * (1.0 - (0.72 * deep_cup_under)[..., None]) + p_moon_under[None, None, :] * (0.72 * deep_cup_under[..., None])
    pet_col = pet_col * (1.0 - tip_trans[..., None]) + p_periwinkle[None, None, :] * (0.45 * tip_trans[..., None]) + p_mid_ivory[None, None, :] * (0.55 * tip_trans[..., None])

    # 2) Delicate curving organic botanical vein ridges following the cupped teardrop contour (ZERO flat parallel stripes!)
    tooth_mod = np.clip(0.76 + 0.34 * sub_tooth, 0.40, 1.18)
    vein_env = np.clip(u_p / 0.08, 0.0, 1.0) * np.clip((1.0 - u_p) / 0.08, 0.0, 1.0)
    arch_u = np.sin(math.pi * np.clip(u_p, 0.0, 1.0))
    # Fanning curved veins emerging from tapered base (u=0, v=0) and curving gracefully along the cupped contour
    rib_0 = np.exp(-(((v_p - (-0.06 - 0.14 * arch_u)) / 0.10) ** 2))                                    # arched central mid-rib
    rib_u1 = np.exp(-(((v_p - (-0.08 - 0.46 * (u_p ** 0.68) * (1.0 - 0.22 * u_p))) / 0.085) ** 2))     # upper cupped rib
    rib_l1 = np.exp(-(((v_p - ( 0.04 + 0.36 * (u_p ** 0.72) * (1.0 - 0.18 * u_p))) / 0.09) ** 2))      # lower-mid cupped rib
    rib_l2 = np.exp(-(((v_p - ( 0.12 + 0.58 * (u_p ** 0.78) * (1.0 - 0.12 * u_p))) / 0.10) ** 2))      # lower shadow-cup rib
    vein_primary = np.clip(np.maximum(rib_0, 0.80 * np.maximum(rib_u1, rib_l1)), 0.0, 1.0)
    vein_cool = np.clip(np.maximum(rib_l2, 0.58 * rib_u1 * upper_rim), 0.0, 1.0)

    warm_vein_w = np.clip(vein_primary * vein_env * tooth_mod * (0.34 * (1.0 - 0.48 * lower_under)), 0.0, 0.36)
    cool_vein_w = np.clip(vein_cool * vein_env * tooth_mod * 0.34, 0.0, 0.36)
    vein_warm_col = p_ochre_vein[None, None, :] * (0.40 - 0.16 * u_p[..., None]) + p_cream_hi[None, None, :] * (0.60 + 0.16 * u_p[..., None])
    pet_col = pet_col * (1.0 - warm_vein_w[..., None]) + vein_warm_col * warm_vein_w[..., None]
    pet_col = pet_col * (1.0 - cool_vein_w[..., None]) + p_moon_under[None, None, :] * cool_vein_w[..., None]

    # Blend sculpted cupped teardrop botanical base cleanly using full-opacity anti-aliased td_alpha_sub!
    breath_lum = 1.0 + 0.025 * breath_phase + 0.045 * ls
    pet_col = np.clip(pet_col * breath_lum, 0.032, 0.960).astype(np.float32)
    sub_canvas = out[py0:py1, px0:px1].copy()
    sub_h = h_out[py0:py1, px0:px1].copy()
    blend_td = (td_alpha_sub * np.clip(0.96 * strength, 0.0, 0.98))[..., None]
    sub_canvas = sub_canvas * (1.0 - blend_td) + pet_col * blend_td
    ridge_add = (0.42 * vein_primary + 0.26 * crown_arch + 0.16 * base_warm) * vein_env * tooth_mod * strength * td_alpha_sub
    sub_h = sub_h * (1.0 - 0.72 * td_alpha_sub) + ridge_add * 0.95

    # 3) Curved, sweeping hog-bristle gouache body & rib strokes following the cupped teardrop contour
    def _petal_uv_to_local(u_loc: float, v_loc: float) -> Tuple[float, float]:
        u_c = float(np.clip(u_loc, 0.0, 1.0))
        bf = u_c * float(n_bins - 1)
        c_l = float(np.interp(bf, bin_grid, c_bins))
        sa_l = float(s_min) + u_c * float(L_span)
        arch_l = -0.16 * W_mid * (math.sin(math.pi * u_c) ** 1.15)
        hw_l = W_mid * (1.22 * (u_c ** 0.66) * ((1.0 - u_c) ** 0.38) * 1.94 + 0.07 * math.sin(math.pi * u_c))
        sc_l = c_l + arch_l + v_loc * max(hw_l, 3.0)
        wx = float(cx_p) + sa_l * float(ex) + sc_l * float(nx)
        wy = float(cy_p) + sa_l * float(ey) + sc_l * float(ny)
        return wx - float(px0), wy - float(py0)

    vein_specs = [
        # (v_base, v_tip, arch_bow, u_start, u_end, wid_frac, c0, c1, alpha, h_mul, bid)
        # Broad sculpted cream-ivory crown & rich periwinkle-lavender cupped underside sweeps
        (-0.14, -0.18, -0.22, 0.06, 0.94, 0.30, p_cream_hi,   p_cream_lit,  0.66, 1.08, 0),
        (-0.24, -0.52, -0.20, 0.08, 0.88, 0.24, p_cream_lit,  p_periwinkle, 0.54, 0.92, 3),
        ( 0.34,  0.68,  0.18, 0.10, 0.92, 0.28, p_moon_under, p_periwinkle, 0.72, 0.90, 4),
        # 4 graceful curved botanical rib/vein ridges fanning organically from tapered base to tip
        (-0.04, -0.02, -0.16, 0.04, 0.92, 0.09, p_ochre_vein, p_cream_hi,   0.64, 1.24, 3),  # arched central mid-rib
        (-0.06, -0.44, -0.20, 0.06, 0.86, 0.07, p_ochre_vein, p_cream_lit,  0.52, 1.06, 7),  # upper cupped rib
        ( 0.06,  0.34,  0.14, 0.06, 0.90, 0.08, p_ochre_vein, p_cream_lit,  0.54, 1.12, 0),  # lower-mid cupped rib
        ( 0.16,  0.62,  0.18, 0.10, 0.86, 0.09, p_periwinkle, p_moon_under, 0.62, 0.96, 4),  # lower shadow-cup rib
        (-0.02,  0.08, -0.08, 0.03, 0.34, 0.16, p_ochre_vein, p_cream_lit,  0.58, 1.10, 7),  # warm ochre tapered throat
    ]

    sub_ref = ref_img[py0:py1, px0:px1]
    vein_paint = sub_canvas.copy()
    vein_h = sub_h.copy()
    n_segs = 6
    for v_b, v_t, arch_bow, u_s, u_e, wf, c0_v, c1_v, alp_v, hm_v, bid_v in vein_specs:
        b_a, b_h, b_v = brushes[bid_v % len(brushes)]
        for si in range(n_segs):
            t0 = float(si) / float(n_segs)
            t1 = float(si + 1) / float(n_segs)
            tm_s = 0.5 * (t0 + t1)
            ua = u_s + (u_e - u_s) * t0
            ub = u_s + (u_e - u_s) * t1
            va = v_b + (v_t - v_b) * (t0 ** 0.76) + arch_bow * math.sin(math.pi * t0)
            vb = v_b + (v_t - v_b) * (t1 ** 0.76) + arch_bow * math.sin(math.pi * t1)
            x_a, y_a = _petal_uv_to_local(ua, va)
            x_b, y_b = _petal_uv_to_local(ub, vb)
            seg_len = max(6.0, math.hypot(x_b - x_a, y_b - y_a) * 1.28)
            seg_ang = math.atan2(y_b - y_a, x_b - x_a)
            taper_w = 1.05 - 0.35 * tm_s
            seg_wid = max(2.6, wf * W_mid * taper_w)
            cs0 = c0_v * (1.0 - t0) + c1_v * t0
            cs1 = c0_v * (1.0 - t1) + c1_v * t1
            _stamp_impasto_dab(
                vein_paint, vein_h, sub_ref, sub_tooth,
                0.5 * (x_a + x_b), 0.5 * (y_a + y_b),
                seg_len, seg_wid, seg_ang,
                cs0, cs1,
                alpha_scale=alp_v * strength,
                height_scale=hm_v * 0.94 * pet_s,
                b_alpha=b_a, b_height=b_h, b_val=b_v,
                edge_tol=0.92,
                tooth_strength=0.34,
            )

    sub_canvas = sub_canvas * (1.0 - td_alpha_sub[..., None]) + vein_paint * td_alpha_sub[..., None]
    sub_h = sub_h * (1.0 - td_alpha_sub) + vein_h * td_alpha_sub
    out[py0:py1, px0:px1] = sub_canvas
    h_out[py0:py1, px0:px1] = sub_h
    pet_mask = td_mask_full

    # 4) Soft tooth-modulated dry-brush edge feathering & contour-aligned perimeter wisps
    #    (integrates the petal silhouette organically with the midnight ultramarine sky brushwork
    #     with ZERO protruding teeth!)
    soft_p = _gauss_f32(sub_pet_f, sigma=max(0.95, 1.55 * s))
    edge_band = np.clip(4.0 * soft_p * (1.0 - soft_p), 0.0, 1.0)
    edge_tooth = np.clip(0.66 + 0.44 * sub_tooth, 0.28, 1.18)
    edge_w = np.clip(edge_band * edge_tooth * (0.76 * strength), 0.0, 0.80)
    if np.any(edge_w > 0.02):
        sub_out = out[py0:py1, px0:px1]
        sub_blur = _gauss_f32(sub_out, sigma=max(1.05, 1.75 * s))
        out[py0:py1, px0:px1] = sub_out * (1.0 - edge_w[..., None]) + sub_blur * edge_w[..., None]

    # Smooth contour-tangent wisps hugging slightly INSIDE the petal rim (strictly deterministic & on-2s locked)
    gx_s, gy_s = _sobel_xy(soft_p)
    er_p = pet_mask.copy()
    er_p[1:, :] &= pet_mask[:-1, :]
    er_p[:-1, :] &= pet_mask[1:, :]
    er_p[:, 1:] &= pet_mask[:, :-1]
    er_p[:, :-1] &= pet_mask[:, 1:]
    bdy_p = pet_mask & (~er_p)
    by_p, bx_p = np.where(bdy_p)
    if len(by_p) >= 16:
        ang_bp = np.arctan2(by_p.astype(np.float32) - float(cy_p), bx_p.astype(np.float32) - float(cx_p))
        ord_bp = np.argsort(ang_bp)
        by_p, bx_p = by_p[ord_bp], bx_p[ord_bp]

        n_wisps = min(32, max(18, int(round(26 * pet_s))))
        w_idx = np.linspace(0, len(by_p) - 1, n_wisps, dtype=np.int32)
        rng_p = np.random.default_rng((int(seed) + 90552) & 0xFFFFFFFF)
        hold_step = int(frame_idx) // 2
        t_w = float(hold_step) / 12.0

        for wi, bi_p in enumerate(w_idx):
            px_w = float(bx_p[bi_p])
            py_w = float(by_p[bi_p])
            lx_i = int(np.clip(round(px_w - px0), 0, gx_s.shape[1] - 1))
            ly_i = int(np.clip(round(py_w - py0), 0, gx_s.shape[0] - 1))
            # True inward normal from smoothed mask gradient -> exact silhouette tangent!
            nx_in = float(gx_s[ly_i, lx_i])
            ny_in = float(gy_s[ly_i, lx_i])
            nlen = max(math.hypot(nx_in, ny_in), 1e-4)
            nx_in /= nlen
            ny_in /= nlen
            tx_p, ty_p = -ny_in, nx_in
            if tx_p * float(ex) + ty_p * float(ey) < 0.0:
                tx_p, ty_p = -tx_p, -ty_p
            wisp_ang = math.atan2(ty_p, tx_p) + 0.03 * math.sin(t_w * 0.9 + wi * 0.5)

            # Lower edge wisps carry moonlit-indigo underside translucency; upper edge wisps carry cool periwinkle/ivory
            is_lower = (ny_in < -0.15)
            c0_w = p_moon_under if is_lower else p_periwinkle
            c1_w = p_periwinkle if is_lower else p_mid_ivory
            w_len = float(rng_p.uniform(9.0, 15.0)) * s * pet_s
            w_wid = float(rng_p.uniform(1.6, 2.7)) * s * pet_s

            b_a, b_h, b_v = brushes[(wi + 2) % len(brushes)]
            _stamp_impasto_dab(
                out, h_out, ref_img, tooth_buf,
                px_w + nx_in * (1.25 * s),
                py_w + ny_in * (1.25 * s),
                w_len, w_wid, wisp_ang,
                c0_w, c1_w,
                alpha_scale=float(rng_p.uniform(0.20, 0.34)) * strength,
                height_scale=0.48 * pet_s,
                b_alpha=b_a, b_height=b_h, b_val=b_v,
                edge_tol=1.45,
                tooth_strength=0.45,
            )

    # 5) Round 11 (Cut 4: 05-05b -> 05-06a): Gentle poetic final-2f spiraling luminous slate-cobalt vortex
    #    glaze wisps + subtle scattered luminous petal-glints (organic & asymmetric, zero dotted ring!)
    if ls > 1e-4:
        rng_gl = np.random.default_rng((int(seed) + 11055) & 0xFFFFFFFF)
        # 5a) Soft, painterly asymmetric spiraling luminous indigo-periwinkle veil arcs gathering momentum
        c_swirl_lit = np.array([0.268, 0.382, 0.695], dtype=np.float32)
        c_swirl_mid = np.array([0.195, 0.295, 0.575], dtype=np.float32)
        swirl_canvas = out.copy()
        swirl_h = h_out.copy()
        for wi in range(6):
            th0_w = float(rng_gl.uniform(0.0, 2.0 * math.pi)) + 0.62 * ls
            r_w = float(rng_gl.uniform(0.24, 0.64)) * float(H) * (1.0 + 0.12 * ls)
            arc_w = math.radians(float(rng_gl.uniform(34.0, 58.0)))
            b_a, b_h, b_v = brushes[flat_ids_bg[wi % len(flat_ids_bg)]]
            for sj in range(6):
                t_s = (float(sj) + 0.5) / 6.0
                tap_s = math.sin(math.pi * t_s) ** 0.85
                th_sj = th0_w + arc_w * t_s
                r_sj = r_w * (1.0 + 0.08 * (t_s - 0.5))
                wx_s = float(cx_p) + r_sj * math.cos(th_sj) * 1.15
                wy_s = float(cy_p) + r_sj * math.sin(th_sj) * 0.92
                if wx_s < -24.0 * s or wx_s > W + 24.0 * s or wy_s < -24.0 * s or wy_s > H + 24.0 * s:
                    continue
                if pet_mask[int(np.clip(round(wy_s), 0, H - 1)), int(np.clip(round(wx_s), 0, W - 1))]:
                    continue
                _stamp_impasto_dab(
                    swirl_canvas, swirl_h, ref_img, tooth_buf,
                    wx_s, wy_s,
                    float(rng_gl.uniform(38.0, 62.0)) * s * (0.8 + 0.3 * tap_s),
                    float(rng_gl.uniform(14.0, 24.0)) * s * (0.5 + 0.5 * tap_s),
                    th_sj + 0.5 * math.pi,
                    c_swirl_lit, c_swirl_mid,
                    alpha_scale=0.32 * ls * tap_s * strength,
                    height_scale=0.14 * ls * strength,
                    b_alpha=b_a, b_height=b_h, b_val=b_v,
                    edge_tol=0.85, tooth_strength=0.68,
                )
        out = out * (1.0 - bg_weight[..., None]) + swirl_canvas * bg_weight[..., None]

        # 5b) 5 subtle asymmetric drifting luminous petal-glints scattered organically across the frame
        c_glint_blue = np.array([0.465, 0.605, 0.905], dtype=np.float32)
        c_glint_cream = np.array([0.920, 0.905, 0.840], dtype=np.float32)
        glint_coords = [
            (0.16, 0.28, 4.6),
            (0.79, 0.22, 5.2),
            (0.24, 0.78, 4.2),
            (0.84, 0.72, 4.8),
            (0.66, 0.84, 3.8),
        ]
        for gi, (ug, vg, rg) in enumerate(glint_coords):
            gx_p = ug * float(W) + (10.0 * ls * s)
            gy_p = vg * float(H) - (14.0 * ls * s)
            if pet_mask[int(np.clip(round(gy_p), 0, H - 1)), int(np.clip(round(gx_p), 0, W - 1))]:
                continue
            rm_g = rg * s
            rbox_g = int(math.ceil(rm_g * 2.5)) + 2
            gy0 = max(0, int(round(gy_p)) - rbox_g)
            gy1 = min(H, int(round(gy_p)) + rbox_g + 1)
            gx0 = max(0, int(round(gx_p)) - rbox_g)
            gx1 = min(W, int(round(gx_p)) + rbox_g + 1)
            if gy1 <= gy0 or gx1 <= gx0:
                continue
            yy_g, xx_g = np.mgrid[gy0:gy1, gx0:gx1].astype(np.float32)
            d_g = np.sqrt(((xx_g - gx_p) / max(rm_g * 1.25, 1.0)) ** 2 + ((yy_g - gy_p) / max(rm_g * 0.95, 1.0)) ** 2)
            glow_g = np.exp(-((d_g / 1.65) ** 2)) * (0.28 * ls * strength)
            core_g = np.clip((1.0 - d_g) / 0.55, 0.0, 1.0) * (0.42 * ls * strength)
            c_core_pick = c_glint_cream if (gi % 2 == 0) else np.array([0.725, 0.805, 0.935], dtype=np.float32)
            patch_g = out[gy0:gy1, gx0:gx1]
            patch_g[:] = patch_g * (1.0 - glow_g[..., None]) + c_glint_blue[None, None, :] * glow_g[..., None]
            patch_g[:] = patch_g * (1.0 - core_g[..., None]) + c_core_pick[None, None, :] * core_g[..., None]

    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out.astype(np.float32)


def sculpt_rolling_cloud_sea(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 0.90,
    seed: int = 20250501,
    frame_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 10: Volumetric rolling cloud-sea impasto sculpting for `05-02`.

    Adds tactile wind-swept hog-bristle / palette-knife impasto ridges across cumulus cloud
    masses, crisp golden-cream sunlit rim catchlights along sun-facing cloud crowns, and
    cool slate-periwinkle volumetric underbelly brushwork along shadowed cloud edges.
    Strictly deterministic & locked on-2s (`frame_idx // 2`), zero flicker/boil, zero forbidden colors.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    out = canvas.copy()
    h_out = height_buf.copy()

    r_ch = ref_img[..., 0]
    g_ch = ref_img[..., 1]
    b_ch = ref_img[..., 2]
    luma = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).astype(np.float32)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

    # Identify cumulus cloud regions (lit cream crowns + cool periwinkle cloud bellies, excluding green grass)
    is_not_grass = (b_ch > g_ch * 0.84) | (luma > 0.78)
    cloud_lit = (luma > 0.74) & (sat < 0.28) & is_not_grass
    cloud_shd = (luma > 0.42) & (luma <= 0.76) & (b_ch > r_ch + 0.06) & (sat > 0.14) & (sat < 0.48) & is_not_grass
    cloud_any = cloud_lit | cloud_shd
    if int(cloud_lit.sum()) < max(120, int(0.004 * H * W)):
        return canvas, height_buf

    # Smooth cloud mask & gradient to detect sun-facing rim edges vs anti-sun shadow edges
    lit_f = _gauss_f32(cloud_lit.astype(np.float32), sigma=max(1.2, 2.2 * s))
    gx, gy = _sobel_xy(lit_f)
    grad_c = np.sqrt(gx * gx + gy * gy + 1e-8)

    # Circular swirl tangent field around rolling sky center (0.47*W, 0.45*H)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx_sky, cy_sky = 0.47 * float(W), 0.45 * float(H)
    swirl_ang = np.arctan2(yy - cy_sky, xx - cx_sky) + 0.5 * math.pi

    # On-2s deterministic seed (bit-exact across held on-2s frames!)
    hold_step = int(frame_idx) // 2
    rng = np.random.default_rng((int(seed) + 10052 + hold_step * 977) & 0xFFFFFFFF)

    c_rim = np.array([0.960, 0.946, 0.892], dtype=np.float32)       # #FAF5E8 blazing warm-cream sunlit crown
    c_crown = np.array([0.948, 0.928, 0.856], dtype=np.float32)
    c_warm_mid = np.array([0.916, 0.876, 0.752], dtype=np.float32)
    c_half = np.array([0.742, 0.788, 0.878], dtype=np.float32)
    c_peri = np.array([0.541, 0.620, 0.784], dtype=np.float32)      # #8A9EC8 cool periwinkle underside slab
    c_indigo = np.array([0.395, 0.472, 0.678], dtype=np.float32)    # deep sculptural periwinkle-slate shadow

    # 1) Round 14 + Round 21: Bold full-opacity warm-cream gouache crowns & crisp periwinkle-slate undersides
    #    contained strictly inside the rounded-blocky cloud contour (zero comb-tooth edge spikes!)
    cloud_any_soft = np.clip(_gauss_f32(cloud_any.astype(np.float32), sigma=max(0.9, 1.3 * s)), 0.0, 1.0)
    cld_canvas = out.copy()
    cld_h = h_out.copy()
    flat_ids_c = (0, 3, 4, 7)
    rim_cand = cloud_lit & (grad_c > 0.045)
    ry, rx = np.where(rim_cand)
    if len(ry) >= 16:
        n_rim = min(84, max(28, len(ry) // max(1, int(round(32.0 * s)))))
        pick = rng.choice(len(ry), size=n_rim, replace=False) if len(ry) > n_rim else np.arange(len(ry))
        for idx_i, pi in enumerate(pick):
            px_i = float(rx[pi])
            py_i = float(ry[pi])
            ang_i = float(swirl_ang[int(ry[pi]), int(rx[pi])]) + float(rng.uniform(-0.16, 0.16))
            b_a, b_h, b_v = brushes[flat_ids_c[idx_i % len(flat_ids_c)]]
            _stamp_impasto_dab(
                cld_canvas, cld_h, ref_img, tooth_buf,
                px_i, py_i,
                float(rng.uniform(20.0, 36.0)) * s,
                float(rng.uniform(7.0, 13.0)) * s,
                ang_i, c_rim, c_crown,
                float(rng.uniform(0.74, 0.88)) * strength,
                1.24 * strength,
                b_a, b_h, b_v, edge_tol=0.11, tooth_strength=0.26,
            )

    # 2) Crisp flat-brush blocky gouache planes inside cumulus interiors & flat periwinkle-slate undersides
    stride = max(9, int(round(13.5 * s)))
    ys_g = np.arange(stride // 2, H, stride)
    xs_g = np.arange(stride // 2, W, stride)
    gy_g, gx_g = np.meshgrid(ys_g, xs_g, indexing="ij")
    fy = gy_g.ravel()
    fx = gx_g.ravel()
    in_cld = cloud_any[fy, fx]
    fy = fy[in_cld]
    fx = fx[in_cld]
    for idx_k, (yy_k, xx_k) in enumerate(zip(fy, fx)):
        is_lit_k = bool(cloud_lit[yy_k, xx_k])
        ang_k = float(swirl_ang[yy_k, xx_k]) + float(rng.uniform(-0.18, 0.18))
        b_a, b_h, b_v = brushes[flat_ids_c[idx_k % len(flat_ids_c)]]
        base_c = ref_img[yy_k, xx_k]
        if is_lit_k:
            if idx_k % 3 == 0:
                c0 = (base_c * 0.28 + c_warm_mid * 0.72).astype(np.float32)
                c1 = (base_c * 0.26 + c_rim * 0.74).astype(np.float32)
            elif idx_k % 3 == 1:
                c0 = (base_c * 0.30 + c_crown * 0.70).astype(np.float32)
                c1 = (base_c * 0.26 + c_rim * 0.74).astype(np.float32)
            else:
                c0 = (base_c * 0.28 + c_crown * 0.72).astype(np.float32)
                c1 = (base_c * 0.30 + c_warm_mid * 0.70).astype(np.float32)
            h_m = 1.02 * strength
            alp_k = 0.76 * strength
        else:
            c0 = (base_c * 0.28 + c_peri * 0.72).astype(np.float32)
            c1 = (base_c * 0.30 + c_indigo * 0.70).astype(np.float32)
            h_m = 0.84 * strength
            alp_k = 0.74 * strength
        _stamp_impasto_dab(
            cld_canvas, cld_h, ref_img, tooth_buf,
            float(xx_k) + float(rng.uniform(-2.0, 2.0)) * s,
            float(yy_k) + float(rng.uniform(-2.0, 2.0)) * s,
            float(rng.uniform(24.0, 44.0)) * s,
            float(rng.uniform(8.5, 16.0)) * s,
            ang_k, c0, c1,
            alp_k, h_m,
            b_a, b_h, b_v, edge_tol=0.11, tooth_strength=0.26,
        )

    out = out * (1.0 - cloud_any_soft[..., None]) + cld_canvas * cloud_any_soft[..., None]
    h_out = h_out * (1.0 - cloud_any_soft) + cld_h * cloud_any_soft
    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out


def sculpt_daylight_horizon_cumulus(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 0.90,
    seed: int = 20250501,
    frame_idx: int = 0,
    override_mask_out: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 13: Reusable volumetric daylight horizon/upper-sky cumulus impasto sculpting for `05-01` & `05-03a`.

    Unifies the upper-sky cumulus language across the full daylight arc (`05-01`, `05-02`, `05-03a`, `05-04b`):
      - Isolates upper-sky cumulus clouds strictly above the meadow horizon (never touching meadow grass or Amy's dress)
      - Carves directional hog-bristle / palette-knife warm-cream & golden-ivory sunlit crown ridges on upper-left domes
      - Models warm pale-ochre mid-lit billow volumes and rich cool slate-periwinkle / muted-indigo volumetric underbellies
      - Strictly deterministic & locked on-2s (`frame_idx // 2`), zero flicker/boil, zero forbidden colors.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    out = canvas.copy()
    h_out = height_buf.copy()

    r_ch = ref_img[..., 0]
    g_ch = ref_img[..., 1]
    b_ch = ref_img[..., 2]
    luma = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).astype(np.float32)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

    # Detect smooth meadow horizon ridge (ignoring isolated tall foreground grass blades poking into the sky!)
    is_meadow_px = (g_ch > b_ch + 0.045) & (g_ch > r_ch * 0.88) & (luma < 0.86)
    yy_idx = np.arange(H, dtype=np.int32)[:, None]
    horizon_y_raw = np.full(W, int(round(0.76 * H)), dtype=np.int32)
    has_meadow = np.any(is_meadow_px, axis=0)
    if np.any(has_meadow):
        first_grass = np.argmax(is_meadow_px[:, has_meadow], axis=0)
        horizon_y_raw[has_meadow] = np.minimum(horizon_y_raw[has_meadow], np.maximum(0, first_grass - int(round(4 * s))))
    # Round 20: Smooth 1D upper-percentile rolling window so isolated sky-breaking grass tips never create
    # 1px vertical notches in `above_horizon` / `hor_band_fade` across upper-sky clouds!
    win_h = max(9, int(round(28.0 * s)))
    pad_h = np.pad(horizon_y_raw.astype(np.float32), win_h, mode="edge")
    # Use 80th percentile in window (recovers the true smooth meadow hill ridge beneath tall foreground blades!)
    strides = (pad_h.strides[0], pad_h.strides[0])
    win_view = np.lib.stride_tricks.as_strided(pad_h, shape=(W, 2 * win_h + 1), strides=strides)
    horizon_y = np.percentile(win_view, 80, axis=1).astype(np.int32)
    above_horizon = (yy_idx < horizon_y[None, :]) & (~is_meadow_px)

    # Round 16: Tighter cumulus cloud-mask gating + smooth density & horizon-band highlight clamping.
    # Clear pale-blue horizon sky in real 05-03a footage has luma up to ~0.82 and sat down to ~0.165
    # with (b - r) >= 0.145, whereas real sunlit cumulus clouds have (b - r) < 0.125 and higher cohesive
    # spatial density. Gating on (b - r) < 0.125 + Gaussian density opening eliminates stray bright
    # horizontal flecks in clear blue horizon sky without dulling sunlit cloud crowns or touching the meadow.
    is_not_grass = (b_ch >= g_ch * 0.86) | (luma > 0.80)
    cloud_lit_raw = above_horizon & (luma > 0.79) & (sat < 0.21) & ((b_ch - r_ch) < 0.125) & is_not_grass
    lit_density = _gauss_f32(cloud_lit_raw.astype(np.float32), sigma=max(1.8, 3.2 * s))
    cloud_lit = cloud_lit_raw & (lit_density > 0.34)

    # Smooth horizon-band fade: gently clamps stray highlights near the meadow horizon unless
    # solidly inside a cohesive volumetric cloud deck, keeping clear horizon sky velvety clean.
    dist_above_hor = (horizon_y[None, :] - yy_idx).astype(np.float32)
    hor_band_fade = np.clip((dist_above_hor - 4.0 * s) / max(24.0 * s, 1.0), 0.0, 1.0)
    hor_band_fade = hor_band_fade * hor_band_fade * (3.0 - 2.0 * hor_band_fade)
    cloud_deck_w = np.clip((lit_density - 0.22) / 0.44, 0.0, 1.0)
    cloud_deck_w = cloud_deck_w * cloud_deck_w * (3.0 - 2.0 * cloud_deck_w)
    horizon_highlight_gate = np.maximum(
        hor_band_fade * cloud_deck_w,
        np.clip((lit_density - 0.50) / 0.35, 0.0, 1.0) * 0.92,
    )

    cloud_shd = above_horizon & (luma > 0.48) & (luma <= 0.79) & (b_ch > r_ch + 0.045) & (sat > 0.12) & (sat < 0.44) & is_not_grass
    # Only include cloud_shd pixels tightly coupled to cohesive cloud_lit bodies (never clear blue horizon sky!)
    lit_dil = _gauss_f32(cloud_lit.astype(np.float32), sigma=max(2.2, 5.5 * s))
    cloud_shd = cloud_shd & (lit_dil > 0.14) & (hor_band_fade > 0.22)
    cloud_any = cloud_lit | cloud_shd
    if int(cloud_lit.sum()) < max(80, int(0.0025 * H * W)):
        return canvas, height_buf

    # Smooth multi-octave billow envelope gradient separating upper-left sunlit crowns from volumetric underbellies
    lit_f_fine = _gauss_f32(cloud_lit.astype(np.float32), sigma=max(1.4, 2.6 * s))
    lit_f_broad = _gauss_f32(cloud_lit.astype(np.float32), sigma=max(3.2, 6.4 * s))
    lit_f = 0.62 * lit_f_fine + 0.38 * lit_f_broad
    gx, gy = _sobel_xy(lit_f)
    grad_c = np.sqrt(gx * gx + gy * gy + 1e-8)
    # Sun comes from upper-left (-0.72, -0.69): sunward edges have positive inward gradient along (+0.72, +0.69)
    sun_dot = (0.72 * gx + 0.69 * gy) / np.maximum(grad_c, 1e-5)

    # On-2s deterministic seed (bit-exact across held on-2s frames!)
    hold_step = int(frame_idx) // 2
    rng = np.random.default_rng((int(seed) + 13013 + hold_step * 997) & 0xFFFFFFFF)

    # Exact unified daylight cumulus palette matching 05-02 & 05-04b (strictly palette-safe!)
    c_rim = np.array([0.954, 0.920, 0.774], dtype=np.float32)       # golden-ivory sunlit crown catchlight
    c_crown = np.array([0.938, 0.912, 0.822], dtype=np.float32)     # warm sunlit cream crown
    c_warm_mid = np.array([0.908, 0.864, 0.734], dtype=np.float32)  # warm pale-ochre mid-lit billow
    c_half = np.array([0.758, 0.798, 0.882], dtype=np.float32)      # cool periwinkle halftone
    c_peri = np.array([0.525, 0.594, 0.768], dtype=np.float32)      # sculptural slate-periwinkle underbelly
    c_indigo = np.array([0.392, 0.456, 0.654], dtype=np.float32)    # deep volumetric underbelly anchor

    # Diagonal-upward sweep angle (~ -11 deg) matching 05-01 / 05-03a cloud bloodline
    base_ang = math.radians(-11.0)
    flat_ids_hc = (0, 3, 4, 7)

    # 1) Round 5: Organic stepped, overlapping flat-brush gouache cloud-base underbelly dabs with dry-brush bristle ends
    under_cand = cloud_any & ((sun_dot < -0.18) | cloud_shd) & (grad_c > 0.025) & (lit_dil > 0.14)
    uy, ux = np.where(under_cand)
    if len(uy) >= 12:
        n_und = min(68, max(20, len(uy) // max(1, int(round(34.0 * s)))))
        pick_u = rng.choice(len(uy), size=n_und, replace=False) if len(uy) > n_und else np.arange(len(uy))
        for idx_u, pi in enumerate(pick_u):
            py_u, px_u = int(uy[pi]), int(ux[pi])
            gate_u = float(hor_band_fade[py_u, px_u])
            if gate_u < 0.20:
                continue
            # Organic stepped vertical jitter & wider brush angle variance eliminate rigid straight bottom bars
            ang_u = base_ang + float(rng.uniform(-0.22, 0.22))
            step_dy = float(rng.uniform(-2.2, 2.6)) * s
            b_a, b_h, b_v = brushes[flat_ids_hc[idx_u % len(flat_ids_hc)]]
            base_c = ref_img[py_u, px_u]
            c0_u = (base_c * 0.44 + c_peri * 0.56).astype(np.float32)
            c1_u = (base_c * 0.46 + (c_indigo if (idx_u % 3 == 0) else c_half) * 0.54).astype(np.float32)
            _stamp_impasto_dab(
                out, h_out, ref_img, tooth_buf,
                float(px_u) + float(rng.uniform(-2.0, 2.0)) * s,
                float(py_u) + step_dy,
                float(rng.uniform(16.0, 30.0)) * s,
                float(rng.uniform(6.5, 11.5)) * s,
                ang_u, c0_u, c1_u,
                float(rng.uniform(0.48, 0.68)) * strength * (0.45 + 0.55 * gate_u),
                0.78 * strength * (0.50 + 0.50 * gate_u),
                b_a, b_h, b_v, edge_tol=0.12, tooth_strength=0.38,
            )

    # 2) Crisp blocky warm-cream gouache masses inside cumulus interiors
    stride = max(9, int(round(13.5 * s)))
    ys_g = np.arange(stride // 2, H, stride)
    xs_g = np.arange(stride // 2, W, stride)
    gy_g, gx_g = np.meshgrid(ys_g, xs_g, indexing="ij")
    fy = gy_g.ravel()
    fx = gx_g.ravel()
    in_cld = cloud_any[fy, fx]
    fy = fy[in_cld]
    fx = fx[in_cld]
    for idx_k, (yy_k, xx_k) in enumerate(zip(fy, fx)):
        is_lit_k = bool(cloud_lit[yy_k, xx_k])
        sd_k = float(sun_dot[yy_k, xx_k])
        gate_k = float(horizon_highlight_gate[yy_k, xx_k]) if is_lit_k else float(hor_band_fade[yy_k, xx_k])
        if gate_k < 0.18:
            continue
        ang_k = base_ang + float(rng.uniform(-0.18, 0.18))
        b_a, b_h, b_v = brushes[flat_ids_hc[idx_k % len(flat_ids_hc)]]
        base_c = ref_img[yy_k, xx_k]
        if is_lit_k and sd_k >= -0.15:
            if idx_k % 3 == 0:
                c0 = (base_c * 0.42 + c_warm_mid * 0.58).astype(np.float32)
                c1 = (base_c * 0.44 + c_rim * 0.56).astype(np.float32)
            elif idx_k % 3 == 1:
                c0 = (base_c * 0.46 + c_crown * 0.54).astype(np.float32)
                c1 = (base_c * 0.46 + c_rim * 0.54).astype(np.float32)
            else:
                c0 = (base_c * 0.44 + c_crown * 0.56).astype(np.float32)
                c1 = (base_c * 0.46 + c_warm_mid * 0.54).astype(np.float32)
            h_m = 0.98 * strength * (0.45 + 0.55 * gate_k)
            alp_k = 0.68 * strength * (0.38 + 0.62 * gate_k)
        else:
            c0 = (base_c * 0.42 + c_peri * 0.58).astype(np.float32)
            c1 = (base_c * 0.44 + c_indigo * 0.56).astype(np.float32)
            h_m = 0.82 * strength * (0.45 + 0.55 * gate_k)
            alp_k = 0.64 * strength * (0.40 + 0.60 * gate_k)
        _stamp_impasto_dab(
            out, h_out, ref_img, tooth_buf,
            float(xx_k) + float(rng.uniform(-2.0, 2.0)) * s,
            float(yy_k) + float(rng.uniform(-2.0, 2.0)) * s,
            float(rng.uniform(22.0, 40.0)) * s,
            float(rng.uniform(7.5, 14.0)) * s,
            ang_k, c0, c1,
            alp_k, h_m,
            b_a, b_h, b_v, edge_tol=0.10, tooth_strength=0.26,
        )

    # 3) Crisp warm-cream / golden-ivory palette-knife rim catchlights on upper-left sunlit crowns
    rim_cand = cloud_lit & (lit_density > 0.38) & (grad_c > 0.042) & (sun_dot > 0.12) & (horizon_highlight_gate > 0.25)
    ry, rx = np.where(rim_cand)
    if len(ry) >= 12:
        n_rim = min(72, max(20, len(ry) // max(1, int(round(30.0 * s)))))
        pick_r = rng.choice(len(ry), size=n_rim, replace=False) if len(ry) > n_rim else np.arange(len(ry))
        for idx_i, pi in enumerate(pick_r):
            py_ri, px_ri = int(ry[pi]), int(rx[pi])
            gate_r = float(horizon_highlight_gate[py_ri, px_ri])
            px_i = float(px_ri)
            py_i = float(py_ri)
            ang_i = base_ang + float(rng.uniform(-0.20, 0.20))
            b_a, b_h, b_v = brushes[idx_i % len(brushes)]
            base_r = ref_img[py_ri, px_ri]
            c_rim_eff = (base_r * 0.20 + c_rim * 0.80).astype(np.float32)
            c_crown_eff = (base_r * 0.22 + c_crown * 0.78).astype(np.float32)
            _stamp_impasto_dab(
                out, h_out, ref_img, tooth_buf,
                px_i, py_i,
                float(rng.uniform(16.0, 30.0)) * s,
                float(rng.uniform(4.8, 9.6)) * s,
                ang_i, c_rim_eff, c_crown_eff,
                float(rng.uniform(0.60, 0.80)) * strength * (0.40 + 0.60 * gate_r),
                1.26 * strength * (0.45 + 0.55 * gate_r),
                b_a, b_h, b_v, edge_tol=0.11, tooth_strength=0.34,
            )

    # 4) Round 15: Clean superellipse (p=2.7) rounded-blocky gouache puff edge refinement on cohesive
    #    upper-sky cumulus cloud components (eliminates jagged horizontal real-footage cloud edges on 05-03a
    #    so Seq 4 matches Seq 1/2/5/8's sculptural gouache cumulus language, strictly above horizon_y!).
    #    Gate on hor_band_fade > 0.40 & lit_density > 0.42 and require cohesive per-column thickness so
    #    pale horizon haze NEVER bridges separate left/right cumulus clouds!
    cloud_lit_upper = cloud_lit & (hor_band_fade > 0.40) & (lit_density > 0.42)
    col_cld_cnt = cloud_lit_upper.sum(axis=0)
    col_has_cld = col_cld_cnt >= max(4, int(round(6.0 * s)))
    cld_spans = []
    in_sp = False
    sp_start = 0
    gap_cnt = 0
    gap_tol = max(6, int(round(10.0 * s)))
    for xi in range(W):
        if col_has_cld[xi]:
            if not in_sp:
                sp_start = xi
                in_sp = True
            gap_cnt = 0
        elif in_sp:
            gap_cnt += 1
            if gap_cnt >= gap_tol:
                cld_spans.append((sp_start, xi - gap_cnt))
                in_sp = False
                gap_cnt = 0
    if in_sp:
        cld_spans.append((sp_start, W - 1 - gap_cnt))

    if cld_spans:
        # Clean local cerulean sky fill for inpainting jagged horizontal baseline cloud edges
        cld_any_dil = _gauss_f32((cloud_lit_upper | cloud_shd).astype(np.float32), sigma=max(2.4, 4.0 * s))
        sky_clean_hc = (
            above_horizon.astype(np.float32)
            * np.clip(1.0 - np.clip(cld_any_dil * 3.8, 0.0, 1.0), 0.0, 1.0)
            * ((b_ch > r_ch + 0.065) & (b_ch > g_ch * 0.94)).astype(np.float32)
        )
        sig_hc = max(14.0, 24.0 * s)
        den_hc = _gauss_f32(sky_clean_hc, sigma=sig_hc)
        num_hc = _gauss_f32(out * sky_clean_hc[..., None], sigma=sig_hc)
        sky_fill_hc = num_hc / np.maximum(den_hc[..., None], 1e-4)
        open_hc = sky_clean_hc > 0.5
        if np.any(open_hc):
            sky_med_hc = np.median(out[open_hc], axis=0).astype(np.float32)
        else:
            sky_med_hc = np.array([0.46, 0.65, 0.87], dtype=np.float32)
        w_hc = np.clip(den_hc / 0.14, 0.0, 1.0)[..., None]
        sky_fill_hc = sky_fill_hc * w_hc + sky_med_hc[None, None, :] * (1.0 - w_hc)
        sky_fill_hc = np.clip(sky_fill_hc * (1.0 + 0.014 * tooth_buf[..., None]), 0.038, 0.955).astype(np.float32)

        for sp_idx, (sx0, sx1) in enumerate(cld_spans):
            if (sx1 - sx0) < max(16, int(round(28.0 * s))):
                continue
            comp_m = np.zeros((H, W), dtype=bool)
            comp_m[:, sx0:sx1 + 1] = cloud_lit_upper[:, sx0:sx1 + 1]
            # Round 16: Isolate the primary upper-sky vertical row span inside each horizontal span so
            # disconnected pale horizon haze near the meadow NEVER stretches the cloud's vertical bounding box!
            row_has_cld = comp_m.sum(axis=1) >= max(4, int(round(6.0 * s)))
            v_spans = []
            in_vs = False
            vs_start = 0
            v_gap = 0
            v_gap_tol = max(6, int(round(10.0 * s)))
            for yi in range(H):
                if row_has_cld[yi]:
                    if not in_vs:
                        vs_start = yi
                        in_vs = True
                    v_gap = 0
                elif in_vs:
                    v_gap += 1
                    if v_gap >= v_gap_tol:
                        v_spans.append((vs_start, yi - v_gap))
                        in_vs = False
                        v_gap = 0
            if in_vs:
                v_spans.append((vs_start, H - 1 - v_gap))
            if v_spans:
                # Pick the largest upper-sky vertical cloud span (preferring spans above lower horizon haze)
                best_vs = max(
                    v_spans,
                    key=lambda vs: int(comp_m[vs[0]:vs[1] + 1, sx0:sx1 + 1].sum()) * (1.25 if vs[1] < int(0.42 * H) else 0.70),
                )
                comp_iso = np.zeros((H, W), dtype=bool)
                comp_iso[best_vs[0]:best_vs[1] + 1, sx0:sx1 + 1] = comp_m[best_vs[0]:best_vs[1] + 1, sx0:sx1 + 1]
                comp_m = comp_iso
            if int(comp_m.sum()) < max(90, int(0.0022 * H * W)):
                continue
            cy_c, cx_c = np.where(comp_m)
            x0_c, x1_c = float(np.percentile(cx_c, 2)), float(np.percentile(cx_c, 98))
            y0_c, y1_c = float(np.percentile(cy_c, 2)), float(np.percentile(cy_c, 98))
            touches_left = (sx0 <= max(2, int(round(4.0 * s))))
            touches_right = (sx1 >= W - max(3, int(round(5.0 * s))))
            cx_c0 = 0.5 * (x0_c + x1_c)
            cy_c0 = 0.5 * (y0_c + y1_c) + 0.08 * (y1_c - y0_c)
            rx_c = max(24.0 * s, 0.52 * (x1_c - x0_c))
            if touches_left:
                cx_c0 -= 0.14 * rx_c
                rx_c *= 1.18
            if touches_right:
                cx_c0 += 0.14 * rx_c
                rx_c *= 1.18
            # Round 16: Slightly tighter vertical puff scaling so rounded-blocky clouds hug the elongated cumulus silhouette
            ry_c = max(11.0 * s, min(0.56 * (y1_c - y0_c), 0.42 * rx_c))

            # Inpaint jagged baseline edge halo + attached underside cleanly back into local cerulean sky
            comp_shd_near = cloud_shd & (_gauss_f32(comp_m.astype(np.float32), sigma=max(4.0, 7.5 * s)) > 0.08)
            comp_dil = _gauss_f32((comp_m | comp_shd_near).astype(np.float32), sigma=max(2.2, 3.6 * s))
            comp_inp = np.clip((comp_dil - 0.025) / 0.14, 0.0, 1.0) * above_horizon.astype(np.float32)
            out = out * (1.0 - (comp_inp * strength)[..., None]) + sky_fill_hc * (comp_inp * strength)[..., None]
            h_out = h_out * (1.0 - comp_inp * 0.65 * strength)

            bx0 = max(0, int(math.floor(cx_c0 - rx_c * 1.22)) - 4)
            bx1 = min(W, int(math.ceil(cx_c0 + rx_c * 1.22)) + 4)
            by0 = max(0, int(math.floor(cy_c0 - ry_c * 1.50)) - 4)
            by1 = min(H, int(math.ceil(cy_c0 + ry_c * 0.90)) + 4)
            if bx1 <= bx0 + 2 or by1 <= by0 + 2:
                continue
            yy_c, xx_c = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
            lu_c = (xx_c - float(cx_c0)) / float(rx_c)
            lv_c = (yy_c - float(cy_c0)) / float(ry_c)
            phase_c = float(sp_idx) * 1.37
            tooth_c = (
                0.50 * np.sin(lu_c * 52.0 + lv_c * 28.0 + 1.4 + phase_c)
                + 0.32 * np.cos(lu_c * 102.0 - lv_c * 58.0 + 0.7)
                + 0.18 * np.sin(lu_c * 172.0 + lv_c * 92.0 - 0.5)
            ).astype(np.float32)
            wob_c = (
                0.60 * np.sin(lu_c * 9.0 + lv_c * 5.8 + 1.9 + phase_c)
                + 0.40 * np.cos(lu_c * 15.0 - lv_c * 8.8 - 1.0)
            ).astype(np.float32)
            hc_puffs = [
                (+0.18, -0.42, 0.38, 0.54, True),
                (-0.20, -0.24, 0.40, 0.44, True),
                (-0.56, -0.05, 0.36, 0.34, False),
                (+0.56, -0.08, 0.36, 0.36, False),
                ( 0.00,  0.04, 0.74, 0.32, False),
            ]
            sdf_c = np.full(lu_c.shape, 1e3, dtype=np.float32)
            crn_c = np.zeros(lu_c.shape, dtype=np.float32)
            for (pu_t, pv_t, ru_t, rv_t, is_h) in hc_puffs:
                ux_t = (lu_c - pu_t) / ru_t
                uy_t = (lv_c - pv_t) / rv_t
                d_t = (np.abs(ux_t) ** 2.7 + np.abs(uy_t) ** 2.7) ** (1.0 / 2.7) - 1.0
                d_t = d_t + (wob_c * 0.024 + tooth_c * 0.009)
                sdf_c = np.minimum(sdf_c, d_t)
                in_d = np.clip((0.05 - d_t) / 0.16, 0.0, 1.0)
                if is_h:
                    sun_f = np.clip(0.58 - 0.44 * ux_t - 0.62 * uy_t, 0.0, 1.0)
                    crn_c = np.maximum(crn_c, in_d * (sun_f ** 1.25))

            lv_base_c = 0.24 + wob_c * 0.020
            d_bot_c = (lv_c - (lv_base_c + 0.06)) / 0.26
            sdf_c = np.maximum(sdf_c, d_bot_c)
            edge_w_c = max(0.032, 2.2 / max(float(ry_c), 14.0))
            a_c = np.clip((0.0 - sdf_c) / edge_w_c + 0.5, 0.0, 1.0)
            a_c = (a_c * a_c * (3.0 - 2.0 * a_c)).astype(np.float32)
            a_c = a_c * above_horizon[by0:by1, bx0:bx1].astype(np.float32)

            dist_b_c = (lv_base_c + 0.06) - lv_c
            sh_t_c = np.clip(1.0 - dist_b_c / 0.36, 0.0, 1.0)
            sh_st_c = np.clip((sh_t_c - 0.34) / 0.28, 0.0, 1.0)
            sh_st_c = sh_st_c * sh_st_c * (3.0 - 2.0 * sh_st_c)
            cw_c = np.clip((crn_c - 0.32) / 0.34, 0.0, 1.0)[..., None]
            c_hc_b = c_crown[None, None, :] * (1.0 - cw_c) + c_rim[None, None, :] * cw_c
            c_hc_f = c_hc_b * (1.0 - sh_st_c[..., None]) + c_half[None, None, :] * sh_st_c[..., None]
            # Crisp subtle slate-periwinkle under-edge anchor
            under_deep = np.clip((sh_t_c - 0.66) / 0.30, 0.0, 1.0)[..., None]
            c_hc_f = c_hc_f * (1.0 - 0.42 * under_deep) + c_peri[None, None, :] * (0.42 * under_deep)
            c_hc_f = np.clip(c_hc_f * (1.0 + 0.015 * tooth_c[..., None]), 0.04, 0.955).astype(np.float32)

            a_c_eff = (a_c * 0.96 * strength)[..., None]
            roi_c = out[by0:by1, bx0:bx1]
            out[by0:by1, bx0:bx1] = roi_c * (1.0 - a_c_eff) + c_hc_f * a_c_eff
            h_out[by0:by1, bx0:bx1] = h_out[by0:by1, bx0:bx1] * (1.0 - 0.55 * a_c * strength) + (0.34 * a_c * strength)
            if override_mask_out is not None:
                override_mask_out[:] = np.maximum(override_mask_out, comp_inp * strength)
                override_mask_out[by0:by1, bx0:bx1] = np.maximum(
                    override_mask_out[by0:by1, bx0:bx1],
                    a_c * np.clip(strength * 1.05, 0.0, 1.0),
                )

    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out


def sculpt_05_03a_sunlit_face_planes(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    strength: float = 0.90,
    override_mask_out: Optional[np.ndarray] = None,
    frame_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 15: Clean backlit sunlit gouache skin planes on Amy's face/cheek (`05-03a` real footage).

    Eliminates any pale yellow-green grass-overlay wash bleeding onto Amy's face/cheek from generic
    meadow impasto strokes, keeping her face/cheek 100% clear with clean warm sunlit skin planes.
    Strictly gated on a cohesive lower-half peach skin blob (>= 0.8% of frame) so `05-01a/b` never triggers!
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    out = canvas.copy()
    h_out = height_buf.copy()

    r_ch = ref_img[..., 0]
    g_ch = ref_img[..., 1]
    b_ch = ref_img[..., 2]
    luma = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).astype(np.float32)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    yy_idx = np.arange(H, dtype=np.int32)[:, None]

    skin_cand_3a = (
        (yy_idx > int(round(0.62 * H)))
        & (r_ch > g_ch + 0.025)
        & (r_ch > b_ch + 0.045)
        & (luma > 0.52)
        & (luma < 0.94)
        & (sat < 0.34)
    )
    if int(skin_cand_3a.sum()) >= max(240, int(0.008 * H * W)):
        skin_bridge = (_gauss_f32(skin_cand_3a.astype(np.float32), sigma=max(1.2, 2.0 * s)) > 0.34) | skin_cand_3a
        face_mask = _largest_component_mask(skin_bridge, ds=2 if H >= 360 else 1) & skin_cand_3a
        if int(face_mask.sum()) >= max(240, int(0.008 * H * W)):
            fy_f, fx_f = np.where(face_mask)
            fcx = float(np.mean(fx_f))
            fcy = float(np.mean(fy_f))
            frx = max(18.0 * s, 0.50 * float(np.percentile(fx_f, 96) - np.percentile(fx_f, 4)))
            fry = max(14.0 * s, 0.50 * float(np.percentile(fy_f, 96) - np.percentile(fy_f, 4)))
            yy_f, xx_f = np.mgrid[0:H, 0:W].astype(np.float32)
            dx_f = (xx_f - fcx) / frx
            dy_f = (yy_f - fcy) / fry
            # Sun from upper-left: crisp warm sunlit peach-ivory cheek plane vs. gentle rose-taupe shadow plane
            sun_f = np.clip(0.56 - 0.54 * dx_f - 0.54 * dy_f, 0.0, 1.0).astype(np.float32)
            lit_plane = np.clip((sun_f - 0.42) / 0.36, 0.0, 1.0)[..., None]
            shd_plane = np.clip((0.46 - sun_f) / 0.38, 0.0, 1.0)[..., None]

            c_skin_lit = np.array([0.946, 0.864, 0.774], dtype=np.float32)
            c_skin_mid = np.array([0.896, 0.798, 0.722], dtype=np.float32)
            c_skin_shd = np.array([0.808, 0.696, 0.654], dtype=np.float32)
            skin_col = c_skin_mid[None, None, :] * (1.0 - lit_plane) + c_skin_lit[None, None, :] * lit_plane
            skin_col = skin_col * (1.0 - 0.52 * shd_plane) + c_skin_shd[None, None, :] * (0.52 * shd_plane)
            # Blend 32% of clean original ref_img luminance/shading so natural cheek/neck contour stays authentic
            ref_skin_smooth = _gauss_f32(ref_img, sigma=max(0.8, 1.2 * s))
            skin_clean = (skin_col * 0.68 + ref_skin_smooth * 0.32).astype(np.float32)
            skin_clean = np.clip(skin_clean * (1.0 + 0.014 * tooth_buf[..., None]), 0.04, 0.955).astype(np.float32)

            face_soft = np.clip(_gauss_f32(face_mask.astype(np.float32), sigma=max(0.8, 1.2 * s)) * 1.15, 0.0, 1.0)
            face_soft = np.where(face_mask, np.maximum(face_soft, 0.94), face_soft * 0.50).astype(np.float32)
            fa_eff = (face_soft * np.clip(strength * 1.06, 0.0, 1.0))[..., None]
            out = out * (1.0 - fa_eff) + skin_clean * fa_eff
            h_out = h_out * (1.0 - 0.65 * face_soft * strength)
            if override_mask_out is not None:
                override_mask_out[:] = np.maximum(override_mask_out, face_soft * np.clip(strength * 1.05, 0.0, 1.0))

            # Also keep Amy's adjacent dark navy hair clean of pale yellow-green grass-overlay wash
            hair_near = (
                (yy_f > 0.64 * float(H))
                & (np.abs(xx_f - fcx) < frx * 2.0)
                & (np.abs(yy_f - fcy) < fry * 1.8)
                & (luma < 0.34)
                & (b_ch >= r_ch - 0.025)
                & (~face_mask)
            )
            if int(hair_near.sum()) >= 40:
                c_hair_navy = np.array([0.168, 0.196, 0.312], dtype=np.float32)
                hair_clean = (ref_img * 0.58 + c_hair_navy[None, None, :] * 0.42).astype(np.float32)
                hair_soft = np.clip(_gauss_f32(hair_near.astype(np.float32), sigma=max(0.7, 1.0 * s)), 0.0, 1.0)
                ha_eff = (hair_soft * strength)[..., None]
                out = out * (1.0 - ha_eff) + hair_clean * ha_eff
                if override_mask_out is not None:
                    override_mask_out[:] = np.maximum(override_mask_out, hair_soft * strength)

            # Round 26: Real-footage `05-03a` warm golden-olive hog-bristle flat-brush grass & branching
            # left-foreground reed stalks parity (Seq 4, strictly outside Amy's sunlit face/cheek!).
            import scene_05_03a_meadow as _s03a_m
            import terrain_math as _tm_3a
            step_12 = int(frame_idx) // 2
            t_w3a = float((step_12 % 12) * 2) / 24.0
            face_guard = (_gauss_f32(face_mask.astype(np.float32), sigma=max(2.5, 4.0 * s)) > 0.12)
            rng_g3a = np.random.default_rng(2605034)
            for bi_g in range(38):
                u_g = -0.02 + (float(bi_g) + float(rng_g3a.uniform(0.10, 0.90))) * (1.04 / 38.0)
                if 0.56 <= u_g <= 0.74:
                    len_g = float(rng_g3a.uniform(34.0, 62.0)) * s
                    lean_g = float(rng_g3a.uniform(-36.0, -14.0)) if u_g < 0.65 else float(rng_g3a.uniform(16.0, 38.0))
                    droop_g = float(rng_g3a.uniform(-36.0, -16.0)) if u_g < 0.65 else float(rng_g3a.uniform(16.0, 38.0))
                    wid_g = float(rng_g3a.uniform(7.2, 12.4)) * s
                else:
                    len_g = float(rng_g3a.uniform(74.0, 168.0)) * s
                    counter_g = (float(rng_g3a.random()) < 0.36)
                    lean_g = float(rng_g3a.uniform(-30.0, -8.0)) if counter_g else float(rng_g3a.uniform(10.0, 38.0))
                    droop_g = float(rng_g3a.uniform(-44.0, -18.0)) if counter_g else float(rng_g3a.uniform(18.0, 48.0))
                    wid_g = float(rng_g3a.uniform(9.0, 16.5)) * s
                xr_g = u_g * float(W)
                yr_g = float(H) + float(rng_g3a.uniform(2.0, 18.0)) * s
                d_g = float(rng_g3a.uniform(0.70, 1.00))
                tone_g = float(rng_g3a.uniform(0.32, 0.94))
                pose_g = _tm_3a.eval_05_03a_cantilever_blade_pose(
                    x_root=xr_g, y_root=yr_g, depth=d_g, length=len_g,
                    base_angle_rad=-0.5 * math.pi + math.radians(lean_g),
                    rest_droop_rad=math.radians(droop_g),
                    t_sec=t_w3a, n_segments=8,
                    stiffness=float(rng_g3a.uniform(0.84, 1.16)),
                    gust_settle=0.0, width_base=wid_g, blade_seed=float(bi_g) * 1.37,
                    x_span=float(W), wind_amp=0.25, flat_brush_fullness=0.84,
                )
                c_md_g = _s03a_m._C_SAGE_LO * (1.0 - tone_g) + (_s03a_m._C_SAGE_HI * 0.45 + _s03a_m._C_OCHRE_MID * 0.55) * tone_g
                c_sn_g = _s03a_m._C_OCHRE_MID * (1.0 - 0.62 * tone_g) + _s03a_m._C_SUN_HI * (0.62 * tone_g)
                _s03a_m._draw_cantilever_ribbon_blade(
                    out, pose_g,
                    c_root=_s03a_m._C_MOSS_DEEP, c_under=_s03a_m._C_MOSS_MID,
                    c_mid=c_md_g, c_sun=c_sn_g, c_edge=_s03a_m._C_SUN_EDGE,
                    alpha=0.84 * float(strength), blade_seed=float(bi_g) * 1.37,
                    sun_boost=float(np.clip(0.42 + 0.48 * tone_g, 0.22, 0.92)),
                    edge_strength=0.30 * tone_g,
                    face_excl_mask=face_guard,
                    plane_bias=0.18 if tone_g > 0.56 else -0.16,
                )
            # Branching left-foreground botanical reed stalks with alternating V-angle side leaves (~1.6x bolder Round 27!)
            for stalk_spec in _s03a_m._build_branching_reed_stalks(W, H)[:3]:
                _s03a_m._draw_branching_reed_stalk(
                    out, stalk_spec, W, H, t_wind=t_w3a,
                    gust_settle=0.0, face_excl_mask=face_guard, alpha_scale=0.88 * float(strength),
                )
            # Round 27: Luminous sunlit golden-ochre tall right meadow bank grass crests behind Amy's dark hair
            rng_rb4 = np.random.default_rng(2705034)
            for rbi4 in range(14):
                u_rb4 = 0.68 + (float(rbi4) + float(rng_rb4.uniform(0.10, 0.90))) * (0.32 / 14.0)
                len_rb4 = float(rng_rb4.uniform(90.0, 190.0)) * s
                wid_rb4 = float(rng_rb4.uniform(11.0, 18.5)) * s
                pose_rb4 = _tm_3a.eval_05_03a_cantilever_blade_pose(
                    x_root=u_rb4 * float(W), y_root=float(H) + float(rng_rb4.uniform(2.0, 18.0)) * s,
                    depth=float(rng_rb4.uniform(0.74, 0.96)), length=len_rb4,
                    base_angle_rad=-0.5 * math.pi + math.radians(float(rng_rb4.uniform(-20.0, 16.0))),
                    rest_droop_rad=math.radians(float(rng_rb4.uniform(-34.0, 32.0))),
                    t_sec=t_w3a, n_segments=7, stiffness=float(rng_rb4.uniform(0.86, 1.14)),
                    gust_settle=0.0, width_base=wid_rb4, blade_seed=float(rbi4) * 2.13,
                    x_span=float(W), wind_amp=0.25, flat_brush_fullness=0.85,
                )
                _s03a_m._draw_cantilever_ribbon_blade(
                    out, pose_rb4,
                    c_root=_s03a_m._C_MOSS_MID, c_under=_s03a_m._C_SAGE_LO,
                    c_mid=_s03a_m._C_CREST_OCHRE, c_sun=_s03a_m._C_CREST_STRAW, c_edge=_s03a_m._C_SUN_EDGE,
                    alpha=0.82 * float(strength), blade_seed=float(rbi4) * 2.13,
                    sun_boost=0.80, edge_strength=0.34, face_excl_mask=face_guard, plane_bias=0.20,
                )

    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out


def sculpt_backlit_cloud_plume_and_hand_rim(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 0.92,
    seed: int = 20250501,
    frame_idx: int = 0,
    arrival_gust: float = 0.0,
    override_mask_out: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 11: Volumetric cumulus cloud-plume impasto & backlit finger-silhouette rim integration (`05-04b`).

    1. Isolates the bright diagonal-vertical cloud plume (and upper sky clouds, strictly excluding the
       raised hand and bottom white shirt cuff) and fits its natural diagonal-vertical ascent axis.
    2. Carves layered warm-cream / pale-ochre sunlit cloud crowns, cool slate-periwinkle volumetric
       billow shadows, and sweeping upward hog-bristle / palette-knife impasto texture along the
       plume's ascent, matching `05-02`'s sculpted cumulus richness.
    3. When the backlit raised hand is in frame, refines the warm golden-ivory backlit finger-silhouette
       rim glow and delicate atmospheric light wrap along the finger edges without losing crisp hand
       silhouette readability or dorsal gouache skin brushwork.
    Strictly deterministic & locked on-2s (`frame_idx // 2`), zero forbidden colors.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    out = canvas.copy()
    h_out = height_buf.copy()

    r_ch = ref_img[..., 0]
    g_ch = ref_img[..., 1]
    b_ch = ref_img[..., 2]
    luma = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).astype(np.float32)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 1. Round 8: Dynamically detect backlit raised hand silhouette from current-frame pixels
    #    (ZERO hardcoded static Y/box coordinates so rising fingertips above 0.16*H never get clipped,
    #     while peach-skin R-G > 0.042 cleanly separates skin from warm-cream cumulus cloud plumes!)
    hand_core_cand = (
        (r_ch > g_ch + 0.042)
        & (r_ch > b_ch + 0.062)
        & (b_ch > 0.34)
        & (luma > 0.38)
        & (luma < 0.87)
    )
    hand_mask = np.zeros((H, W), dtype=bool)
    min_hand_px = max(150, int(0.008 * H * W))
    if int(hand_core_cand.sum()) >= min_hand_px:
        hand_bridge = (_gauss_f32(hand_core_cand.astype(np.float32), sigma=max(1.0, 1.4 * s)) > 0.32) | hand_core_cand
        hand_core = _largest_component_mask(hand_bridge, ds=2 if H >= 360 else 1) & hand_core_cand
        if int(hand_core.sum()) >= min_hand_px:
            # Hysteresis growth into bright backlit fingertip & outer finger-edge skin pixels directly
            # adjacent to hand_core (bounded to a tight halo so touching cloud plumes are NEVER absorbed!)
            hand_halo = _gauss_f32(hand_core.astype(np.float32), sigma=max(3.0, 5.5 * s)) > 0.04
            hand_tip_cand = (
                hand_halo
                & (r_ch > g_ch + 0.016)
                & (r_ch > b_ch + 0.036)
                & (b_ch > 0.33)
                & (luma > 0.38)
                & (luma < 0.94)
                & (b_ch <= r_ch - 0.024)
            )
            tip_union = hand_core | hand_tip_cand
            tip_bridge = (_gauss_f32(tip_union.astype(np.float32), sigma=max(0.8, 1.2 * s)) > 0.25) | tip_union
            hand_grown = _connected_from_seed(tip_bridge, hand_core, ds=1 if H < 360 else 2) & tip_union
            hand_mask = hand_core | hand_grown

    # 2. Round 8: Dynamically derive white shirt cuff mask from current-frame hand_mask
    #    (ZERO hardcoded static yy > 0.82*H box! Follows the rising wrist seam at ANY height so
    #     cloud_plume NEVER paints a warm yellow-cream horizontal band across the white shirt cuff!)
    is_cuff_zone = np.zeros((H, W), dtype=bool)
    if np.any(hand_mask):
        hy_hm, hx_hm = np.where(hand_mask)
        wy_band = float(np.percentile(hy_hm, 80))
        wrist_xs = hx_hm[hy_hm >= wy_band]
        if len(wrist_xs) >= 4:
            wx_min = float(np.percentile(wrist_xs, 4)) - 12.0 * s
            wx_max = float(np.percentile(wrist_xs, 96)) + 12.0 * s
            wy_top = float(np.percentile(hy_hm, 74))
            cuff_cand = (
                (luma > 0.60)
                & (sat < 0.26)
                & (b_ch > g_ch * 0.85)
                & (~hand_mask)
                & (yy >= wy_top - 10.0 * s)
            )
            wrist_dil = _gauss_f32((hand_mask & (yy >= wy_top)).astype(np.float32), sigma=max(2.2, 4.0 * s)) > 0.08
            cuff_seed = cuff_cand & wrist_dil & (xx >= wx_min) & (xx <= wx_max)
            if np.any(cuff_seed):
                cuff_conn = _connected_from_seed(cuff_cand, cuff_seed, ds=1 if H < 360 else 2)
                if int(cuff_conn.sum()) >= max(40, int(0.0015 * H * W)):
                    is_cuff_zone = cuff_conn

    cuff_excl = (
        ((_gauss_f32(is_cuff_zone.astype(np.float32), sigma=max(1.5, 2.5 * s)) > 0.08) | is_cuff_zone)
        if np.any(is_cuff_zone) else is_cuff_zone
    )
    cloud_plume = (
        (luma > 0.72)
        & (sat < 0.24)
        & (b_ch > g_ch * 0.86)
        & (~hand_mask)
        & (~cuff_excl)
    )
    if int(cloud_plume.sum()) < max(120, int(0.004 * H * W)):
        return canvas, height_buf

    cloud_soft_raw = (
        np.clip((luma - 0.67) / 0.11, 0.0, 1.0)
        * np.clip((0.28 - sat) / 0.09, 0.0, 1.0)
        * np.clip((b_ch - g_ch * 0.82) / 0.08, 0.0, 1.0)
        * (~hand_mask).astype(np.float32)
        * (~cuff_excl).astype(np.float32)
    ).astype(np.float32)
    cloud_soft = np.clip(_gauss_f32(cloud_soft_raw, sigma=max(0.85, 1.25 * s)), 0.0, 1.0)
    cloud_soft = np.where(hand_mask | cuff_excl, 0.0, cloud_soft)

    # Fit natural diagonal-vertical ascent axis via 2D PCA on the primary cloud plume component
    plume_bridge = (_gauss_f32(cloud_plume.astype(np.float32), sigma=max(1.2, 2.0 * s)) > 0.28) | cloud_plume
    main_plume = _largest_component_mask(plume_bridge, ds=2 if H >= 360 else 1) & cloud_plume
    if int(main_plume.sum()) >= 80:
        py_m, px_m = np.where(main_plume)
    else:
        py_m, px_m = np.where(cloud_plume)

    cx_p = float(px_m.mean())
    cy_p = float(py_m.mean())
    dx_m = px_m.astype(np.float64) - cx_p
    dy_m = py_m.astype(np.float64) - cy_p
    cxx = float(np.mean(dx_m * dx_m))
    cxy = float(np.mean(dx_m * dy_m))
    cyy = float(np.mean(dy_m * dy_m))
    ang_pca = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    # Ascent unit vector (ex, ey) oriented UPWARD (ey <= 0) along the plume's natural diagonal-vertical rise
    ex, ey = math.cos(ang_pca), math.sin(ang_pca)
    if ey > 0.0:
        ex, ey = -ex, -ey
    # Across-plume normal (nx, ny) oriented toward the anti-sun RIGHT/LOWER side (nx >= 0)
    nx, ny = -ey, ex
    if nx < 0.0:
        nx, ny = -nx, -ny

    s_along_m = dx_m * ex + dy_m * ey
    s_across_m = dx_m * nx + dy_m * ny
    s_min = float(np.percentile(s_along_m, 2))
    s_max = float(np.percentile(s_along_m, 98))
    L_span = max(s_max - s_min, 24.0 * s)
    W_half = max(float(np.percentile(np.abs(s_across_m), 92)), 14.0 * s)

    # Smooth edge gradients on cloud mask to distinguish sunward upper-left crowns from anti-sun right/lower bellies
    plume_f = _gauss_f32(cloud_soft, sigma=max(1.8, 3.4 * s))
    gx_c, gy_c = _sobel_xy(plume_f)
    gmag_c = np.sqrt(gx_c * gx_c + gy_c * gy_c + 1e-8)
    # Outward normal is (-gx_c, -gy_c); sun comes from upper-left (-0.72, -0.69) -> dot = +0.72*gx_c + 0.69*gy_c
    sun_edge = np.clip((0.72 * gx_c + 0.69 * gy_c) / np.maximum(gmag_c, 0.03), -1.0, 1.0)
    edge_band = np.clip(gmag_c / 0.085, 0.0, 1.0)

    # Global plume coordinates & organic volumetric cumulus billows along the diagonal-vertical ascent
    dx_all = xx - float(cx_p)
    dy_all = yy - float(cy_p)
    u_asc = np.clip((dx_all * float(ex) + dy_all * float(ey) - float(s_min)) / float(L_span), 0.0, 1.0)
    v_acr = np.clip((dx_all * float(nx) + dy_all * float(ny)) / float(W_half), -1.4, 1.4)

    # Multi-scale billowing cumulus puffs (carves sculptural cloud domes & cool slate-periwinkle crevices!)
    billow = (
        0.52 * np.sin(u_asc * 14.5 + 1.15 * v_acr + 0.4)
        + 0.30 * np.cos(u_asc * 25.0 - 2.65 * v_acr - 0.7)
        + 0.18 * np.sin(v_acr * 4.8 + u_asc * 8.5 + 1.1)
    ).astype(np.float32)
    tooth_mod = np.clip(0.76 + 0.38 * tooth_buf, 0.36, 1.22).astype(np.float32)

    # Round 21: Bold volumetric cumulus pigments (#FDF8EC blazing lit edges + #95A8CE cool periwinkle-lavender undersides!)
    c_rim_gold   = np.array([0.960, 0.946, 0.892], dtype=np.float32)  # #FDF8EC blazing warm-cream sunlit edge
    c_ochre_crn  = np.array([0.948, 0.916, 0.808], dtype=np.float32)  # warm sunlit gouache cream crown
    c_warm_cream = np.array([0.942, 0.922, 0.864], dtype=np.float32)  # luminous warm-cream cumulus body
    c_soft_peri  = np.array([0.584, 0.659, 0.808], dtype=np.float32)  # #95A8CE cool periwinkle-lavender shadow halftone
    c_peri_shd   = np.array([0.478, 0.560, 0.752], dtype=np.float32)  # rich cool periwinkle-lavender underside shadow
    c_slate_deep = np.array([0.382, 0.464, 0.684], dtype=np.float32)  # deep sculpted periwinkle-slate crevice

    # Volumetric lighting weights inside cloud_plume:
    sun_side = np.where(main_plume, np.clip(0.46 - 0.66 * v_acr + 0.34 * sun_edge * edge_band, 0.0, 1.0),
                        np.clip(0.48 + 0.52 * sun_edge * edge_band + 0.28 * billow, 0.0, 1.0))
    crown_w = np.clip((sun_side - 0.36) / 0.48 + 0.34 * billow + 0.14 * u_asc, 0.0, 1.0)
    shd_w = np.clip((0.58 - sun_side) / 0.50 - 0.36 * billow + 0.16 * (1.0 - u_asc), 0.0, 1.0)
    deep_shd_w = np.clip((shd_w - 0.40) / 0.50, 0.0, 1.0) ** 1.25
    rim_w = np.clip(sun_edge * edge_band * (0.62 + 0.38 * np.clip(billow + 0.5, 0.0, 1.0)), 0.0, 1.0)

    # Compose bold, sculptural warm-cream gouache cloud mass with rich cool periwinkle-lavender shadow undersides
    vol_col = (
        c_warm_cream[None, None, :] * (1.0 - 0.42 * crown_w[..., None])
        + c_ochre_crn[None, None, :] * (0.42 * crown_w[..., None])
    )
    shd_flat = np.clip((shd_w - 0.26) / 0.36, 0.0, 1.0)[..., None]
    vol_col = vol_col * (1.0 - 0.58 * shd_flat) + c_soft_peri[None, None, :] * (0.58 * shd_flat)
    vol_col = vol_col * (1.0 - 0.46 * deep_shd_w[..., None]) + c_peri_shd[None, None, :] * (0.46 * deep_shd_w[..., None])
    vol_col = vol_col * (1.0 - (0.64 * rim_w)[..., None]) + c_rim_gold[None, None, :] * (0.64 * rim_w[..., None])

    # Smoothly blend blocky warm-cream gouache base using soft anti-aliased cloud_soft
    blend_v = np.clip(0.92 * strength, 0.0, 0.95) * cloud_soft
    out = out * (1.0 - blend_v[..., None]) + vol_col * blend_v[..., None]
    ridge_add = (0.34 * np.clip(billow + 0.45, 0.0, 1.0) + 0.38 * rim_w + 0.22 * crown_w) * strength * cloud_soft
    h_out = h_out * (1.0 - 0.68 * cloud_soft) + ridge_add * 0.78

    # 3. Round 21: Sweeping cerulean dry-brush sky strokes behind the billowing plume & hand (strictly sky-only!)
    hold_step = int(frame_idx) // 2
    fg_grass = (g_ch > b_ch + 0.055) & (~hand_mask) & (~cloud_plume)
    sky_guard_raw = (~hand_mask) & (~cuff_excl) & (~fg_grass) & (b_ch > g_ch * 0.80)
    hand_cuff_dil = (
        (_gauss_f32((hand_mask | cuff_excl).astype(np.float32), sigma=max(1.8, 3.0 * s)) > 0.05)
        if np.any(hand_mask | cuff_excl) else np.zeros((H, W), dtype=bool)
    )
    sky_guard_soft = _gauss_f32((sky_guard_raw & (~hand_cuff_dil)).astype(np.float32), sigma=max(0.9, 1.4 * s))
    sky_guard_soft = np.where(hand_mask | cuff_excl | fg_grass, 0.0, sky_guard_soft).astype(np.float32)

    sky_only_soft = sky_guard_soft * np.clip(1.0 - cloud_soft * 1.15, 0.0, 1.0)
    if float(sky_only_soft.mean()) > 0.05:
        rng_sky4 = np.random.default_rng((int(seed) + 21048) & 0xFFFFFFFF)
        sky_brush_c = out.copy()
        sky_brush_h = h_out.copy()
        c_cer_deep = np.array([0.282, 0.505, 0.818], dtype=np.float32)
        c_cer_mid  = np.array([0.368, 0.592, 0.872], dtype=np.float32)
        c_cer_lit  = np.array([0.488, 0.692, 0.914], dtype=np.float32)
        flat_ids_s4 = (0, 3, 4, 7)
        for ski in range(38):
            sx_4 = float(rng_sky4.uniform(0.04, 0.96)) * float(W)
            sy_4 = float(rng_sky4.uniform(0.04, 0.88)) * float(H)
            if sky_only_soft[int(np.clip(round(sy_4), 0, H - 1)), int(np.clip(round(sx_4), 0, W - 1))] < 0.30:
                continue
            ang_s4 = math.radians(float(rng_sky4.uniform(-34.0, -10.0))) + 0.05 * math.sin(float(hold_step) * 0.3 + ski)
            b_a, b_h, b_v = brushes[flat_ids_s4[ski % len(flat_ids_s4)]]
            t_sy = sy_4 / max(float(H), 1.0)
            c_s0 = (c_cer_deep * (1.0 - t_sy) + c_cer_mid * t_sy).astype(np.float32)
            c_s1 = (c_cer_mid * (1.0 - 0.5 * t_sy) + c_cer_lit * (0.5 * t_sy)).astype(np.float32) if (ski % 2 == 0) else c_cer_deep
            _stamp_impasto_dab(
                sky_brush_c, sky_brush_h, ref_img, tooth_buf,
                sx_4, sy_4,
                float(rng_sky4.uniform(86.0, 165.0)) * s,
                float(rng_sky4.uniform(18.0, 38.0)) * s,
                ang_s4, c_s0, c_s1,
                float(rng_sky4.uniform(0.26, 0.44)) * strength,
                0.24 * strength,
                b_a, b_h, b_v, edge_tol=0.88, tooth_strength=0.62,
            )
        out = out * (1.0 - sky_only_soft[..., None]) + sky_brush_c * sky_only_soft[..., None]
        h_out = h_out * (1.0 - sky_only_soft) + sky_brush_h * sky_only_soft

    # 3a. Bold flat-brush gouache dabs inside the diagonal cloud plume
    rng = np.random.default_rng((int(seed) + 11048 + hold_step * 991) & 0xFFFFFFFF)
    ascent_ang = math.atan2(ey, ex)

    plume_canvas = out.copy()
    plume_h = h_out.copy()

    stride = max(9, int(round(13.5 * s)))
    ys_g = np.arange(stride // 2, H, stride)
    xs_g = np.arange(stride // 2, W, stride)
    gy_g, gx_g = np.meshgrid(ys_g, xs_g, indexing="ij")
    fy = gy_g.ravel()
    fx = gx_g.ravel()
    in_pl = cloud_plume[fy, fx]
    fy, fx = fy[in_pl], fx[in_pl]
    flat_ids_p = (3, 7, 0, 4)

    # Layer A: Rich cool periwinkle-lavender under-plane dabs along the anti-sun right/lower billow belly
    for idx_k, (yy_k, xx_k) in enumerate(zip(fy, fx)):
        sw_k = float(shd_w[yy_k, xx_k])
        bv_k = float(billow[yy_k, xx_k])
        if sw_k < 0.30 and (idx_k % 3 != 0):
            continue
        ang_k = ascent_ang + math.radians(float(rng.uniform(-36.0, 36.0))) + 0.24 * bv_k
        b_a, b_h, b_v = brushes[flat_ids_p[(idx_k + 1) % len(flat_ids_p)]]
        c0 = (c_soft_peri * 0.58 + c_peri_shd * 0.42).astype(np.float32)
        c1 = (c_peri_shd * 0.55 + c_slate_deep * 0.45).astype(np.float32) if sw_k > 0.52 else c_soft_peri
        _stamp_impasto_dab(
            plume_canvas, plume_h, ref_img, tooth_buf,
            float(xx_k) + float(rng.uniform(-3.0, 3.0)) * s,
            float(yy_k) + float(rng.uniform(-3.0, 3.0)) * s,
            float(rng.uniform(26.0, 48.0)) * s,
            float(rng.uniform(14.0, 26.0)) * s,
            ang_k, c0, c1,
            float(rng.uniform(0.68, 0.86)) * strength,
            0.78 * strength,
            b_a, b_h, b_v, edge_tol=0.52, tooth_strength=0.24,
        )

    # Layer B: Bold full-opacity warm-cream & #FDF8EC flat-brush gouache crown dabs sculpting billow puffs
    for idx_k, (yy_k, xx_k) in enumerate(zip(fy, fx)):
        sw_k = float(shd_w[yy_k, xx_k])
        cw_k = float(crown_w[yy_k, xx_k])
        bv_k = float(billow[yy_k, xx_k])
        cross_tilt = math.radians(float(rng.choice([-44.0, -24.0, 18.0, 40.0]))) if (idx_k % 2 == 0) else 0.0
        ang_k = ascent_ang + cross_tilt + 0.18 * bv_k + float(rng.uniform(-0.14, 0.14))
        b_a, b_h, b_v = brushes[flat_ids_p[idx_k % len(flat_ids_p)]]
        base_c = out[yy_k, xx_k]
        if sw_k > 0.52:
            c0 = (base_c * 0.28 + c_soft_peri * 0.72).astype(np.float32)
            c1 = (base_c * 0.30 + c_warm_cream * 0.70).astype(np.float32)
            h_m = 0.78 * strength
            alp_k = 0.78 * strength
        elif cw_k > 0.38:
            c0 = (base_c * 0.18 + c_warm_cream * 0.82).astype(np.float32)
            c1 = (base_c * 0.16 + c_rim_gold * 0.84).astype(np.float32)
            h_m = 0.96 * strength
            alp_k = 0.90 * strength
        else:
            c0 = (base_c * 0.24 + c_warm_cream * 0.76).astype(np.float32)
            c1 = (base_c * 0.24 + c_ochre_crn * 0.76).astype(np.float32)
            h_m = 0.84 * strength
            alp_k = 0.84 * strength
        _stamp_impasto_dab(
            plume_canvas, plume_h, ref_img, tooth_buf,
            float(xx_k) + float(rng.uniform(-2.5, 2.5)) * s,
            float(yy_k) + float(rng.uniform(-2.5, 2.5)) * s,
            float(rng.uniform(26.0, 50.0)) * s,
            float(rng.uniform(12.0, 24.0)) * s,
            ang_k, c0, c1,
            alp_k, h_m,
            b_a, b_h, b_v, edge_tol=0.52, tooth_strength=0.24,
        )

    out = out * (1.0 - cloud_soft[..., None]) + plume_canvas * cloud_soft[..., None]
    h_out = h_out * (1.0 - cloud_soft) + plume_h * cloud_soft

    # 3b. Round 22: Cohesive, rounded-blocky warm-cream flat-brush cumulus lobes along the diagonal plume
    #     - Closes tiny detached speckle gaps along the lower-right tail via smooth morphological bridging
    #     - Replaces ragged upward-spiking top wisps with fuller rounded-blocky warm-cream (#FDF8EC lit +
    #       #95A8CE cool periwinkle shadow plane) cumulus domes, strictly sky-only via sky_guard_soft!
    plume_bridge_fill = np.clip(
        (_gauss_f32(cloud_soft, sigma=max(2.6, 4.4 * s)) - 0.16) / 0.34,
        0.0, 1.0,
    ) * sky_guard_soft
    tail_fill_w = np.clip(plume_bridge_fill * np.clip(1.0 - cloud_soft, 0.0, 1.0) * (0.86 * strength), 0.0, 0.88)
    tail_col = (c_warm_cream[None, None, :] * 0.68 + c_soft_peri[None, None, :] * 0.32).astype(np.float32)
    out = out * (1.0 - tail_fill_w[..., None]) + tail_col * tail_fill_w[..., None]

    billow_canvas = out.copy()
    billow_h = h_out.copy()
    rng_bil = np.random.default_rng((int(seed) + 11049 + hold_step * 373) & 0xFFFFFFFF)
    # Cohesive overlapping rounded-blocky cumulus lobes tightly anchored along the plume spine (zero detached islands!)
    lobe_specs = []
    # Lower-right tail bridge lobes (u in 0.05..0.38) + mid-plume billowing lobes (0.38..0.82) + rounded crown lobes (0.82..0.98)
    for bi in range(28):
        u_b = 0.05 + 0.93 * (float(bi) / 27.0)
        side_b = -1.0 if (bi % 2 == 0) else 1.0
        # Fuller rounded crown near top, tighter cohesive bridge along lower-right tail
        if u_b < 0.36:
            lat_frac = side_b * (0.28 + 0.36 * float(rng_bil.uniform(0.0, 1.0)))
            rx_l = float(rng_bil.uniform(22.0, 34.0)) * s
            ry_l = float(rng_bil.uniform(16.0, 26.0)) * s
        elif u_b > 0.78:
            # Rounded-blocky cumulus crown domes (no upward-spiking wisps!)
            lat_frac = side_b * (0.22 + 0.48 * float(rng_bil.uniform(0.0, 1.0)))
            rx_l = float(rng_bil.uniform(28.0, 42.0)) * s
            ry_l = float(rng_bil.uniform(24.0, 36.0)) * s
        else:
            lat_frac = side_b * (0.42 + 0.44 * float(rng_bil.uniform(0.0, 1.0)))
            rx_l = float(rng_bil.uniform(28.0, 44.0)) * s
            ry_l = float(rng_bil.uniform(20.0, 32.0)) * s
        s_along_b = float(s_min) + u_b * float(L_span)
        bx_p = float(cx_p) + s_along_b * float(ex) + lat_frac * float(W_half) * float(nx)
        by_p = float(cy_p) + s_along_b * float(ey) + lat_frac * float(W_half) * float(ny)
        lobe_specs.append((bx_p, by_p, rx_l, ry_l, side_b, u_b, bi))

    # Add 3 cohesive rounded-blocky crown cap puffs right at the top tip (u ~ 0.92..1.00)
    for ci_top, (du_t, dl_t, rxt, ryt) in enumerate(((0.94, -0.18, 36.0, 30.0), (0.98, 0.08, 34.0, 28.0), (0.90, 0.34, 32.0, 26.0))):
        s_along_t = float(s_min) + du_t * float(L_span)
        bx_t = float(cx_p) + s_along_t * float(ex) + dl_t * float(W_half) * float(nx)
        by_t = float(cy_p) + s_along_t * float(ey) + dl_t * float(W_half) * float(ny)
        lobe_specs.append((bx_t, by_t, rxt * s, ryt * s, -1.0 if dl_t <= 0.1 else 1.0, du_t, 28 + ci_top))

    for bx_p, by_p, rx_l, ry_l, side_b, u_b, bi in lobe_specs:
        if bx_p < 4.0 * s or bx_p > W - 4.0 * s or by_p < 4.0 * s or by_p > H - 4.0 * s:
            continue
        ibx, iby = int(np.clip(round(bx_p), 0, W - 1)), int(np.clip(round(by_p), 0, H - 1))
        if sky_guard_soft[iby, ibx] < 0.30:
            continue
        # Rounded-blocky superellipse (p=2.55) flat-brush cumulus lobe (cohesive, never spiky!)
        pad_l = int(math.ceil(max(rx_l, ry_l) * 1.25)) + 2
        ly0 = max(0, int(round(by_p)) - pad_l)
        ly1 = min(H, int(round(by_p)) + pad_l + 1)
        lx0 = max(0, int(round(bx_p)) - pad_l)
        lx1 = min(W, int(round(bx_p)) + pad_l + 1)
        if ly1 <= ly0 or lx1 <= lx0:
            continue
        yy_l, xx_l = np.mgrid[ly0:ly1, lx0:lx1].astype(np.float32)
        ang_l = ascent_ang + math.radians(side_b * 18.0)
        ca_l, sa_l = math.cos(ang_l), math.sin(ang_l)
        dx_l = xx_l - float(bx_p)
        dy_l = yy_l - float(by_p)
        u_l = (dx_l * ca_l + dy_l * sa_l) / max(rx_l, 1.0)
        v_l = (-dx_l * sa_l + dy_l * ca_l) / max(ry_l, 1.0)
        r_sup = np.power(np.power(np.abs(u_l), 2.55) + np.power(np.abs(v_l), 2.55) + 1e-8, 1.0 / 2.55)
        tooth_l = tooth_buf[ly0:ly1, lx0:lx1]
        a_l = np.clip((1.02 - r_sup + 0.06 * (tooth_l - 0.5)) / 0.16, 0.0, 1.0).astype(np.float32)
        a_l = a_l * sky_guard_soft[ly0:ly1, lx0:lx1] * (0.88 * strength)
        if float(a_l.max()) < 0.02:
            continue
        # Anti-sun right/lower cool periwinkle shadow plane (#95A8CE) + blazing warm-cream lit crown (#FDF8EC)
        sh_t = np.clip((0.55 * v_l + 0.35 * (1.0 if side_b > 0 else -0.35) + 0.25), 0.0, 1.0)[..., None]
        lit_col = c_rim_gold if (side_b < 0.0 or u_b > 0.72) else c_warm_cream
        shd_col = c_soft_peri if (side_b < 0.0 or u_b > 0.72) else (0.65 * c_soft_peri + 0.35 * c_peri_shd).astype(np.float32)
        lobe_col = lit_col[None, None, :] * (1.0 - 0.62 * sh_t) + shd_col[None, None, :] * (0.62 * sh_t)
        patch_b = billow_canvas[ly0:ly1, lx0:lx1]
        patch_b[:] = patch_b * (1.0 - a_l[..., None]) + lobe_col * a_l[..., None]
        billow_h[ly0:ly1, lx0:lx1] = billow_h[ly0:ly1, lx0:lx1] + a_l * (0.48 * strength)

    # Softly blend cohesive rounded-blocky lobes strictly through sky_guard_soft (100% zero hand/cuff/grass bleed!)
    out = out * (1.0 - sky_guard_soft[..., None]) + billow_canvas * sky_guard_soft[..., None]
    h_out = h_out * (1.0 - sky_guard_soft) + billow_h * sky_guard_soft

    # 3b-ii. Round 15: Soften & resculpt `05-04b`'s upper-right corner cloud edge into the same crisp
    #        superellipse (`p=2.7`) rounded-blocky warm-cream gouache puff silhouette used across the other 7 shots!
    ur_cloud = cloud_plume & (xx > 0.70 * float(W)) & (yy < 0.48 * float(H))
    if int(ur_cloud.sum()) >= max(80, int(0.002 * H * W)):
        uy_ur, ux_ur = np.where(ur_cloud)
        x0_ur, x1_ur = float(np.percentile(ux_ur, 2)), float(np.percentile(ux_ur, 98))
        y0_ur, y1_ur = float(np.percentile(uy_ur, 2)), float(np.percentile(uy_ur, 98))
        cx_ur = 0.5 * (x0_ur + x1_ur) + 0.08 * (x1_ur - x0_ur)
        cy_ur = 0.5 * (y0_ur + y1_ur) - 0.06 * (y1_ur - y0_ur)
        rx_ur = max(22.0 * s, 0.58 * (x1_ur - x0_ur))
        ry_ur = max(24.0 * s, 0.54 * (y1_ur - y0_ur))

        # Inpaint jagged baseline edge halo of upper-right corner cloud back into clean cerulean sky
        ur_dil = _gauss_f32(ur_cloud.astype(np.float32), sigma=max(2.4, 3.8 * s))
        ur_inp = np.clip((ur_dil - 0.025) / 0.14, 0.0, 1.0) * (~fg_grass).astype(np.float32) * (~hand_mask).astype(np.float32) * (~cuff_excl).astype(np.float32)
        ur_sky_valid = (
            np.clip(1.0 - np.clip(ur_dil * 3.8, 0.0, 1.0), 0.0, 1.0)
            * ((b_ch > g_ch + 0.075) & (out[..., 2] > out[..., 1] + 0.060)).astype(np.float32)
            * (~fg_grass).astype(np.float32)
            * (~hand_mask).astype(np.float32)
            * (~cloud_plume).astype(np.float32)
        )
        sig_ur = max(14.0, 24.0 * s)
        den_ur = _gauss_f32(ur_sky_valid, sigma=sig_ur)
        num_ur = _gauss_f32(out * ur_sky_valid[..., None], sigma=sig_ur)
        ur_fill = num_ur / np.maximum(den_ur[..., None], 1e-4)
        open_ur = ur_sky_valid > 0.5
        sky_med_ur = np.median(out[open_ur], axis=0).astype(np.float32) if np.any(open_ur) else np.array([0.44, 0.63, 0.87], dtype=np.float32)
        w_ur = np.clip(den_ur / 0.12, 0.0, 1.0)[..., None]
        ur_fill = ur_fill * w_ur + sky_med_ur[None, None, :] * (1.0 - w_ur)
        ur_fill = np.clip(ur_fill * (1.0 + 0.014 * tooth_buf[..., None]), 0.038, 0.955).astype(np.float32)
        ur_inp_a = (ur_inp * np.clip(strength * 1.05, 0.0, 1.0))[..., None]
        out = out * (1.0 - ur_inp_a) + ur_fill * ur_inp_a
        h_out = h_out * (1.0 - ur_inp * 0.65 * strength)

        bx0_ur = max(0, int(math.floor(cx_ur - rx_ur * 1.35)) - 4)
        bx1_ur = min(W, int(math.ceil(cx_ur + rx_ur * 1.35)) + 4)
        by0_ur = max(0, int(math.floor(cy_ur - ry_ur * 1.35)) - 4)
        by1_ur = min(H, int(math.ceil(cy_ur + ry_ur * 1.25)) + 4)
        if bx1_ur > bx0_ur + 2 and by1_ur > by0_ur + 2:
            yy_ur, xx_ur = np.mgrid[by0_ur:by1_ur, bx0_ur:bx1_ur].astype(np.float32)
            lu_ur = (xx_ur - float(cx_ur)) / float(rx_ur)
            lv_ur = (yy_ur - float(cy_ur)) / float(ry_ur)
            tooth_ur = (
                0.50 * np.sin(lu_ur * 48.0 + lv_ur * 34.0 + 1.2)
                + 0.32 * np.cos(lu_ur * 96.0 - lv_ur * 64.0 + 0.5)
                + 0.18 * np.sin(lu_ur * 164.0 + lv_ur * 102.0 - 0.8)
            ).astype(np.float32)
            wob_ur = (
                0.60 * np.sin(lu_ur * 8.5 + lv_ur * 6.5 + 1.5)
                + 0.40 * np.cos(lu_ur * 14.5 - lv_ur * 9.5 - 0.7)
            ).astype(np.float32)
            # Chunky rounded-blocky warm-cream gouache puffs hugging the upper-right corner cloud silhouette
            ur_puffs = [
                (-0.18, -0.52, 0.52, 0.54, True),   # Upper-left sunlit crown dome
                (-0.08, -0.04, 0.54, 0.46, True),   # Mid chunky dome
                (+0.18, +0.34, 0.48, 0.44, False),  # Lower rounded billow lobe
                (+0.36, -0.34, 0.58, 0.56, False),  # Upper-right anchor mass
                (+0.02, +0.58, 0.42, 0.34, False),  # Rounded bottom puff tip
            ]
            sdf_ur = np.full(lu_ur.shape, 1e3, dtype=np.float32)
            crn_ur = np.zeros(lu_ur.shape, dtype=np.float32)
            for (pu_t, pv_t, ru_t, rv_t, is_h) in ur_puffs:
                ux_t = (lu_ur - pu_t) / ru_t
                uy_t = (lv_ur - pv_t) / rv_t
                d_t = (np.abs(ux_t) ** 2.7 + np.abs(uy_t) ** 2.7) ** (1.0 / 2.7) - 1.0
                d_t = d_t + (wob_ur * 0.025 + tooth_ur * 0.009)
                sdf_ur = np.minimum(sdf_ur, d_t)
                in_d = np.clip((0.05 - d_t) / 0.16, 0.0, 1.0)
                if is_h:
                    sun_f = np.clip(0.58 - 0.55 * ux_t - 0.45 * uy_t, 0.0, 1.0)
                    crn_ur = np.maximum(crn_ur, in_d * (sun_f ** 1.25))

            edge_w_ur = max(0.032, 2.2 / max(float(rx_ur), 14.0))
            a_ur = np.clip((0.0 - sdf_ur) / edge_w_ur + 0.5, 0.0, 1.0)
            a_ur = (a_ur * a_ur * (3.0 - 2.0 * a_ur)).astype(np.float32)
            a_ur = a_ur * (~fg_grass[by0_ur:by1_ur, bx0_ur:bx1_ur]).astype(np.float32) * (~hand_mask[by0_ur:by1_ur, bx0_ur:bx1_ur]).astype(np.float32)

            sh_ur = np.clip(0.52 + 0.44 * lu_ur + 0.36 * lv_ur, 0.0, 1.0)
            sh_st_ur = np.clip((sh_ur - 0.56) / 0.30, 0.0, 1.0)
            sh_st_ur = sh_st_ur * sh_st_ur * (3.0 - 2.0 * sh_st_ur)
            cw_ur = np.clip((crn_ur - 0.30) / 0.34, 0.0, 1.0)[..., None]
            c_ur_b = c_warm_cream[None, None, :] * (1.0 - cw_ur) + c_ochre_crn[None, None, :] * cw_ur
            c_ur_f = c_ur_b * (1.0 - 0.42 * sh_st_ur[..., None]) + c_soft_peri[None, None, :] * (0.42 * sh_st_ur[..., None])
            c_ur_f = np.clip(c_ur_f * (1.0 + 0.015 * tooth_ur[..., None]), 0.04, 0.955).astype(np.float32)

            a_ur_eff = (a_ur * min(0.98, 1.04 * strength))[..., None]
            roi_ur = out[by0_ur:by1_ur, bx0_ur:bx1_ur]
            out[by0_ur:by1_ur, bx0_ur:bx1_ur] = roi_ur * (1.0 - a_ur_eff) + c_ur_f * a_ur_eff
            h_out[by0_ur:by1_ur, bx0_ur:bx1_ur] = h_out[by0_ur:by1_ur, bx0_ur:bx1_ur] * (1.0 - 0.55 * a_ur * strength) + (0.34 * a_ur * strength)
            if override_mask_out is not None:
                override_mask_out[:] = np.maximum(override_mask_out, ur_inp * np.clip(strength * 1.05, 0.0, 1.0))
                override_mask_out[by0_ur:by1_ur, bx0_ur:bx1_ur] = np.maximum(
                    override_mask_out[by0_ur:by1_ur, bx0_ur:bx1_ur],
                    a_ur * np.clip(strength * 1.06, 0.0, 1.0),
                )

    # 3c. Round 14 + Round 15: Upgrade `05-04b` framing foreground grass from straight spiky V-triangles to
    #     3 tiers of graceful multi-segment curved tapering organic gouache grass blades
    #     (warm golden-ochre backlit sunlit rims + deep olive-moss undersides, gently swaying on-2s,
    #      plus Cut 3 arrival outward grass-parting gust), strictly protecting the dynamic per-frame
    #     `_connected_from_seed` hand_mask, fingertips, white shirt cuff, and billowing cloud plume!
    has_flank_framing = (
        (float((fg_grass & (yy < 0.66 * H)).mean()) > 0.002)
        or (float(((~fg_grass) & (yy > 0.70 * H) & (xx > 0.38 * W) & (xx < 0.62 * W)).mean()) > 0.010)
    )
    if has_flank_framing and int(fg_grass.sum()) >= max(160, int(0.03 * H * W)):
        import upward_grass_and_props as _ugp

        # Strictly protect hero hand, fingertips, and white shirt cuff (ZERO grass overlap or bleed!)
        hero_hard = hand_mask | is_cuff_zone
        hero_protect_soft = np.clip(
            _gauss_f32((hand_mask | cuff_excl).astype(np.float32), sigma=max(1.4, 2.2 * s)) * 1.45,
            0.0, 1.0,
        )
        hero_protect_soft = np.where(hero_hard, 1.0, hero_protect_soft).astype(np.float32)
        allow_grass = (1.0 - hero_protect_soft).astype(np.float32)

        # Step 1 (Round 15): Cleanly inpaint old straight V-triangle baseline grass AND any greenish
        #         impasto bleed back into clean open cerulean sky sampled slightly higher up
        #         (eliminating the faint blue-green ghost haze below the diagonal cloud plume!)
        u_x4 = xx / max(float(W - 1), 1.0)
        v_y4 = yy / max(float(H - 1), 1.0)
        flank_4 = np.abs(u_x4 - 0.50) * 2.0
        horseshoe_4 = (v_y4 > (0.56 - 0.46 * np.power(flank_4, 1.10)))
        out_greenish_4 = (
            (out[..., 1] > out[..., 2] - 0.030)
            & (out[..., 1] > out[..., 0] * 0.88)
            & horseshoe_4
        )
        grass_raw_4 = (
            fg_grass
            | ((g_ch > b_ch + 0.022) & (luma < 0.86) & horseshoe_4)
            | out_greenish_4
        ) & (~hero_hard) & (~cloud_plume)
        grass_dil_4 = _gauss_f32(grass_raw_4.astype(np.float32), sigma=max(2.2, 3.6 * s))
        inpaint_m4 = np.clip((grass_dil_4 - 0.018) / 0.12, 0.0, 1.0) * horseshoe_4.astype(np.float32) * allow_grass
        # Strictly sample ONLY clean cerulean open sky (blue clearly above green in BOTH ref_img & out,
        # and excluding the lower grass-bleed belt v_y4 >= 0.66 in the bottom-center corridor!)
        is_clean_cerulean_4 = (
            (b_ch > g_ch + 0.075)
            & (out[..., 2] > out[..., 1] + 0.065)
            & (~hero_hard)
            & (~cuff_excl)
            & (~cloud_plume)
            & (v_y4 < 0.66)
        )
        sky_valid_4 = (
            np.clip(1.0 - np.clip(grass_dil_4 * 4.2, 0.0, 1.0), 0.0, 1.0)
            * is_clean_cerulean_4.astype(np.float32)
        )
        sig_f4 = max(14.0, 26.0 * s)
        sig_b4 = max(38.0, 72.0 * s)
        den_f4 = _gauss_f32(sky_valid_4, sigma=sig_f4)
        den_b4 = _gauss_f32(sky_valid_4, sigma=sig_b4)
        num_f4 = _gauss_f32(out * sky_valid_4[..., None], sigma=sig_f4)
        num_b4 = _gauss_f32(out * sky_valid_4[..., None], sigma=sig_b4)
        fill_f4 = num_f4 / np.maximum(den_f4[..., None], 1e-4)
        fill_b4 = num_b4 / np.maximum(den_b4[..., None], 1e-4)
        open_sky_4 = (sky_valid_4 > 0.5) & (v_y4 > 0.16) & (v_y4 < 0.62)
        if np.any(open_sky_4):
            sky_med_4 = np.median(out[open_sky_4], axis=0).astype(np.float32)
        else:
            sky_med_4 = np.array([0.44, 0.63, 0.87], dtype=np.float32)
        w_f4 = np.clip(den_f4 / 0.16, 0.0, 1.0)[..., None]
        w_b4 = np.clip(den_b4 / 0.05, 0.0, 1.0)[..., None]
        sky_fill_4 = fill_f4 * w_f4 + (fill_b4 * w_b4 + sky_med_4[None, None, :] * (1.0 - w_b4)) * (1.0 - w_f4)
        # In the bottom-center zone below the plume, reinforce clean upper cerulean sky sample (zero green ghost!)
        bot_ctr_w = (
            np.clip((v_y4 - 0.62) / 0.18, 0.0, 1.0)
            * np.clip(1.0 - np.abs(u_x4 - 0.50) / 0.34, 0.0, 1.0)
        ).astype(np.float32)[..., None]
        sky_fill_4 = sky_fill_4 * (1.0 - 0.58 * bot_ctr_w) + sky_med_4[None, None, :] * (0.58 * bot_ctr_w)
        sky_fill_4 = np.clip(sky_fill_4 * (1.0 + 0.016 * tooth_buf[..., None]), 0.038, 0.955).astype(np.float32)
        inpaint_full_4 = np.clip(inpaint_m4 * 1.15, 0.0, 1.0).astype(np.float32)
        inp_a4 = (inpaint_full_4 * np.clip(strength * 1.08, 0.0, 1.0))[..., None]
        out = out * (1.0 - inp_a4) + sky_fill_4 * inp_a4
        h_out = h_out * (1.0 - inpaint_full_4 * 0.78 * strength)

        # Step 2 (Round 21): Paint 3 heavy-weight depth tiers matching Round 20's 05-03a boldness:
        # blazing sunlit golden-ochre edges (#E8CA52) against deep lush olive-moss undersides (#26421E)!
        c_g_deep  = np.array([0.149, 0.259, 0.118], dtype=np.float32)  # #26421E deep lush olive-moss underside
        c_g_mid   = np.array([0.278, 0.432, 0.168], dtype=np.float32)  # rich lush forest-olive midtone
        c_g_lit   = np.array([0.585, 0.688, 0.245], dtype=np.float32)  # radiant sunlit golden-sage blade
        c_g_ochre = np.array([0.910, 0.792, 0.322], dtype=np.float32)  # #E8CA52 blazing sunlit golden-ochre edge
        c_g_tip   = np.array([0.948, 0.875, 0.495], dtype=np.float32)  # luminous sunlit golden tip catchlight

        t_breeze_4 = float(hold_step) / 12.0
        ag = float(np.clip(arrival_gust, 0.0, 1.0))
        blade_canvas_4 = out.copy()
        rng_g4 = np.random.default_rng((int(seed) ^ 0x140504B) & 0xFFFFFFFF)

        # Open center framing so raised hand, fingertips, white cuff & billowing cloud plume breathe cleanly!
        # Cut 3 arrival_gust parts blades outward on t+0..t+5 for crisp kinetic arrival momentum.
        ocx_4, ocy_4 = 0.500 * W, 0.425 * H
        part_exp_4 = 1.0 + 0.11 * ag
        base_rx_4 = 0.370 * W * part_exp_4
        base_ry_4 = 0.405 * H * part_exp_4

        def _border_root_4(cos_t: float, sin_t: float, margin_f: float):
            tx_h = ((W - ocx_4) / cos_t) if cos_t > 1e-4 else ((-ocx_4 / cos_t) if cos_t < -1e-4 else 1e9)
            ty_h = ((H - ocy_4) / sin_t) if sin_t > 1e-4 else ((-ocy_4 / sin_t) if sin_t < -1e-4 else 1e9)
            d_r = min(max(tx_h, 10.0), max(ty_h, 10.0)) + margin_f * W
            return ocx_4 + cos_t * d_r, ocy_4 + sin_t * d_r

        # Continuous horseshoe perimeter from right flank -> bottom -> left flank (Round 21 heavy-weight stalks!)
        th_start_4 = math.radians(-22.0)
        th_span_4 = math.radians(224.0)
        tiers_4 = [
            # (n_clumps, n_sub, hw_r_f, hw_t_f, reach_m, body_col, rim_col, tip_col, sag_lo, sag_hi, multi_seg)
            (36, 3, 0.0076, 0.00085, 0.88, c_g_lit,  c_g_ochre, c_g_tip, 0.16, 0.28, False),
            (34, 3, 0.0135, 0.00120, 0.96, c_g_mid,  c_g_ochre, c_g_tip, 0.18, 0.31, True),
            (32, 2, 0.0205, 0.00165, 1.04, c_g_deep, c_g_ochre, c_g_tip, 0.16, 0.29, True),
        ]

        for t_idx, (n_cl, n_sub, hw_rf, hw_tf, reach_m, col_b, col_r, col_t, s_lo, s_hi, use_mseg) in enumerate(tiers_4):
            for ci in range(n_cl):
                u_c = (ci + float(rng_g4.uniform(0.14, 0.86))) / float(n_cl)
                th_b = th_start_4 + th_span_4 * u_c
                ct_b, st_b = math.cos(th_b), math.sin(th_b)
                rx_r, ry_r = _border_root_4(ct_b, st_b, float(rng_g4.uniform(0.032, 0.075)))

                # Keep bottom-center wrist/cuff corridor slightly lower so blades frame cleanly beside cuff!
                mod_4 = (
                    1.00
                    - 0.05 * st_b
                    + 0.085 * math.cos(4.0 * th_b + 0.55)
                    + 0.058 * math.sin(7.0 * th_b - 0.85)
                )
                if st_b > 0.72 and abs(ct_b) < 0.34:
                    mod_4 *= 1.18  # push bottom-center tips slightly lower around wrist/cuff
                if st_b < -0.05:
                    mod_4 *= (1.0 + 0.16 * min(1.0, (-st_b - 0.05) / 0.30))
                op_rx = base_rx_4 * mod_4
                op_ry = base_ry_4 * mod_4

                # Coherent on-2s breeze + Cut 3 arrival outward parting impulse
                x_w = ct_b * 1.35 + st_b * 0.35
                gust_4 = (
                    0.30 * math.sin(3.10 * t_breeze_4 - 2.15 * x_w + 0.21 * ci)
                    + 0.18 * math.cos(4.85 * t_breeze_4 - 3.20 * x_w + 0.70)
                ) * (1.0 + 0.85 * ag)

                if ct_b > 0.18:
                    curve_sgn = -1.0 if ((ci % 5) != 0) else 0.75
                elif ct_b < -0.18:
                    curve_sgn = +1.0 if ((ci % 5) != 0) else -0.75
                else:
                    curve_sgn = +1.0 if ((ci % 2) == 0) else -1.0

                for bi in range(n_sub):
                    fan_off = (bi - 0.5 * (n_sub - 1)) * float(rng_g4.uniform(0.028, 0.058))
                    th_i = th_b + fan_off
                    len_j = float(rng_g4.uniform(0.84, 1.16))
                    tx_0 = ocx_4 + math.cos(th_i) * (op_rx * reach_m * len_j)
                    ty_0 = ocy_4 + math.sin(th_i) * (op_ry * reach_m * len_j)
                    r_lat = (bi - 0.5 * (n_sub - 1)) * hw_rf * W * 0.90
                    x0_b = rx_r - st_b * r_lat
                    y0_b = ry_r + ct_b * r_lat

                    # Outward arrival sway + gentle harmonic breeze
                    out_sway = (0.14 * ag * (1.0 if ct_b >= 0.0 else -1.0))
                    sw_a = (gust_4 + 0.12 * math.sin(4.1 * t_breeze_4 + 0.4 * bi + 0.18 * ci)) * 0.11 + out_sway
                    cs_w, sn_w = math.cos(sw_a), math.sin(sw_a)
                    vx_b, vy_b = tx_0 - x0_b, ty_0 - y0_b
                    x1_b = x0_b + vx_b * cs_w - vy_b * sn_w
                    y1_b = y0_b + vx_b * sn_w + vy_b * cs_w
                    L_b = math.hypot(x1_b - x0_b, y1_b - y0_b)
                    if L_b < 8.0:
                        continue

                    sag_mag = float(rng_g4.uniform(s_lo, s_hi))
                    sag_b = (curve_sgn * sag_mag + 0.045 * gust_4) * L_b
                    w_j = float(rng_g4.uniform(0.74, 1.18))
                    hw_r = hw_rf * W * w_j
                    hw_t = hw_tf * W * float(rng_g4.uniform(0.80, 1.15))

                    c_b_j = np.clip(col_b * float(rng_g4.uniform(0.92, 1.08)), 0.042, 0.93).astype(np.float32)
                    has_rim = (bi == 0) or ((ci + bi) % 2 == 0)
                    rim_c = col_r if has_rim else None

                    if use_mseg and L_b > 28.0 * s:
                        tx_u, ty_u = (x1_b - x0_b) / L_b, (y1_b - y0_b) / L_b
                        nx_u, ny_u = -ty_u, tx_u
                        u_j = 0.58
                        sag_at_j = 4.0 * sag_b * u_j * (1.0 - u_j)
                        xj = x0_b + (x1_b - x0_b) * u_j + nx_u * sag_at_j
                        yj = y0_b + (y1_b - y0_b) * u_j + ny_u * sag_at_j
                        hw_mid = hw_r * 0.46 + hw_t * 0.54
                        _ugp._draw_tapered_blade(
                            blade_canvas_4, x0_b, y0_b, xj, yj, sag_b * 0.34,
                            hw_r, hw_mid, None, c_b_j,
                            col_rim=rim_c, alpha=0.98,
                        )
                        tip_droop_x = x1_b + nx_u * (curve_sgn * 0.06 * L_b)
                        tip_droop_y = y1_b + ny_u * (curve_sgn * 0.06 * L_b) + (5.5 * s)
                        c_upper = (0.68 * c_b_j + 0.32 * c_g_lit).astype(np.float32)
                        _ugp._draw_tapered_blade(
                            blade_canvas_4, xj, yj, tip_droop_x, tip_droop_y, sag_b * 0.28,
                            hw_mid * 1.04, hw_t, None, c_upper,
                            col_rim=(col_t if has_rim else col_r), alpha=0.96,
                        )
                    else:
                        _ugp._draw_tapered_blade(
                            blade_canvas_4, x0_b, y0_b, x1_b, y1_b, sag_b,
                            hw_r, hw_t, None, c_b_j,
                            col_rim=rim_c, alpha=0.96,
                        )

        # Round 15: Delicate low bottom-edge curved grass tips rising naturally from the lower border
        #           between the left and right curved grass banks (keeps cloud plume & hand/cuff 100% clear!)
        rng_bt4 = np.random.default_rng((int(seed) ^ 0x150504B) & 0xFFFFFFFF)
        for bi_low in range(12):
            u_low = 0.28 + 0.44 * ((bi_low + float(rng_bt4.uniform(0.18, 0.82))) / 12.0)
            x0_low = u_low * float(W)
            y0_low = float(H) * float(rng_bt4.uniform(1.015, 1.045))
            h_low = float(H) * float(rng_bt4.uniform(0.075, 0.145))
            lean_dir = -1.0 if u_low < 0.50 else 1.0
            sw_low = 0.10 * math.sin(3.10 * t_breeze_4 + bi_low * 0.65) + 0.10 * ag * lean_dir
            ang_low = math.radians(-90.0 + lean_dir * float(rng_bt4.uniform(12.0, 32.0))) + sw_low
            x1_low = x0_low + math.cos(ang_low) * h_low
            y1_low = y0_low + math.sin(ang_low) * h_low
            sag_low = lean_dir * float(rng_bt4.uniform(0.14, 0.26)) * h_low
            hw_r_low = float(rng_bt4.uniform(0.0042, 0.0076)) * float(W)
            hw_t_low = float(rng_bt4.uniform(0.00055, 0.00095)) * float(W)
            c_low = c_g_mid if (bi_low % 2 == 0) else c_g_deep
            _ugp._draw_tapered_blade(
                blade_canvas_4, x0_low, y0_low, x1_low, y1_low, sag_low,
                hw_r_low, hw_t_low, None, c_low,
                col_rim=(c_g_ochre if (bi_low % 2 == 0) else c_g_tip), alpha=0.95,
            )

        # Strictly gate compositing by allow_grass (ZERO overlap on palm, fingertips, or white cuff!)
        blade_delta_4 = np.max(np.abs(blade_canvas_4 - out), axis=-1)
        blade_w_4 = np.clip(blade_delta_4 * 6.0, 0.0, 1.0) * allow_grass
        comp_4 = (allow_grass * strength)[..., None]
        out = out * (1.0 - comp_4) + blade_canvas_4 * comp_4
        import painterly_post as _pp_r14
        out_safe_4 = _pp_r14.enforce_palette_safety(out, min_value=0.032, max_value=0.962)
        out = np.where(comp_4 > 0.01, out_safe_4, out).astype(np.float32)
        h_out = h_out + blade_w_4 * (0.28 * strength)
        if override_mask_out is not None:
            override_mask_out[:] = np.maximum(
                override_mask_out,
                np.maximum(inpaint_full_4, blade_w_4 * strength),
            )

    # 4. Round 21: Anatomically expressive backlit gouache hand strictly masked inside dynamic hand_mask
    #    - Sculptural warm peach-terracotta sunlit skin planes (#E8A47C-#F2BE96)
    #    - Warm burnt-sienna / rose-ochre shadow planes (#B5684C-#964F3A) across central palm hollow,
    #      base of fingers, knuckle creases, and thumb ball
    #    - Blazing, crisp golden-cream backlit rim-light (#FFF4CC-#F8DC88) hugging EVERY finger, webbing & thumb edge!
    if np.any(hand_mask):
        hm_f = hand_mask.astype(np.float32)
        hm_blur_in = _gauss_f32(hm_f, sigma=max(1.6, 2.8 * s))
        hm_blur_crisp = _gauss_f32(hm_f, sigma=max(0.80, 1.25 * s))
        hm_blur_core = _gauss_f32(hm_f, sigma=max(5.5, 10.5 * s))
        hm_blur_out = _gauss_f32(hm_f, sigma=max(1.8, 3.2 * s))

        hy_h, hx_h = np.where(hand_mask)
        hy0_h, hy1_h = float(hy_h.min()), float(hy_h.max())
        hx0_h, hx1_h = float(hx_h.min()), float(hx_h.max())
        hu_h = (xx - hx0_h) / max(hx1_h - hx0_h, 1.0)
        hv_h = (yy - hy0_h) / max(hy1_h - hy0_h, 1.0)

        c_skin_lit  = np.array([0.952, 0.768, 0.612], dtype=np.float32)  # #F3C49C warm peach-terracotta sunlit plane
        c_skin_mid  = np.array([0.908, 0.664, 0.506], dtype=np.float32)  # #E8A981 luminous peach-terracotta midtone
        c_skin_sss  = np.array([0.918, 0.616, 0.464], dtype=np.float32)  # #EA9D76 warm sunlit peach-coral subsurface bounce
        c_skin_shd  = np.array([0.784, 0.494, 0.369], dtype=np.float32)  # #C87E5E translucent warm burnt-sienna shadow
        c_skin_deep = np.array([0.714, 0.420, 0.306], dtype=np.float32)  # #B66B4E warm sunlit rose-sienna hollow/crease shadow

        ref_hand_smooth = _gauss_f32(ref_img, sigma=max(2.0, 3.2 * s))
        ref_hluma = (0.2126 * ref_hand_smooth[..., 0] + 0.7152 * ref_hand_smooth[..., 1] + 0.0722 * ref_hand_smooth[..., 2]).astype(np.float32)

        # Sculptural anatomical shadow weights (strictly inside hand_mask, zero sky bleed!):
        # 1) Central palm hollow (thick interior core around hv_h ~ 0.66, hu_h ~ 0.56)
        palm_hollow = (
            np.exp(-(((hu_h - 0.56) / 0.22) ** 2 + ((hv_h - 0.66) / 0.17) ** 2))
            * np.clip((hm_blur_core - 0.42) / 0.38, 0.0, 1.0)
        )
        # 2) Base of fingers & knuckle creases (transverse rose-ochre bands across finger bases & mid-knuckles)
        knuckle_base = (
            np.exp(-(((hv_h - 0.46) / 0.065) ** 2))
            * np.clip((hu_h - 0.28) / 0.18, 0.0, 1.0)
            * np.clip((0.92 - hu_h) / 0.16, 0.0, 1.0)
            * np.clip((hm_blur_in - 0.42) / 0.42, 0.0, 1.0)
        )
        knuckle_mid = (
            np.exp(-(((hv_h - 0.28) / 0.042) ** 2))
            * np.clip((hm_blur_in - 0.35) / 0.45, 0.0, 1.0)
            * 0.55
        )
        # 3) Thumb ball (thenar eminence shadow along left-lower palm curve)
        thumb_ball = (
            np.exp(-(((hu_h - 0.32) / 0.15) ** 2 + ((hv_h - 0.74) / 0.14) ** 2))
            * np.clip((hm_blur_in - 0.36) / 0.44, 0.0, 1.0)
        )
        # 4) Lower-right palm & wrist shadow plane
        wrist_shd = np.clip((hv_h - 0.78) / 0.20, 0.0, 1.0) * (0.45 + 0.55 * np.clip(hu_h, 0.0, 1.0))

        # Backlit core-to-edge luminance: thin fingers & outer edges glow warm peach-terracotta,
        # thick central palm hollow & creases drop smoothly into warm translucent burnt-sienna (#C87E5E-#B66B4E)!
        core_depth = np.clip((hm_blur_core - 0.32) / 0.58, 0.0, 1.0)
        skin_val = np.clip(
            0.76
            + 0.22 * (1.0 - hv_h)
            + 0.16 * (0.52 - hu_h)
            + 0.20 * (ref_hluma - 0.60)
            - 0.28 * core_depth
            - 0.34 * palm_hollow
            - 0.26 * knuckle_base
            - 0.18 * knuckle_mid
            - 0.28 * thumb_ball
            - 0.22 * wrist_shd,
            0.0, 1.0,
        )
        ts_hi = np.clip((skin_val - 0.62) / 0.20, 0.0, 1.0)[..., None]
        ts_mid = np.clip((skin_val - 0.38) / 0.22, 0.0, 1.0)[..., None]
        ts_lo = np.clip((skin_val - 0.18) / 0.20, 0.0, 1.0)[..., None]
        hand_plane = (
            c_skin_deep * (1.0 - ts_lo)
            + c_skin_shd * (ts_lo * (1.0 - ts_mid))
            + c_skin_mid * (ts_lo * ts_mid * (1.0 - ts_hi))
            + c_skin_lit * (ts_lo * ts_mid * ts_hi)
        )
        # Round 22: Luminous Makoto Shinkai backlit subsurface peach-coral scatter near finger bases & palm center!
        sss_web = (
            np.exp(-(((hv_h - 0.48) / 0.11) ** 2))
            * np.clip((hu_h - 0.22) / 0.18, 0.0, 1.0)
            * np.clip((0.90 - hu_h) / 0.18, 0.0, 1.0)
            * np.clip((0.94 - hm_blur_core) / 0.52, 0.25, 1.0)
        )
        sss_palm = np.exp(-(((hu_h - 0.52) / 0.24) ** 2 + ((hv_h - 0.60) / 0.19) ** 2)) * 0.58
        sss_w = np.clip((0.36 * sss_web + 0.26 * sss_palm) * strength, 0.0, 0.44)[..., None]
        hand_plane = hand_plane * (1.0 - sss_w) + c_skin_sss[None, None, :] * sss_w
        hand_plane = np.clip(hand_plane * (1.0 + 0.022 * tooth_buf[..., None]), 0.04, 0.958).astype(np.float32)

        # Stamp directional sculptural gouache skin planes strictly inside hand_mask
        hand_paint_c = out.copy()
        hand_paint_c[hand_mask] = hand_plane[hand_mask]
        hand_paint_h = h_out.copy()
        bw_h = max(hx1_h - hx0_h, 12.0)
        bh_h = max(hy1_h - hy0_h, 12.0)
        hand_dabs = [
            # (u, v, len_f, wid_f, ang_deg, c0, c1, alpha)
            (0.56, 0.66, 0.36, 0.22, -72.0, c_skin_deep, c_skin_shd, 0.58),  # translucent palm hollow sienna slab
            (0.64, 0.74, 0.34, 0.20, -68.0, c_skin_shd,  c_skin_deep, 0.54), # lower-right palm shadow
            (0.32, 0.72, 0.28, 0.16, -48.0, c_skin_shd,  c_skin_sss, 0.56),  # thumb ball backlit sienna-coral plane
            (0.54, 0.48, 0.42, 0.11, -12.0, c_skin_sss,  c_skin_shd, 0.52),  # finger-base warm peach-coral subsurface glow
            (0.42, 0.56, 0.32, 0.16, -80.0, c_skin_mid,  c_skin_lit, 0.60),  # sunlit left palm ridge
            (0.30, 0.34, 0.28, 0.10, -102.0, c_skin_lit, c_skin_mid, 0.60),  # index finger lit plane
            (0.48, 0.28, 0.30, 0.10, -90.0, c_skin_lit,  c_skin_mid, 0.60),  # middle finger lit plane
            (0.64, 0.32, 0.28, 0.10, -78.0, c_skin_mid,  c_skin_lit, 0.56),  # ring finger lit plane
            (0.76, 0.42, 0.24, 0.09, -66.0, c_skin_mid,  c_skin_shd, 0.54),  # pinky finger plane
        ]
        for di_h, (du_h, dv_h, dl_h, dw_h, dang_h, dc0, dc1, dalp) in enumerate(hand_dabs):
            b_a, b_h, b_v = brushes[flat_ids_p[di_h % len(flat_ids_p)]]
            _stamp_impasto_dab(
                hand_paint_c, hand_paint_h, ref_img, tooth_buf,
                hx0_h + du_h * bw_h, hy0_h + dv_h * bh_h,
                max(10.0 * s, dl_h * bh_h), max(5.0 * s, dw_h * bw_h),
                math.radians(dang_h), dc0, dc1,
                dalp * strength, 0.45 * strength,
                b_a, b_h, b_v, edge_tol=0.88, tooth_strength=0.28,
            )

        blend_hp = np.clip(0.96 * strength, 0.0, 0.98)
        out[hand_mask] = out[hand_mask] * (1.0 - blend_hp) + hand_paint_c[hand_mask] * blend_hp
        dab_h_delta = np.maximum(hand_paint_h[hand_mask] - h_out[hand_mask], 0.0)
        h_out[hand_mask] = h_out[hand_mask] * (1.0 - 0.82 * strength) + dab_h_delta * (0.12 * strength)

        # 4b. Blazing, crisp golden-cream backlit rim-light (#FFF4CC-#F8DC88) hugging EVERY finger, webbing & thumb edge!
        bg_luma_loc = _gauss_f32(np.where(hand_mask, 0.60, luma).astype(np.float32), sigma=max(4.0, 8.0 * s))
        backlit_boost = np.clip((bg_luma_loc - 0.30) / 0.38, 0.78, 1.32)
        finger_zone = np.clip((0.92 - hv_h) / 0.18, 0.0, 1.0)
        if np.any(is_cuff_zone):
            cuff_near = _gauss_f32(is_cuff_zone.astype(np.float32), sigma=max(2.0, 3.5 * s))
            finger_zone = finger_zone * np.clip(1.0 - cuff_near * 3.0, 0.0, 1.0)
        rim_tight = np.where(hand_mask, np.clip((0.90 - hm_blur_crisp) / 0.40, 0.0, 1.0) ** 0.95, 0.0)
        rim_broad = np.where(hand_mask, np.clip((0.92 - hm_blur_in) / 0.46, 0.0, 1.0) ** 1.25, 0.0)
        c_rim_gold_in = np.array([0.955, 0.855, 0.525], dtype=np.float32)   # #F8DC88 warm golden-cream inner glow
        c_finger_rim  = np.array([0.960, 0.935, 0.780], dtype=np.float32)   # #FFF4CC blazing golden-cream outer rim
        gold_w = np.clip(0.58 * rim_broad * backlit_boost * finger_zone * strength, 0.0, 0.82)
        crisp_w = np.clip(0.92 * rim_tight * backlit_boost * finger_zone * strength, 0.0, 0.95)
        out = out * (1.0 - gold_w[..., None]) + c_rim_gold_in[None, None, :] * gold_w[..., None]
        out = out * (1.0 - crisp_w[..., None]) + c_finger_rim[None, None, :] * crisp_w[..., None]
        h_out = np.where(hand_mask, h_out + crisp_w * 0.12, h_out)

        # 4c. Delicate warm atmospheric light wrap spilling 2..4px onto immediately adjacent sky/cloud pixels
        is_sky_or_cloud = (~hand_mask) & (~cuff_excl) & (b_ch > g_ch * 0.84) & (luma > 0.38)
        out_wrap = np.where(is_sky_or_cloud, np.clip((hm_blur_out - 0.08) / 0.42, 0.0, 1.0) ** 1.55, 0.0)
        wrap_w = np.clip(out_wrap * backlit_boost * finger_zone * 0.24 * strength, 0.0, 0.26)
        c_atm_wrap = np.array([0.956, 0.925, 0.790], dtype=np.float32)
        out = out * (1.0 - wrap_w[..., None]) + c_atm_wrap[None, None, :] * wrap_w[..., None]

    # 4d. Round 21: Sculpted wrinkled white shirt cuff strictly inside dynamic is_cuff_zone
    #     - Chiseled, angular cream-white sunlit linen planes (#FAF6EC)
    #     - Deep cool periwinkle-slate diagonal crease/fold valleys (#7E90B8-#9AAAD0)
    #     - Crisp warm wrist-cast shadow along the top cuff opening!
    if np.any(is_cuff_zone):
        cuff_soft = np.clip(_gauss_f32(is_cuff_zone.astype(np.float32), sigma=max(0.75, 1.05 * s)), 0.0, 1.0) * is_cuff_zone.astype(np.float32)
        cy_cz, cx_cz = np.where(is_cuff_zone)
        cx0_z, cx1_z = float(cx_cz.min()), float(cx_cz.max())
        cy0_z, cy1_z = float(cy_cz.min()), float(cy_cz.max())
        cw_z = max(cx1_z - cx0_z, 8.0)
        ch_z = max(cy1_z - cy0_z, 8.0)
        cu_z = (xx - cx0_z) / cw_z
        cv_z = (yy - cy0_z) / ch_z

        c_cuff_lit  = np.array([0.958, 0.946, 0.910], dtype=np.float32)   # #FAF6EC chiseled sunlit cream-white linen
        c_cuff_mid  = np.array([0.848, 0.870, 0.920], dtype=np.float32)   # crisp linen halftone
        c_cuff_shd  = np.array([0.604, 0.667, 0.816], dtype=np.float32)   # #9AAAD0 cool periwinkle-slate fold
        c_cuff_deep = np.array([0.494, 0.565, 0.722], dtype=np.float32)   # #7E90B8 deep periwinkle-slate crease valley
        c_wrist_shd = np.array([0.558, 0.486, 0.548], dtype=np.float32)   # warm-cool wrist-cast shadow at cuff opening

        # Chiseled angular diagonal linen creases running across the sleeve cuff:
        # Sunlit left & center planes stay crisp bright cream-white (#FAF6EC, ~58% of cuff),
        # while 2 sharp angular diagonal fold valleys cut in deep periwinkle-slate (#7E90B8-#9AAAD0).
        diag_p1 = cu_z - 0.32 * cv_z
        crease_1 = np.exp(-(((diag_p1 - 0.44) / 0.068) ** 2))
        crease_2 = np.exp(-(((diag_p1 - 0.72) / 0.088) ** 2))
        fold_val = np.clip(
            0.96 - 0.36 * cu_z + 0.10 * (1.0 - cv_z) - 0.56 * crease_1 - 0.64 * crease_2,
            0.0, 1.0,
        )
        # Step into crisp angular gouache linen planes (lit cream / halftone / periwinkle / deep crease)
        cf_hi = np.clip((fold_val - 0.56) / 0.12, 0.0, 1.0)[..., None]
        cf_md = np.clip((fold_val - 0.36) / 0.14, 0.0, 1.0)[..., None]
        cf_lo = np.clip((fold_val - 0.18) / 0.14, 0.0, 1.0)[..., None]
        cuff_clean = (
            c_cuff_deep * (1.0 - cf_lo)
            + c_cuff_shd * (cf_lo * (1.0 - cf_md))
            + c_cuff_mid * (cf_lo * cf_md * (1.0 - cf_hi))
            + c_cuff_lit * (cf_lo * cf_md * cf_hi)
        )
        # Crisp warm wrist-cast shadow hugging the top cuff opening directly below hand_mask
        if np.any(hand_mask):
            wrist_prox = _gauss_f32(hand_mask.astype(np.float32), sigma=max(2.6, 4.8 * s))
            wrist_cast_w = np.clip((wrist_prox - 0.06) / 0.36, 0.0, 1.0) * np.clip((0.26 - cv_z) / 0.18, 0.0, 1.0)
        else:
            wrist_cast_w = np.clip((0.14 - cv_z) / 0.14, 0.0, 1.0)
        cuff_clean = cuff_clean * (1.0 - (0.64 * wrist_cast_w)[..., None]) + c_wrist_shd[None, None, :] * (0.64 * wrist_cast_w[..., None])
        cuff_clean = np.clip(cuff_clean * (1.0 + 0.018 * tooth_buf[..., None]), 0.04, 0.960).astype(np.float32)

        # Stamp bold diagonal flat-brush linen fold strokes strictly inside is_cuff_zone
        cuff_paint_c = out.copy()
        cuff_paint_c[is_cuff_zone] = cuff_clean[is_cuff_zone]
        cuff_paint_h = h_out.copy()
        for ci_d, (u_cd, v_cd, l_cd, w_cd, ang_cd, cc0, cc1, calp) in enumerate([
            (0.22, 0.48, 0.86, 0.24, 74.0, c_cuff_lit,  c_cuff_lit,  0.88),
            (0.42, 0.48, 0.80, 0.18, 72.0, c_cuff_lit,  c_cuff_mid,  0.82),
            (0.58, 0.52, 0.82, 0.12, 68.0, c_cuff_shd,  c_cuff_deep, 0.78),
            (0.78, 0.56, 0.82, 0.14, 66.0, c_cuff_deep, c_cuff_shd,  0.80),
        ]):
            b_a, b_h, b_v = brushes[flat_ids_p[ci_d % len(flat_ids_p)]]
            _stamp_impasto_dab(
                cuff_paint_c, cuff_paint_h, ref_img, tooth_buf,
                cx0_z + u_cd * cw_z, cy0_z + v_cd * ch_z,
                max(10.0 * s, l_cd * ch_z), max(4.5 * s, w_cd * cw_z),
                math.radians(ang_cd), cc0, cc1,
                calp * strength, 0.46 * strength,
                b_a, b_h, b_v, edge_tol=0.92, tooth_strength=0.26,
            )

        cuff_blend = np.clip(0.95 * strength * cuff_soft, 0.0, 0.96)[..., None]
        out = out * (1.0 - cuff_blend) + cuff_paint_c * cuff_blend
        h_out = h_out * (1.0 - 0.76 * strength * cuff_soft) + cuff_paint_h * (0.24 * strength * cuff_soft)

    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out


def sculpt_white_night_particles_and_veils(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 0.92,
    seed: int = 20250501,
    frame_idx: int = 0,
    arrival_drift: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 22: Bold full-opacity nocturnal gouache overhaul of `05-06a..e` White-Night Finale.

    Replaces the flat dark-blue rectangle & blocky square blue dots with:
      1) Rich velvety nocturnal gouache sky transitioning from deep midnight Prussian-navy zenith
         (#0B1633-#12244D) through muted slate-indigo mid-sky (#1E376B-#2C4B86) into a soft,
         luminous cool-periwinkle / moonlight horizon mist band (#4465A2-#5C7EC0) with sweeping
         horizontal/arching hog-bristle gouache cloud-veil bands & delicate twilight wisps;
      2) Sculpted dark Prussian-indigo meadow ridge silhouette (#091229-#101E40) anchored to shared
         `terrain_math.terrain_height` with delicate moonlight-rimmed curved grass-tip silhouettes;
      3) Organic, varied-scale painterly luminous cream-white curved petals, soft circular
         periwinkle-white bokeh orbs (3-plane parallax: 1.85x fg perimeter, 1.00x mid petals/motes,
         0.38x distant starlight specks), drifting smoothly on-2s across `05-06a..d` and freezing
         bit-exact on `05-06e` (`max_abs_diff == 0.0`, strictly frame_idx-independent, 0 warnings).
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    ad = float(np.clip(arrival_drift, 0.0, 1.0))

    r_ch = ref_img[..., 0]
    g_ch = ref_img[..., 1]
    b_ch = ref_img[..., 2]
    luma = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).astype(np.float32)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-5)

    sky_luma_loc = _gauss_f32(luma, sigma=max(10.0, 18.0 * s))
    excess_luma = luma - sky_luma_loc
    # Preserve real-footage moving crisp white petals above the ridge; dissolve blocky square blue dots completely!
    pet_raw = (excess_luma > 0.145) & (sat < 0.34) & (luma > 0.45)

    out = canvas.copy()
    h_out = height_buf.copy()

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / max(float(W), 1.0)
    v_y = yy / max(float(H), 1.0)

    # Palette-safe nocturnal Prussian-navy, slate-indigo, moonlight periwinkle & warm cream pigments
    c_zenith_dk   = np.array([0.043, 0.086, 0.200], dtype=np.float32)  # #0B1633 deep midnight Prussian-navy zenith
    c_zenith_mid  = np.array([0.071, 0.141, 0.302], dtype=np.float32)  # #12244D midnight Prussian-navy
    c_mid_slate   = np.array([0.118, 0.216, 0.420], dtype=np.float32)  # #1E376B muted slate-indigo mid-sky
    c_mid_lit     = np.array([0.173, 0.294, 0.525], dtype=np.float32)  # #2C4B86 luminous slate-indigo mid-sky
    c_mist_lo     = np.array([0.267, 0.396, 0.635], dtype=np.float32)  # #4465A2 cool-periwinkle horizon mist
    c_mist_hi     = np.array([0.361, 0.494, 0.753], dtype=np.float32)  # #5C7EC0 moonlight horizon mist glow
    c_ridge_deep  = np.array([0.036, 0.072, 0.162], dtype=np.float32)  # #091229 dark Prussian-indigo meadow ridge
    c_ridge_mid   = np.array([0.063, 0.118, 0.251], dtype=np.float32)  # #101E40 sculpted meadow ridge slope
    c_grass_rim   = np.array([0.420, 0.565, 0.825], dtype=np.float32)  # moonlight rim-light on curved grass tips
    c_wisp_lit    = np.array([0.315, 0.445, 0.705], dtype=np.float32)  # delicate curved twilight cloud wisp
    c_pet_halo    = np.array([0.305, 0.435, 0.760], dtype=np.float32)
    c_pet_rim     = np.array([0.745, 0.815, 0.935], dtype=np.float32)
    c_pet_cream   = np.array([0.952, 0.934, 0.868], dtype=np.float32)  # crisp warm cream-white petal crown
    c_pet_under   = np.array([0.555, 0.642, 0.835], dtype=np.float32)  # cool periwinkle petal underside

    # 1. Shared macro terrain meadow ridge profile anchored to `terrain_math.terrain_height`
    #    (visually closes the emotional arc back to the exact same meadow from 05-01 & 05-05a!)
    xs_col = np.arange(W, dtype=np.float64)
    u_col = xs_col / max(float(W), 1.0)
    try:
        import terrain_math as _tm
        xw_col = (u_col - 0.5) * 44.0
        yw_col = np.full_like(xw_col, 14.0)
        th_col = np.asarray(_tm.terrain_height(xw_col, yw_col), dtype=np.float64)
        th_norm = (th_col - float(th_col.min())) / max(float(th_col.max() - th_col.min()), 1e-4)
    except Exception:
        th_norm = 0.5 + 0.5 * np.sin(u_col * math.pi * 1.45 - 0.35)
    # Graceful gently-arching meadow hill crest along bottom ~13..21% of frame (v_y in [0.795, 0.875])
    arch_curve = 0.55 * np.sin(u_col * math.pi) + 0.45 * th_norm
    ridge_y_col = (float(H) * (0.875 - 0.075 * arch_curve)).astype(np.float32)
    ridge_y_2d = ridge_y_col[None, :]
    above_ridge = (yy < ridge_y_2d)
    # Normalized sky vertical coordinate: 0.0 at zenith, 1.0 right at the meadow ridge crest
    sky_v = np.clip(yy / np.maximum(ridge_y_2d, 1.0), 0.0, 1.0).astype(np.float32)

    # 2. Rich, Velvety Full-Opacity Nocturnal Gouache Sky Gradient + Moonlight Horizon Mist Band
    #    (completely replaces flat dark-blue rectangle & blocky square blue dots!)
    t_mid = np.clip((sky_v - 0.14) / 0.56, 0.0, 1.0)[..., None]
    t_zen = np.clip(sky_v / 0.30, 0.0, 1.0)[..., None]
    sky_base = c_zenith_dk[None, None, :] * (1.0 - t_zen) + c_zenith_mid[None, None, :] * t_zen
    sky_base = sky_base * (1.0 - t_mid) + (
        c_mid_slate[None, None, :] * (1.0 - 0.50 * t_mid) + c_mid_lit[None, None, :] * (0.50 * t_mid)
    ) * t_mid

    # Soft luminous cool-periwinkle / moonlight horizon mist band (#4465A2-#5C7EC0) hovering above the ridge
    dy_above = (ridge_y_2d - yy) / max(0.24 * float(H), 1.0)  # 0 at ridge crest, +1 above
    mist_band_env = (
        np.exp(-(((dy_above - 0.28) / 0.62) ** 2))
        * np.clip((dy_above + 0.12) / 0.22, 0.0, 1.0)
    ).astype(np.float32)
    mist_undul = (
        0.74
        + 0.16 * np.sin((u_x + 0.24 * ad) * 6.2 + 0.45)
        + 0.10 * np.cos((u_x - 0.18 * ad) * 11.4 - 0.70)
    ).astype(np.float32)
    mist_core = np.exp(-(((dy_above - 0.16) / 0.30) ** 2)) * np.clip((dy_above + 0.08) / 0.16, 0.0, 1.0)
    sky_base = sky_base * (1.0 - (0.72 * mist_band_env * mist_undul)[..., None]) + c_mist_lo[None, None, :] * (0.72 * mist_band_env * mist_undul)[..., None]
    sky_base = sky_base * (1.0 - (0.56 * mist_core * mist_undul)[..., None]) + c_mist_hi[None, None, :] * (0.56 * mist_core * mist_undul)[..., None]
    # Subtle cold-press paper tooth modulation
    sky_base = np.clip(sky_base * (0.96 + 0.08 * tooth_buf[..., None]), 0.034, 0.955).astype(np.float32)

    # Full-opacity blend over the entire sky (dissolving flat ref_img & blocky square blue dots!)
    w_sky_full = (0.95 * strength)
    out = out * (1.0 - w_sky_full) + sky_base * w_sky_full
    h_out = h_out * (1.0 - 0.88 * strength)

    # 3. Sweeping Horizontal/Arching Atmospheric Hog-Bristle Gouache Sky & Cloud-Veil Bands
    rng_sky = np.random.default_rng((int(seed) + 22061) & 0xFFFFFFFF)
    veil_canvas = out.copy()
    veil_h = h_out.copy()
    flat_ids_wn = (0, 3, 4, 7)
    for vi in range(54):
        u_v = float(rng_sky.uniform(0.02, 0.98))
        v_v = float(rng_sky.uniform(0.04, 0.80))
        vx = (u_v * float(W) - 82.0 * ad * 0.38 * s) % float(W)
        vy = v_v * float(H) + 42.0 * ad * 0.38 * s
        # Arching sky stroke angle following the nocturnal dome
        arch_ang = -0.10 + 0.22 * (u_v - 0.5) + float(rng_sky.uniform(-0.08, 0.08))
        if v_v < 0.30:
            c_v0 = c_zenith_dk if (vi % 2 == 0) else c_zenith_mid
            c_v1 = c_mid_slate if (vi % 3 == 0) else c_zenith_mid
        elif v_v < 0.58:
            c_v0 = c_mid_slate if (vi % 2 == 0) else c_mid_lit
            c_v1 = c_zenith_mid if (vi % 3 == 1) else c_wisp_lit
        else:
            c_v0 = c_mist_lo if (vi % 2 == 0) else c_mist_hi
            c_v1 = c_mid_lit if (vi % 3 == 0) else c_mist_lo
        b_a, b_h, b_v = brushes[flat_ids_wn[vi % len(flat_ids_wn)]]
        _stamp_impasto_dab(
            veil_canvas, veil_h, ref_img, tooth_buf,
            vx, vy,
            float(rng_sky.uniform(108.0, 212.0)) * s,
            float(rng_sky.uniform(22.0, 50.0)) * s,
            arch_ang,
            c_v0, c_v1,
            float(rng_sky.uniform(0.32, 0.54)) * strength,
            0.22 * strength,
            b_a, b_h, b_v, edge_tol=0.95, tooth_strength=0.46,
        )

    # Delicate curved twilight cloud wisps arching softly across the mid-upper nocturnal sky
    wisp_specs = [
        (0.24, 0.26, 0.30, 0.040, -0.08, 0.26),
        (0.68, 0.34, 0.34, 0.044,  0.07, 0.28),
        (0.42, 0.52, 0.38, 0.048, -0.05, 0.32),
        (0.76, 0.62, 0.32, 0.042,  0.06, 0.30),
        (0.18, 0.66, 0.28, 0.038, -0.09, 0.30),
    ]
    for wi_idx, (wu, wv, wlen, wthick, wang, walp) in enumerate(wisp_specs):
        wx_c = (wu * float(W) - 86.0 * ad * 0.38 * s)
        wy_c = wv * float(H) + 44.0 * ad * 0.38 * s
        dx_w = (xx - wx_c) / max(wlen * float(W), 1.0)
        dy_w = (yy - wy_c - 18.0 * s * np.sin(dx_w * math.pi + wi_idx) - wang * (xx - wx_c)) / max(wthick * float(H), 1.0)
        wisp_a = (
            np.exp(-1.8 * (dx_w * dx_w))
            * np.exp(-2.4 * (dy_w * dy_w))
            * (0.74 + 0.26 * tooth_buf)
            * (walp * strength)
        ).astype(np.float32)
        wisp_c = c_wisp_lit if (wv < 0.55) else c_mist_hi
        veil_canvas = veil_canvas * (1.0 - wisp_a[..., None]) + wisp_c[None, None, :] * wisp_a[..., None]

    out = veil_canvas
    h_out = veil_h

    # 4. Sculpted Nocturnal Meadow Ridge Silhouette on Shared Macro Terrain + Moonlight-Rimmed Grass Tips
    ridge_soft = np.clip((yy - (ridge_y_2d - 1.4 * s)) / max(2.8 * s, 1.0), 0.0, 1.0).astype(np.float32)
    ridge_depth = np.clip((yy - ridge_y_2d) / max(0.18 * float(H), 1.0), 0.0, 1.0)[..., None]
    ridge_col = (
        c_ridge_mid[None, None, :] * (1.0 - 0.72 * ridge_depth)
        + c_ridge_deep[None, None, :] * (0.72 * ridge_depth)
    )
    # Subtle moonlight crest sheen right along the top edge of the meadow ridge
    crest_rim = np.exp(-(((yy - ridge_y_2d) / max(2.6 * s, 1.0)) ** 2)).astype(np.float32)
    ridge_col = ridge_col * (1.0 - 0.28 * crest_rim[..., None]) + c_mist_lo[None, None, :] * (0.28 * crest_rim[..., None])
    ridge_col = np.clip(ridge_col * (0.94 + 0.12 * tooth_buf[..., None]), 0.034, 0.955).astype(np.float32)
    out = out * (1.0 - ridge_soft[..., None]) + ridge_col * ridge_soft[..., None]
    h_out = h_out * (1.0 - 0.60 * ridge_soft) + 0.18 * ridge_soft

    # Broad diagonal dark Prussian-indigo gouache slope dabs on the meadow ridge
    rng_rd = np.random.default_rng((int(seed) + 22062) & 0xFFFFFFFF)
    ridge_c = out.copy()
    ridge_h = h_out.copy()
    for rdi in range(18):
        rx_d = float(rng_rd.uniform(0.03, 0.97)) * float(W)
        irx = int(np.clip(round(rx_d), 0, W - 1))
        ry_d = float(ridge_y_col[irx]) + float(rng_rd.uniform(8.0, 56.0)) * s
        if ry_d >= H - 2:
            continue
        b_a, b_h, b_v = brushes[flat_ids_wn[rdi % len(flat_ids_wn)]]
        _stamp_impasto_dab(
            ridge_c, ridge_h, ref_img, tooth_buf,
            rx_d, ry_d,
            float(rng_rd.uniform(62.0, 124.0)) * s,
            float(rng_rd.uniform(16.0, 32.0)) * s,
            -0.18 + float(rng_rd.uniform(-0.14, 0.14)),
            c_ridge_deep if (rdi % 2 == 0) else c_ridge_mid,
            c_ridge_mid if (rdi % 2 == 0) else c_ridge_deep,
            0.55 * strength, 0.18 * strength,
            b_a, b_h, b_v, edge_tol=0.95, tooth_strength=0.40,
        )
    out = out * (1.0 - ridge_soft[..., None]) + ridge_c * ridge_soft[..., None]
    h_out = h_out * (1.0 - ridge_soft) + ridge_h * ridge_soft

    # Delicate moonlight-rimmed curved grass-tip silhouettes rising along the ridge crest!
    rng_gr = np.random.default_rng((int(seed) + 22063) & 0xFFFFFFFF)
    n_blades = 52
    for gi in range(n_blades):
        u_g = (float(gi) + float(rng_gr.uniform(0.15, 0.85))) / float(n_blades)
        gx0 = u_g * float(W)
        igx = int(np.clip(round(gx0), 0, W - 1))
        gy0 = float(ridge_y_col[igx]) + float(rng_gr.uniform(2.0, 8.0)) * s
        blade_h = float(rng_gr.uniform(14.0, 40.0)) * s * (0.82 + 0.36 * math.sin(u_g * math.pi * 2.5 + 0.4) ** 2)
        base_w = float(rng_gr.uniform(2.2, 4.6)) * s
        # Gentle breeze lean driven smoothly by ad (0.0 on 05-06e -> bit-exact stillness!)
        lean_px = float(rng_gr.uniform(-16.0, 22.0)) * s + (7.5 * ad * math.sin(u_g * 5.0 + 0.6)) * s
        # Quadratic Bezier blade points: P0=(gx0, gy0), P1=(gx0 + 0.35*lean, gy0 - 0.55*h), P2=(gx0 + lean, gy0 - h)
        p1x, p1y = gx0 + 0.36 * lean_px, gy0 - 0.56 * blade_h
        p2x, p2y = gx0 + lean_px, gy0 - blade_h
        n_steps = max(10, int(round(blade_h / max(2.0 * s, 1.0))))
        for si_b in range(n_steps):
            t_b = float(si_b) / float(max(n_steps - 1, 1))
            omt = 1.0 - t_b
            bx_s = omt * omt * gx0 + 2.0 * omt * t_b * p1x + t_b * t_b * p2x
            by_s = omt * omt * gy0 + 2.0 * omt * t_b * p1y + t_b * t_b * p2y
            rad_b = max(0.85 * s, base_w * (1.0 - 0.84 * (t_b ** 0.88)))
            rbox_b = int(math.ceil(rad_b * 2.2)) + 1
            by0_b = max(0, int(round(by_s)) - rbox_b)
            by1_b = min(H, int(round(by_s)) + rbox_b + 1)
            bx0_b = max(0, int(round(bx_s)) - rbox_b)
            bx1_b = min(W, int(round(bx_s)) + rbox_b + 1)
            if by1_b <= by0_b or bx1_b <= bx0_b:
                continue
            yy_b, xx_b = np.mgrid[by0_b:by1_b, bx0_b:bx1_b].astype(np.float32)
            d_b = np.sqrt((xx_b - float(bx_s)) ** 2 + (yy_b - float(by_s)) ** 2) / max(rad_b, 0.7)
            a_b = np.clip((1.05 - d_b) / 0.38, 0.0, 1.0) * (0.90 * strength)
            # Moonlight rim on upper-left edge of blade tip (t_b > 0.35)
            rim_side = np.clip((-((xx_b - float(bx_s)) / max(rad_b, 0.7)) + 0.35) / 1.1, 0.0, 1.0)
            rim_w_b = rim_side * np.clip((t_b - 0.25) / 0.55, 0.0, 1.0) * 0.62
            b_col = (
                c_ridge_deep[None, None, :] * (1.0 - rim_w_b[..., None])
                + c_grass_rim[None, None, :] * rim_w_b[..., None]
            )
            patch_g = out[by0_b:by1_b, bx0_b:bx1_b]
            patch_g[:] = patch_g * (1.0 - a_b[..., None]) + b_col * a_b[..., None]

    # 5. Preserve & Enhance Real-Footage Drifting White Petals Above the Meadow Ridge (zero square blue dots!)
    pet_above = pet_raw & (yy < ridge_y_2d - 5.0 * s)
    if np.any(pet_above):
        pet_f = pet_above.astype(np.float32)
        pet_soft = _gauss_f32(pet_f, sigma=max(0.85, 1.35 * s))
        pet_halo = _gauss_f32(pet_f, sigma=max(3.0, 5.0 * s))
        tooth_p = np.clip(0.5 + 0.5 * (tooth_buf - 0.5) * 1.4, 0.24, 1.0)
        pet_feathered = np.clip((pet_soft - 0.12 + 0.12 * (tooth_p - 0.5)) / 0.56, 0.0, 1.0)

        p_halo_ring = np.clip(pet_halo * (1.0 - pet_feathered * 0.90), 0.0, 1.0)
        w_ph = np.clip(p_halo_ring * 0.30 * strength, 0.0, 0.32)
        out = out * (1.0 - w_ph[..., None]) + c_pet_halo[None, None, :] * w_ph[..., None]

        p_edge = np.clip(4.0 * pet_soft * (1.0 - pet_soft), 0.0, 1.0)
        w_pe = np.clip(p_edge * 0.52 * strength, 0.0, 0.56)
        out = out * (1.0 - w_pe[..., None]) + c_pet_rim[None, None, :] * w_pe[..., None]

        p_core = np.clip((pet_feathered - 0.28) / 0.52, 0.0, 1.0)
        w_pc = np.clip(p_core * 0.84 * strength, 0.0, 0.88)
        out = out * (1.0 - w_pc[..., None]) + c_pet_cream[None, None, :] * w_pc[..., None]
        h_out = h_out + pet_feathered * (0.62 * strength)

    # 6. Painterly Varied-Scale 3-Plane Parallax: Distant Starlight Specks (0.38x),
    #    Midground Crisp Cream-White Curved Petals & Circular Bokeh Motes (1.00x),
    #    and Foreground Perimeter Circular Bokeh Orbs (1.85x) -> Exact 05-06e Freeze!

    # --- Plane 1 (Background, 0.38x): 34 Distant Starlight Specks ---
    rng_bg_sp = np.random.default_rng((int(seed) + 11062) & 0xFFFFFFFF)
    c_star_warm = np.array([0.865, 0.892, 0.945], dtype=np.float32)
    c_star_peri = np.array([0.625, 0.745, 0.935], dtype=np.float32)
    for si in range(34):
        u_sp = float(rng_bg_sp.uniform(0.03, 0.97))
        v_sp = float(rng_bg_sp.uniform(0.04, 0.74))
        r_sp = float(rng_bg_sp.uniform(1.15, 2.35)) * s
        lm_sp = 0.85 + 0.15 * (si % 3)
        sx_p = u_sp * float(W) - (11.0 * ad * lm_sp * s)
        sy_p = v_sp * float(H) + (26.0 * ad * lm_sp * s)
        rbox_s = int(math.ceil(r_sp * 2.5)) + 1
        sy0, sy1 = max(0, int(round(sy_p)) - rbox_s), min(H, int(round(sy_p)) + rbox_s + 1)
        sx0, sx1 = max(0, int(round(sx_p)) - rbox_s), min(W, int(round(sx_p)) + rbox_s + 1)
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        yy_s, xx_s = np.mgrid[sy0:sy1, sx0:sx1].astype(np.float32)
        d_s = np.sqrt(((xx_s - sx_p) / max(r_sp, 0.7)) ** 2 + ((yy_s - sy_p) / max(r_sp, 0.7)) ** 2)
        sp_a = np.exp(-((d_s / 1.15) ** 2)) * (0.62 * strength if (si % 3 == 0) else 0.44 * strength)
        c_st = c_star_warm if (si % 3 == 0) else c_star_peri
        patch_s = out[sy0:sy1, sx0:sx1]
        patch_s[:] = patch_s * (1.0 - sp_a[..., None]) + c_st[None, None, :] * sp_a[..., None]

    # --- Plane 2a (Midground Hero, 1.00x): 14 Varied-Scale Organic Cream-White Curved Petals ---
    rng_pet6 = np.random.default_rng((int(seed) + 60619) & 0xFFFFFFFF)
    petal_anchors = [
        (0.14, 0.28, -26.0, 19.0, 6.2),
        (0.26, 0.58,  20.0, 14.5, 4.8),
        (0.39, 0.22, -14.0, 21.5, 6.8),
        (0.51, 0.46,  16.0, 16.5, 5.4),
        (0.62, 0.68, -32.0, 15.0, 5.0),
        (0.74, 0.34,  28.0, 18.5, 6.0),
        (0.86, 0.56, -20.0, 13.5, 4.5),
        (0.20, 0.70,  12.0, 12.0, 4.0),
        (0.34, 0.42, -38.0, 11.5, 3.8),
        (0.47, 0.72,  24.0, 13.0, 4.3),
        (0.59, 0.26, -18.0, 14.0, 4.6),
        (0.70, 0.54,  34.0, 11.0, 3.7),
        (0.82, 0.24, -28.0, 16.0, 5.2),
        (0.91, 0.42,  18.0, 10.5, 3.6),
    ]
    for p_idx, (u_pa, v_pa, ang_deg_pa, len_pa, wid_pa) in enumerate(petal_anchors):
        lift_mul = 0.82 + 0.14 * (p_idx % 3)
        px_pa = (u_pa + float(rng_pet6.uniform(-0.022, 0.022))) * float(W) - (26.0 * ad * lift_mul * s)
        py_pa = (v_pa + float(rng_pet6.uniform(-0.022, 0.022))) * float(H) + (62.0 * ad * lift_mul * s)
        ang_pa = math.radians(ang_deg_pa + float(rng_pet6.uniform(-6.0, 6.0)) - 10.5 * ad)
        L_pa = len_pa * s
        W_pa = wid_pa * s
        rad_box = int(math.ceil(L_pa * 1.15)) + 3
        py0_p = max(0, int(round(py_pa)) - rad_box)
        py1_p = min(H, int(round(py_pa)) + rad_box + 1)
        px0_p = max(0, int(round(px_pa)) - rad_box)
        px1_p = min(W, int(round(px_pa)) + rad_box + 1)
        if py1_p <= py0_p or px1_p <= px0_p:
            continue
        yy_lp, xx_lp = np.mgrid[py0_p:py1_p, px0_p:px1_p].astype(np.float32)
        dx_lp = xx_lp - float(px_pa)
        dy_lp = yy_lp - float(py_pa)
        ca_p, sa_p = math.cos(ang_pa), math.sin(ang_pa)
        u_loc = (dx_lp * ca_p + dy_lp * sa_p) / max(0.5 * L_pa, 1.0)
        arch_y = 0.28 * (1.0 - np.clip(u_loc * u_loc, 0.0, 1.5)) * W_pa
        v_loc = (-dx_lp * sa_p + dy_lp * ca_p - arch_y) / max(0.5 * W_pa, 1.0)
        width_env = np.maximum(0.18, 1.0 - 0.58 * (u_loc ** 2) - 0.22 * u_loc)
        dist_pet = np.sqrt((u_loc * 0.96) ** 2 + (v_loc / width_env) ** 2)
        pet_a = np.clip((1.04 - dist_pet) / 0.24, 0.0, 1.0) * (0.90 * strength)
        halo_a = np.exp(-((dist_pet / 1.65) ** 2)) * (1.0 - pet_a) * (0.24 * strength)
        if not np.any(pet_a > 0.01):
            continue
        under_t = np.clip((v_loc + 0.15) / 1.15, 0.0, 1.0)[..., None]
        pet_col_p = c_pet_cream[None, None, :] * (1.0 - 0.42 * under_t) + c_pet_under[None, None, :] * (0.42 * under_t)
        patch_p = out[py0_p:py1_p, px0_p:px1_p]
        patch_p[:] = patch_p * (1.0 - halo_a[..., None]) + c_pet_halo[None, None, :] * halo_a[..., None]
        patch_p[:] = patch_p * (1.0 - pet_a[..., None]) + pet_col_p * pet_a[..., None]
        h_out[py0_p:py1_p, px0_p:px1_p] = h_out[py0_p:py1_p, px0_p:px1_p] + pet_a * (0.58 * strength)

    # --- Plane 2b (Midground Hero, 1.00x): 14 Varied-Scale Soft Circular Periwinkle-White Bokeh Motes ---
    c_mote_glow = np.array([0.465, 0.605, 0.895], dtype=np.float32)
    c_mote_core = np.array([0.855, 0.892, 0.952], dtype=np.float32)
    mote_anchors = [
        (0.11, 0.46, 5.2), (0.22, 0.66, 6.4), (0.31, 0.30, 4.4), (0.43, 0.62, 7.2),
        (0.54, 0.34, 5.6), (0.66, 0.56, 6.2), (0.78, 0.42, 4.8), (0.27, 0.18, 4.0),
        (0.49, 0.74, 5.4), (0.88, 0.68, 5.8), (0.16, 0.36, 3.8), (0.61, 0.18, 4.6),
        (0.73, 0.72, 4.2), (0.92, 0.28, 5.0),
    ]
    for mi, (u_m, v_m, rad_m) in enumerate(mote_anchors):
        lm = 0.85 + 0.15 * (mi % 3)
        mx = u_m * float(W) - (24.0 * ad * lm * s)
        my = v_m * float(H) + (58.0 * ad * lm * s)
        rm = rad_m * s
        rbox = int(math.ceil(rm * 2.5)) + 2
        my0 = max(0, int(round(my)) - rbox)
        my1 = min(H, int(round(my)) + rbox + 1)
        mx0 = max(0, int(round(mx)) - rbox)
        mx1 = min(W, int(round(mx)) + rbox + 1)
        if my1 <= my0 or mx1 <= mx0:
            continue
        yy_m, xx_m = np.mgrid[my0:my1, mx0:mx1].astype(np.float32)
        d_m = np.sqrt(((xx_m - mx) / max(rm, 1.0)) ** 2 + ((yy_m - my) / max(rm, 1.0)) ** 2)
        # Soft circular bokeh orb (never blocky/square!)
        core_a = np.exp(-((d_m / 0.85) ** 2.4)) * (0.46 + 0.24 * ad) * strength
        glow_a = np.exp(-((d_m / 1.65) ** 2.0)) * (1.0 - core_a) * (0.28 + 0.10 * ad) * strength
        patch_m = out[my0:my1, mx0:mx1]
        patch_m[:] = patch_m * (1.0 - glow_a[..., None]) + c_mote_glow[None, None, :] * glow_a[..., None]
        patch_m[:] = patch_m * (1.0 - core_a[..., None]) + c_mote_core[None, None, :] * core_a[..., None]

    # --- Plane 3 (Foreground Perimeter DoF, 1.85x): 8 Larger Soft Circular Periwinkle-White Bokeh Orbs ---
    c_bokeh_glow = np.array([0.445, 0.585, 0.895], dtype=np.float32)
    c_bokeh_core = np.array([0.745, 0.825, 0.948], dtype=np.float32)
    fg_bokeh_anchors = [
        (0.06, 0.20, 15.5),
        (0.93, 0.18, 17.0),
        (0.08, 0.68, 13.5),
        (0.92, 0.66, 15.0),
        (0.19, 0.10, 12.5),
        (0.81, 0.76, 14.0),
        (0.04, 0.44, 18.5),
        (0.95, 0.42, 16.5),
    ]
    for bi, (u_bk, v_bk, rad_bk) in enumerate(fg_bokeh_anchors):
        lm_fg = 0.90 + 0.12 * (bi % 3)
        bx_f = u_bk * float(W) - (44.0 * ad * lm_fg * s)
        by_f = v_bk * float(H) + (104.0 * ad * lm_fg * s)
        rf = rad_bk * s
        rbox_f = int(math.ceil(rf * 2.4)) + 2
        by0, by1 = max(0, int(round(by_f)) - rbox_f), min(H, int(round(by_f)) + rbox_f + 1)
        bx0, bx1 = max(0, int(round(bx_f)) - rbox_f), min(W, int(round(bx_f)) + rbox_f + 1)
        if by1 <= by0 or bx1 <= bx0:
            continue
        yy_f, xx_f = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        d_f = np.sqrt(((xx_f - bx_f) / max(rf, 1.0)) ** 2 + ((yy_f - by_f) / max(rf, 1.0)) ** 2)
        bokeh_disc = np.exp(-((d_f / 1.02) ** 2.4)) * (0.28 * strength)
        bokeh_halo = np.exp(-((d_f / 1.78) ** 2.0)) * (1.0 - bokeh_disc) * (0.18 * strength)
        patch_f = out[by0:by1, bx0:bx1]
        patch_f[:] = patch_f * (1.0 - bokeh_halo[..., None]) + c_bokeh_glow[None, None, :] * bokeh_halo[..., None]
        patch_f[:] = patch_f * (1.0 - bokeh_disc[..., None]) + c_bokeh_core[None, None, :] * bokeh_disc[..., None]

    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out


def sculpt_straw_hat_and_linen_skirt(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 0.94,
    seed: int = 20250501,
    frame_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 12: Tactile woven straw-hat concentric bristle brushwork & linen-skirt fold/crease impasto (`05-03b`).

    Sculpts:
      1. Woven straw-hat crown & brim concentric bristle brushwork eliminating flat geometric facets,
         with warm sunlit ochre/cream rim highlights vs. cool olive-slate brim underside shadow.
      2. Crisp warm-cream / cool-periwinkle gouache linen-skirt fold & crease brushwork along the
         lower-left scalloped pleated hem with raised impasto fold ridges and slate-periwinkle valleys.
    Locked bit-exact on-2s (`hold_step = frame_idx // 2`) with zero edge speckles & `color_warnings == 0`.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    rng = np.random.default_rng((int(seed) + 12038) & 0xFFFFFFFF)

    r_ch = ref_img[..., 0]
    g_ch = ref_img[..., 1]
    b_ch = ref_img[..., 2]
    luma = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).astype(np.float32)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-5)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = canvas.copy()
    h_out = height_buf.copy()

    # 0. Round 2: Replace fine diagonal scratchy hatching in the 05-03b meadow with BROAD, BLOCKY
    #    flat hog-bristle gouache grass patches (warm olive-gold sunlight vs. deep moss-green shadow)
    #    strictly locked on-2s (`hold_step = frame_idx // 2`)!
    hat_cand = (
        (yy < 0.74 * float(H))
        & (r_ch > g_ch * 1.02)
        & (r_ch > b_ch * 1.24)
        & (g_ch > b_ch * 1.12)
        & (luma > 0.28)
        & (luma < 0.92)
    )
    hat_soft_raw = _gauss_f32(hat_cand.astype(np.float32), sigma=max(1.4, 2.2 * s))
    hat_mask = hat_soft_raw > 0.36

    skirt_cand = (
        (xx < 0.46 * float(W))
        & (yy > 0.46 * float(H))
        & (luma > 0.52)
        & (sat < 0.30)
        & (b_ch >= g_ch * 0.86)
    )
    skirt_soft_raw = _gauss_f32(skirt_cand.astype(np.float32), sigma=max(1.2, 2.0 * s))
    skirt_mask = skirt_soft_raw > 0.36

    # Detect crisp cream hatband & fluttering ribbon tails so straw sculpting preserves them cleanly!
    ribbon_cand = (
        (yy > 0.20 * float(H)) & (yy < 0.65 * float(H))
        & (xx > 0.28 * float(W)) & (xx < 0.92 * float(W))
        & (luma > 0.72) & (sat < 0.22)
        & (~skirt_mask)
    )
    meadow_3b = (~hat_mask) & (~skirt_mask) & (~ribbon_cand) & (g_ch > b_ch + 0.05)
    # Round 18: Smooth on-2s (`frame_idx // 2`, 12fps) shared travelling multi-band meadow wind-wave field
    # (matching `05-04a`'s exact ENE wind direction aligned with the straw hat's flowing cream ribbon tails
    # and keeping paper tooth strictly on-2s locked -> zero_boiling_ok == True!).
    u_nx_3b = xx / max(float(W), 1.0)
    v_ny_3b = yy / max(float(H), 1.0)
    wx_3b = (-0.62 + (u_nx_3b - 0.50) * 4.8).astype(np.float32)
    wy_3b = (0.16 + (0.50 - v_ny_3b) * 3.0).astype(np.float32)
    wc_3b, lean_3b, sdx_3b, sdy_3b = _tm_wind.eval_meadow_wind_wave_field(wx_3b, wy_3b, frame_idx)
    breeze_step_3b = int(frame_idx) // 2
    t_breeze_3b = float(breeze_step_3b) / 12.0 * 5.20
    m3_canvas = out.copy()
    m3_h = h_out.copy()
    if int(meadow_3b.sum()) >= max(200, int(0.05 * H * W)):
        smooth_3b = _gauss_f32(ref_img, sigma=max(2.0, 3.2 * s))
        # Dilated meadow painting mask so receding ribbon-tail / skirt-hem breeze pixels reveal clean gouache meadow
        meadow_3b_pad = (
            _gauss_f32(meadow_3b.astype(np.float32), sigma=max(2.8, 4.6 * s)) > 0.12
        ) & (~hat_mask)

        # Round 20: Full-opacity macro sunlit-diagonal gouache foundation:
        # blazing golden-yellow upper-left (#DCE058 / #C4D248) -> deep lush moss-green lower-right (#2E5225 / #1F3B1B)!
        c_3b_sun_hi = np.array([0.863, 0.878, 0.345], dtype=np.float32)  # #DCE058 sunlit golden-yellow upper-left
        c_3b_gold   = np.array([0.769, 0.824, 0.282], dtype=np.float32)  # #C4D248 warm sunlit meadow crest
        c_3b_mid    = np.array([0.468, 0.592, 0.238], dtype=np.float32)  # rich lush olive midtone
        c_3b_moss   = np.array([0.180, 0.322, 0.145], dtype=np.float32)  # #2E5225 deep lush moss-green
        c_3b_deep   = np.array([0.122, 0.231, 0.106], dtype=np.float32)  # #1F3B1B shadowed lower-right forest moss

        diag_sun = np.clip(1.05 - 0.62 * u_nx_3b - 0.66 * v_ny_3b, 0.0, 1.0).astype(np.float32)
        base_diag = (
            c_3b_deep[None, None, :] * (1.0 - diag_sun[..., None]) ** 1.35
            + c_3b_mid[None, None, :] * (1.0 - np.abs(diag_sun[..., None] - 0.50) * 1.65).clip(0.0, 1.0)
            + c_3b_gold[None, None, :] * (diag_sun[..., None] ** 1.35)
        )
        base_diag = np.clip(base_diag, 0.05, 0.94).astype(np.float32)
        out[meadow_3b] = out[meadow_3b] * (1.0 - 0.88 * strength) + (0.28 * smooth_3b[meadow_3b] + 0.72 * base_diag[meadow_3b]) * (0.88 * strength)
        h_out[meadow_3b] *= (1.0 - 0.84 * strength)

        # Round 20: Bold, chunky, FULL-OPACITY diagonal flat-brush hog-bristle gouache slabs (60-140px broad strokes!)
        # driven by strong, coherent, travelling on-2s (12fps) ENE directional wind gusts (`eval_meadow_wind_wave_field`)!
        flat_ids_3b = (3, 7, 0, 4)
        stride_3b = max(14, int(round(20.0 * s)))
        ys_3b = np.arange(stride_3b // 2, H, stride_3b)
        xs_3b = np.arange(stride_3b // 2, W, stride_3b)
        gy_3b, gx_3b = np.meshgrid(ys_3b, xs_3b, indexing="ij")
        py_3b, px_3b = gy_3b.ravel().astype(np.float32), gx_3b.ravel().astype(np.float32)
        ord_3b = rng.permutation(len(px_3b))
        py_3b, px_3b = py_3b[ord_3b], px_3b[ord_3b]

        m3_canvas = out.copy()
        m3_h = h_out.copy()
        adv_px_3b = 112.0 * s
        for mi in range(len(px_3b)):
            # Unconditional RNG draws before mask check -> ZERO RNG desync / boiling!
            rx_off = float(rng.uniform(-0.44 * stride_3b, 0.44 * stride_3b))
            ry_off = float(rng.uniform(-0.44 * stride_3b, 0.44 * stride_3b))
            ang_jit_deg = float(rng.uniform(-12.0, 12.0))
            dab_len_base = float(rng.uniform(62.0, 138.0)) * s
            dab_wid_base = float(rng.uniform(22.0, 42.0)) * s
            dab_alp_base = float(rng.uniform(0.84, 0.96)) * strength

            jx0 = float(np.clip(px_3b[mi] + rx_off, 1.0, W - 2.0))
            jy0 = float(np.clip(py_3b[mi] + ry_off, 1.0, H - 2.0))
            ix0, iy0 = int(round(jx0)), int(round(jy0))
            if not meadow_3b_pad[iy0, ix0]:
                continue

            wc_i = float(wc_3b[iy0, ix0])
            lean_i = float(lean_3b[iy0, ix0])
            sdx_i = float(sdx_3b[iy0, ix0])
            sdy_i = float(sdy_3b[iy0, ix0])

            # Coherent directional advection along ENE wind vector (+sdx, -sdy in screen coords)
            jx = float(np.clip(jx0 + sdx_i * adv_px_3b, 1.0, W - 2.0))
            jy = float(np.clip(jy0 - sdy_i * adv_px_3b, 1.0, H - 2.0))
            ix_m, iy_m = int(round(jx)), int(round(jy))
            if not meadow_3b_pad[iy_m, ix_m]:
                jx, jy, ix_m, iy_m = jx0, jy0, ix0, iy0

            ds_i = float(diag_sun[iy_m, ix_m])
            tone_i = float(np.clip(0.38 * ds_i + 0.84 * (wc_i - 0.48) + 0.32, 0.0, 1.0))
            ang_3b = math.radians(-24.0 + ang_jit_deg) + lean_i * 1.05
            len_mul = 1.0 + 0.24 * (wc_i - 0.50)

            if tone_i > 0.72:
                kt = (tone_i - 0.72) / 0.28
                c0 = (c_3b_gold * (1.0 - kt) + c_3b_sun_hi * kt).astype(np.float32)
                c1 = (c_3b_mid * 0.32 + c_3b_gold * 0.68).astype(np.float32)
            elif tone_i > 0.42:
                kt = (tone_i - 0.42) / 0.30
                c0 = (c_3b_mid * (1.0 - kt) + c_3b_gold * kt).astype(np.float32)
                c1 = (c_3b_moss * 0.30 + c_3b_mid * 0.70).astype(np.float32)
            else:
                kt = tone_i / 0.42
                c0 = (c_3b_deep * (1.0 - kt) + c_3b_moss * kt).astype(np.float32)
                c1 = (c_3b_moss * (1.0 - 0.5 * kt) + c_3b_mid * (0.5 * kt)).astype(np.float32)

            b_a, b_h, b_v = brushes[flat_ids_3b[mi % len(flat_ids_3b)]]
            _stamp_impasto_dab(
                m3_canvas, m3_h, smooth_3b, tooth_buf,
                jx, jy,
                dab_len_base * len_mul,
                dab_wid_base,
                ang_3b, c0, c1,
                alpha_scale=dab_alp_base,
                height_scale=0.46,
                b_alpha=b_a, b_height=b_h, b_val=b_v,
                edge_tol=0.60, tooth_strength=0.18,
            )
        out[meadow_3b] = m3_canvas[meadow_3b]
        h_out[meadow_3b] = m3_h[meadow_3b]

        # Round 20: Strong coherent sunlit golden-ochre travelling wave crests & deep moss shadow troughs
        sun_patch_3b = np.clip((wc_3b - 0.42) / 0.48, 0.0, 1.0) ** 1.02
        shd_patch_3b = np.clip((0.48 - wc_3b) / 0.44, 0.0, 1.0) ** 1.08
        c_dapple_sun = np.array([0.905, 0.898, 0.385], dtype=np.float32)[None, None, :]
        c_dapple_moss = np.array([0.155, 0.275, 0.118], dtype=np.float32)[None, None, :]
        m3_pad_f = meadow_3b_pad.astype(np.float32)
        w_sun_3b = (sun_patch_3b * m3_pad_f * (0.56 * strength))[..., None]
        w_shd_3b = (shd_patch_3b * m3_pad_f * (0.44 * strength))[..., None]
        m3_canvas = m3_canvas * (1.0 - w_sun_3b) + c_dapple_sun * w_sun_3b
        m3_canvas = m3_canvas * (1.0 - w_shd_3b) + c_dapple_moss * w_shd_3b

        # Round 20: Bold, fluidly swaying directional gouache grass-streamline clusters sweeping with active gusts!
        rng_fl3 = np.random.default_rng((int(seed) + 31903) & 0xFFFFFFFF)
        c_fl3_gold = np.array([0.915, 0.898, 0.392], dtype=np.float32)
        c_fl3_oliv = np.array([0.568, 0.688, 0.275], dtype=np.float32)
        stride_fl3 = max(16, int(round(24.0 * s)))
        ys_fl3 = np.arange(stride_fl3 // 2, H, stride_fl3)
        xs_fl3 = np.arange(stride_fl3 // 2, W, stride_fl3)
        gy_fl3, gx_fl3 = np.meshgrid(ys_fl3, xs_fl3, indexing="ij")
        py_fl3, px_fl3 = gy_fl3.ravel().astype(np.float32), gx_fl3.ravel().astype(np.float32)
        ord_fl3 = rng_fl3.permutation(len(px_fl3))
        py_fl3, px_fl3 = py_fl3[ord_fl3], px_fl3[ord_fl3]
        bristle_ids_fl3 = (0, 4, 1, 5)
        m3_h_fl3 = m3_h.copy()
        for fi3 in range(len(px_fl3)):
            # Unconditional RNG draws BEFORE any mask/threshold continue!
            frx = float(rng_fl3.uniform(-0.45 * stride_fl3, 0.45 * stride_fl3))
            fry = float(rng_fl3.uniform(-0.45 * stride_fl3, 0.45 * stride_fl3))
            f_ang_jit = float(rng_fl3.uniform(-0.14, 0.14))
            f_len_base = float(rng_fl3.uniform(44.0, 78.0)) * s
            f_wid_base = float(rng_fl3.uniform(6.2, 11.2)) * s
            f_alp_jit = float(rng_fl3.uniform(0.86, 1.12))
            f_curve_sgn = 1.0 if float(rng_fl3.uniform(0.0, 1.0)) >= 0.35 else -1.0

            fx0 = float(np.clip(px_fl3[fi3] + frx, 2.0, W - 3.0))
            fy0 = float(np.clip(py_fl3[fi3] + fry, 2.0, H - 3.0))
            ifx0, ify0 = int(round(fx0)), int(round(fy0))
            if not meadow_3b_pad[ify0, ifx0]:
                continue

            wc_f = float(wc_3b[ify0, ifx0])
            if wc_f <= 0.22:
                continue

            gust_surge = float(np.clip((wc_f - 0.22) / 0.68, 0.0, 1.0))
            lean_f = float(lean_3b[ify0, ifx0])
            sdx_f = float(sdx_3b[ify0, ifx0])
            sdy_f = float(sdy_3b[ify0, ifx0])

            fx1 = float(np.clip(fx0 + sdx_f * (adv_px_3b * 1.22), 2.0, W - 3.0))
            fy1 = float(np.clip(fy0 - sdy_f * (adv_px_3b * 1.22), 2.0, H - 3.0))
            ifx1, ify1 = int(round(fx1)), int(round(fy1))
            if not meadow_3b_pad[ify1, ifx1]:
                continue

            ang_upright = math.radians(-48.0)
            ang_ene = math.radians(-19.0)
            ang_root = ang_upright * (1.0 - gust_surge) + ang_ene * gust_surge + lean_f * 0.92 + f_ang_jit
            ang_tip = ang_root + f_curve_sgn * (0.14 + 0.12 * gust_surge)
            seg_len = f_len_base * (0.76 + 0.62 * gust_surge)
            alp_fl = float(np.clip((0.36 + 0.42 * gust_surge) * f_alp_jit * strength, 0.0, 0.80))

            c_root = (c_3b_moss * (0.45 - 0.25 * gust_surge) + c_fl3_oliv * (0.55 + 0.25 * gust_surge)).astype(np.float32)
            c_tip = (c_fl3_oliv * (0.28 - 0.14 * gust_surge) + c_fl3_gold * (0.72 + 0.14 * gust_surge)).astype(np.float32)
            b_a, b_h, b_v = brushes[bristle_ids_fl3[fi3 % len(bristle_ids_fl3)] % len(brushes)]

            _stamp_impasto_dab(
                m3_canvas, m3_h_fl3, smooth_3b, tooth_buf,
                fx1, fy1, seg_len * 0.72, f_wid_base, ang_root,
                c_root, c_tip, alpha_scale=alp_fl * 0.90, height_scale=0.08,
                b_alpha=b_a, b_height=b_h, b_val=b_v, edge_tol=0.55, tooth_strength=0.14,
            )
            tip_x = float(np.clip(fx1 + math.cos(ang_root) * seg_len * 0.42, 2.0, W - 3.0))
            tip_y = float(np.clip(fy1 + math.sin(ang_root) * seg_len * 0.42, 2.0, H - 3.0))
            itx, ity = int(round(tip_x)), int(round(tip_y))
            if meadow_3b_pad[ity, itx]:
                _stamp_impasto_dab(
                    m3_canvas, m3_h_fl3, smooth_3b, tooth_buf,
                    tip_x, tip_y, seg_len * 0.62, f_wid_base * 0.74, ang_tip,
                    c_tip, c_fl3_gold, alpha_scale=alp_fl, height_scale=0.09,
                    b_alpha=b_a, b_height=b_h, b_val=b_v, edge_tol=0.55, tooth_strength=0.14,
                )

        out[meadow_3b] = m3_canvas[meadow_3b]
        h_out[meadow_3b] = m3_h[meadow_3b]

    # 1. Round 20: FULL-OPACITY Deeply Sculpted Woven Straw Hat & Curling Cream Ribbon Tails
    #    (golden-ochre/warm-amber sunlit left vs. rich burnt-sienna shaded right & underside,
    #     deep dark-olive/forest cast shadow tucked under brim + soft painterly grass tufts — ZERO wire C-hooks!)
    if int(hat_mask.sum()) >= max(120, int(0.008 * H * W)):
        hat_soft = np.clip((hat_soft_raw - 0.14) / 0.56, 0.0, 1.0)
        hy_idx, hx_idx = np.where(hat_mask)
        hx = float(np.mean(hx_idx))
        hy = float(np.mean(hy_idx))
        rx = max(24.0 * s, float(np.percentile(hx_idx, 96) - np.percentile(hx_idx, 4)) * 0.50)
        ry = max(14.0 * s, float(np.percentile(hy_idx, 96) - np.percentile(hy_idx, 4)) * 0.50)

        # 1a) Deep grounded dark-olive/forest cast shadow tucked underneath & down-right of the hat brim
        sh_dx = (xx - (hx + 0.10 * rx)) / (rx * 1.12)
        sh_dy = (yy - (hy + 0.18 * ry)) / (ry * 1.10)
        sh_r2 = sh_dx * sh_dx + sh_dy * sh_dy
        hat_cast_sh = np.clip((1.08 - sh_r2) / 0.36, 0.0, 1.0) * (1.0 - hat_soft) * (0.72 * strength)
        c_cast_forest = np.array([0.112, 0.195, 0.092], dtype=np.float32)[None, None, :]
        out = out * (1.0 - hat_cast_sh[..., None]) + c_cast_forest * hat_cast_sh[..., None]

        # 1b) Full-opacity concentric woven straw hat planes (crown top + crown side + brim!)
        dx_e = (xx - hx) / rx
        dy_e = (yy - hy) / ry
        r_ell = np.sqrt(dx_e * dx_e + dy_e * dy_e + 1e-6).astype(np.float32)
        ang_ell = np.arctan2(dy_e, dx_e).astype(np.float32)
        sun_proj = (-0.76 * dx_e - 0.65 * dy_e).astype(np.float32)

        # Distinguish crown region (upper-center dome) vs. outer brim for strong 3D sculptural volume
        dx_cr = (xx - hx) / (rx * 0.54)
        dy_cr = (yy - (hy - 0.18 * ry)) / (ry * 0.58)
        r_cr = np.sqrt(dx_cr * dx_cr + dy_cr * dy_cr + 1e-6).astype(np.float32)
        is_crown = np.clip((1.06 - r_cr) / 0.18, 0.0, 1.0)
        # Crown-to-brim cast shadow crease on right/lower side of crown
        crown_crease = np.clip((1.22 - r_cr) / 0.24, 0.0, 1.0) * (1.0 - is_crown) * np.clip(0.55 + 0.45 * dx_cr + 0.35 * dy_cr, 0.0, 1.0)

        # Crisp concentric woven straw ridge pattern
        coil_wave = np.sin(r_ell * 28.0 * math.pi * 0.5 + 0.35 * np.sin(ang_ell * 4.0))
        stitch_wave = np.cos(ang_ell * 42.0 + np.floor(r_ell * 14.0) * 1.45)
        weave_tex = (0.62 * coil_wave + 0.38 * stitch_wave * (0.45 + 0.55 * coil_wave)).astype(np.float32)

        # Rich golden-ochre / warm-amber / burnt-sienna straw palette (#E6B84C sunlit -> #8E5224 / #5A3014 shaded!)
        c_straw_cream  = np.array([0.952, 0.878, 0.545], dtype=np.float32)  # blazing sunlit crown/brim rim highlight
        c_straw_gold   = np.array([0.902, 0.722, 0.298], dtype=np.float32)  # #E6B84C golden-ochre sunlit straw
        c_straw_amber  = np.array([0.768, 0.545, 0.218], dtype=np.float32)  # warm-amber mid straw
        c_straw_sienna = np.array([0.557, 0.322, 0.141], dtype=np.float32)  # #8E5224 rich burnt-sienna shaded right
        c_straw_umber  = np.array([0.353, 0.188, 0.078], dtype=np.float32)  # #5A3014 deep umber shadow & underside

        # Compute full-opacity sculpted straw tone map (completely replaces flat geometric baseline!)
        lit_val = np.clip(
            0.54 + 0.48 * sun_proj + 0.12 * is_crown - 0.34 * crown_crease + 0.09 * weave_tex,
            0.0, 1.0,
        )
        t_u = np.clip(lit_val / 0.28, 0.0, 1.0)[..., None]
        t_s = np.clip((lit_val - 0.26) / 0.24, 0.0, 1.0)[..., None]
        t_a = np.clip((lit_val - 0.50) / 0.26, 0.0, 1.0)[..., None]
        t_c = np.clip((lit_val - 0.76) / 0.24, 0.0, 1.0)[..., None]
        hat_canvas = (
            c_straw_umber * (1.0 - t_u)
            + c_straw_sienna * (t_u * (1.0 - t_s))
            + c_straw_amber * (t_s * (1.0 - t_a))
            + c_straw_gold * (t_a * (1.0 - t_c))
            + c_straw_cream * t_c
        ).astype(np.float32)
        hat_h = (0.28 + 0.36 * weave_tex + 0.22 * is_crown) * strength

        # Dense, opaque concentric woven impasto brushstrokes (160 strokes!)
        n_hat_strokes = 160
        pick_h = rng.choice(len(hy_idx), size=min(n_hat_strokes, len(hy_idx)), replace=False)
        flat_ids_h = (3, 7, 0, 4)
        for idx_k, pi in enumerate(pick_h):
            px_k = float(hx_idx[pi])
            py_k = float(hy_idx[pi])
            dx_k = (px_k - hx) / rx
            dy_k = (py_k - hy) / ry
            tx_e = -dy_k * rx
            ty_e = dx_k * ry
            ang_k = math.atan2(ty_e, tx_e) + float(rng.uniform(-0.10, 0.10))
            lv_k = float(lit_val[int(py_k), int(px_k)])
            if lv_k > 0.72:
                c0, c1 = c_straw_cream, c_straw_gold
                h_m = 1.10 * strength
            elif lv_k > 0.48:
                c0, c1 = c_straw_gold, c_straw_amber
                h_m = 0.94 * strength
            elif lv_k > 0.26:
                c0, c1 = c_straw_amber, c_straw_sienna
                h_m = 0.84 * strength
            else:
                c0, c1 = c_straw_sienna, c_straw_umber
                h_m = 0.72 * strength
            b_a, b_h, b_v = brushes[flat_ids_h[idx_k % len(flat_ids_h)]]
            _stamp_impasto_dab(
                hat_canvas, hat_h, ref_img, tooth_buf,
                px_k, py_k,
                float(rng.uniform(22.0, 44.0)) * s,
                float(rng.uniform(5.8, 11.8)) * s,
                ang_k, c0, c1,
                float(rng.uniform(0.80, 0.95)) * strength, h_m,
                b_a, b_h, b_v, edge_tol=0.65, tooth_strength=0.26,
            )

        # Full-opacity composite of the rebuilt woven straw hat
        hat_comp = hat_soft * (~ribbon_cand).astype(np.float32) * float(np.clip(0.98 * strength, 0.0, 0.99))
        out = out * (1.0 - hat_comp[..., None]) + hat_canvas * hat_comp[..., None]
        h_out = h_out * (1.0 - hat_comp) + hat_h * hat_comp

        # 1c) Crisp ribbon band, knot & sculptural curling cream-white ribbon tails with grounded cast shadow!
        if np.any(ribbon_cand):
            c_rib_lit = np.array([0.956, 0.940, 0.886], dtype=np.float32)  # #F8F2E4 sunlit cream ribbon
            c_rib_mid = np.array([0.872, 0.878, 0.885], dtype=np.float32)  # mid cream-ivory fold
            c_rib_shd = np.array([0.706, 0.741, 0.831], dtype=np.float32)  # #B4BDD4 cool periwinkle ribbon shadow
            rib_t = np.clip((sun_proj + 0.45) / 0.95, 0.0, 1.0)[..., None]
            rib_clean = (c_rib_shd * (1.0 - rib_t) + c_rib_lit * rib_t).astype(np.float32)

            tail_anchor_x = hx + 0.24 * rx
            ribbon_band = ribbon_cand & (xx <= tail_anchor_x)
            ribbon_tails = ribbon_cand & (xx > tail_anchor_x)
            if np.any(ribbon_band):
                out[ribbon_band] = out[ribbon_band] * (1.0 - 0.94 * strength) + rib_clean[ribbon_band] * (0.94 * strength)
                h_out[ribbon_band] *= (1.0 - 0.75 * strength)

            if np.any(ribbon_tails):
                # Restore clean gouache meadow under vacated ribbon-tail pixels before painting cast shadow & waved tails
                out[ribbon_tails] = m3_canvas[ribbon_tails]
                h_out[ribbon_tails] = m3_h[ribbon_tails]

                u_tail = np.clip((xx - tail_anchor_x) / max(rx * 1.15, 24.0 * s), 0.0, 1.5).astype(np.float32)
                dy_rib = (
                    (14.5 * s) * (u_tail ** 1.12) * (lean_3b * 2.35)
                    + (4.2 * s) * (u_tail ** 1.35) * np.sin(t_breeze_3b * 1.45 - u_tail * 4.4 + 0.65)
                )
                dx_rib = (19.5 * s) * u_tail * sdx_3b + (3.0 * s) * u_tail * np.cos(t_breeze_3b * 0.95 - u_tail * 2.4)
                src_x = np.clip(xx - dx_rib, 0.0, float(W - 1)).astype(np.float32)
                src_y = np.clip(yy - dy_rib, 0.0, float(H - 1)).astype(np.float32)

                tail_mask_f = _gauss_f32(ribbon_tails.astype(np.float32), sigma=max(0.7, 1.0 * s))
                tail_w = np.clip(_bilinear_sample_2d(tail_mask_f, src_x, src_y), 0.0, 1.0)

                # Grounded dark cast shadow under the curling ribbon tails (offset down-right onto grass!)
                sh_src_x = np.clip(src_x - 5.5 * s, 0.0, float(W - 1)).astype(np.float32)
                sh_src_y = np.clip(src_y - 7.5 * s, 0.0, float(H - 1)).astype(np.float32)
                rib_sh_w = np.clip(_bilinear_sample_2d(tail_mask_f, sh_src_x, sh_src_y), 0.0, 1.0) * (1.0 - tail_w) * (0.58 * strength)
                out = out * (1.0 - rib_sh_w[..., None]) + c_cast_forest * rib_sh_w[..., None]

                # Sculptural curling cream-white ribbon tail shading (sunlit crests vs. cool periwinkle curls!)
                curl_wave = (0.5 + 0.5 * np.sin(u_tail * 5.8 - t_breeze_3b * 1.35 + wc_3b * 2.4))[..., None]
                tail_col = (c_rib_shd[None, None, :] * (1.0 - curl_wave) + c_rib_lit[None, None, :] * curl_wave).astype(np.float32)
                tw_a = (tail_w * np.clip(0.96 * strength, 0.0, 0.98))[..., None]
                out = out * (1.0 - tw_a) + tail_col * tw_a
                h_out = h_out * (1.0 - tail_w * 0.65 * strength) + (0.34 * tail_w * strength)

        # 1d) Round 20: Lush, soft painterly olive-moss & sunlit-gold grass tuft clusters nestled organically
        #     into the deep cast shadow under the hat brim (ZERO thin wire-like dark C-hooks!)
        rng_gr = np.random.default_rng((int(seed) + 80305) & 0xFFFFFFFF)
        c_tuft_deep = np.array([0.155, 0.268, 0.118], dtype=np.float32)
        c_tuft_moss = np.array([0.275, 0.422, 0.175], dtype=np.float32)
        c_tuft_gold = np.array([0.848, 0.858, 0.352], dtype=np.float32)
        tuft_angles_deg = [18.0, 38.0, 58.0, 78.0, 98.0, 118.0, 138.0, 158.0]
        for ci_g, base_deg in enumerate(tuft_angles_deg):
            for bi_g in range(3):
                th_t = math.radians(base_deg + float(rng_gr.uniform(-9.0, 9.0)))
                rad_r = float(rng_gr.uniform(0.98, 1.24))
                x0_g = hx + math.cos(th_t) * rx * rad_r
                y0_g = hy + math.sin(th_t) * ry * rad_r
                wx_g = -0.62 + (x0_g / max(float(W), 1.0) - 0.50) * 4.8
                wy_g = 0.16 + (0.50 - y0_g / max(float(H), 1.0)) * 3.0
                wc_g, lean_g, sdx_g, sdy_g = _tm_wind.eval_meadow_wind_wave_field(wx_g, wy_g, frame_idx)
                ang_g = math.radians(-26.0 + float(rng_gr.uniform(-16.0, 16.0))) + lean_g * 1.05
                dab_l = float(rng_gr.uniform(28.0, 52.0)) * s
                dab_w = float(rng_gr.uniform(9.5, 17.5)) * s
                jx_g = float(np.clip(x0_g + sdx_g * 22.0 * s, 2.0, W - 3.0))
                jy_g = float(np.clip(y0_g - sdy_g * 22.0 * s, 2.0, H - 3.0))
                c0_g = c_tuft_deep if (bi_g == 0) else c_tuft_moss
                c1_g = c_tuft_moss if (bi_g == 0) else (c_tuft_moss * (0.45 - 0.25 * wc_g) + c_tuft_gold * (0.55 + 0.25 * wc_g)).astype(np.float32)
                b_a, b_h, b_v = brushes[(ci_g + bi_g) % 4]
                _stamp_impasto_dab(
                    out, h_out, ref_img, tooth_buf,
                    jx_g, jy_g, dab_l, dab_w, ang_g,
                    c0_g, c1_g,
                    alpha_scale=float(rng_gr.uniform(0.68, 0.86)) * strength,
                    height_scale=0.18 * strength,
                    b_alpha=b_a, b_height=b_h, b_val=b_v,
                    edge_tol=0.95, tooth_strength=0.18,
                )

    # 2. Round 20: FULL-OPACITY Chiseled Angular Pleated White Linen Skirt
    #    (eliminates flat uniform blue-striped fan! Thick angular cream-white sunlit planes `#FBF7EE`
    #     alternating with deep sculptural cool periwinkle-lavender shadow valleys `#8E9EC6`-`#6E7FA8`!)
    if int(skirt_mask.sum()) >= max(100, int(0.006 * H * W)):
        skirt_soft = np.clip((skirt_soft_raw - 0.14) / 0.56, 0.0, 1.0)
        sy_idx, sx_idx = np.where(skirt_mask)

        ox_sk = -0.05 * float(W)
        oy_sk = 1.14 * float(H)
        dx_sk = xx - ox_sk
        dy_sk = yy - oy_sk
        ang_sk = np.arctan2(dy_sk, dx_sk).astype(np.float32)
        rad_sk = np.sqrt(dx_sk * dx_sk + dy_sk * dy_sk + 1e-6).astype(np.float32)
        r_sk_max = max(32.0 * s, float(np.percentile(rad_sk[skirt_mask], 95)))
        hem_band_w = np.clip((rad_sk / r_sk_max - 0.58) / 0.42, 0.0, 1.0).astype(np.float32)

        # Grounded deep dark-olive cast shadow tucked underneath the skirt hem edge
        sh_sk_soft = _gauss_f32(skirt_mask.astype(np.float32), sigma=max(5.0, 9.0 * s))
        sh_sk_off = np.zeros_like(sh_sk_soft)
        sh_ox = max(2, int(round(8.0 * s)))
        sh_oy = max(2, int(round(6.0 * s)))
        sh_sk_off[sh_oy:, sh_ox:] = sh_sk_soft[:-sh_oy, :-sh_ox]
        sk_cast_a = np.clip(sh_sk_off * (1.0 - skirt_soft) * (0.72 * strength), 0.0, 0.72)
        c_sk_cast = np.array([0.115, 0.205, 0.095], dtype=np.float32)[None, None, :]
        out = out * (1.0 - sk_cast_a[..., None]) + c_sk_cast * sk_cast_a[..., None]

        # Hand-sculpted asymmetric angular linen pleat planes (replaces flat uniform baseline stripes!)
        ang_deg_sk = np.degrees(ang_sk)
        r_norm_sk = np.clip(rad_sk / r_sk_max, 0.0, 1.15)
        # Asymmetric chiseled pleat profile: crisp sunlit ridge -> sharp angular drop into deep periwinkle valley!
        pleat_arg = (ang_deg_sk + 56.0) * (math.pi / 13.5) + 0.42 * np.sin((ang_deg_sk + 48.0) * (math.pi / 27.0)) - 0.18 * r_norm_sk
        pleat_saw = np.sin(pleat_arg) + 0.36 * np.sin(2.0 * pleat_arg + 0.45)
        # Sharp chiseled planar step between sunlit linen planes and deep periwinkle-lavender shadow valleys
        is_trough = np.clip((-pleat_saw - 0.12) / 0.28, 0.0, 1.0)
        is_deep_v = np.clip((-pleat_saw - 0.48) / 0.32, 0.0, 1.0)
        is_crest  = np.clip((pleat_saw - 0.05) / 0.26, 0.0, 1.0)

        c_linen_cream = np.array([0.956, 0.942, 0.896], dtype=np.float32)  # #FBF7EE sunlit cream-white linen plane
        c_linen_warm  = np.array([0.905, 0.892, 0.858], dtype=np.float32)  # warm-ivory mid linen plane
        c_linen_peri  = np.array([0.557, 0.620, 0.776], dtype=np.float32)  # #8E9EC6 sculptural cool periwinkle-lavender valley
        c_linen_deep  = np.array([0.431, 0.498, 0.659], dtype=np.float32)  # #6E7FA8 deep periwinkle-lavender fold crease

        sk_canvas = (
            c_linen_warm[None, None, :] * (1.0 - is_crest[..., None]) * (1.0 - is_trough[..., None])
            + c_linen_cream[None, None, :] * is_crest[..., None]
            + (c_linen_peri[None, None, :] * (1.0 - is_deep_v[..., None]) + c_linen_deep[None, None, :] * is_deep_v[..., None]) * is_trough[..., None]
        ).astype(np.float32)
        sk_h = (0.35 + is_crest * 0.36 - is_trough * 0.26) * strength

        # Bold diagonal palette-knife impasto planes carving chiseled angular cloth folds!
        n_sk_strokes = 88
        pick_s = rng.choice(len(sy_idx), size=min(n_sk_strokes, len(sy_idx)), replace=False)
        flat_ids_sk = (3, 7)
        for idx_k, pi in enumerate(pick_s):
            px_k = float(sx_idx[pi])
            py_k = float(sy_idx[pi])
            ang_k = float(ang_sk[int(py_k), int(px_k)]) + float(rng.uniform(-0.05, 0.05))
            tr_k = float(is_trough[int(py_k), int(px_k)])
            dv_k = float(is_deep_v[int(py_k), int(px_k)])
            cr_k = float(is_crest[int(py_k), int(px_k)])
            if dv_k > 0.45:
                c0, c1 = c_linen_deep, c_linen_peri
                h_m = 0.42 * strength
            elif tr_k > 0.45:
                c0, c1 = c_linen_peri, c_linen_deep
                h_m = 0.50 * strength
            elif cr_k > 0.45:
                c0, c1 = c_linen_cream, c_linen_warm
                h_m = 0.68 * strength
            else:
                c0, c1 = c_linen_warm, c_linen_cream
                h_m = 0.56 * strength
            b_a, b_h, b_v = brushes[flat_ids_sk[idx_k % len(flat_ids_sk)]]
            _stamp_impasto_dab(
                sk_canvas, sk_h, ref_img, tooth_buf,
                px_k, py_k,
                float(rng.uniform(32.0, 62.0)) * s,
                float(rng.uniform(9.5, 18.5)) * s,
                ang_k, c0, c1,
                float(rng.uniform(0.84, 0.96)) * strength, h_m,
                b_a, b_h, b_v, edge_tol=0.65, tooth_strength=0.16,
            )

        # Breeze ripple along the scalloped lower hem edge coupled to `eval_meadow_wind_wave_field`
        rip_amp = (7.4 * s) * hem_band_w * (lean_3b * 2.8 + 0.55 * np.sin(t_breeze_3b * 1.15 + ang_sk * 7.0 + 0.4))
        sk_src_x = np.clip(xx - np.cos(ang_sk) * rip_amp, 0.0, float(W - 1)).astype(np.float32)
        sk_src_y = np.clip(yy - np.sin(ang_sk) * rip_amp, 0.0, float(H - 1)).astype(np.float32)
        skirt_soft_rip = np.clip(_bilinear_sample_2d(skirt_soft, sk_src_x, sk_src_y), 0.0, 1.0)
        sk_canvas_rip = _bilinear_sample_rgb(sk_canvas, sk_src_x, sk_src_y)
        sk_h_rip = _bilinear_sample_2d(sk_h, sk_src_x, sk_src_y)

        # Full-opacity composite of the chiseled linen skirt
        out[skirt_mask] = m3_canvas[skirt_mask]
        sk_comp = skirt_soft_rip * float(np.clip(0.98 * strength, 0.0, 0.99))
        out = out * (1.0 - sk_comp[..., None]) + sk_canvas_rip * sk_comp[..., None]
        h_out = h_out * (1.0 - sk_comp) + sk_h_rip * sk_comp

        # Soft painterly grass-blade contact overlap along the bottom skirt edge (NO thin wire C-hooks!)
        rng_skg = np.random.default_rng((int(seed) + 90305) & 0xFFFFFFFF)
        c_sk_moss = np.array([0.195, 0.332, 0.142], dtype=np.float32)
        c_sk_mid  = np.array([0.448, 0.568, 0.228], dtype=np.float32)
        c_sk_gold = np.array([0.858, 0.865, 0.355], dtype=np.float32)
        sk_edge_ang = np.linspace(math.radians(-74.0), math.radians(-12.0), 7)
        for si_g, sa_rad in enumerate(sk_edge_ang):
            for sbi in range(2):
                a_j = float(sa_rad) + float(rng_skg.uniform(-0.08, 0.08))
                r_j = r_sk_max * float(rng_skg.uniform(0.99, 1.09))
                x0_s = ox_sk + math.cos(a_j) * r_j
                y0_s = oy_sk + math.sin(a_j) * r_j
                if not (4.0 <= x0_s <= W - 4.0 and 4.0 <= y0_s <= H - 4.0):
                    continue
                wx_s = -0.62 + (x0_s / max(float(W), 1.0) - 0.50) * 4.8
                wy_s = 0.16 + (0.50 - y0_s / max(float(H), 1.0)) * 3.0
                wc_s, lean_s, sdx_s, sdy_s = _tm_wind.eval_meadow_wind_wave_field(wx_s, wy_s, frame_idx)
                ang_s = math.radians(-24.0 + float(rng_skg.uniform(-16.0, 16.0))) + lean_s * 1.05
                jx_s = float(np.clip(x0_s + sdx_s * 18.0 * s, 2.0, W - 3.0))
                jy_s = float(np.clip(y0_s - sdy_s * 18.0 * s, 2.0, H - 3.0))
                c_b_s = c_sk_moss if (sbi == 1) else c_sk_mid
                c_r_s = (c_sk_mid * (0.45 - 0.25 * wc_s) + c_sk_gold * (0.55 + 0.25 * wc_s)).astype(np.float32)
                b_a, b_h, b_v = brushes[(si_g + sbi) % 4]
                _stamp_impasto_dab(
                    out, h_out, ref_img, tooth_buf,
                    jx_s, jy_s,
                    float(rng_skg.uniform(26.0, 46.0)) * s,
                    float(rng_skg.uniform(8.5, 15.0)) * s,
                    ang_s, c_b_s, c_r_s,
                    alpha_scale=float(rng_skg.uniform(0.65, 0.84)) * strength,
                    height_scale=0.16 * strength,
                    b_alpha=b_a, b_height=b_h, b_val=b_v,
                    edge_tol=0.95, tooth_strength=0.18,
                )

    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out


def sculpt_twilight_grass_and_petals(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    img_f32: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 1.0,
    is_night: bool = True,
    seed: int = 20250501,
    frame_idx: int = 0,
    override_mask_out: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 15: Elevate `05-05a` twilight meadow atmosphere with:
      1) Rich warm-amber backlit grass-blade rim catchlights carved against cool twilight
         indigo/violet meadow hollows (with directional wind-swept dry-brush taper and
         cold-press paper tooth modulation — keeping shadows rich indigo/violet rather than murky brown).
      2) Delicate feathered twilight-ivory / pale-amber micro-glow around floating petals in `05-05a`
         bridging seamlessly into the `05-05b` veined macro petal and `05-06` white-night finale.

    Strictly palette-safe (zero pink/magenta, cyan/teal, pure black/white) and bit-exact on-2s locked.
    """
    st = float(np.clip(strength, 0.0, 1.0))
    if st <= 1e-4:
        return canvas, height_buf

    H, W, _ = img_f32.shape
    s = float(H) / 540.0
    hold_step = int(frame_idx) // 2  # Bit-exact on-2s lock!
    t_breeze = float(hold_step) / 12.0
    rng = np.random.default_rng((int(seed) ^ 0x1505A15) & 0xFFFFFFFF)

    r_ch = img_f32[..., 0]
    g_ch = img_f32[..., 1]
    b_ch = img_f32[..., 2]
    luma = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch).astype(np.float32)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / (cmax + 1e-5), 0.0).astype(np.float32)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u_x = xx / max(float(W - 1), 1.0)
    v_y = yy / max(float(H - 1), 1.0)

    # Horseshoe framing zone for 05-05a upward subjective meadow view (bottom & outer flanks)
    flank_dist = np.abs(u_x - 0.50) * 2.0  # 0 at center, 1 at left/right edges
    horseshoe_zone = (v_y > (0.62 - 0.42 * np.power(flank_dist, 1.15)))

    # 1. Detect twilight framing grass silhouette (catch 100% of baseline straight V-triangle tips!)
    if is_night:
        # Deep indigo/navy silhouette blades against brighter blue twilight sky
        grass_raw = horseshoe_zone & (luma < 0.295)
    else:
        # Early dusk olive/gold grass along bottom & outer flanks (including bright yellow-green tips!)
        grass_raw = horseshoe_zone & (g_ch > b_ch + 0.020) & (luma < 0.86)

    grass_f = grass_raw.astype(np.float32)
    grass_area = float(np.mean(grass_f))

    # 0. Round 3 + Round 14: Cohesive Broad-Brush Atmospheric Sky & Rounded-Blocky Lone Twilight Cloud (`05-05a`)!
    #    Detect the lone twilight cloud in BOTH early dusk (`is_night=False`) and deep twilight (`is_night=True`)
    #    so we can cleanly replace its legacy jagged horizontal comb-tooth silhouette with a crisp
    #    superellipse (`p=2.7`) rounded-blocky gouache puff cloud (warm dusk-cream -> cool nocturnal periwinkle-blue).
    upper_sky_zone = (~grass_raw) & (v_y > 0.05) & (v_y < 0.48) & (u_x > 0.22) & (u_x < 0.96)
    sky_med_luma = float(np.median(luma[upper_sky_zone])) if np.any(upper_sky_zone) else (0.28 if is_night else 0.68)
    if is_night:
        lone_cld_cand = upper_sky_zone & (luma > sky_med_luma + 0.042) & (luma < 0.72) & (sat < 0.72)
    else:
        lone_cld_cand = upper_sky_zone & (luma > max(0.74, sky_med_luma + 0.075)) & (sat < 0.30)
    lone_cld_mask = np.zeros((H, W), dtype=bool)
    min_lone_cld_px = max(140, int(0.006 * H * W))
    if int(lone_cld_cand.sum()) >= min_lone_cld_px:
        cld_bridge = (_gauss_f32(lone_cld_cand.astype(np.float32), sigma=max(1.4, 2.2 * s)) > 0.24) | lone_cld_cand
        cld_comp = _largest_component_mask(cld_bridge, ds=2 if H >= 360 else 1) & lone_cld_cand
        if int(cld_comp.sum()) >= min_lone_cld_px:
            lone_cld_mask = cld_comp

    cloud_twi = lone_cld_mask | ((~grass_raw) & (luma > (0.68 if is_night else 0.78)) & (sat < 0.22))
    sky_twi_soft = np.clip(
        1.0 - _gauss_f32((grass_raw | cloud_twi).astype(np.float32), sigma=max(2.0, 3.2 * s)) * 1.25,
        0.0, 1.0,
    ).astype(np.float32)
    if float(np.mean(sky_twi_soft)) > 0.12:
        twi_smooth = _gauss_f32(img_f32, sigma=max(2.6, 4.2 * s))
        w_twi_dis = (0.82 * st * sky_twi_soft)[..., None]
        canvas = canvas * (1.0 - w_twi_dis) + twi_smooth * w_twi_dis
        height_buf = height_buf * (1.0 - 0.84 * st * sky_twi_soft)

        rng_sky_t = np.random.default_rng((int(seed) ^ 0x3505A33) & 0xFFFFFFFF)
        twi_sky_c = canvas.copy()
        twi_sky_h = height_buf.copy()
        flat_ids_t = (0, 3, 4, 7)
        for ti_s in range(34):
            sx_t = float(rng_sky_t.uniform(0.04 * W, 0.96 * W))
            sy_t = float(rng_sky_t.uniform(0.04 * H, 0.86 * H))
            isx, isy = int(np.clip(round(sx_t), 0, W - 1)), int(np.clip(round(sy_t), 0, H - 1))
            if grass_raw[isy, isx] or cloud_twi[isy, isx]:
                continue
            base_st = twi_smooth[isy, isx]
            dv_st = float(rng_sky_t.uniform(-0.048, 0.052))
            c0_st = pal.apply_painterly_temp_shift(base_st, dv_st, temp_strength=0.42, min_val=0.05, max_val=0.94)
            c1_st = pal.apply_painterly_temp_shift(base_st, -0.55 * dv_st, temp_strength=0.42, min_val=0.05, max_val=0.94)
            b_a, b_h, b_v = brushes[flat_ids_t[ti_s % len(flat_ids_t)]]
            ang_st = -0.08 + 0.04 * math.sin(t_breeze * 0.5 + ti_s * 0.4) + float(rng_sky_t.uniform(-0.14, 0.14))
            _stamp_impasto_dab(
                twi_sky_c, twi_sky_h, img_f32, tooth_buf,
                sx_t, sy_t,
                float(rng_sky_t.uniform(86.0, 152.0)) * s,
                float(rng_sky_t.uniform(26.0, 44.0)) * s,
                ang_st, c0_st, c1_st,
                float(rng_sky_t.uniform(0.18, 0.30)) * st,
                0.14 * st,
                b_a, b_h, b_v, edge_tol=0.28, tooth_strength=0.30,
            )

        # Round 9: Gently layered, wind-drifting dusk-cloud brushwork building atmospheric flow into 05-05b!
        c_dusk_lit = (
            np.array([0.415, 0.525, 0.795], dtype=np.float32) if is_night
            else np.array([0.895, 0.842, 0.688], dtype=np.float32)
        )
        c_dusk_shd = (
            np.array([0.145, 0.218, 0.468], dtype=np.float32) if is_night
            else np.array([0.525, 0.578, 0.682], dtype=np.float32)
        )
        rng_dc = np.random.default_rng((int(seed) ^ 0x9505A11) & 0xFFFFFFFF)
        for dci in range(16):
            base_u_dc = float(rng_dc.uniform(-0.08, 1.08))
            drift_dc = 0.085 * t_breeze * (0.75 + 0.45 * (dci % 3))
            cx_dc = ((base_u_dc + drift_dc) % 1.24 - 0.12) * W
            cy_dc = float(rng_dc.uniform(0.08, 0.62)) * H + 7.5 * s * math.sin(t_breeze * 1.15 + dci * 0.7)
            icx, icy = int(np.clip(round(cx_dc), 0, W - 1)), int(np.clip(round(cy_dc), 0, H - 1))
            if grass_raw[icy, icx]:
                continue
            loc_sky = twi_smooth[icy, icx]
            c0_dc = (0.38 * loc_sky + 0.62 * c_dusk_lit).astype(np.float32)
            c1_dc = (0.44 * loc_sky + 0.56 * c_dusk_shd).astype(np.float32)
            ang_dc = -0.09 + 0.08 * math.sin(t_breeze * 0.9 + dci * 0.55) + float(rng_dc.uniform(-0.08, 0.08))
            b_a, b_h, b_v = brushes[flat_ids_t[(dci + 1) % len(flat_ids_t)]]
            _stamp_impasto_dab(
                twi_sky_c, twi_sky_h, img_f32, tooth_buf,
                cx_dc, cy_dc,
                float(rng_dc.uniform(128.0, 224.0)) * s,
                float(rng_dc.uniform(26.0, 46.0)) * s,
                ang_dc, c0_dc, c1_dc,
                float(rng_dc.uniform(0.24, 0.38)) * st,
                0.15 * st,
                b_a, b_h, b_v, edge_tol=0.38, tooth_strength=0.26,
            )

        canvas = canvas * (1.0 - sky_twi_soft[..., None]) + twi_sky_c * sky_twi_soft[..., None]
        height_buf = height_buf * (1.0 - sky_twi_soft) + twi_sky_h * sky_twi_soft

    # 0b. Round 14: Resculpt the `05-05a` Lone Twilight Cloud with clean superellipse (`p=2.7`)
    #     rounded-blocky gouache puffs (eliminating legacy horizontal comb-tooth edges while preserving
    #     warm dusk-cream -> cool nocturnal periwinkle-blue emotional luminance transition!)
    if np.any(lone_cld_mask):
        cy_l, cx_l = np.where(lone_cld_mask)
        x0_lc, x1_lc = float(np.percentile(cx_l, 2)), float(np.percentile(cx_l, 98))
        y0_lc, y1_lc = float(np.percentile(cy_l, 2)), float(np.percentile(cy_l, 98))
        cx_lc = 0.5 * (x0_lc + x1_lc)
        cy_lc = 0.5 * (y0_lc + y1_lc) + 0.08 * (y1_lc - y0_lc)
        rx_lc = max(28.0 * s, 0.52 * (x1_lc - x0_lc))
        ry_lc = max(12.0 * s, 0.62 * (y1_lc - y0_lc))

        # Step A: Cleanly inpaint old jagged horizontal comb-tooth lone cloud back into local twilight sky
        lc_dil = _gauss_f32(lone_cld_mask.astype(np.float32), sigma=max(2.6, 4.2 * s))
        lc_inpaint = np.clip((lc_dil - 0.025) / 0.14, 0.0, 1.0) * (~grass_raw).astype(np.float32)
        lc_sky_valid = np.clip(1.0 - np.clip(lc_dil * 3.8, 0.0, 1.0), 0.0, 1.0) * (~grass_raw).astype(np.float32)
        sig_lc = max(14.0, 24.0 * s)
        den_lc = _gauss_f32(lc_sky_valid, sigma=sig_lc)
        num_lc = _gauss_f32(canvas * lc_sky_valid[..., None], sigma=sig_lc)
        lc_fill = num_lc / np.maximum(den_lc[..., None], 1e-4)
        lc_fill = np.clip(lc_fill * (1.0 + 0.015 * tooth_buf[..., None]), 0.038, 0.955).astype(np.float32)
        canvas = canvas * (1.0 - (lc_inpaint * st)[..., None]) + lc_fill * (lc_inpaint * st)[..., None]
        height_buf = height_buf * (1.0 - lc_inpaint * 0.72 * st)

        # Step B: Paint crisp superellipse (p=2.7) rounded-blocky gouache puff lone twilight cloud!
        bx0_lc = max(0, int(math.floor(cx_lc - rx_lc * 1.25)) - 4)
        bx1_lc = min(W, int(math.ceil(cx_lc + rx_lc * 1.25)) + 4)
        by0_lc = max(0, int(math.floor(cy_lc - ry_lc * 1.55)) - 4)
        by1_lc = min(H, int(math.ceil(cy_lc + ry_lc * 0.95)) + 4)
        if bx1_lc > bx0_lc + 2 and by1_lc > by0_lc + 2:
            yy_lc, xx_lc = np.mgrid[by0_lc:by1_lc, bx0_lc:bx1_lc].astype(np.float32)
            lu_lc = (xx_lc - float(cx_lc)) / float(rx_lc)
            lv_lc = (yy_lc - float(cy_lc)) / float(ry_lc)
            tooth_lc = (
                0.50 * np.sin(lu_lc * 56.0 + lv_lc * 30.0 + 1.7)
                + 0.32 * np.cos(lu_lc * 108.0 - lv_lc * 62.0 + 0.9)
                + 0.18 * np.sin(lu_lc * 182.0 + lv_lc * 96.0 - 0.6)
            ).astype(np.float32)
            wob_lc = (
                0.60 * np.sin(lu_lc * 9.5 + lv_lc * 6.0 + 2.1)
                + 0.40 * np.cos(lu_lc * 16.0 - lv_lc * 9.5 - 1.1)
            ).astype(np.float32)
            # Chunky rounded-blocky twilight cumulus puffs (negative lv_lc is UP!)
            twi_puffs = [
                (+0.20, -0.44, 0.36, 0.56, True),   # Main right-of-center hero dome
                (-0.18, -0.26, 0.38, 0.44, True),   # Left-mid chunky dome
                (-0.56, -0.06, 0.36, 0.34, False),  # Left rounded shoulder puff
                (+0.58, -0.10, 0.34, 0.36, False),  # Right rounded shoulder puff
                ( 0.00,  0.04, 0.72, 0.32, False),  # Clean flat-bottomed body base
            ]
            sdf_lc = np.full(lu_lc.shape, 1e3, dtype=np.float32)
            crown_lc = np.zeros(lu_lc.shape, dtype=np.float32)
            for (pu_t, pv_t, ru_t, rv_t, is_h) in twi_puffs:
                ux_t = (lu_lc - pu_t) / ru_t
                uy_t = (lv_lc - pv_t) / rv_t
                d_t = (np.abs(ux_t) ** 2.7 + np.abs(uy_t) ** 2.7) ** (1.0 / 2.7) - 1.0
                d_t = d_t + (wob_lc * 0.026 + tooth_lc * 0.010)
                sdf_lc = np.minimum(sdf_lc, d_t)
                in_d = np.clip((0.05 - d_t) / 0.16, 0.0, 1.0)
                if is_h:
                    sun_f = np.clip(0.56 - 0.42 * ux_t - 0.64 * uy_t, 0.0, 1.0)
                    crown_lc = np.maximum(crown_lc, in_d * (sun_f ** 1.25))

            lv_base_lc = 0.24 + wob_lc * 0.022
            d_bot_lc = (lv_lc - (lv_base_lc + 0.06)) / 0.26
            sdf_lc = np.maximum(sdf_lc, d_bot_lc)
            edge_w_lc = max(0.032, 2.2 / max(float(ry_lc), 14.0))
            a_lc = np.clip((0.0 - sdf_lc) / edge_w_lc + 0.5, 0.0, 1.0)
            a_lc = (a_lc * a_lc * (3.0 - 2.0 * a_lc)).astype(np.float32)

            if is_night:
                # Cool nocturnal periwinkle-blue lit tops & deep slate-indigo flat underside (preserves twilight luma!)
                c_lc_top   = np.array([0.525, 0.635, 0.882], dtype=np.float32)
                c_lc_body  = np.array([0.405, 0.515, 0.795], dtype=np.float32)
                c_lc_under = np.array([0.238, 0.328, 0.595], dtype=np.float32)
                cld_op = 0.88
            else:
                # Warm dusk-cream lit tops & clean flat cool-slate-periwinkle underside!
                c_lc_top   = np.array([0.952, 0.916, 0.772], dtype=np.float32)
                c_lc_body  = np.array([0.922, 0.896, 0.818], dtype=np.float32)
                c_lc_under = np.array([0.625, 0.662, 0.758], dtype=np.float32)
                cld_op = 0.95

            dist_b_lc = (lv_base_lc + 0.06) - lv_lc
            sh_t_lc = np.clip(1.0 - dist_b_lc / 0.38, 0.0, 1.0)
            sh_st_lc = np.clip((sh_t_lc - 0.34) / 0.28, 0.0, 1.0)
            sh_st_lc = sh_st_lc * sh_st_lc * (3.0 - 2.0 * sh_st_lc)
            cw_lc = np.clip((crown_lc - 0.32) / 0.34, 0.0, 1.0)[..., None]
            c_lc_b = c_lc_body[None, None, :] * (1.0 - cw_lc) + c_lc_top[None, None, :] * cw_lc
            c_lc_f = c_lc_b * (1.0 - sh_st_lc[..., None]) + c_lc_under[None, None, :] * sh_st_lc[..., None]
            c_lc_f = np.clip(c_lc_f * (1.0 + 0.016 * tooth_lc[..., None]), 0.04, 0.955).astype(np.float32)

            a_lc_eff = (a_lc * cld_op * st)[..., None]
            roi_lc = canvas[by0_lc:by1_lc, bx0_lc:bx1_lc]
            canvas[by0_lc:by1_lc, bx0_lc:bx1_lc] = roi_lc * (1.0 - a_lc_eff) + c_lc_f * a_lc_eff
            height_buf[by0_lc:by1_lc, bx0_lc:bx1_lc] += a_lc * (0.24 * st)
            if override_mask_out is not None:
                override_mask_out[:] = np.maximum(override_mask_out, lc_inpaint * st)
                override_mask_out[by0_lc:by1_lc, bx0_lc:bx1_lc] = np.maximum(
                    override_mask_out[by0_lc:by1_lc, bx0_lc:bx1_lc], a_lc * st,
                )

    # Palette-safe twilight pigments (zero pink/magenta, cyan/teal, pure black/white)
    c_indigo_hollow = np.array([0.088, 0.106, 0.275], dtype=np.float32)  # cool twilight indigo shadow
    c_violet_hollow = np.array([0.132, 0.138, 0.335], dtype=np.float32)  # rich indigo-violet hollow
    c_amber_deep    = np.array([0.785, 0.560, 0.255], dtype=np.float32)  # warm backlit burnished amber
    c_amber_rim     = np.array([0.895, 0.695, 0.345], dtype=np.float32)  # luminous warm-amber rim catchlight
    c_amber_tip     = np.array([0.935, 0.805, 0.485], dtype=np.float32)  # crisp golden-amber backlit tip
    c_petal_outer   = np.array([0.855, 0.745, 0.515], dtype=np.float32)  # pale-amber outer micro-glow
    c_petal_inner   = np.array([0.935, 0.885, 0.745], dtype=np.float32)  # twilight-ivory inner micro-glow

    if grass_area > 0.015:
        # Round 13: Replace rigid geometric V-triangle baseline grass spikes on `05-05a` with graceful,
        # multi-segment curved tapering organic gouache grass blades fanning naturally from lower-left,
        # bottom, and lower-right edges (strictly on-2s locked via `t_breeze`, zero neon/cyan, 0 forbidden colors!).
        # Step 1a: Cleanly inpaint the old straight V-triangle grass tips back into the smooth twilight sky
        #          (using multi-scale normalized Gaussian convolution strictly inside horseshoe_zone!)
        grass_dil = _gauss_f32(grass_f, sigma=max(2.2, 3.6 * s))
        inpaint_mask = np.clip((grass_dil - 0.025) / 0.14, 0.0, 1.0) * horseshoe_zone.astype(np.float32)
        # Keep any bright floating petals/clouds outside the grass mask untouched
        sky_valid = np.clip(1.0 - np.clip(grass_dil * 3.6, 0.0, 1.0), 0.0, 1.0) * (~cloud_twi).astype(np.float32)
        # Fine + broad normalized sky fill so deep lower corners get the exact local twilight sky color
        sig_f = max(12.0, 22.0 * s)
        sig_b = max(34.0, 62.0 * s)
        den_f = _gauss_f32(sky_valid, sigma=sig_f)
        den_b = _gauss_f32(sky_valid, sigma=sig_b)
        num_f = _gauss_f32(canvas * sky_valid[..., None], sigma=sig_f)
        num_b = _gauss_f32(canvas * sky_valid[..., None], sigma=sig_b)
        fill_f = num_f / np.maximum(den_f[..., None], 1e-4)
        fill_b = num_b / np.maximum(den_b[..., None], 1e-4)
        # Fallback to median open-sky color where even broad Gaussian has tiny support
        open_sky_pts = sky_valid > 0.5
        if np.any(open_sky_pts):
            sky_med = np.median(canvas[open_sky_pts], axis=0).astype(np.float32)
        else:
            sky_med = np.array([0.16, 0.26, 0.52] if is_night else [0.64, 0.70, 0.74], dtype=np.float32)
        w_f = np.clip(den_f / 0.18, 0.0, 1.0)[..., None]
        w_b = np.clip(den_b / 0.06, 0.0, 1.0)[..., None]
        sky_fill = fill_f * w_f + (fill_b * w_b + sky_med[None, None, :] * (1.0 - w_b)) * (1.0 - w_f)
        # Blend subtle cold-press tooth into inpainted sky so it matches surrounding painterly sky seamlessly
        sky_fill = np.clip(sky_fill * (1.0 + 0.018 * tooth_buf[..., None]), 0.038, 0.955).astype(np.float32)
        inp_a = (inpaint_mask * np.clip(1.0 * st, 0.0, 1.0))[..., None]
        canvas = canvas * (1.0 - inp_a) + sky_fill * inp_a
        height_buf = height_buf * (1.0 - inpaint_mask * 0.75 * st)

        # Step 1b: Paint 3 tiers of graceful, multi-segment curved tapering organic gouache grass blades!
        # - Early dusk (not is_night, e.g. KF #00): warm backlit golden-amber/ochre sunlit edges + deep olive-moss undersides
        # - Deep twilight (is_night, e.g. KF #08): deep nocturnal Prussian-indigo silhouettes + delicate pale-blue/periwinkle
        #   moonlight rim glints along upper curve edges (hue ~223 deg, zero neon/cyan, 0 forbidden colors!)
        import upward_grass_and_props as _ugp

        if is_night:
            c_g_deep = np.array([0.068, 0.092, 0.228], dtype=np.float32)  # deep nocturnal Prussian-indigo
            c_g_mid  = np.array([0.098, 0.132, 0.295], dtype=np.float32)  # rich Prussian-indigo mid silhouette
            c_g_lit  = np.array([0.142, 0.184, 0.368], dtype=np.float32)  # soft twilight-indigo upper blade
            c_g_rim  = np.array([0.565, 0.655, 0.885], dtype=np.float32)  # delicate pale-blue/periwinkle moonlight rim
            c_g_tip  = np.array([0.685, 0.755, 0.925], dtype=np.float32)  # moonlit silver-periwinkle upper-curve glint
        else:
            c_g_deep = np.array([0.195, 0.275, 0.125], dtype=np.float32)  # deep olive-moss underside
            c_g_mid  = np.array([0.395, 0.485, 0.195], dtype=np.float32)  # lush dusk olive-sage midtone
            c_g_lit  = np.array([0.645, 0.695, 0.285], dtype=np.float32)  # warm sunlit dusk meadow blade
            c_g_rim  = np.array([0.925, 0.785, 0.365], dtype=np.float32)  # warm backlit golden-amber/ochre sunlit edge
            c_g_tip  = np.array([0.945, 0.855, 0.475], dtype=np.float32)  # luminous golden-ochre tip catchlight

        # Paint blades in a fresh buffer and composite softly with `st` so strength=0 is exact no-op
        blade_canvas = canvas.copy()
        rng_bg = np.random.default_rng((int(seed) ^ 0x130505A) & 0xFFFFFFFF)
        # Airy central sky opening with curved lower-left & lower-right blades framing naturally through (0.70..0.74, 0.68)!
        ocx_g, ocy_g = 0.500 * W, 0.445 * H
        base_rx_g, base_ry_g = 0.355 * W, 0.395 * H

        def _border_root(cos_t: float, sin_t: float, margin_f: float):
            tx_h = ((W - ocx_g) / cos_t) if cos_t > 1e-4 else ((-ocx_g / cos_t) if cos_t < -1e-4 else 1e9)
            ty_h = ((H - ocy_g) / sin_t) if sin_t > 1e-4 else ((-ocy_g / sin_t) if sin_t < -1e-4 else 1e9)
            d_r = min(max(tx_h, 10.0), max(ty_h, 10.0)) + margin_f * W
            return ocx_g + cos_t * d_r, ocy_g + sin_t * d_r

        # Continuous horseshoe perimeter fanning from lower-right -> bottom -> lower-left (keeping center sky open!)
        th_start_g = math.radians(-18.0)
        th_span_g = math.radians(216.0)

        # 3 depth tiers: far delicate curving tips -> mid arching clumps -> bold foreground framing arches
        twi_tiers = [
            # (n_clumps, n_sub, hw_r_f, hw_t_f, reach_m, body_col, rim_col, tip_col, sag_lo, sag_hi, multi_seg)
            (32, 3, 0.0056, 0.00065, 0.84, c_g_lit,  c_g_rim, c_g_tip, 0.16, 0.27, False),
            (30, 3, 0.0102, 0.00095, 0.94, c_g_mid,  c_g_rim, c_g_tip, 0.18, 0.30, True),
            (28, 2, 0.0160, 0.00135, 1.06, c_g_deep, c_g_rim, c_g_tip, 0.16, 0.28, True),
        ]

        for t_idx, (n_cl, n_sub, hw_rf, hw_tf, reach_m, col_b, col_r, col_t, s_lo, s_hi, use_mseg) in enumerate(twi_tiers):
            for ci in range(n_cl):
                u_c = (ci + float(rng_bg.uniform(0.14, 0.86))) / float(n_cl)
                th_b = th_start_g + th_span_g * u_c
                ct_b, st_b = math.cos(th_b), math.sin(th_b)
                rx_r, ry_r = _border_root(ct_b, st_b, float(rng_bg.uniform(0.032, 0.075)))

                # Organic wild-meadow tuft modulation (distinct arched clumps + airy valleys!)
                mod_g = (
                    1.00
                    - 0.05 * st_b
                    + 0.082 * math.cos(4.0 * th_b + 0.55)
                    + 0.060 * math.sin(7.0 * th_b - 0.85)
                )
                if st_b < -0.05:
                    mod_g *= (1.0 + 0.15 * min(1.0, (-st_b - 0.05) / 0.30))
                op_rx = base_rx_g * mod_g
                op_ry = base_ry_g * mod_g

                # Coherent on-2s harmonic twilight breeze wave
                x_w = ct_b * 1.35 + st_b * 0.35
                gust = (
                    0.32 * math.sin(3.10 * t_breeze - 2.15 * x_w + 0.21 * ci)
                    + 0.18 * math.cos(4.85 * t_breeze - 3.20 * x_w + 0.70)
                )

                # Natural bilateral arch direction: right-side blades arch gracefully up & left-inward;
                # left-side blades arch gracefully up & right-inward; bottom blades sway organically!
                if ct_b > 0.18:
                    curve_sgn = -1.0 if ((ci % 5) != 0) else 0.75
                elif ct_b < -0.18:
                    curve_sgn = +1.0 if ((ci % 5) != 0) else -0.75
                else:
                    curve_sgn = +1.0 if ((ci % 2) == 0) else -1.0

                for bi in range(n_sub):
                    fan_off = (bi - 0.5 * (n_sub - 1)) * float(rng_bg.uniform(0.028, 0.058))
                    th_i = th_b + fan_off
                    len_j = float(rng_bg.uniform(0.84, 1.16))
                    # Tip target inside the framing horseshoe
                    tx_0 = ocx_g + math.cos(th_i) * (op_rx * reach_m * len_j)
                    ty_0 = ocy_g + math.sin(th_i) * (op_ry * reach_m * len_j)
                    r_lat = (bi - 0.5 * (n_sub - 1)) * hw_rf * W * 0.90
                    x0_b = rx_r - st_b * r_lat
                    y0_b = ry_r + ct_b * r_lat

                    # Apply breeze sway rotation around root
                    sw_a = (gust + 0.12 * math.sin(4.1 * t_breeze + 0.4 * bi + 0.18 * ci)) * 0.11
                    cs_w, sn_w = math.cos(sw_a), math.sin(sw_a)
                    vx_b, vy_b = tx_0 - x0_b, ty_0 - y0_b
                    x1_b = x0_b + vx_b * cs_w - vy_b * sn_w
                    y1_b = y0_b + vx_b * sn_w + vy_b * cs_w
                    L_b = math.hypot(x1_b - x0_b, y1_b - y0_b)
                    if L_b < 8.0:
                        continue

                    sag_mag = float(rng_bg.uniform(s_lo, s_hi))
                    sag_b = (curve_sgn * sag_mag + 0.045 * gust) * L_b
                    w_j = float(rng_bg.uniform(0.74, 1.18))
                    hw_r = hw_rf * W * w_j
                    hw_t = hw_tf * W * float(rng_bg.uniform(0.80, 1.15))

                    # Subtle organic hue/value variation per blade (zero muddy noise!)
                    c_b_j = np.clip(col_b * float(rng_bg.uniform(0.92, 1.08)), 0.042, 0.93).astype(np.float32)
                    has_rim = (bi == 0) or ((ci + bi) % 2 == 0)
                    rim_c = col_r if has_rim else None

                    if use_mseg and L_b > 28.0 * s:
                        # Multi-segment graceful curved tapering organic gouache blade:
                        # Segment 1 (lower-to-mid arching stalk) -> Segment 2 (tangent-continuous recurved tapering tip!)
                        tx_u, ty_u = (x1_b - x0_b) / L_b, (y1_b - y0_b) / L_b
                        nx_u, ny_u = -ty_u, tx_u
                        # Joint at u=0.58 along the primary curve
                        u_j = 0.58
                        sag_at_j = 4.0 * sag_b * u_j * (1.0 - u_j)
                        xj = x0_b + (x1_b - x0_b) * u_j + nx_u * sag_at_j
                        yj = y0_b + (y1_b - y0_b) * u_j + ny_u * sag_at_j
                        hw_mid = hw_r * 0.46 + hw_t * 0.54
                        # Draw lower curved stalk
                        _ugp._draw_tapered_blade(
                            blade_canvas, x0_b, y0_b, xj, yj, sag_b * 0.34,
                            hw_r, hw_mid, None, c_b_j,
                            col_rim=rim_c, alpha=0.98,
                        )
                        # Draw upper recurved tapering tip with gentle botanical droop + luminous rim/tip glint
                        tip_droop_x = x1_b + nx_u * (curve_sgn * 0.06 * L_b)
                        tip_droop_y = y1_b + ny_u * (curve_sgn * 0.06 * L_b) + (5.5 * s)
                        c_upper = (0.70 * c_b_j + 0.30 * c_g_lit).astype(np.float32)
                        _ugp._draw_tapered_blade(
                            blade_canvas, xj, yj, tip_droop_x, tip_droop_y, sag_b * 0.28,
                            hw_mid * 1.04, hw_t, None, c_upper,
                            col_rim=(col_t if has_rim else col_r), alpha=0.96,
                        )
                    else:
                        _ugp._draw_tapered_blade(
                            blade_canvas, x0_b, y0_b, x1_b, y1_b, sag_b,
                            hw_r, hw_t, None, c_b_j,
                            col_rim=rim_c, alpha=0.96,
                        )

        # Blend sculpted curved grass cleanly onto canvas & add subtle impasto ridge relief
        blade_delta = np.max(np.abs(blade_canvas - canvas), axis=-1)
        blade_w = np.clip(blade_delta * 6.0, 0.0, 1.0)
        canvas = canvas * (1.0 - st) + blade_canvas * st
        height_buf = height_buf + blade_w * (0.28 * st)
        if override_mask_out is not None:
            # Ensure final impasto blend does NOT leak baseline straight V-triangle ghosts back into 05-05a!
            override_mask_out[:] = np.maximum(override_mask_out, np.maximum(inpaint_mask, blade_w) * st)

    # 2. Delicate feathered twilight-ivory / pale-amber micro-glow around floating petals in 05-05a
    # Isolate bright neutral/warm floating petals in the open sky (strictly excluding blue cobalt ink drops & large clouds!)
    sky_open = ~grass_raw
    petal_cand = (
        sky_open
        & (luma > (0.48 if is_night else 0.78))
        & (sat < 0.36)
        & (r_ch >= b_ch * 0.80)
        & (g_ch >= b_ch * 0.82)
    )
    if np.any(petal_cand):
        # Connected-component filter on 2x downsampled mask for speed & exact cloud rejection
        ds = 2 if min(H, W) >= 360 else 1
        pm_ds = petal_cand[::ds, ::ds]
        hd, wd = pm_ds.shape
        visited = np.zeros((hd, wd), dtype=np.bool_)
        ys_p, xs_p = np.where(pm_ds)
        max_petal_area = max(12, int(0.0085 * hd * wd))  # Rejects large clouds (~3-8% area), keeps all petals!
        min_petal_area = 2
        petal_mask = np.zeros((H, W), dtype=np.float32)
        petal_centers = []

        for py0, px0 in zip(ys_p.tolist(), xs_p.tolist()):
            if visited[py0, px0]:
                continue
            stack = [(py0, px0)]
            visited[py0, px0] = True
            comp = []
            while stack:
                cy_c, cx_c = stack.pop()
                comp.append((cy_c, cx_c))
                for dy_c, dx_c in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny_c, nx_c = cy_c + dy_c, cx_c + dx_c
                    if 0 <= ny_c < hd and 0 <= nx_c < wd and (not visited[ny_c, nx_c]) and pm_ds[ny_c, nx_c]:
                        visited[ny_c, nx_c] = True
                        stack.append((ny_c, nx_c))
            if min_petal_area <= len(comp) <= max_petal_area:
                c_arr = np.asarray(comp, dtype=np.int32)
                my_c = float(np.mean(c_arr[:, 0])) * ds
                mx_c = float(np.mean(c_arr[:, 1])) * ds
                y_min = max(0, int(np.min(c_arr[:, 0])) * ds - ds)
                y_max = min(H, int(np.max(c_arr[:, 0])) * ds + ds * 2)
                x_min = max(0, int(np.min(c_arr[:, 1])) * ds - ds)
                x_max = min(W, int(np.max(c_arr[:, 1])) * ds + ds * 2)
                petal_mask[y_min:y_max, x_min:x_max] = np.maximum(
                    petal_mask[y_min:y_max, x_min:x_max],
                    petal_cand[y_min:y_max, x_min:x_max].astype(np.float32),
                )
                petal_centers.append((mx_c, my_c, math.sqrt(float(len(comp)) * ds * ds)))

        if petal_centers:
            # Feathered two-ring twilight-ivory / pale-amber micro-glow modulated by cold-press paper tooth
            glow_inner = _gauss_f32(petal_mask, sigma=max(1.8, 3.0 * s))
            glow_outer = _gauss_f32(petal_mask, sigma=max(4.0, 6.8 * s))
            ext_gate = np.clip(1.0 - petal_mask * 0.88, 0.12, 1.0)
            tooth_g = np.clip(0.74 + 0.34 * tooth_buf, 0.42, 1.10).astype(np.float32)

            w_out = np.clip(glow_outer * 1.35 * ext_gate * tooth_g * (0.44 if is_night else 0.24) * st, 0.0, 0.46)[..., None]
            w_in = np.clip(glow_inner * 1.55 * ext_gate * tooth_g * (0.54 if is_night else 0.30) * st, 0.0, 0.56)[..., None]
            canvas = canvas * (1.0 - w_out) + c_petal_outer[None, None, :] * w_out
            canvas = canvas * (1.0 - w_in) + c_petal_inner[None, None, :] * w_in

            # Gently warm the petal core rim & add delicate impasto height so petals bridge into 05-05b!
            w_core = (petal_mask * (0.28 if is_night else 0.16) * st)[..., None]
            canvas = canvas * (1.0 - w_core) + c_petal_inner[None, None, :] * w_core
            height_buf = height_buf + petal_mask * (0.42 * st)

    # 3. Round 10: Gentle, short, softly curved luminous pale-blue / warm-cream painterly pollen drifts
    #    and soft floating firefly-like dabs (replaces thin straight vertical rain/meteor streaks with
    #    magical floating meadow pollen/petals building soft atmospheric flow into 05-05b, on-2s locked!).
    rng_mt = np.random.default_rng((int(seed) ^ 0x9505A77) & 0xFFFFFFFF)
    c_pollen_cream = (
        np.array([0.862, 0.838, 0.728], dtype=np.float32) if is_night
        else np.array([0.924, 0.858, 0.618], dtype=np.float32)
    )
    c_pollen_blue = (
        np.array([0.568, 0.678, 0.892], dtype=np.float32) if is_night
        else np.array([0.848, 0.772, 0.565], dtype=np.float32)
    )
    c_pollen_glow = (
        np.array([0.468, 0.585, 0.835], dtype=np.float32) if is_night
        else np.array([0.868, 0.798, 0.592], dtype=np.float32)
    )
    mote_canvas = canvas.copy()
    mote_h = height_buf.copy()
    n_motes = 24 if is_night else 16
    bristle_ids_p = (0, 1, 2, 4, 5, 6)
    for mi_t in range(n_motes):
        u0_m = float(rng_mt.uniform(0.08, 0.92))
        v0_m = float(rng_mt.uniform(0.12, 0.78))
        spd_m = float(rng_mt.uniform(0.065, 0.125))
        # Gentle floating breeze arc curving softly upward-rightward (organic meadow pollen buoyancy!)
        u_m = (u0_m + spd_m * t_breeze * 0.85 + 0.032 * math.sin(t_breeze * 1.35 + mi_t * 0.85)) % 0.94 + 0.03
        v_m = (v0_m - spd_m * t_breeze * 0.45 + 0.026 * math.cos(t_breeze * 1.15 + mi_t * 0.65)) % 0.74 + 0.06
        mx_t = u_m * float(W)
        my_t = v_m * float(H)
        imx, imy = int(np.clip(round(mx_t), 0, W - 1)), int(np.clip(round(my_t), 0, H - 1))
        if grass_raw[imy, imx]:
            continue
        # Gentle horizontal-diagonal organic breeze angle (avoiding vertical falling rain-streak alignment!)
        breeze_ang = math.radians(float(rng_mt.uniform(-38.0, 18.0))) + 0.24 * math.sin(t_breeze * 1.1 + mi_t * 0.9)
        curve_bend = float(rng_mt.uniform(-0.55, 0.55))
        drift_len = float(rng_mt.uniform(7.5, 14.5)) * s
        drift_wid = float(rng_mt.uniform(3.2, 5.8)) * s
        is_warm_dab = (mi_t % 3 != 0)
        c_core = c_pollen_cream if is_warm_dab else c_pollen_blue
        c_tail = c_pollen_blue if is_warm_dab else c_pollen_glow
        b_a, b_h, b_v = brushes[bristle_ids_p[mi_t % len(bristle_ids_p)] % len(brushes)]

        # 3a) Short, softly curved 2-segment luminous pollen drift wisp (soft luminance falloff, never a straight streak!)
        for si_p in range(2):
            t_p = (float(si_p) + 0.5) / 2.0
            ang_p = breeze_ang + curve_bend * (t_p - 0.5)
            dx_p = -math.cos(ang_p) * drift_len * (0.28 + 0.34 * t_p)
            dy_p = -math.sin(ang_p) * drift_len * (0.28 + 0.34 * t_p)
            w_alp = float(rng_mt.uniform(0.13, 0.22) if is_night else rng_mt.uniform(0.11, 0.19)) * (1.0 - 0.35 * t_p) * st
            _stamp_impasto_dab(
                mote_canvas, mote_h, img_f32, tooth_buf,
                mx_t + dx_p, my_t + dy_p,
                drift_len * 0.62, drift_wid * (1.05 - 0.28 * t_p), ang_p,
                c_tail, c_core,
                w_alp,
                0.08 * st,
                b_a, b_h, b_v, edge_tol=0.72, tooth_strength=0.20,
            )

        # 3b) Soft floating firefly-like painterly halo + gentle warm-cream/pale-blue pollen dab
        glow_r = float(rng_mt.uniform(6.2, 10.6)) * s
        _stamp_impasto_dab(
            mote_canvas, mote_h, img_f32, tooth_buf,
            mx_t, my_t,
            glow_r * 1.15, glow_r, breeze_ang,
            c_pollen_glow, c_tail,
            float(rng_mt.uniform(0.14, 0.23) if is_night else rng_mt.uniform(0.11, 0.18)) * st,
            0.06 * st,
            b_a, b_h, b_v, edge_tol=0.78, tooth_strength=0.16,
        )
        core_r = float(rng_mt.uniform(2.8, 4.8)) * s
        _stamp_impasto_dab(
            mote_canvas, mote_h, img_f32, tooth_buf,
            mx_t, my_t,
            core_r * 1.25, core_r, breeze_ang,
            c_core, c_tail,
            float(rng_mt.uniform(0.28, 0.44) if is_night else rng_mt.uniform(0.22, 0.36)) * st,
            0.12 * st,
            b_a, b_h, b_v, edge_tol=0.75, tooth_strength=0.18,
        )
    canvas = canvas * (1.0 - sky_twi_soft[..., None]) + mote_canvas * sky_twi_soft[..., None]
    height_buf = height_buf * (1.0 - sky_twi_soft) + mote_h * sky_twi_soft

    return np.clip(canvas, 0.032, 0.962).astype(np.float32), height_buf


# ---------------------------------------------------------------------------
# 5. Main Impasto Synthesis Entry Point
# ---------------------------------------------------------------------------

def apply_kinetic_dry_brush_smear(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 0.0,
    mode: str = "whip_pan",
    velocity: float = 0.0,
    seed: int = 20250501,
    frame_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Round 17: Velocity-gated dry-brush kinetic smear / wake brushwork.

    Strictly gated by `velocity` in [0, 1] and locked on-2s (`frame_idx // 2`) so:
      - `mode="whip_pan"` (`05-02`): paints tangential wind-swept dry-brush motion wakes
        around the rolling sky center coupled to rotational velocity, easing cleanly to
        crisp stillness when `velocity -> 0` at the settle.
      - `mode="ascent_periphery"` (`05-03b -> 05-04a`): paints subtle vertical/radial
        velocity-gated dry-brush pull along the outer frame periphery while strictly
        protecting the central hero straw hat, linen skirt, and Amy's overhead silhouette.
    """
    eff = float(np.clip(strength, 0.0, 1.0)) * float(np.clip(velocity, 0.0, 1.0))
    if eff <= 0.025:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    out = canvas.copy()
    h_out = height_buf.copy()

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    hold_step = int(frame_idx) // 2
    rng = np.random.default_rng((int(seed) + 17052 + hold_step * 1091) & 0xFFFFFFFF)

    # Tooth-modulated dry-brush mask so smear reads like dry gouache dragged over Arches paper
    tooth_dry = np.clip(0.55 + 0.90 * (tooth_buf - 0.5), 0.18, 1.0).astype(np.float32)

    if mode == "whip_pan":
        cx, cy = 0.47 * float(W), 0.45 * float(H)
        dx = xx - cx
        dy = yy - cy
        rr = np.sqrt(dx * dx + dy * dy + 1e-6)
        r_norm = np.clip(rr / (0.54 * float(W)), 0.0, 1.35)
        # Stronger tangential drag toward outer/mid sky & grass tips; keep inner zenith airy
        rad_gate = np.clip((r_norm - 0.22) / 0.62, 0.0, 1.0).astype(np.float32)
        # Unit circular tangent (counter-clockwise / whip-roll direction)
        tx = (-dy / rr).astype(np.float32)
        ty = (dx / rr).astype(np.float32)

        # 1) Subtle directional dry-brush tangential wake drag (3-tap trailing smear gated by tooth & velocity)
        step_px = (3.2 + 7.5 * eff) * s
        w_trail = (0.28 * eff * rad_gate * tooth_dry)[..., None]
        s1 = _bilinear_sample_rgb(out, xx - tx * step_px * 0.55, yy - ty * step_px * 0.55)
        s2 = _bilinear_sample_rgb(out, xx - tx * step_px * 1.15, yy - ty * step_px * 1.15)
        s3 = _bilinear_sample_rgb(out, xx - tx * step_px * 1.85, yy - ty * step_px * 1.85)
        smear_avg = (0.48 * s1 + 0.34 * s2 + 0.18 * s3).astype(np.float32)
        out = out * (1.0 - w_trail) + smear_avg * w_trail

        # 2) Tangential tapered dry-brush wake strokes anchored in mid-outer band
        n_wakes = int(round(18 + 30 * eff))
        for wi in range(n_wakes):
            ang_pos = float(rng.uniform(0.0, 2.0 * math.pi))
            rad_w = float(rng.uniform(0.24, 0.66)) * float(H)
            px = float(np.clip(cx + rad_w * math.cos(ang_pos), 4.0, W - 5.0))
            py = float(np.clip(cy + rad_w * math.sin(ang_pos), 4.0, H - 5.0))
            ix, iy = int(round(px)), int(round(py))
            base_c = ref_img[iy, ix]
            luma_loc = float(0.2126 * base_c[0] + 0.7152 * base_c[1] + 0.0722 * base_c[2])
            if luma_loc > 0.72:
                # Warm golden-cream sunlit cloud wake
                c_tip = np.array([0.944, 0.916, 0.798], dtype=np.float32)
                c0 = (base_c * 0.64 + c_tip * 0.36).astype(np.float32)
                c1 = (base_c * 0.78 + c_tip * 0.22).astype(np.float32)
            else:
                # Soft sky / cool periwinkle or sunlit grass wake
                c0 = np.clip(base_c * 1.03, 0.04, 0.94).astype(np.float32)
                c1 = np.clip(base_c * 0.96, 0.04, 0.94).astype(np.float32)
            tang_ang = ang_pos + 0.5 * math.pi + float(rng.uniform(-0.08, 0.08))
            b_a, b_h, b_v = brushes[(wi * 3 + 2) % len(brushes)]
            _stamp_impasto_dab(
                out, h_out, ref_img, tooth_buf,
                px, py,
                float(rng.uniform(34.0, 68.0)) * (0.65 + 0.60 * eff) * s,
                float(rng.uniform(3.2, 7.2)) * s,
                tang_ang, c0, c1,
                float(rng.uniform(0.14, 0.26)) * eff,
                0.38 * eff,
                b_a, b_h, b_v, edge_tol=0.24, tooth_strength=0.52,
            )
    else:
        # mode == "ascent_periphery" (`05-03b -> 05-04a`):
        # Radial/vertical periphery dry-brush pull while strictly protecting central hero zone!
        cx, cy = 0.50 * float(W), 0.50 * float(H)
        nx = (xx - cx) / (0.50 * float(W))
        ny = (yy - cy) / (0.50 * float(H))
        r_ell = np.sqrt(nx * nx * 0.92 + ny * ny * 1.08 + 1e-6)
        # Zero inside r_ell <= 0.52 (hero straw hat, linen skirt & Amy's overhead silhouette stay 100% crisp!)
        periph_gate = np.clip((r_ell - 0.52) / 0.44, 0.0, 1.0).astype(np.float32)
        periph_gate = periph_gate * periph_gate * (3.0 - 2.0 * periph_gate)

        # Blend radial outward pull with gentle vertical upward sweep
        vx = (nx / r_ell) * 0.72
        vy = (ny / r_ell) * 0.72 - 0.28
        v_len = np.sqrt(vx * vx + vy * vy + 1e-6)
        vx = (vx / v_len).astype(np.float32)
        vy = (vy / v_len).astype(np.float32)

        step_px = (2.4 + 5.2 * eff) * s
        w_pull = (0.24 * eff * periph_gate * tooth_dry)[..., None]
        s1 = _bilinear_sample_rgb(out, xx - vx * step_px * 0.65, yy - vy * step_px * 0.65)
        s2 = _bilinear_sample_rgb(out, xx - vx * step_px * 1.40, yy - vy * step_px * 1.40)
        out = out * (1.0 - w_pull) + (0.60 * s1 + 0.40 * s2) * w_pull

        # Outer periphery dry-brush streaks (strictly outside r_ell > 0.60!)
        n_periph = int(round(16 + 24 * eff))
        for pi in range(n_periph):
            ang_p = float(rng.uniform(0.0, 2.0 * math.pi))
            rad_e = float(rng.uniform(0.66, 1.04))
            px = float(np.clip(cx + rad_e * 0.50 * float(W) * math.cos(ang_p), 4.0, W - 5.0))
            py = float(np.clip(cy + rad_e * 0.50 * float(H) * math.sin(ang_p), 4.0, H - 5.0))
            ix, iy = int(round(px)), int(round(py))
            if float(periph_gate[iy, ix]) < 0.18:
                continue
            base_c = ref_img[iy, ix]
            c0 = np.clip(base_c * 1.02, 0.04, 0.94).astype(np.float32)
            c1 = np.clip(base_c * 0.95, 0.04, 0.94).astype(np.float32)
            pull_ang = math.atan2(float(vy[iy, ix]), float(vx[iy, ix])) + float(rng.uniform(-0.10, 0.10))
            b_a, b_h, b_v = brushes[(pi * 5 + 1) % len(brushes)]
            _stamp_impasto_dab(
                out, h_out, ref_img, tooth_buf,
                px, py,
                float(rng.uniform(24.0, 48.0)) * (0.65 + 0.50 * eff) * s,
                float(rng.uniform(3.4, 7.5)) * s,
                pull_ang, c0, c1,
                float(rng.uniform(0.14, 0.25)) * eff * float(periph_gate[iy, ix]),
                0.32 * eff,
                b_a, b_h, b_v, edge_tol=0.22, tooth_strength=0.50,
            )

    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out


def apply_sakuga_speed_lines_and_smear(
    canvas: np.ndarray,
    height_buf: np.ndarray,
    ref_img: np.ndarray,
    tooth_buf: np.ndarray,
    brushes: list,
    strength: float = 0.0,
    mode: str = "whip_roll",
    velocity: float = 0.0,
    seed: int = 20250501,
    frame_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Anime sakuga velocity-coupled directional speed-lines, kinetic smear ribbons & radial acceleration.

    Strictly gated by `velocity` in [0, 1] and locked on-2s (`frame_idx // 2`) so calm/settled
    frames remain 100% crisp painterly stillness while peak-velocity action cuts gain unmistakable
    hand-painted anime kinetic energy:
      - `mode="lateral_rush"` (`05-01b`): low-angled horizontal gouache speed-lines & smear ribbons
        along the sky/meadow skim vector.
      - `mode="whip_roll"` (`05-02`): spiral-tangential + radial-inward anime speed-lines & smear
        ribbons coupled to the -188 deg whip-roll velocity.
      - `mode="radial_ascent"` (`05-03b -> 05-04a`): radial outward periphery speed-lines & kinetic
        pull ribbons strictly protecting the central hero silhouette (r_ell <= 0.50).
    """
    eff = float(np.clip(strength, 0.0, 1.0)) * float(np.clip(velocity, 0.0, 1.0))
    if eff <= 0.025:
        return canvas, height_buf

    H, W, _ = ref_img.shape
    s = float(H) / 540.0
    out = canvas.copy()
    h_out = height_buf.copy()

    hold_step = int(frame_idx) // 2
    rng = np.random.default_rng((int(seed) + 20105 + hold_step * 1361) & 0xFFFFFFFF)

    c_cream_hi = np.array([0.946, 0.916, 0.774], dtype=np.float32)
    c_sky_peri = np.array([0.625, 0.728, 0.878], dtype=np.float32)
    c_olive_dk = np.array([0.232, 0.318, 0.168], dtype=np.float32)
    c_indigo_dk = np.array([0.165, 0.232, 0.445], dtype=np.float32)

    if mode == "lateral_rush":
        n_lines = int(round(14 + 26 * eff))
        for i in range(n_lines):
            # Focus speed ribbons on outer upper/lower bands + occasional mid-meadow streak
            if i % 4 == 0:
                py = float(rng.uniform(0.05, 0.26)) * float(H)
                c0, c1 = c_cream_hi, c_sky_peri
            elif i % 4 == 1:
                py = float(rng.uniform(0.74, 0.96)) * float(H)
                c0, c1 = c_olive_dk, c_cream_hi
            else:
                py = float(rng.uniform(0.28, 0.72)) * float(H)
                ix_s = int(np.clip(rng.uniform(0.1, 0.9) * (W - 1), 0, W - 1))
                iy_s = int(np.clip(py, 0, H - 1))
                loc = ref_img[iy_s, ix_s]
                c0 = (loc * 0.52 + c_cream_hi * 0.48).astype(np.float32)
                c1 = np.clip(loc * 0.94, 0.04, 0.94).astype(np.float32)
            px = float(rng.uniform(0.04, 0.96)) * float(W)
            ang = math.radians(-float(rng.uniform(2.5, 9.5)))
            length_px = float(rng.uniform(70.0, 165.0)) * (0.65 + 0.60 * eff) * s
            width_px = float(rng.uniform(2.2, 6.2)) * s
            b_a, b_h, b_v = brushes[(i * 3) % len(brushes)]
            _stamp_impasto_dab(
                out, h_out, ref_img, tooth_buf,
                px, py, length_px, width_px, ang, c0, c1,
                float(rng.uniform(0.20, 0.38)) * eff,
                0.42 * eff,
                b_a, b_h, b_v, edge_tol=0.45, tooth_strength=0.46,
            )
    elif mode == "whip_roll":
        cx, cy = 0.47 * float(W), 0.45 * float(H)
        n_lines = int(round(18 + 30 * eff))
        for i in range(n_lines):
            ang_p = float(rng.uniform(0.0, 2.0 * math.pi))
            is_radial = (i % 3 == 0)
            rad_px = float(rng.uniform(0.32, 0.68) if not is_radial else rng.uniform(0.42, 0.72)) * float(H)
            px = float(np.clip(cx + rad_px * math.cos(ang_p), 6.0, W - 7.0))
            py = float(np.clip(cy + rad_px * math.sin(ang_p), 6.0, H - 7.0))
            if is_radial:
                stroke_ang = ang_p + math.radians(float(rng.uniform(14.0, 28.0)))
                length_px = float(rng.uniform(54.0, 118.0)) * (0.65 + 0.60 * eff) * s
                width_px = float(rng.uniform(2.0, 4.8)) * s
                c0, c1 = c_cream_hi, c_sky_peri
            else:
                stroke_ang = ang_p + 0.5 * math.pi + float(rng.uniform(-0.08, 0.08))
                length_px = float(rng.uniform(62.0, 138.0)) * (0.65 + 0.65 * eff) * s
                width_px = float(rng.uniform(2.8, 7.6)) * s
                c0 = c_cream_hi if (i % 2 == 0) else c_indigo_dk
                c1 = c_sky_peri if (i % 2 == 0) else c_olive_dk
            b_a, b_h, b_v = brushes[(i * 5 + 1) % len(brushes)]
            _stamp_impasto_dab(
                out, h_out, ref_img, tooth_buf,
                px, py, length_px, width_px, stroke_ang, c0, c1,
                float(rng.uniform(0.18, 0.34)) * eff,
                0.44 * eff,
                b_a, b_h, b_v, edge_tol=0.42, tooth_strength=0.48,
            )
    else:
        # mode == "radial_ascent" (`05-03b -> 05-04a`):
        # Energetic radial outward anime speed-lines along the frame periphery, strictly protecting hero center (r_ell <= 0.50)!
        cx, cy = 0.50 * float(W), 0.50 * float(H)
        n_lines = int(round(16 + 28 * eff))
        for i in range(n_lines):
            ang_p = float(rng.uniform(0.0, 2.0 * math.pi))
            rad_e = float(rng.uniform(0.64, 1.04))
            px = float(np.clip(cx + rad_e * 0.50 * float(W) * math.cos(ang_p), 6.0, W - 7.0))
            py = float(np.clip(cy + rad_e * 0.50 * float(H) * math.sin(ang_p), 6.0, H - 7.0))
            ix, iy = int(round(px)), int(round(py))
            loc = ref_img[iy, ix]
            c0 = (loc * 0.45 + c_cream_hi * 0.55).astype(np.float32) if (i % 2 == 0) else (loc * 0.55 + c_olive_dk * 0.45).astype(np.float32)
            c1 = np.clip(loc * 0.94, 0.04, 0.94).astype(np.float32)
            stroke_ang = math.atan2(py - cy, px - cx) + float(rng.uniform(-0.07, 0.07))
            length_px = float(rng.uniform(46.0, 108.0)) * (0.65 + 0.55 * eff) * s
            width_px = float(rng.uniform(2.2, 5.6)) * s
            b_a, b_h, b_v = brushes[(i * 3 + 2) % len(brushes)]
            _stamp_impasto_dab(
                out, h_out, ref_img, tooth_buf,
                px, py, length_px, width_px, stroke_ang, c0, c1,
                float(rng.uniform(0.18, 0.34)) * eff,
                0.38 * eff,
                b_a, b_h, b_v, edge_tol=0.38, tooth_strength=0.48,
            )
        # Round 5: Strictly enforce pixel-level peripheral protection mask (r_ell > 0.50 ONLY -> zero strokes over central hero!)
        yy_r, xx_r = np.mgrid[0:H, 0:W].astype(np.float32)
        r_ell = np.sqrt(
            ((xx_r - cx) / max(0.50 * float(W), 1.0)) ** 2
            + ((yy_r - cy) / max(0.50 * float(H), 1.0)) ** 2
        ).astype(np.float32)
        periph_mask = np.clip((r_ell - 0.50) / 0.12, 0.0, 1.0).astype(np.float32)
        out = canvas * (1.0 - periph_mask[..., None]) + out * periph_mask[..., None]
        h_out = height_buf * (1.0 - periph_mask) + h_out * periph_mask

    return np.clip(out, 0.032, 0.962).astype(np.float32), h_out


def apply_sakuga_impact_frame_accent(
    img_f32: np.ndarray,
    strength: float = 0.0,
    mode: str = "daylight_gold",
    frame_idx: int = 0,
) -> np.ndarray:
    """Brief, punchy anime sakuga high-contrast tonal snap, rim-light flare & negative-space silhouette beat.

    Strictly palette-safe (`0` forbidden colors: deep indigo-olive shadows >= 0.045, warm sunlit
    cream-gold / moonlit silver-blue highlights <= 0.955, zero pure #000000/#FFFFFF, zero pink/cyan).
    Locked deterministically so on-2s frames remain stable.
    """
    st = float(np.clip(strength, 0.0, 1.0))
    if st <= 1e-4:
        return img_f32

    H, W, _ = img_f32.shape
    luma = (0.2126 * img_f32[..., 0] + 0.7152 * img_f32[..., 1] + 0.0722 * img_f32[..., 2]).astype(np.float32)
    gx, gy = _sobel_xy(luma)
    edge_mag = np.sqrt(gx * gx + gy * gy + 1e-8)
    edge_norm = np.clip(edge_mag / (float(np.percentile(edge_mag, 88)) + 1e-5), 0.0, 1.0)

    if mode in ("nocturnal_indigo", "white_night_cobalt"):
        c_neg = np.array([0.055, 0.088, 0.245], dtype=np.float32)[None, None, :]
        c_rim = np.array([0.845, 0.885, 0.952], dtype=np.float32)[None, None, :]
        c_hi  = np.array([0.925, 0.875, 0.725], dtype=np.float32)[None, None, :]
        shd_thr, hi_thr = 0.28, 0.56
    else:
        c_neg = np.array([0.138, 0.195, 0.145], dtype=np.float32)[None, None, :]
        c_rim = np.array([0.952, 0.916, 0.758], dtype=np.float32)[None, None, :]
        c_hi  = np.array([0.954, 0.928, 0.812], dtype=np.float32)[None, None, :]
        shd_thr, hi_thr = 0.46, 0.72

    # 1) High-contrast S-curve silhouette snap (deepens dark troughs toward negative-space ink, lifts bright crests)
    neg_w = (np.clip((shd_thr - luma) / max(shd_thr, 0.12), 0.0, 1.0) ** 1.35 * (0.48 * st))[..., None]
    hi_w = (np.clip((luma - hi_thr) / max(1.0 - hi_thr, 0.12), 0.0, 1.0) ** 1.20 * (0.42 * st))[..., None]
    out = img_f32 * (1.0 - neg_w) + c_neg * neg_w
    out = out * (1.0 - hi_w) + c_hi * hi_w

    # 2) Crisp backlit rim-light flare along high-gradient silhouette edges
    rim_w = (np.clip((edge_norm - 0.35) / 0.65, 0.0, 1.0) * (0.46 * st))[..., None]
    out = out * (1.0 - rim_w) + c_rim * rim_w

    return np.clip(out, 0.036, 0.956).astype(np.float32)


def apply_impasto_brushwork(
    img_f32: np.ndarray,
    tooth_buf: np.ndarray,
    strength: float = 1.0,
    brush_scale: float = 1.0,
    ridge_strength: float = 0.55,
    temp_split: float = 0.52,
    scene_lighting_mode: str = "daylight",
    seed: int = 20250501,
    frame_idx: int = 0,
    prev_img: Optional[np.ndarray] = None,
    flow_uv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    wind_advect_strength: float = 1.0,
    depth: Optional[np.ndarray] = None,
    velocity_energy: float = 0.55,
    overhead_figure_integrate: float = 0.0,
    macro_petal_sculpt: float = 0.0,
    rolling_sky_sculpt: float = 0.0,
    backlit_plume_sculpt: float = 0.0,
    white_night_particle_sculpt: float = 0.0,
    straw_hat_skirt_sculpt: float = 0.0,
    horizon_cumulus_sculpt: float = 0.0,
    twilight_grass_petal_sculpt: float = 0.0,
    kinetic_smear_strength: float = 0.0,
    kinetic_smear_mode: str = "whip_pan",
    kinetic_smear_velocity: float = 0.0,
    sakuga_speed_lines_strength: float = 0.0,
    sakuga_speed_lines_mode: str = "whip_roll",
    sakuga_speed_lines_velocity: float = 0.0,
    sakuga_05_04b_arrival_gust: float = 0.0,
    sakuga_05_05b_lead_swirl: float = 0.0,
    sakuga_05_06a_arrival_drift: float = 0.0,
) -> np.ndarray:
    """Repaint an RGB float32 frame with structure-tensor guided thick-paint impasto brushwork.

    Round 3–5 upgrades:
      - Multi-scale foreground-vs-background focal hierarchy (`compute_focal_depth_map`):
        bolder, chunkier sculptural impasto strokes & catchlights on foreground grass/hat/skirt/floaters;
        broader, softer, creamier directional washes on distant sky/horizon.
      - Wind-coupled + coarse optical-flow-aware temporally coherent stroke advection on-2s
        so strokes physically ride with moving grass/camera/sky (eliminating static "shower-door effect")
        while keeping bit-exact determinism on held on-2s pairs and zero temporal boil.
      - Round 5 velocity-coupled directional brushstroke energy (`velocity_energy`):
        subtly elongates strokes, aligns tangents, and boosts tactile kinetic drag in proportion to
        local `estimate_coarse_optical_flow` magnitude while remaining strictly on-2s locked.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return img_f32

    H, W, _ = img_f32.shape
    s = (float(H) / 540.0) * max(0.55, float(brush_scale))
    is_night = (scene_lighting_mode == "white_night")

    # 1. Structure-tensor orientation field
    ori = compute_structure_orientation(img_f32, is_night=is_night)
    theta, tx, ty = ori["theta"], ori["tx"], ori["ty"]
    coherence, grad_mag, luma = ori["coherence"], ori["grad_mag"], ori["luma"]

    # 1b. Optional coarse optical-flow field (for moving-shot stroke advection, auto-resets on shot cuts)
    if flow_uv is not None and flow_uv[0].shape == (H, W) and flow_uv[1].shape == (H, W):
        flow_u, flow_v = flow_uv[0].astype(np.float32, copy=False), flow_uv[1].astype(np.float32, copy=False)
    elif prev_img is not None:
        prev_f32 = (prev_img.astype(np.float32) / 255.0) if prev_img.dtype == np.uint8 else prev_img.astype(np.float32)
        flow_u, flow_v, _ = estimate_coarse_optical_flow(prev_f32, img_f32)
    else:
        flow_u = None
        flow_v = None

    # 2. Edge-preserving anisotropic streamline underpainting base (dissolves flat 3D shading planes!)
    underpaint = _anisotropic_underpaint(
        img_f32, tx, ty,
        step_px=max(1.5, 2.6 * s),
        n_steps=4,
        edge_sigma=0.18 if not is_night else 0.13,
    )
    canvas = underpaint.copy()
    height_buf = np.zeros((H, W), dtype=np.float32)

    brushes = _get_impasto_brushes(8)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    # Precompute luminance & gradient thresholds for warm-sunlit vs cool-shadow split & detail gating
    luma_p35 = float(np.percentile(luma, 35))
    luma_p72 = float(np.percentile(luma, 72))
    grad_p65 = float(np.percentile(grad_mag, 65)) + 1e-5
    grad_p82 = float(np.percentile(grad_mag, 82)) + 1e-5

    # Smooth detail-activity map + multi-scale foreground-vs-background focal depth weight
    detail_map = _gauss_f32(np.clip(grad_mag / grad_p82, 0.0, 1.0), sigma=max(4.0, 7.0 * s))
    fg_map = compute_focal_depth_map(img_f32, detail_map, luma, is_night=is_night, depth=depth)

    # On-2s locked wind phase so held frames (e.g. f=10, 11) stay 100% bit-exact while moving shots breathe naturally!
    hold_step = int(frame_idx) // 2
    t_wind = float(hold_step) / 12.0
    w_adv = float(np.clip(wind_advect_strength, 0.0, 2.0))
    v_eng = float(np.clip(velocity_energy, 0.0, 1.5))

    # Precompute smooth optical-flow velocity magnitude & direction maps (for velocity-coupled kinetic brushwork)
    if flow_u is not None and flow_v is not None and v_eng > 1e-4:
        flow_mag_map = np.sqrt(flow_u * flow_u + flow_v * flow_v + 1e-8).astype(np.float32)
        flow_ang_map = np.arctan2(flow_v, flow_u).astype(np.float32)
        vel_norm_map = np.clip((flow_mag_map - 0.6) / 10.0, 0.0, 1.0).astype(np.float32)
    else:
        vel_norm_map = None
        flow_ang_map = None

    def _run_stroke_tier(
        stride_y: float,
        stride_x: float,
        len_range: Tuple[float, float],
        wid_range: Tuple[float, float],
        alpha_range: Tuple[float, float],
        height_mul: float,
        edge_tol: float,
        temp_amp: float,
        tooth_k: float,
        min_detail: float = 0.0,
        hero_only: bool = False,
        tier_id: int = 0,
    ) -> None:
        ys_grid = np.arange(stride_y * 0.45, H - stride_y * 0.2, stride_y, dtype=np.float32)
        xs_grid = np.arange(stride_x * 0.45, W - stride_x * 0.2, stride_x, dtype=np.float32)
        gy, gx = np.meshgrid(ys_grid, xs_grid, indexing="ij")
        cy_base = np.clip(gy.ravel() + rng.uniform(-0.46 * stride_y, 0.46 * stride_y, gy.size).astype(np.float32), 1.0, H - 2.0)
        cx_base = np.clip(gx.ravel() + rng.uniform(-0.46 * stride_x, 0.46 * stride_x, gx.size).astype(np.float32), 1.0, W - 2.0)

        # Deterministic shuffled painter order so overlapping brush layers look organically hand-painted
        order = rng.permutation(len(cx_base))
        cx_base = cx_base[order]
        cy_base = cy_base[order]

        # Advect stroke anchors smoothly with optical flow + wind-coupled harmonic sway (kills shower-door feel!)
        iy0 = np.rint(cx_base * 0.0 + cy_base).astype(np.int32)
        ix0 = np.rint(cx_base).astype(np.int32)
        fg_0 = fg_map[iy0, ix0]
        tx_0 = tx[iy0, ix0]
        ty_0 = ty[iy0, ix0]

        dx_adv = np.zeros_like(cx_base)
        dy_adv = np.zeros_like(cy_base)
        if w_adv > 1e-4 and hold_step != 0:
            # Gentle silky harmonic wind wave along local brush tangent (zero boil on still frames!)
            phase = t_wind * 1.15 + (cx_base / float(W)) * 4.0 + (cy_base / float(H)) * 2.4
            sway_fg = (1.8 * s * w_adv) * np.sin(phase) * np.clip((fg_0 - 0.22) / 0.65, 0.0, 1.0)
            drift_sky = (0.7 * s * w_adv) * np.sin(t_wind * 0.65 + (cy_base / float(H)) * 2.0) * (1.0 - fg_0)
            dx_adv += sway_fg * tx_0 + drift_sky
            dy_adv += sway_fg * ty_0

        if flow_u is not None and flow_v is not None:
            dx_adv += flow_u[iy0, ix0]
            dy_adv += flow_v[iy0, ix0]

        # Wrap smoothly inside [1, W-2] x [1, H-2] so advected anchors never bunch up at borders
        cx_arr = (1.0 + np.mod(cx_base + dx_adv - 1.0, max(float(W - 3), 1.0))).astype(np.float32)
        cy_arr = (1.0 + np.mod(cy_base + dy_adv - 1.0, max(float(H - 3), 1.0))).astype(np.float32)

        iy_arr = np.rint(cy_arr).astype(np.int32)
        ix_arr = np.rint(cx_arr).astype(np.int32)
        fg_arr = fg_map[iy_arr, ix_arr]

        # Subtle wind-coupled orientation nudge so strokes lean gently into the breeze/motion
        wind_ang_nudge = (0.020 * w_adv * np.sin(t_wind * 1.15 + (cx_arr / float(W)) * 4.0) * fg_arr) if hold_step != 0 else 0.0
        base_theta = (theta[iy_arr, ix_arr] + rng.uniform(-0.11, 0.11, len(cx_arr)).astype(np.float32) + wind_ang_nudge).astype(np.float32)

        # Round 5: Velocity-coupled directional brushstroke energy (subtly elongates strokes & aligns
        # tangents with optical flow in doubled-angle space while staying strictly on-2s locked!)
        if vel_norm_map is not None and flow_ang_map is not None:
            vel_k = (vel_norm_map[iy_arr, ix_arr] * v_eng).astype(np.float32)
            w_ang = np.clip(0.38 * vel_k, 0.0, 0.42)
            fa_loc = flow_ang_map[iy_arr, ix_arr]
            c2_v = (1.0 - w_ang) * np.cos(2.0 * base_theta) + w_ang * np.cos(2.0 * fa_loc)
            s2_v = (1.0 - w_ang) * np.sin(2.0 * base_theta) + w_ang * np.sin(2.0 * fa_loc)
            ang_arr = (0.5 * np.arctan2(s2_v, c2_v)).astype(np.float32)
        else:
            vel_k = np.zeros(len(cx_arr), dtype=np.float32)
            ang_arr = base_theta

        # Multi-scale focal sizing + velocity-coupled kinetic elongation/drag:
        #   - Pass 1 (broad): distant sky gets longer, broader creamy washes; foreground gets structured planes
        #   - Pass 2/3 (medium/hero): foreground gets bolder expressive strokes while distant background stays soft
        if tier_id == 0:
            len_mul = (1.0 + 0.36 * (1.0 - fg_arr)) * (1.0 + 0.30 * vel_k)
            wid_mul = (1.0 + 0.24 * (1.0 - fg_arr)) * (1.0 - 0.10 * vel_k)
        else:
            len_mul = (0.88 + 0.26 * fg_arr) * (1.0 + 0.38 * vel_k)
            wid_mul = (0.88 + 0.22 * fg_arr) * (1.0 - 0.14 * vel_k)

        len_arr = rng.uniform(len_range[0], len_range[1], len(cx_arr)).astype(np.float32) * s * len_mul
        wid_arr = rng.uniform(wid_range[0], wid_range[1], len(cx_arr)).astype(np.float32) * s * wid_mul
        alp_arr = rng.uniform(alpha_range[0], alpha_range[1], len(cx_arr)).astype(np.float32)
        bid_arr = rng.integers(0, len(brushes), len(cx_arr))
        jitter_v = rng.uniform(-1.0, 1.0, len(cx_arr)).astype(np.float32)

        if hero_only:
            g_loc = grad_mag[iy_arr, ix_arr]
            l_loc = luma[iy_arr, ix_arr]
            d_loc = detail_map[iy_arr, ix_arr]
            # Strictly focus hero impasto highlights on foreground/hero structures (hat, skirt, grass, floaters)
            keep_h = (fg_arr >= 0.34) & ((g_loc > grad_p65 * 0.88) | ((l_loc > luma_p72) & (d_loc > 0.15)))
            idxs = np.where(keep_h)[0]
        elif min_detail > 0.0:
            d_loc = detail_map[iy_arr, ix_arr]
            # Keep 100% in foreground & active detail zones; keep only 16% calm strokes in open distant sky
            keep_d = (d_loc >= min_detail) | (fg_arr >= 0.48) | (rng.random(len(cx_arr)) < 0.16)
            idxs = np.where(keep_d)[0]
        else:
            idxs = np.arange(len(cx_arr))

        for idx in idxs:
            ix = int(ix_arr[idx])
            iy = int(iy_arr[idx])
            base_col = underpaint[iy, ix]
            l_val = float(luma[iy, ix])
            d_val = float(detail_map[iy, ix])
            fg_val = float(fg_arr[idx])

            # Strong foreground-vs-background relief hierarchy + subtle kinetic drag relief boost:
            # Distant sky stays creamy & calm (0.20..0.35x relief); foreground grass/hat/skirt gets bold sculptural ridges!
            h_local = height_mul * (0.20 + 0.92 * fg_val * (0.45 + 0.55 * min(1.0, d_val * 2.0))) * (1.0 + 0.16 * float(vel_k[idx]))
            alp_local = float(alp_arr[idx]) * (0.76 + 0.24 * fg_val) if tier_id == 0 else float(alp_arr[idx]) * (0.68 + 0.34 * fg_val)

            # Wet-on-wet warm/cool color-temperature shift (richer in foreground, gentler in distant sky)
            t_amp_loc = temp_amp * (0.58 + 0.52 * fg_val)
            if is_night:
                dv0 = t_amp_loc * (0.50 * float(jitter_v[idx]) + (0.42 if l_val > luma_p72 else -0.32))
                dv1 = dv0 + t_amp_loc * 0.38 * float(jitter_v[idx])
                col0 = pal.apply_painterly_temp_shift(base_col, dv0, temp_strength=temp_split * 0.72, min_val=0.032, max_val=0.955)
                col1 = pal.apply_painterly_temp_shift(base_col, dv1, temp_strength=temp_split * 0.72, min_val=0.032, max_val=0.955)
            else:
                lit_bias = 0.54 if l_val >= luma_p72 else (-0.48 if l_val <= luma_p35 else 0.08)
                dv0 = t_amp_loc * (lit_bias + 0.48 * float(jitter_v[idx]))
                dv1 = t_amp_loc * (lit_bias - 0.32 * float(jitter_v[idx]) + 0.24)
                col0 = pal.apply_painterly_temp_shift(base_col, dv0, temp_strength=temp_split, min_val=0.035, max_val=0.960)
                col1 = pal.apply_painterly_temp_shift(base_col, dv1, temp_strength=temp_split, min_val=0.035, max_val=0.960)

            b_a, b_h, b_v = brushes[int(bid_arr[idx])]
            _stamp_impasto_dab(
                canvas, height_buf, img_f32, tooth_buf,
                float(cx_arr[idx]), float(cy_arr[idx]),
                float(len_arr[idx]), float(wid_arr[idx]),
                float(ang_arr[idx]), col0, col1,
                alp_local, h_local,
                b_a, b_h, b_v, edge_tol, tooth_k * (0.65 + 0.45 * fg_val),
            )

    # Pass 1: Broad expressive oil/gouache underpainting planes (creamy directional sky washes + broad meadow/hat planes)
    _run_stroke_tier(
        stride_y=26.0 * s, stride_x=30.0 * s,
        len_range=(58.0, 98.0), wid_range=(20.0, 34.0),
        alpha_range=(0.56, 0.76), height_mul=0.52,
        edge_tol=0.23 if not is_night else 0.16,
        temp_amp=0.088 if not is_night else 0.070,
        tooth_k=0.26, min_detail=0.0, hero_only=False, tier_id=0,
    )

    # Pass 2: Medium directional hog-bristle gouache dabs (rich foreground brushwork in meadow/hat/skirt; airy in sky!)
    _run_stroke_tier(
        stride_y=15.0 * s, stride_x=17.0 * s,
        len_range=(28.0, 50.0), wid_range=(9.5, 17.0),
        alpha_range=(0.66, 0.88), height_mul=0.84,
        edge_tol=0.19 if not is_night else 0.13,
        temp_amp=0.118 if not is_night else 0.088,
        tooth_k=0.38, min_detail=0.16, hero_only=False, tier_id=1,
    )

    # Pass 3: Focused hero impasto highlights & palette-knife edge ridges (crisp foreground tactile peaks!)
    _run_stroke_tier(
        stride_y=10.2 * s, stride_x=11.2 * s,
        len_range=(15.0, 29.0), wid_range=(4.6, 8.6),
        alpha_range=(0.74, 0.94), height_mul=1.26,
        edge_tol=0.13 if not is_night else 0.095,
        temp_amp=0.144 if not is_night else 0.110,
        tooth_k=0.34, hero_only=True, tier_id=2,
    )

    # 3b. Round 7 + Round 17: Optional overhead lying figure & meadow hollow integration (`05-04a`):
    # weaves overlapping painted grass tufts, dry-brush contour softening, ground-contact shadow,
    # sculpted gouache clothing planes, and smooth emboss suppression around dark-denim/skin silhouette
    # and recessed shadow-hollow interior BEFORE 3D impasto relief lighting!
    emboss_suppress_mask = None
    if (not is_night) and float(overhead_figure_integrate) > 1e-4:
        emboss_suppress_mask = np.zeros((H, W), dtype=np.float32)
        canvas, height_buf = integrate_overhead_figure_and_meadow(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(overhead_figure_integrate),
            seed=seed,
            frame_idx=frame_idx,
            emboss_suppress_out=emboss_suppress_mask,
        )

    # 3c. Round 9: Optional sculpted botanical petal veining & impasto gouache (`05-05b`):
    # paints curved radiating warm-cream / pale-ochre / cool-periwinkle veins, translucent thickness
    # gradients, moonlit-indigo underside shading, and dry-brush edge feathering BEFORE 3D relief lighting!
    if is_night and float(macro_petal_sculpt) > 1e-4:
        canvas, height_buf = sculpt_macro_white_petal(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(macro_petal_sculpt),
            seed=seed,
            frame_idx=frame_idx,
            lead_swirl=float(sakuga_05_05b_lead_swirl),
        )

    # 3d. Round 10: Optional rolling cloud-sea volumetric impasto sculpting (`05-02`):
    # adds tangential hog-bristle / palette-knife cumulus rim ridges and cool slate-periwinkle
    # underbelly brushwork BEFORE 3D paint-ridge relief lighting (strictly on-2s locked)!
    if (not is_night) and float(rolling_sky_sculpt) > 1e-4:
        canvas, height_buf = sculpt_rolling_cloud_sea(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(rolling_sky_sculpt),
            seed=seed,
            frame_idx=frame_idx,
        )

    # 3e. Round 11 + Round 14: Optional backlit vertical cloud-plume volumetric impasto, curved organic
    #     framing grass blades, and finger-silhouette rim (`05-04b`, strictly on-2s locked)!
    plume_override_mask = None
    if (not is_night) and float(backlit_plume_sculpt) > 1e-4:
        plume_override_mask = np.zeros((H, W), dtype=np.float32)
        canvas, height_buf = sculpt_backlit_cloud_plume_and_hand_rim(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(backlit_plume_sculpt),
            seed=seed,
            frame_idx=frame_idx,
            arrival_gust=float(sakuga_05_04b_arrival_gust),
            override_mask_out=plume_override_mask,
        )

    # 3f. Round 12: Optional white-night drifting ink-drop/petal gouache edges & moonlit cloud-veil depth (`05-06a..e`):
    # softens polygonal low-res droplet/petal edges into hand-painted gouache feathers with trailing
    # moonlit-indigo / luminous-ultramarine ink blooms & directional nocturnal cloud veils (on-2s locked)!
    if is_night and float(white_night_particle_sculpt) > 1e-4:
        canvas, height_buf = sculpt_white_night_particles_and_veils(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(white_night_particle_sculpt),
            seed=seed,
            frame_idx=frame_idx,
            arrival_drift=float(sakuga_05_06a_arrival_drift),
        )

    # 3g. Round 12: Optional woven straw-hat concentric bristle rim & linen-skirt crease impasto (`05-03b`):
    # sculpts woven straw concentric coils, warm ochre/cream vs cool olive-slate underside shadow,
    # and warm-cream / cool-periwinkle linen-skirt fold/crease brushwork BEFORE 3D relief lighting!
    if (not is_night) and float(straw_hat_skirt_sculpt) > 1e-4:
        canvas, height_buf = sculpt_straw_hat_and_linen_skirt(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(straw_hat_skirt_sculpt),
            seed=seed,
            frame_idx=frame_idx,
        )

    # 3h. Round 13 + Round 15: Optional unified daylight horizon/upper-sky volumetric cumulus impasto (`05-01` & `05-03a`):
    # unifies warm-cream/golden-ivory sunlit crowns, pale-ochre mid-billows, and cool slate-periwinkle
    # volumetric underbellies with rounded-blocky gouache puffs + clean backlit sunlit face/cheek planes on 05-03a!
    horizon_override_mask = None
    if (not is_night) and float(horizon_cumulus_sculpt) > 1e-4:
        horizon_override_mask = np.zeros((H, W), dtype=np.float32)
        canvas, height_buf = sculpt_daylight_horizon_cumulus(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(horizon_cumulus_sculpt),
            seed=seed,
            frame_idx=frame_idx,
            override_mask_out=horizon_override_mask,
        )
        canvas, height_buf = sculpt_05_03a_sunlit_face_planes(
            canvas, height_buf, img_f32, tooth_buf,
            strength=float(horizon_cumulus_sculpt),
            override_mask_out=horizon_override_mask,
            frame_idx=frame_idx,
        )

    # 3i. Round 15 + Round 13: Optional twilight curved organic grass blades & floating petal micro-glow (`05-05a`):
    # replaces baseline straight V-triangles with graceful multi-segment curved tapering gouache grass blades
    # and adds feathered twilight-ivory / pale-amber micro-glow around floating petals BEFORE 3D relief lighting!
    twi_override_mask = None
    if float(twilight_grass_petal_sculpt) > 1e-4:
        twi_override_mask = np.zeros((H, W), dtype=np.float32)
        canvas, height_buf = sculpt_twilight_grass_and_petals(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(twilight_grass_petal_sculpt),
            is_night=is_night,
            seed=seed,
            frame_idx=frame_idx,
            override_mask_out=twi_override_mask,
        )

    # 3j. Round 17: Optional velocity-gated dry-brush kinetic smear / wake brushwork (`05-02`, `05-03b -> 05-04a`):
    # tangential whip-pan wakes or periphery ascent pull strictly gated by velocity & locked on-2s!
    if float(kinetic_smear_strength) > 1e-4 and float(kinetic_smear_velocity) > 0.025:
        canvas, height_buf = apply_kinetic_dry_brush_smear(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(kinetic_smear_strength),
            mode=str(kinetic_smear_mode),
            velocity=float(kinetic_smear_velocity),
            seed=seed,
            frame_idx=frame_idx,
        )

    # 3k. Sakuga Exploration: Velocity-coupled directional speed-lines, kinetic smear ribbons & radial acceleration
    if float(sakuga_speed_lines_strength) > 1e-4 and float(sakuga_speed_lines_velocity) > 0.025:
        canvas, height_buf = apply_sakuga_speed_lines_and_smear(
            canvas, height_buf, img_f32, tooth_buf, brushes,
            strength=float(sakuga_speed_lines_strength),
            mode=str(sakuga_speed_lines_mode),
            velocity=float(sakuga_speed_lines_velocity),
            seed=seed,
            frame_idx=frame_idx,
        )

    # 4. Physical 3D Impasto Paint-Ridge Relief Lighting (foreground-weighted so sky stays creamy & hero ridges pop!)
    if ridge_strength > 1e-4:
        h_smooth = _gauss_f32(height_buf, sigma=max(0.75, 1.05 * s))
        dhx, dhy = _sobel_xy(h_smooth)
        # Key light from upper-left (-0.72, -0.69) -> warm catchlights on paint ridges, cool micro-shadows in troughs
        relief = np.clip((-0.72 * dhx - 0.69 * dhy) * 2.1, -0.34, 0.34).astype(np.float32)

        # Multi-scale focal relief gate: distant sky gets ~16-24% soft gouache texture, foreground gets 90-100% impasto!
        relief_gate = (0.16 + 0.84 * fg_map * (0.45 + 0.55 * np.clip(detail_map * 1.8, 0.0, 1.0)))[..., None]
        pos_r = np.maximum(relief, 0.0)[..., None] * relief_gate
        neg_r = np.maximum(-relief, 0.0)[..., None] * relief_gate
        if emboss_suppress_mask is not None:
            # Round 17: Suppress bright emboss/spec highlights inside smooth dilated figure collar
            # and recessed shadow-hollow interior so zero pale-greenish/cream edge chatter occurs!
            pos_r = pos_r * (1.0 - 0.94 * emboss_suppress_mask[..., None])
            neg_r = neg_r * (1.0 - 0.65 * emboss_suppress_mask[..., None])

        if is_night:
            hi_tint = np.array([0.48, 0.66, 0.95], dtype=np.float32)[None, None, :]
            sh_tint = np.array([0.05, 0.07, 0.18], dtype=np.float32)[None, None, :]
            r_gain = float(ridge_strength) * 0.36
        else:
            # Round 7: Creamy warm olive-ochre ridge catchlight + gentle highlight-shoulder attenuation
            # so sunlit yellow-green grass peaks never blow out into hot lime highlights!
            hi_tint = np.array([0.95, 0.90, 0.74], dtype=np.float32)[None, None, :]
            sh_tint = np.array([0.16, 0.21, 0.18], dtype=np.float32)[None, None, :]
            r_gain = float(ridge_strength) * 0.46
            c_luma = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2])
            hi_shoulder = np.clip(1.0 - np.clip((c_luma - 0.66) / 0.24, 0.0, 1.0) * 0.58, 0.42, 1.0)[..., None]
            pos_r = pos_r * hi_shoulder

        canvas = canvas + pos_r * r_gain * (hi_tint - canvas * 0.34) - neg_r * (r_gain * 0.74) * (canvas - sh_tint * 0.45)

    # Blend impasto canvas with original by `strength` (preventing baseline V-triangle/comb-tooth/jagged ghost bleed!)
    override_mask = None
    for _om in (twi_override_mask, plume_override_mask, horizon_override_mask):
        if _om is not None:
            override_mask = _om if override_mask is None else np.maximum(override_mask, _om)

    if override_mask is not None:
        eff_blend = np.clip(np.maximum(strength, override_mask), 0.0, 1.0)[..., None]
        out = img_f32 * (1.0 - eff_blend) + np.clip(canvas, 0.032, 0.962) * eff_blend
    else:
        out = img_f32 * (1.0 - strength) + np.clip(canvas, 0.032, 0.962) * strength
    return out.astype(np.float32)
