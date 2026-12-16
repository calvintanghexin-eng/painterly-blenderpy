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
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

import palette as pal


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
# 5. Main Impasto Synthesis Entry Point
# ---------------------------------------------------------------------------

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

        if is_night:
            hi_tint = np.array([0.48, 0.66, 0.95], dtype=np.float32)[None, None, :]
            sh_tint = np.array([0.05, 0.07, 0.18], dtype=np.float32)[None, None, :]
            r_gain = float(ridge_strength) * 0.36
        else:
            hi_tint = np.array([0.98, 0.94, 0.78], dtype=np.float32)[None, None, :]
            sh_tint = np.array([0.16, 0.21, 0.18], dtype=np.float32)[None, None, :]
            r_gain = float(ridge_strength) * 0.48

        canvas = canvas + pos_r * r_gain * (hi_tint - canvas * 0.34) - neg_r * (r_gain * 0.74) * (canvas - sh_tint * 0.45)

    # Blend impasto canvas with original by `strength`
    out = img_f32 * (1.0 - strength) + np.clip(canvas, 0.032, 0.962) * strength
    return out.astype(np.float32)
