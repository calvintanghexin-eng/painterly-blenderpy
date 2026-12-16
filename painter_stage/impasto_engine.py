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
from typing import Dict, Tuple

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
) -> np.ndarray:
    """Repaint an RGB float32 frame with structure-tensor guided thick-paint impasto brushwork.

    All stroke anchor coordinates & brush assignments are deterministically locked to `seed`
    so static and moving shots have ZERO temporal boil or random frame-to-frame jitter.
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

    # Smooth detail-activity map: broad calm brushwork in open skies vs rich layered impasto in grass/hat/skirt/floaters
    detail_map = _gauss_f32(np.clip(grad_mag / grad_p82, 0.0, 1.0), sigma=max(4.0, 7.0 * s))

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
    ) -> None:
        ys_grid = np.arange(stride_y * 0.45, H - stride_y * 0.2, stride_y, dtype=np.float32)
        xs_grid = np.arange(stride_x * 0.45, W - stride_x * 0.2, stride_x, dtype=np.float32)
        gy, gx = np.meshgrid(ys_grid, xs_grid, indexing="ij")
        cy_arr = np.clip(gy.ravel() + rng.uniform(-0.46 * stride_y, 0.46 * stride_y, gy.size).astype(np.float32), 1.0, H - 2.0)
        cx_arr = np.clip(gx.ravel() + rng.uniform(-0.46 * stride_x, 0.46 * stride_x, gx.size).astype(np.float32), 1.0, W - 2.0)

        # Deterministic shuffled painter order so overlapping brush layers look organically hand-painted
        order = rng.permutation(len(cx_arr))
        cx_arr = cx_arr[order]
        cy_arr = cy_arr[order]

        iy_arr = np.rint(cy_arr).astype(np.int32)
        ix_arr = np.rint(cx_arr).astype(np.int32)

        ang_arr = theta[iy_arr, ix_arr] + rng.uniform(-0.11, 0.11, len(cx_arr)).astype(np.float32)
        len_arr = rng.uniform(len_range[0], len_range[1], len(cx_arr)).astype(np.float32) * s
        wid_arr = rng.uniform(wid_range[0], wid_range[1], len(cx_arr)).astype(np.float32) * s
        alp_arr = rng.uniform(alpha_range[0], alpha_range[1], len(cx_arr)).astype(np.float32)
        bid_arr = rng.integers(0, len(brushes), len(cx_arr))
        jitter_v = rng.uniform(-1.0, 1.0, len(cx_arr)).astype(np.float32)

        if hero_only:
            g_loc = grad_mag[iy_arr, ix_arr]
            l_loc = luma[iy_arr, ix_arr]
            d_loc = detail_map[iy_arr, ix_arr]
            # Focus hero impasto highlights on sunlit crests, hat/skirt pleats, grass arcs, and glowing night floaters
            keep_h = (g_loc > grad_p65 * 0.90) | ((l_loc > luma_p72) & (d_loc > 0.16))
            idxs = np.where(keep_h)[0]
        elif min_detail > 0.0:
            d_loc = detail_map[iy_arr, ix_arr]
            # Keep 100% in active detail zones (grass, hat, skirt, clouds), sparse 32% in calm open sky
            keep_d = (d_loc >= min_detail) | (rng.random(len(cx_arr)) < 0.32)
            idxs = np.where(keep_d)[0]
        else:
            idxs = np.arange(len(cx_arr))

        for idx in idxs:
            ix = int(ix_arr[idx])
            iy = int(iy_arr[idx])
            base_col = underpaint[iy, ix]
            l_val = float(luma[iy, ix])
            d_val = float(detail_map[iy, ix])

            # Calm open skies get slightly gentler height relief so they read as broad creamy gouache washes
            h_local = height_mul * (0.42 + 0.58 * min(1.0, d_val * 2.2))

            # Wet-on-wet warm/cool color-temperature shift:
            # Sunlit planes push warm golden-ochre/cream; shadow troughs push cool olive/cobalt-violet!
            if is_night:
                dv0 = temp_amp * (0.50 * float(jitter_v[idx]) + (0.42 if l_val > luma_p72 else -0.32))
                dv1 = dv0 + temp_amp * 0.38 * float(jitter_v[idx])
                col0 = pal.apply_painterly_temp_shift(base_col, dv0, temp_strength=temp_split * 0.72, min_val=0.032, max_val=0.955)
                col1 = pal.apply_painterly_temp_shift(base_col, dv1, temp_strength=temp_split * 0.72, min_val=0.032, max_val=0.955)
            else:
                lit_bias = 0.52 if l_val >= luma_p72 else (-0.48 if l_val <= luma_p35 else 0.08)
                dv0 = temp_amp * (lit_bias + 0.48 * float(jitter_v[idx]))
                dv1 = temp_amp * (lit_bias - 0.32 * float(jitter_v[idx]) + 0.24)
                col0 = pal.apply_painterly_temp_shift(base_col, dv0, temp_strength=temp_split, min_val=0.035, max_val=0.960)
                col1 = pal.apply_painterly_temp_shift(base_col, dv1, temp_strength=temp_split, min_val=0.035, max_val=0.960)

            b_a, b_h, b_v = brushes[int(bid_arr[idx])]
            _stamp_impasto_dab(
                canvas, height_buf, img_f32, tooth_buf,
                float(cx_arr[idx]), float(cy_arr[idx]),
                float(len_arr[idx]), float(wid_arr[idx]),
                float(ang_arr[idx]), col0, col1,
                float(alp_arr[idx]), h_local,
                b_a, b_h, b_v, edge_tol, tooth_k,
            )

    # Pass 1: Broad expressive oil/gouache underpainting planes (sweeping skies + breaking flat 3D hat/skirt facets!)
    _run_stroke_tier(
        stride_y=26.0 * s, stride_x=30.0 * s,
        len_range=(56.0, 96.0), wid_range=(20.0, 34.0),
        alpha_range=(0.58, 0.78), height_mul=0.52,
        edge_tol=0.23 if not is_night else 0.16,
        temp_amp=0.088 if not is_night else 0.072,
        tooth_k=0.28, min_detail=0.0, hero_only=False,
    )

    # Pass 2: Medium directional hog-bristle gouache dabs (rich varied brushwork in meadow/hat/skirt/clouds, airy in sky!)
    _run_stroke_tier(
        stride_y=15.5 * s, stride_x=17.5 * s,
        len_range=(28.0, 48.0), wid_range=(9.5, 16.5),
        alpha_range=(0.66, 0.86), height_mul=0.80,
        edge_tol=0.19 if not is_night else 0.13,
        temp_amp=0.112 if not is_night else 0.088,
        tooth_k=0.38, min_detail=0.14, hero_only=False,
    )

    # Pass 3: Focused hero impasto highlights & palette-knife edge ridges (crisp tactile thick-paint peaks!)
    _run_stroke_tier(
        stride_y=10.5 * s, stride_x=11.5 * s,
        len_range=(15.0, 28.0), wid_range=(4.5, 8.2),
        alpha_range=(0.72, 0.92), height_mul=1.18,
        edge_tol=0.13 if not is_night else 0.095,
        temp_amp=0.138 if not is_night else 0.105,
        tooth_k=0.32, hero_only=True,
    )

    # 4. Physical 3D Impasto Paint-Ridge Relief Lighting (top-left warm key light on accumulated paint heightfield!)
    if ridge_strength > 1e-4:
        h_smooth = _gauss_f32(height_buf, sigma=max(0.75, 1.05 * s))
        dhx, dhy = _sobel_xy(h_smooth)
        # Key light from upper-left (-0.72, -0.69) -> warm catchlights on paint ridges, cool micro-shadows in troughs
        relief = np.clip((-0.72 * dhx - 0.69 * dhy) * 2.0, -0.32, 0.32).astype(np.float32)

        # Modulate relief gently so open skies stay creamy & atmospheric while grass/hat/skirt ridges pop!
        relief_gate = (0.45 + 0.55 * np.clip(detail_map * 2.0, 0.0, 1.0))[..., None]
        pos_r = np.maximum(relief, 0.0)[..., None] * relief_gate
        neg_r = np.maximum(-relief, 0.0)[..., None] * relief_gate

        if is_night:
            hi_tint = np.array([0.48, 0.64, 0.94], dtype=np.float32)[None, None, :]
            sh_tint = np.array([0.05, 0.07, 0.18], dtype=np.float32)[None, None, :]
            r_gain = float(ridge_strength) * 0.34
        else:
            hi_tint = np.array([0.98, 0.94, 0.80], dtype=np.float32)[None, None, :]
            sh_tint = np.array([0.16, 0.21, 0.18], dtype=np.float32)[None, None, :]
            r_gain = float(ridge_strength) * 0.44

        canvas = canvas + pos_r * r_gain * (hi_tint - canvas * 0.35) - neg_r * (r_gain * 0.72) * (canvas - sh_tint * 0.45)

    # Blend impasto canvas with original by `strength`
    out = img_f32 * (1.0 - strength) + np.clip(canvas, 0.032, 0.962) * strength
    return out.astype(np.float32)
