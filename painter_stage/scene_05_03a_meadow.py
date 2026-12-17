"""Dedicated painterly wrap-around meadow + unified 8fps gouache renderer for Shot 05-03a (r07f).

100% unified dry-brush gouache DNA with locked 05-01c (r03b), locked 05-02 (r06j), and 05-03b (r07c):
  - Unified dreamy 8fps (on 3s) cadence across breathing meadow grass, gently drifting clouds & floating petal.
  - Sky & clouds: visible broad hog-bristle gouache sky brushwork + crisp bristle-ended dry-brush clouds
    gliding slowly rightward (+2.8px per 8fps pose = ~+20px over 1.0s).
  - Meadow hillside & 360-deg wrap-around grass: slightly looser, more expressive & painterly abstract
    hog-bristle gouache brushwork (broad_drag + expressive sweep strokes — zero big flat featureless slabs,
    zero literal thin CG hairs), flowing seamlessly from sunlit ridge -> shadowed grass nest cradling Amy ->
    expressive curved foreground tufts wrapping across his lower shirt & sides.
  - Hero hand-painted gouache white petal (brushes["petal"]) floating along non-linear aerodynamic S-curve.
"""
import math
import os
import sys
import numpy as np
import palette as pal

_BLENDER_STAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender_stage")
if _BLENDER_STAGE_DIR not in sys.path:
    sys.path.insert(0, _BLENDER_STAGE_DIR)
import terrain_math as tm


_PAINTERLY_CACHE = {}

# Round 23 Botanical Gouache Grass Palette (lush natural meadow, zero neon yellow-green, zero black outlines)
_C_SUN_EDGE  = np.array([0.922, 0.898, 0.588], dtype=np.float32)  # #EBE596 delicate pale sunlit edge catch
_C_SUN_HI    = np.array([0.847, 0.812, 0.408], dtype=np.float32)  # #D8CF68 warm sunlit yellow-olive upper face
_C_SUN_LO    = np.array([0.769, 0.737, 0.322], dtype=np.float32)  # #C4BC52 warm sunlit yellow-olive face
_C_SAGE_HI   = np.array([0.557, 0.620, 0.275], dtype=np.float32)  # #8E9E46 sage midtone
_C_SAGE_LO   = np.array([0.431, 0.510, 0.212], dtype=np.float32)  # #6E8236 deep sage midtone
_C_MOSS_MID  = np.array([0.212, 0.306, 0.141], dtype=np.float32)  # #364E24 deep lush moss underside
_C_MOSS_DEEP = np.array([0.145, 0.220, 0.102], dtype=np.float32)  # #25381A deepest root/bed shadow


def _draw_cantilever_ribbon_blade(
    canvas: np.ndarray,
    pose: dict,
    c_root: np.ndarray,
    c_under: np.ndarray,
    c_mid: np.ndarray,
    c_sun: np.ndarray,
    c_edge: np.ndarray,
    alpha: float = 0.96,
    blade_seed: float = 0.0,
    sun_boost: float = 0.55,
    edge_strength: float = 0.45,
    haze_k: float = 0.0,
    sky_hor: np.ndarray = None,
    face_excl_mask: np.ndarray = None,
):
    """Round 23: Fast vectorized painterly botanical ribbon rasterizer for a cantilever-bent grass blade.

    Renders a smooth tapered ribbon polyline with:
      - Mid-rib light/shadow split (sunlit yellow-olive upper-left face vs. deep lush moss underside)
      - Delicate pale sunlit edge catch (#EBE596) along the sunward rim
      - Root-to-tip botanical tonal gradient (deep moss base -> sage mid -> sunlit arching upper blade)
      - Blade-space locked longitudinal bristle/vein grain (moves with the blade -> zero boiling!)
      - Soft antialiased gouache edges (zero black outlines, zero harsh comb artifacts).
    """
    H, W, _ = canvas.shape
    pts = pose["points"]
    hws = pose["half_widths"]
    n_seg = pts.shape[0] - 1
    if n_seg < 1:
        return

    max_hw = float(np.max(hws))
    pad = max(2, int(math.ceil(max_hw + 2.0)))
    x0 = max(0, int(math.floor(float(np.min(pts[:, 0])))) - pad)
    x1 = min(W, int(math.ceil(float(np.max(pts[:, 0])))) + pad + 1)
    y0 = max(0, int(math.floor(float(np.min(pts[:, 1])))) - pad)
    y1 = min(H, int(math.ceil(float(np.max(pts[:, 1])))) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    bh = y1 - y0
    bw = x1 - x0
    gx = np.arange(x0, x1, dtype=np.float32)[None, :]
    gy = np.arange(y0, y1, dtype=np.float32)[:, None]

    # Consistent per-blade sunward normal orientation (positive lat = shaded underside away from upper-left sun)
    chord_x = float(pts[-1, 0] - pts[0, 0])
    chord_y = float(pts[-1, 1] - pts[0, 1])
    c_len = math.hypot(chord_x, chord_y) + 1e-6
    cnx = -chord_y / c_len
    cny = chord_x / c_len
    # Sun comes from upper-left (-0.707, -0.707); flip normal so +lat points away from sun (+0.707, +0.707)
    n_sign = 1.0 if (cnx * 0.7071 + cny * 0.7071) >= 0.0 else -1.0

    best_norm = np.full((bh, bw), 1e6, dtype=np.float32)
    best_deuc = np.full((bh, bw), 1e6, dtype=np.float32)
    best_hw = np.full((bh, bw), 1.0, dtype=np.float32)
    best_s = np.zeros((bh, bw), dtype=np.float32)
    best_lat = np.zeros((bh, bw), dtype=np.float32)

    inv_n = 1.0 / float(n_seg)
    for i in range(n_seg):
        p0x = float(pts[i, 0])
        p0y = float(pts[i, 1])
        vx = float(pts[i + 1, 0]) - p0x
        vy = float(pts[i + 1, 1]) - p0y
        seg_l2 = vx * vx + vy * vy
        if seg_l2 < 1e-6:
            continue
        seg_l = math.sqrt(seg_l2)
        inv_l = 1.0 / seg_l
        tx = vx * inv_l
        ty = vy * inv_l
        nx = (-ty) * n_sign
        ny = tx * n_sign

        dx = gx - p0x
        dy = gy - p0y
        u = np.clip((dx * tx + dy * ty) * inv_l, 0.0, 1.0)
        qx = dx - u * vx
        qy = dy - u * vy
        d_euc = np.hypot(qx, qy)
        hw_i = float(hws[i])
        hw_loc = hw_i + u * (float(hws[i + 1]) - hw_i)
        d_norm = d_euc / np.maximum(hw_loc, 0.35)

        better = d_norm < best_norm
        if np.any(better):
            best_norm = np.where(better, d_norm, best_norm)
            best_deuc = np.where(better, d_euc, best_deuc)
            best_hw = np.where(better, hw_loc, best_hw)
            s_loc = (float(i) + u) * inv_n
            best_s = np.where(better, s_loc, best_s)
            lat_s = (dx * nx + dy * ny) / np.maximum(hw_loc, 0.45)
            best_lat = np.where(better, lat_s, best_lat)

    edge_aa = np.clip((best_hw + 0.70 - best_deuc) / 1.30, 0.0, 1.0)
    mask = edge_aa > 0.01
    if face_excl_mask is not None:
        mask = mask & (~face_excl_mask[y0:y1, x0:x1])
    if not np.any(mask):
        return

    ea = edge_aa[mask]
    ea = (ea * ea * (3.0 - 2.0 * ea) * float(alpha)).astype(np.float32)
    s_m = best_s[mask]
    lat_m = np.clip(best_lat[mask], -1.0, 1.0)

    # 1) Root-to-tip tonal ramp (deep moss soil base -> sage mid -> warm sunlit upper arch)
    t_root = np.clip(s_m / 0.32, 0.0, 1.0)[:, None]
    t_upper = np.clip((s_m - 0.24) / 0.56, 0.0, 1.0)[:, None]
    base_col = c_root[None, :] * (1.0 - t_root) + c_mid[None, :] * t_root

    # 2) Mid-rib crease light/shadow split (lat < 0 sunlit upper face vs. lat > 0 moss underside)
    sun_side = np.clip((-lat_m + 0.10) / 0.52, 0.0, 1.0)
    sun_side = (sun_side * sun_side * (3.0 - 2.0 * sun_side))[:, None]
    under_w = np.clip((lat_m - 0.05) / 0.65, 0.0, 1.0)[:, None] * (0.42 + 0.36 * (1.0 - t_upper))

    lit_face = base_col * (1.0 - t_upper * float(sun_boost)) + c_sun[None, :] * (t_upper * float(sun_boost))
    shaded_face = base_col * (1.0 - under_w) + c_under[None, :] * under_w
    col = shaded_face * (1.0 - sun_side) + lit_face * sun_side

    # 3) Delicate pale sunlit edge catch (#EBE596) along sunward rim of upper arching blade
    if edge_strength > 0.01:
        rim_w = (
            np.clip((-lat_m - 0.44) / 0.46, 0.0, 1.0)
            * np.clip((s_m - 0.16) / 0.42, 0.0, 1.0)
            * np.clip((1.04 - s_m) / 0.18, 0.0, 1.0)
            * float(edge_strength)
        )[:, None]
        col = col * (1.0 - rim_w) + c_edge[None, :] * rim_w

    # 4) Blade-space locked longitudinal painterly bristle/vein grain (zero boiling!)
    grain = (
        0.030 * np.sin(lat_m * 8.2 + float(blade_seed) * 3.1)
        + 0.020 * np.cos(s_m * 13.5 - lat_m * 3.8 + float(blade_seed) * 1.9)
    )[:, None].astype(np.float32)
    col = col * (1.0 + grain)

    # 5) Subtle horizon atmospheric haze for distant hill-crest tier
    if haze_k > 0.004 and sky_hor is not None:
        hk = float(haze_k)
        col = col * (1.0 - hk) + (0.62 * _C_SAGE_HI + 0.38 * sky_hor)[None, :] * hk

    col = np.clip(col, 0.04, 0.955).astype(np.float32)
    patch = canvas[y0:y1, x0:x1]
    patch[mask] = patch[mask] * (1.0 - ea[:, None]) + col * ea[:, None]


def _draw_wispy_seed_head(
    canvas: np.ndarray,
    pose: dict,
    s: float,
    draw_stamp,
    fp_b: list,
    blade_seed: float = 0.0,
):
    """Draw a delicate wispy botanical grass seed-head along the upper 24% of a slender cantilever stalk."""
    pts = pose["points"]
    n_seg = pts.shape[0] - 1
    if n_seg < 3:
        return
    c_seed_lit = np.array([0.928, 0.892, 0.642], dtype=np.float32)
    c_seed_mid = np.array([0.785, 0.752, 0.435], dtype=np.float32)
    start_i = max(1, int(round(n_seg * 0.72)))
    for k, si in enumerate(range(start_i, n_seg + 1)):
        px = float(pts[si, 0])
        py = float(pts[si, 1])
        t_head = float(si - start_i) / float(max(1, n_seg - start_i))
        ang = float(pose["angles"][min(si, n_seg - 1)])
        side = 1.0 if ((k + int(blade_seed)) % 2 == 0) else -1.0
        off = (1.6 + 1.4 * (1.0 - 0.5 * t_head)) * s
        nx = -math.sin(ang) * side * off
        ny = math.cos(ang) * side * off
        rx = (3.6 - 1.2 * t_head) * s
        ry = (1.7 - 0.4 * t_head) * s
        col = c_seed_lit if (k % 2 == 0) else c_seed_mid
        draw_stamp(canvas, px + nx, py + ny, rx, ry, ang + 0.32 * side, fp_b[(k + int(blade_seed)) % len(fp_b)], col, alpha_scale=0.84)


def _ridge_y(x_px, W: int, H: int = 720) -> np.ndarray:
    """Smooth ascending hillside horizon contour matching 05-03a 3D camera."""
    s = float(H) / 720.0
    u = np.asarray(x_px, dtype=np.float32) / float(W)
    return ((348.0 - 92.0 * u - 10.0 * np.sin(math.pi * u)) * s).astype(np.float32)


def _compute_amy_top_profile(char_mask: np.ndarray) -> np.ndarray:
    """Return smoothed top-edge y(x) of Amy's resting placeholder silhouette."""
    H, W = char_mask.shape
    s = float(H) / 720.0
    top = np.full(W, float(H), dtype=np.float32)
    xs = np.where(np.any(char_mask, axis=0))[0]
    for xx in xs:
        top[xx] = float(np.argmax(char_mask[:, xx]))
    k_half = int(round(12 * s))
    k_len = 2 * k_half + 1
    ker = np.ones(k_len, dtype=np.float32) / float(k_len)
    return np.convolve(np.pad(top, k_half, mode="edge"), ker, mode="valid").astype(np.float32)


def _build_painterly_meadow_data(W: int, H: int, amy_top: np.ndarray):
    """Build slightly looser, more expressive & painterly abstract gouache brushwork wrapping 360 deg around Amy.

    - rib_strokes (~240 broad_drag directional bristle strokes): rich rolling sunlit/shadow meadow body
      from ridge -> hollow (visible hog-bristle ridges everywhere, zero flat gap, zero boxy blocks).
    - bg_blades (~450 looser expressive broad_drag + sweep strokes + ~145 hollow-cradle strokes):
      slightly wider, freer painterly strokes (hw=4.4..11.2px, ~56% broad_drag) coalescing into lyrical
      gouache grass waves rather than literal individual cartoon blades, wrapping smoothly behind Amy.
    - fg_blades (~106 expressive curved foreground gouache blades, hw=4.8..11.5px): matching locked 05-02
      r06j painterly economy, enveloping Amy across left, lower-center shirt, and right.
    """
    cache_key = (int(W), int(H))
    if cache_key in _PAINTERLY_CACHE:
        return _PAINTERLY_CACHE[cache_key]

    s = float(H) / 720.0
    rng = np.random.default_rng(3050323)

    # 1) Directional hog-bristle hillside foundation strokes (sweeping painterly meadow waves!)
    rib_strokes = []
    n_rows = 20
    for ri in range(n_rows):
        d_f = (ri + 0.5) / float(n_rows)
        n_cols = int(round(14 - 3 * d_f))
        for ci in range(n_cols):
            xc = -55.0 * s + (ci + float(rng.uniform(0.12, 0.88))) * ((float(W) + 110.0 * s) / float(n_cols))
            xr_cl = int(np.clip(round(xc), 0, W - 1))
            ry = float(_ridge_y(xc, W, H))
            yc = ry + 10.0 * s + (d_f ** 1.12) * (float(H) + 35.0 * s - ry) + float(rng.uniform(-13.0, 13.0)) * s
            u_x = xc / float(W)
            ay = float(amy_top[xr_cl])

            in_bx = 1.0 if xc < 1090.0 * s else max(0.0, 1.0 - (xc - 1090.0 * s) / (180.0 * s))
            ao_nest = float(np.clip((yc - (ay - 90.0 * s)) / (110.0 * s), 0.0, 1.0)) * in_bx
            slope_ang = math.radians(-16.0 - 7.5 * math.sin(u_x * 3.8 + d_f * 2.5) + float(rng.uniform(-9.0, 9.0)))
            L_rib = (130.0 + 135.0 * d_f) * float(rng.uniform(0.78, 1.28)) * s
            hw_rib = (10.5 + 10.0 * d_f) * float(rng.uniform(0.82, 1.24)) * s
            sag_rib = float(rng.uniform(-0.14, -0.04)) * L_rib

            cloud_sh = math.exp(-(((u_x - 0.28) / 0.25) ** 2 + ((d_f - 0.42) / 0.24) ** 2))
            sun_hi = math.exp(-(((u_x - 0.62) / 0.30) ** 2 + ((d_f - 0.22) / 0.20) ** 2))
            sun_rim = math.exp(-(((u_x - 0.48) / 0.36) ** 2 + ((d_f - 0.62) / 0.16) ** 2))
            tone = float(np.clip(
                0.55 + 0.23 * sun_hi + 0.16 * sun_rim - 0.36 * cloud_sh - 0.44 * ao_nest + float(rng.uniform(-0.12, 0.12)),
                0.03, 1.0,
            ))
            rib_strokes.append((
                yc, xc, yc, slope_ang, L_rib, hw_rib, sag_rib, tone, d_f,
                int(rng.integers(0, 10)), float(rng.uniform(-0.028, 0.028)),
            ))
    rib_strokes.sort(key=lambda it: it[0])

    # 2) Round 23: Continuous 3-tier botanical cantilever meadow bed (horizon-crest, mid-meadow, foreground)
    #    - Horizon-crest tier (~92 blades spanning full width along _ridge_y, never a flat ruler edge!)
    #    - Mid-meadow nestling tier (~255 blades + ~75 hollow-cradle blades cradling Amy's dress & hair)
    #    - Wildflowers (~22 tiny crisp 4-5 petal flowers on cantilever stalks) & ~16 wispy seed-heads
    #    - Foreground hero botanical blades (~108 arching & drooping tapered ribbon blades across full bottom
    #      width + graceful asymmetric left/right arching reeds — ZERO stiff parallel vertical broom bunches!)
    horizon_blades = []
    n_hor = 92
    for hi in range(n_hor):
        u_h = -0.02 + (float(hi) + float(rng.uniform(0.12, 0.88))) * (1.04 / float(n_hor))
        x_root = u_h * float(W)
        ry = float(_ridge_y(x_root, W, H))
        y_root = ry + float(rng.uniform(2.0, 22.0)) * s
        counter = (float(rng.random()) < 0.24)
        base_lean = math.radians(float(rng.uniform(-24.0, -6.0)) if counter else float(rng.uniform(14.0, 44.0)))
        rest_droop = math.radians(float(rng.uniform(-34.0, -14.0)) if counter else float(rng.uniform(16.0, 46.0)))
        len_b = float(rng.uniform(28.0, 72.0)) * s
        wid_b = float(rng.uniform(3.2, 7.0)) * s
        stiff_b = float(rng.uniform(0.90, 1.28))
        sun_hi = math.exp(-(((u_h - 0.62) / 0.34) ** 2))
        tone_v = float(np.clip(0.56 + 0.24 * sun_hi + float(rng.uniform(-0.14, 0.14)), 0.18, 0.96))
        horizon_blades.append((
            y_root, x_root, y_root, 0.08 + float(rng.uniform(0.0, 0.14)),
            len_b, wid_b, -0.5 * math.pi + base_lean, rest_droop,
            stiff_b, tone_v, float(rng.uniform(0.0, 20.0)),
        ))
    horizon_blades.sort(key=lambda it: it[0])

    # Mid-meadow nestling tier (continuous across entire width, varied widths 3.5..11px, varied lean + cross-blades)
    bg_items = []
    n_strata = 15
    for si in range(n_strata):
        t_s = (si + 0.5) / float(n_strata)
        d_frac = t_s ** 1.16
        n_across = int(round(21 - 5 * (d_frac ** 0.7)))
        step_x = (float(W) + 70.0 * s) / float(max(n_across, 1))
        for xi in range(n_across):
            x_root = -35.0 * s + (xi + float(rng.uniform(0.10, 0.90))) * step_x
            xr_cl = int(np.clip(round(x_root), 0, W - 1))
            ry = float(_ridge_y(x_root, W, H))
            y_root = ry + 12.0 * s + d_frac * (float(H) + 28.0 * s - ry) + float(rng.uniform(-11.0, 11.0)) * s
            if y_root < ry + 8.0 * s:
                y_root = ry + 8.0 * s
            u_x = x_root / float(W)
            ay = float(amy_top[xr_cl])

            cl_ph = math.sin((x_root / s) * 0.020 + d_frac * 7.0) + 0.50 * math.cos((x_root / s) * 0.046 - d_frac * 9.0)
            in_bx = 1.0 if x_root < 1090.0 * s else max(0.0, 1.0 - (x_root - 1090.0 * s) / (180.0 * s))
            ao_nest = float(np.clip((y_root - (ay - 68.0 * s)) / (85.0 * s), 0.0, 1.0)) * in_bx

            wid_b = (3.6 + 6.8 * (d_frac ** 0.95)) * float(rng.uniform(0.76, 1.24)) * s
            len_b = (58.0 + 108.0 * (d_frac ** 1.02)) * float(rng.uniform(0.76, 1.30)) * (1.0 + 0.12 * cl_ph) * s

            # Natural botanical arch directions: ~72% leaning with breeze + ~28% counter-leaning cross-blades
            counter = (float(rng.random()) < 0.28)
            if counter:
                lean_deg = float(rng.uniform(-36.0, -8.0))
                droop_deg = float(rng.uniform(-50.0, -18.0))
            else:
                lean_deg = 16.0 + 20.0 * max(0.0, 1.0 - d_frac / 0.72) + 8.5 * cl_ph + float(rng.uniform(-10.0, 12.0))
                droop_deg = float(rng.uniform(22.0, 58.0))
            ang = -0.5 * math.pi + math.radians(lean_deg)
            rest_droop = math.radians(droop_deg)
            stiff_b = float(rng.uniform(0.78, 1.22))

            cloud_sh = math.exp(-(((u_x - 0.28) / 0.25) ** 2 + ((d_frac - 0.42) / 0.24) ** 2))
            sun_hi = math.exp(-(((u_x - 0.62) / 0.30) ** 2 + ((d_frac - 0.22) / 0.20) ** 2))
            sun_rim = math.exp(-(((u_x - 0.48) / 0.38) ** 2 + ((d_frac - 0.60) / 0.16) ** 2))
            tone_v = float(np.clip(
                0.54 + 0.24 * sun_hi + 0.16 * sun_rim - 0.30 * cloud_sh + float(rng.uniform(-0.12, 0.12)),
                0.10, 1.0,
            ))
            root_sh = float(np.clip(0.28 + 0.34 * d_frac + 0.42 * ao_nest + 0.22 * cloud_sh, 0.18, 0.94))
            bg_items.append((
                y_root, 0, x_root, y_root, ang, rest_droop, len_b, wid_b,
                root_sh, tone_v, d_frac, stiff_b, float(rng.uniform(0.0, 30.0)), False,
            ))

    # ~75 lush hollow-cradle botanical blades wrapping around Amy's back, neck & hair
    for ci in range(75):
        x_root = float(rng.uniform(-18.0 * s, W + 22.0 * s))
        xr_cl = int(np.clip(round(x_root), 0, W - 1))
        ay = float(amy_top[xr_cl])
        if x_root < 1070.0 * s:
            y_root = ay + float(rng.uniform(-72.0, 88.0)) * s
        else:
            y_root = float(rng.uniform(415.0 * s, H + 28.0 * s))
        ry = float(_ridge_y(x_root, W, H))
        if y_root < ry + 26.0 * s:
            continue
        d_frac = float(np.clip((y_root - ry) / max(float(H) + 30.0 * s - ry, 1.0), 0.38, 1.0))
        is_sh = (ci % 3 == 0)
        wid_b = float(rng.uniform(5.2, 10.6)) * s
        len_b = float(rng.uniform(86.0, 165.0)) * s
        counter = (float(rng.random()) < 0.32)
        lean_deg = float(rng.uniform(-34.0, -6.0)) if counter else float(rng.uniform(12.0, 42.0))
        droop_deg = float(rng.uniform(-54.0, -22.0)) if counter else float(rng.uniform(24.0, 62.0))
        root_sh = float(rng.uniform(0.72, 0.95)) if is_sh else float(rng.uniform(0.40, 0.72))
        tone_v = float(rng.uniform(0.24, 0.48)) if is_sh else float(rng.uniform(0.60, 0.96))
        bg_items.append((
            y_root, 0, x_root, y_root, -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            len_b, wid_b, root_sh, tone_v, d_frac, float(rng.uniform(0.76, 1.15)), float(rng.uniform(0.0, 30.0)), False,
        ))

    # 16 wispy grass seed-heads on slender flexible cantilever stalks embedded in the mid-meadow
    for shi in range(16):
        u_sh = 0.05 + (float(shi) + float(rng.uniform(0.15, 0.85))) * (0.90 / 16.0)
        x_root = u_sh * float(W)
        ry = float(_ridge_y(x_root, W, H))
        d_sh = float(rng.uniform(0.16, 0.62))
        y_root = ry + 18.0 * s + d_sh * (float(H) - ry - 95.0 * s)
        lean_deg = float(rng.uniform(10.0, 34.0)) if (shi % 4 != 0) else float(rng.uniform(-24.0, -8.0))
        droop_deg = float(rng.uniform(28.0, 52.0)) if lean_deg >= 0.0 else float(rng.uniform(-48.0, -24.0))
        bg_items.append((
            y_root + 4.0 * s, 2, x_root, y_root, -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            float(rng.uniform(76.0, 128.0)) * s, float(rng.uniform(2.2, 3.4)) * s,
            0.48, 0.76, d_sh, float(rng.uniform(0.64, 0.82)), float(shi) * 1.7 + 0.5, True,
        ))

    # Sparse tiny crisp white 4-5 petal wildflowers (3-6px) embedded in the mid-meadow on cantilever stalks
    flower_specs = [
        (0.08, 0.24, 5.2), (0.13, 0.16, 4.4), (0.19, 0.12, 4.6), (0.25, 0.19, 5.4),
        (0.31, 0.14, 4.8), (0.16, 0.36, 5.8), (0.22, 0.44, 6.0), (0.29, 0.30, 5.2),
        (0.41, 0.20, 4.8), (0.48, 0.15, 4.4), (0.56, 0.23, 5.2), (0.65, 0.19, 4.8),
        (0.75, 0.15, 4.6), (0.82, 0.12, 4.4), (0.87, 0.24, 5.4), (0.84, 0.42, 6.0),
        (0.91, 0.52, 6.2), (0.79, 0.56, 5.6),
    ]
    for fi, (fx_u, fd_u, frad) in enumerate(flower_specs):
        fx = fx_u * float(W)
        ry = float(_ridge_y(fx, W, H))
        fy = ry + 18.0 * s + fd_u * (float(H) - ry - 52.0 * s)
        bg_items.append((
            fy + 8.0 * s, 1,
            fx, fy, frad * s, float(rng.uniform(0.0, 2.0 * math.pi)),
            int(fi % 8), fd_u, float(fi) * 1.13,
        ))

    bg_items.sort(key=lambda it: it[0])

    # 3) Round 23: Organic, gracefully arching & drooping foreground hero botanical blades
    #    (COMPLETELY REMOVED Round 20's stiff parallel vertical broom bunches!)
    #    - Continuous lush foreground ribbon blades across the full bottom width sweeping gently inward
    #      and partially overlapping the lower edge of Amy's cream-white dress
    #    - Sparse asymmetric graceful tall arching foreground reeds bowing over left & right lower-mid thirds
    #    - Strict clearance around Amy's sunlit face/cheek!
    fg_items = []

    # 3a) Continuous lower foreground bed spanning entire bottom width (68 lush arching & drooping ribbon blades)
    n_fg_bed = 68
    for fbi in range(n_fg_bed):
        u_f = -0.03 + (float(fbi) + float(rng.uniform(0.12, 0.88))) * (1.06 / float(n_fg_bed))
        x_root = u_f * float(W)
        # Keep blades directly under Amy's sunlit face/cheek shorter & sweeping away from her cheek
        near_face = (0.55 <= u_f <= 0.74)
        y_root = float(H) + float(rng.uniform(4.0, 30.0)) * s
        if near_face:
            len_b = float(rng.uniform(68.0, 125.0)) * s
            wid_b = float(rng.uniform(6.0, 11.5)) * s
            # Sweep gently outward away from cheek (leftward if <0.64, rightward if >=0.64)
            lean_deg = float(rng.uniform(-42.0, -18.0)) if u_f < 0.64 else float(rng.uniform(22.0, 46.0))
            droop_deg = float(rng.uniform(-56.0, -28.0)) if u_f < 0.64 else float(rng.uniform(32.0, 62.0))
        elif u_f < 0.55:
            # Lower-left and lower-center blades sweeping organically over lower edge of Amy's white dress
            len_b = float(rng.uniform(132.0, 268.0)) * s
            wid_b = float(rng.uniform(9.2, 20.5)) * s
            counter = (float(rng.random()) < 0.34)
            if counter:
                lean_deg = float(rng.uniform(-34.0, -8.0))
                droop_deg = float(rng.uniform(-72.0, -34.0))
            else:
                lean_deg = float(rng.uniform(12.0, 44.0))
                droop_deg = float(rng.uniform(36.0, 78.0))
        else:
            # Lower-right blades framing Amy's dark hair and curving organically inward/outward
            len_b = float(rng.uniform(128.0, 275.0)) * s
            wid_b = float(rng.uniform(9.0, 19.8)) * s
            counter = (float(rng.random()) < 0.56)
            if counter:
                lean_deg = float(rng.uniform(-36.0, -10.0))
                droop_deg = float(rng.uniform(-68.0, -32.0))
            else:
                lean_deg = float(rng.uniform(10.0, 36.0))
                droop_deg = float(rng.uniform(30.0, 66.0))
        depth_fg = float(rng.uniform(0.72, 1.00))
        stiff_b = float(rng.uniform(0.74, 1.14))
        tone_v = float(rng.uniform(0.32, 0.94))
        fg_items.append((
            depth_fg, x_root, y_root, -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            len_b, wid_b, stiff_b, tone_v, float(rng.uniform(0.0, 40.0)),
        ))

    # 3b) Asymmetric graceful tall arching reeds on left lower-mid third (18 blades, fountain-like gravity droop!)
    for lri in range(18):
        u_lr = -0.02 + float(rng.beta(1.05, 1.75)) * 0.26
        x_root = u_lr * float(W)
        y_root = float(H) + float(rng.uniform(6.0, 28.0)) * s - (0.24 - min(0.24, max(0.0, u_lr))) * float(rng.uniform(0.0, 64.0)) * s
        is_tall = (lri < 8)
        len_b = (float(rng.uniform(325.0, 475.0)) if is_tall else float(rng.uniform(225.0, 345.0))) * s
        wid_b = float(rng.uniform(10.5, 22.0)) * (1.06 - 0.65 * max(0.0, u_lr)) * s
        # Graceful fountain-like arch & gravity droop curving broadly across left third (never stiff vertical sticks!)
        if lri % 5 == 0:
            lean_deg = float(rng.uniform(-16.0, -4.0))
            droop_deg = float(rng.uniform(-62.0, -34.0))
        else:
            lean_deg = float(rng.uniform(10.0, 34.0))
            droop_deg = float(rng.uniform(44.0, 84.0))
        depth_fg = float(rng.uniform(0.78, 1.00))
        stiff_b = float(rng.uniform(0.70, 1.05))
        tone_v = float(rng.uniform(0.36, 0.96))
        fg_items.append((
            depth_fg, x_root, y_root, -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            len_b, wid_b, stiff_b, tone_v, float(rng.uniform(0.0, 40.0)),
        ))

    # 3c) Asymmetric graceful tall arching reeds on right lower-mid third (18 blades, framing Amy's dark hair!)
    for rri in range(18):
        u_rr = 1.02 - float(rng.beta(1.05, 1.80)) * 0.22
        x_root = u_rr * float(W)
        y_root = float(H) + float(rng.uniform(6.0, 28.0)) * s - (max(0.0, u_rr - 0.80)) * float(rng.uniform(0.0, 72.0)) * s
        is_tall = (rri < 8)
        len_b = (float(rng.uniform(310.0, 455.0)) if is_tall else float(rng.uniform(210.0, 325.0))) * s
        wid_b = float(rng.uniform(9.8, 20.5)) * s
        # Mix of graceful inward-bowing reeds (strictly clear of cheek!) and outward-bowing reeds
        if rri % 3 == 0:
            lean_deg = float(rng.uniform(8.0, 26.0))
            droop_deg = float(rng.uniform(38.0, 72.0))
        else:
            lean_deg = float(rng.uniform(-24.0, -6.0))
            droop_deg = float(rng.uniform(-76.0, -40.0))
        depth_fg = float(rng.uniform(0.78, 1.00))
        stiff_b = float(rng.uniform(0.70, 1.06))
        tone_v = float(rng.uniform(0.34, 0.94))
        fg_items.append((
            depth_fg, x_root, y_root, -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            len_b, wid_b, stiff_b, tone_v, float(rng.uniform(0.0, 40.0)),
        ))

    fg_items.sort(key=lambda it: it[0])
    _PAINTERLY_CACHE[cache_key] = (rib_strokes, horizon_blades, bg_items, fg_items)
    return _PAINTERLY_CACHE[cache_key]


def _paint_painterly_sky_and_clouds(canvas: np.ndarray, W: int, H: int, sky: dict, brushes: dict,
                                    amy_top: np.ndarray, cloud_dx: float, draw_curved_stroke):
    """Layer 1: Unified 05-01c / 05-02 dry-brush gouache sky + hog-bristle clouds drifting gently rightward."""
    s = float(H) / 720.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ry_row = _ridge_y(np.arange(W, dtype=np.float32), W, H)
    ry_2d = ry_row[None, :]

    c_zen = (sky["zenith"].astype(np.float32) * 0.92 + np.array([0.36, 0.56, 0.80], dtype=np.float32) * 0.08).astype(np.float32)
    c_mid = sky["mid_sky"].astype(np.float32)
    c_hor = (sky["horizon"].astype(np.float32) * 0.88 + np.array([0.92, 0.91, 0.84], dtype=np.float32) * 0.12).astype(np.float32)
    c_sun_glow = np.array([0.952, 0.926, 0.824], dtype=np.float32)
    sky_t = np.clip(yy / np.maximum(ry_2d + 22.0 * s, 1.0), 0.0, 1.0)
    t1 = np.clip(sky_t / 0.54, 0.0, 1.0)[..., None]
    t2 = np.clip((sky_t - 0.54) / 0.46, 0.0, 1.0)[..., None]
    canvas[:] = np.where(sky_t[..., None] < 0.54, c_zen * (1.0 - t1) + c_mid * t1, c_mid * (1.0 - t2) + c_hor * t2)
    # Subtle warm upper-left Swedish summer sunlit atmospheric glow in open sky
    u_nx = (xx / max(float(W), 1.0)) * 2.0 - 1.0
    v_ny = yy / max(float(H), 1.0)
    sun_w = (0.24 * np.exp(-(((u_nx + 0.58) * 0.88) ** 2 + ((v_ny - 0.14) * 1.25) ** 2) / 0.46))[..., None].astype(np.float32)
    canvas[:] = canvas * (1.0 - sun_w) + c_sun_glow[None, None, :] * sun_w

    cld_b = brushes["cloud"]
    cld_v = brushes.get("cloud_val")
    flt_b = brushes["flat"]
    flt_v = brushes.get("flat_val")
    brd_b = brushes.get("broad_drag", cld_b)
    brd_v = brushes.get("broad_drag_val", cld_v)

    rng_s = np.random.default_rng(3050388)
    for si in range(36):
        sy = float(rng_s.uniform(-16.0, 330.0)) * s
        sx0 = float(rng_s.uniform(-120.0 * s, W * 0.72))
        sl = float(rng_s.uniform(280.0, 560.0)) * s
        st = float(np.clip(sy / (330.0 * s), 0.0, 1.0))
        scol = c_zen * (1.0 - st) + c_hor * st
        scol = np.clip(scol * float(rng_s.uniform(0.955, 1.045)), 0.05, 0.95).astype(np.float32)
        bi = si % len(flt_b)
        draw_curved_stroke(
            canvas, sx0, sy, sx0 + sl, sy - float(rng_s.uniform(10.0, 34.0)) * s,
            float(rng_s.uniform(-12.0, 12.0)) * s, float(rng_s.uniform(26.0, 54.0)) * s,
            flt_b[bi] if (si % 2 == 0) else cld_b[bi % len(cld_b)], scol, None, 0.34,
            val_mod_tex=(flt_v[bi] if (si % 2 == 0) else cld_v[bi % len(cld_v)]), val_strength=0.042,
        )

    # Round 20: Bold sweeping cerulean dry-brush sky brushwork (unmistakable directional hog-bristle gouache sky!)
    c_cerulean_hi = np.array([0.558, 0.742, 0.918], dtype=np.float32)
    c_cerulean_dp = np.array([0.285, 0.510, 0.798], dtype=np.float32)
    for di in range(38):
        dy_s = float(rng_s.uniform(-8.0, 310.0)) * s
        dx0 = float(rng_s.uniform(-110.0 * s, W * 0.80))
        dlen = float(rng_s.uniform(260.0, 580.0)) * s
        dt = float(np.clip(dy_s / (315.0 * s), 0.0, 1.0))
        d_base = c_zen * (1.0 - dt) + c_hor * dt
        d_tint = c_cerulean_dp * (1.0 - dt) + c_cerulean_hi * dt
        d_col0 = np.clip(0.42 * d_base + 0.58 * d_tint, 0.05, 0.945).astype(np.float32)
        d_col1 = np.clip(d_col0 * float(rng_s.uniform(0.91, 1.09)), 0.05, 0.945).astype(np.float32)
        bi_d = di % len(brd_b)
        draw_curved_stroke(
            canvas, dx0, dy_s, dx0 + dlen, dy_s - float(rng_s.uniform(8.0, 34.0)) * s,
            float(rng_s.uniform(-16.0, 16.0)) * s, float(rng_s.uniform(22.0, 48.0)) * s,
            brd_b[bi_d] if (di % 2 == 0) else flt_b[di % len(flt_b)],
            d_col0, d_col1, float(rng_s.uniform(0.24, 0.36)),
            val_mod_tex=(brd_v[bi_d] if brd_v is not None else None), val_strength=0.075,
            capillary_rim=0.0,
        )

    # Round 20: Bold, angular, sculptural flat-brush gouache cumulus cloud slabs
    # (bright warm-cream sunlit tops `#FAF4E6` vs. crisp cool periwinkle-lavender shadow undersides `#8A9EC8`-`#A5B8DC`!)
    c_rim = np.array([0.956, 0.938, 0.882], dtype=np.float32)       # blazing warm-cream sunlit crown edge (#FAF4E6 clamped <0.96)
    c_crown = np.array([0.950, 0.928, 0.858], dtype=np.float32)     # warm sunlit cream slab
    c_lit = np.array([0.936, 0.912, 0.842], dtype=np.float32)       # bright cream body
    c_warm_mid = np.array([0.892, 0.864, 0.785], dtype=np.float32)  # warm pale-ochre mid-lit billow
    c_shd = np.array([0.565, 0.642, 0.808], dtype=np.float32)       # crisp cool periwinkle-lavender underside (#8A9EC8-#A5B8DC)
    c_under = np.array([0.445, 0.522, 0.722], dtype=np.float32)     # deep sculptural periwinkle-indigo underside anchor
    c_mid_bel = np.array([0.652, 0.722, 0.862], dtype=np.float32)   # cool periwinkle-lavender halftone (#A5B8DC)

    def _draw_gouache_cloud(puffs_spec, base_shelf, seed_c, dx_shift):
        # Round 20: Bold, angular, chiseled flat-brush gouache cumulus cloud slabs with crisp stepped
        # periwinkle-lavender underside planes and visible broad flat-brush texture (ZERO soft airbrush fuzz!)
        inv_s = 1.0 / max(s, 0.25)
        lx_t = (xx - dx_shift) * inv_s
        ly_t = yy * inv_s
        tooth_c = (
            0.50 * np.sin(lx_t * 0.36 + ly_t * 0.29 + seed_c)
            + 0.32 * np.cos(lx_t * 0.71 - ly_t * 0.61 + 0.8 * seed_c)
            + 0.18 * np.sin(lx_t * 1.18 + ly_t * 1.04 - 0.5 * seed_c)
        ).astype(np.float32)
        # Chiseled flat-brush contour facets (angular gouache slabs, zero high-freq comb spikes!)
        wob_c = (
            0.62 * np.sin(lx_t * 0.055 + ly_t * 0.048 + seed_c * 1.3)
            + 0.38 * np.cos(lx_t * 0.105 - ly_t * 0.088 - seed_c * 0.7)
        ).astype(np.float32)

        bx0_s, by0_s, bx1_s, by1_s, bh_s = base_shelf
        x0_p = bx0_s * s + dx_shift
        x1_p = bx1_s * s + dx_shift
        y0_p = by0_s * s
        y1_p = by1_s * s
        u_shelf = np.clip((xx - x0_p) / max(x1_p - x0_p, 1.0), 0.0, 1.0)
        y_base_line = y0_p * (1.0 - u_shelf) + y1_p * u_shelf + wob_c * (2.2 * s)

        # Build union SDF of chiseled angular superellipse cumulus slabs (p=3.6 -> sculptural flat-brush slabs!)
        sdf_union = np.full((H, W), 1e3, dtype=np.float32)
        crown_weight = np.zeros((H, W), dtype=np.float32)
        puff_mid_weight = np.zeros((H, W), dtype=np.float32)
        for pi_c, (px_c, py_c, rx_c, ry_c, tilt_c, is_hero_dome) in enumerate(puffs_spec):
            cx_p = px_c * s + dx_shift
            cy_p = py_c * s
            rx_p = max(rx_c * s, 4.0)
            ry_p = max(ry_c * s, 4.0)
            ct_p, st_p = math.cos(math.radians(tilt_c)), math.sin(math.radians(tilt_c))
            dx_p = xx - cx_p
            dy_p = yy - cy_p
            ux_p = (dx_p * ct_p + dy_p * st_p) / rx_p
            uy_p = (-dx_p * st_p + dy_p * ct_p) / ry_p
            # Superellipse p=2.6 gives sculptural rounded-blocky gouache cloud slabs without vertical wall edges!
            d_se = (np.abs(ux_p) ** 2.6 + np.abs(uy_p) ** 2.6) ** (1.0 / 2.6) - 1.0
            d_se = d_se + (wob_c * 0.036 + tooth_c * 0.014)
            sdf_union = np.minimum(sdf_union, d_se)
            in_dome = np.clip((0.04 - d_se) / 0.14, 0.0, 1.0)
            sun_face = np.clip(0.62 - 0.56 * ux_p - 0.68 * uy_p, 0.0, 1.0)
            if is_hero_dome:
                crown_weight = np.maximum(crown_weight, in_dome * (sun_face ** 1.15))
            puff_mid_weight = np.maximum(puff_mid_weight, in_dome * np.clip(0.55 + 0.48 * uy_p + 0.30 * ux_p, 0.0, 1.0))

        # Clean flat underside clip plane: flattens the bottom of the cumulus bank into a crisp chiseled shelf
        # without introducing harsh vertical left/right walls!
        d_bottom = (yy - (y_base_line + 0.36 * bh_s * s)) / max(22.0 * s, 1.0)
        sdf_cloud = np.maximum(sdf_union, d_bottom)

        # Crisp opaque flat-brush gouache alpha edge (zero soft airbrush blur!)
        edge_w = max(0.036, 0.046 / max(s, 0.5))
        cloud_alpha = np.clip((0.0 - sdf_cloud) / edge_w + 0.5, 0.0, 1.0)
        cloud_alpha = (cloud_alpha * cloud_alpha * (3.0 - 2.0 * cloud_alpha)).astype(np.float32)
        if not np.any(cloud_alpha > 0.01):
            return

        # Stepped chiseled planar gouache shading inside the cloud slab:
        dist_from_base = (y_base_line + 0.28 * bh_s * s) - yy
        shelf_t = np.clip(1.0 - dist_from_base / max(bh_s * s * 1.25, 6.0), 0.0, 1.0)
        # Clean gouache shadow break along the flat cloud base
        shelf_step = np.clip((shelf_t - 0.30) / 0.22, 0.0, 1.0)
        shelf_step = shelf_step * shelf_step * (3.0 - 2.0 * shelf_step)
        under_deep_w = np.clip((shelf_t - 0.54) / 0.24, 0.0, 1.0) * (0.45 + 0.55 * u_shelf)
        c_shelf_col = (
            c_shd[None, None, :] * (1.0 - 0.52 * under_deep_w[..., None])
            + c_under[None, None, :] * (0.52 * under_deep_w[..., None])
        )

        # Chiseled cream-white body + bright sunlit crown edge + cool periwinkle halftone band
        brush_grain = 0.030 * wob_c + 0.024 * tooth_c
        body_warm_w = np.clip(0.24 + 0.42 * puff_mid_weight + brush_grain, 0.0, 0.68)[..., None]
        c_body = c_lit[None, None, :] * (1.0 - body_warm_w) + c_warm_mid[None, None, :] * body_warm_w
        half_w = np.clip((shelf_t - 0.14) / 0.18, 0.0, 1.0) * (1.0 - shelf_step) * 0.56
        c_body = c_body * (1.0 - half_w[..., None]) + c_mid_bel[None, None, :] * half_w[..., None]
        cw_step = np.clip((crown_weight - 0.30) / 0.20, 0.0, 1.0)[..., None]
        c_body = c_body * (1.0 - cw_step) + (0.45 * c_crown + 0.55 * c_rim)[None, None, :] * cw_step

        c_cloud = c_body * (1.0 - shelf_step[..., None]) + c_shelf_col * shelf_step[..., None]
        c_cloud = np.clip(c_cloud * (1.0 + 0.024 * tooth_c[..., None]), 0.04, 0.958).astype(np.float32)

        sky_only_a = cloud_alpha * np.clip((ry_2d + 14.0 * s - yy) / max(10.0 * s, 1.0), 0.0, 1.0)
        a_3 = (sky_only_a * 0.98)[..., None]
        canvas[:] = canvas * (1.0 - a_3) + c_cloud * a_3

    # Clouds glide gently rightward (+cloud_dx) on the calm lingering summer high-altitude wind!
    # Left chunky rounded-blocky cumulus bank
    _draw_gouache_cloud(
        puffs_spec=[
            ( 42.0,  76.0, 74.0, 34.0, -7.0, True),
            (126.0,  58.0, 80.0, 38.0, -6.0, True),
            (204.0,  76.0, 70.0, 32.0, -5.0, True),
            (268.0,  92.0, 56.0, 24.0, -4.0, False),
            ( 92.0,  96.0, 96.0, 26.0, -5.0, False),
        ],
        base_shelf=(-28.0, 114.0, 322.0, 96.0, 24.0),
        seed_c=1, dx_shift=cloud_dx,
    )

    # Right hero chunky rounded-blocky cumulus bank (inspected at 200% macro in Seq 5 KF #05!)
    _draw_gouache_cloud(
        puffs_spec=[
            ( 898.0, 128.0, 76.0, 32.0, -9.0, True),
            ( 984.0, 102.0, 86.0, 42.0, -9.0, True),
            (1082.0,  76.0, 92.0, 46.0, -8.0, True),
            (1176.0,  64.0, 84.0, 40.0, -7.0, True),
            (1236.0,  86.0, 62.0, 30.0, -6.0, False),
            (1048.0, 122.0, 128.0, 30.0, -8.0, False),
        ],
        base_shelf=(818.0, 148.0, 1272.0, 102.0, 26.0),
        seed_c=5, dx_shift=cloud_dx * 0.85,
    )

    # Seamless meadow base wash under the sweeping bristle strokes
    g_ridge_bg = (pal.GRASS_BRIGHT * 0.50 + pal.GRASS_MID * 0.50).astype(np.float32)
    g_mid_bg   = (pal.GRASS_MID * 0.72 + pal.GRASS_DARK * 0.28).astype(np.float32)
    g_nest_bg  = (pal.GRASS_DARK * 0.66 + pal.MOON_BLUE * 0.14 + pal.GRASS_MID * 0.12).astype(np.float32)
    d_2d = np.clip((yy - ry_2d) / np.maximum(float(H) - ry_2d, 1.0), 0.0, 1.0)
    ay_2d = amy_top[None, :]
    in_x2 = np.clip((1140.0 * s - xx) / (140.0 * s), 0.0, 1.0)
    nest_2d = np.clip((yy - (ay_2d - 95.0 * s)) / (120.0 * s), 0.0, 1.0) * in_x2
    w_dark = np.clip(d_2d * 0.68 + nest_2d * 0.44, 0.0, 1.0)[..., None]
    w_top = np.clip(1.0 - d_2d / 0.38, 0.0, 1.0)[..., None]
    meadow_base = (g_mid_bg * (1.0 - w_dark) + g_nest_bg * w_dark) * (1.0 - 0.52 * w_top) + g_ridge_bg * (0.52 * w_top)
    ridge_mask = np.clip((yy - (ry_2d + 3.0 * s)) / (5.0 * s), 0.0, 1.0)[..., None]
    canvas[:] = canvas * (1.0 - ridge_mask) + meadow_base * ridge_mask


def _paint_amy_placeholder(canvas: np.ndarray, base_rgb: np.ndarray, char_mask: np.ndarray,
                           sky: dict, brushes: dict, draw_curved_stroke, t_8fps: float = 0.0):
    """Sculpted painterly gouache/impasto character pass for Shot 05-03a:
      - Sculpted linen cloth folds (warm sunlit cream impasto ridges vs. cool periwinkle/indigo shadow hollows)
      - Expressive directional indigo/slate hair brushwork + warm golden-cream sunlit rim + 8fps wind-flutter strands
      - Soft warm-to-cool painterly skin/head brushwork & brow/cheek sunlit rim integration
      - Ambient green meadow bounce-light along the lower dress/shirt edge + grounded hollow contact shadow
    """
    H, W, _ = canvas.shape
    s = float(H) / 720.0
    ys, xs = np.where(char_mask)
    if len(xs) < 20:
        return
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)

    # 1) Grounded cool olive-indigo hollow contact shadow cradling the silhouette
    sh_col = (pal.GRASS_DARK * 0.42 + pal.MOON_BLUE * 0.28).astype(np.float32)
    pad = int(round(22 * s))
    sy0, sy1 = max(0, by0 - pad), min(H, by1 + pad)
    sx0, sx1 = max(0, bx0 - pad), min(W, bx1 + pad)
    sub_m = char_mask[sy0:sy1, sx0:sx1]
    dil = np.zeros_like(sub_m, dtype=np.float32)
    dy_s = int(round(5 * s))
    dx_s = int(round(4 * s))
    for dy in (-2 * dy_s, -dy_s, 0, dy_s, 2 * dy_s):
        for dx in (-2 * dx_s, -dx_s, 0, dx_s, 2 * dx_s):
            # Bias shadow slightly downward/rightward away from upper-left summer sun
            oy = dy + int(round(3 * s))
            ox = dx + int(round(2 * s))
            r0 = max(0, -oy); r1 = sub_m.shape[0] - max(0, oy)
            c0 = max(0, -ox); c1 = sub_m.shape[1] - max(0, ox)
            dr0 = max(0, oy); dr1 = sub_m.shape[0] - max(0, -oy)
            dc0 = max(0, ox); dc1 = sub_m.shape[1] - max(0, -ox)
            if r1 > r0 and c1 > c0:
                dil[dr0:dr1, dc0:dc1] += sub_m[r0:r1, c0:c1].astype(np.float32)
    dil = np.clip(dil / 14.0, 0.0, 1.0)
    sh_a = dil * (~sub_m).astype(np.float32) * 0.52
    if np.any(sh_a > 0.01):
        patch = canvas[sy0:sy1, sx0:sx1]
        patch[:] = patch * (1.0 - sh_a[..., None]) + sh_col[None, None, :] * sh_a[..., None]

    sub_rgb = base_rgb[by0:by1, bx0:bx1].astype(np.float32)
    local_m = char_mask[by0:by1, bx0:bx1]
    r_c, g_c, b_c = sub_rgb[..., 0], sub_rgb[..., 1], sub_rgb[..., 2]
    lum_c = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
    lum_s = lum_c.copy()
    n_blur = max(1, int(round(5 * s * s)))
    for _ in range(n_blur):
        p = np.pad(lum_s, 1, mode="edge")
        lum_s = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
                 + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
                 + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0

    yy_l, xx_l = np.mgrid[0:bh, 0:bw].astype(np.float32)
    fx_l = xx_l / max(float(bw), 1.0)
    fy_l = yy_l / max(float(bh), 1.0)
    warm_exc = r_c - b_c

    is_hair_raw = local_m & (fx_l > 0.72) & (lum_c < 0.24)
    is_skin_raw = local_m & (~is_hair_raw) & (fx_l > 0.56) & ((r_c - g_c) > 0.018) & (warm_exc > 0.030) & (lum_c < 0.88)
    is_skin_raw = is_skin_raw | (local_m & (~is_hair_raw) & (fx_l > 0.72) & (fy_l < 0.74) & (lum_c > 0.26) & (lum_c < 0.72))
    is_shirt = local_m & (~is_hair_raw) & (~is_skin_raw)

    # Round 5: Replace any straight vertical hairline clip with a curved, organic hand-painted hair cap!
    is_hair = is_hair_raw.copy()
    is_skin = is_skin_raw.copy()
    head_geom = None
    signed_hair_dist = None
    if np.any(is_hair_raw) and np.any(is_skin_raw):
        is_head = is_hair_raw | is_skin_raw
        hy_all, hx_all = np.where(is_head)
        hd_x0, hd_x1 = float(hx_all.min()), float(hx_all.max())
        hd_y0, hd_y1 = float(hy_all.min()), float(hy_all.max())
        hd_w = max(hd_x1 - hd_x0, 12.0 * s)
        hd_h = max(hd_y1 - hd_y0, 12.0 * s)
        hr_x0_orig = float(np.where(is_hair_raw)[1].min())
        hv_hd = np.clip((yy_l - hd_y0) / hd_h, 0.0, 1.0)

        # Curved organic hairline sweeping forward over forehead/crown, recessing softly at temple,
        # and sweeping forward into a tapered cheek/sideburn lock + hand-painted brush scallops!
        curve_sweep = (
            -0.25 * hd_w * np.exp(-((hv_hd - 0.14) / 0.22) ** 2)
            + 0.05 * hd_w * np.exp(-((hv_hd - 0.48) / 0.15) ** 2)
            - 0.16 * hd_w * np.exp(-((hv_hd - 0.80) / 0.20) ** 2)
            - 0.05 * hd_w * (1.0 - hv_hd)
        )
        scallops = (
            0.042 * hd_w * np.sin(hv_hd * 12.5 + 0.4)
            + 0.024 * hd_w * np.cos(hv_hd * 21.0 - 0.9)
        )
        x_hairline = hr_x0_orig + curve_sweep + scallops
        signed_hair_dist = (xx_l - x_hairline).astype(np.float32)
        is_hair = is_head & (signed_hair_dist >= 0.0)
        is_skin = is_head & (~is_hair)
        head_geom = (hd_x0, hd_y0, hd_w, hd_h, hr_x0_orig)

    # Interior distance from character silhouette (for sunlit rim-light & organic edge feather)
    dist_in = np.zeros((bh, bw), dtype=np.float32)
    cur_m = local_m.copy()
    n_er = max(4, int(round(12 * s)))
    for step_d in range(1, n_er):
        if not np.any(cur_m):
            break
        er = cur_m.copy()
        er[1:, :] &= cur_m[:-1, :]
        er[:-1, :] &= cur_m[1:, :]
        er[:, 1:] &= cur_m[:, :-1]
        er[:, :-1] &= cur_m[:, 1:]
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
    dist_in[cur_m] = float(n_er)

    flat_b = brushes["flat"]
    flat_v = brushes.get("flat_val")
    sw_b = brushes["sweep"]
    sw_v = brushes.get("sweep_val")
    br_b = brushes.get("broad_drag", flat_b)
    br_v = brushes.get("broad_drag_val", flat_v)

    # Round 20: Crisp high-contrast gouache character palette (warm cream-white dress + cool periwinkle-gray
    # shadow valleys, warm sunlit peach face + crisp jaw/neck shadow plane, rich dark indigo-black hair!)
    shirt_cream_hi = np.array([0.958, 0.942, 0.878], dtype=np.float32)  # crisp warm cream-white sunlit plane
    shirt_lit      = np.array([0.942, 0.924, 0.868], dtype=np.float32)  # sunlit cream-white linen plane
    shirt_mid      = np.array([0.818, 0.842, 0.892], dtype=np.float32)  # soft sky-lit linen midtone
    shirt_shd      = np.array([0.525, 0.592, 0.745], dtype=np.float32)  # sculptural cool periwinkle-gray shadow valley
    shirt_deep     = np.array([0.388, 0.454, 0.638], dtype=np.float32)  # deep periwinkle-indigo drape crease

    skin_sun       = np.array([0.952, 0.858, 0.752], dtype=np.float32)  # warm sunlit peach brow/cheek highlight
    skin_lit       = np.array([0.922, 0.812, 0.718], dtype=np.float32)  # warm sunlit peach cheek plane
    skin_mid       = np.array([0.858, 0.728, 0.648], dtype=np.float32)  # warm peach gouache midtone
    skin_shd       = np.array([0.692, 0.588, 0.612], dtype=np.float32)  # crisp cool-warm jaw/neck shadow plane
    skin_cool      = np.array([0.585, 0.542, 0.642], dtype=np.float32)  # cool periwinkle-slate neck tuck shadow

    hair_deep      = np.array([0.105, 0.132, 0.218], dtype=np.float32)  # rich dark indigo-black hair core
    hair_mid       = np.array([0.185, 0.225, 0.342], dtype=np.float32)  # indigo-slate mid hair lock
    hair_sheen     = np.array([0.315, 0.372, 0.512], dtype=np.float32)  # sky-lit slate crown sheen
    hair_rim_gold  = np.array([0.885, 0.822, 0.648], dtype=np.float32)  # warm golden-cream sunlit rim highlight

    char_buf = sub_rgb.copy()

    # 2) Sculpted Painterly Cloth Folds & Dress/Shirt Drape (Round 13: deepened fold contrast matching 05-03b + meadow bounce!)
    if np.any(is_shirt):
        # Smooth sculpted tonal foundation (warm sunlit top ridge across torso & shoulder -> soft cool periwinkle underneath)
        fold_wave = (
            0.135 * np.sin(fx_l * 16.5 + fy_l * 6.8 - 0.6)
            + 0.078 * np.cos(fx_l * 27.5 - fy_l * 9.0 + 0.8)
        )
        # Round 8: Keep sunlit top ridge warm across shoulder (fy_l < 0.48) while keeping soft periwinkle shadow folds underneath
        top_ridge_boost = np.clip((0.50 - fy_l) / 0.36, 0.0, 1.0) * 0.14
        sv = lum_s * 0.44 + (1.0 - fy_l) * 0.40 + (0.72 - fx_l) * 0.08 + top_ridge_boost + fold_wave
        t_lo = np.clip((sv - 0.40) / 0.22, 0.0, 1.0)[..., None]
        t_mid = np.clip((sv - 0.60) / 0.18, 0.0, 1.0)[..., None]
        t_hi = np.clip((sv - 0.74) / 0.14, 0.0, 1.0)[..., None]
        shirt_buf = (
            shirt_shd * (1.0 - t_lo)
            + shirt_mid * (t_lo * (1.0 - t_mid))
            + shirt_lit * (t_mid * (1.0 - t_hi))
            + shirt_cream_hi * t_hi
        ).astype(np.float32)

        # Clean broad, simplified gouache cloth planes: warm cream-white sunlit body + broad cool periwinkle
        # shadow folds (zero thin dark cross-hatching lines so the dress reads cleanly in motion!)
        cloth_strokes = [
            # Broad underpainting sunlit cream-white linen planes along upper torso & shoulder ridge
            (0.02, 0.38, 0.72, 0.18,   8.0, 29.0, shirt_cream_hi, 0.90, "flat"),
            (0.06, 0.58, 0.70, 0.38,  10.0, 26.0, shirt_lit,      0.88, "flat"),
            (0.14, 0.86, 0.68, 0.66,   9.0, 25.0, shirt_shd,      0.84, "broad"),
            # Broad, simplified cool periwinkle shadow fold planes underneath (clean planar gouache, no scratchy lines!)
            (0.06, 0.66, 0.36, 0.44,   7.0, 15.0, shirt_mid,      0.74, "flat"),
            (0.14, 0.84, 0.48, 0.56,   9.0, 17.5, shirt_shd,      0.82, "flat"),
            (0.32, 0.90, 0.62, 0.62,   8.0, 16.5, shirt_shd,      0.80, "flat"),
            (0.46, 0.74, 0.70, 0.54,   7.0, 14.0, shirt_mid,      0.72, "flat"),
            # Broad warm sunlit cream-white ridges riding cleanly along top & shoulder
            (0.02, 0.44, 0.38, 0.22,   7.0, 16.5, shirt_cream_hi, 0.94, "flat"),
            (0.12, 0.64, 0.50, 0.36,   8.0, 16.5, shirt_cream_hi, 0.92, "flat"),
            (0.28, 0.74, 0.60, 0.46,   8.0, 15.0, shirt_lit,      0.90, "flat"),
            (0.38, 0.46, 0.72, 0.24,   7.0, 17.0, shirt_cream_hi, 0.95, "flat"),
            # Clean draped collar/shoulder fold framing the neck (warm sunlit top, cool tuck below)
            (0.54, 0.20, 0.73, 0.66, -12.0, 15.0, shirt_cream_hi, 0.94, "flat"),
            (0.60, 0.52, 0.75, 0.86, -10.0, 12.0, shirt_shd,      0.74, "flat"),
        ]
        for ci, (fx0, fy0, fx1, fy1, sag_f, hw_f, col_f, alp_f, bkind) in enumerate(cloth_strokes):
            if bkind == "broad":
                b_arr, v_arr = br_b, br_v
            elif bkind == "flat":
                b_arr, v_arr = flat_b, flat_v
            else:
                b_arr, v_arr = sw_b, sw_v
            bi = ci % len(b_arr)
            draw_curved_stroke(
                shirt_buf,
                fx0 * bw, fy0 * bh, fx1 * bw, fy1 * bh,
                sag_f * s, hw_f * s, b_arr[bi], col_f, None, alp_f,
                val_mod_tex=(v_arr[bi] if v_arr is not None else None), val_strength=0.045,
            )

        # Warm sunlit rim-light kiss along the upper-left exposed linen edge
        rim_shirt = is_shirt & (dist_in <= 6.0 * s) & (fy_l < 0.56)
        if np.any(rim_shirt):
            rk_s = np.clip((6.0 * s - dist_in[rim_shirt]) / (6.0 * s), 0.0, 1.0) ** 1.35 * 0.70
            shirt_buf[rim_shirt] = shirt_buf[rim_shirt] * (1.0 - rk_s[:, None]) + shirt_cream_hi[None, :] * rk_s[:, None]

        # Round 13: Warm sunlit olive-meadow bounce-light along the lower hem and grass-tucked folds
        g_bounce_warm = np.array([0.708, 0.768, 0.382], dtype=np.float32)   # warm sunlit olive-meadow bounce
        g_bounce_deep = np.array([0.525, 0.618, 0.295], dtype=np.float32)   # deeper grass-tucked fold bounce
        bounce_y = np.clip((fy_l - 0.52) / 0.44, 0.0, 1.0) ** 1.15
        bounce_edge = np.clip((13.0 * s - dist_in) / (13.0 * s), 0.0, 1.0) * np.clip((fy_l - 0.34) / 0.36, 0.0, 1.0)
        # Modulate bounce along lower fold pockets so sunlit grass light wraps organically into tucked creases
        bounce_fold = 0.78 + 0.22 * np.sin(fx_l * 16.5 + fy_l * 6.8 - 0.6)
        bounce_k = np.clip((bounce_y * 0.30 + bounce_edge * 0.26) * bounce_fold, 0.0, 0.44)
        t_bw = np.clip(1.0 - (fy_l - 0.68) / 0.32, 0.0, 1.0)[..., None]
        g_bounce_field = g_bounce_deep * (1.0 - t_bw) + g_bounce_warm * t_bw
        shirt_buf = shirt_buf * (1.0 - bounce_k[..., None]) + g_bounce_field * bounce_k[..., None]
        # Subtle painterly grass-tucked olive bounce strokes hugging the lower dress hem
        for bi_m, (mx0, my0, mx1, my1, mhw, malp) in enumerate([
            (0.06, 0.88, 0.32, 0.82, 10.0, 0.34),
            (0.28, 0.92, 0.56, 0.86, 11.0, 0.36),
            (0.48, 0.90, 0.72, 0.80,  9.5, 0.32),
        ]):
            draw_curved_stroke(
                shirt_buf,
                mx0 * bw, my0 * bh, mx1 * bw, my1 * bh,
                6.0 * s, mhw * s, br_b[(bi_m + 3) % len(br_b)], g_bounce_warm, g_bounce_deep, malp,
                val_mod_tex=(br_v[(bi_m + 3) % len(br_v)] if br_v is not None else None), val_strength=0.060,
                capillary_rim=0.0,
            )
        char_buf[is_shirt] = np.clip(shirt_buf[is_shirt], 0.04, 0.955)

    # 3) Soft Warm-to-Cool Painterly Skin / Head Shading & Sunlit Rim-Light
    if np.any(is_skin):
        sy_k, sx_k = np.where(is_skin)
        sk_x0, sk_x1 = float(sx_k.min()), float(sx_k.max())
        sk_y0, sk_y1 = float(sy_k.min()), float(sy_k.max())
        sk_w = max(sk_x1 - sk_x0, 8.0 * s)
        sk_h = max(sk_y1 - sk_y0, 8.0 * s)
        su = (xx_l - sk_x0) / sk_w
        sv_s = (yy_l - sk_y0) / sk_h

        # Warm upper-left sunlit cheek/brow -> soft rosy-slate lower jaw & hairline shadow
        sk_shade = np.clip(0.68 - 0.44 * su - 0.36 * sv_s + 0.14 * lum_s, 0.0, 1.0)
        t_sk1 = np.clip((sk_shade - 0.25) / 0.28, 0.0, 1.0)[..., None]
        t_sk2 = np.clip((sk_shade - 0.52) / 0.28, 0.0, 1.0)[..., None]
        # Round 6: Broad, confident gouache face & cheek planes (warm cream-peach sunlit cheek +
        # soft periwinkle-lavender shadow edge along chin/hairline, strictly locked to head/skin mask!)
        skin_cheek_sun = np.array([0.948, 0.866, 0.762], dtype=np.float32)  # warm cream-peach sunlit cheek plane
        skin_peach_mid = np.array([0.892, 0.788, 0.706], dtype=np.float32)  # warm peach gouache mid-plane
        skin_peri_edge = np.array([0.658, 0.668, 0.788], dtype=np.float32)  # soft periwinkle-lavender shadow edge (hue ~235 deg, 0 forbidden colors!)

        # Crisp 2-tier planar gouache foundation (replaces overly soft gradient with confident broad planes)
        t_pl_hi = np.clip((t_sk2 - 0.38) / 0.24, 0.0, 1.0)
        t_pl_lo = np.clip((t_sk1 - 0.28) / 0.28, 0.0, 1.0)
        skin_buf = (
            skin_shd * (1.0 - t_pl_lo)
            + skin_peach_mid * (t_pl_lo * (1.0 - t_pl_hi))
            + skin_cheek_sun * (t_pl_lo * t_pl_hi)
        ).astype(np.float32)

        # Layered broad flat-brush gouache planes on cheek, brow, and jaw/chin shadow edge
        skin_strokes = [
            (0.06, 0.22, 0.64, 0.14,  -5.5, 13.0, skin_cheek_sun, 0.90, "flat"),
            (0.12, 0.42, 0.70, 0.30,  -4.5, 14.0, skin_cheek_sun, 0.86, "flat"),
            (0.20, 0.60, 0.78, 0.50,  -3.5, 12.0, skin_peach_mid, 0.84, "flat"),
            (0.36, 0.78, 0.92, 0.66,   4.5, 10.5, skin_shd,       0.84, "flat"),
            (0.46, 0.88, 0.96, 0.76,   5.5,  8.5, skin_peri_edge, 0.66, "sweep"),
            (0.66, 0.16, 0.95, 0.78,   6.0,  8.0, skin_peri_edge, 0.58, "sweep"),
            (0.05, 0.32, 0.50, 0.16,  -5.0,  7.0, skin_sun,       0.90, "flat"),
        ]
        for si, (u0, v0, u1, v1, sag_k, hw_k, col_k, alp_k, bkind) in enumerate(skin_strokes):
            b_arr = flat_b if bkind == "flat" else sw_b
            v_arr = flat_v if bkind == "flat" else sw_v
            bi = (si + 2) % len(b_arr)
            draw_curved_stroke(
                skin_buf,
                sk_x0 + u0 * sk_w, sk_y0 + v0 * sk_h,
                sk_x0 + u1 * sk_w, sk_y0 + v1 * sk_h,
                sag_k * s, hw_k * s, b_arr[bi], col_k, None, alp_k,
                val_mod_tex=(v_arr[bi] if v_arr is not None else None), val_strength=0.055,
            )

        # Warm golden-cream sunlit rim highlight along upper-left brow/cheek silhouette
        rim_skin = is_skin & (dist_in <= 5.5 * s) & (sv_s < 0.62) & (su < 0.76)
        if np.any(rim_skin):
            rk_k = np.clip((5.5 * s - dist_in[rim_skin]) / (5.5 * s), 0.0, 1.0) ** 1.45 * 0.74
            skin_buf[rim_skin] = skin_buf[rim_skin] * (1.0 - rk_k[:, None]) + shirt_cream_hi[None, :] * rk_k[:, None]

        # Round 5 + Round 6: Soft periwinkle-lavender shadow edge along lower chin/jaw & curved bangs hairline
        chin_shd_m = is_skin & (dist_in <= 6.5 * s) & (sv_s > 0.62)
        if np.any(chin_shd_m):
            ck_k = np.clip((6.5 * s - dist_in[chin_shd_m]) / (6.5 * s), 0.0, 1.0) ** 1.4 * 0.44
            skin_buf[chin_shd_m] = skin_buf[chin_shd_m] * (1.0 - ck_k[:, None]) + skin_peri_edge[None, :] * ck_k[:, None]
        if signed_hair_dist is not None:
            bang_shd_m = is_skin & (signed_hair_dist > -13.5 * s)
            if np.any(bang_shd_m):
                bk = np.clip((signed_hair_dist[bang_shd_m] + 13.5 * s) / (13.5 * s), 0.0, 1.0) ** 1.5 * 0.48
                skin_buf[bang_shd_m] = skin_buf[bang_shd_m] * (1.0 - bk[:, None]) + skin_peri_edge[None, :] * bk[:, None]

        char_buf[is_skin] = np.clip(skin_buf[is_skin], 0.04, 0.955)

    # 4) Expressive Layered Hair Brushwork + Broad Gouache Crown Planes & Crisp Sunlit Rim Highlights
    hair_bounds = None
    if np.any(is_hair):
        hy_k, hx_k = np.where(is_hair)
        hr_x0, hr_x1 = float(hx_k.min()), float(hx_k.max())
        hr_y0, hr_y1 = float(hy_k.min()), float(hy_k.max())
        hr_w = max(hr_x1 - hr_x0, 6.0 * s)
        hr_h = max(hr_y1 - hr_y0, 8.0 * s)
        hair_bounds = (hr_x0, hr_y0, hr_w, hr_h)
        hu = (xx_l - hr_x0) / hr_w
        hv = (yy_l - hr_y0) / hr_h

        # Base indigo-slate directional volume gradient
        h_lit_k = np.clip(0.75 - 0.55 * hv - 0.30 * hu, 0.0, 1.0)[..., None]
        hair_buf = (hair_deep * (1.0 - h_lit_k) + hair_mid * h_lit_k).astype(np.float32)

        # Broad flat-brush indigo-slate gouache planes + layered curved hair-strand strokes
        rng_hr = np.random.default_rng(3050411)
        for hi in range(18):
            vh0 = float(rng_hr.uniform(0.00, 0.76))
            vh1 = min(1.04, vh0 + float(rng_hr.uniform(0.20, 0.44)))
            uh0 = float(rng_hr.uniform(-0.10, 0.64))
            uh1 = float(np.clip(uh0 + rng_hr.uniform(0.18, 0.54), 0.04, 1.08))
            tier = hi % 3
            col_h = hair_deep if tier == 0 else (hair_mid if tier == 1 else hair_sheen)
            alp_h = 0.90 if tier < 2 else 0.76
            hw_h = float(rng_hr.uniform(4.0, 8.2)) * s
            sag_h = float(rng_hr.uniform(4.5, 11.5)) * s
            use_flat = (hi % 3 == 0)
            b_arr_h = flat_b if use_flat else sw_b
            v_arr_h = flat_v if use_flat else sw_v
            bi = hi % len(b_arr_h)
            draw_curved_stroke(
                hair_buf,
                hr_x0 + uh0 * hr_w, hr_y0 + vh0 * hr_h,
                hr_x0 + uh1 * hr_w, hr_y0 + vh1 * hr_h,
                sag_h, hw_h, b_arr_h[bi], col_h, None, alp_h,
                val_mod_tex=(v_arr_h[bi] if v_arr_h is not None else None), val_strength=0.064,
            )

        # Crisp warm golden-cream sunlit hair-strand rim highlights along crown, temple & bangs (strictly locked!)
        for ri, (ru0, rv0, ru1, rv1, rhw, ralp) in enumerate([
            (0.00, 0.04, 0.64, 0.16, 4.4, 0.84),
            (0.02, 0.10, 0.50, 0.36, 3.4, 0.72),
            (0.14, 0.02, 0.78, 0.24, 3.0, 0.68),
            (0.06, 0.22, 0.36, 0.58, 2.6, 0.62),
        ]):
            bi = (ri + 4) % len(sw_b)
            draw_curved_stroke(
                hair_buf,
                hr_x0 + ru0 * hr_w, hr_y0 + rv0 * hr_h,
                hr_x0 + ru1 * hr_w, hr_y0 + rv1 * hr_h,
                5.0 * s, rhw * s, sw_b[bi], hair_rim_gold, hair_sheen, ralp,
                val_mod_tex=(sw_v[bi] if sw_v is not None else None), val_strength=0.055,
            )

        # Round 5: Soft feathered hair-to-skin transition across curved hairline (eliminates hard pixel seam!)
        if signed_hair_dist is not None:
            is_head_cur = is_hair | is_skin
            h_blend = np.clip((signed_hair_dist + 2.4 * s) / (4.8 * s), 0.0, 1.0).astype(np.float32)
            seam_m = is_head_cur & (h_blend > 0.0)
            char_buf[seam_m] = np.clip(
                char_buf[seam_m] * (1.0 - h_blend[seam_m, None]) + hair_buf[seam_m] * h_blend[seam_m, None],
                0.04, 0.955,
            )
        else:
            char_buf[is_hair] = np.clip(hair_buf[is_hair], 0.04, 0.95)

    # 5) Round 14: Cold-press-tooth-modulated sub-pixel dry-brush silhouette feathering
    #    Dissolves the 1-2px elliptical stair-stepping along the upper-left head/cheek/shoulder-to-meadow boundary
    #    while strictly preserving crisp interior brushwork and zero temporal boil/flicker!
    soft_sub = sub_m.astype(np.float32)
    for _ in range(2):
        p_sm = np.pad(soft_sub, 1, mode="edge")
        soft_sub = (
            p_sm[:-2, :-2] + p_sm[:-2, 1:-1] + p_sm[:-2, 2:]
            + p_sm[1:-1, :-2] + 2.0 * p_sm[1:-1, 1:-1] + p_sm[1:-1, 2:]
            + p_sm[2:, :-2] + p_sm[2:, 1:-1] + p_sm[2:, 2:]
        ) / 10.0

    # Pad char_buf by 2px outward into [sy0:sy1, sx0:sx1] via nearest-neighbor fill so antialiased outer
    # fringe inherits exact local skin/shirt/hair pigment (never dark/zero!)
    sh_h, sh_w = sub_m.shape
    char_pad = np.zeros((sh_h, sh_w, 3), dtype=np.float32)
    filled_pad = np.zeros((sh_h, sh_w), dtype=bool)
    oy_off, ox_off = by0 - sy0, bx0 - sx0
    char_pad[oy_off:oy_off + bh, ox_off:ox_off + bw] = char_buf
    filled_pad[oy_off:oy_off + bh, ox_off:ox_off + bw] = local_m
    for _ in range(3):
        cur_f = filled_pad.copy()
        cur_c = char_pad.copy()
        for dy_p, dx_p in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sr0, sr1 = max(0, -dy_p), sh_h - max(0, dy_p)
            sc0, sc1 = max(0, -dx_p), sh_w - max(0, dx_p)
            dr0, dr1 = max(0, dy_p), sh_h - max(0, -dy_p)
            dc0, dc1 = max(0, dx_p), sh_w - max(0, -dx_p)
            take = (~filled_pad[dr0:dr1, dc0:dc1]) & cur_f[sr0:sr1, sc0:sc1]
            if np.any(take):
                char_pad[dr0:dr1, dc0:dc1][take] = cur_c[sr0:sr1, sc0:sc1][take]
                filled_pad[dr0:dr1, dc0:dc1][take] = True

    dist_pad = np.zeros((sh_h, sh_w), dtype=np.float32)
    dist_pad[oy_off:oy_off + bh, ox_off:ox_off + bw] = dist_in
    yy_s, xx_s = np.mgrid[sy0:sy1, sx0:sx1].astype(np.float32)
    inv_s = 1.0 / max(s, 0.25)
    # Deterministic cold-press paper tooth (locked in screen space -> zero boil/flicker!)
    tooth_feath = (
        0.50 * np.sin(xx_s * (0.42 * inv_s) + yy_s * (0.31 * inv_s))
        + 0.32 * np.cos(xx_s * (0.79 * inv_s) - yy_s * (0.67 * inv_s) + 1.1)
        + 0.18 * np.sin(xx_s * (1.35 * inv_s) + yy_s * (1.18 * inv_s) - 0.6)
    ).astype(np.float32)
    edge_wobble = (
        0.55 * np.sin((xx_s - bx0) * (0.14 * inv_s) + (yy_s - by0) * (0.11 * inv_s))
        + 0.45 * np.cos((xx_s - bx0) * (0.23 * inv_s) - (yy_s - by0) * (0.19 * inv_s) + 0.7)
    ).astype(np.float32)
    dist_organic = np.maximum(0.0, dist_pad + (edge_wobble * 1.30 + tooth_feath * 0.85) * s)
    edge_soft = np.clip(dist_organic / max(4.2 * s, 1.0), 0.0, 1.0)
    a_core = np.clip(0.32 + 0.68 * (edge_soft ** 0.82), 0.0, 1.0)
    a_aa = np.clip((soft_sub ** 1.08) * (0.90 + 0.18 * tooth_feath), 0.0, 1.0)
    a_comp_pad = np.where(
        filled_pad,
        np.where(sub_m & (dist_pad >= 3.5 * s), 1.0, np.minimum(a_aa, a_core)),
        0.0,
    ).astype(np.float32)
    dst_pad = canvas[sy0:sy1, sx0:sx1]
    dst_pad[:] = dst_pad * (1.0 - a_comp_pad[..., None]) + char_pad * a_comp_pad[..., None]

    # 5b) Round 5 + Round 14: Cold-press-tooth-modulated dry-brush contour feathering along outer head & shoulder silhouette
    if head_geom is not None:
        hd_x0, hd_y0, hd_w, hd_h, _ = head_geom
        hd_cx = float(bx0) + hd_x0 + 0.50 * hd_w
        hd_cy = float(by0) + hd_y0 + 0.50 * hd_h
        # Soft sunlit skin/brow dry-brush rim dabs hugging the upper-left oval contour (dissolves any residual 1-2px step!)
        for ci_c, (ang_deg, span_deg, hw_c, col_c, alp_c) in enumerate([
            (-172.0, 22.0, 3.0, skin_sun,       0.52),
            (-154.0, 26.0, 3.4, skin_sun,       0.58),
            (-132.0, 28.0, 3.6, shirt_cream_hi, 0.56),
            (-108.0, 24.0, 3.4, skin_lit,       0.54),
            ( -88.0, 18.0, 3.0, skin_lit,       0.48),
            ( 158.0, 22.0, 3.0, skin_mid,       0.50),
            ( 126.0, 24.0, 3.2, skin_shd,       0.52),
        ]):
            a0 = math.radians(ang_deg)
            a1 = math.radians(ang_deg + span_deg)
            rx_c, ry_c = 0.50 * hd_w, 0.50 * hd_h
            cx0 = hd_cx + math.cos(a0) * rx_c
            cy0 = hd_cy + math.sin(a0) * ry_c
            cx1 = hd_cx + math.cos(a1) * rx_c
            cy1 = hd_cy + math.sin(a1) * ry_c
            bi_c = (ci_c + 2) % len(sw_b)
            draw_curved_stroke(
                canvas, cx0, cy0, cx1, cy1,
                -3.0 * s, hw_c * s, sw_b[bi_c], col_c, None, alp_c,
                val_mod_tex=(sw_v[bi_c] if sw_v is not None else None), val_strength=0.055,
                capillary_rim=0.0, canvas_tooth=0.30,
            )
    # Soft sunlit linen dry-brush rim dabs breaking up the upper shoulder/shirt geometric curve
    if np.any(is_shirt):
        for si_c, (fx0_c, fy0_c, fx1_c, fy1_c, hw_sc, col_sc, alp_sc) in enumerate([
            (0.04, 0.46, 0.22, 0.30, 4.2, shirt_cream_hi, 0.60),
            (0.20, 0.31, 0.42, 0.23, 4.4, shirt_lit,      0.58),
            (0.40, 0.23, 0.58, 0.26, 4.0, shirt_cream_hi, 0.56),
            (0.55, 0.26, 0.65, 0.32, 3.6, shirt_lit,      0.48),
        ]):
            bi_s = (si_c + 1) % len(br_b)
            draw_curved_stroke(
                canvas,
                float(bx0) + fx0_c * bw, float(by0) + fy0_c * bh,
                float(bx0) + fx1_c * bw, float(by0) + fy1_c * bh,
                -3.8 * s, hw_sc * s, br_b[bi_s], col_sc, None, alp_sc,
                val_mod_tex=(br_v[bi_s] if br_v is not None else None), val_strength=0.06,
                capillary_rim=0.0, canvas_tooth=0.28,
            )

    # 6) Round 6: Cleanly rooted overlapping tapered hair bangs/locks + responsive 8fps wind-flutter wisps
    #    Every single bang and wisp is anchored strictly INSIDE the dark hair cap so zero detached
    #    cheek marks or floating crown specks can ever occur!
    if hair_bounds is not None:
        hr_x0, hr_y0, hr_w, hr_h = hair_bounds
        if head_geom is not None:
            hd_x0, hd_y0, hd_w, hd_h, hr_x0_orig = head_geom
        else:
            hd_x0, hd_y0, hd_w, hd_h, hr_x0_orig = hr_x0, hr_y0, hr_w * 2.5, hr_h, hr_x0

        # Build eroded interior hair mask so every strand root sits unambiguously inside the hair mass
        hair_interior = is_hair.copy()
        er_r = max(1, int(round(2.5 * s)))
        for _ in range(er_r):
            nxt = hair_interior.copy()
            nxt[1:, :] &= hair_interior[:-1, :]
            nxt[:-1, :] &= hair_interior[1:, :]
            nxt[:, 1:] &= hair_interior[:, :-1]
            nxt[:, :-1] &= hair_interior[:, 1:]
            if np.any(nxt):
                hair_interior = nxt
            else:
                break
        if signed_hair_dist is not None:
            deep_hair = hair_interior & (signed_hair_dist >= 3.0 * s)
            if np.any(deep_hair):
                hair_interior = deep_hair

        hi_ys, hi_xs = np.where(hair_interior)
        if len(hi_xs) == 0:
            hi_ys, hi_xs = np.where(is_hair)

        def _snap_root_to_hair(lx: float, ly: float):
            """Snap a local-box (lx, ly) root coordinate to the nearest interior hair pixel."""
            ix = int(np.clip(round(lx), 0, bw - 1))
            iy = int(np.clip(round(ly), 0, bh - 1))
            if hair_interior[iy, ix]:
                return float(bx0) + lx, float(by0) + ly
            d2 = (hi_xs.astype(np.float32) - lx) ** 2 + (hi_ys.astype(np.float32) - ly) ** 2
            best = int(np.argmin(d2))
            return float(bx0) + float(hi_xs[best]), float(by0) + float(hi_ys[best])

        # 10 overlapping curved bangs & temple/cheek locks rooted deep inside the dark hair cap
        # and sweeping continuously across the curved hairline (roots locked, tips flutter at 8fps!)
        bang_specs = [
            # (u0_from_head, v0, u1_from_head, v1, sag, hw, col0, col1, alp, flutter_w)
            (0.80, 0.08, 0.50, 0.16, -4.5, 5.8, hair_deep,     hair_mid,      0.94, 0.65),
            (0.84, 0.13, 0.54, 0.25, -5.0, 6.0, hair_mid,      hair_sheen,    0.92, 0.72),
            (0.84, 0.20, 0.62, 0.34, -4.2, 5.4, hair_deep,     hair_mid,      0.92, 0.68),
            (0.87, 0.32, 0.72, 0.45, -3.2, 5.0, hair_mid,      hair_deep,     0.90, 0.50),
            (0.87, 0.48, 0.74, 0.60,  3.2, 5.0, hair_deep,     hair_mid,      0.90, 0.50),
            (0.84, 0.60, 0.62, 0.75,  4.5, 5.6, hair_mid,      hair_deep,     0.92, 0.60),
            (0.80, 0.70, 0.58, 0.86,  4.8, 5.4, hair_deep,     hair_sheen,    0.90, 0.68),
            # Sunlit golden-cream & slate crown highlight bangs rooted inside the upper hair cap
            (0.76, 0.08, 0.50, 0.15, -4.0, 3.4, hair_rim_gold, hair_sheen,    0.80, 0.75),
            (0.86, 0.12, 0.62, 0.23, -4.4, 3.0, hair_rim_gold, hair_mid,      0.74, 0.68),
            # Outer crown silhouette locks rooted inside hair cap, breaking up right-side oval edge cleanly
            (0.82, 0.14, 1.02, 0.27,  5.0, 5.2, hair_deep,     hair_rim_gold, 0.90, 0.85),
            (0.86, 0.26, 1.04, 0.48,  5.5, 5.4, hair_mid,      hair_sheen,    0.88, 0.90),
            (0.84, 0.46, 1.02, 0.74,  4.8, 5.0, hair_deep,     hair_mid,      0.88, 0.80),
        ]
        for fi_h, (u0_b, v0_b, u1_b, v1_b, sag_b, hw_b, c0_b, c1_b, alp_b, fl_w) in enumerate(bang_specs):
            ph_b = 0.72 * fi_h + 0.35
            fl_b = (8.0 * s * fl_w) * (0.72 * math.sin(t_8fps * 4.6 + ph_b) + 0.34 * math.sin(t_8fps * 7.8 + ph_b * 1.4 - 0.5))
            fx0_h, fy0_h = _snap_root_to_hair(hd_x0 + u0_b * hd_w, hd_y0 + v0_b * hd_h)
            fx1_h = float(bx0) + hd_x0 + u1_b * hd_w + fl_b * 0.88
            fy1_h = float(by0) + hd_y0 + v1_b * hd_h - abs(fl_b) * 0.30
            bi_f = (fi_h + 2) % len(sw_b)
            draw_curved_stroke(
                canvas, fx0_h, fy0_h, fx1_h, fy1_h,
                sag_b * s + 0.34 * fl_b, hw_b * s, sw_b[bi_f], c0_b, c1_b, alp_b,
                val_mod_tex=(sw_v[bi_f] if sw_v is not None else None), val_strength=0.048,
                capillary_rim=0.0, canvas_tooth=0.14,
            )

        # 10 responsive 8fps wind-flutter hair wisps rooted STRICTLY inside the crown/outer hair cap
        # sweeping outward into the sunlit breeze (zero detached cheek dots or floating grass specks!)
        wisp_specs = [
            # (u_head, v_head, ang_deg, len_px, hw_px, is_rim)
            (0.78, 0.10, -24.0, 29.0, 3.0, True),
            (0.84, 0.14, -14.0, 33.0, 3.2, False),
            (0.88, 0.20,  -4.0, 35.0, 2.9, True),
            (0.90, 0.28,   6.0, 33.0, 3.3, False),
            (0.91, 0.38,  14.0, 31.0, 3.1, False),
            (0.90, 0.48,  20.0, 30.0, 3.0, False),
            (0.88, 0.58,  24.0, 29.0, 3.1, False),
            (0.84, 0.68,  28.0, 27.0, 2.9, False),
            (0.80, 0.16, -32.0, 28.0, 2.7, True),
            (0.86, 0.32,  10.0, 33.0, 3.0, False),
        ]
        for wi, (uw, vw, ang_deg, len_w_px, hw_w_px, is_rim_wisp) in enumerate(wisp_specs):
            gx0, gy0 = _snap_root_to_hair(hd_x0 + uw * hd_w, hd_y0 + vw * hd_h)
            ang_w = math.radians(ang_deg)
            len_w = len_w_px * s
            ph_w = 0.85 * wi + 0.4
            flutter = (10.2 * s) * (0.72 * math.sin(t_8fps * 4.6 + ph_w) + 0.34 * math.sin(t_8fps * 7.8 + ph_w * 1.4 - 0.5))
            gx1 = gx0 + math.cos(ang_w) * len_w + flutter
            gy1 = gy0 + math.sin(ang_w) * len_w - abs(flutter) * 0.34
            c_w0 = hair_mid if is_rim_wisp else hair_deep
            c_w1 = hair_rim_gold if is_rim_wisp else hair_sheen
            bi = (wi + 1) % len(sw_b)
            draw_curved_stroke(
                canvas, gx0, gy0, gx1, gy1,
                (5.2 * s if wi % 2 == 0 else -4.4 * s) + 0.38 * flutter,
                hw_w_px * s,
                sw_b[bi], c_w0, c_w1, 0.88 if not is_rim_wisp else 0.80,
                val_mod_tex=(sw_v[bi] if sw_v is not None else None), val_strength=0.048,
                capillary_rim=0.0, canvas_tooth=0.14,
            )

        # Round 12: Delicate, cadence-locked windswept dark-indigo hair wisps at the crown & back edge
        # sweeping outward into the sunlit breeze (strictly pointing rightward/up-right away from face/cheek!)
        crown_back_wisps = [
            # (u_head, v_head, ang_deg, len_px, hw_px, sag_px)
            (0.76, 0.07, -38.0, 36.0, 1.9, -4.8),
            (0.82, 0.10, -28.0, 40.0, 2.1, -5.2),
            (0.88, 0.16, -18.0, 38.0, 1.8, -4.4),
            (0.92, 0.26,  -8.0, 36.0, 2.0, -3.6),
            (0.93, 0.40,   4.0, 34.0, 1.9,  3.8),
            (0.91, 0.54,  15.0, 33.0, 1.8,  4.2),
            (0.86, 0.68,  22.0, 30.0, 1.7,  4.0),
        ]
        for cwi, (cuw, cvw, cang_deg, clen_px, chw_px, csag_px) in enumerate(crown_back_wisps):
            cx0_w, cy0_w = _snap_root_to_hair(hd_x0 + cuw * hd_w, hd_y0 + cvw * hd_h)
            cang_r = math.radians(cang_deg)
            clen_s = clen_px * s
            cph = 0.92 * cwi + 1.15
            cfl = (8.8 * s) * (0.72 * math.sin(t_8fps * 4.6 + cph) + 0.34 * math.sin(t_8fps * 7.8 + cph * 1.4 - 0.5))
            cx1_w = cx0_w + math.cos(cang_r) * clen_s + max(-2.0 * s, cfl * 0.85)
            cy1_w = cy0_w + math.sin(cang_r) * clen_s - abs(cfl) * 0.28
            cbi = (cwi + 3) % len(sw_b)
            draw_curved_stroke(
                canvas, cx0_w, cy0_w, cx1_w, cy1_w,
                csag_px * s + 0.32 * cfl, chw_px * s,
                sw_b[cbi], hair_deep, hair_mid if (cwi % 2 == 0) else hair_sheen, 0.84,
                val_mod_tex=(sw_v[cbi] if sw_v is not None else None), val_strength=0.044,
                capillary_rim=0.0, canvas_tooth=0.12,
            )

    # 7) Subtle mid-tuck meadow grass blades curling over the lower dress/shirt hem for lush integration
    g_tuck_dk = (pal.GRASS_DARK * 0.78 + pal.MOON_BLUE * 0.14).astype(np.float32)
    g_tuck_lt = pal.GRASS_BRIGHT.astype(np.float32)
    rng_tk = np.random.default_rng(3050522)
    for ti in range(12):
        u_t = float(rng_tk.uniform(0.06, 0.76))
        gx0 = float(bx0) + u_t * bw
        gy0 = float(by0) + float(rng_tk.uniform(0.84, 1.04)) * bh
        lean_t = math.radians(20.0 + float(rng_tk.uniform(-16.0, 18.0)))
        len_t = float(rng_tk.uniform(34.0, 68.0)) * s
        ph_t = (gx0 / max(float(W), 1.0)) * 5.4 + 4.4 + 0.2 * ti
        sw_t = (4.2 * s) * (0.72 * math.sin(t_8fps * 4.6 + ph_t) + 0.34 * math.sin(t_8fps * 7.8 + ph_t * 1.4 - 0.6))
        gx1 = gx0 + math.sin(lean_t) * len_t + sw_t
        gy1 = gy0 - math.cos(lean_t) * len_t
        bi = ti % len(sw_b)
        draw_curved_stroke(
            canvas, gx0, gy0, gx1, gy1,
            len_t * 0.18 + 0.2 * sw_t, float(rng_tk.uniform(3.4, 5.6)) * s,
            sw_b[bi], g_tuck_dk, g_tuck_lt, 0.88,
            val_mod_tex=(sw_v[bi] if sw_v is not None else None), val_strength=0.065,
        )

    # 7b) Round 14: Delicate sunlit golden-olive backlit grass-tip blades gently overlapping the outer
    #     upper-left head, cheek & shoulder-to-meadow silhouette (strictly outside bangs/inner face!)
    g_tip_base = np.array([0.592, 0.678, 0.292], dtype=np.float32)   # sunlit olive meadow stem
    g_tip_gold = np.array([0.896, 0.882, 0.492], dtype=np.float32)   # backlit golden-olive sunlit tip
    rng_pt = np.random.default_rng(1405031)
    # Compute exact top silhouette y for each column across shoulder & upper-left head (fx in 0.05..0.77)
    perim_us = [
        # Upper shoulder-to-meadow perimeter
        0.07, 0.14, 0.22, 0.31, 0.40, 0.49, 0.57,
        # Upper-left head & brow-to-meadow perimeter (strictly clear of bangs at fx >= 0.80!)
        0.62, 0.65, 0.68, 0.71, 0.74, 0.76,
    ]
    for pi_g, u_p in enumerate(perim_us):
        col_i = int(np.clip(round(u_p * (bw - 1)), 0, bw - 1))
        col_mask = local_m[:, col_i]
        if not np.any(col_mask):
            continue
        top_ly = float(np.argmax(col_mask))
        # Root in the surrounding meadow above/outside the silhouette, arcing gently across the outer 3..9px rim
        is_head_zone = (u_p >= 0.60)
        root_out = float(rng_pt.uniform(11.0, 22.0)) * s
        over_in = float(rng_pt.uniform(2.5, 6.2) if is_head_zone else rng_pt.uniform(4.5, 10.5)) * s
        gx_p = float(bx0 + col_i)
        gy_edge = float(by0) + top_ly
        # Subtle multi-harmonic 8fps breeze synchronized with surrounding meadow grass
        ph_p = (gx_p / max(float(W), 1.0)) * 5.4 + 3.9 + 0.31 * pi_g
        sw_p = (3.4 * s) * (0.72 * math.sin(t_8fps * 4.6 + ph_p) + 0.34 * math.sin(t_8fps * 7.8 + ph_p * 1.4 - 0.5))
        tilt_x = float(rng_pt.uniform(-11.0, 9.0)) * s
        x0_p = gx_p - tilt_x * 0.65
        y0_p = gy_edge - root_out
        x1_p = gx_p + tilt_x * 0.55 + sw_p * 0.70
        y1_p = gy_edge + over_in
        hw_p = float(rng_pt.uniform(1.6, 2.7) if is_head_zone else rng_pt.uniform(2.0, 3.4)) * s
        alp_p = float(rng_pt.uniform(0.72, 0.86) if is_head_zone else rng_pt.uniform(0.78, 0.90))
        bi_p = (pi_g + 3) % len(sw_b)
        draw_curved_stroke(
            canvas, x0_p, y0_p, x1_p, y1_p,
            float(rng_pt.uniform(-3.2, 3.2)) * s + 0.18 * sw_p, hw_p,
            sw_b[bi_p], g_tip_base, g_tip_gold, alp_p,
            val_mod_tex=(sw_v[bi_p] if sw_v is not None else None), val_strength=0.055,
            capillary_rim=0.0, canvas_tooth=0.22,
        )


def _draw_hero_8fps_gouache_petal(canvas: np.ndarray, W: int, H: int, brushes: dict, step_8fps: int, draw_stamp,
                                  local_f: int = 6):
    """Draw the hero floating white petal using REAL hand-painted gouache brush (brushes["petal"])
    with Round 12 Cut 2 (05-02 -> 05-03a) sakuga eye-trace continuity on arrival frames (local_f = 0..5,
    on-2s locked arr_hold = 0, 1, 2) transitioning seamlessly into strict 8fps (on-3s) S-curve flutter!
    """
    s = float(H) / 720.0
    p_step = max(0, min(7, int(step_8fps)))
    # Round 12 Cut 2 eye-trace arrival frames (f24=132..137, on-2s locked: f24=132==133, 134==135, 136==137):
    # lands directly in the same upper-mid visual eye-trace neighborhood as 05-02's exiting cream-white petal!
    arrival_keyframes = [
        (0.550, 0.556, -26.0, 31.4, 13.4, 2),  # arr_hold 0 (f24=132..133, t+0..t+1): Cut 2 eye-trace handoff!
        (0.543, 0.550, -16.0, 32.0, 14.8, 2),  # arr_hold 1 (f24=134..135, t+2..t+3): ease-in settle above collarbone
        (0.552, 0.522,  -3.0, 32.6, 16.2, 4),  # arr_hold 2 (f24=136..137, t+4..t+5): catches meadow updraft into S-arc
    ]
    keyframes = [
        (0.548, 0.568, -28.0, 31.0, 13.0, 2),  # 0: quiet low hover just above Amy's collarbone
        (0.540, 0.547, -14.0, 32.0, 15.0, 2),  # 1: ease-in hesitation, tiny drift left & gentle un-tilt
        (0.563, 0.491,  +8.0, 33.0, 17.2, 4),  # 2: catches warm updraft -> smooth curved lift right!
        (0.598, 0.418, +26.0, 33.2, 15.4, 4),  # 3: peak buoyant arc rising through meadow air
        (0.616, 0.354, +11.0, 32.6, 13.5, 2),  # 4: graceful bank at top of S-arc crossing sunlit ridge
        (0.608, 0.301,  -9.0, 32.2, 15.8, 2),  # 5: enters clear summer blue sky, decelerating gently
        (0.595, 0.270, -19.0, 31.8, 16.8, 4),  # 6: weightless buoyant slow-down & delicate rock back
        (0.589, 0.256, -12.0, 31.4, 15.0, 4),  # 7: suspended breath right before Beat 14 hard cut
    ]
    if 0 <= int(local_f) < 6:
        arr_hold = int(local_f) // 2
        cx_f, cy_f, rot_d, rx, ry, b_id = arrival_keyframes[arr_hold]
    else:
        arr_hold = -1
        cx_f, cy_f, rot_d, rx, ry, b_id = keyframes[p_step]
    cx, cy = cx_f * float(W), cy_f * float(H)
    rx_s, ry_s = rx * s, ry * s
    ang = math.radians(rot_d)

    pet_tex = brushes["petal"][b_id % len(brushes["petal"])]
    pet_var = brushes.get("petal_var")
    v_tex = pet_var[b_id % len(pet_var)] if pet_var is not None else None

    col_shd = np.array([0.815, 0.830, 0.862], dtype=np.float32)
    col_lit = np.array([0.956, 0.942, 0.902], dtype=np.float32)
    draw_stamp(canvas, cx + 1.6 * s, cy + 2.2 * s, rx_s * 1.02, ry_s * 0.96, ang, pet_tex, col_shd, alpha_scale=0.68)
    draw_stamp(canvas, cx, cy, rx_s, ry_s, ang, pet_tex, col_lit, alpha_scale=0.97, val_tex=v_tex, val_strength=0.048)

    # Companion sunlit pollen glints trailing the hero petal across Cut 2 arrival (strictly above Amy's face!)
    if arr_hold >= 0:
        fp_b = brushes["flower_petal"]
        c_glint_hi = np.array([0.954, 0.922, 0.778], dtype=np.float32)
        c_glint_gd = np.array([0.934, 0.876, 0.562], dtype=np.float32)
        fade_a = 0.88 if arr_hold == 0 else (0.72 if arr_hold == 1 else 0.54)
        glint_offsets = [
            (+0.030, -0.024, 5.2, 3.6, -0.25, c_glint_hi),
            (-0.020, -0.032, 4.4, 3.2, -0.18, c_glint_gd),
            (+0.018, +0.022, 3.8, 2.8, -0.12, c_glint_hi),
        ]
        for gi, (du, dv, grx, gry, gang, gcol) in enumerate(glint_offsets):
            gx = (cx_f + du * (1.0 - 0.14 * arr_hold)) * float(W)
            gy = (cy_f + dv * (1.0 - 0.10 * arr_hold)) * float(H)
            draw_stamp(canvas, gx, gy, grx * s, gry * s, gang, fp_b[(gi + 2) % len(fp_b)], gcol, alpha_scale=fade_a)


def render_05_03a_canvas(W: int, H: int, base_rgb: np.ndarray, obj_id: np.ndarray, depth: np.ndarray,
                         sky: dict, brushes: dict, f24: int, draw_curved_stroke, draw_stamp) -> np.ndarray:
    """Render full native canvas (720p or working res) for 05-03a with Round 23:
      - Smooth on-2s (12fps) root-anchored cantilever-beam wind physics across ALL 3 depth tiers
        (horizon crest, mid-meadow around Amy, and foreground hero botanical blades)
      - Continuous lush meadow bed of broad arching & drooping tapered ribbon blades with mid-rib
        light/shadow split, sparse white wildflowers & wispy seed-heads (ZERO stiff vertical brooms!)
      - Clean sculpted blocky cumulus clouds & cerulean dry-brush sky + unobstructed Amy face/cheek
      - Strictly locked paper tooth & bit-exact held pairs (f24=132==133, 138==139, etc.).
    """
    s = float(H) / 720.0
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    char_mask = (obj_id == 9)
    amy_top = _compute_amy_top_profile(char_mask)

    # Round 23: Upgrade 05-03a grass wind updates to smooth on-2s (12fps) across the entire shot!
    # Every even/odd pair (132==133, 134==135, 136==137, 138==139, ...) is bit-exact (zero boiling!).
    local_f = max(0, int(f24) - 132)
    step_12fps = local_f // 2
    step_8fps = max(0, min(7, local_f // 3))
    t_wind = float(step_12fps * 2) / 24.0  # 0.000, 0.0833, 0.1667, 0.2500, ..., 0.9167s
    if step_12fps < 3:
        gust_settle = 1.00 if step_12fps == 0 else (0.56 if step_12fps == 1 else 0.22)
        cam_settle_dx = (-7.5 if step_12fps == 0 else (-3.4 if step_12fps == 1 else -1.0)) * s
        cam_settle_dy = (-2.2 if step_12fps == 0 else (-0.9 if step_12fps == 1 else -0.2)) * s
    else:
        gust_settle = 0.05 if step_12fps == 3 else 0.0
        cam_settle_dx = 0.0
        cam_settle_dy = 0.0
    cloud_dx = float(step_12fps) * 1.9 * s + cam_settle_dx * 0.45

    # Build strict face/cheek exclusion mask so Amy's sunlit face/cheek stays 100% unobstructed!
    yy_fc, xx_fc = np.mgrid[0:H, 0:W].astype(np.float32)
    face_excl_mask = (
        char_mask
        & (xx_fc >= 0.56 * float(W))
        & (xx_fc <= 0.725 * float(W))
        & (yy_fc >= 0.62 * float(H))
        & (yy_fc <= 0.91 * float(H))
    )

    # Layer 1: Unified dry-brush gouache sky + sculpted blocky cumulus clouds gliding gently rightward
    _paint_painterly_sky_and_clouds(canvas, W, H, sky, brushes, amy_top, cloud_dx, draw_curved_stroke)

    rib_strokes, horizon_blades, bg_items, fg_items = _build_painterly_meadow_data(W, H, amy_top)

    g_deep = _C_MOSS_DEEP
    g_dk   = _C_MOSS_MID
    g_mid  = _C_SAGE_LO * 0.45 + _C_SAGE_HI * 0.55
    g_lit  = _C_SUN_LO * 0.50 + _C_SUN_HI * 0.50
    fl_w   = pal.FLOWER_WHITE.astype(np.float32)
    fl_c   = pal.FLOWER_CORE.astype(np.float32)

    sw_b = brushes["sweep"]
    sw_v = brushes.get("sweep_val")
    br_b = brushes.get("broad_drag", sw_b)
    br_v = brushes.get("broad_drag_val", sw_v)
    fp_b = brushes["flower_petal"]
    fc_b = brushes["flower_core"]
    sky_hor = sky["horizon"].astype(np.float32)

    # Layer 2A: Sweeping hog-bristle hillside foundation strokes coupled to travelling wind wave
    for (_, xc, yc, ang, L, hw, sag, tone, d_f, b_idx, c_jit) in rib_strokes:
        u_r = xc / max(float(W), 1.0)
        ph_r = 4.20 * u_r + 2.40 * d_f - 5.40 * t_wind
        wave_r = 0.68 * math.sin(ph_r) + 0.32 * math.sin(0.62 * 4.20 * u_r + 0.85 * 2.40 * d_f - 3.35 * t_wind + 0.85)
        sw_r = (3.0 + 7.5 * d_f) * s * wave_r - (9.5 * d_f * s * gust_settle)
        ux, uy = math.cos(ang), math.sin(ang)
        x0 = xc - 0.5 * L * ux
        y0 = yc - 0.5 * L * uy
        x1 = xc + 0.5 * L * ux + sw_r
        y1 = yc + 0.5 * L * uy
        # Sunlit sheen lift as travelling wind wave bends grass blades toward the sun
        tone_w = float(np.clip(tone + 0.14 * wave_r, 0.03, 1.0))
        if tone_w < 0.36:
            kt = tone_w / 0.36
            col = g_deep * (1.0 - kt) + g_dk * kt
        elif tone_w < 0.72:
            kt = (tone_w - 0.36) / 0.36
            col = g_dk * (1.0 - kt) + g_mid * kt
        else:
            kt = (tone_w - 0.72) / 0.28
            col = g_mid * (1.0 - kt) + g_lit * kt
        dv_r = (tone_w - 0.50) * 0.12 + c_jit * 1.4
        col = pal.apply_painterly_temp_shift(col, dv_r, temp_strength=0.40, min_val=0.04, max_val=0.95)
        draw_curved_stroke(
            canvas, x0, y0, x1, y1, sag, hw, br_b[b_idx], col, None, 0.82,
            val_mod_tex=(br_v[b_idx] if br_v is not None else None), val_strength=0.072,
        )

    # Layer 2B-1 (Tier 1): Horizon-crest & upper-meadow cantilever grass silhouettes (organic undulating crest!)
    for (_, x0, y0, d_h, L_h, w_h, ang_h, droop_h, stiff_h, tone_h, seed_h) in horizon_blades:
        pose_h = tm.eval_05_03a_cantilever_blade_pose(
            x_root=x0, y_root=y0, depth=d_h, length=L_h,
            base_angle_rad=ang_h, rest_droop_rad=droop_h,
            t_sec=t_wind, n_segments=5, stiffness=stiff_h,
            gust_settle=gust_settle, width_base=w_h, blade_seed=seed_h,
            x_span=float(W), wind_amp=0.34,
        )
        sun_l = float(np.clip(0.35 + 0.45 * tone_h + 0.10 * pose_h["wind_load"], 0.15, 0.88))
        _draw_cantilever_ribbon_blade(
            canvas, pose_h,
            c_root=_C_MOSS_MID * 0.55 + _C_SAGE_LO * 0.45,
            c_under=_C_MOSS_MID,
            c_mid=_C_SAGE_LO * (1.0 - tone_h) + _C_SAGE_HI * tone_h,
            c_sun=_C_SUN_LO * 0.55 + _C_SUN_HI * 0.45,
            c_edge=_C_SUN_EDGE,
            alpha=0.90, blade_seed=seed_h,
            sun_boost=sun_l, edge_strength=0.22,
            haze_k=0.14, sky_hor=sky_hor,
        )

    # Layer 2B-2 (Tier 2): Mid-meadow nestling cantilever botanical blades, wispy seed-heads & wildflowers
    for it in bg_items:
        kind = it[1]
        if kind == 0:
            (_, _, x0, y0, ang, droop, L_b, w_b, root_sh, tone_v, d_frac, stiff_b, b_seed, _) = it
            pose_m = tm.eval_05_03a_cantilever_blade_pose(
                x_root=x0, y_root=y0, depth=d_frac, length=L_b,
                base_angle_rad=ang, rest_droop_rad=droop,
                t_sec=t_wind, n_segments=6, stiffness=stiff_b,
                gust_settle=gust_settle, width_base=w_b, blade_seed=b_seed,
                x_span=float(W), wind_amp=0.36,
            )
            c_rt = _C_SAGE_LO * (1.0 - root_sh) + (_C_MOSS_MID * 0.55 + _C_MOSS_DEEP * 0.45) * root_sh
            c_md = _C_SAGE_LO * (1.0 - tone_v) + _C_SAGE_HI * tone_v
            c_sn = _C_SUN_LO * (1.0 - 0.55 * tone_v) + _C_SUN_HI * (0.55 * tone_v)
            haze = max(0.0, 1.0 - d_frac / 0.24) * 0.14
            sun_l = float(np.clip(0.32 + 0.52 * tone_v + 0.10 * pose_m["wind_load"], 0.12, 0.92))
            _draw_cantilever_ribbon_blade(
                canvas, pose_m,
                c_root=c_rt, c_under=_C_MOSS_MID, c_mid=c_md, c_sun=c_sn, c_edge=_C_SUN_EDGE,
                alpha=0.90 + 0.06 * d_frac, blade_seed=b_seed,
                sun_boost=sun_l, edge_strength=0.28 * tone_v,
                haze_k=haze, sky_hor=sky_hor,
            )
        elif kind == 2:
            # Wispy grass seed-head on flexible cantilever stalk
            (_, _, x0, y0, ang, droop, L_b, w_b, root_sh, tone_v, d_frac, stiff_b, b_seed, _) = it
            pose_sh = tm.eval_05_03a_cantilever_blade_pose(
                x_root=x0, y_root=y0, depth=d_frac, length=L_b,
                base_angle_rad=ang, rest_droop_rad=droop,
                t_sec=t_wind, n_segments=7, stiffness=stiff_b,
                gust_settle=gust_settle, width_base=w_b, blade_seed=b_seed,
                x_span=float(W), wind_amp=0.40,
            )
            _draw_cantilever_ribbon_blade(
                canvas, pose_sh,
                c_root=_C_MOSS_MID, c_under=_C_MOSS_MID, c_mid=_C_SAGE_HI, c_sun=_C_SUN_LO, c_edge=_C_SUN_EDGE,
                alpha=0.88, blade_seed=b_seed, sun_boost=0.58, edge_strength=0.25,
                haze_k=max(0.0, 1.0 - d_frac / 0.25) * 0.10, sky_hor=sky_hor,
            )
            _draw_wispy_seed_head(canvas, pose_sh, s, draw_stamp, fp_b, blade_seed=b_seed)
        else:
            # Tiny crisp white 4-5 petal wildflower swaying at the tip of a cantilever stalk
            (_, _, fx, fy, frad, fang, fbi, fd_u, fseed) = it
            stalk_l = (20.0 + 34.0 * fd_u) * s
            pose_f = tm.eval_05_03a_cantilever_blade_pose(
                x_root=fx, y_root=fy + stalk_l, depth=fd_u, length=stalk_l,
                base_angle_rad=-0.5 * math.pi + 0.16, rest_droop_rad=0.14,
                t_sec=t_wind, n_segments=4, stiffness=0.92,
                gust_settle=gust_settle, width_base=2.0 * s, blade_seed=fseed,
                x_span=float(W), wind_amp=0.34,
            )
            tip_fx = float(pose_f["points"][-1, 0])
            tip_fy = float(pose_f["points"][-1, 1])
            f_col = (fl_w * (1.0 - 0.08 * (1.0 - fd_u)) + sky_hor * (0.08 * (1.0 - fd_u))).astype(np.float32)
            draw_stamp(canvas, tip_fx, tip_fy, frad, frad * 0.88, fang, fp_b[fbi], f_col, alpha_scale=0.94)
            draw_stamp(canvas, tip_fx, tip_fy, frad * 0.34, frad * 0.32, fang, fc_b[fbi], fl_c, alpha_scale=0.95)

    # Layer 2C: Subtle warm golden-sunlit meadow ridge rim along the distant grass crest behind Amy
    ry_rm = _ridge_y(np.arange(W, dtype=np.float32), W, H)[None, :]
    crest_band = np.exp(-(((yy_fc - (ry_rm + 4.0 * s)) / max(11.5 * s, 1.0)) ** 2)).astype(np.float32)
    crest_sun = (0.65 + 0.35 * np.exp(-(((xx_fc / float(W) - 0.62) / 0.36) ** 2))).astype(np.float32)
    c_ridge_rim = np.array([0.892, 0.862, 0.518], dtype=np.float32)
    rim_w = (crest_band * crest_sun * 0.16)[..., None]
    canvas[:] = canvas * (1.0 - rim_w) + c_ridge_rim[None, None, :] * rim_w

    # Layer 3: Sculpted painterly Amy character nestled inside the shadowed painterly hollow
    _paint_amy_placeholder(canvas, base_rgb, char_mask, sky, brushes, draw_curved_stroke, t_8fps=t_wind)

    # Layer 4 (Tier 3): Foreground hero botanical cantilever ribbon blades
    #   Broad, gracefully arching & drooping tapered ribbons with mid-rib light/shadow split
    #   (#D8CF68-#C4BC52 sunlit upper face, #8E9E46-#6E8236 sage midtone, #364E24-#25381A deep moss underside,
    #   #EBE596 pale sunlit edge catch) — ZERO stiff vertical brooms, Amy's face/cheek 100% unobstructed!
    for (depth_fg, x0, y0, ang, droop, L_f, w_f, stiff_f, tone_f, f_seed) in fg_items:
        pose_fg = tm.eval_05_03a_cantilever_blade_pose(
            x_root=x0, y_root=y0, depth=depth_fg, length=L_f,
            base_angle_rad=ang, rest_droop_rad=droop,
            t_sec=t_wind, n_segments=9, stiffness=stiff_f,
            gust_settle=gust_settle, width_base=w_f, blade_seed=f_seed,
            x_span=float(W), wind_amp=0.38,
        )
        c_rt = _C_MOSS_DEEP if depth_fg < 0.86 else (_C_MOSS_DEEP * 0.55 + _C_MOSS_MID * 0.45)
        c_md = _C_SAGE_LO * (1.0 - tone_f) + _C_SAGE_HI * tone_f
        c_sn = _C_SUN_LO * (1.0 - 0.60 * tone_f) + _C_SUN_HI * (0.60 * tone_f)
        sun_l = float(np.clip(0.42 + 0.52 * tone_f + 0.14 * pose_fg["wind_load"], 0.22, 0.96))
        _draw_cantilever_ribbon_blade(
            canvas, pose_fg,
            c_root=c_rt, c_under=_C_MOSS_DEEP * 0.45 + _C_MOSS_MID * 0.55, c_mid=c_md, c_sun=c_sn, c_edge=_C_SUN_EDGE,
            alpha=0.97, blade_seed=f_seed,
            sun_boost=sun_l, edge_strength=0.58 * tone_f,
            face_excl_mask=face_excl_mask,
        )

    # Layer 4b: Sparse tiny crisp white wildflowers peeking through foreground blades (swaying on cantilever stalks)
    fg_flowers = [
        (0.07, 0.74, 4.6), (0.14, 0.84, 5.0), (0.23, 0.88, 4.8), (0.34, 0.92, 4.5),
        (0.49, 0.93, 4.8), (0.78, 0.88, 5.0), (0.85, 0.78, 4.8), (0.92, 0.86, 5.2),
    ]
    for ffi, (fu_x, fu_y, fr_px) in enumerate(fg_flowers):
        ffx = fu_x * float(W)
        ffy = fu_y * float(H)
        stalk_fg = 38.0 * s
        pose_ff = tm.eval_05_03a_cantilever_blade_pose(
            x_root=ffx, y_root=ffy + stalk_fg, depth=0.90, length=stalk_fg,
            base_angle_rad=-0.5 * math.pi + 0.18, rest_droop_rad=0.18,
            t_sec=t_wind, n_segments=4, stiffness=0.86,
            gust_settle=gust_settle, width_base=2.2 * s, blade_seed=float(ffi) * 2.1,
            x_span=float(W), wind_amp=0.38,
        )
        tfx = float(pose_ff["points"][-1, 0])
        tfy = float(pose_ff["points"][-1, 1])
        draw_stamp(canvas, tfx, tfy, fr_px * s, fr_px * 0.86 * s, 0.7 * ffi, fp_b[ffi % len(fp_b)], fl_w, alpha_scale=0.95)
        draw_stamp(canvas, tfx, tfy, fr_px * 0.34 * s, fr_px * 0.32 * s, 0.7 * ffi, fc_b[ffi % len(fc_b)], fl_c, alpha_scale=0.96)

    # Layer 4c: Sunlit pollen/petal flecks drifting laterally across upper meadow (100% clear of Amy's face!)
    pollen_specs = [
        (0.16, 0.30, 4.2, 0.4), (0.26, 0.46, 3.8, 1.1), (0.35, 0.22, 3.6, 2.0),
        (0.66, 0.26, 4.0, 2.7), (0.76, 0.44, 4.4, 3.5), (0.86, 0.32, 3.8, 4.1),
        (0.89, 0.58, 3.4, 4.9), (0.18, 0.68, 3.2, 5.4), (0.72, 0.70, 3.1, 0.8),
        (0.92, 0.42, 3.0, 1.7),
    ]
    c_pollen_hi = np.array([0.948, 0.916, 0.765], dtype=np.float32)
    c_pollen_warm = np.array([0.928, 0.868, 0.545], dtype=np.float32)
    face_x0, face_x1 = 0.52 * float(W), 0.76 * float(W)
    face_y0, face_y1 = 0.58 * float(H), 0.92 * float(H)
    for pmi, (pu_x, pu_y, pr_px, pph) in enumerate(pollen_specs):
        drift_x = (-58.0 * gust_settle + 7.5 * math.sin(t_wind * 3.8 + pph) + 12.0 * t_wind) * s
        drift_y = (-9.5 * gust_settle + 4.5 * math.cos(t_wind * 3.1 + pph * 1.3)) * s
        pmx = pu_x * float(W) + drift_x
        pmy = pu_y * float(H) + drift_y
        if pmx < 6.0 * s or pmx > float(W) - 6.0 * s or pmy < 6.0 * s or pmy > float(H) - 6.0 * s:
            continue
        if (face_x0 <= pmx <= face_x1) and (face_y0 <= pmy <= face_y1):
            continue
        ix_p = int(np.clip(round(pmx), 0, W - 1))
        iy_p = int(np.clip(round(pmy), 0, H - 1))
        if char_mask[iy_p, ix_p]:
            continue
        rx_m = pr_px * (1.0 + 1.65 * gust_settle) * s
        ry_m = pr_px * (0.85 - 0.15 * gust_settle) * s
        c_mote = c_pollen_hi if (pmi % 2 == 0) else c_pollen_warm
        alp_m = float(np.clip(0.60 + 0.30 * gust_settle, 0.50, 0.90))
        draw_stamp(canvas, pmx, pmy, rx_m, ry_m, -0.16 * gust_settle, fp_b[pmi % len(fp_b)], c_mote, alpha_scale=alp_m)

    # Layer 5: Hero hand-painted gouache white petal — Cut 2 eye-trace handoff -> non-linear aerodynamic flutter!
    _draw_hero_8fps_gouache_petal(canvas, W, H, brushes, step_8fps, draw_stamp, local_f=local_f)

    # Layer 6: Subtle edge-safe camera settle-in on first 6 arrival frames (f24=132..137 on-2s)
    dx_px = int(round(cam_settle_dx))
    dy_px = int(round(cam_settle_dy))
    if dx_px != 0 or dy_px != 0:
        pad_x = abs(dx_px)
        pad_y = abs(dy_px)
        padded = np.pad(canvas, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
        y0_s = pad_y - dy_px
        x0_s = pad_x - dx_px
        canvas = padded[y0_s:y0_s + H, x0_s:x0_s + W].copy()

    return canvas
