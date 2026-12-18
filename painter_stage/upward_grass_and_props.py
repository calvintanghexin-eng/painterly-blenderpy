"""Dedicated procedural artistic layers for chorus1_revision_01_004.md:
  1. draw_upward_framing_grass (Item 16.2):
     Dense, 3-layer backlit upward-looking grass silhouette framing F2, F5a, and F5d:
       - Roots strictly OFF-SCREEN (all 4 borders, heaviest bottom/left/right + top corners)
       - 3 distinct depth layers (>2x width jump each; near layer up to 1/6 W wide solid clusters!)
       - Converges naturally toward zenith with an irregular, off-center organic sky opening (~46% grass coverage)
       - Backlit rim highlight (brighter pigment edge, NEVER glow/halo)
       - F2 rotates rigidly with camera roll + participates in unified rotational camera smear
       - F5a/F5d shift colors smoothly across Skies 1 -> 2 -> 3 -> 4 -> 5!
  2. draw_f3b_hat_and_skirt (Item 15.1):
     Hand-painted Elma partial white linen skirt hem & woven straw hat with fluttering ribbon
     strictly on 05-03b (f=77..88, ZERO pixels in F4!).
     Circular hat crown sits at EXACT screen match to West hollow head-end on F4 Frame 1 (f=89)!
"""
import math
import numpy as np
import palette as pal


def _draw_tapered_blade(canvas, x0, y0, x1, y1, sag_px, hw_root, hw_tip, brush_tex, col_body,
                        col_rim=None, alpha=1.0, val_tex=None, val_strength=0.04,
                        sample_bilinear_fn=None, dry_tip=False):
    """Round S4f: Crisp 100% OPAQUE hand-painted gouache meadow grass stem & bristle blade!
      - Strictly 100% solid opaque gouache interior (ZERO fuzzy alpha fade, ZERO cellophane overlap!)
      - Crisp ~1.1px AA edge + natural organic gouache wobble + bold backlit sunlit/moonlit rim!
      - True tapered point at tip (ZERO blunt square fence planks, ZERO Gaussian blurry tips!)
    """
    H, W, _ = canvas.shape
    dx = x1 - x0
    dy = y1 - y0
    L = math.hypot(dx, dy)
    if L < 5.0 or hw_root < 0.7:
        return
    tx, ty = dx / L, dy / L
    nx, ny = -ty, tx
    mx = 0.5 * (x0 + x1) + sag_px * nx
    my = 0.5 * (y0 + y1) + sag_px * ny
    pad = max(hw_root, hw_tip) + abs(sag_px) * 0.28 + 3.0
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

    # Graceful natural meadow-grass stem taper down to crisp fine tip (ZERO blunt cutoffs!)
    u_c = np.clip(u, 0.0, 1.0)
    hw_u = hw_root * np.power(np.maximum(1.0 - u_c, 0.0), 0.82) + hw_tip * np.power(u_c, 0.82)
    if abs(sag_px) > 0.5:
        y_c = (4.0 * sag_px) * u * (1.0 - u) + (0.22 * sag_px) * (u * u * (1.0 - 0.5 * u))
        slope = (4.0 * sag_px * inv_L) * (1.0 - 2.0 * u) + (0.22 * sag_px * inv_L) * (2.0 * u - 1.5 * u * u)
        v = (d - y_c) / (np.maximum(hw_u, 0.55) * np.sqrt(1.0 + slope * slope))
    else:
        v = d / np.maximum(hw_u, 0.55)

    mask = (u >= 0.0) & (u <= 1.0) & (v >= -1.08) & (v <= 1.08)
    if not mask.any():
        return

    u_m = u[mask]
    v_m = v[mask]

    # Subtle hand-drawn gouache edge undulation + pixel-crisp 1.05px AA (ZERO blurry airbrush tips!)
    wob = 0.036 * np.sin(u_m * 14.0 + (x0 + y0) * 0.07) + 0.022 * np.cos(u_m * 29.0 + y1 * 0.05)
    dist_in = (1.0 + wob) - np.abs(v_m)
    tip_px = (1.0 - u_m) * L
    tip_in = np.clip(tip_px / 1.2, 0.0, 1.0)
    edge_px = np.maximum(hw_u[mask], 0.62)
    a = np.clip((dist_in * edge_px) / 1.05, 0.0, 1.0) * tip_in * alpha

    keep = a > 0.03
    if not np.any(keep):
        return
    a = a[keep]
    u_m = u_m[keep]
    v_m = v_m[keep]
    mask_idx = np.where(mask)
    my_k = mask_idx[0][keep]
    mx_k = mask_idx[1][keep]

    col = np.broadcast_to(col_body[None, :], (len(u_m), 3)).copy()
    # Track 1: Query active tactile paint physics (falls back to exact legacy scalar when disabled!)
    try:
        import stroke_engine as _se
        _pcfg = _se.get_active_paint_physics()
    except Exception:
        _pcfg = {"enabled": False, "canvas_tooth": 0.0, "temp_shift": 0.0, "paper_state": 0}

    vm_tot = None
    if val_tex is not None and val_strength > 1e-4 and sample_bilinear_fn is not None:
        vf = np.clip(0.5 * v_m + 0.5, 0.0, 1.0)
        v_raw = sample_bilinear_fn(val_tex, u_m, vf)
        vm_tot = v_raw * float(val_strength) + 0.025 * u_m

    if _pcfg.get("enabled", False):
        ct = float(_pcfg.get("canvas_tooth", 0.0))
        ts = float(_pcfg.get("temp_shift", 0.0))
        if ct > 1e-4:
            paper = _se.get_cold_press_tooth(H, W, state=int(_pcfg.get("paper_state", 0)))
            p_k = paper[by0:by1, bx0:bx1][my_k, mx_k]
            gran = p_k * (0.030 * ct)
            vm_tot = gran if vm_tot is None else (vm_tot + gran)
        # Sunlit grass-tip warm translucency on thin upper third of daytime foliage blades (zero cyan/pink!)
        is_day_green = float(col_body[1]) > float(col_body[2]) + 0.04
        if is_day_green:
            tip_glow = np.clip((u_m - 0.62) / 0.38, 0.0, 1.0) ** 1.35
            vm_tot = (tip_glow * 0.14) if vm_tot is None else (vm_tot + tip_glow * 0.14)
        if vm_tot is not None:
            col = pal.apply_painterly_temp_shift(col, vm_tot, temp_strength=ts, min_val=0.038, max_val=0.94)
    elif vm_tot is not None:
        col = np.clip(col * (1.0 + vm_tot[:, None]), 0.038, 0.94)

    if col_rim is not None:
        # Bold crisp backlit sunlit / moonlit edge highlight along stem side (exact static_04 & static_05 volume!)
        rim_w = np.clip((v_m - 0.52) / 0.24, 0.0, 1.0) * np.clip((0.92 - u_m) / 0.14, 0.0, 1.0)
        col = col * (1.0 - 0.80 * rim_w[:, None]) + col_rim[None, :] * (0.80 * rim_w[:, None])

    patch = canvas[by0:by1, bx0:bx1]
    dst = patch[my_k, mx_k]
    patch[my_k, mx_k] = dst + (col - dst) * a[:, None]


def _draw_pointed_gouache_blade(
    canvas,
    x0,
    y0,
    x1,
    y1,
    sag_px,
    hw_root,
    col_body,
    col_upper=None,
    col_rim=None,
    alpha=0.98,
    droop_px=0.0,
    rim_strength=0.62,
    tooth_buf=None,
    col_tip_accent=None,
    tip_accent_strength=0.0,
    rim_side=1.0,
    aa_feather_px=1.16,
    s_curve_px=0.0,
):
    """Round 31 + Round 49: Seamless single-curve outline-free flat-brush gouache grass blade tapering smoothly
    to a crisp botanical point over the upper 35% of the blade (`hw(u) -> 0` at `u = 1.0`).
    Eliminates blunt chopped-off ribbon ends, polygon segment-joint steps, and center stripes.
    Round 49 adds optional `s_curve_px` (gentle botanical S-curvature) and `aa_feather_px` (cubic smoothstepped
    subpixel edge anti-aliasing with soft outer rim taper for 200% macro smoothness).
    """
    H, W, _ = canvas.shape
    dx = x1 - x0
    dy = y1 - y0
    L = math.hypot(dx, dy)
    if L < 5.0 or hw_root < 0.8:
        return
    tx, ty = dx / L, dy / L
    nx, ny = -ty, tx
    mx = 0.5 * (x0 + x1) + sag_px * nx
    my = 0.5 * (y0 + y1) + sag_px * ny
    tip_x = x1 + droop_px * nx
    tip_y = y1 + droop_px * ny
    aa_w = max(1.0, float(aa_feather_px))
    pad = hw_root + abs(sag_px) * 0.34 + abs(droop_px) * 0.30 + abs(float(s_curve_px)) * 1.15 + aa_w + 4.0
    bx0 = max(0, int(math.floor(min(x0, x1, mx, tip_x) - pad)))
    bx1 = min(W, int(math.ceil(max(x0, x1, mx, tip_x) + pad)))
    by0 = max(0, int(math.floor(min(y0, y1, my, tip_y) - pad)))
    by1 = min(H, int(math.ceil(max(y0, y1, my, tip_y) + pad)))
    if bx1 <= bx0 or by1 <= by0:
        return

    xs = np.arange(bx0, bx1, dtype=np.float32) + (0.5 - x0)
    ys = np.arange(by0, by1, dtype=np.float32) + (0.5 - y0)
    inv_L = 1.0 / L
    u = xs[None, :] * (tx * inv_L) + ys[:, None] * (ty * inv_L)
    d = xs[None, :] * nx + ys[:, None] * ny

    u_c = np.clip(u, 0.0, 1.0)
    # Smooth botanical width profile: gentle taper from root to u=0.65 (56% width), then smooth
    # continuous taper all the way to 0.0 over the upper 35% of the blade (u in [0.65, 1.0]).
    s_base = np.clip(u_c / 0.65, 0.0, 1.0)
    s_tip = np.clip((u_c - 0.65) / 0.35, 0.0, 1.0)
    hw_u = np.where(
        u_c <= 0.65,
        hw_root * (1.0 - 0.44 * np.power(s_base, 0.92)),
        hw_root * 0.56 * np.power(np.maximum(1.0 - s_tip, 0.0), 1.32),
    ).astype(np.float32)

    # Single continuous analytical curve (parabolic arch + smooth botanical tip recurve + optional gentle S-curve!)
    if abs(sag_px) > 0.25 or abs(droop_px) > 0.25 or abs(float(s_curve_px)) > 0.25:
        y_c = (4.0 * sag_px) * u_c * (1.0 - u_c) + droop_px * np.power(u_c, 2.2)
        dy_du = (4.0 * sag_px) * (1.0 - 2.0 * u_c) + (2.2 * droop_px) * np.power(u_c, 1.2)
        if abs(float(s_curve_px)) > 0.25:
            sc_f = float(s_curve_px)
            # Gentle botanical S-wave along blade length (zero at root, graceful organic flex along mid/upper blade)
            s_arg = math.pi * 1.45 * u_c
            y_c = y_c + sc_f * np.sin(s_arg) * u_c
            dy_du = dy_du + sc_f * (np.sin(s_arg) + (math.pi * 1.45) * u_c * np.cos(s_arg))
        slope = dy_du * inv_L
        perp_px = (d - y_c) / np.sqrt(1.0 + slope * slope)
    else:
        perp_px = d

    # Pixel-space signed distance for smooth anti-aliased pointed tips at 200% macro
    wob = (
        0.030 * np.sin(u_c * 13.0 + (x0 + y0) * 0.06)
        + 0.018 * np.cos(u_c * 24.0 + y1 * 0.05)
    ) * (1.0 - 0.78 * s_tip)
    signed_in_px = hw_u * (1.0 + wob) - np.abs(perp_px)

    aa_half = 0.52 * aa_w
    mask = (u >= 0.0) & (u <= 1.0) & (signed_in_px > -(aa_half + 0.12))
    if not mask.any():
        return

    u_m = u_c[mask]
    perp_m = perp_px[mask]
    hw_m = hw_u[mask]
    sin_m = signed_in_px[mask]

    # Smooth subpixel AA ramp right down to the fine botanical point (cubic smoothstep when aa_w > 1.25!)
    tip_end = np.clip((1.0 - u_m) * L / max(1.15, aa_w * 0.85), 0.0, 1.0)
    a_lin = np.clip((sin_m + aa_half) / aa_w, 0.0, 1.0)
    if aa_w > 1.25:
        a_edge = a_lin * a_lin * (3.0 - 2.0 * a_lin)
    else:
        a_edge = a_lin
    a = a_edge * tip_end * float(alpha)
    keep = a > 0.020
    if not np.any(keep):
        return

    a = a[keep]
    u_m = u_m[keep]
    perp_m = perp_m[keep]
    hw_m = hw_m[keep]
    sin_m = sin_m[keep]
    mask_idx = np.where(mask)
    my_k = mask_idx[0][keep]
    mx_k = mask_idx[1][keep]

    col = np.broadcast_to(col_body[None, :], (len(u_m), 3)).copy()
    if col_upper is not None:
        t_up = np.power(np.clip((u_m - 0.22) / 0.74, 0.0, 1.0), 1.12)[:, None]
        col = col * (1.0 - t_up) + col_upper[None, :] * t_up

    if tooth_buf is not None:
        t_k = tooth_buf[by0:by1, bx0:bx1][my_k, mx_k]
        col = np.clip(col * (1.0 + 0.032 * (t_k - 0.5))[:, None], 0.036, 0.945)

    if col_rim is not None and rim_strength > 1e-4:
        # Round 54: Strictly single-side directional sunward/moonlit catchlight (upper/sun-facing edge only,
        # softly tapered toward root & tip, zero centerline bleed or bright double-edge vector outlines!)
        rim_sgn = 1.0 if float(rim_side) >= 0.0 else -1.0
        u_fade = (
            np.clip((0.94 - u_m) / 0.18, 0.0, 1.0)
            * np.clip((u_m - 0.10) / 0.18, 0.0, 1.0)
        )
        u_fade = u_fade * u_fade * (3.0 - 2.0 * u_fade)
        if aa_w > 1.25:
            # Pixel-space cubic-smoothstepped AA strictly on the sun-facing half (perp_m * rim_sgn > 0)
            signed_p = perp_m * rim_sgn
            inner_band_px = np.maximum(0.44 * hw_m, 1.12 * aa_w)
            rim_in_lin = np.clip(
                (signed_p - (hw_m - inner_band_px) + 0.36 * aa_w) / np.maximum(inner_band_px, 1.0),
                0.0, 1.0,
            )
            rim_in = rim_in_lin * rim_in_lin * (3.0 - 2.0 * rim_in_lin)
            # Smoothly suppress any rim leakage across the blade centerline onto the shaded edge
            side_gate_lin = np.clip((signed_p + 0.06 * hw_m) / np.maximum(0.42 * hw_m, 1.10 * aa_w), 0.0, 1.0)
            side_gate = side_gate_lin * side_gate_lin * (3.0 - 2.0 * side_gate_lin)
            rim_out_lin = np.clip((sin_m + 0.48 * aa_w) / (0.86 * aa_w), 0.0, 1.0)
            rim_out = rim_out_lin * rim_out_lin * (3.0 - 2.0 * rim_out_lin)
            tip_thin_soft = np.clip((hw_m - 0.80) / 1.60, 0.38, 1.0)
            rim_w = rim_in * side_gate * (0.36 + 0.64 * rim_out) * tip_thin_soft * u_fade
        else:
            v_norm = (perp_m * rim_sgn) / np.maximum(hw_m, 0.65)
            rim_w = np.clip((v_norm - 0.48) / 0.36, 0.0, 1.0) * u_fade
        rw = float(np.clip(rim_strength, 0.0, 0.88)) * rim_w[:, None]
        col = col * (1.0 - rw) + col_rim[None, :] * rw

    if col_tip_accent is not None and tip_accent_strength > 1e-4:
        # Round 35 + Round 38: Warm sunlit backlit rim accent along the upper 32% blade tip (aligned with rim_side!)
        rim_sgn_t = 1.0 if float(rim_side) >= 0.0 else -1.0
        v_norm_t = (perp_m * rim_sgn_t) / np.maximum(hw_m, 0.65)
        tip_u = np.power(np.clip((u_m - 0.64) / 0.32, 0.0, 1.0), 1.15)
        tip_edge = 0.44 + 0.56 * np.clip((v_norm_t - 0.14) / 0.62, 0.0, 1.0)
        tw = float(np.clip(tip_accent_strength, 0.0, 0.90)) * (tip_u * tip_edge)[:, None]
        col = col * (1.0 - tw) + col_tip_accent[None, :] * tw

    patch = canvas[by0:by1, bx0:bx1]
    dst = patch[my_k, mx_k]
    patch[my_k, mx_k] = dst + (col - dst) * a[:, None]


def draw_upward_framing_grass(canvas, W, H, sky, brushes, frame_idx, shot,
                              roll_deg=0.0, cam_field=None, abstraction=0.0,
                              b_state=0, b_pos_px=1.0, sample_bilinear_fn=None, shallow_rim=False,
                              sakuga_tension=0.0):
    """Round S4f: Authentic 100% OPAQUE sculpted meadow-grass tuft framing matching static_04 & static_05!
      - Continuous horseshoe angular perimeter (upper-right -> bottom -> upper-left; ZERO diagonal corner gaps,
        ZERO top-center hanging palm bangs, ZERO square blunt fence planks, ZERO soft blurry faded tips!)
      - Each wild meadow clump pairs broad solid rim-lit foreground stalks (sealing lower corners & bottom edge
        naturally with ZERO triangular bottom leaks!) with fanned crisp tapered dry-brush sub-blades & fine outer tips!
      - Strong sunlit golden-olive rim in Sky 1, warm golden-amber sunlight in Sky 2, and crisp cool moonlit
        slate-blue rim in Sky 4 & Sky 5 (matching static_05's sculptural nocturnal grass volume!).
    """
    amix = float(sky["ambient_mix"])
    is_night = (amix >= 0.45)
    is_twilight = (not is_night) and (amix >= 0.22)
    is_sky2 = (not is_night) and (not is_twilight) and (float(sky["grass_tint"][0]) > 1.06)

    if not is_night:
        c_deep = pal.grass_color_for_sky(pal.GRASS_DARK * (0.56 if is_twilight else 0.62), sky)
        c_mid  = pal.grass_color_for_sky(pal.GRASS_DARK * 0.36 + pal.GRASS_MID * 0.64, sky)
        c_lit  = pal.grass_color_for_sky(pal.GRASS_MID * 0.56 + pal.GRASS_BRIGHT * 0.44, sky)
        if is_twilight:
            # Round 8/15: Dusk twilight — rich cool twilight indigo/violet meadow hollows contrasting warm-amber backlit rims!
            c_deep = np.clip(c_deep * np.array([0.74, 0.78, 1.24], dtype=np.float32) + np.array([0.025, 0.028, 0.075], dtype=np.float32), 0.045, 0.42)
            c_mid  = np.clip(c_mid  * np.array([0.92, 0.88, 0.98], dtype=np.float32), 0.06, 0.62)
            c_lit  = np.clip(c_lit  * np.array([1.08, 0.98, 0.72], dtype=np.float32), 0.08, 0.82)
            c_rim  = np.array([0.915, 0.725, 0.345], dtype=np.float32)
        else:
            for arr in (c_deep, c_mid, c_lit):
                arr[0] = min(0.92, max(arr[0] * (1.16 if is_sky2 else 1.12), arr[1] * (0.99 if is_sky2 else 0.94)))
                arr[2] = min(arr[2] * (0.30 if is_sky2 else 0.35), arr[1] * 0.35)
            c_rim = pal.grass_color_for_sky(pal.GRASS_BRIGHT * 1.10, sky)
            if is_sky2:
                c_rim = np.clip(c_rim * np.array([1.20, 1.08, 0.36], dtype=np.float32) + np.array([0.08, 0.05, 0.0], dtype=np.float32), 0.10, 0.95)
            else:
                c_rim = np.clip(c_rim * np.array([1.18, 1.07, 0.38], dtype=np.float32) + np.array([0.05, 0.04, 0.01], dtype=np.float32), 0.10, 0.94)
    else:
        # Sculptural deep twilight indigo/violet stems + luminous backlit rim highlight!
        z_ref = np.minimum(sky["zenith"], np.array([0.14, 0.23, 0.44], dtype=np.float32))
        c_deep = np.clip(z_ref * np.array([0.42, 0.38, 0.62], dtype=np.float32), 0.045, 0.18)
        c_mid  = np.clip(z_ref * np.array([0.50, 0.48, 0.72], dtype=np.float32), 0.052, 0.23)
        c_lit  = np.clip(z_ref * np.array([0.58, 0.56, 0.80], dtype=np.float32), 0.060, 0.28)
        if shot == "F5" and not shallow_rim:
            # Round 13: Deep twilight Prussian-indigo silhouettes with delicate pale-blue/periwinkle moonlight rim glints (zero neon/cyan!)
            c_rim = np.array([0.565, 0.655, 0.885], dtype=np.float32)
        else:
            # Crisp cool moonlit ultramarine-silver rim (zero cyan/teal!)
            c_rim  = np.clip(sky["mid_sky"] * np.array([0.90, 0.94, 1.16], dtype=np.float32) + np.array([0.09, 0.11, 0.15], dtype=np.float32), 0.24, 0.72)

    rot_rad = math.radians(roll_deg) if shot == "F2" else 0.0
    ca, sa_r = math.cos(rot_rad), math.sin(rot_rad)
    cx_s, cy_s = 0.5 * W, 0.5 * H

    def rot_pt(px, py):
        if abs(rot_rad) < 1e-4:
            return px, py
        rx, ry = px - cx_s, py - cy_s
        return cx_s + rx * ca - ry * sa_r, cy_s + rx * sa_r + ry * ca

    if shot == "F2":
        ocx, ocy = 0.50 * W, 0.49 * H
        base_rx, base_ry = 0.455 * H, 0.455 * H
    elif shallow_rim:
        # Round S9d (05-05d): Delicate low dark grass rim along bottom/outer edges (~92% wide-open deep-blue sky!)
        ocx, ocy = 0.500 * W, 0.560 * H
        base_rx, base_ry = 0.605 * W, 0.650 * H
    elif shot == "F5":
        # Round S9d (Director: subjective grass on 05-05a was too tall -> lower to airy static_05 proportion!)
        ocx, ocy = 0.500 * W, 0.510 * H
        base_rx, base_ry = 0.515 * W, 0.545 * H
    else:
        # Director-LOCKED 05-04b (F4): untouched bit-exact!
        ocx, ocy = 0.500 * W, 0.435 * H
        base_rx, base_ry = 0.455 * W, 0.455 * H

    def opening_rad(theta):
        if shot == "F2":
            mod = (
                1.00
                + 0.055 * math.cos(3.0 * theta + 0.5)
                + 0.048 * math.sin(5.0 * theta - 0.8)
                + 0.032 * math.cos(7.0 * theta + 1.1)
            )
            return base_rx * mod, base_ry * mod
        # Strong irregular wild-meadow clump modulation (distinct tall tufts & open valleys like static_04/05!)
        mod = (
            1.00
            - 0.06 * math.sin(theta)
            + 0.085 * math.cos(4.0 * theta + 0.55)
            + 0.065 * math.sin(7.0 * theta - 0.90)
            + 0.042 * math.cos(11.0 * theta + 1.35)
        )
        # Keep upper-left & upper-right side flanks delicately airy like static_04/05 (not sticking far across top corners!)
        if math.sin(theta) < -0.10:
            mod *= (1.0 + 0.14 * min(1.0, (-math.sin(theta) - 0.10) / 0.35))
        return base_rx * mod, base_ry * mod

    flat_b = brushes["flat"]
    flat_v = brushes.get("flat_val")
    sweep_b = brushes["sweep"]
    sweep_v = brushes.get("sweep_val")

    t_phys = float(frame_idx) / 12.0  # content_f12 (strictly 12fps twos!)
    is_gale = (shot == "F2")
    st_val = float(np.clip(sakuga_tension, 0.0, 1.0))
    wind_amp = (1.05 if is_gale else (0.38 if shot == "F5" else 0.14)) * (1.0 + (0.95 if shot == "F4" else 0.45) * st_val)
    # Velocity-coupled perspective foreshortening & active 05-04b arrival grass-parting gust
    if st_val > 1e-4:
        part_exp = 0.095 if shot == "F4" else 0.06
        base_rx = base_rx * (1.0 + part_exp * st_val)
        base_ry = base_ry * (1.0 + part_exp * st_val)

    rng = np.random.default_rng(16202073 if shot != "F2" else 16202022)

    def border_root_pt(cos_t, sin_t, margin_frac):
        tx_hit = ((W - ocx) / cos_t) if cos_t > 1e-4 else ((-ocx / cos_t) if cos_t < -1e-4 else 1e9)
        ty_hit = ((H - ocy) / sin_t) if sin_t > 1e-4 else ((-ocy / sin_t) if sin_t < -1e-4 else 1e9)
        t_rect = min(max(tx_hit, 10.0), max(ty_hit, 10.0))
        d_root = t_rect + margin_frac * W
        return ocx + cos_t * d_root, ocy + sin_t * d_root

    # Continuous horseshoe angular arc (in screen coords where +Y is DOWN!):
    # Keep upper corners airy on F5 / 05-05d while leaving locked F4 (05-04b) 100% bit-exact!
    if shot == "F2":
        th_start, th_span = 0.0, 2.0 * math.pi
    elif shallow_rim:
        th_start, th_span = math.radians(-6.0), math.radians(192.0)
    elif shot == "F5":
        th_start, th_span = math.radians(-16.0), math.radians(212.0)
    else:
        th_start, th_span = math.radians(-26.0), math.radians(232.0)

    sag_boost = 2.15 if (shot == "F5" and not shallow_rim) else (2.05 if shot == "F4" else 1.0)
    layer_specs = [
        # (name, n_clumps, n_sub, hw_r_f, hw_t_f, reach_m, body_col, rim_col, flex, sag_lo, sag_hi)
        ("far_tips",  58, 4, 0.0052, 0.00055, 0.90, c_lit,  None,  0.76, 0.03 * sag_boost, 0.10 * sag_boost),
        ("mid_tufts", 52, 4, 0.0102, 0.00085, 0.98, c_mid,  c_rim, 0.94, 0.03 * sag_boost, 0.11 * sag_boost),
        ("near_stem", 48, 3, 0.0175, 0.00140, 1.06, c_deep, c_rim, 1.08, 0.03 * sag_boost, 0.09 * sag_boost),
    ]

    for l_idx, (lname, n_clumps, n_sub, hw_r_f, hw_t_f, reach_m, c_body, c_rim, flex, sag_lo, sag_hi) in enumerate(layer_specs):
        for ci in range(n_clumps):
            u_c = (ci + float(rng.uniform(0.12, 0.88))) / float(n_clumps)
            th_base = th_start + th_span * u_c
            cos_t, sin_t = math.cos(th_base), math.sin(th_base)

            if shot == "F2":
                d_r = 0.62 * W + rng.uniform(0.04, 0.10) * W
                rx_root = ocx + cos_t * d_r
                ry_root = ocy + sin_t * d_r
            else:
                rx_root, ry_root = border_root_pt(cos_t, sin_t, float(rng.uniform(0.038, 0.085)))
                if ry_root < 0.02 * H:
                    ry_root = float(rng.uniform(0.02, 0.10)) * H

            op_rx, op_ry = opening_rad(th_base)
            clump_burst = 0.90 + 0.18 * math.sin(th_base * 8.0 + 0.8 * l_idx)
            tip_rad_mul = reach_m * clump_burst * float(rng.uniform(0.86, 1.14))

            x_wind = cos_t * 1.35 + sin_t * 0.35
            gust_1 = math.sin(3.40 * t_phys - 2.40 * x_wind + 0.17 * ci)
            gust_2 = math.sin(5.51 * t_phys - 3.85 * x_wind + 1.23 + 0.09 * ci)
            gust_3 = math.cos(2.09 * t_phys - 1.30 * x_wind - 0.65)
            gust_val = (0.30 + 0.52 * gust_1 + 0.28 * gust_2 + 0.20 * gust_3) * wind_amp * flex

            # Gentle natural outward/windward curve per tuft
            clump_curve_sgn = 1.0 if ((ci % 3) != 0) else -1.0

            # First paint one thick solid anchoring stem in near/mid layers to seal bottom & corners seamlessly!
            if l_idx >= 1:
                tx_st = ocx + cos_t * (op_rx * min(tip_rad_mul * 1.06, 1.18))
                ty_st = ocy + sin_t * (op_ry * min(tip_rad_mul * 1.06, 1.18))
                # Pull anchoring stalk tip slightly back from outermost feather tip so tapered bristle tips lead naturally!
                vx_s, vy_s = (tx_st - rx_root) * 0.86, (ty_st - ry_root) * 0.86
                sw_s = gust_val * 0.065
                cs_s, sn_s = math.cos(sw_s), math.sin(sw_s)
                x0_s, y0_s = rot_pt(rx_root, ry_root)
                x1_s, y1_s = rot_pt(rx_root + vx_s * cs_s - vy_s * sn_s, ry_root + vx_s * sn_s + vy_s * cs_s)
                L_s = math.hypot(x1_s - x0_s, y1_s - y0_s)
                sag_s = (clump_curve_sgn * float(rng.uniform(sag_lo, sag_hi * 0.85)) + 0.035 * gust_val) * L_s
                b_id_s = (ci * 5 + l_idx * 3) % len(flat_b)
                v_tex_s = flat_v[b_id_s] if flat_v is not None else None
                c_s = np.clip(c_body * float(rng.uniform(0.92, 1.04)), 0.040, 0.93).astype(np.float32)
                _draw_tapered_blade(
                    canvas, x0_s, y0_s, x1_s, y1_s, sag_s,
                    hw_r_f * W * float(rng.uniform(1.18, 1.48)), hw_t_f * W * 1.05,
                    None, c_s, col_rim=(c_rim if (ci % 2 == 0) else None), alpha=1.0,
                    val_tex=v_tex_s, val_strength=(0.038 if is_night else 0.060),
                    sample_bilinear_fn=sample_bilinear_fn, dry_tip=False,
                )

            # Now fan crisp tapered bristle-tuft blades out of the clump (exact static_04 / static_05 vitality!)
            for bi in range(n_sub):
                fan_off = (bi - 0.5 * (n_sub - 1)) * float(rng.uniform(0.022, 0.048))
                th_b = th_base + fan_off
                len_jit = float(rng.uniform(0.84, 1.18))
                tang_off = clump_curve_sgn * float(rng.uniform(0.008, 0.026)) * W
                tx_base = ocx + math.cos(th_b) * (op_rx * tip_rad_mul * len_jit) - math.sin(th_b) * tang_off
                ty_base = ocy + math.sin(th_b) * (op_ry * tip_rad_mul * len_jit) + math.cos(th_b) * tang_off

                b_gust = gust_val + 0.20 * math.sin(4.73 * t_phys - 2.40 * x_wind + 0.38 * bi + 0.21 * ci) * wind_amp * flex
                sway_ang = b_gust * 0.075
                # Slight lateral root spread along border so neighboring bases pack solid (ZERO bottom sky triangles!)
                r_off = (bi - 0.5 * (n_sub - 1)) * hw_r_f * W * 0.85
                rx_b = rx_root - sin_t * r_off
                ry_b = ry_root + cos_t * r_off
                vx_0, vy_0 = tx_base - rx_b, ty_base - ry_b
                cs_w, sn_w = math.cos(sway_ang), math.sin(sway_ang)
                tx_p = rx_b + vx_0 * cs_w - vy_0 * sn_w
                ty_p = ry_b + vx_0 * sn_w + vy_0 * cs_w

                x0, y0 = rot_pt(rx_b, ry_b)
                x1, y1 = rot_pt(tx_p, ty_p)

                L_b = math.hypot(x1 - x0, y1 - y0)
                sag = (clump_curve_sgn * float(rng.uniform(sag_lo, sag_hi)) + 0.040 * b_gust) * L_b

                # Mix broad meadow stems + finer splintered outer tips inside each tuft!
                w_var = float(rng.uniform(0.55, 1.18)) if bi > 0 else float(rng.uniform(0.88, 1.25))
                hw_r = hw_r_f * W * w_var
                hw_t = hw_t_f * W * float(rng.uniform(0.75, 1.15))

                b_id = (ci * 7 + bi + l_idx * 3) % len(sweep_b)
                v_tex = (flat_v[b_id % len(flat_v)] if l_idx == 2 else sweep_v[b_id]) if (flat_v is not None and sweep_v is not None) else None

                c_j = np.clip(c_body * float(rng.uniform(0.93, 1.07)), 0.040, 0.93).astype(np.float32)
                is_f5_twi_rim = (shot == "F5" and not shallow_rim)
                use_rim = c_rim if (c_rim is not None and ((bi == 0 and (ci % 2 == 1)) or (is_f5_twi_rim and bi == 1 and (ci % 3 == 0)))) else None
                _draw_tapered_blade(
                    canvas, x0, y0, x1, y1, sag, hw_r, hw_t, None, c_j,
                    col_rim=use_rim, alpha=1.0, val_tex=v_tex, val_strength=(0.042 if is_night else 0.058),
                    sample_bilinear_fn=sample_bilinear_fn, dry_tip=(is_f5_twi_rim and use_rim is not None),
                )


def draw_f3b_hat_and_skirt(canvas, W, H, cam_pos, cam_R, focal_mm, sensor_w_mm,
                           sky, brushes, local_beat, b_state, b_pos_px,
                           project_points_fn, draw_curved_stroke_fn, draw_stamp_fn,
                           sakuga_tension=0.0):
    """Item 15.1 & C4 (chorus1_urgent_rev02_001.md):
    Hand-painted Elma partial white linen skirt hem & woven straw hat with fluttering ribbon
    strictly on 05-03b (Beat 2.0-4.0, f=77..88 — ZERO pixels in F4!).
    Rendered in true 3/4 low perspective matching C4 storyboard camera (z=g+0.60m, pitch=-35 deg, yaw=122 deg)
    so BOTH the draped white skirt hem and the woven straw hat with ribbon read unmistakably during the 1.5-beat hold!
    """
    import terrain_math as tm

    # Physical 3D position on West hollow grass edge directly along C4 camera view (~0.88m away from (-0.15,-0.58,g+0.60))
    g_hat = float(tm.terrain_height(-0.62, 0.16))
    hat_world = np.array([-0.62, 0.16, g_hat + 0.08], dtype=np.float64)

    # Project hat center using CURRENT F3b frame camera (whips smoothly in on f=77..79, dead-still on f=80..88!)
    hx_a, hy_a, hz_a, f_px = project_points_fn(
        hat_world[None, :], cam_pos, cam_R, focal_mm, sensor_w_mm, W, H
    )
    if hz_a[0] < 0.20:
        return
    hx, hy, hz = float(hx_a[0]), float(hy_a[0]), float(hz_a[0])
    s = float(H) / 720.0
    # Hat outer brim horizontal radius in world meters (~0.21m -> ~200 px at 1.0m distance!)
    r_brim_px = float(np.clip((0.205 * f_px) / max(hz, 0.35), 40.0 * s, 0.24 * W))
    r_crown_px = r_brim_px * 0.56
    # 3/4 foreshortening ratio for a flat hat lying on grass viewed at -35 deg pitch: sin(35 deg) ≈ 0.58!
    fy_persp = 0.60
    if hx < -r_brim_px * 2.5 or hx > W + r_brim_px * 2.5 or hy < -r_brim_px * 2.5 or hy > H + r_brim_px * 2.5:
        return

    flat_b = brushes["flat"]
    flat_v = brushes.get("flat_val")
    sweep_b = brushes["sweep"]
    sweep_v = brushes.get("sweep_val")

    # 0) Round 6: Subtle dappled cloud-shadow sweep across upper-right meadow & warm sunlit glow around hat/skirt
    yy_m, xx_m = np.mgrid[0:H, 0:W].astype(np.float32)
    u_m = xx_m / max(float(W), 1.0)
    v_m = yy_m / max(float(H), 1.0)
    drift_3b = 0.03 * float(np.clip(local_beat - 2.0, 0.0, 2.0))
    cloud_lobe = np.exp(-(((u_m - (0.76 + drift_3b)) / 0.26) ** 2 + ((v_m - 0.24) / 0.26) ** 2))
    cloud_lobe += 0.65 * np.exp(-(((u_m - (0.18 + drift_3b)) / 0.22) ** 2 + ((v_m - 0.16) / 0.20) ** 2))
    c_sh_w = np.clip(cloud_lobe * 0.24, 0.0, 0.26)[..., None].astype(np.float32)
    sh_dapple_col = (pal.GRASS_DARK * 0.72 + pal.MOON_BLUE * 0.24).astype(np.float32)
    canvas[:] = canvas * (1.0 - c_sh_w) + sh_dapple_col[None, None, :] * c_sh_w

    # =========================================================================
    # 1) Round S7b + Round 6: Crisp Moebius Hand-Painted WHITE PLEATED LINEN SKIRT HEM (bottom-left)
    #    Clean continuous wavy scalloped cel silhouette filled with flat warm-ivory & periwinkle-slate
    #    pleat shadow planes + gentle gouache brushwork texture (ZERO detached hem blocks, ZERO spiky fringes!)
    # =========================================================================
    # Round 20 + 47 + 58: Full-opacity broadened billowing cream-ivory linen skirt with airy muted lavender-grey / warm-taupe shadow folds
    sk_white = np.array([0.956, 0.944, 0.904], dtype=np.float32)  # sunlit warm cream linen
    sk_mid   = np.array([0.892, 0.884, 0.864], dtype=np.float32)  # airy warm-taupe/ivory linen midtone
    sk_fold  = np.array([0.676, 0.690, 0.758], dtype=np.float32)  # airy muted pale lavender-grey pleat valley
    sk_line  = np.array([0.562, 0.580, 0.654], dtype=np.float32)  # soft lavender-grey cloth crease line
    sh_col   = np.array([0.142, 0.258, 0.118], dtype=np.float32)  # rich dark-olive/forest cast shadow on meadow

    ox, oy = -0.05 * W, 1.14 * H
    # Build pixel-accurate continuous scalloped skirt hem region on the lower-left patch (Round 58 + 61: fuller pleated diagonal sweep!)
    sx_max = int(min(W, round(0.56 * W)))
    sy_min = int(max(0, round(0.40 * H)))
    yy_s, xx_s = np.mgrid[sy_min:H, 0:sx_max].astype(np.float32)
    dx_s = xx_s - ox
    dy_s = yy_s - oy
    r_s = np.sqrt(dx_s * dx_s + dy_s * dy_s)
    ang_s = np.arctan2(dy_s, dx_s)  # angles from -65 deg (top-left) to -5 deg (bottom-right)
    # Organic scalloped pleated hem radius R_hem(ang): graceful undulating diagonal cloth pleats!
    ang_deg_s = np.degrees(ang_s)
    # Round 45 + 58 + 61: Fuller, gracefully pleated diagonal linen dress corner
    pleat_wave = np.sin((ang_deg_s + 54.0) * (math.pi / 10.6))
    pleat_wave2 = np.cos((ang_deg_s + 46.0) * (math.pi / 19.5))
    pleat_facet = np.tanh(2.0 * np.sin((ang_deg_s + 52.0) * (math.pi / 14.0)))
    r_hem = W * (0.456 + 0.022 * pleat_wave + 0.018 * pleat_wave2 + 0.012 * pleat_facet - 0.0005 * (ang_deg_s + 33.0) ** 2 * 0.04)
    # Softly fade radial boundary for smooth 1.5px anti-aliased hand-painted edge
    skirt_alpha = np.clip((r_hem - r_s) / 2.2, 0.0, 1.0) * (ang_deg_s > -74.0) * (ang_deg_s < 4.0)
    # Soft broad warm olive-moss ground shadow extending gently beyond hem (zero dark sticker contour!)
    r_sh_s = np.sqrt((dx_s - 22.0 * s) ** 2 + (dy_s - 16.0 * s) ** 2)
    sh_alpha = np.clip((r_hem + 20.0 * s - r_sh_s) / (24.0 * s), 0.0, 1.0) * (1.0 - skirt_alpha) * 0.28
    sh_sk_warm = np.array([0.285, 0.348, 0.150], dtype=np.float32)
    patch_s = canvas[sy_min:H, 0:sx_max]
    patch_s[:] = patch_s * (1.0 - sh_alpha[..., None]) + sh_sk_warm[None, None, :] * sh_alpha[..., None]

    # Shade continuous crisp 3-tier Cel pleats inside skirt mask (sunlit ridge / mid / cool shadow trough)
    pleat_v = 0.5 + 0.5 * np.sin((ang_deg_s + 52.0) * (math.pi / 11.5))
    # Subtle radial falloff (brighter sunlit outer hem, gently shaded deeper folds toward origin)
    hem_prox = np.clip((r_s / np.maximum(r_hem, 1.0) - 0.45) / 0.55, 0.0, 1.0)
    sk_buf = np.empty((H - sy_min, sx_max, 3), dtype=np.float32)
    sk_buf[:] = sk_mid[None, None, :]
    m_lit = (pleat_v > 0.52) | ((hem_prox > 0.84) & (pleat_v > 0.34))
    m_shd = (pleat_v < 0.28)
    sk_buf[m_lit] = sk_white
    sk_buf[m_shd] = sk_fold

    # Round 2 + 47: Angular, faceted cream-white gouache linen-skirt planes + muted pale lavender-grey shadow folds!
    sk_warm_hi = np.array([0.955, 0.938, 0.876], dtype=np.float32)
    sk_peri_lav = np.array([0.742, 0.756, 0.816], dtype=np.float32)
    sk_peri_dk = np.array([0.622, 0.642, 0.724], dtype=np.float32)
    for pi in range(12):
        ar_p = math.radians(-66.0 + pi * 5.75)
        is_valley_p = (pi % 3 == 1)
        c_p = sk_peri_dk if is_valley_p else (sk_warm_hi if pi % 3 == 0 else sk_white)
        c_p1 = sk_peri_lav if is_valley_p else sk_warm_hi
        draw_curved_stroke_fn(
            sk_buf,
            ox + math.cos(ar_p) * (0.07 * W), oy - sy_min + math.sin(ar_p) * (0.07 * W),
            ox + math.cos(ar_p) * (0.40 * W), oy - sy_min + math.sin(ar_p) * (0.40 * W),
            (3.0 * s if pi % 2 == 0 else -3.0 * s), (0.022 if is_valley_p else 0.028) * W,
            flat_b[pi % len(flat_b)], c_p, c_p1, 0.62 if is_valley_p else 0.56,
            val_mod_tex=(flat_v[pi % len(flat_v)] if flat_v is not None else None), val_strength=0.052,
        )
    # Round 46: Outline-free painterly skirt hem edge (dissolved dark hem_edge contour!)
    # Delicate Moebius fold crease lines in interior pleat valleys only
    valley_line = np.clip((0.10 - pleat_v) / 0.10, 0.0, 1.0) * (r_s > 0.18 * W) * (r_s < r_hem - 10.0 * s)
    sk_buf[:] = sk_buf * (1.0 - 0.36 * valley_line[..., None]) + sk_line[None, None, :] * (0.36 * valley_line[..., None])
    # Round 6: Subtle green meadow bounce-light along the outer linen hem resting in sunlit grass
    hem_bounce = np.clip((hem_prox - 0.78) / 0.22, 0.0, 1.0) * 0.14
    g_b_sk = np.array([0.66, 0.77, 0.43], dtype=np.float32)
    sk_buf[:] = sk_buf * (1.0 - hem_bounce[..., None]) + g_b_sk[None, None, :] * hem_bounce[..., None]

    # Composite crisp hand-painted skirt onto meadow
    patch_s[:] = patch_s * (1.0 - skirt_alpha[..., None]) + sk_buf * skirt_alpha[..., None]

    # =========================================================================
    # 2) Round S7b (Kills anti_09 3D stacked cylinder & r07 frayed round hat!):
    #    Crisp Moebius WIDE-BRIMMED SUMMER STRAW HAT (wide graceful slightly-wavy elliptical brim +
    #    refined shorter flat-top straw crown + crisp sunlit/shadow cel planes + warm-cream silk band!)
    # =========================================================================
    # Round 20 + 44: Richer warm honey-ochre / golden-straw / burnt-sienna woven summer straw hat palette
    straw_lit  = np.array([0.928, 0.782, 0.368], dtype=np.float32)  # sunlit golden-straw wheat plane
    straw_mid  = np.array([0.838, 0.616, 0.246], dtype=np.float32)  # warm honey-ochre straw gouache
    straw_shd  = np.array([0.585, 0.352, 0.142], dtype=np.float32)  # burnt-sienna shaded straw weave
    straw_deep = np.array([0.412, 0.236, 0.102], dtype=np.float32)  # deep burnt-sienna crown-base tuck shadow
    straw_line = np.array([0.352, 0.205, 0.098], dtype=np.float32)  # crisp Moebius contour line
    band_lit   = np.array([0.955, 0.938, 0.882], dtype=np.float32)  # warm paper-white silk ribbon
    band_shad  = np.array([0.742, 0.768, 0.838], dtype=np.float32)  # cool periwinkle ribbon shadow

    # Wide graceful summer straw hat proportions (Round 61: taller rounded dome crown!)
    rx_b = r_brim_px * 1.18
    ry_b = r_brim_px * 0.62
    rx_c = r_brim_px * 0.54
    ry_c = r_brim_px * 0.30
    crown_h = r_brim_px * 0.48
    hy_c_base = hy - r_brim_px * 0.04
    hy_c_top = hy_c_base - crown_h

    bx0 = max(0, int(hx - rx_b * 1.45))
    bx1 = min(W, int(hx + rx_b * 1.55))
    by0 = max(0, int(hy_c_top - ry_c * 1.65))
    by1 = min(H, int(hy + ry_b * 1.45))
    if bx1 > bx0 and by1 > by0:
        yy_h, xx_h = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        patch_h = canvas[by0:by1, bx0:bx1]

        # 2a) Deep grounded hand-painted cast shadow right beneath brim (shifted slightly lower-right)
        d_sh = np.sqrt(((xx_h - (hx + 0.16 * rx_b)) / (rx_b * 1.08)) ** 2 +
                       ((yy_h - (hy + 0.20 * ry_b)) / (ry_b * 1.00)) ** 2)
        sh_hat_a = np.clip((1.05 - d_sh) / 0.16, 0.0, 1.0) * 0.68
        patch_h[:] = patch_h * (1.0 - sh_hat_a[..., None]) + sh_col[None, None, :] * sh_hat_a[..., None]

        # 2b) Wide graceful slightly-wavy elliptical straw brim mask (with gentle natural wave!)
        ang_b = np.arctan2((yy_h - hy) / max(ry_b, 1.0), (xx_h - hx) / max(rx_b, 1.0))
        wave_b = 1.0 + 0.038 * np.sin(2.0 * ang_b - 0.5) + 0.018 * np.cos(3.0 * ang_b + 0.4)
        d_brim = np.sqrt(((xx_h - hx) / rx_b) ** 2 + ((yy_h - hy) / ry_b) ** 2) / wave_b
        brim_a = np.clip((1.0 - d_brim) * (rx_b * 0.48), 0.0, 1.0)

        # 2c) Refined slightly-tapered cylindrical boater/summer crown + flat elliptical crown top
        #     Horizontal width tapers subtly from rx_c at base to 0.90*rx_c at top!
        t_y = np.clip((hy_c_base - yy_h) / max(crown_h, 1.0), 0.0, 1.0)
        rx_y = rx_c * (1.0 - 0.09 * t_y)
        y_bot_arc = hy_c_base + ry_c * np.sqrt(np.clip(1.0 - ((xx_h - hx) / np.maximum(rx_c, 1.0)) ** 2, 0.0, 1.0))
        y_top_arc = hy_c_top - (ry_c * 0.92) * np.sqrt(np.clip(1.0 - ((xx_h - hx) / np.maximum(rx_c * 0.91, 1.0)) ** 2, 0.0, 1.0))
        in_x_crown = np.clip((rx_y - np.abs(xx_h - hx)) * 0.55, 0.0, 1.0)
        in_y_crown = np.clip((y_bot_arc - yy_h) * 0.55, 0.0, 1.0) * np.clip((yy_h - y_top_arc) * 0.55, 0.0, 1.0)
        d_top = np.sqrt(((xx_h - hx) / (rx_c * 0.91)) ** 2 + ((yy_h - hy_c_top) / (ry_c * 0.92)) ** 2)
        top_a = np.clip((1.0 - d_top) * (rx_c * 0.48), 0.0, 1.0)
        crown_a = np.maximum(in_x_crown * in_y_crown, top_a)

        # Build crisp 3-plane Moebius cel coloration for BRIM (sunlit upper-left -> honey mid -> warm shaded lower-right)
        brim_buf = np.empty_like(patch_h)
        brim_buf[:] = straw_mid[None, None, :]
        # Directional sunlight from upper-left (-0.70, -0.70)
        sun_b = -0.68 * ((xx_h - hx) / rx_b) - 0.55 * ((yy_h - hy) / ry_b)
        brim_buf[sun_b > 0.10] = straw_lit
        brim_buf[sun_b < -0.26] = straw_shd
        # Crisp cast shadow of crown falling toward lower-right across brim
        d_csh = np.sqrt(((xx_h - (hx + 0.18 * rx_c)) / (rx_c * 1.16)) ** 2 +
                        ((yy_h - (hy_c_base + 0.14 * ry_c)) / (ry_c * 1.18)) ** 2)
        brim_buf[d_csh < 1.0] = straw_shd * 0.72 + straw_deep * 0.28
        # Round 12: Woven concentric straw-brim coils + sunlit ochre/cream rim vs. cool olive-slate underside shadow!
        straw_cream = np.array([0.955, 0.896, 0.648], dtype=np.float32)
        straw_olive_shd = np.array([0.468, 0.442, 0.302], dtype=np.float32)
        weave_b = (0.62 * np.sin(d_brim * 26.0 * math.pi * 0.5) + 0.38 * np.cos(ang_b * 42.0 + np.floor(d_brim * 12.0) * 1.4)).astype(np.float32)
        under_b = np.clip((-sun_b - 0.14) / 0.72, 0.0, 1.0) * np.clip((d_brim - 0.52) / 0.48, 0.0, 1.0)
        rim_lit_b = np.clip((sun_b - 0.14) / 0.72, 0.0, 1.0) * np.clip((d_brim - 0.55) / 0.45, 0.0, 1.0)
        brim_buf[:] = brim_buf * (1.0 - (0.20 * np.clip(weave_b, 0.0, 1.0) + 0.24 * rim_lit_b)[..., None]) + straw_cream[None, None, :] * (0.20 * np.clip(weave_b, 0.0, 1.0) + 0.24 * rim_lit_b)[..., None]
        brim_buf[:] = brim_buf * (1.0 - (0.14 * np.clip(-weave_b, 0.0, 1.0) + 0.32 * under_b)[..., None]) + straw_olive_shd[None, None, :] * (0.14 * np.clip(-weave_b, 0.0, 1.0) + 0.32 * under_b)[..., None]
        for bi_h in range(13):
            th_h = -0.82 + bi_h * 0.136
            c_bh0 = straw_cream if (bi_h % 3 == 0) else (straw_lit if bi_h % 3 == 1 else straw_mid)
            c_bh1 = straw_olive_shd if (th_h > 0.28) else (straw_mid if bi_h % 2 == 0 else straw_shd)
            draw_curved_stroke_fn(
                brim_buf,
                (hx - bx0) - rx_b * 0.94, (hy - by0) + ry_b * th_h,
                (hx - bx0) + rx_b * 0.94, (hy - by0) + ry_b * th_h,
                ry_b * 0.28, ry_b * 0.13,
                flat_b[bi_h % len(flat_b)], c_bh0, c_bh1, 0.38,
                val_mod_tex=(flat_v[bi_h % len(flat_v)] if flat_v is not None else None), val_strength=0.085,
            )
        # Delicate Moebius outer brim contour line
        brim_edge = np.clip(1.0 - np.abs(1.0 - d_brim) * (rx_b * (0.36 / s)), 0.0, 1.0) * (brim_a > 0.2)
        brim_buf[:] = brim_buf * (1.0 - 0.52 * brim_edge[..., None]) + straw_line[None, None, :] * (0.52 * brim_edge[..., None])

        # Composite brim onto meadow
        patch_h[:] = patch_h * (1.0 - brim_a[..., None]) + brim_buf * brim_a[..., None]

        # Build crisp 3-plane Moebius cel coloration for CROWN + TOP + SILK HATBAND
        crown_buf = np.empty_like(patch_h)
        crown_buf[:] = straw_mid[None, None, :]
        # Left sunlit crown wall, right shaded crown wall, crisp flat sunlit crown top!
        x_cn = (xx_h - hx) / np.maximum(rx_y, 1.0)
        crown_buf[x_cn < -0.05] = straw_lit * 0.85 + straw_mid * 0.15
        crown_buf[x_cn > 0.22] = straw_shd
        # Flat sunlit top ellipse (with subtle warm inset crease!)
        crown_buf[top_a > 0.5] = straw_lit
        top_inner = (d_top > 0.82) & (d_top < 0.96) & (x_cn > -0.15)
        crown_buf[top_inner] = straw_mid
        # Crisp warm-cream SILK HATBAND hugging lower 30% of crown cleanly along curved base!
        band_h_px = crown_h * 0.28
        in_band = (yy_h <= y_bot_arc + 1.0 * s) & (yy_h >= y_bot_arc - band_h_px) & (in_x_crown > 0.3)
        band_col = np.where((x_cn > 0.20)[..., None], band_shad[None, None, :], band_lit[None, None, :])
        crown_buf = np.where(in_band[..., None], band_col, crown_buf)
        # Round 12: Woven horizontal straw-coil bristle strokes clipped strictly inside crown!
        for ci_h in range(7):
            y_ci = (hy_c_top - by0) + crown_h * (0.10 + 0.13 * ci_h)
            c_c0 = straw_cream if (ci_h % 3 == 0) else (straw_lit if ci_h % 2 == 0 else straw_mid)
            c_c1 = straw_olive_shd if (ci_h >= 5) else straw_shd
            draw_curved_stroke_fn(
                crown_buf, (hx - bx0) - rx_c * 0.92, y_ci, (hx - bx0) + rx_c * 0.92, y_ci,
                ry_c * 0.26, crown_h * 0.095,
                flat_b[(ci_h + 1) % len(flat_b)], c_c0, c_c1, 0.24,
                val_mod_tex=(flat_v[(ci_h + 1) % len(flat_v)] if flat_v is not None else None), val_strength=0.068,
            )
        # Delicate Moebius structural lines: crown top rim & outer silhouette
        top_edge = np.clip(1.0 - np.abs(1.0 - d_top) * (rx_c * (0.42 / s)), 0.0, 1.0) * (crown_a > 0.2)
        crown_buf[:] = crown_buf * (1.0 - 0.42 * top_edge[..., None]) + straw_line[None, None, :] * (0.42 * top_edge[..., None])
        band_top_edge = np.clip(1.0 - np.abs(yy_h - (y_bot_arc - band_h_px)) * (0.70 / s), 0.0, 1.0) * (in_x_crown > 0.35)
        crown_buf[:] = crown_buf * (1.0 - 0.35 * band_top_edge[..., None]) + straw_line[None, None, :] * (0.35 * band_top_edge[..., None])

        # Composite crown cleanly on top of brim
        patch_h[:] = patch_h * (1.0 - crown_a[..., None]) + crown_buf * crown_a[..., None]

    # 3) Round 45: Relaxed, organically draped cream-white silk fabric bow & gentler downward-curling
    #    ribbon tails resting naturally in the meadow with smooth breeze flutter!
    t_hold = float(np.clip((local_beat - 2.25) / 1.40, 0.0, 1.0))
    st_3b = float(np.clip(sakuga_tension, 0.0, 1.0))
    flutter = ((math.sin(math.pi * t_hold) ** 1.45) + 0.12 * math.sin(2.0 * math.pi * t_hold) * math.sin(math.pi * t_hold)) * (1.0 + 0.35 * st_3b)
    rib_x0 = hx + rx_c * 0.88
    rib_y0 = hy_c_base + ry_c * 0.08
    for r_i, (len_m, ang_base, lift_m, sag_sgn) in enumerate([
        (1.18, 0.42, -0.18, +1.0),   # Primary relaxed downward-curling tail resting in meadow
        (0.76, 0.82, -0.12, -0.85),  # Secondary shorter tucked companion tail
    ]):
        ang = ang_base + lift_m * flutter
        rx1 = rib_x0 + math.cos(ang) * r_brim_px * len_m
        ry1 = rib_y0 + math.sin(ang) * r_brim_px * len_m
        sag_r = r_brim_px * (0.14 + 0.08 * flutter) * sag_sgn
        # Soft cast ribbon shadow on grass
        draw_curved_stroke_fn(canvas, rib_x0 + 4.0 * s, rib_y0 + 7.0 * s, rx1 + 4.0 * s, ry1 + 9.0 * s + 12.0 * s * flutter,
                              sag_r * 0.65, r_brim_px * 0.036, flat_b[r_i], sh_col, None, 0.28 + 0.10 * flutter)
        c_rib = band_lit if r_i == 0 else band_shad
        draw_curved_stroke_fn(canvas, rib_x0, rib_y0, rx1, ry1, sag_r, r_brim_px * 0.044,
                              flat_b[r_i], c_rib, band_lit if r_i == 0 else band_shad, 0.97)
    # Relaxed organically draped silk fabric bow & gathered central knot where tails meet right side of hatband
    draw_curved_stroke_fn(canvas, rib_x0 - 8.0 * s, rib_y0 - 8.0 * s, rib_x0 + 10.0 * s, rib_y0 - 3.0 * s,
                          -7.0 * s, r_brim_px * 0.068, flat_b[0], band_lit, band_shad, 0.96)
    draw_curved_stroke_fn(canvas, rib_x0 - 2.0 * s, rib_y0 + 2.0 * s, rib_x0 + 14.0 * s, rib_y0 + 13.0 * s,
                          7.5 * s, r_brim_px * 0.064, flat_b[1 % len(flat_b)], band_lit, band_shad, 0.96)
    draw_curved_stroke_fn(canvas, rib_x0 - 6.0 * s, rib_y0 - 3.0 * s, rib_x0 + 7.0 * s, rib_y0 + 3.0 * s,
                          2.5 * s, r_brim_px * 0.060, flat_b[0], band_lit, None, 0.98)

    # 4) Round 6 + Round 8: Natural varied-length curved meadow grass blades rising organically
    #    from the surrounding meadow IN FRONT OF the lower hat brim & scalloped skirt hem
    #    (warm golden-ochre sunlit edges + deep moss undersides, strictly on-3s / 8fps locked!)
    g_mid_c = pal.grass_color_for_sky(pal.GRASS_MID, sky)
    g_lit_c = pal.grass_color_for_sky(pal.GRASS_BRIGHT, sky)
    g_dk_c  = pal.grass_color_for_sky(pal.GRASS_DARK, sky)
    g_tip_imp = np.array([0.935, 0.900, 0.618], dtype=np.float32)
    g_rim_gold = np.array([0.912, 0.858, 0.418], dtype=np.float32)
    g_moss_und = np.array([0.236, 0.332, 0.148], dtype=np.float32)
    # Varied-length curved tapered meadow blades rooted OUTSIDE/BELOW lower brim & rising organically across it
    brim_blade_specs = [
        (hx - rx_b * 1.12, hy + ry_b * 0.72, hx - rx_b * 0.64, hy + ry_b * 0.34, -14.0, 4.6, 0.9, g_moss_und, g_rim_gold),
        (hx - rx_b * 0.92, hy + ry_b * 1.06, hx - rx_b * 0.34, hy + ry_b * 0.44, -18.0, 5.2, 0.9, g_dk_c,     g_rim_gold),
        (hx - rx_b * 0.68, hy + ry_b * 1.18, hx - rx_b * 0.14, hy + ry_b * 0.68, -12.0, 4.0, 0.8, g_mid_c,    g_rim_gold),
        (hx - rx_b * 0.38, hy + ry_b * 1.24, hx + rx_b * 0.16, hy + ry_b * 0.56, -16.0, 4.8, 0.9, g_moss_und, g_rim_gold),
        (hx - rx_b * 0.06, hy + ry_b * 1.22, hx + rx_b * 0.36, hy + ry_b * 0.74, -11.0, 3.8, 0.8, g_dk_c,     g_lit_c),
        (hx + rx_b * 0.24, hy + ry_b * 1.18, hx + rx_b * 0.82, hy + ry_b * 0.46, -17.0, 5.0, 0.9, g_mid_c,    g_rim_gold),
        (hx + rx_b * 0.56, hy + ry_b * 1.02, hx + rx_b * 1.08, hy + ry_b * 0.38, -14.0, 4.6, 0.8, g_moss_und, g_rim_gold),
        (hx + rx_b * 0.86, hy + ry_b * 0.82, hx + rx_b * 1.24, hy + ry_b * 0.28, -12.0, 4.2, 0.8, g_dk_c,     g_rim_gold),
    ]
    for gx0, gy0, gx1, gy1, gsag, ghw_r, ghw_t, gc_body, gc_rim in brim_blade_specs:
        _draw_tapered_blade(
            canvas, gx0, gy0, gx1, gy1, gsag * s, ghw_r * s, ghw_t * s,
            None, gc_body, col_rim=gc_rim, alpha=0.94,
        )
    tuck_specs = [
        # Soft blades tucking gently across bottom-left scalloped skirt hem
        (0.06 * W, 0.65 * H, 0.15 * W, 0.56 * H, -10.0, 4.8, g_mid_c, g_lit_c, 0.88),
        (0.18 * W, 0.80 * H, 0.27 * W, 0.71 * H, -11.0, 5.2, g_mid_c, g_lit_c, 0.90),
        (0.24 * W, 0.94 * H, 0.33 * W, 0.84 * H, -12.0, 5.6, g_dk_c,  g_mid_c, 0.88),
        # Graceful sunlit meadow tufts framing far right margin smoothly along the SAME gentle breeze
        (0.84 * W, 0.98 * H, 0.98 * W, 0.76 * H, -22.0, 7.2, g_dk_c,  g_mid_c, 0.90),
        (0.88 * W, 0.96 * H, 1.02 * W, 0.70 * H, -20.0, 6.2, g_mid_c, g_lit_c, 0.90),
        (0.79 * W, 0.99 * H, 0.94 * W, 0.82 * H, -18.0, 5.8, g_mid_c, g_lit_c, 0.88),
        (0.86 * W, 0.34 * H, 1.02 * W, 0.14 * H, -18.0, 6.8, g_dk_c,  g_mid_c, 0.86),
        (0.90 * W, 0.44 * H, 1.04 * W, 0.24 * H, -16.0, 5.8, g_mid_c, g_lit_c, 0.88),
        (0.82 * W, 0.22 * H, 0.96 * W, 0.04 * H, -15.0, 5.4, g_mid_c, g_lit_c, 0.85),
    ]
    for ti, (gx0, gy0, gx1, gy1, gsag, ghw, gc0, gc1, galp) in enumerate(tuck_specs):
        draw_curved_stroke_fn(
            canvas, gx0, gy0, gx1, gy1, gsag * s, ghw * s,
            sweep_b[ti % len(sweep_b)], gc0, gc1, galp,
            val_mod_tex=(sweep_v[ti % len(sweep_v)] if sweep_v is not None else None), val_strength=0.062,
        )
        # Warm sunlit golden-cream impasto catchlight along upper 38% of sunlit grass tips
        if ti % 2 == 0:
            tx0 = gx0 + 0.60 * (gx1 - gx0)
            ty0 = gy0 + 0.60 * (gy1 - gy0)
            draw_curved_stroke_fn(
                canvas, tx0, ty0, gx1, gy1, gsag * 0.32 * s, ghw * 0.44 * s,
                sweep_b[(ti + 1) % len(sweep_b)], gc1, g_tip_imp, 0.84,
                val_mod_tex=(sweep_v[(ti + 1) % len(sweep_v)] if sweep_v is not None else None), val_strength=0.055,
            )


def draw_f6_bottom_grass_fringe(canvas, W, H, sky, brushes, pitch_deg,
                                b_state=0, b_pos_px=1.0, sample_bilinear_fn=None):
    """DEPRECATED (chorus1_revision_03.md Item 2d):
    Screen-pinned grass fringe revoked by director (2026-11-27). All scene geometry MUST live in
    3D world space and slide naturally out of frame under camera tilt perspective."""
    return


def draw_rounded_blocky_cumulus_puff(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    phase: float = 0.0,
    strength: float = 0.96,
):
    """Round 16: Superellipse (p=2.7) rounded-blocky warm-cream gouache cumulus puff SDF
    with crisp flat periwinkle-slate underside, unifying Seq 3 (`sky1_grass`) with Rounds 12-15.
    Strictly palette-safe (0 forbidden colors) and deterministic.
    """
    H, W, _ = canvas.shape
    bx0 = max(0, int(math.floor(cx - rx * 1.24)) - 4)
    bx1 = min(W, int(math.ceil(cx + rx * 1.24)) + 4)
    by0 = max(0, int(math.floor(cy - ry * 1.48)) - 4)
    by1 = min(H, int(math.ceil(cy + ry * 0.88)) + 4)
    if bx1 <= bx0 + 2 or by1 <= by0 + 2:
        return

    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    lu = (xx - float(cx)) / max(float(rx), 1.0)
    lv = (yy - float(cy)) / max(float(ry), 1.0)

    tooth = (
        0.50 * np.sin(lu * 54.0 + lv * 28.0 + 1.4 + phase)
        + 0.32 * np.cos(lu * 104.0 - lv * 58.0 + 0.7)
        + 0.18 * np.sin(lu * 176.0 + lv * 92.0 - 0.5)
    ).astype(np.float32)
    wob = (
        0.60 * np.sin(lu * 9.0 + lv * 5.8 + 1.9 + phase)
        + 0.40 * np.cos(lu * 15.0 - lv * 8.8 - 1.0)
    ).astype(np.float32)

    # Chunky rounded-blocky cumulus domes (negative lv is UP)
    puffs = [
        (+0.18, -0.40, 0.38, 0.52, True),
        (-0.20, -0.24, 0.40, 0.42, True),
        (-0.56, -0.05, 0.36, 0.34, False),
        (+0.56, -0.08, 0.36, 0.36, False),
        ( 0.00,  0.04, 0.74, 0.32, False),
    ]
    sdf = np.full(lu.shape, 1e3, dtype=np.float32)
    crown = np.zeros(lu.shape, dtype=np.float32)
    for (pu, pv, ru, rv, is_h) in puffs:
        ux = (lu - pu) / ru
        uy = (lv - pv) / rv
        d_t = (np.abs(ux) ** 2.7 + np.abs(uy) ** 2.7) ** (1.0 / 2.7) - 1.0
        d_t = d_t + (wob * 0.024 + tooth * 0.009)
        sdf = np.minimum(sdf, d_t)
        in_d = np.clip((0.05 - d_t) / 0.16, 0.0, 1.0)
        if is_h:
            sun_f = np.clip(0.58 - 0.44 * ux - 0.62 * uy, 0.0, 1.0)
            crown = np.maximum(crown, in_d * (sun_f ** 1.25))

    lv_base = 0.24 + wob * 0.020
    d_bot = (lv - (lv_base + 0.06)) / 0.26
    sdf = np.maximum(sdf, d_bot)
    edge_w = max(0.030, 2.2 / max(float(ry), 14.0))
    a_c = np.clip((0.0 - sdf) / edge_w + 0.5, 0.0, 1.0)
    a_c = (a_c * a_c * (3.0 - 2.0 * a_c)).astype(np.float32)

    # Unified Rounds 12-15 daylight cumulus palette (warm-cream crowns + flat periwinkle-slate undersides)
    c_rim = np.array([0.954, 0.922, 0.780], dtype=np.float32)
    c_crown = np.array([0.938, 0.914, 0.828], dtype=np.float32)
    c_half = np.array([0.758, 0.798, 0.882], dtype=np.float32)
    c_peri = np.array([0.545, 0.612, 0.778], dtype=np.float32)

    dist_b = (lv_base + 0.06) - lv
    sh_t = np.clip(1.0 - dist_b / 0.36, 0.0, 1.0)
    sh_st = np.clip((sh_t - 0.34) / 0.28, 0.0, 1.0)
    sh_st = sh_st * sh_st * (3.0 - 2.0 * sh_st)
    cw = np.clip((crown - 0.32) / 0.34, 0.0, 1.0)[..., None]
    c_b = c_crown[None, None, :] * (1.0 - cw) + c_rim[None, None, :] * cw
    c_f = c_b * (1.0 - sh_st[..., None]) + c_half[None, None, :] * sh_st[..., None]
    under_deep = np.clip((sh_t - 0.66) / 0.30, 0.0, 1.0)[..., None]
    c_f = c_f * (1.0 - 0.44 * under_deep) + c_peri[None, None, :] * (0.44 * under_deep)
    c_f = np.clip(c_f * (1.0 + 0.015 * tooth[..., None]), 0.04, 0.955).astype(np.float32)

    a_eff = (a_c * float(np.clip(strength, 0.0, 1.0)))[..., None]
    roi = canvas[by0:by1, bx0:bx1]
    canvas[by0:by1, bx0:bx1] = roi * (1.0 - a_eff) + c_f * a_eff


def draw_organic_curved_framing_grass(
    canvas: np.ndarray,
    W: int,
    H: int,
    sky: dict,
    brushes: dict,
    frame_idx: int,
    shot: str = "F5",
    shallow_rim: bool = False,
    b_state: int = 0,
    sample_bilinear_fn=None,
    sakuga_tension: float = 0.0,
):
    """Round 16: Graceful multi-segment curved tapering organic gouache framing grass blades
    for Seq 3 (`sky1_grass` & `sky5_ink`), matching Round 13-14 (`05-05a` / `05-04b`) gouache craft:
      - Replaces straight spiky V-triangles with tangent-continuous 2-segment curved tapering blades
        (lower arching stalk + recurved tapering botanical tip with gentle droop).
      - Strictly on-2s breeze locked (`hold_step = int(frame_idx) // 2`) and anchored to shared
        `terrain_math.terrain_height` for natural meadow undulation & breeze phase coupling.
      - Daylight (`sky1_grass`): warm golden-ochre sunlit rims + deep olive-moss undersides.
      - White-night (`sky5_ink`): deep Prussian-indigo silhouettes + subtle pale-blue/periwinkle
        moonlight rim glints matching `05-05a` `KF #08` (strictly 0 forbidden colors).
    """
    import terrain_math as tm

    amix = float(sky["ambient_mix"])
    is_night = (amix >= 0.45)
    s = float(H) / 540.0

    # On-2s locked breeze time (bit-exact across held pairs 2k, 2k+1)
    hold_step = int(frame_idx) // 2
    t_breeze = float(hold_step) / 12.0
    st_val = float(np.clip(sakuga_tension, 0.0, 1.0))

    if is_night:
        c_deep = np.array([0.058, 0.082, 0.215], dtype=np.float32)  # deep nocturnal Prussian-indigo
        c_mid  = np.array([0.088, 0.122, 0.282], dtype=np.float32)  # rich Prussian-indigo mid silhouette
        c_lit  = np.array([0.132, 0.174, 0.355], dtype=np.float32)  # soft twilight-indigo upper blade
        c_rim  = np.array([0.555, 0.648, 0.882], dtype=np.float32)  # subtle pale-blue/periwinkle moonlight rim
        c_tip  = np.array([0.675, 0.748, 0.922], dtype=np.float32)  # moonlit silver-periwinkle upper-curve glint
    else:
        c_deep = np.array([0.195, 0.285, 0.118], dtype=np.float32)  # deep olive-moss underside
        c_mid  = np.array([0.405, 0.515, 0.178], dtype=np.float32)  # lush sunlit olive-sage midtone
        c_lit  = np.array([0.665, 0.725, 0.245], dtype=np.float32)  # warm backlit sunlit blade
        c_rim  = np.array([0.928, 0.812, 0.365], dtype=np.float32)  # warm golden-ochre sunlit rim
        c_tip  = np.array([0.948, 0.882, 0.495], dtype=np.float32)  # luminous golden-ochre tip catchlight

    if shallow_rim:
        ocx, ocy = 0.500 * W, 0.555 * H
        base_rx, base_ry = 0.565 * W, 0.590 * H
        th_start, th_span = math.radians(-8.0), math.radians(196.0)
    else:
        ocx, ocy = 0.500 * W, 0.465 * H
        base_rx, base_ry = 0.475 * W, 0.485 * H
        th_start, th_span = math.radians(-16.0), math.radians(212.0)

    if st_val > 1e-4:
        base_rx *= (1.0 + 0.055 * st_val)
        base_ry *= (1.0 + 0.055 * st_val)

    def _border_root(cos_t: float, sin_t: float, margin_f: float):
        tx_h = ((W - ocx) / cos_t) if cos_t > 1e-4 else ((-ocx / cos_t) if cos_t < -1e-4 else 1e9)
        ty_h = ((H - ocy) / sin_t) if sin_t > 1e-4 else ((-ocy / sin_t) if sin_t < -1e-4 else 1e9)
        d_r = min(max(tx_h, 10.0), max(ty_h, 10.0)) + margin_f * W
        return ocx + cos_t * d_r, ocy + sin_t * d_r

    flat_v = brushes.get("flat_val")
    sweep_v = brushes.get("sweep_val")
    rng = np.random.default_rng(16160505 if is_night else 16160101)

    tiers = [
        # (n_clumps, n_sub, hw_r_f, hw_t_f, reach_m, body_col, rim_col, tip_col, sag_lo, sag_hi, multi_seg)
        (36, 3, 0.0054, 0.00062, 0.86, c_lit,  c_rim, c_tip, 0.16, 0.27, False),
        (34, 3, 0.0098, 0.00090, 0.95, c_mid,  c_rim, c_tip, 0.18, 0.30, True),
        (30, 2, 0.0155, 0.00130, 1.05, c_deep, c_rim, c_tip, 0.16, 0.28, True),
    ]

    for t_idx, (n_cl, n_sub, hw_rf, hw_tf, reach_m, col_b, col_r, col_t, s_lo, s_hi, use_mseg) in enumerate(tiers):
        for ci in range(n_cl):
            u_c = (ci + float(rng.uniform(0.14, 0.86))) / float(n_cl)
            th_b = th_start + th_span * u_c
            ct_b, st_b = math.cos(th_b), math.sin(th_b)
            rx_r, ry_r = _border_root(ct_b, st_b, float(rng.uniform(0.034, 0.078)))

            # Shared terrain_math.terrain_height coupling for macro meadow contour & breeze phase
            xw_m = ct_b * 3.8
            yw_m = st_b * 3.8
            h_terr = float(tm.terrain_height(xw_m, yw_m))
            terr_mod = 1.0 + float(np.clip(h_terr * 0.08, -0.09, 0.09))

            mod_g = (
                1.00
                - 0.05 * st_b
                + 0.082 * math.cos(4.0 * th_b + 0.55)
                + 0.060 * math.sin(7.0 * th_b - 0.85)
            ) * terr_mod
            if st_b < -0.05:
                mod_g *= (1.0 + 0.15 * min(1.0, (-st_b - 0.05) / 0.30))
            op_rx = base_rx * mod_g
            op_ry = base_ry * mod_g

            x_w = ct_b * 1.35 + st_b * 0.35
            gust = (
                0.34 * math.sin(3.10 * t_breeze - 2.15 * x_w + 0.21 * ci + 0.35 * h_terr)
                + 0.19 * math.cos(4.85 * t_breeze - 3.20 * x_w + 0.70)
            ) * (1.0 + 0.40 * st_val)

            if ct_b > 0.18:
                curve_sgn = -1.0 if ((ci % 5) != 0) else 0.75
            elif ct_b < -0.18:
                curve_sgn = +1.0 if ((ci % 5) != 0) else -0.75
            else:
                curve_sgn = +1.0 if ((ci % 2) == 0) else -1.0

            for bi in range(n_sub):
                fan_off = (bi - 0.5 * (n_sub - 1)) * float(rng.uniform(0.026, 0.055))
                th_i = th_b + fan_off
                len_j = float(rng.uniform(0.84, 1.16))
                tx_0 = ocx + math.cos(th_i) * (op_rx * reach_m * len_j)
                ty_0 = ocy + math.sin(th_i) * (op_ry * reach_m * len_j)
                r_lat = (bi - 0.5 * (n_sub - 1)) * hw_rf * W * 0.88
                x0_b = rx_r - st_b * r_lat
                y0_b = ry_r + ct_b * r_lat

                sw_a = (gust + 0.12 * math.sin(4.1 * t_breeze + 0.4 * bi + 0.18 * ci)) * 0.115
                cs_w, sn_w = math.cos(sw_a), math.sin(sw_a)
                vx_b, vy_b = tx_0 - x0_b, ty_0 - y0_b
                x1_b = x0_b + vx_b * cs_w - vy_b * sn_w
                y1_b = y0_b + vx_b * sn_w + vy_b * cs_w
                L_b = math.hypot(x1_b - x0_b, y1_b - y0_b)
                if L_b < 8.0:
                    continue

                sag_mag = float(rng.uniform(s_lo, s_hi))
                sag_b = (curve_sgn * sag_mag + 0.045 * gust) * L_b
                w_j = float(rng.uniform(0.74, 1.18))
                hw_r = hw_rf * W * w_j
                hw_t = hw_tf * W * float(rng.uniform(0.80, 1.15))

                c_b_j = np.clip(col_b * float(rng.uniform(0.92, 1.08)), 0.042, 0.93).astype(np.float32)
                has_rim = (bi == 0) or ((ci + bi) % 2 == 0)
                rim_c = col_r if has_rim else None
                v_tex = None
                if flat_v is not None and sweep_v is not None:
                    v_tex = flat_v[(ci + bi) % len(flat_v)] if t_idx == 2 else sweep_v[(ci * 3 + bi) % len(sweep_v)]

                if use_mseg and L_b > 28.0 * s:
                    tx_u, ty_u = (x1_b - x0_b) / L_b, (y1_b - y0_b) / L_b
                    nx_u, ny_u = -ty_u, tx_u
                    u_j = 0.58
                    sag_at_j = 4.0 * sag_b * u_j * (1.0 - u_j)
                    xj = x0_b + (x1_b - x0_b) * u_j + nx_u * sag_at_j
                    yj = y0_b + (y1_b - y0_b) * u_j + ny_u * sag_at_j
                    hw_mid = hw_r * 0.46 + hw_t * 0.54
                    _draw_tapered_blade(
                        canvas, x0_b, y0_b, xj, yj, sag_b * 0.34,
                        hw_r, hw_mid, None, c_b_j,
                        col_rim=rim_c, alpha=0.98,
                        val_tex=v_tex, val_strength=(0.038 if is_night else 0.056),
                        sample_bilinear_fn=sample_bilinear_fn,
                    )
                    tip_droop_x = x1_b + nx_u * (curve_sgn * 0.06 * L_b)
                    tip_droop_y = y1_b + ny_u * (curve_sgn * 0.06 * L_b) + (5.5 * s)
                    c_upper = (0.70 * c_b_j + 0.30 * c_lit).astype(np.float32)
                    _draw_tapered_blade(
                        canvas, xj, yj, tip_droop_x, tip_droop_y, sag_b * 0.28,
                        hw_mid * 1.04, hw_t, None, c_upper,
                        col_rim=(col_t if has_rim else col_r), alpha=0.96,
                        val_tex=v_tex, val_strength=(0.036 if is_night else 0.052),
                        sample_bilinear_fn=sample_bilinear_fn,
                    )
                else:
                    _draw_tapered_blade(
                        canvas, x0_b, y0_b, x1_b, y1_b, sag_b,
                        hw_r, hw_t, None, c_b_j,
                        col_rim=rim_c, alpha=0.96,
                        val_tex=v_tex, val_strength=(0.038 if is_night else 0.054),
                        sample_bilinear_fn=sample_bilinear_fn,
                    )


def draw_white_night_bokeh_pollen_and_petals(
    canvas: np.ndarray,
    W: int,
    H: int,
    brushes: dict,
    frame_idx: int,
    draw_curved_stroke_fn,
    strength: float = 0.94,
):
    """Round 16: Soft glowing pale-blue/periwinkle bokeh dabs + delicate curved luminous pollen drifts
    + crisp floating cream-white curved petals for Seq 3 (`sky5_ink`), matching `05-06a` white-night craft.
    Strictly on-2s locked (`hold_step = int(frame_idx) // 2`) and 0 forbidden colors!
    """
    st = float(np.clip(strength, 0.0, 1.0))
    if st <= 1e-4:
        return

    s = float(H) / 540.0
    hold_step = int(frame_idx) // 2
    t = float(hold_step) / 11.0
    sweep_b = brushes["sweep"]

    # 1) Background distant luminous nocturnal specks (0.40x parallax)
    rng_sp = np.random.default_rng(16050601)
    c_bg_speck = np.array([0.555, 0.665, 0.892], dtype=np.float32)
    for si in range(18):
        u_sp = float(rng_sp.uniform(0.06, 0.94))
        v_sp = float(rng_sp.uniform(0.08, 0.76))
        r_sp = float(rng_sp.uniform(1.3, 2.2)) * s
        sx_p = ((u_sp + 0.015 * math.sin(t * 2.4 + si)) % 1.0) * float(W)
        sy_p = ((v_sp - 0.07 * t * (0.8 + 0.2 * (si % 3))) % 0.82) * float(H)
        rbox = int(math.ceil(r_sp * 2.3)) + 1
        y0, y1 = max(0, int(round(sy_p)) - rbox), min(H, int(round(sy_p)) + rbox + 1)
        x0, x1 = max(0, int(round(sx_p)) - rbox), min(W, int(round(sx_p)) + rbox + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy_s, xx_s = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d_s = np.sqrt(((xx_s - sx_p) / max(r_sp, 0.8)) ** 2 + ((yy_s - sy_p) / max(r_sp, 0.8)) ** 2)
        sp_a = np.exp(-((d_s / 1.15) ** 2)) * (0.44 * st)
        patch = canvas[y0:y1, x0:x1]
        patch[:] = patch * (1.0 - sp_a[..., None]) + c_bg_speck[None, None, :] * sp_a[..., None]

    # 2) Delicate curved luminous pale-blue/periwinkle pollen drifts (replacing blocky rectangular smear trails!)
    c_pollen_tail = np.array([0.245, 0.375, 0.715], dtype=np.float32)
    c_pollen_tip  = np.array([0.625, 0.735, 0.932], dtype=np.float32)
    pollen_specs = [
        (0.19, 0.56, 36.0, -0.52,  6.5, 0.16, 0.3),
        (0.32, 0.44, 42.0, -0.38, -7.2, 0.20, 1.1),
        (0.47, 0.60, 48.0, -0.44,  8.0, 0.22, 1.9),
        (0.61, 0.46, 44.0, -0.50, -6.8, 0.19, 2.7),
        (0.75, 0.54, 40.0, -0.42,  7.0, 0.18, 3.5),
        (0.84, 0.38, 34.0, -0.48, -5.8, 0.15, 4.2),
        (0.26, 0.30, 32.0, -0.36,  5.5, 0.14, 5.0),
        (0.54, 0.28, 38.0, -0.40, -6.2, 0.16, 5.8),
        (0.69, 0.32, 34.0, -0.46,  5.8, 0.15, 6.4),
        (0.40, 0.68, 36.0, -0.55, -6.4, 0.18, 7.1),
    ]
    for pi, (xf, yf, plen, ang0, sag0, rise, ph) in enumerate(pollen_specs):
        cx = (xf + 0.026 * math.sin(t * math.pi * 1.15 + ph)) * float(W)
        cy = ((yf - rise * t + 0.08) % 0.78 + 0.06) * float(H)
        ang = ang0 + 0.10 * math.sin(t * 2.2 + ph)
        L_p = plen * s
        x0_p = cx - 0.5 * L_p * math.cos(ang)
        y0_p = cy - 0.5 * L_p * math.sin(ang)
        x1_p = cx + 0.5 * L_p * math.cos(ang)
        y1_p = cy + 0.5 * L_p * math.sin(ang)
        draw_curved_stroke_fn(
            canvas, x0_p, y0_p, x1_p, y1_p,
            sag0 * s, 2.6 * s, sweep_b[pi % len(sweep_b)],
            c_pollen_tail, c_pollen_tip, 0.24 * st, capillary_rim=0.0,
        )
        draw_curved_stroke_fn(
            canvas, cx, cy, x1_p, y1_p,
            sag0 * 0.45 * s, 1.35 * s, sweep_b[(pi + 2) % len(sweep_b)],
            c_pollen_tip, np.array([0.845, 0.885, 0.945], dtype=np.float32), 0.34 * st, capillary_rim=0.0,
        )

    # 3) Midground soft glowing pale-blue/periwinkle bokeh dabs (matching 05-06a luminous motes!)
    c_mote_halo = np.array([0.465, 0.605, 0.905], dtype=np.float32)
    c_mote_mid  = np.array([0.665, 0.772, 0.938], dtype=np.float32)
    c_mote_core = np.array([0.878, 0.906, 0.948], dtype=np.float32)
    mid_motes = [
        (0.18, 0.62, 4.8, 0.16,  0.022, 0.25),
        (0.28, 0.48, 6.2, 0.20, -0.024, 0.95),
        (0.38, 0.60, 7.0, 0.22,  0.028, 1.55),
        (0.49, 0.46, 5.4, 0.19, -0.020, 2.15),
        (0.60, 0.64, 7.6, 0.24,  0.026, 2.85),
        (0.72, 0.50, 6.4, 0.21, -0.025, 3.45),
        (0.82, 0.58, 5.2, 0.17,  0.022, 4.10),
        (0.43, 0.32, 4.6, 0.16, -0.018, 4.75),
        (0.67, 0.34, 5.8, 0.18,  0.020, 5.30),
        (0.31, 0.34, 4.2, 0.15, -0.016, 5.90),
        (0.55, 0.72, 5.6, 0.20,  0.024, 6.40),
        (0.78, 0.36, 4.8, 0.17, -0.020, 7.05),
    ]
    for mi, (xf, yf, rad, rise, sway, ph) in enumerate(mid_motes):
        mx = (xf + sway * math.sin(t * math.pi * 1.3 + ph)) * float(W)
        my = ((yf - rise * t + 0.10) % 0.78 + 0.05) * float(H)
        rm = rad * s
        rbox = int(math.ceil(rm * 2.8)) + 2
        y0, y1 = max(0, int(round(my)) - rbox), min(H, int(round(my)) + rbox + 1)
        x0, x1 = max(0, int(round(mx)) - rbox), min(W, int(round(mx)) + rbox + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy_m, xx_m = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d_m = np.sqrt(((xx_m - mx) / max(rm, 1.0)) ** 2 + ((yy_m - my) / max(rm * 1.10, 1.0)) ** 2)
        halo_a = np.exp(-((d_m / 1.85) ** 2.0)) * (0.34 * st)
        mid_a  = np.exp(-((d_m / 1.08) ** 2.2)) * (0.56 * st)
        core_a = np.clip((0.72 - d_m) / 0.42, 0.0, 1.0) * (0.68 * st)
        patch = canvas[y0:y1, x0:x1]
        patch[:] = patch * (1.0 - halo_a[..., None]) + c_mote_halo[None, None, :] * halo_a[..., None]
        patch[:] = patch * (1.0 - mid_a[..., None]) + c_mote_mid[None, None, :] * mid_a[..., None]
        patch[:] = patch * (1.0 - core_a[..., None]) + c_mote_core[None, None, :] * core_a[..., None]

    # 4) Crisp floating cream-white curved petals (matching 05-06a botanical crescent-oval petals!)
    c_pet_hi    = np.array([0.946, 0.930, 0.878], dtype=np.float32)
    c_pet_under = np.array([0.742, 0.788, 0.892], dtype=np.float32)
    c_pet_halo  = np.array([0.525, 0.655, 0.905], dtype=np.float32)
    petal_anchors = [
        (0.20, 0.36, -24.0, 15.0, 5.0, 0.14),
        (0.34, 0.62,  18.0, 13.2, 4.4, 0.18),
        (0.48, 0.26, -12.0, 16.5, 5.4, 0.15),
        (0.58, 0.68, -30.0, 14.2, 4.8, 0.20),
        (0.73, 0.40,  26.0, 15.6, 5.1, 0.17),
        (0.84, 0.62, -18.0, 12.6, 4.2, 0.16),
        (0.41, 0.50,  14.0, 11.8, 3.9, 0.15),
        (0.65, 0.24, -20.0, 13.6, 4.5, 0.14),
    ]
    for p_idx, (u_pa, v_pa, ang_deg, len_pa, wid_pa, rise_p) in enumerate(petal_anchors):
        px_pa = (u_pa + 0.022 * math.sin(t * 2.6 + p_idx * 1.1)) * float(W)
        py_pa = ((v_pa - rise_p * t + 0.08) % 0.78 + 0.05) * float(H)
        ang_pa = math.radians(ang_deg + 14.0 * math.sin(t * 1.9 + p_idx))
        L_pa = len_pa * s
        W_pa = wid_pa * s
        rad_box = int(math.ceil(L_pa * 1.18)) + 3
        y0, y1 = max(0, int(round(py_pa)) - rad_box), min(H, int(round(py_pa)) + rad_box + 1)
        x0, x1 = max(0, int(round(px_pa)) - rad_box), min(W, int(round(px_pa)) + rad_box + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy_lp, xx_lp = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx_lp = xx_lp - float(px_pa)
        dy_lp = yy_lp - float(py_pa)
        ca_p, sa_p = math.cos(ang_pa), math.sin(ang_pa)
        u_loc = (dx_lp * ca_p + dy_lp * sa_p) / max(0.5 * L_pa, 1.0)
        arch_y = 0.26 * (1.0 - np.clip(u_loc * u_loc, 0.0, 1.5)) * W_pa
        v_loc = (-dx_lp * sa_p + dy_lp * ca_p - arch_y) / max(0.5 * W_pa, 1.0)
        width_env = np.maximum(0.18, 1.0 - 0.58 * (u_loc ** 2) - 0.22 * u_loc)
        dist_pet = np.sqrt((u_loc * 0.96) ** 2 + (v_loc / width_env) ** 2)
        pet_a = np.clip((1.04 - dist_pet) / 0.24, 0.0, 1.0) * (0.88 * st)
        halo_a = np.exp(-((dist_pet / 1.55) ** 2)) * (1.0 - pet_a) * (0.20 * st)
        if not np.any(pet_a > 0.01):
            continue
        under_t = np.clip((v_loc + 0.15) / 1.15, 0.0, 1.0)[..., None]
        pet_col = c_pet_hi[None, None, :] * (1.0 - 0.38 * under_t) + c_pet_under[None, None, :] * (0.38 * under_t)
        patch = canvas[y0:y1, x0:x1]
        patch[:] = patch * (1.0 - halo_a[..., None]) + c_pet_halo[None, None, :] * halo_a[..., None]
        patch[:] = patch * (1.0 - pet_a[..., None]) + pet_col * pet_a[..., None]

    # 5) Foreground perimeter soft out-of-focus bokeh discs (1.80x parallax, matching 05-06a Plane 3!)
    c_bk_glow = np.array([0.435, 0.575, 0.892], dtype=np.float32)
    c_bk_core = np.array([0.675, 0.775, 0.942], dtype=np.float32)
    fg_bokeh = [
        (0.08, 0.24, 13.0, 0.24),
        (0.91, 0.21, 14.0, 0.26),
        (0.11, 0.72, 11.5, 0.22),
        (0.90, 0.70, 12.2, 0.24),
        (0.22, 0.12, 10.5, 0.20),
        (0.79, 0.80, 11.8, 0.22),
    ]
    for bi, (u_bk, v_bk, rad_bk, rise_b) in enumerate(fg_bokeh):
        bx_f = (u_bk + 0.018 * math.cos(t * 2.1 + bi)) * float(W)
        by_f = ((v_bk - rise_b * t + 0.12) % 0.86 + 0.04) * float(H)
        rf = rad_bk * s
        rbox = int(math.ceil(rf * 2.4)) + 2
        y0, y1 = max(0, int(round(by_f)) - rbox), min(H, int(round(by_f)) + rbox + 1)
        x0, x1 = max(0, int(round(bx_f)) - rbox), min(W, int(round(bx_f)) + rbox + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy_f, xx_f = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d_f = np.sqrt(((xx_f - bx_f) / max(rf, 1.0)) ** 2 + ((yy_f - by_f) / max(rf, 1.0)) ** 2)
        bokeh_disc = np.exp(-((d_f / 1.05) ** 2.2)) * (0.24 * st)
        bokeh_halo = np.exp(-((d_f / 1.75) ** 2.0)) * (1.0 - bokeh_disc) * (0.15 * st)
        patch = canvas[y0:y1, x0:x1]
        patch[:] = patch * (1.0 - bokeh_halo[..., None]) + c_bk_glow[None, None, :] * bokeh_halo[..., None]
        patch[:] = patch * (1.0 - bokeh_disc[..., None]) + c_bk_core[None, None, :] * bokeh_disc[..., None]



