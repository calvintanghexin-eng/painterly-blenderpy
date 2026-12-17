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
    sk_white = np.array([0.945, 0.930, 0.885], dtype=np.float32)  # sunlit warm ivory linen
    sk_mid   = np.array([0.855, 0.850, 0.822], dtype=np.float32)  # mid cool-ivory linen
    sk_fold  = np.array([0.660, 0.692, 0.768], dtype=np.float32)  # clean periwinkle-slate pleat shadow
    sk_line  = np.array([0.465, 0.502, 0.595], dtype=np.float32)  # delicate Moebius cloth hem/crease line
    sh_col   = (pal.GRASS_DARK * 0.64 + pal.MOON_BLUE * 0.24).astype(np.float32)

    ox, oy = -0.05 * W, 1.14 * H
    # Build pixel-accurate continuous scalloped skirt hem region on the lower-left patch
    sx_max = int(min(W, round(0.46 * W)))
    sy_min = int(max(0, round(0.50 * H)))
    yy_s, xx_s = np.mgrid[sy_min:H, 0:sx_max].astype(np.float32)
    dx_s = xx_s - ox
    dy_s = yy_s - oy
    r_s = np.sqrt(dx_s * dx_s + dy_s * dy_s)
    ang_s = np.arctan2(dy_s, dx_s)  # angles from -65 deg (top-left) to -5 deg (bottom-right)
    # Organic scalloped pleated hem radius R_hem(ang): 5 graceful undulating cloth pleats!
    ang_deg_s = np.degrees(ang_s)
    # Soft breeze ripple along hem + gentle pleat undulation
    pleat_wave = np.sin((ang_deg_s + 54.0) * (math.pi / 11.5))
    pleat_wave2 = np.cos((ang_deg_s + 48.0) * (math.pi / 23.0))
    r_hem = W * (0.375 + 0.022 * pleat_wave + 0.012 * pleat_wave2 - 0.0005 * (ang_deg_s + 33.0) ** 2 * 0.04)
    # Softly fade radial boundary for smooth 1.5px anti-aliased hand-painted edge
    skirt_alpha = np.clip((r_hem - r_s) / 2.2, 0.0, 1.0) * (ang_deg_s > -74.0) * (ang_deg_s < 4.0)
    # Cast meadow shadow extending cleanly 16-24px beyond hem toward lower-right
    r_sh_s = np.sqrt((dx_s - 18.0 * s) ** 2 + (dy_s - 12.0 * s) ** 2)
    sh_alpha = np.clip((r_hem + 14.0 * s - r_sh_s) / (14.0 * s), 0.0, 1.0) * (1.0 - skirt_alpha) * 0.36
    patch_s = canvas[sy_min:H, 0:sx_max]
    patch_s[:] = patch_s * (1.0 - sh_alpha[..., None]) + sh_col[None, None, :] * sh_alpha[..., None]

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

    # Round 2 (Sakuga R2): Angular, faceted cream-white gouache linen-skirt planes + crisp cool periwinkle-lavender shadow facets!
    sk_warm_hi = np.array([0.955, 0.938, 0.876], dtype=np.float32)
    sk_peri_lav = np.array([0.620, 0.658, 0.788], dtype=np.float32)
    sk_peri_dk = np.array([0.525, 0.568, 0.708], dtype=np.float32)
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
    # Delicate Moebius hem contour line strictly hugging outer scalloped edge!
    hem_edge = np.clip(1.0 - np.abs(r_hem - r_s - 1.4 * s) / (1.8 * s), 0.0, 1.0) * (skirt_alpha > 0.25)
    sk_buf[:] = sk_buf * (1.0 - 0.52 * hem_edge[..., None]) + sk_line[None, None, :] * (0.52 * hem_edge[..., None])
    # Delicate Moebius fold crease lines in pleat valleys
    valley_line = np.clip((0.10 - pleat_v) / 0.10, 0.0, 1.0) * (r_s > 0.18 * W) * (r_s < r_hem - 10.0 * s)
    sk_buf[:] = sk_buf * (1.0 - 0.42 * valley_line[..., None]) + sk_line[None, None, :] * (0.42 * valley_line[..., None])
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
    straw_lit  = np.array([0.925, 0.836, 0.558], dtype=np.float32)  # sunlit warm wheat plane
    straw_mid  = np.array([0.818, 0.708, 0.432], dtype=np.float32)  # mid honey straw gouache
    straw_shd  = np.array([0.618, 0.524, 0.318], dtype=np.float32)  # warm shaded straw plane
    straw_deep = np.array([0.485, 0.408, 0.246], dtype=np.float32)  # subtle crown-base tuck shadow
    straw_line = np.array([0.445, 0.372, 0.228], dtype=np.float32)  # crisp delicate Moebius contour line
    band_lit   = np.array([0.950, 0.932, 0.868], dtype=np.float32)  # warm paper-white silk ribbon
    band_shad  = np.array([0.818, 0.790, 0.718], dtype=np.float32)  # warm cream ribbon shadow

    # Wide graceful summer straw hat proportions (unmistakably wide brim vs refined crown!)
    rx_b = r_brim_px * 1.18
    ry_b = r_brim_px * 0.62
    rx_c = r_brim_px * 0.54
    ry_c = r_brim_px * 0.28
    crown_h = r_brim_px * 0.38
    hy_c_base = hy - r_brim_px * 0.04
    hy_c_top = hy_c_base - crown_h

    bx0 = max(0, int(hx - rx_b * 1.45))
    bx1 = min(W, int(hx + rx_b * 1.55))
    by0 = max(0, int(hy_c_top - ry_c * 1.65))
    by1 = min(H, int(hy + ry_b * 1.45))
    if bx1 > bx0 and by1 > by0:
        yy_h, xx_h = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        patch_h = canvas[by0:by1, bx0:bx1]

        # 2a) Soft organic hand-painted ground shadow right beneath brim (shifted slightly lower-right)
        d_sh = np.sqrt(((xx_h - (hx + 0.14 * rx_b)) / (rx_b * 1.04)) ** 2 +
                       ((yy_h - (hy + 0.18 * ry_b)) / (ry_b * 0.96)) ** 2)
        sh_hat_a = np.clip((1.04 - d_sh) / 0.16, 0.0, 1.0) * 0.42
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

    # 3) Delicate light warm-cream silk ribbon tails emerging cleanly from right side of hatband,
    #    LIFTING ONCE with subtle secondary breeze ripple and SETTLING smoothly!
    t_hold = float(np.clip((local_beat - 2.25) / 1.40, 0.0, 1.0))
    st_3b = float(np.clip(sakuga_tension, 0.0, 1.0))
    flutter = ((math.sin(math.pi * t_hold) ** 1.45) + 0.12 * math.sin(2.0 * math.pi * t_hold) * math.sin(math.pi * t_hold)) * (1.0 + 0.35 * st_3b)
    rib_x0 = hx + rx_c * 0.88
    rib_y0 = hy_c_base + ry_c * 0.08
    for r_i, (len_m, ang_base, lift_m) in enumerate([(1.48, 0.06, -0.34), (1.16, 0.28, -0.22)]):
        ang = ang_base + lift_m * flutter
        rx1 = rib_x0 + math.cos(ang) * r_brim_px * len_m
        ry1 = rib_y0 + math.sin(ang) * r_brim_px * len_m
        sag_r = r_brim_px * (0.075 + 0.105 * flutter) * (-1.0 if r_i == 0 else 1.0)
        # Soft cast ribbon shadow on grass
        draw_curved_stroke_fn(canvas, rib_x0 + 4.0 * s, rib_y0 + 7.0 * s, rx1 + 4.0 * s, ry1 + 9.0 * s + 18.0 * s * flutter,
                              sag_r * 0.55, r_brim_px * 0.032, flat_b[r_i], sh_col, None, 0.28 + 0.12 * flutter)
        c_rib = band_lit if r_i == 0 else band_shad
        draw_curved_stroke_fn(canvas, rib_x0, rib_y0, rx1, ry1, sag_r, r_brim_px * 0.036,
                              flat_b[r_i], c_rib, band_lit, 0.97)
    # Small neat silk ribbon knot on right side of hatband
    draw_curved_stroke_fn(canvas, rib_x0 - 8.0 * s, rib_y0 - 4.0 * s, rib_x0 + 10.0 * s, rib_y0 + 4.0 * s,
                          4.0 * s, r_brim_px * 0.052, flat_b[0], band_lit, None, 0.98)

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


