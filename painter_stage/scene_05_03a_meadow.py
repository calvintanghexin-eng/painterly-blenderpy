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
import numpy as np
import palette as pal


_PAINTERLY_CACHE = {}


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

    # 2) ~450 looser, slightly more abstract expressive gouache grass strokes + ~145 hollow-cradle strokes!
    bg_items = []
    n_strata = 21
    for si in range(n_strata):
        t_s = (si + 0.5) / float(n_strata)
        d_frac = (t_s ** 1.22)
        n_across = int(round(25 - 8 * (d_frac ** 0.7)))
        step_x = (float(W) + 80.0 * s) / float(max(n_across, 1))
        for xi in range(n_across):
            x_root = -40.0 * s + (xi + float(rng.uniform(0.08, 0.92))) * step_x
            xr_cl = int(np.clip(round(x_root), 0, W - 1))
            ry = float(_ridge_y(x_root, W, H))
            y_root = ry + 6.0 * s + d_frac * (float(H) + 34.0 * s - ry) + float(rng.uniform(-11.0, 11.0)) * s
            if y_root < ry + 4.0 * s:
                y_root = ry + 4.0 * s
            u_x = x_root / float(W)
            ay = float(amy_top[xr_cl])

            cl_ph = math.sin((x_root / s) * 0.020 + d_frac * 7.0) + 0.52 * math.cos((x_root / s) * 0.048 - d_frac * 9.5)
            in_bx = 1.0 if x_root < 1090.0 * s else max(0.0, 1.0 - (x_root - 1090.0 * s) / (180.0 * s))
            cradle_w = float(np.clip((y_root - (ay - 155.0 * s)) / (155.0 * s), 0.0, 1.0)) * in_bx
            ao_nest = float(np.clip((y_root - (ay - 68.0 * s)) / (82.0 * s), 0.0, 1.0)) * in_bx

            # Slightly looser & more abstract painterly stroke widths (4.4..10.8px, high broad_drag bristle feel!)
            hw_base = (4.4 + 5.8 * (d_frac ** 1.05)) * float(rng.uniform(0.78, 1.24)) * s
            len_base = (54.0 + 122.0 * (d_frac ** 1.08)) * float(rng.uniform(0.76, 1.32)) * (1.0 + 0.14 * cl_ph) * s

            # Soft wind-laid sweeping flow (upper/mid slope leans gracefully into painterly waves -> upright near Amy!)
            slope_lay = 18.0 * max(0.0, 1.0 - d_frac / 0.68)
            lean_deg = 34.0 + slope_lay + 11.0 * math.sin(u_x * 4.0 + d_frac * 2.8) + 7.5 * cl_ph + float(rng.uniform(-10.0, 10.0))
            if cradle_w > 0.05:
                if x_root < 350.0 * s:
                    lean_deg -= 16.0 * cradle_w
                elif x_root > 860.0 * s:
                    lean_deg += 14.0 * cradle_w
                else:
                    lean_deg += (8.0 if cl_ph >= 0 else -14.0) * cradle_w
                len_base *= (1.0 + 0.18 * cradle_w)
            ang = -0.5 * math.pi + math.radians(lean_deg)
            sag_max = 0.14 + 0.11 * d_frac
            sag_min = 0.06 + 0.06 * d_frac
            sag_ratio = (1.0 if lean_deg >= -5.0 else -1.0) * float(rng.uniform(sag_min, sag_max))

            cloud_sh = math.exp(-(((u_x - 0.28) / 0.25) ** 2 + ((d_frac - 0.42) / 0.24) ** 2))
            sun_hi = math.exp(-(((u_x - 0.62) / 0.30) ** 2 + ((d_frac - 0.22) / 0.20) ** 2))
            sun_rim = math.exp(-(((u_x - 0.48) / 0.38) ** 2 + ((d_frac - 0.60) / 0.16) ** 2))
            # Slightly softer inter-stroke contrast on mid-slope so strokes coalesce into lyrical painterly waves!
            jitter_t = 0.12 if d_frac < 0.55 else 0.16
            tone_v = float(np.clip(
                0.53 + 0.25 * sun_hi + 0.17 * sun_rim - 0.32 * cloud_sh + float(rng.uniform(-jitter_t, jitter_t)),
                0.06, 1.0,
            ))
            root_sh = float(np.clip(0.24 + 0.34 * d_frac + 0.46 * ao_nest + 0.24 * cloud_sh, 0.14, 0.94))
            tip_lit = float(np.clip(tone_v * (1.0 - 0.14 * ao_nest) + 0.12 * (1.0 - d_frac), 0.12, 1.0))

            # Higher broad_drag ratio (~58% mid-slope, ~42% near hollow) -> authentic abstract dry-brush gouache!
            use_broad = (float(rng.random()) < (0.62 if d_frac < 0.55 else 0.44))
            sway_amp = (2.8 + 8.6 * (d_frac ** 1.05)) * float(rng.uniform(0.76, 1.28)) * s
            sway_ph = u_x * 5.4 + d_frac * 4.0 + float(rng.uniform(-0.4, 0.4))
            bg_items.append((
                y_root, 0, x_root, y_root, ang, len_base, hw_base, sag_ratio,
                root_sh, tip_lit, d_frac, sway_amp, sway_ph,
                int(rng.integers(0, 10)), float(rng.uniform(-0.028, 0.028)), use_broad,
            ))

    # 145 lush expressive hollow-cradle brushstrokes wrapping Amy's back, neck & hair
    for ci in range(145):
        x_root = float(rng.uniform(-20.0 * s, W + 25.0 * s))
        xr_cl = int(np.clip(round(x_root), 0, W - 1))
        ay = float(amy_top[xr_cl])
        if x_root < 1070.0 * s:
            y_root = ay + float(rng.uniform(-76.0, 92.0)) * s
        else:
            y_root = float(rng.uniform(410.0 * s, H + 34.0 * s))
        ry = float(_ridge_y(x_root, W, H))
        if y_root < ry + 28.0 * s:
            continue
        d_frac = float(np.clip((y_root - ry) / max(float(H) + 34.0 * s - ry, 1.0), 0.38, 1.0))
        is_shadow_cradle = (ci % 3 == 0)
        hw_base = (float(rng.uniform(6.4, 11.4)) if is_shadow_cradle else float(rng.uniform(4.8, 8.8))) * s
        len_base = float(rng.uniform(92.0, 178.0)) * s
        lean_deg = 28.0 + float(rng.uniform(-20.0, 20.0))
        if x_root > 860.0 * s:
            lean_deg += 14.0
        elif x_root < 260.0 * s:
            lean_deg -= 14.0
        ang = -0.5 * math.pi + math.radians(lean_deg)
        sag_ratio = (1.0 if lean_deg >= -4.0 else -1.0) * float(rng.uniform(0.13, 0.25))
        root_sh = float(rng.uniform(0.74, 0.96)) if is_shadow_cradle else float(rng.uniform(0.42, 0.78))
        tip_lit = float(rng.uniform(0.20, 0.46)) if is_shadow_cradle else float(rng.uniform(0.62, 1.00))
        use_broad = is_shadow_cradle or (float(rng.random()) < 0.45)
        sway_amp = float(rng.uniform(5.4, 9.6)) * s
        sway_ph = (x_root / float(W)) * 5.4 + d_frac * 4.0 + float(rng.uniform(-0.35, 0.35))
        bg_items.append((
            y_root, 0, x_root, y_root, ang, len_base, hw_base, sag_ratio,
            root_sh, tip_lit, d_frac, sway_amp, sway_ph,
            int(rng.integers(0, 10)), float(rng.uniform(-0.028, 0.028)), use_broad,
        ))

    # Hand-painted meadow wildflowers nestled inside the brush layers
    flower_specs = [
        (0.20, 0.09, 9.5), (0.24, 0.13, 11.2), (0.28, 0.08, 8.8), (0.31, 0.16, 12.2),
        (0.14, 0.33, 14.0), (0.18, 0.40, 15.2), (0.26, 0.28, 12.4),
        (0.80, 0.10, 9.2), (0.85, 0.16, 10.8),
        (0.91, 0.56, 15.5), (0.95, 0.63, 16.5),
    ]
    for fi, (fx_u, fd_u, frad) in enumerate(flower_specs):
        fx = fx_u * float(W)
        ry = float(_ridge_y(fx, W, H))
        fy = ry + 16.0 * s + fd_u * (float(H) - ry - 42.0 * s)
        bg_items.append((
            fy + 10.0 * s, 1,
            fx, fy, frad * s, float(rng.uniform(0.0, 2.0 * math.pi)),
            int(fi % 8), fd_u, fx_u * 5.4 + fd_u * 4.0,
        ))

    bg_items.sort(key=lambda it: it[0])

    # 3) ~108 slightly looser, bolder foreground expressive gouache grass strokes IN FRONT OF Amy!
    fg_items = []

    # 3a) Left sweeping foreground cluster (34 expressive painterly blades)
    for li in range(34):
        u_l = float(rng.beta(1.15, 1.50))
        x_root = -35.0 * s + u_l * 0.40 * W
        y_root = float(H) + float(rng.uniform(4.0, 34.0)) * s - (1.0 - u_l) * float(rng.uniform(0.0, 42.0)) * s
        len_max = (335.0 - 155.0 * u_l) * s
        len_base = float(rng.uniform(0.56, 1.08)) * len_max
        hw_base = float(rng.uniform(5.2, 11.2)) * (1.08 - 0.28 * u_l) * s
        lean_deg = 25.0 + 14.0 * (1.0 - u_l) + float(rng.uniform(-11.0, 13.0))
        ang = -0.5 * math.pi + math.radians(lean_deg)
        sag_ratio = float(rng.uniform(0.15, 0.27))
        depth_fg = float(rng.uniform(0.0, 1.0))
        use_broad = (depth_fg < 0.36) or (float(rng.random()) < 0.36)
        sway_amp = float(rng.uniform(6.4, 11.6)) * (len_base / 230.0)
        sway_ph = (x_root / float(W)) * 5.4 + 4.4 + float(rng.uniform(-0.3, 0.3))
        fg_items.append((
            depth_fg, x_root, y_root, ang, len_base, hw_base, sag_ratio,
            sway_amp, sway_ph, int(rng.integers(0, 10)), float(rng.uniform(-0.028, 0.028)), use_broad,
        ))

    # 3b) Lower-center organic foreground tufts wrapping across Amy's lower shirt (32 expressive strokes in 4 clusters)
    for tc in (0.28, 0.42, 0.56, 0.71):
        for _ in range(8):
            u_m = float(np.clip(tc + rng.normal(0.0, 0.048), 0.19, 0.83))
            x_root = u_m * W
            y_root = float(H) + float(rng.uniform(4.0, 28.0)) * s
            is_hero = (float(rng.random()) < 0.28)
            len_base = (float(rng.uniform(170.0, 224.0)) if is_hero else float(rng.uniform(94.0, 166.0))) * s
            max_allow = max(84.0 * s, (y_root - 0.67 * H) / 0.88)
            len_base = min(len_base, max_allow)
            hw_base = (float(rng.uniform(4.8, 8.2)) if is_hero else float(rng.uniform(5.4, 9.4))) * s
            lean_deg = 23.0 + 10.0 * math.sin(u_m * 14.0) + float(rng.uniform(-14.0, 14.0))
            ang = -0.5 * math.pi + math.radians(lean_deg)
            sag_ratio = (1.0 if lean_deg >= -5.0 else -1.0) * float(rng.uniform(0.14, 0.26))
            depth_fg = float(rng.uniform(0.10, 1.0))
            use_broad = (depth_fg < 0.35) or (float(rng.random()) < 0.32)
            sway_amp = float(rng.uniform(5.6, 10.2)) * (len_base / 160.0)
            sway_ph = u_m * 5.4 + 4.6 + float(rng.uniform(-0.3, 0.3))
            fg_items.append((
                depth_fg, x_root, y_root, ang, len_base, hw_base, sag_ratio,
                sway_amp, sway_ph, int(rng.integers(0, 10)), float(rng.uniform(-0.028, 0.028)), use_broad,
            ))

    # 3c) Right sweeping foreground tuft framing Amy's dark hair & sky (42 expressive painterly blades)
    for ri in range(42):
        u_r = float(rng.beta(1.12, 1.55))
        x_root = (float(W) + 36.0 * s) - u_r * 0.30 * W
        y_root = float(H) + float(rng.uniform(4.0, 34.0)) * s - (1.0 - u_r) * float(rng.uniform(0.0, 76.0)) * s
        len_max = (355.0 - 170.0 * u_r) * s
        len_base = float(rng.uniform(0.55, 1.08)) * len_max
        hw_base = float(rng.uniform(5.4, 11.4)) * (1.08 - 0.28 * u_r) * s
        lean_deg = -(14.0 + 16.0 * (1.0 - u_r)) + float(rng.uniform(-13.0, 15.0))
        ang = -0.5 * math.pi + math.radians(lean_deg)
        sag_ratio = -float(rng.uniform(0.13, 0.25))
        depth_fg = float(rng.uniform(0.12, 1.0))
        use_broad = (depth_fg < 0.36) or (float(rng.random()) < 0.36)
        sway_amp = float(rng.uniform(6.8, 12.2)) * (len_base / 245.0)
        sway_ph = (x_root / float(W)) * 5.4 + 4.3 + float(rng.uniform(-0.3, 0.3))
        fg_items.append((
            depth_fg, x_root, y_root, ang, len_base, hw_base, sag_ratio,
            sway_amp, sway_ph, int(rng.integers(0, 10)), float(rng.uniform(-0.028, 0.028)), use_broad,
        ))

    fg_items.sort(key=lambda it: it[0])
    _PAINTERLY_CACHE[cache_key] = (rib_strokes, bg_items, fg_items)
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

    c_lit = np.clip(sky["cloud_light"].astype(np.float32) * 0.85 + np.array([0.96, 0.935, 0.84], dtype=np.float32) * 0.15, 0.04, 0.955).astype(np.float32)
    c_crown = np.array([0.955, 0.932, 0.838], dtype=np.float32)
    c_shd = np.clip(sky["cloud_dark"].astype(np.float32) * 0.78 + np.array([0.52, 0.60, 0.78], dtype=np.float32) * 0.22, 0.04, 0.92).astype(np.float32)

    def _draw_gouache_cloud(strokes_spec, seed_c, dx_shift):
        for idx_c, (x0, y0, x1, y1, sag_c, hw_c, use_br) in enumerate(strokes_spec):
            bi = (idx_c + seed_c) % len(cld_b)
            b_m = brd_b[bi] if use_br else cld_b[bi]
            v_m = brd_v[bi] if use_br else cld_v[bi]
            draw_curved_stroke(
                canvas, x0 * s + dx_shift + 10.0 * s, y0 * s + 15.0 * s, x1 * s + dx_shift + 14.0 * s, y1 * s + 13.0 * s,
                sag_c * s, hw_c * s * 0.92, b_m, c_shd, None, 0.84,
                val_mod_tex=v_m, val_strength=0.042,
            )
        for idx_c, (x0, y0, x1, y1, sag_c, hw_c, use_br) in enumerate(strokes_spec):
            bi = (idx_c + seed_c + 3) % len(cld_b)
            b_m = brd_b[bi] if use_br else cld_b[bi]
            v_m = brd_v[bi] if use_br else cld_v[bi]
            draw_curved_stroke(
                canvas, x0 * s + dx_shift, y0 * s, x1 * s + dx_shift, y1 * s, sag_c * s, hw_c * s, b_m, c_lit, None, 0.95,
                val_mod_tex=v_m, val_strength=0.036,
            )
        # Warm sunlit impasto cumulus crown catchlights on upper-left edges
        for idx_c, (x0, y0, x1, y1, sag_c, hw_c, _) in enumerate(strokes_spec[:2]):
            bi = (idx_c + seed_c + 5) % len(cld_b)
            draw_curved_stroke(
                canvas, x0 * s + dx_shift - 4.0 * s, y0 * s - 7.0 * s, (0.35 * x0 + 0.65 * x1) * s + dx_shift, (0.35 * y0 + 0.65 * y1) * s - 6.0 * s,
                sag_c * 0.7 * s, hw_c * 0.56 * s, cld_b[bi], c_crown, None, 0.88,
                val_mod_tex=(cld_v[bi] if cld_v is not None else None), val_strength=0.040,
            )

    # Clouds glide gently rightward (+cloud_dx) on the calm lingering summer high-altitude wind!
    _draw_gouache_cloud([
        ( -26.0,  94.0, 258.0,  76.0, -10.0, 28.0, False),
        (  30.0,  62.0, 238.0,  52.0, -12.0, 26.0, False),
        (  88.0, 108.0, 338.0,  96.0,  -8.0, 20.0, True),
        (   4.0, 114.0, 222.0, 104.0,  -6.0, 18.0, True),
    ], seed_c=1, dx_shift=cloud_dx)

    _draw_gouache_cloud([
        ( 855.0, 134.0, 1285.0,  92.0, -14.0, 32.0, False),
        ( 925.0,  96.0, 1270.0,  64.0, -16.0, 30.0, False),
        (1010.0,  66.0, 1245.0,  46.0, -10.0, 24.0, False),
        ( 810.0, 152.0, 1175.0, 122.0,  -8.0, 20.0, True),
    ], seed_c=5, dx_shift=cloud_dx * 0.85)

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
                           sky: dict, brushes: dict, draw_curved_stroke):
    """Clean, minimal Moebius Cel shading for the 3D Amy placeholder + soft hollow contact shadow."""
    H, W, _ = canvas.shape
    s = float(H) / 720.0
    ys, xs = np.where(char_mask)
    if len(xs) < 20:
        return
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)

    sh_col = (pal.GRASS_DARK * 0.48 + pal.MOON_BLUE * 0.24).astype(np.float32)
    pad = int(round(18 * s))
    sy0, sy1 = max(0, by0 - pad), min(H, by1 + pad)
    sx0, sx1 = max(0, bx0 - pad), min(W, bx1 + pad)
    sub_m = char_mask[sy0:sy1, sx0:sx1]
    dil = np.zeros_like(sub_m, dtype=np.float32)
    dy_s = int(round(5 * s))
    dx_s = int(round(4 * s))
    for dy in (-2 * dy_s, -dy_s, 0, dy_s, 2 * dy_s):
        for dx in (-2 * dx_s, -dx_s, 0, dx_s, 2 * dx_s):
            r0 = max(0, -dy); r1 = sub_m.shape[0] - max(0, dy)
            c0 = max(0, -dx); c1 = sub_m.shape[1] - max(0, dx)
            dr0 = max(0, dy); dr1 = sub_m.shape[0] - max(0, -dy)
            dc0 = max(0, dx); dc1 = sub_m.shape[1] - max(0, -dx)
            if r1 > r0 and c1 > c0:
                dil[dr0:dr1, dc0:dc1] += sub_m[r0:r1, c0:c1].astype(np.float32)
    dil = np.clip(dil / 16.0, 0.0, 1.0)
    sh_a = dil * (~sub_m).astype(np.float32) * 0.44
    if np.any(sh_a > 0.01):
        patch = canvas[sy0:sy1, sx0:sx1]
        patch[:] = patch * (1.0 - sh_a[..., None]) + sh_col[None, None, :] * sh_a[..., None]

    sub_rgb = base_rgb[by0:by1, bx0:bx1].astype(np.float32)
    local_m = char_mask[by0:by1, bx0:bx1]
    r_c, g_c, b_c = sub_rgb[..., 0], sub_rgb[..., 1], sub_rgb[..., 2]
    lum_c = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
    lum_s = lum_c.copy()
    n_blur = int(round(5 * s * s))
    for _ in range(n_blur):
        p = np.pad(lum_s, 1, mode="edge")
        lum_s = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
                 + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
                 + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0

    yy_l, xx_l = np.mgrid[0:bh, 0:bw].astype(np.float32)
    fx_l = xx_l / max(float(bw), 1.0)
    fy_l = yy_l / max(float(bh), 1.0)
    warm_exc = r_c - b_c

    is_hair = local_m & (fx_l > 0.72) & (lum_c < 0.24)
    is_skin = local_m & (~is_hair) & (fx_l > 0.56) & ((r_c - g_c) > 0.018) & (warm_exc > 0.030) & (lum_c < 0.88)
    is_skin = is_skin | (local_m & (~is_hair) & (fx_l > 0.72) & (fy_l < 0.74) & (lum_c > 0.26) & (lum_c < 0.72))
    is_shirt = local_m & (~is_hair) & (~is_skin)

    shirt_lit = np.array([0.942, 0.930, 0.896], dtype=np.float32)
    shirt_mid = np.array([0.862, 0.872, 0.892], dtype=np.float32)
    shirt_shd = np.array([0.748, 0.780, 0.838], dtype=np.float32)
    skin_lit  = np.array([0.910, 0.832, 0.774], dtype=np.float32)
    skin_shd  = np.array([0.805, 0.722, 0.672], dtype=np.float32)
    hair_lit  = np.array([0.235, 0.268, 0.360], dtype=np.float32)
    hair_dk   = np.array([0.165, 0.195, 0.285], dtype=np.float32)

    char_buf = sub_rgb.copy()
    if np.any(is_shirt):
        sv = lum_s * 0.86 + (1.0 - fy_l) * 0.14 + 0.03 * np.sin(fx_l * 11.0 + fy_l * 4.0)
        t_hi = np.clip((sv - 0.66) / 0.10, 0.0, 1.0)[..., None]
        t_lo = np.clip((sv - 0.48) / 0.12, 0.0, 1.0)[..., None]
        sc = shirt_shd * (1.0 - t_lo) + shirt_mid * (t_lo * (1.0 - t_hi)) + shirt_lit * (t_lo * t_hi)
        char_buf[is_shirt] = sc[is_shirt]
    if np.any(is_skin):
        char_buf[is_skin] = np.where((lum_s[is_skin] > 0.60)[:, None], skin_lit, skin_shd)
    if np.any(is_hair):
        char_buf[is_hair] = np.where((lum_s[is_hair] > 0.14)[:, None], hair_lit, hair_dk)

    bounce = np.clip((fy_l - 0.56) / 0.44, 0.0, 1.0) * 0.07
    g_bounce = np.array([0.74, 0.80, 0.46], dtype=np.float32)
    char_buf[is_shirt] = char_buf[is_shirt] * (1.0 - bounce[is_shirt, None]) + g_bounce[None, :] * bounce[is_shirt, None]

    inner_m = local_m.copy()
    for dy_e, dx_e in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        tmp = np.zeros_like(local_m, dtype=bool)
        r0 = max(0, -dy_e); r1 = bh - max(0, dy_e)
        c0 = max(0, -dx_e); c1 = bw - max(0, dx_e)
        dr0 = max(0, dy_e); dr1 = bh - max(0, -dy_e)
        dc0 = max(0, dx_e); dc1 = bw - max(0, -dx_e)
        tmp[dr0:dr1, dc0:dc1] = local_m[r0:r1, c0:c1]
        inner_m &= tmp
    edge_1 = local_m & (~inner_m)
    dst = canvas[by0:by1, bx0:bx1]
    dst[inner_m] = char_buf[inner_m]
    dst[edge_1] = dst[edge_1] * 0.35 + char_buf[edge_1] * 0.65


def _draw_hero_8fps_gouache_petal(canvas: np.ndarray, W: int, H: int, brushes: dict, step_8fps: int, draw_stamp):
    """Draw the hero floating white petal using REAL hand-painted gouache brush (brushes["petal"])
    at STRICT 8fps (on 3s!) with non-linear aerodynamic S-curve flutter & rocking tilt!
    """
    s = float(H) / 720.0
    p_step = max(0, min(7, int(step_8fps)))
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


def render_05_03a_canvas(W: int, H: int, base_rgb: np.ndarray, obj_id: np.ndarray, depth: np.ndarray,
                         sky: dict, brushes: dict, f24: int, draw_curved_stroke, draw_stamp) -> np.ndarray:
    """Render full native canvas (720p or 1080p) for 05-03a at unified serene 8fps (on 3s):
      - Slowly rightward-drifting hog-bristle gouache clouds (+2.8*s px per 8fps step)
      - Slightly looser, more painterly abstract 360-deg wrap-around grass brushwork (8fps breathing)
      - Hand-painted gouache white petal floating along non-linear aerodynamic S-curve (8fps)
    """
    s = float(H) / 720.0
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    char_mask = (obj_id == 9)
    amy_top = _compute_amy_top_profile(char_mask)

    # Unified 8fps (on 3s) clock for grass breathing, gentle rightward cloud drift & floating petal!
    step_8fps = max(0, min(7, (int(f24) - 132) // 3))
    t_8fps = float(step_8fps) / 8.0        # 0.000 .. 0.875s
    cloud_dx = float(step_8fps) * 2.8 * s  # gentle calm rightward drift (~+19.6*s px total across 1.0s!)

    # Layer 1: Unified dry-brush gouache sky + gently rightward-drifting hog-bristle clouds
    _paint_painterly_sky_and_clouds(canvas, W, H, sky, brushes, amy_top, cloud_dx, draw_curved_stroke)

    rib_strokes, bg_items, fg_items = _build_painterly_meadow_data(W, H, amy_top)

    g_deep = (pal.GRASS_DARK * 0.64 + pal.MOON_BLUE * 0.18).astype(np.float32)
    g_dk   = (pal.GRASS_DARK * 0.88 + pal.MOON_BLUE * 0.10).astype(np.float32)
    g_mid  = pal.GRASS_MID.astype(np.float32)
    g_lit  = pal.GRASS_BRIGHT.astype(np.float32)
    g_sun  = np.clip(pal.GRASS_BRIGHT * 1.07 + np.array([0.04, 0.02, -0.02], np.float32), 0.05, 0.95).astype(np.float32)
    fl_w   = pal.FLOWER_WHITE.astype(np.float32)
    fl_c   = pal.FLOWER_CORE.astype(np.float32)

    sw_b = brushes["sweep"]
    sw_v = brushes.get("sweep_val")
    br_b = brushes.get("broad_drag", sw_b)
    br_v = brushes.get("broad_drag_val", sw_v)
    fp_b = brushes["flower_petal"]
    fc_b = brushes["flower_core"]

    # Layer 2A: Sweeping hog-bristle hillside foundation strokes (8fps multi-harmonic breeze + warm/cool temperature shift!)
    for (_, xc, yc, ang, L, hw, sag, tone, d_f, b_idx, c_jit) in rib_strokes:
        ph_r = (xc / float(W)) * 5.2 + d_f * 3.8
        sw_r = (2.0 + 4.4 * d_f) * s * (0.72 * math.sin(t_8fps * 4.4 + ph_r) + 0.34 * math.sin(t_8fps * 7.6 + ph_r * 1.35 - 0.5))
        ux, uy = math.cos(ang), math.sin(ang)
        x0 = xc - 0.5 * L * ux
        y0 = yc - 0.5 * L * uy
        x1 = xc + 0.5 * L * ux + sw_r
        y1 = yc + 0.5 * L * uy
        if tone < 0.36:
            kt = tone / 0.36
            col = g_deep * (1.0 - kt) + g_dk * kt
        elif tone < 0.72:
            kt = (tone - 0.36) / 0.36
            col = g_dk * (1.0 - kt) + g_mid * kt
        else:
            kt = (tone - 0.72) / 0.28
            col = g_mid * (1.0 - kt) + g_lit * kt
        dv_r = (tone - 0.50) * 0.14 + c_jit * 1.6
        col = pal.apply_painterly_temp_shift(col, dv_r, temp_strength=0.46, min_val=0.04, max_val=0.95)
        draw_curved_stroke(
            canvas, x0, y0, x1, y1, sag, hw, br_b[b_idx], col, None, 0.82,
            val_mod_tex=(br_v[b_idx] if br_v is not None else None), val_strength=0.078,
        )

    # Layer 2B: ~595 looser expressive painterly grass strokes & wildflowers wrapping 360 deg around Amy (8fps!)
    for it in bg_items:
        if it[1] == 0:
            (_, _, x0, y0, ang, L, hw, sag_r, root_sh, tip_lit, d_frac, sway_a, sway_ph, b_idx, c_jit, use_br) = it
            sway_dx = sway_a * (0.72 * math.sin(t_8fps * 4.6 + sway_ph) + 0.34 * math.sin(t_8fps * 7.8 + sway_ph * 1.4 - 0.6))
            sway_dy = abs(sway_dx) * 0.14
            x1 = x0 + math.cos(ang) * L + sway_dx
            y1 = y0 + math.sin(ang) * L + sway_dy
            sag = sag_r * L + 0.22 * sway_dx

            c0 = g_mid * (1.0 - root_sh) + (g_dk * 0.52 + g_deep * 0.48) * root_sh
            if tip_lit > 0.60:
                kt = (tip_lit - 0.60) / 0.40
                c1 = g_lit * (1.0 - 0.60 * kt) + g_sun * (0.60 * kt)
            else:
                kt = tip_lit / 0.60
                c1 = g_dk * (1.0 - kt) + g_mid * kt
            haze = max(0.0, 1.0 - d_frac / 0.22) * 0.16
            if haze > 0.005:
                c0 = c0 * (1.0 - haze) + pal.GRASS_FAR * haze
                c1 = c1 * (1.0 - haze) + (pal.GRASS_BRIGHT * 0.68 + sky["horizon"] * 0.32) * haze
            c0 = pal.apply_painterly_temp_shift(c0, -0.055 * root_sh + c_jit, temp_strength=0.44, min_val=0.04, max_val=0.95)
            c1 = pal.apply_painterly_temp_shift(c1, 0.075 * (tip_lit - 0.45) + c_jit, temp_strength=0.50, min_val=0.04, max_val=0.955)

            b_tex = br_b[b_idx] if use_br else sw_b[b_idx]
            v_tex = (br_v[b_idx] if br_v is not None else None) if use_br else (sw_v[b_idx] if sw_v is not None else None)
            draw_curved_stroke(
                canvas, x0, y0, x1, y1, sag, hw, b_tex, c0, c1, 0.88 + 0.08 * d_frac,
                val_mod_tex=v_tex, val_strength=0.074,
            )
        else:
            (_, _, fx, fy, frad, fang, fbi, fd_u, fph) = it
            sw_f = (1.6 + 4.4 * fd_u) * s * (0.72 * math.sin(t_8fps * 4.6 + fph) + 0.34 * math.sin(t_8fps * 7.8 + fph * 1.4 - 0.6))
            f_col = (fl_w * (1.0 - 0.10 * (1.0 - fd_u)) + sky["horizon"] * (0.10 * (1.0 - fd_u))).astype(np.float32)
            draw_stamp(canvas, fx + sw_f, fy, frad, frad * 0.88, fang, fp_b[fbi], f_col, alpha_scale=0.94)
            draw_stamp(canvas, fx + sw_f, fy, frad * 0.34, frad * 0.32, fang, fc_b[fbi], fl_c, alpha_scale=0.95)

    # Layer 3: Clean minimal Amy placeholder nestled inside the shadowed painterly hollow
    _paint_amy_placeholder(canvas, base_rgb, char_mask, sky, brushes, draw_curved_stroke)

    # Layer 4: ~108 looser expressive foreground gouache blades IN FRONT OF Amy (8fps multi-harmonic + impasto catchlights!)
    for fg_i, (depth_fg, x0, y0, ang, L, hw, sag_r, sway_a, sway_ph, b_idx, c_jit, use_br) in enumerate(fg_items):
        sway_dx = sway_a * (0.72 * math.sin(t_8fps * 4.6 + sway_ph) + 0.34 * math.sin(t_8fps * 7.8 + sway_ph * 1.4 - 0.6))
        sway_dy = abs(sway_dx) * 0.16
        x1 = x0 + math.cos(ang) * L + sway_dx
        y1 = y0 + math.sin(ang) * L + sway_dy
        sag = sag_r * L + 0.24 * sway_dx

        if depth_fg < 0.34:
            c0 = g_deep
            c1 = g_dk * 0.42 + g_mid * 0.58
        elif depth_fg < 0.70:
            c0 = g_dk
            c1 = g_mid * 0.30 + g_lit * 0.70
        else:
            c0 = g_dk * 0.56 + g_mid * 0.44
            c1 = g_lit * 0.32 + g_sun * 0.68
        c0 = pal.apply_painterly_temp_shift(c0, -0.05 + c_jit, temp_strength=0.48, min_val=0.04, max_val=0.95)
        c1 = pal.apply_painterly_temp_shift(c1, 0.065 * depth_fg + c_jit, temp_strength=0.52, min_val=0.04, max_val=0.955)

        b_tex = br_b[b_idx] if use_br else sw_b[b_idx]
        v_tex = (br_v[b_idx] if br_v is not None else None) if use_br else (sw_v[b_idx] if sw_v is not None else None)
        draw_curved_stroke(
            canvas, x0, y0, x1, y1, sag, hw, b_tex, c0, c1, 0.95,
            val_mod_tex=v_tex, val_strength=0.076,
        )
        # Focused sunlit golden-cream impasto catchlight dab along upper 38% of hero sunlit foreground blades
        if depth_fg >= 0.74 and (fg_i % 3 == 0):
            hx0 = x0 + 0.58 * (x1 - x0)
            hy0 = y0 + 0.58 * (y1 - y0)
            c_rim_imp = np.array([0.932, 0.896, 0.615], dtype=np.float32)
            draw_curved_stroke(
                canvas, hx0, hy0, x1, y1, sag * 0.32, hw * 0.46, sw_b[b_idx], c1, c_rim_imp, 0.86,
                val_mod_tex=(sw_v[b_idx] if sw_v is not None else None), val_strength=0.06,
            )

    # Layer 5: Hero hand-painted gouache white petal — STRICT 8fps (on 3s!) non-linear aerodynamic flutter!
    _draw_hero_8fps_gouache_petal(canvas, W, H, brushes, step_8fps, draw_stamp)

    return canvas
