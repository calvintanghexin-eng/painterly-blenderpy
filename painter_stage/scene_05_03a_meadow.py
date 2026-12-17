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

    # Hand-painted meadow wildflowers nestled inside the brush layers (rich scattered clusters!)
    flower_specs = [
        (0.08, 0.22, 10.5), (0.12, 0.16, 9.2), (0.17, 0.11, 9.5), (0.20, 0.09, 9.5),
        (0.24, 0.13, 11.2), (0.28, 0.08, 8.8), (0.31, 0.16, 12.2), (0.35, 0.24, 11.5),
        (0.14, 0.33, 14.0), (0.18, 0.40, 15.2), (0.22, 0.46, 13.0), (0.26, 0.28, 12.4),
        (0.42, 0.19, 10.2), (0.48, 0.14, 9.6), (0.55, 0.22, 11.0), (0.64, 0.18, 10.4),
        (0.74, 0.14, 9.8), (0.80, 0.10, 9.2), (0.85, 0.16, 10.8), (0.89, 0.28, 12.4),
        (0.83, 0.42, 13.8), (0.91, 0.56, 15.5), (0.95, 0.63, 16.5), (0.78, 0.62, 13.2),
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

    # 3) Round 20: Towering, heavy-weight foreground arching grass stalks breaking boldly into the cerulean sky
    #    on BOTH left and right flanks + lush mid-dress foreground blades nestling Amy deeply in the meadow!
    fg_items = []

    # 3a-hero) Towering left-flank arching grass stalks rising high into the cerulean sky (y_tip ~ 0.06..0.34*H!)
    for lhi in range(22):
        u_lh = float(rng.beta(0.95, 1.85)) * 0.27
        x_root = -32.0 * s + u_lh * float(W)
        y_root = float(H) + float(rng.uniform(8.0, 36.0)) * s - (0.27 - u_lh) * float(rng.uniform(0.0, 48.0)) * s
        # Tall, bold arching stalks breaking cleanly across the horizon into the cerulean sky
        len_base = float(rng.uniform(440.0, 665.0)) * (1.06 - 1.15 * u_lh) * s
        hw_base = float(rng.uniform(11.5, 21.5)) * (1.08 - 0.90 * u_lh) * s
        lean_deg = 16.0 + 18.0 * (1.0 - u_lh / 0.27) + float(rng.uniform(-7.0, 10.0))
        ang = -0.5 * math.pi + math.radians(lean_deg)
        sag_ratio = float(rng.uniform(0.18, 0.30))
        depth_fg = float(rng.uniform(0.55, 1.0))
        use_broad = (lhi % 2 == 0)
        sway_amp = float(rng.uniform(14.0, 24.0)) * (len_base / 520.0)
        sway_ph = (x_root / float(W)) * 5.8 + 4.1 + float(rng.uniform(-0.25, 0.25))
        fg_items.append((
            depth_fg, x_root, y_root, ang, len_base, hw_base, sag_ratio,
            sway_amp, sway_ph, int(rng.integers(0, 10)), float(rng.uniform(-0.025, 0.025)), use_broad,
        ))

    # 3a) Left sweeping foreground cluster (38 bold painterly blades)
    for li in range(38):
        u_l = float(rng.beta(1.15, 1.50))
        x_root = -35.0 * s + u_l * 0.42 * W
        y_root = float(H) + float(rng.uniform(4.0, 34.0)) * s - (1.0 - u_l) * float(rng.uniform(0.0, 46.0)) * s
        len_max = (395.0 - 160.0 * u_l) * s
        len_base = float(rng.uniform(0.60, 1.12)) * len_max
        hw_base = float(rng.uniform(7.0, 14.5)) * (1.08 - 0.28 * u_l) * s
        lean_deg = 24.0 + 15.0 * (1.0 - u_l) + float(rng.uniform(-11.0, 13.0))
        ang = -0.5 * math.pi + math.radians(lean_deg)
        sag_ratio = float(rng.uniform(0.16, 0.28))
        depth_fg = float(rng.uniform(0.0, 0.92))
        use_broad = (depth_fg < 0.42) or (float(rng.random()) < 0.42)
        sway_amp = float(rng.uniform(8.0, 14.5)) * (len_base / 240.0)
        sway_ph = (x_root / float(W)) * 5.8 + 4.4 + float(rng.uniform(-0.3, 0.3))
        fg_items.append((
            depth_fg, x_root, y_root, ang, len_base, hw_base, sag_ratio,
            sway_amp, sway_ph, int(rng.integers(0, 10)), float(rng.uniform(-0.028, 0.028)), use_broad,
        ))

    # 3b) Lower-center & mid-dress lush curved foreground grass blades deeply overlapping Amy's white dress
    #     (nestling her genuinely inside the tall meadow while keeping her face/cheek 100% clear!)
    for tc in (0.15, 0.22, 0.29, 0.36, 0.43, 0.49):
        for bi_c in range(11):
            u_m = float(np.clip(tc + rng.normal(0.0, 0.032), 0.12, 0.515))
            x_root = u_m * W
            y_root = float(H) + float(rng.uniform(4.0, 26.0)) * s
            is_hero = (bi_c % 3 == 0)
            len_base = (float(rng.uniform(230.0, 325.0)) if is_hero else float(rng.uniform(140.0, 240.0))) * s
            # Reach gracefully across lower & mid white dress (up to ~0.54*H), keeping cheek/face strictly clear
            y_cap = 0.54 * H if u_m < 0.44 else 0.82 * H
            max_allow = max(95.0 * s, (y_root - y_cap) / 0.86)
            len_base = min(len_base, max_allow)
            hw_base = (float(rng.uniform(6.2, 11.2)) if is_hero else float(rng.uniform(6.0, 11.8))) * s
            lean_deg = (18.0 if u_m < 0.44 else 4.0) + 7.0 * math.sin(u_m * 13.0) + float(rng.uniform(-12.0, 8.0))
            ang = -0.5 * math.pi + math.radians(lean_deg)
            sag_ratio = (1.0 if lean_deg >= -5.0 else -1.0) * float(rng.uniform(0.16, 0.28))
            depth_fg = float(rng.uniform(0.12, 1.0))
            use_broad = (depth_fg < 0.38) or (float(rng.random()) < 0.32)
            sway_amp = float(rng.uniform(7.2, 12.8)) * (len_base / 185.0)
            sway_ph = u_m * 5.8 + 4.6 + float(rng.uniform(-0.3, 0.3))
            fg_items.append((
                depth_fg, x_root, y_root, ang, len_base, hw_base, sag_ratio,
                sway_amp, sway_ph, int(rng.integers(0, 10)), float(rng.uniform(-0.028, 0.028)), use_broad,
            ))

    # 3c-hero) Towering right-flank arching grass stalks rising high into the cerulean sky (strictly right of face!)
    for rhi in range(20):
        u_rh = float(rng.beta(0.95, 1.85)) * 0.16
        x_root = (float(W) + 34.0 * s) - u_rh * float(W)
        y_root = float(H) + float(rng.uniform(8.0, 36.0)) * s - (0.16 - u_rh) * float(rng.uniform(0.0, 56.0)) * s
        # Towering arching stalks breaking cleanly across horizon into sky while staying 100% clear of Amy's cheek
        len_base = float(rng.uniform(430.0, 640.0)) * (1.05 - 1.05 * u_rh) * s
        hw_base = float(rng.uniform(11.0, 20.0)) * (1.06 - 0.85 * u_rh) * s
        lean_deg = -(5.5 + 9.5 * (1.0 - u_rh / 0.16)) + float(rng.uniform(-5.5, 5.5))
        ang = -0.5 * math.pi + math.radians(lean_deg)
        sag_ratio = -float(rng.uniform(0.14, 0.24))
        depth_fg = float(rng.uniform(0.55, 1.0))
        use_broad = (rhi % 2 == 0)
        sway_amp = float(rng.uniform(13.5, 23.0)) * (len_base / 520.0)
        sway_ph = (x_root / float(W)) * 5.8 + 4.2 + float(rng.uniform(-0.25, 0.25))
        fg_items.append((
            depth_fg, x_root, y_root, ang, len_base, hw_base, sag_ratio,
            sway_amp, sway_ph, int(rng.integers(0, 10)), float(rng.uniform(-0.025, 0.025)), use_broad,
        ))

    # 3c) Right sweeping foreground tuft framing & partially overlapping Amy's dark hair (54 bold curved blades)
    for ri in range(54):
        u_r = float(rng.beta(1.08, 1.45))
        x_root = (float(W) + 34.0 * s) - u_r * 0.175 * W
        y_root = float(H) + float(rng.uniform(4.0, 32.0)) * s - (1.0 - u_r) * float(rng.uniform(0.0, 68.0)) * s
        len_max = (375.0 - 150.0 * u_r) * s
        len_base = float(rng.uniform(0.58, 1.10)) * len_max
        hw_base = float(rng.uniform(6.6, 13.8)) * (1.06 - 0.24 * u_r) * s
        # Curve gracefully across Amy's dark hair on the right while keeping her sunlit face/cheek 100% clear
        lean_deg = -(4.5 + 8.5 * (1.0 - u_r)) + float(rng.uniform(-7.0, 7.0))
        ang = -0.5 * math.pi + math.radians(lean_deg)
        sag_ratio = -float(rng.uniform(0.15, 0.26))
        depth_fg = float(rng.uniform(0.12, 0.92))
        use_broad = (depth_fg < 0.38) or (float(rng.random()) < 0.34)
        sway_amp = float(rng.uniform(8.2, 14.5)) * (len_base / 245.0)
        sway_ph = (x_root / float(W)) * 5.8 + 4.3 + float(rng.uniform(-0.3, 0.3))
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
    """Render full native canvas (720p or 1080p) for 05-03a at unified serene 8fps (on 3s):
      - Slowly rightward-drifting hog-bristle gouache clouds (+2.8*s px per 8fps step)
      - Slightly looser, more painterly abstract 360-deg wrap-around grass brushwork (8fps breathing)
      - Hand-painted gouache white petal floating along non-linear aerodynamic S-curve (8fps)
    """
    s = float(H) / 720.0
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    char_mask = (obj_id == 9)
    amy_top = _compute_amy_top_profile(char_mask)

    # Round 7 (Cut 2: 05-02 -> 05-03a): Upgrade first 6 arrival frames (local_f = 0..5, f24=132..137)
    # to on-2s (12fps) wind-gust follow-through settle (arr_hold = 0, 1, 2 -> f24=132..133, 134..135, 136..137,
    # keeping f24=132 == f24=133 bit-exact!) before relaxing smoothly into the calm 8fps (on-3s) breeze at f24 >= 138!
    local_f = max(0, int(f24) - 132)
    step_8fps = max(0, min(7, local_f // 3))
    if local_f < 6:
        arr_hold = local_f // 2  # 0 (132-133), 1 (134-135), 2 (136-137)
        t_8fps = float(arr_hold * 2) / 24.0  # 0.000, 0.0833, 0.1667 -> meets 0.250s seamlessly at f24=138!
        gust_settle = 1.00 if arr_hold == 0 else (0.56 if arr_hold == 1 else 0.22)
        cam_settle_dx = (-7.5 if arr_hold == 0 else (-3.4 if arr_hold == 1 else -1.0)) * s
        cam_settle_dy = (-2.2 if arr_hold == 0 else (-0.9 if arr_hold == 1 else -0.2)) * s
        cloud_dx = float(arr_hold) * 1.9 * s + cam_settle_dx * 0.45
    else:
        t_8fps = float(step_8fps) / 8.0        # 0.250 .. 0.875s (serene 8fps on-3s!)
        gust_settle = 0.06 if step_8fps == 2 else 0.0
        cam_settle_dx = 0.0
        cam_settle_dy = 0.0
        cloud_dx = float(step_8fps) * 2.8 * s  # gentle calm rightward drift (~+19.6*s px total across 1.0s!)

    # Layer 1: Unified dry-brush gouache sky + gently rightward-drifting hog-bristle clouds
    _paint_painterly_sky_and_clouds(canvas, W, H, sky, brushes, amy_top, cloud_dx, draw_curved_stroke)

    rib_strokes, bg_items, fg_items = _build_painterly_meadow_data(W, H, amy_top)

    g_deep = np.array([0.165, 0.278, 0.129], dtype=np.float32)  # #2A4721 deep lush forest-moss trough
    g_dk   = np.array([0.247, 0.384, 0.173], dtype=np.float32)  # #3F622C rich olive-moss shade
    g_mid  = np.array([0.468, 0.588, 0.228], dtype=np.float32)  # lush sunlit meadow olive midtone
    g_lit  = np.array([0.785, 0.798, 0.312], dtype=np.float32)  # sunlit warm olive-gold ridge
    g_sun  = np.array([0.922, 0.822, 0.358], dtype=np.float32)  # blazing golden-ochre sunlit crest (#E8CA52-#F2DC78)
    fl_w   = pal.FLOWER_WHITE.astype(np.float32)
    fl_c   = pal.FLOWER_CORE.astype(np.float32)

    sw_b = brushes["sweep"]
    sw_v = brushes.get("sweep_val")
    br_b = brushes.get("broad_drag", sw_b)
    br_v = brushes.get("broad_drag_val", sw_v)
    fp_b = brushes["flower_petal"]
    fc_b = brushes["flower_core"]

    # Layer 2A: Sweeping hog-bristle hillside foundation strokes (on-2s arrival settle -> 8fps breeze!)
    for (_, xc, yc, ang, L, hw, sag, tone, d_f, b_idx, c_jit) in rib_strokes:
        ph_r = (xc / float(W)) * 5.2 + d_f * 3.8
        sw_r = (2.0 + 4.4 * d_f) * s * (0.72 * math.sin(t_8fps * 4.4 + ph_r) + 0.34 * math.sin(t_8fps * 7.6 + ph_r * 1.35 - 0.5)) - (9.5 * d_f * s * gust_settle)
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

    # Layer 2B: ~595 looser expressive painterly grass strokes & wildflowers wrapping 360 deg around Amy
    for it in bg_items:
        if it[1] == 0:
            (_, _, x0, y0, ang, L, hw, sag_r, root_sh, tip_lit, d_frac, sway_a, sway_ph, b_idx, c_jit, use_br) = it
            gust_bg = -12.5 * s * gust_settle * (0.45 + 0.75 * d_frac)
            sway_dx = sway_a * (0.72 * math.sin(t_8fps * 4.6 + sway_ph) + 0.34 * math.sin(t_8fps * 7.8 + sway_ph * 1.4 - 0.6)) + gust_bg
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
            sw_f = (1.6 + 4.4 * fd_u) * s * (0.72 * math.sin(t_8fps * 4.6 + fph) + 0.34 * math.sin(t_8fps * 7.8 + fph * 1.4 - 0.6)) - 6.5 * s * gust_settle
            f_col = (fl_w * (1.0 - 0.10 * (1.0 - fd_u)) + sky["horizon"] * (0.10 * (1.0 - fd_u))).astype(np.float32)
            draw_stamp(canvas, fx + sw_f, fy, frad, frad * 0.88, fang, fp_b[fbi], f_col, alpha_scale=0.94)
            draw_stamp(canvas, fx + sw_f, fy, frad * 0.34, frad * 0.32, fang, fc_b[fbi], fl_c, alpha_scale=0.95)

    # Layer 2C: Round 12 subtle warm golden-sunlit meadow ridge rim along the distant grass crest behind Amy
    #           (gives theatrical backlit sunlit depth so Amy's portrait pops cleanly off the hillside!)
    yy_rm, xx_rm = np.mgrid[0:H, 0:W].astype(np.float32)
    ry_rm = _ridge_y(np.arange(W, dtype=np.float32), W, H)[None, :]
    crest_band = np.exp(-(((yy_rm - (ry_rm + 4.0 * s)) / max(11.5 * s, 1.0)) ** 2)).astype(np.float32)
    # Slightly warmer backlit glow across the center-right hillside behind Amy's crown & shoulders
    crest_sun = (0.65 + 0.35 * np.exp(-(((xx_rm / float(W) - 0.62) / 0.36) ** 2))).astype(np.float32)
    c_ridge_rim = np.array([0.922, 0.888, 0.532], dtype=np.float32)
    rim_w = (crest_band * crest_sun * 0.22)[..., None]
    canvas[:] = canvas * (1.0 - rim_w) + c_ridge_rim[None, None, :] * rim_w
    # Cadence-locked sunlit golden-ochre grass-tip rim dabs kissing the distant ridge crest
    c_ridge_tip0 = np.array([0.742, 0.792, 0.348], dtype=np.float32)
    c_ridge_tip1 = np.array([0.938, 0.902, 0.545], dtype=np.float32)
    rng_rr = np.random.default_rng(1205032)
    for rri in range(28):
        u_rr = (rri + float(rng_rr.uniform(0.15, 0.85))) / 28.0
        rx_rr = u_rr * float(W)
        ry_rr = float(_ridge_y(rx_rr, W, H)) + float(rng_rr.uniform(1.0, 9.0)) * s
        ph_rr = u_rr * 5.4 + 0.45 * rri
        sw_rr = (2.6 * s) * (0.72 * math.sin(t_8fps * 4.6 + ph_rr) + 0.34 * math.sin(t_8fps * 7.8 + ph_rr * 1.4 - 0.5)) - 5.5 * s * gust_settle
        len_rr = float(rng_rr.uniform(16.0, 30.0)) * s
        lean_rr = math.radians(38.0 + float(rng_rr.uniform(-12.0, 14.0)))
        rx1_rr = rx_rr + math.sin(lean_rr) * len_rr + sw_rr
        ry1_rr = ry_rr - math.cos(lean_rr) * len_rr * 0.65
        bi_rr = rri % len(sw_b)
        draw_curved_stroke(
            canvas, rx_rr, ry_rr, rx1_rr, ry1_rr,
            len_rr * 0.14, float(rng_rr.uniform(2.0, 3.4)) * s,
            sw_b[bi_rr], c_ridge_tip0, c_ridge_tip1, 0.58,
            val_mod_tex=(sw_v[bi_rr] if sw_v is not None else None), val_strength=0.048,
            capillary_rim=0.0,
        )

    # Layer 3: Sculpted painterly Amy character nestled inside the shadowed painterly hollow
    _paint_amy_placeholder(canvas, base_rgb, char_mask, sky, brushes, draw_curved_stroke, t_8fps=t_8fps)

    # Layer 4: Round 20 Towering, heavy-weight foreground arching grass stalks breaking boldly into the cerulean sky
    #          + lush mid-dress foreground blades (blazing golden-ochre `#E8CA52`-`#F2DC78` top catching edges
    #          against deep lush olive-moss `#2A4721`-`#3F622C` shaded undersides, broad tapering flat-brush silhouettes!)
    c_moss_deep  = np.array([0.165, 0.278, 0.129], dtype=np.float32)  # #2A4721 deep forest-moss shaded underside
    c_moss_under = np.array([0.247, 0.384, 0.173], dtype=np.float32)  # #3F622C lush olive-moss underside
    c_ochre_edge = np.array([0.910, 0.792, 0.322], dtype=np.float32)  # #E8CA52 blazing sunlit golden-ochre edge
    c_rim_imp    = np.array([0.949, 0.863, 0.471], dtype=np.float32)  # #F2DC78 warm sunlit golden tip catchlight
    for fg_i, (depth_fg, x0, y0, ang, L, hw, sag_r, sway_a, sway_ph, b_idx, c_jit, use_br) in enumerate(fg_items):
        gust_dx = -36.0 * s * gust_settle * (0.68 + 0.58 * depth_fg)
        sway_dx = sway_a * (0.72 * math.sin(t_8fps * 4.6 + sway_ph) + 0.34 * math.sin(t_8fps * 7.8 + sway_ph * 1.4 - 0.6)) + gust_dx
        sway_dy = abs(sway_dx) * 0.16
        x1 = x0 + math.cos(ang) * L + sway_dx
        y1 = y0 + math.sin(ang) * L + sway_dy
        sag = sag_r * L + 0.24 * sway_dx + 0.22 * gust_dx

        if depth_fg < 0.34:
            c0 = c_moss_deep
            c1 = c_moss_under * 0.55 + g_mid * 0.45
        elif depth_fg < 0.68:
            c0 = c_moss_deep * 0.50 + c_moss_under * 0.50
            c1 = g_mid * 0.25 + c_ochre_edge * 0.75
        else:
            c0 = c_moss_under
            c1 = c_ochre_edge * 0.55 + c_rim_imp * 0.45
        c0 = pal.apply_painterly_temp_shift(c0, -0.045 + c_jit, temp_strength=0.46, min_val=0.04, max_val=0.95)
        c1 = pal.apply_painterly_temp_shift(c1, 0.065 * depth_fg + c_jit, temp_strength=0.50, min_val=0.04, max_val=0.955)

        b_tex = br_b[b_idx] if use_br else sw_b[b_idx]
        v_tex = (br_v[b_idx] if br_v is not None else None) if use_br else (sw_v[b_idx] if sw_v is not None else None)
        # 1) Deep forest-moss shaded underside stroke (bold 2-tone gouache silhouette volume!)
        draw_curved_stroke(
            canvas, x0 + 2.4 * s, y0 + 2.0 * s, x1 + 2.2 * s, y1 + 2.0 * s,
            sag, hw * 1.02, b_tex, c_moss_deep, c_moss_under, 0.96,
            val_mod_tex=v_tex, val_strength=0.060,
        )
        # 2) Main bold broad tapering flat-brush gouache blade body
        draw_curved_stroke(
            canvas, x0, y0, x1, y1, sag, hw * 0.94, b_tex, c0, c1, 0.98,
            val_mod_tex=v_tex, val_strength=0.074,
        )
        # 3) Blazing sunlit golden-ochre catching edge along sunward side of EVERY foreground blade!
        if depth_fg >= 0.34:
            hx0 = x0 + 0.24 * (x1 - x0) - 1.8 * s
            hy0 = y0 + 0.24 * (y1 - y0) - 1.5 * s
            draw_curved_stroke(
                canvas, hx0, hy0, x1 - 1.2 * s, y1 - 1.2 * s,
                sag * 0.52, hw * 0.42, sw_b[b_idx], c_ochre_edge, c_rim_imp, 0.92,
                val_mod_tex=(sw_v[b_idx] if sw_v is not None else None), val_strength=0.055,
            )

    # Layer 4b: Crisp scattered tiny white wildflowers with warm centers peeking through foreground blades
    fg_flowers = [
        (0.07, 0.72, 7.6), (0.11, 0.78, 8.2), (0.16, 0.86, 8.6), (0.22, 0.80, 7.4),
        (0.29, 0.91, 8.0), (0.37, 0.88, 7.2), (0.51, 0.93, 7.8), (0.76, 0.90, 7.8),
        (0.79, 0.84, 8.4), (0.86, 0.76, 8.2), (0.90, 0.68, 7.6), (0.93, 0.88, 9.0),
    ]
    for ffi, (fu_x, fu_y, fr_px) in enumerate(fg_flowers):
        ffx = fu_x * float(W)
        ffy = fu_y * float(H)
        fph = fu_x * 5.4 + 4.5 + 0.4 * ffi
        fsw = (4.8 * s) * (0.72 * math.sin(t_8fps * 4.6 + fph) + 0.34 * math.sin(t_8fps * 7.8 + fph * 1.4 - 0.6)) - 16.5 * s * gust_settle
        draw_stamp(canvas, ffx + fsw, ffy, fr_px * s, fr_px * 0.86 * s, 0.7 * ffi, fp_b[ffi % len(fp_b)], fl_w, alpha_scale=0.95)
        draw_stamp(canvas, ffx + fsw, ffy, fr_px * 0.34 * s, fr_px * 0.32 * s, 0.7 * ffi, fc_b[ffi % len(fc_b)], fl_c, alpha_scale=0.96)

    # Layer 4c: Round 5 & 7 (Cut 2: 05-02 -> 05-03a) Sunlit pollen/petal flecks drifting laterally across
    # the upper meadow on arrival frames (f24=132..137 on-2s) and easing smoothly into a gentle 8fps breeze,
    # strictly keeping Amy's sunlit face/cheek 100% clear and readable!
    pollen_specs = [
        (0.16, 0.30, 4.2, 0.4), (0.26, 0.46, 3.8, 1.1), (0.35, 0.22, 3.6, 2.0),
        (0.66, 0.26, 4.0, 2.7), (0.76, 0.44, 4.4, 3.5), (0.86, 0.32, 3.8, 4.1),
        (0.89, 0.58, 3.4, 4.9), (0.18, 0.68, 3.2, 5.4), (0.72, 0.70, 3.1, 0.8),
        (0.92, 0.42, 3.0, 1.7),
    ]
    c_pollen_hi = np.array([0.948, 0.916, 0.765], dtype=np.float32)
    c_pollen_warm = np.array([0.928, 0.868, 0.545], dtype=np.float32)
    # Face/cheek exclusion box (strictly protects Amy's portrait face/cheek from any stray pollen mote!)
    face_x0, face_x1 = 0.34 * float(W), 0.64 * float(W)
    face_y0, face_y1 = 0.14 * float(H), 0.62 * float(H)
    for pmi, (pu_x, pu_y, pr_px, pph) in enumerate(pollen_specs):
        # Sweeps laterally leftward out of 05-02's CCW spin and eases smoothly into calm breeze
        drift_x = (-58.0 * gust_settle + 7.5 * math.sin(t_8fps * 3.8 + pph) + 12.0 * t_8fps) * s
        drift_y = (-9.5 * gust_settle + 4.5 * math.cos(t_8fps * 3.1 + pph * 1.3)) * s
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
        # Elongate slightly along horizontal wind vector during arrival gust, round out as breeze settles
        rx_m = pr_px * (1.0 + 1.65 * gust_settle) * s
        ry_m = pr_px * (0.85 - 0.15 * gust_settle) * s
        c_mote = c_pollen_hi if (pmi % 2 == 0) else c_pollen_warm
        alp_m = float(np.clip(0.60 + 0.30 * gust_settle, 0.50, 0.90))
        draw_stamp(canvas, pmx, pmy, rx_m, ry_m, -0.16 * gust_settle, fp_b[pmi % len(fp_b)], c_mote, alpha_scale=alp_m)

    # Layer 5: Hero hand-painted gouache white petal — Cut 2 eye-trace handoff -> non-linear aerodynamic flutter!
    _draw_hero_8fps_gouache_petal(canvas, W, H, brushes, step_8fps, draw_stamp, local_f=local_f)

    # Layer 6: Subtle edge-safe camera settle-in on first 6 arrival frames (f24=132..137 on-2s)
    # carrying physical momentum out of 05-02's spin into serene 05-03a stillness (zero border seams!)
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
