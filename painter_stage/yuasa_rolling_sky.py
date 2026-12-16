"""Pure-2D Hand-Drawn Sakuga Rolling Sky Engine (05-02 — Round S6h: Fast-to-Slow Ease-Out Whip-Roll + True Hand-Painted Polish!)
Dedicated to Shot 05-02 (f24 = 88..131, 44 frames = 22 hand-drawn sheets @ 12fps on-twos).

Combines Director's "先快后慢" (fast-to-slow ease-out whip-roll!) with clean studio-grade painterly polish:
  1. FAST-TO-SLOW EASE-OUT WHIP-ROLL (~16.0 deg/sheet launch -> smooth dreamy ~1.6 deg/sheet coast, ~168 deg total,
     ZERO direction reversal, ZERO abrupt stop, subtle handheld whip-drift settling gently as spin coasts down!).
  2. ONE-SIDED VELOCITY-COUPLED TRAILING CLOUD TRAILS + UNIFIED SKY-SPACE SUNLIGHT:
     - Trailing-ONLY overlapping wide/medium dry-brush streaks (ZERO leading Wi-Fi quotes, ZERO evenly-spaced fork tines!)
       that stretch boldly on fast sheets 0-6 and settle organically into soft billowing cloud edges on sheets 14-21!
     - Unified sun-direction periwinkle shadow in rotating sky space (all 3 clouds lit by ONE real summer sun!).
  3. FREE-INTERLOCKING HAND-PAINTED SKY PLANES (ZERO vinyl-record bullseye rings!).
  4. SUPPLE, STRONGLY C-CURVED, ZERO-ALIASING BACKLIT MEADOW GRASS (hw = 5.5..10.5px graceful curved sweep_b arcs
     with whip-inertia lag & continuous wind wave -> ZERO straight jagged pine needles!).
"""
import math
import numpy as np
import palette as pal


def _temp_shift_active() -> float:
    """Return active painterly temperature shift strength (0.0 when tactile paint is disabled)."""
    try:
        import stroke_engine as _se
        cfg = _se.get_active_paint_physics()
        return float(cfg.get("temp_shift", 0.0)) if cfg.get("enabled", False) else 0.0
    except Exception:
        return 0.0


def _draw_arc_3pt(canvas, p0, pm, p1, hw_px, b_tex, col0, col1, alpha, draw_curved_stroke_fn,
                  v_tex=None, v_str=0.0, capillary_rim=None):
    """Draw a hand-brushed curved stroke passing cleanly through 3 2D points (p0, pm, p1)."""
    x0, y0 = float(p0[0]), float(p0[1])
    xm, ym = float(pm[0]), float(pm[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 2.2 or hw_px < 0.8 or alpha < 0.025:
        return
    nx, ny = -dy / L, dx / L
    sag = (xm - 0.5 * (x0 + x1)) * nx + (ym - 0.5 * (y0 + y1)) * ny
    sag = float(np.clip(sag, -0.45 * L, 0.45 * L))
    kwargs = {"val_mod_tex": v_tex, "val_strength": float(v_str)}
    if capillary_rim is not None:
        kwargs["capillary_rim"] = float(capillary_rim)
    draw_curved_stroke_fn(
        canvas, x0, y0, x1, y1, sag, float(hw_px), b_tex,
        col0, col1, float(alpha), **kwargs,
    )


def _draw_circular_arc(canvas, cx, cy, r_px, th0, th1, hw_px, b_tex, col0, col1, alpha,
                       draw_curved_stroke_fn, v_tex=None, v_str=0.0, r_mid_off=0.0, capillary_rim=None):
    """Draw a smooth circular-arc brushstroke from angle th0 to th1 at radius r_px."""
    if r_px < 10.0 or abs(th1 - th0) < 1e-3:
        return
    thm = 0.5 * (th0 + th1)
    p0 = (cx + r_px * math.cos(th0), cy + r_px * math.sin(th0))
    pm = (cx + (r_px + r_mid_off) * math.cos(thm), cy + (r_px + r_mid_off) * math.sin(thm))
    p1 = (cx + r_px * math.cos(th1), cy + r_px * math.sin(th1))
    _draw_arc_3pt(canvas, p0, pm, p1, hw_px, b_tex, col0, col1, alpha, draw_curved_stroke_fn,
                  v_tex=v_tex, v_str=v_str, capillary_rim=capillary_rim)


def _static02_palette():
    """Unified Bold Gouache Rolling Sky Palette (rich summer zenith, warm sunlit crowns, backlit gold grass)."""
    return {
        "sky_center": np.array([0.365, 0.548, 0.802], dtype=np.float32),  # deeper summer azure zenith
        "sky_rim":    np.array([0.625, 0.755, 0.885], dtype=np.float32),  # luminous airy horizon rim
        "sun_glow":   np.array([0.948, 0.922, 0.818], dtype=np.float32),  # warm summer sun atmospheric glow
        "cld_top":    np.array([0.955, 0.938, 0.868], dtype=np.float32),  # sunlit warm golden-cream crown
        "cld_lit":    np.array([0.936, 0.926, 0.888], dtype=np.float32),  # warm cream cumulus body
        "cld_shd":    np.array([0.568, 0.642, 0.798], dtype=np.float32),  # sculptural cool periwinkle-indigo shadow
        "g_deep":     np.array([0.215, 0.305, 0.148], dtype=np.float32),  # lush shaded foreground root bank
        "g_mid":      np.array([0.415, 0.515, 0.228], dtype=np.float32),  # rich olive-sage mid grass
        "g_lit":      np.array([0.665, 0.735, 0.305], dtype=np.float32),  # sunlit warm-sage blades
        "g_sun":      np.array([0.865, 0.875, 0.415], dtype=np.float32),  # radiant backlit golden-amber tips
        "pet_cream":  np.array([0.946, 0.928, 0.835], dtype=np.float32),  # warm paper-cream floating petal
        "pet_gold":   np.array([0.932, 0.836, 0.435], dtype=np.float32),  # sunlit golden-ochre seed/petal
    }


def _get_rolling_sky_dynamics(draw_idx, s=1.0):
    """Expressive FAST-TO-SLOW Ease-Out Whip-Roll + Dynamic FOV Breathing + Handheld Energy across 22 sheets:
      - Launches with exhilarating snap (~19 deg/sheet) and wide FOV (0.90),
      - Smoothly eases out into dreamy floating immersion while FOV breathes inward (0.90 -> 1.14),
      - Subtle organic handheld whip-drift settling gently as angular velocity coasts down.
    """
    u = float(draw_idx) / 21.0
    ease_fast_slow = 0.18 * u + 0.82 * (1.0 - (1.0 - u) ** 2.45)
    roll_deg = -188.0 * ease_fast_slow
    omega_rel = (0.18 + 0.82 * 2.45 * ((1.0 - u) ** 1.45)) / 0.92
    # Dynamic lens breathing: wide exhilarating launch -> dreamy push-in settle
    fov_scale = 0.90 + 0.24 * (1.0 - (1.0 - u) ** 1.75)
    drift_amp = (1.0 - u) ** 1.25
    cx_off = 32.0 * drift_amp * math.cos(math.radians(roll_deg) * 1.15) * s
    cy_off = 24.0 * drift_amp * math.sin(math.radians(roll_deg) * 1.15) * s
    return roll_deg, math.radians(roll_deg), omega_rel, cx_off, cy_off, fov_scale


def _paint_painterly_sky(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx,
                         omega_rel=1.0, cx_off=0.0, cy_off=0.0, fov_scale=1.0):
    """Paint luminous summer zenith-to-rim sky with rotating sun glow, distant wispy cirrus tier,
    and broad interlocking hand-brushed gouache sky planes.
    """
    s = float(H) / 720.0
    flat_b = brushes["flat"]
    flat_v = brushes.get("flat_val")
    cloud_b = brushes.get("cloud", flat_b)
    cloud_v = brushes.get("cloud_val", flat_v)
    broad_b = brushes.get("broad_drag", cloud_b)
    broad_v = brushes.get("broad_drag_val", cloud_v)

    cx, cy = 0.47 * W + cx_off, 0.45 * H + cy_off
    c_ctr, c_rim, c_sun = P["sky_center"], P["sky_rim"], P["sun_glow"]

    # 1) Rich luminous summer sky base + rotating warm sun glow in sky space!
    xs = (np.arange(W, dtype=np.float32) - cx)[None, :]
    ys = (np.arange(H, dtype=np.float32) - cy)[:, None]
    rr = np.sqrt(xs * xs + ys * ys)
    t_r = np.clip(rr / (0.76 * W / max(fov_scale, 0.7)), 0.0, 1.0)
    w_rim = (t_r * t_r * (3.0 - 2.0 * t_r))[..., None]
    sky_bg = (c_ctr[None, None, :] * (1.0 - w_rim) + c_rim[None, None, :] * w_rim).astype(np.float32)
    # Rotating directional summer sun luminosity (aligned opposite cloud shadow vector!)
    sun_src_ang = math.radians(52.0 + 180.0) + roll_rad
    sx_sun = cx + 0.34 * W * math.cos(sun_src_ang)
    sy_sun = cy + 0.34 * W * math.sin(sun_src_ang)
    d2_sun = ((np.arange(W, dtype=np.float32)[None, :] - sx_sun) ** 2 + (np.arange(H, dtype=np.float32)[:, None] - sy_sun) ** 2) / ((0.46 * W) ** 2)
    sun_w = (0.30 * np.exp(-d2_sun))[..., None].astype(np.float32)
    canvas[:] = sky_bg * (1.0 - sun_w) + c_sun[None, None, :] * sun_w

    rng_sky = np.random.default_rng(20260608)
    rng_b = np.random.default_rng(20261800 + draw_idx * 3917)
    ca_r, sa_r = math.cos(roll_rad), math.sin(roll_rad)
    vel_arc_mul = 0.78 + 0.44 * float(np.clip(omega_rel, 0.2, 2.4))

    # 1b) High-altitude distant wispy cirrus tier (rotates with subtle 0.85x depth parallax!)
    rng_cir = np.random.default_rng(20260911)
    for ci_r in range(12):
        r_c = float(rng_cir.uniform(0.14, 0.62)) * H * fov_scale
        th_c0 = float(rng_cir.uniform(0.0, 2.0 * math.pi)) + roll_rad * 0.90
        arc_c = float(rng_cir.uniform(0.28, 0.62))
        col_c = (P["cld_lit"] * 0.58 + c_rim * 0.42).astype(np.float32)
        bi_c = ci_r % len(broad_b)
        _draw_circular_arc(
            canvas, cx, cy, r_c, th_c0 - 0.5 * arc_c, th_c0 + 0.5 * arc_c,
            float(rng_cir.uniform(9.0, 20.0)) * s, broad_b[bi_c], col_c, None, 0.30,
            draw_curved_stroke_fn, v_tex=(broad_v[bi_c] if broad_v is not None else None), v_str=0.035, capillary_rim=0.0,
        )

    # 2a) 56 broad free-angled interlocking gouache sky planes in rotating sky space (COMPLETELY kills vinyl rings & sharp square tiles!)
    for pi in range(56):
        lx = float(rng_sky.uniform(-0.78 * W, 0.78 * W))
        ly = float(rng_sky.uniform(-0.78 * W, 0.78 * W))
        sx = cx + lx * ca_r - ly * sa_r
        sy = cy + lx * sa_r + ly * ca_r
        if sx < -240 * s or sx > W + 240 * s or sy < -240 * s or sy > H + 240 * s:
            continue
        # Organic broad brush angle following loose sky swirl + generous +-28 deg painterly freedom!
        th_tang = math.atan2(sy - cy, sx - cx) + 0.5 * math.pi + float(rng_sky.uniform(-0.48, 0.48))
        span_p = float(rng_sky.uniform(240.0, 480.0)) * (0.88 + 0.14 * min(omega_rel, 2.0)) * s
        dx_p, dy_p = 0.5 * span_p * math.cos(th_tang), 0.5 * span_p * math.sin(th_tang)
        p0 = (sx - dx_p, sy - dy_p)
        pm = (sx + float(rng_sky.uniform(-18.0, 18.0)) * s, sy + float(rng_sky.uniform(-18.0, 18.0)) * s)
        p1 = (sx + dx_p, sy + dy_p)
        tone_p = float(rng_sky.uniform(-1.0, 1.0))
        ts_now = _temp_shift_active()
        if ts_now > 1e-4:
            col_p = pal.apply_painterly_temp_shift(0.5 * c_ctr + 0.5 * c_rim, 0.062 * tone_p, temp_strength=ts_now, min_val=0.18, max_val=0.94)
        else:
            col_p = np.clip((0.5 * c_ctr + 0.5 * c_rim) * (1.0 + 0.050 * tone_p), 0.18, 0.94).astype(np.float32)
        bi = int(rng_b.integers(0, len(cloud_b)))
        _draw_arc_3pt(
            canvas, p0, pm, p1, float(rng_sky.uniform(52.0, 96.0)) * s, cloud_b[bi], col_p, None,
            float(rng_sky.uniform(0.26, 0.42)), draw_curved_stroke_fn,
            v_tex=(cloud_v[bi] if cloud_v is not None else None), v_str=(0.054 if ts_now > 1e-4 else 0.036),
        )

    # 2b) 42 expressive velocity-coupled sweeping swirl washes (stronger during fast launch, gentle when coasting!)
    for si in range(42):
        u_rad = (si + float(rng_sky.uniform(0.05, 0.95))) / 42.0
        r_px = (0.14 * H) + (u_rad ** 0.92) * (0.72 * W)
        th_base = float(rng_sky.uniform(0.0, 2.0 * math.pi))
        arc_span = float(np.clip(rng_sky.uniform(200.0, 420.0) * s * vel_arc_mul / max(r_px, 120.0 * s), 0.28, 1.25))
        ox_loc = float(rng_sky.uniform(-120.0, 120.0)) * s
        oy_loc = float(rng_sky.uniform(-100.0, 100.0)) * s
        cx_s = cx + ox_loc * ca_r - oy_loc * sa_r
        cy_s = cy + ox_loc * sa_r + oy_loc * ca_r
        tone_s = float(rng_sky.uniform(-1.0, 1.0))
        th_c = th_base + roll_rad + float(rng_b.uniform(-0.012, 0.012))
        col_s = np.clip((0.55 * c_ctr + 0.45 * c_rim) * (1.0 + 0.055 * tone_s), 0.18, 0.94).astype(np.float32)
        bi = int(rng_b.integers(0, len(cloud_b)))
        _draw_circular_arc(
            canvas, cx_s, cy_s, r_px, th_c - 0.5 * arc_span, th_c + 0.5 * arc_span,
            float(rng_sky.uniform(36.0, 74.0)) * s, cloud_b[bi], col_s, None,
            float(rng_sky.uniform(0.24, 0.44)) * float(np.clip(0.65 + 0.30 * omega_rel, 0.65, 1.15)),
            draw_curved_stroke_fn, v_tex=(cloud_v[bi] if cloud_v is not None else None), v_str=0.036,
        )


def _paint_billowy_static02_clouds(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx,
                                   omega_rel=1.0, cx_off=0.0, cy_off=0.0, fov_scale=1.0):
    """Paint 3 organic billowing clouds with UNIFIED SUNLIGHT SHADOWS, warm sunlit crowns & velocity-coupled trails!"""
    s = float(H) / 720.0
    cloud_b = brushes.get("cloud", brushes["flat"])
    cloud_v = brushes.get("cloud_val", brushes.get("flat_val"))
    broad_b = brushes.get("broad_drag", cloud_b)
    broad_v = brushes.get("broad_drag_val", cloud_v)

    cx, cy = 0.47 * W + cx_off, 0.45 * H + cy_off
    c_top, c_lit, c_shd = P["cld_top"], P["cld_lit"], P["cld_shd"]
    trail_mul = float(np.clip(0.42 + 0.64 * omega_rel, 0.48, 1.95))
    trail_alp_mul = float(np.clip(0.54 + 0.40 * omega_rel, 0.56, 1.24))

    # Unified anti-sun shadow offset vector in rotating sky space (all 3 clouds lit by ONE real summer sun!)
    sun_ang = math.radians(52.0) + roll_rad
    shd_dx_unit = math.cos(sun_ang)
    shd_dy_unit = math.sin(sun_ang)

    # Asymmetric non-equilateral 3-cloud layout (breaks 120-deg triangle pinwheel!)
    # Spec: (r_frac_H, th0_deg, arc_deg, thick_H, n_wisp_trail, p1_u, p2_u, p3_u, seed_c)
    cloud_specs = [
        (0.185, +104.0, 122.0, 0.188, 7, -0.26, +0.18, +0.48, 301),  # Hero lower-center billowing cumulus
        (0.445,   -6.0,  86.0, 0.195, 9, -0.16, +0.24, -0.44, 302),  # Grand sweeping outer-right cumulus arc
        (0.575, +192.0,  54.0, 0.135, 6, +0.14, -0.22, +0.40, 303),  # Asymmetric companion cloud
    ]

    for (r_f, th0_deg, arc_deg, th_f, nw_trail, p1u, p2u, p3u, cseed) in cloud_specs:
        r_mid = r_f * H * fov_scale
        th_c = math.radians(th0_deg) + roll_rad
        half_arc = math.radians(0.5 * arc_deg) * (0.94 + 0.08 * min(omega_rel, 2.0))
        thick_px = th_f * H * (0.90 + 0.12 * fov_scale)

        rng_skel = np.random.default_rng(cseed * 137 + 23)
        rng_c = np.random.default_rng(cseed * 97 + draw_idx * 4099)

        r_mid_b = r_mid + float(rng_c.uniform(-2.2, 2.2)) * s
        th_c_b = th_c + float(rng_c.uniform(-0.008, 0.008))

        def _billow_env(u_a):
            edge = max(0.0, 1.0 - (abs(u_a) / 0.96) ** 2.05)
            d1 = 0.88 * math.exp(-((u_a - p1u) / 0.31) ** 2)
            d2 = 0.62 * math.exp(-((u_a - p2u) / 0.26) ** 2)
            d3 = 0.40 * math.exp(-((u_a - p3u) / 0.23) ** 2)
            return edge * (0.20 + d1 + d2 + d3)

        # A) UNIFIED SUN-DIRECTION SHADOW BASE (all 3 clouds share ONE sky-space sunlight direction!)
        sh_ox = shd_dx_unit * thick_px * 0.19
        sh_oy = shd_dy_unit * thick_px * 0.19
        for si in range(16):
            u_s = float(rng_skel.uniform(-0.74, 0.74)) + float(rng_c.uniform(-0.025, 0.025))
            env_s = max(0.16, _billow_env(u_s))
            th_s = th_c_b + u_s * half_arc
            v_r = float(rng_skel.uniform(-0.34, 0.22)) * env_s
            r_s = max(14.0 * s, r_mid_b + v_r * thick_px)
            d_arc = half_arc * float(rng_skel.uniform(0.18, 0.36)) * max(0.30, 1.0 - 0.42 * abs(u_s))
            hw_s = float(np.clip(thick_px * float(rng_c.uniform(0.18, 0.30)) * (0.62 + 0.38 * env_s), 10.0 * s, 34.0 * s))
            bi = int(rng_c.integers(0, len(cloud_b)))
            ts_now = _temp_shift_active()
            if ts_now > 1e-4:
                col_s = pal.apply_painterly_temp_shift(c_shd, float(rng_c.uniform(-0.070, 0.020)), temp_strength=ts_now, min_val=0.16, max_val=0.94)
            else:
                col_s = np.clip(c_shd * float(rng_c.uniform(0.98, 1.02)), 0.16, 0.94).astype(np.float32)
            _draw_circular_arc(
                canvas, cx + sh_ox, cy + sh_oy, r_s, th_s - d_arc, th_s + d_arc, hw_s, cloud_b[bi],
                col_s, None, float(rng_skel.uniform(0.70, 0.86)), draw_curved_stroke_fn,
                v_tex=(cloud_v[bi] if cloud_v is not None else None), v_str=(0.048 if ts_now > 1e-4 else 0.024),
                capillary_rim=0.0,
            )

        # B) Lush organic billowing warm-cream cumulus body (smooth overlapping cloud_b domes!)
        for li in range(44):
            u_l = float(rng_skel.uniform(-0.82, 0.82)) + float(rng_c.uniform(-0.025, 0.025))
            env = max(0.16, _billow_env(u_l))
            v_r = float(rng_skel.uniform(-0.46, 0.26)) * env
            r_l = max(14.0 * s, r_mid_b + v_r * thick_px + float(rng_c.uniform(-2.2, 2.2)) * s)
            th_l = th_c_b + u_l * half_arc
            taper_u = max(0.28, 1.0 - 0.46 * abs(u_l))
            d_arc = half_arc * float(rng_skel.uniform(0.16, 0.36)) * taper_u
            hw_px = float(np.clip(thick_px * float(rng_c.uniform(0.20, 0.36)) * (0.60 + 0.42 * env), 11.0 * s, 40.0 * s))
            bi = int(rng_c.integers(0, len(cloud_b)))
            ts_now = _temp_shift_active()
            if ts_now > 1e-4:
                dome_v = float(np.clip(-v_r * 0.16 + rng_c.uniform(-0.02, 0.03), -0.06, 0.09))
                base_cl = c_top if v_r < -0.10 else c_lit
                col_l = pal.apply_painterly_temp_shift(base_cl, dome_v, temp_strength=ts_now, min_val=0.16, max_val=0.955)
            else:
                col_l = np.clip(c_lit * float(rng_c.uniform(0.985, 1.012)), 0.16, 0.955).astype(np.float32)
            r_puff = -float(rng_skel.uniform(2.0, 8.0)) * env * s
            _draw_circular_arc(
                canvas, cx, cy, r_l, th_l - d_arc, th_l + d_arc, hw_px, cloud_b[bi],
                col_l, None, 0.94, draw_curved_stroke_fn,
                v_tex=(cloud_v[bi] if cloud_v is not None else None), v_str=(0.044 if ts_now > 1e-4 else 0.022), r_mid_off=r_puff,
                capillary_rim=0.0,
            )

        # C) ONE-SIDED TRAILING-ONLY OVERLAPPING WIDE/MEDIUM DRY-BRUSH FEATHERED TRAILS (ZERO Wi-Fi quotes, ZERO fork tines!)
        #    Varies randomly in width (5.5..14px) and overlap across the trailing (+theta) wake!
        for wi in range(nw_trail):
            r_off_f = float(rng_skel.uniform(-0.42, 0.38))
            r_w = max(0.12 * H, r_mid_b + r_off_f * thick_px * 0.85)
            # Deeply rooted inside the cloud body so dry-brush pigment pulls seamlessly out of the trailing edge!
            th_start = th_c_b + half_arc * float(rng_skel.uniform(0.28, 0.72))
            arc_w = math.radians(float(rng_skel.uniform(14.0, 30.0)) * trail_mul)
            th_end = th_start + arc_w
            hw_w = float(rng_skel.uniform(5.5, 13.5)) * s
            bi = (wi * 3 + cseed + draw_idx // 3) % len(broad_b)
            alp_w = float(np.clip(rng_skel.uniform(0.36, 0.66) * trail_alp_mul, 0.24, 0.78))
            _draw_circular_arc(
                canvas, cx, cy, r_w, th_start, th_end, hw_w, broad_b[bi], c_lit, None,
                alp_w, draw_curved_stroke_fn,
                v_tex=(broad_v[bi] if broad_v is not None else None), v_str=0.036, capillary_rim=0.0,
            )


def _paint_supple_static02_grass(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx,
                                 omega_rel=1.0, cx_off=0.0, cy_off=0.0):
    """Paint LUSH, DENSE, radially-anchored backlit summer meadow grass framing ALL edges & corners
    (combining static_04 lush dense meadow rim + static_02 graceful cohesive wind-curved arcs!)
    - Radially anchored tufts curving COHERENTLY with whip-inertia & summer breeze (ZERO 90-deg chopstick crossing!)
    - Pure tapered sweep_b + feathery broad_drag tips (ZERO blunt square flat_b tips!)
    - Direct organic sag curvature so every blade reads as supple living summer grass!
    """
    s = float(H) / 720.0
    sweep_b = brushes["sweep"]
    sweep_v = brushes.get("sweep_val")
    broad_b = brushes.get("broad_drag", sweep_b)
    broad_v = brushes.get("broad_drag_val", sweep_v)

    cx, cy = 0.49 * W + cx_off * 1.15, 0.48 * H + cy_off * 1.15
    c_deep, c_mid, c_lit, c_sun = P["g_deep"], P["g_mid"], P["g_lit"], P["g_sun"]
    t_phys = float(draw_idx) / 12.0
    # Whip inertia bends tips gently along trailing spin direction during fast launch, relaxing gracefully as spin slows!
    whip_bend = 0.14 * float(np.clip(omega_rel - 0.30, 0.0, 1.85))

    # 12 dense organic meadow clumps seamlessly encircling the hollow rim with natural undulating sky contour
    # (denser lush hills + gentle sunlit dips — every corner, side, top & bottom edge has rich rotating meadow grass!)
    # Tuple: (th_deg, spread_deg, n_back, n_mid, n_fore, r_in_H, sway_dir)
    clusters = [
        (+150.0, 34.0, 22, 22, 14, 0.43, +1.0),  # Hero lush lower-left sunlit meadow bank
        (+120.0, 32.0, 18, 18, 11, 0.47, +1.0),  # Lower-left-mid dense overhanging crest
        ( +90.0, 32.0, 16, 16, 10, 0.48, +0.7),  # Lower-center lush rim grass
        ( +60.0, 32.0, 18, 18, 11, 0.46, +0.9),  # Lower-right-mid meadow bank
        ( +30.0, 34.0, 22, 22, 14, 0.42, +1.0),  # Rich lower-right backlit tuft
        (   0.0, 34.0, 20, 20, 13, 0.44, +0.8),  # Right-mid tall meadow cluster
        ( -30.0, 34.0, 20, 20, 13, 0.43, +1.0),  # Upper-right sweeping meadow cluster
        ( -62.0, 32.0, 17, 17, 11, 0.47, +0.8),  # Upper-right-mid meadow tips
        ( -94.0, 32.0, 15, 15, 10, 0.49, +0.7),  # Top-center grazing curved tips
        (-125.0, 34.0, 19, 19, 12, 0.45, +1.0),  # Upper-left lush framing tuft
        (-155.0, 34.0, 21, 21, 13, 0.43, +0.9),  # Left-upper dense meadow wall
        (+178.0, 34.0, 20, 20, 13, 0.44, +1.0),  # Left-mid dense overlapping bank
    ]

    # Paint strictly BACK-TO-FRONT across 3 depth/lighting layers (dark lush shadow bed -> mid green -> backlit gold tips)
    for layer_idx in range(3):
        for ci, (th_deg, spread_deg, n_bk, n_md, n_fg, r_in_H, sway_dir) in enumerate(clusters):
            n_bl = (n_bk, n_md, n_fg)[layer_idx]
            rng_c = np.random.default_rng(20269800 + layer_idx * 10007 + ci * 823)
            # Subtle per-tuft harmonic breeze wave
            tuft_phase = 2.4 * math.cos(math.radians(th_deg)) + 1.7 * math.sin(math.radians(th_deg))
            for bi in range(n_bl):
                u_b = (bi + float(rng_c.uniform(0.08, 0.92))) / float(n_bl) - 0.5
                th_loc = math.radians(th_deg + u_b * spread_deg)
                th_w = th_loc + roll_rad

                # Lush radial anchoring: Layer 0 packs thick dark-olive roots all along outer corners & margins;
                # Layers 1 & 2 layer vibrant curved mid-blades & bright golden-green backlit tips emerging inward!
                if layer_idx == 0:
                    r_root = float(rng_c.uniform(0.92, 1.24)) * H
                    r_tip = float(rng_c.uniform(r_in_H + 0.05, r_in_H + 0.24)) * H
                elif layer_idx == 1:
                    r_root = float(rng_c.uniform(0.84, 1.16)) * H
                    r_tip = float(rng_c.uniform(r_in_H - 0.02, r_in_H + 0.16)) * H
                else:
                    r_root = float(rng_c.uniform(0.76, 1.08)) * H
                    r_tip = float(rng_c.uniform(r_in_H - 0.07, r_in_H + 0.10)) * H
                r_tip = float(np.clip(r_tip, 0.365 * H, 0.78 * H))
                if r_root <= r_tip + 90.0 * s:
                    r_root = r_tip + float(rng_c.uniform(115.0, 220.0)) * s

                gale = (
                    0.55 * math.sin(4.0 * t_phys - tuft_phase + 0.25 * ci)
                    + 0.30 * math.cos(6.4 * t_phys - 1.2 * tuft_phase + 0.45 * bi)
                    + 0.15 * math.sin(2.4 * t_phys + 0.75 * ci)
                )

                xr = cx + r_root * math.cos(th_w)
                yr = cy + r_root * math.sin(th_w)

                # Cohesive radial fan (gentle +-10 deg natural cluster fan + unified spin/breeze sweep -> ZERO 90-deg sticks!)
                fan_ang = u_b * 0.22 + float(rng_c.uniform(-0.09, 0.09))
                tip_sweep = sway_dir * float(rng_c.uniform(0.08, 0.22)) + whip_bend + 0.065 * gale
                th_tip = th_w + fan_ang + tip_sweep
                xt = cx + r_tip * math.cos(th_tip)
                yt = cy + r_tip * math.sin(th_tip)

                if (min(xr, xt) > W + 75 * s or max(xr, xt) < -75 * s
                        or min(yr, yt) > H + 75 * s or max(yr, yt) < -75 * s):
                    continue

                L_bl = math.hypot(xt - xr, yt - yr)
                if L_bl < 20.0 * s:
                    continue

                # DIRECT supple Bezier sag -> unmistakable organic curved summer grass (NOT straight chords!)
                sag_sign = 1.0 if (sway_dir >= 0.0) else -1.0
                sag_px = sag_sign * L_bl * float(rng_c.uniform(0.11, 0.24)) * (1.0 + 0.35 * whip_bend + 0.18 * gale)

                if layer_idx == 0:
                    c0, c1 = c_deep, c_mid
                    b_arr, v_arr = sweep_b, sweep_v
                    hw_px = float(rng_c.uniform(10.5, 17.5)) * s
                    alp = 0.97
                elif layer_idx == 1:
                    c0, c1 = c_mid, c_lit
                    use_br = ((bi % 5) == 0)
                    b_arr = broad_b if use_br else sweep_b
                    v_arr = broad_v if use_br else sweep_v
                    hw_px = float(rng_c.uniform(6.4, 11.2)) * s
                    alp = 0.76 if use_br else 0.96
                else:
                    c0, c1 = c_lit, c_sun
                    use_br = ((bi % 3) == 0)
                    b_arr = broad_b if use_br else sweep_b
                    v_arr = broad_v if use_br else sweep_v
                    hw_px = float(rng_c.uniform(3.8, 7.2)) * s
                    alp = 0.74 if use_br else 0.95

                b_id = (layer_idx * 17 + ci * 7 + bi * 3) % len(b_arr)
                ts_now = _temp_shift_active()
                if ts_now > 1e-4:
                    c0 = pal.apply_painterly_temp_shift(c0, float(rng_c.uniform(-0.08, 0.04)), temp_strength=ts_now, min_val=0.06, max_val=0.90)
                    tip_lift = 0.09 if layer_idx == 2 else 0.03
                    c1 = pal.apply_painterly_temp_shift(c1, float(rng_c.uniform(-0.04, 0.07)) + tip_lift, temp_strength=ts_now, min_val=0.06, max_val=0.93)
                else:
                    c0 = np.clip(c0 * float(rng_c.uniform(0.92, 1.06)), 0.06, 0.90).astype(np.float32)
                    c1 = np.clip(c1 * float(rng_c.uniform(0.94, 1.07)), 0.06, 0.93).astype(np.float32)
                draw_curved_stroke_fn(
                    canvas, xr, yr, xt, yt, sag_px, hw_px, b_arr[b_id], c0, c1,
                    alp, val_mod_tex=(v_arr[b_id] if v_arr is not None else None), val_strength=(0.085 if ts_now > 1e-4 else 0.062),
                )


def _paint_spiraling_petals(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx,
                            omega_rel=1.0, cx_off=0.0, cy_off=0.0, fov_scale=1.0):
    """Luminous sunlit meadow petals & seeds spiraling gently across the open rolling summer sky!"""
    s = float(H) / 720.0
    sweep_b = brushes["sweep"]
    cx, cy = 0.48 * W + cx_off * 1.1, 0.46 * H + cy_off * 1.1
    c_cr, c_gd = P["pet_cream"], P["pet_gold"]
    u = float(draw_idx) / 21.0
    rng_p = np.random.default_rng(20269913)
    for pi in range(20):
        r0 = float(rng_p.uniform(0.14, 0.56)) * H * fov_scale
        th0 = float(rng_p.uniform(0.0, 2.0 * math.pi))
        spd_p = float(rng_p.uniform(0.75, 1.35))
        th = th0 + roll_rad * spd_p + 0.35 * math.sin(u * 4.5 + pi)
        r_p = r0 * (1.0 + 0.08 * math.sin(u * 3.8 + pi * 1.4))
        xp = cx + r_p * math.cos(th)
        yp = cy + r_p * math.sin(th)
        if xp < -20 * s or xp > W + 20 * s or yp < -20 * s or yp > H + 20 * s:
            continue
        tang = th + 0.5 * math.pi + float(rng_p.uniform(-0.35, 0.35))
        len_p = float(rng_p.uniform(11.0, 26.0)) * (0.70 + 0.35 * min(omega_rel, 2.0)) * s
        hw_p = float(rng_p.uniform(2.2, 4.4)) * s
        dx_p, dy_p = 0.5 * len_p * math.cos(tang), 0.5 * len_p * math.sin(tang)
        col_p = c_cr if (pi % 3 != 0) else c_gd
        _draw_arc_3pt(
            canvas, (xp - dx_p, yp - dy_p), (xp + 2.0 * s, yp - 2.0 * s), (xp + dx_p, yp + dy_p),
            hw_p, sweep_b[pi % len(sweep_b)], col_p, c_cr, 0.90, draw_curved_stroke_fn,
            v_str=0.04, capillary_rim=0.0,
        )


def render_rolling_sky_canvas(W, H, sky, brushes, f24_idx, draw_curved_stroke_fn, sample_bilinear_fn=None):
    """Entry point for Pure-2D Hand-Drawn Rolling Sky on 05-02 (f24 = 88..131, strictly on 12fps twos!)."""
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    P = _static02_palette()
    s = float(H) / 720.0
    draw_idx = int(np.clip((f24_idx - 88) // 2, 0, 21))
    roll_deg, roll_rad, omega_rel, cx_off, cy_off, fov_scale = _get_rolling_sky_dynamics(draw_idx, s=s)

    _paint_painterly_sky(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx, omega_rel, cx_off, cy_off, fov_scale)
    _paint_billowy_static02_clouds(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx, omega_rel, cx_off, cy_off, fov_scale)
    _paint_spiraling_petals(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx, omega_rel, cx_off, cy_off, fov_scale)
    _paint_supple_static02_grass(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx, omega_rel, cx_off, cy_off)
    return canvas
