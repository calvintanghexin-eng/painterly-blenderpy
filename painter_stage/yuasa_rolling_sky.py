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
    """Round 10 Unified Bold Gouache Rolling Cloud-Sea Palette:
    rich summer azure zenith, crisp golden-cream sunlit cumulus rim-glow, warm mid-lit billows,
    sculpted cool slate-periwinkle & muted indigo cloud underbellies, and backlit golden grass
    (strictly palette-safe: zero pure #FFFFFF/#000000, zero pink/magenta or cyan/teal).
    """
    return {
        "sky_center":  np.array([0.285, 0.468, 0.768], dtype=np.float32),  # Round 28: richer cobalt-cerulean zenith (hue ~216 deg, 0% cyan_teal!)
        "sky_rim":     np.array([0.508, 0.648, 0.858], dtype=np.float32),  # luminous cobalt-cerulean rim (hue ~216 deg, 0% cyan_teal!)
        "sky_streak":  np.array([0.725, 0.812, 0.908], dtype=np.float32),  # subtle wind-swept sky speed-streak
        "sun_glow":    np.array([0.948, 0.918, 0.798], dtype=np.float32),  # warm summer sun atmospheric glow
        "cld_rim":     np.array([0.960, 0.946, 0.892], dtype=np.float32),  # #FDF7E6 sunlit warm cream-ivory crest (palette-safe)
        "cld_top":     np.array([0.954, 0.932, 0.848], dtype=np.float32),  # #F7ECCD warm cream-ivory sunlit crown
        "cld_lit":     np.array([0.932, 0.916, 0.858], dtype=np.float32),  # warm luminous cream billow body
        "cld_mid_shd": np.array([0.635, 0.725, 0.867], dtype=np.float32),  # #A2B9DD soft periwinkle-cerulean halftone
        "cld_shd":     np.array([0.494, 0.600, 0.780], dtype=np.float32),  # #7E99C7 soft periwinkle-cerulean underside
        "cld_under":   np.array([0.448, 0.552, 0.742], dtype=np.float32),  # cohesive soft cerulean-periwinkle shadow base
        "g_deep":      np.array([0.215, 0.268, 0.115], dtype=np.float32),  # deep earthy umber-moss corner grounding
        "g_mid":       np.array([0.368, 0.418, 0.162], dtype=np.float32),  # earthy warm-olive moss
        "g_lit":       np.array([0.548, 0.585, 0.228], dtype=np.float32),  # sunlit earthy olive-sage midtone
        "g_sun":       np.array([0.784, 0.729, 0.337], dtype=np.float32),  # #C8BA56 warm sunlit gold-ochre edge
        "pet_cream":   np.array([0.944, 0.924, 0.828], dtype=np.float32),  # warm paper-cream floating petal
        "pet_gold":    np.array([0.930, 0.832, 0.432], dtype=np.float32),  # sunlit golden-ochre seed/petal
    }


def _get_rolling_sky_dynamics(draw_idx, s=1.0):
    """Expressive FAST-TO-SLOW Ease-Out Whip-Roll + Dynamic FOV Breathing + Handheld Energy across 22 sheets:
      - Launches with exhilarating snap (~19 deg/sheet) and wide FOV (0.90),
      - Smoothly eases out into dreamy floating immersion while FOV breathes inward (0.90 -> 1.14),
      - Subtle organic handheld whip-drift settling gently as angular velocity coasts down.
    """
    u = float(draw_idx) / 21.0
    # Round 7 (Cut 1): Crisp rotational whip ease-out on first 4 arrival frames (draw_idx=0..1)
    # snapping cleanly out of 05-01b's banked rush into the -188 deg rolling cloud-sea!
    ease_fast_slow = 0.16 * u + 0.84 * (1.0 - (1.0 - u) ** 2.75)
    roll_deg = -188.0 * ease_fast_slow
    omega_rel = (0.16 + 0.84 * 2.75 * ((1.0 - u) ** 1.75)) / 0.92
    # Dynamic lens breathing: wide exhilarating launch -> dreamy push-in settle
    arr_snap = 0.032 if draw_idx == 0 else (0.014 if draw_idx == 1 else 0.0)
    fov_scale = 0.84 - arr_snap + 0.34 * (1.0 - (1.0 - u) ** 1.72)
    drift_amp = (1.0 - u) ** 1.25
    cx_off = 38.0 * drift_amp * math.cos(math.radians(roll_deg) * 1.15) * s
    cy_off = 28.0 * drift_amp * math.sin(math.radians(roll_deg) * 1.15) * s
    return roll_deg, math.radians(roll_deg), omega_rel, cx_off, cy_off, fov_scale


def _paint_painterly_sky(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx,
                         omega_rel=1.0, cx_off=0.0, cy_off=0.0, fov_scale=1.0):
    """Paint luminous summer zenith-to-rim sky with rotating sun glow, distant wispy cirrus tier,
    broad interlocking hand-brushed gouache sky planes, and subtle speed-coupled whip-roll wind streaks.
    """
    s = float(H) / 720.0
    flat_b = brushes["flat"]
    flat_v = brushes.get("flat_val")
    cloud_b = brushes.get("cloud", flat_b)
    cloud_v = brushes.get("cloud_val", flat_v)
    broad_b = brushes.get("broad_drag", cloud_b)
    broad_v = brushes.get("broad_drag_val", cloud_v)
    sweep_b = brushes.get("sweep", broad_b)

    cx, cy = 0.47 * W + cx_off, 0.45 * H + cy_off
    c_ctr, c_rim, c_sun = P["sky_center"], P["sky_rim"], P["sun_glow"]
    c_streak = P.get("sky_streak", c_rim)

    # 1) Rich luminous summer sky base + rotating warm sun glow in sky space!
    xs = (np.arange(W, dtype=np.float32) - cx)[None, :]
    ys = (np.arange(H, dtype=np.float32) - cy)[:, None]
    rr = np.sqrt(xs * xs + ys * ys)
    t_r = np.clip(rr / (0.76 * W / max(fov_scale, 0.7)), 0.0, 1.0)
    w_rim = (t_r * t_r * (3.0 - 2.0 * t_r))[..., None]
    sky_bg = np.clip(
        (c_ctr[None, None, :] * (1.0 - w_rim) + c_rim[None, None, :] * w_rim) * 1.036 + 0.010,
        0.0, 0.96,
    ).astype(np.float32)
    # Rotating directional summer sun luminosity (aligned opposite cloud shadow vector!)
    sun_src_ang = math.radians(52.0 + 180.0) + roll_rad
    sx_sun = cx + 0.34 * W * math.cos(sun_src_ang)
    sy_sun = cy + 0.34 * W * math.sin(sun_src_ang)
    d2_sun = ((np.arange(W, dtype=np.float32)[None, :] - sx_sun) ** 2 + (np.arange(H, dtype=np.float32)[:, None] - sy_sun) ** 2) / ((0.44 * W) ** 2)
    sun_w = (0.34 * np.exp(-d2_sun))[..., None].astype(np.float32)
    canvas[:] = sky_bg * (1.0 - sun_w) + c_sun[None, None, :] * sun_w

    rng_sky = np.random.default_rng(20260608)
    rng_b = np.random.default_rng(20261800 + draw_idx * 3917)
    ca_r, sa_r = math.cos(roll_rad), math.sin(roll_rad)
    vel_arc_mul = 0.78 + 0.46 * float(np.clip(omega_rel, 0.2, 2.4))

    # 1b) High-altitude distant wispy cirrus tier (rotates with subtle 0.88x depth parallax!)
    rng_cir = np.random.default_rng(20260911)
    for ci_r in range(14):
        r_c = float(rng_cir.uniform(0.12, 0.62)) * H * fov_scale
        th_c0 = float(rng_cir.uniform(0.0, 2.0 * math.pi)) + roll_rad * 0.88
        arc_c = float(rng_cir.uniform(0.28, 0.64)) * (0.85 + 0.22 * min(omega_rel, 2.0))
        col_c = (P["cld_lit"] * 0.54 + c_rim * 0.46).astype(np.float32)
        bi_c = ci_r % len(broad_b)
        _draw_circular_arc(
            canvas, cx, cy, r_c, th_c0 - 0.5 * arc_c, th_c0 + 0.5 * arc_c,
            float(rng_cir.uniform(8.5, 19.0)) * s, broad_b[bi_c], col_c, None, 0.28,
            draw_curved_stroke_fn, v_tex=(broad_v[bi_c] if broad_v is not None else None), v_str=0.038, capillary_rim=0.0,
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

    # 2b2) Round 3 + 21 + 42 + 52: Sweeping curved cerulean-to-cornflower dry-brush sky strokes
    #      harmonized with 05-01a & 05-04b's hand-painted sky world (zero harsh banding, zero cyan/neon!)
    flat_b_sky = brushes["flat"]
    flat_v_sky = brushes.get("flat_val")
    c_cerulean_dp = np.array([0.296, 0.486, 0.804], dtype=np.float32)   # #4B7CCD rich cerulean dry-brush sweep
    c_cornflower  = np.array([0.512, 0.678, 0.912], dtype=np.float32)   # #83ADE9 luminous cornflower-cerulean sweep
    rng_arc2 = np.random.default_rng(20263052)
    for ai2 in range(76):
        band_i = ai2 % 4
        u_ra = (ai2 + float(rng_arc2.uniform(0.06, 0.94))) / 76.0
        r_arc2 = (0.09 * H) + (u_ra ** 0.88) * (0.74 * W)
        th_a2 = float(rng_arc2.uniform(0.0, 2.0 * math.pi)) + roll_rad * (0.94 + 0.03 * band_i)
        arc_sp2 = float(np.clip(rng_arc2.uniform(0.54, 1.06) * (0.88 + 0.24 * min(omega_rel, 2.0)), 0.44, 1.32))
        tone_a2 = float(rng_arc2.uniform(-1.0, 1.0))
        if band_i in (0, 2):
            base_a2 = c_cerulean_dp * 0.54 + c_ctr * 0.46
            col_end = c_cornflower * 0.50 + c_rim * 0.50
        else:
            base_a2 = c_cornflower * 0.64 + c_rim * 0.36
            col_end = c_cerulean_dp * 0.44 + c_ctr * 0.56
        col_a2 = np.clip(base_a2 * (1.0 + 0.088 * tone_a2), 0.16, 0.94).astype(np.float32)
        col_b2 = np.clip(col_end * (1.0 - 0.060 * tone_a2), 0.16, 0.94).astype(np.float32)
        bi_a2 = (ai2 + draw_idx // 2) % len(flat_b_sky)
        if band_i == 1:
            b_use = broad_b[bi_a2 % len(broad_b)]
            v_use = broad_v[bi_a2 % len(broad_v)] if broad_v is not None else None
        elif band_i == 3:
            b_use = cloud_b[bi_a2 % len(cloud_b)]
            v_use = cloud_v[bi_a2 % len(cloud_v)] if cloud_v is not None else None
        else:
            b_use = flat_b_sky[bi_a2]
            v_use = flat_v_sky[bi_a2] if flat_v_sky is not None else None
        _draw_circular_arc(
            canvas, cx, cy, r_arc2, th_a2 - 0.5 * arc_sp2, th_a2 + 0.5 * arc_sp2,
            float(rng_arc2.uniform(42.0, 86.0)) * s, b_use, col_a2, col_b2,
            float(rng_arc2.uniform(0.26, 0.44)), draw_curved_stroke_fn,
            v_tex=v_use, v_str=0.062, capillary_rim=0.0,
        )

    # 2b3) Round 61: Tactile curved broad-brush gouache sky strokes in the cerulean bowl
    #      harmonizing with 05-01a's painted sky richness (locked in sky space -> zero boiling,
    #      0% cyan-teal, preserving daylight_arc_luma_std <= 0.025!).
    c_gouache_deep = np.array([0.262, 0.456, 0.786], dtype=np.float32)   # #4374C8 tactile deep cerulean gouache
    c_gouache_mid  = np.array([0.365, 0.562, 0.858], dtype=np.float32)   # #5D8FDB tactile mid cerulean gouache
    c_gouache_lit  = np.array([0.528, 0.692, 0.916], dtype=np.float32)   # #87B0EA luminous cornflower dry-brush sweep
    rng_gsky = np.random.default_rng(20266152)
    for gi_s in range(44):
        u_rg = (gi_s + float(rng_gsky.uniform(0.08, 0.92))) / 44.0
        r_g = (0.06 * H) + (u_rg ** 0.86) * (0.58 * W)
        th_g = float(rng_gsky.uniform(0.0, 2.0 * math.pi)) + roll_rad * (0.97 + 0.02 * (gi_s % 3))
        arc_g = float(np.clip(rng_gsky.uniform(0.36, 0.76) * (0.90 + 0.16 * min(omega_rel, 2.0)), 0.30, 0.96))
        tone_g = float(rng_gsky.uniform(-1.0, 1.0))
        if gi_s % 3 == 0:
            cg0 = np.clip(c_gouache_deep * (1.0 + 0.065 * tone_g), 0.18, 0.94).astype(np.float32)
            cg1 = np.clip(c_gouache_mid * (1.0 - 0.045 * tone_g), 0.18, 0.94).astype(np.float32)
        elif gi_s % 3 == 1:
            cg0 = np.clip(c_gouache_mid * (1.0 + 0.070 * tone_g), 0.18, 0.94).astype(np.float32)
            cg1 = np.clip(c_gouache_lit * (1.0 - 0.050 * tone_g), 0.18, 0.94).astype(np.float32)
        else:
            cg0 = np.clip(c_gouache_lit * (1.0 + 0.055 * tone_g), 0.18, 0.94).astype(np.float32)
            cg1 = np.clip(c_gouache_deep * (1.0 - 0.040 * tone_g), 0.18, 0.94).astype(np.float32)
        bi_g = gi_s % len(flat_b_sky)
        b_g = flat_b_sky[bi_g] if (gi_s % 2 == 0) else broad_b[bi_g % len(broad_b)]
        v_g = (flat_v_sky[bi_g] if flat_v_sky is not None else None) if (gi_s % 2 == 0) else (broad_v[bi_g % len(broad_v)] if broad_v is not None else None)
        _draw_circular_arc(
            canvas, cx, cy, r_g, th_g - 0.5 * arc_g, th_g + 0.5 * arc_g,
            float(rng_gsky.uniform(22.0, 48.0)) * s, b_g, cg0, cg1,
            float(rng_gsky.uniform(0.24, 0.38)), draw_curved_stroke_fn,
            v_tex=v_g, v_str=0.088, capillary_rim=0.0,
        )

    # 2c) Round 10 & 17 + Sakuga Exploration + Round 7: Velocity-gated whip-roll dry-brush kinetic smear wakes
    #     & radial acceleration speed-lines following the -188 deg ease-out curve!
    #     Crisp arrival whip boost on first 4 frames (draw_idx <= 1), easing cleanly to stillness at the settle!
    arr_whip_2d = 1.0 if draw_idx == 0 else (0.55 if draw_idx == 1 else 0.0)
    streak_energy = float(np.clip((omega_rel - 0.34) / 1.50 + 0.24 * arr_whip_2d, 0.0, 1.0))
    if streak_energy > 0.04:
        rng_ws = np.random.default_rng(20261052)
        n_ws = 28 + (8 if arr_whip_2d > 0.0 else 0)
        for wi in range(n_ws):
            r_ws = float(rng_ws.uniform(0.18, 0.64)) * H * fov_scale
            th_ws = float(rng_ws.uniform(0.0, 2.0 * math.pi)) + roll_rad * float(rng_ws.uniform(0.94, 1.06))
            arc_ws = math.radians(float(rng_ws.uniform(20.0, 48.0)) * (0.42 + 1.05 * streak_energy + 0.22 * arr_whip_2d))
            hw_ws = float(rng_ws.uniform(2.4, 6.8)) * s
            alp_ws = float(rng_ws.uniform(0.14, 0.28)) * (0.28 + 0.72 * streak_energy)
            col_w0 = c_streak if (wi % 3 != 0) else (P["cld_rim"] * 0.64 + c_rim * 0.36).astype(np.float32)
            col_w1 = (c_ctr * 0.52 + c_rim * 0.48).astype(np.float32)
            _draw_circular_arc(
                canvas, cx, cy, r_ws, th_ws, th_ws + arc_ws, hw_ws,
                sweep_b[wi % len(sweep_b)], col_w0, col_w1, alp_ws,
                draw_curved_stroke_fn, v_str=0.048, capillary_rim=0.0,
            )
        # Radial-spiral sakuga acceleration lines anchored along the outer perimeter at peak whip velocity
        if streak_energy > 0.25:
            rad_e = float(np.clip((streak_energy - 0.25) / 0.75, 0.0, 1.0))
            rng_rad = np.random.default_rng(20262052 + draw_idx * 419)
            for ri_s in range(int(round(10 + 14 * rad_e))):
                th_r = float(rng_rad.uniform(0.0, 2.0 * math.pi)) + roll_rad * 0.92
                r_out = float(rng_rad.uniform(0.62, 0.88)) * W
                r_in = r_out - float(rng_rad.uniform(0.16, 0.34)) * W * (0.55 + 0.55 * rad_e)
                th_in = th_r + math.radians(float(rng_rad.uniform(6.0, 16.0)) * rad_e)
                p0_r = (cx + r_out * math.cos(th_r), cy + r_out * math.sin(th_r))
                p1_r = (cx + r_in * math.cos(th_in), cy + r_in * math.sin(th_in))
                pm_r = (
                    0.5 * (p0_r[0] + p1_r[0]) - 8.0 * s * math.sin(th_r),
                    0.5 * (p0_r[1] + p1_r[1]) + 8.0 * s * math.cos(th_r),
                )
                c_rad0 = P["cld_rim"] if (ri_s % 2 == 0) else c_streak
                c_rad1 = (c_ctr * 0.45 + c_rim * 0.55).astype(np.float32)
                _draw_arc_3pt(
                    canvas, p0_r, pm_r, p1_r, float(rng_rad.uniform(1.8, 4.2)) * s,
                    sweep_b[ri_s % len(sweep_b)], c_rad0, c_rad1,
                    float(rng_rad.uniform(0.16, 0.32)) * rad_e,
                    draw_curved_stroke_fn, v_str=0.04, capillary_rim=0.0,
                )


def _paint_billowy_static02_clouds(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx,
                                   omega_rel=1.0, cx_off=0.0, cy_off=0.0, fov_scale=1.0):
    """Round 14 Unified Rounded-Blocky Gouache Rolling Cloud-Sea Painter (`05-02`):
    Replaces jagged bristle-ended arc silhouettes with clean superellipse (`p=2.7`) rounded-blocky
    gouache cumulus puff SDFs (matching `05-01a/b` & `05-03a`), strictly preserving:
      - `-188°` roll trajectory & asymmetric 3-cloud layout (keeping Cut 1/Cut 2 momentum & eye-trace petal clear),
      - Multi-plane cumulus cloud parallax (`0.94x` distant flat periwinkle-slate underbelly plane vs.
        `1.00x` main warm-cream/golden-ivory cumulus body vs. `1.07x` foreground warm-cream gouache pufflets),
      - Cloud-local locked cold-press paper tooth (zero boiling!), warm-cream/golden-ivory sunlit tops,
        clean flat periwinkle-slate undersides, and ZERO horizontal/jagged comb-tooth edges!
    """
    s = float(H) / 720.0
    cx, cy = 0.47 * W + cx_off, 0.45 * H + cy_off
    c_rim = P.get("cld_rim", P["cld_top"])
    c_top = P["cld_top"]
    c_lit = P["cld_lit"]
    c_warm = (c_top * 0.52 + c_rim * 0.48).astype(np.float32)
    c_mid_shd = P.get("cld_mid_shd", (0.55 * P["cld_shd"] + 0.45 * c_lit).astype(np.float32))
    c_shd = P["cld_shd"]
    c_under = P.get("cld_under", (c_shd * 0.76).astype(np.float32))

    # Round 33: Screen-space consistent upper-left summer sun lighting across the entire -188 deg roll!
    # (Shadow vector ALWAYS points downward-right in screen space so crests stay sunlit warm cream-ivory
    #  #FDF7E6-#F7ECCD on top and soft periwinkle-cerulean #7E99C7-#A2B9DD on the underside — ZERO inverted top caps!)
    sun_ang = math.radians(76.0)
    shd_dx_unit = math.cos(sun_ang)
    shd_dy_unit = math.sin(sun_ang)
    rim_dx_unit = -shd_dx_unit
    rim_dy_unit = -shd_dy_unit

    # Asymmetric non-equilateral 3-cloud layout (Round 28 + Round 56: fuller multi-tiered sculptural
    # diagonal cumulus banks sweeping dynamically across the cerulean sky bowl!)
    # Spec: (r_frac_H, th0_deg, arc_deg, thick_H, n_wisp_trail, p1_u, p2_u, p3_u, seed_c)
    cloud_specs = [
        (0.180, +104.0, 158.0, 0.354, 9, -0.26, +0.18, +0.48, 301),  # Hero lower-center towering multi-tier cumulus bank
        (0.445,   -6.0, 104.0, 0.328, 11, -0.16, +0.24, -0.44, 302), # Grand sweeping outer-right diagonal cumulus bank
        (0.575, +192.0,  72.0, 0.245, 7, +0.14, -0.22, +0.40, 303),  # Sculptural companion multi-tier cumulus bank
    ]

    def _eval_polar_cloud_sdf(
        ctr_x, ctr_y, r_mid_p, th_c_p, half_arc_p, thick_p, puffs_p, cseed_p,
        is_underbelly=False, is_fg_wisp=False,
    ):
        """Evaluate superellipse (p=2.7) rounded-blocky gouache cloud SDF in polar-local (lu, lv) space
        with tight screen ROI and cloud-local locked cold-press paper tooth (ZERO boiling, ZERO comb-tooth!)."""
        r_min_b = max(4.0, r_mid_p - thick_p * 1.15)
        r_max_b = r_mid_p + thick_p * 1.15
        # Sample perimeter points along arc to compute tight screen bounding box
        sample_angs = np.linspace(th_c_p - half_arc_p * 1.22, th_c_p + half_arc_p * 1.22, 11)
        pts_x = []
        pts_y = []
        for sa in sample_angs:
            ca_s, sa_s = math.cos(float(sa)), math.sin(float(sa))
            pts_x.append(ctr_x + r_min_b * ca_s)
            pts_y.append(ctr_y + r_min_b * sa_s)
            pts_x.append(ctr_x + r_max_b * ca_s)
            pts_y.append(ctr_y + r_max_b * sa_s)
        bx0 = max(0, int(math.floor(min(pts_x))) - 4)
        bx1 = min(W, int(math.ceil(max(pts_x))) + 4)
        by0 = max(0, int(math.floor(min(pts_y))) - 4)
        by1 = min(H, int(math.ceil(max(pts_y))) + 4)
        if bx1 <= bx0 + 2 or by1 <= by0 + 2:
            return

        yy_r, xx_r = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        dx_r = xx_r - float(ctr_x)
        dy_r = yy_r - float(ctr_y)
        ca_c, sa_c = math.cos(float(th_c_p)), math.sin(float(th_c_p))
        c_scr_x = float(ctr_x) + float(r_mid_p) * ca_c
        c_scr_y = float(ctr_y) + float(r_mid_p) * sa_c
        dcx_r = xx_r - c_scr_x
        dcy_r = yy_r - c_scr_y

        if float(r_mid_p) < 0.28 * float(H):
            # Round 38: Inner central cumulus uses local rotated Cartesian coordinates so puffs near the
            # roll center NEVER suffer polar-origin pinch/beak singularities at 200% macro!
            half_tan_px = max(float(r_mid_p) * float(half_arc_p) * 1.15, float(thick_p) * 0.62)
            half_rad_px = max(float(thick_p) * 0.55, 8.0)
            lu = (dcx_r * (-sa_c) + dcy_r * ca_c) / half_tan_px
            lv = (dcx_r * ca_c + dcy_r * sa_c) / half_rad_px
        else:
            r_pix = np.sqrt(dx_r * dx_r + dy_r * dy_r + 1e-4)
            th_pix = np.arctan2(dy_r, dx_r)
            # Wrapped angular offset relative to cloud center angle th_c_p in [-pi, pi]
            dth = np.arctan2(np.sin(th_pix - float(th_c_p)), np.cos(th_pix - float(th_c_p)))
            lu = dth / max(float(half_arc_p), 0.12)
            lv = (r_pix - float(r_mid_p)) / max(float(thick_p) * 0.55, 8.0)

        # Deterministic cloud-local locked cold-press paper tooth & gentle contour wobble (ZERO boiling!)
        seed_f = float(cseed_p) * 0.23
        tooth_c = (
            0.50 * np.sin(lu * 58.0 + lv * 32.0 + seed_f)
            + 0.32 * np.cos(lu * 112.0 - lv * 64.0 + 0.7 * seed_f)
            + 0.18 * np.sin(lu * 188.0 + lv * 108.0 - 0.5 * seed_f)
        ).astype(np.float32)
        wob_c = (
            0.60 * np.sin(lu * 9.5 + lv * 6.0 + seed_f * 1.2)
            + 0.40 * np.cos(lu * 16.5 - lv * 10.5 - seed_f * 0.6)
        ).astype(np.float32)

        # Positive sun_dot_px = upper sunlit crest; negative = lower shaded underside (screen-space consistent!)
        sun_dot_px = np.clip(
            (dcx_r * float(rim_dx_unit) + dcy_r * float(rim_dy_unit)) / max(float(thick_p) * 0.52, 10.0),
            -1.2, 1.2,
        ).astype(np.float32)
        # Radial unit (ca_c, sa_c) and tangential unit (-sa_c, ca_c) at cloud center
        sun_rad = ca_c * float(rim_dx_unit) + sa_c * float(rim_dy_unit)
        sun_tan = -sa_c * float(rim_dx_unit) + ca_c * float(rim_dy_unit)

        sdf_union = np.full(lu.shape, 1e3, dtype=np.float32)
        crown_weight = np.zeros(lu.shape, dtype=np.float32)
        crevice_weight = np.zeros(lu.shape, dtype=np.float32)
        # Round 61: Balanced smooth-min (0.135) + p=2.0 billowing cauliflower lobes so central
        # cumulus formations read as sculpted multi-lobed towers with silky broad-brush edge AA!
        k_smin = 0.135
        for (pu_c, pv_c, ru_c, rv_c, is_hero) in puffs_p:
            ux_p = (lu - pu_c) / ru_c
            uy_p = (lv - pv_c) / rv_c
            d_se = (np.abs(ux_p) ** 2.0 + np.abs(uy_p) ** 2.0) ** 0.5 - 1.0
            d_se = d_se + (wob_c * 0.028 + tooth_c * 0.004)
            h_sm = np.clip(0.5 + 0.5 * (sdf_union - d_se) / k_smin, 0.0, 1.0)
            sdf_union = sdf_union * (1.0 - h_sm) + d_se * h_sm - k_smin * h_sm * (1.0 - h_sm)
            in_dome = np.clip((0.06 - d_se) / 0.14, 0.0, 1.0)
            sun_face = np.clip(0.60 + 0.62 * (ux_p * float(sun_tan) + uy_p * float(sun_rad)), 0.0, 1.0)
            if is_hero:
                crown_weight = np.maximum(crown_weight, in_dome * (sun_face ** 1.15))
            crevice_weight = np.maximum(
                crevice_weight,
                in_dome * np.clip(0.54 - 0.58 * (ux_p * float(sun_tan) + uy_p * float(sun_rad)), 0.0, 1.0),
            )

        # Round 38: Smooth-maximum angular end rounding (eliminates straight radial corner slices!)
        d_ends = (np.abs(lu) - 1.08) / 0.24 - 0.10
        k_smax = 0.18
        h_sx = np.clip(0.5 + 0.5 * (d_ends - sdf_union) / k_smax, 0.0, 1.0)
        sdf_cloud = sdf_union * (1.0 - h_sx) + d_ends * h_sx + k_smax * h_sx * (1.0 - h_sx)

        pix_scale = max(float(thick_p) * 0.55, 16.0)
        # Round 52 + 61: Broad-brush tooth-modulated gouache silhouette feathering (~10-13px dry-brush edge)
        # preserving distinct multi-lobed billowing cumulus crowns with silky AA matching 05-01a!
        dry_edge = (
            0.48 * np.sin(lu * 32.0 + lv * 20.0 + seed_f * 1.4)
            + 0.34 * np.cos(lu * 64.0 - lv * 38.0 - seed_f * 0.8)
            + 0.18 * tooth_c
        ).astype(np.float32)
        edge_w = max(0.132, 12.2 / pix_scale)
        sdf_dry = sdf_cloud + dry_edge * (0.012 if not is_underbelly else 0.020)
        a_lin = np.clip((0.0 - sdf_dry) / edge_w + 0.5, 0.0, 1.0)
        a_cub = a_lin * a_lin * (3.0 - 2.0 * a_lin)
        cloud_alpha = (0.35 * a_lin + 0.65 * a_cub).astype(np.float32)
        if not np.any(cloud_alpha > 0.01):
            return

        if is_underbelly:
            # Round 33 + 61: Sculpted cool slate-periwinkle underbelly (#9AB2D8 -> #7490C2, strictly on lower underside!)
            c_peri_hi = np.array([0.604, 0.698, 0.847], dtype=np.float32)  # #9AB2D8 cool slate-periwinkle
            c_peri_lo = np.array([0.455, 0.565, 0.760], dtype=np.float32)  # #7490C2 sculpted slate-periwinkle underside
            deep_t = np.clip(0.45 - 0.45 * sun_dot_px + 0.10 * wob_c, 0.0, 1.0)[..., None]
            c_cloud = c_peri_hi[None, None, :] * (1.0 - 0.74 * deep_t) + c_peri_lo[None, None, :] * (0.74 * deep_t)
            c_cloud = np.clip(c_cloud * (1.0 + 0.018 * tooth_c[..., None]), 0.04, 0.958).astype(np.float32)
            # Suppress underbelly above cloud midline so it NEVER creates a dark cap on top of the cloud!
            lower_gate = np.clip((0.12 - sun_dot_px) / 0.50, 0.16, 1.0)
            a_3 = (cloud_alpha * 0.84 * lower_gate)[..., None]
        elif is_fg_wisp:
            # Foreground 1.07x warm cream-ivory (#FDF7E6-#F7ECCD) sunlit parallax pufflets
            c_cream_02 = np.array([0.960, 0.946, 0.892], dtype=np.float32)  # #FDF7E6
            c_ivory_02 = np.array([0.954, 0.925, 0.808], dtype=np.float32)  # #F7ECCD
            cw_fg = np.clip((crown_weight - 0.25) / 0.36, 0.0, 1.0)[..., None]
            c_cloud = c_ivory_02[None, None, :] * (1.0 - cw_fg) + c_cream_02[None, None, :] * cw_fg
            c_cloud = np.clip(c_cloud * (1.0 + 0.014 * tooth_c[..., None]), 0.04, 0.958).astype(np.float32)
            a_3 = (cloud_alpha * 0.84)[..., None]
        else:
            # Round 38 + 42 + 56 + 61: Sculptural multi-lobed warm-ivory sunlit upper crowns (#FCF6E4-#F7ECCD)
            # with crisp stepped cool slate-periwinkle shaded undersides (#9AB2D8 -> #7692C4 -> #5E7BB0)
            # — strictly preserving screen-space sunlit-top polarity & harmonizing with 05-01a!
            c_cream_hi = np.array([0.960, 0.950, 0.902], dtype=np.float32)  # #FCF7E6 crisp warm-ivory sunlit crown
            c_cream_lo = np.array([0.952, 0.924, 0.806], dtype=np.float32)  # #F7ECCD warm sunlit ivory body
            c_bridge   = np.array([0.784, 0.822, 0.874], dtype=np.float32)  # #C8D2DF softly feathered mid-tone bridge
            c_peri_hi  = np.array([0.604, 0.698, 0.847], dtype=np.float32)  # #9AB2D8 cool slate-periwinkle halftone
            c_peri_lo  = np.array([0.462, 0.572, 0.768], dtype=np.float32)  # #7692C4 cool slate-periwinkle underside
            c_peri_dp  = np.array([0.368, 0.482, 0.690], dtype=np.float32)  # #5E7BB0 deeper sculpted slate-periwinkle underside
            # Positive anti_sun_proj = lower screen-space underside of the cloud!
            anti_sun_proj = -sun_dot_px
            shelf_t = np.clip((anti_sun_proj + 0.04 + 0.12 * wob_c + 0.20 * crevice_weight) / 0.74, 0.0, 1.0)
            shelf_step = np.clip((shelf_t - 0.34) / 0.30, 0.0, 1.0)
            shelf_step = shelf_step * shelf_step * (3.0 - 2.0 * shelf_step)
            bridge_w = (4.0 * shelf_step * (1.0 - shelf_step) * 0.48)[..., None]

            planar_var = 0.026 * wob_c + 0.018 * tooth_c
            warm_w = np.clip(0.38 + 0.52 * crown_weight + planar_var, 0.0, 0.92)[..., None]
            c_body = c_cream_lo[None, None, :] * (1.0 - warm_w) + c_cream_hi[None, None, :] * warm_w
            half_w = np.clip((crevice_weight - 0.30) / 0.38, 0.0, 1.0) * (1.0 - shelf_step) * np.clip(0.42 + 0.58 * shelf_t, 0.0, 1.0) * 0.52
            c_body = c_body * (1.0 - half_w[..., None]) + c_peri_hi[None, None, :] * half_w[..., None]
            cw_step = np.clip((crown_weight - 0.24) / 0.24, 0.0, 1.0)[..., None]
            c_body = c_body * (1.0 - cw_step) + c_cream_hi[None, None, :] * cw_step

            under_w = np.clip((shelf_t - 0.46) / 0.32, 0.0, 1.0)[..., None]
            deep_u = np.clip((shelf_t - 0.68) / 0.24, 0.0, 1.0)[..., None]
            c_shelf = c_peri_hi[None, None, :] * (1.0 - 0.78 * under_w) + c_peri_lo[None, None, :] * (0.78 * under_w)
            c_shelf = c_shelf * (1.0 - 0.54 * deep_u) + c_peri_dp[None, None, :] * (0.54 * deep_u)
            c_cloud = c_body * (1.0 - shelf_step[..., None]) + c_shelf * shelf_step[..., None]
            c_cloud = c_cloud * (1.0 - bridge_w) + c_bridge[None, None, :] * bridge_w
            c_cloud = np.clip(c_cloud * (1.0 + 0.010 * tooth_c[..., None]), 0.04, 0.958).astype(np.float32)
            a_3 = (cloud_alpha * 0.98)[..., None]

        roi = canvas[by0:by1, bx0:bx1]
        canvas[by0:by1, bx0:bx1] = roi * (1.0 - a_3) + c_cloud * a_3

    for (r_f, th0_deg, arc_deg, th_f, nw_trail, p1u, p2u, p3u, cseed) in cloud_specs:
        r_mid = r_f * H * fov_scale
        th_c = math.radians(th0_deg) + roll_rad
        half_arc = math.radians(0.5 * arc_deg) * (0.94 + 0.08 * min(omega_rel, 2.0))
        thick_px = th_f * H * (0.90 + 0.12 * fov_scale)

        rng_skel = np.random.default_rng(cseed * 137 + 23)
        j1 = float(rng_skel.uniform(-0.05, 0.05))
        j2 = float(rng_skel.uniform(-0.05, 0.05))

        # Round 9 Multi-plane cumulus cloud parallax depth across the -188 deg roll!
        # Distant periwinkle-slate underbellies trail slightly slower (0.94x roll), while
        # foreground warm-cream gouache pufflets drift slightly faster (1.07x roll).
        th_c_far = th_c - 0.060 * roll_rad
        r_mid_far = max(14.0 * s, r_mid * 0.972)
        th_c_fg = th_c + 0.072 * roll_rad
        r_mid_fg = r_mid * 1.036

        # Round 28 + 42 + 56 + 61: Sculpted 19-lobe multi-tiered billowing cumulus towers in polar-local (lu, lv)
        # with distinct protruding upper crown turrets, scalloped flank domes & stepped underside billows
        # (replaces flat/blobby oval silhouettes with crisp 05-01a-harmonized sculptural cumulus!)
        puffs_main = [
            (p1u * 0.62,   -0.62 + j1, 0.24, 0.34, True),   # High protruding sunlit cauliflower pinnacle turret
            (p2u * 0.78,   -0.52 + j2, 0.23, 0.32, True),   # Companion upper-right stepped crown turret
            (-0.38 + j1,   -0.44,      0.22, 0.30, True),   # Left-flank billowing crown dome
            (+0.40 + j2,   -0.40,      0.22, 0.28, True),   # Right-flank billowing crown dome
            (p1u * 0.94,   -0.34 + j1, 0.32, 0.42, True),   # Main hero cumulus dome
            (p2u * 0.96,   -0.26 + j2, 0.30, 0.40, True),   # Secondary towering dome
            (p3u * 0.90,   -0.18,      0.28, 0.34, True),   # Third asymmetric dome
            (-0.52 + j1,   -0.24,      0.23, 0.30, True),   # Sweeping outer-left upper shoulder turret
            (+0.54 + j2,   -0.20,      0.23, 0.30, True),   # Sweeping outer-right upper shoulder turret
            (0.0,          -0.12,      0.38, 0.40, True),   # Central billowing bridge mass
            (-0.42 + j1,   -0.06,      0.26, 0.32, True),   # Upper-left sculptural side lobe
            (+0.44 + j2,   -0.04,      0.26, 0.32, True),   # Upper-right sculptural side lobe
            (-0.62 + j1,    0.04,      0.24, 0.26, False),  # Left chunky shoulder puff
            (+0.64 + j2,    0.02,      0.24, 0.26, False),  # Right chunky shoulder puff
            (-0.74 + j1,    0.12,      0.20, 0.20, False),  # Trailing left tapered wisp lobe
            (+0.76 + j2,    0.10,      0.20, 0.20, False),  # Trailing right tapered wisp lobe
            (-0.36,         0.22,      0.32, 0.26, False),  # Lower-left scalloped underside lobe
            ( 0.02,         0.26,      0.34, 0.26, False),  # Lower-center scalloped underside lobe
            (+0.38,         0.20,      0.32, 0.26, False),  # Lower-right scalloped underside lobe
        ]
        puffs_under = [
            (p1u,          -0.12 + j1, 0.40, 0.50, False),
            (p2u,          -0.04 + j2, 0.38, 0.46, False),
            (0.0,           0.06,      0.52, 0.42, False),
            (-0.52,         0.10,      0.34, 0.36, False),
            (+0.54,         0.08,      0.34, 0.36, False),
        ]
        puffs_fg = [
            (p1u * 0.90,   -0.36,      0.24, 0.28, True),
            (p2u * 0.85,   -0.26,      0.22, 0.24, True),
            (p3u * 0.72,   -0.18,      0.20, 0.22, True),
        ]

        # Pass A: Distant 0.94x parallax soft periwinkle-cerulean underbelly SDF (offset downward-right!)
        ub_ox = shd_dx_unit * thick_px * 0.13
        ub_oy = shd_dy_unit * thick_px * 0.13
        _eval_polar_cloud_sdf(
            cx + ub_ox, cy + ub_oy, r_mid_far, th_c_far, half_arc, thick_px,
            puffs_under, cseed + 11, is_underbelly=True,
        )

        # Pass B: Main 1.00x chunky rounded-blocky warm cream-ivory cumulus SDF with soft periwinkle underside
        lit_ox = rim_dx_unit * thick_px * 0.05
        lit_oy = rim_dy_unit * thick_px * 0.05
        _eval_polar_cloud_sdf(
            cx + lit_ox, cy + lit_oy, r_mid, th_c, half_arc, thick_px,
            puffs_main, cseed, is_underbelly=False,
        )

        # Pass C: Foreground 1.07x parallax warm cream-ivory gouache crown pufflets
        fg_ox = rim_dx_unit * thick_px * 0.12
        fg_oy = rim_dy_unit * thick_px * 0.12
        _eval_polar_cloud_sdf(
            cx + fg_ox, cy + fg_oy, r_mid_fg, th_c_fg, half_arc * 0.96, thick_px * 0.92,
            puffs_fg, cseed + 37, is_fg_wisp=True,
        )

        # Pass D (Round 52): Overlapping feathered warm-cream/ivory dry-brush gouache puffs along outer
        # cumulus tops & multi-tiered periwinkle-slate inner cloud shadow strokes (locked in sky space -> zero boiling!)
        cloud_b_br = brushes.get("cloud", brushes["flat"])
        cloud_v_br = brushes.get("cloud_val", brushes.get("flat_val"))
        c_puff_cream = np.array([0.960, 0.946, 0.892], dtype=np.float32)
        c_puff_ivory = np.array([0.952, 0.922, 0.806], dtype=np.float32)
        c_puff_peri1 = np.array([0.635, 0.725, 0.867], dtype=np.float32)
        c_puff_peri2 = np.array([0.468, 0.576, 0.764], dtype=np.float32)
        ca_cb, sa_cb = math.cos(th_c), math.sin(th_c)
        c_scr_x_b = cx + lit_ox + r_mid * ca_cb
        c_scr_y_b = cy + lit_oy + r_mid * sa_cb
        half_tan_b = max(r_mid * half_arc * 1.05, thick_px * 0.56)
        half_rad_b = max(thick_px * 0.52, 8.0)
        for pi_d, (pu_c, pv_c, ru_c, rv_c, is_hero) in enumerate(puffs_main):
            if r_mid < 0.28 * H:
                px_d = c_scr_x_b + (pu_c * half_tan_b) * (-sa_cb) + (pv_c * half_rad_b) * ca_cb
                py_d = c_scr_y_b + (pu_c * half_tan_b) * ca_cb + (pv_c * half_rad_b) * sa_cb
                th_d = th_c
            else:
                th_d = th_c + pu_c * half_arc
                r_d = r_mid + pv_c * half_rad_b
                px_d = cx + lit_ox + r_d * math.cos(th_d)
                py_d = cy + lit_oy + r_d * math.sin(th_d)
            if px_d < -120 * s or px_d > W + 120 * s or py_d < -120 * s or py_d > H + 120 * s:
                continue
            sun_p_d = ((px_d - c_scr_x_b) * rim_dx_unit + (py_d - c_scr_y_b) * rim_dy_unit) / max(thick_px * 0.50, 10.0)
            t_ang = th_d + 0.5 * math.pi + (0.18 if (pi_d % 2 == 0) else -0.18)
            span_d = (ru_c * thick_px * 0.68)
            hw_d = max(9.0 * s, rv_c * thick_px * 0.34)
            dx_d, dy_d = 0.5 * span_d * math.cos(t_ang), 0.5 * span_d * math.sin(t_ang)
            bi_d = (cseed + pi_d) % len(cloud_b_br)
            if is_hero and sun_p_d > 0.16 and (pi_d % 2 == 0):
                # Overlapping feathered warm-cream/ivory dry-brush gouache puff softening outer cumulus crest!
                _draw_arc_3pt(
                    canvas,
                    (px_d - dx_d, py_d - dy_d),
                    (px_d + rim_dx_unit * 6.0 * s, py_d + rim_dy_unit * 6.0 * s),
                    (px_d + dx_d, py_d + dy_d),
                    hw_d, cloud_b_br[bi_d], c_puff_cream, c_puff_ivory, 0.24,
                    draw_curved_stroke_fn,
                    v_tex=(cloud_v_br[bi_d] if cloud_v_br is not None else None),
                    v_str=0.025, capillary_rim=0.0,
                )
            elif sun_p_d < -0.18:
                # Multi-tiered periwinkle-slate inner cloud shadow dry-brush stroke
                _draw_arc_3pt(
                    canvas,
                    (px_d - dx_d, py_d - dy_d),
                    (px_d + shd_dx_unit * 5.0 * s, py_d + shd_dy_unit * 5.0 * s),
                    (px_d + dx_d, py_d + dy_d),
                    hw_d * 0.90, cloud_b_br[bi_d], c_puff_peri1, c_puff_peri2, 0.28,
                    draw_curved_stroke_fn,
                    v_tex=(cloud_v_br[bi_d] if cloud_v_br is not None else None),
                    v_str=0.048, capillary_rim=0.0,
                )

    # Round 36 + Round 56: 3 fuller sculptural secondary cumulus banks bridging the rolling sky arc
    # between the 3 primary towers (preserving screen-space sunlit-top #FDF8E8 / layered #7E99C7-#9EB4D8 polarity!)
    # Spec: (r_frac_H, th0_deg, arc_deg, thick_H, seed_w)
    companion_wisps = [
        (0.350, +248.0, 38.0, 0.148, 304),  # Secondary diagonal cumulus bank above-left of central hero
        (0.420,  +44.0, 36.0, 0.142, 305),  # Secondary cumulus bank bridging central & outer-right towers
        (0.400, +298.0, 40.0, 0.150, 306),  # Upper-right sweeping cumulus bank along the rolling arc
    ]
    cloud_b_w = brushes.get("cloud", brushes["flat"])
    cloud_v_w = brushes.get("cloud_val", brushes.get("flat_val"))
    c_w_cream = np.array([0.960, 0.949, 0.898], dtype=np.float32)  # #FDF8E8
    c_w_ivory = np.array([0.952, 0.922, 0.806], dtype=np.float32)
    c_w_peri1 = np.array([0.620, 0.706, 0.847], dtype=np.float32)  # #9EB4D8
    c_w_peri2 = np.array([0.494, 0.600, 0.780], dtype=np.float32)  # #7E99C7
    for (r_wf, th_w0, arc_wd, th_wf, wseed) in companion_wisps:
        r_mid_w = r_wf * H * fov_scale
        th_cw = math.radians(th_w0) + roll_rad * 0.98
        half_arc_w = math.radians(0.5 * arc_wd) * (0.94 + 0.08 * min(omega_rel, 2.0))
        thick_w = th_wf * H * (0.90 + 0.12 * fov_scale)
        puffs_wisp = [
            (-0.24, -0.30, 0.44, 0.50, True),   # Sunlit warm-cream upper crown lobe
            (+0.22, -0.22, 0.42, 0.46, True),   # Secondary upper cream puff
            (-0.02, -0.14, 0.48, 0.46, True),   # Central sunlit crest lobe
            (0.00,  +0.10, 0.58, 0.42, False),  # Cohesive periwinkle underside bridge mass
            (-0.52, +0.06, 0.36, 0.36, False),  # Leading sweeping flank puff
            (+0.54, +0.10, 0.36, 0.36, False),  # Trailing sweeping flank puff
        ]
        # Subtle periwinkle underbelly offset downward-right in screen space
        _eval_polar_cloud_sdf(
            cx + shd_dx_unit * thick_w * 0.12,
            cy + shd_dy_unit * thick_w * 0.12,
            r_mid_w * 0.982, th_cw - 0.03 * roll_rad, half_arc_w * 0.95, thick_w * 0.94,
            puffs_wisp[:4], wseed + 11, is_underbelly=True,
        )
        # Main secondary cumulus bank with screen-space sunlit-top warm cream / cool periwinkle underside
        _eval_polar_cloud_sdf(
            cx + rim_dx_unit * thick_w * 0.04,
            cy + rim_dy_unit * thick_w * 0.04,
            r_mid_w, th_cw, half_arc_w, thick_w,
            puffs_wisp, wseed, is_underbelly=False,
        )
        # Dry-brush tooth-feathered periwinkle underside stroke on secondary banks (keeps sunlit crown
        # contour silky-smooth with zero comb-tooth threshold chatter while enriching layered undersides!)
        c_wx = cx + rim_dx_unit * thick_w * 0.04 + r_mid_w * math.cos(th_cw)
        c_wy = cy + rim_dy_unit * thick_w * 0.04 + r_mid_w * math.sin(th_cw)
        t_ang_w = th_cw + 0.5 * math.pi
        span_w = thick_w * 0.56
        dx_w, dy_w = 0.5 * span_w * math.cos(t_ang_w), 0.5 * span_w * math.sin(t_ang_w)
        bi_w = wseed % len(cloud_b_w)
        _draw_arc_3pt(
            canvas,
            (c_wx - dx_w + shd_dx_unit * thick_w * 0.16, c_wy - dy_w + shd_dy_unit * thick_w * 0.16),
            (c_wx + shd_dx_unit * thick_w * 0.24, c_wy + shd_dy_unit * thick_w * 0.24),
            (c_wx + dx_w + shd_dx_unit * thick_w * 0.16, c_wy + dy_w + shd_dy_unit * thick_w * 0.16),
            max(8.0 * s, thick_w * 0.22), cloud_b_w[(bi_w + 1) % len(cloud_b_w)], c_w_peri1, c_w_peri2, 0.26,
            draw_curved_stroke_fn,
            v_tex=(cloud_v_w[(bi_w + 1) % len(cloud_b_w)] if cloud_v_w is not None else None),
            v_str=0.048, capillary_rim=0.0,
        )

    # Pass E (Round 61): Soft diagonal trailing cumulus wisps sweeping across the cerulean sky bowl
    # (locked in sky space -> zero boiling, harmonizing with 05-01a's sweeping sky-bowl depth!)
    trailing_wisp_specs = [
        # (r_frac_H, th0_deg, arc_deg, hw_px, col0, col1, alpha)
        (0.24, +148.0, 44.0, 14.5, c_w_cream, c_w_peri1, 0.34),
        (0.28, +174.0, 38.0, 11.5, c_w_ivory, c_w_peri1, 0.28),
        (0.36,  +22.0, 42.0, 13.0, c_w_cream, c_w_peri1, 0.32),
        (0.46,  +62.0, 36.0, 12.0, c_w_ivory, c_w_peri2, 0.26),
        (0.31, +272.0, 40.0, 12.5, c_w_cream, c_w_peri1, 0.32),
        (0.42, +328.0, 38.0, 11.0, c_w_ivory, c_w_peri1, 0.28),
        (0.21,  +72.0, 34.0, 10.5, c_w_cream, c_w_peri1, 0.30),
        (0.38, +216.0, 36.0, 11.5, c_w_ivory, c_w_peri2, 0.26),
    ]
    for twi, (r_tw, th_tw0, arc_twd, hw_tw, ctw0, ctw1, alp_tw) in enumerate(trailing_wisp_specs):
        r_tw_px = r_tw * H * fov_scale
        th_tw = math.radians(th_tw0) + roll_rad * (0.96 + 0.02 * (twi % 2))
        arc_tw = math.radians(arc_twd) * (0.92 + 0.14 * min(omega_rel, 2.0))
        bi_tw = twi % len(cloud_b_w)
        _draw_circular_arc(
            canvas, cx, cy, r_tw_px, th_tw - 0.5 * arc_tw, th_tw + 0.5 * arc_tw,
            hw_tw * s, cloud_b_w[bi_tw], ctw0, ctw1, alp_tw,
            draw_curved_stroke_fn,
            v_tex=(cloud_v_w[bi_tw] if cloud_v_w is not None else None),
            v_str=0.055, r_mid_off=float((-1.0 if twi % 2 == 0 else 1.0) * 6.5 * s),
            capillary_rim=0.0,
        )


def _paint_supple_static02_grass(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx,
                                 omega_rel=1.0, cx_off=0.0, cy_off=0.0):
    """Round 33: Earthy Tapered Pointed Gouache Grass Ring (`05-02`) matching `05-01a` & `REF 1797447369286.jpg`!
    - Outline-free tapered pointed gouache blades (`_draw_pointed_gouache_blade`) in the shared earthy
      olive-ochre, warm sunlit gold-ochre, and deep moss-umber palette (`#2D3819`, `#4A5422`, `#6F7A30`,
      `#C8BA56`, `#D9CC6C`) — eliminating overly bright yellow/chartreuse spiky borders!
    - Preserves the `-188 deg` rolling sky whip-inertia, radial cluster density, and velocity-gated
      tangential dry-brush wakes so Cut 1 arrival & Cut 2 lead-in energy remain comfortably active.
    """
    import upward_grass_and_props as _ugp

    s = float(H) / 720.0
    sweep_b = brushes["sweep"]

    cx, cy = 0.49 * W + cx_off * 1.15, 0.48 * H + cy_off * 1.15
    # Shared earthy olive-ochre & deep moss-umber palette matching 05-01a (Round 32/33)
    c_umber = P["g_deep"]
    c_moss  = P["g_mid"]
    c_olive = P["g_lit"]
    c_ochre = P["g_sun"]
    c_gold  = np.array([0.851, 0.800, 0.424], dtype=np.float32)  # #D9CC6C sunlit golden-ochre outer rim
    t_phys = float(draw_idx) / 12.0
    whip_bend = 0.20 * float(np.clip(omega_rel - 0.30, 0.0, 1.85))
    launch_stretch = 0.055 * float(np.clip((omega_rel - 0.65) / 1.35, 0.0, 1.0))

    clusters = [
        (+150.0, 34.0, 18, 18, 12, 0.43, +1.0),  # Hero lush lower-left meadow bank
        (+120.0, 32.0, 15, 15, 10, 0.47, +1.0),  # Lower-left-mid overhanging crest
        ( +90.0, 32.0, 14, 14,  9, 0.48, +0.7),  # Lower-center rim grass
        ( +60.0, 32.0, 15, 15, 10, 0.46, +0.9),  # Lower-right-mid meadow bank
        ( +30.0, 34.0, 18, 18, 12, 0.42, +1.0),  # Lower-right backlit tuft
        (   0.0, 34.0, 16, 16, 11, 0.44, +0.8),  # Right-mid tall meadow cluster
        ( -30.0, 34.0, 16, 16, 11, 0.43, +1.0),  # Upper-right sweeping meadow cluster
        ( -62.0, 32.0, 14, 14,  9, 0.47, +0.8),  # Upper-right-mid meadow tips
        ( -94.0, 32.0, 13, 13,  8, 0.49, +0.7),  # Top-center grazing curved tips
        (-125.0, 34.0, 15, 15, 10, 0.45, +1.0),  # Upper-left lush framing tuft
        (-155.0, 34.0, 17, 17, 11, 0.43, +0.9),  # Left-upper dense meadow wall
        (+178.0, 34.0, 16, 16, 11, 0.44, +1.0),  # Left-mid dense overlapping bank
    ]

    for layer_idx in range(3):
        for ci, (th_deg, spread_deg, n_bk, n_md, n_fg, r_in_H, sway_dir) in enumerate(clusters):
            n_bl = (n_bk, n_md, n_fg)[layer_idx]
            rng_c = np.random.default_rng(20269800 + layer_idx * 10007 + ci * 823)
            tuft_phase = 2.4 * math.cos(math.radians(th_deg)) + 1.7 * math.sin(math.radians(th_deg))
            for bi in range(n_bl):
                u_b = (bi + float(rng_c.uniform(0.08, 0.92))) / float(n_bl) - 0.5
                th_loc = math.radians(th_deg + u_b * spread_deg)
                th_w = th_loc + roll_rad

                if layer_idx == 0:
                    r_root = float(rng_c.uniform(0.95, 1.26)) * H
                    r_tip = float(rng_c.uniform(r_in_H + 0.07, r_in_H + 0.25)) * H
                elif layer_idx == 1:
                    r_root = float(rng_c.uniform(0.87, 1.18)) * H
                    r_tip = float(rng_c.uniform(r_in_H + 0.02, r_in_H + 0.18)) * H
                else:
                    r_root = float(rng_c.uniform(0.80, 1.10)) * H
                    r_tip = float(rng_c.uniform(r_in_H - 0.03, r_in_H + 0.13)) * H
                r_tip = float(np.clip(r_tip * (1.0 - launch_stretch), 0.385 * H, 0.80 * H))
                if r_root <= r_tip + 90.0 * s:
                    r_root = r_tip + float(rng_c.uniform(115.0, 220.0)) * s

                gale = (
                    0.55 * math.sin(4.0 * t_phys - tuft_phase + 0.25 * ci)
                    + 0.30 * math.cos(6.4 * t_phys - 1.2 * tuft_phase + 0.45 * bi)
                    + 0.15 * math.sin(2.4 * t_phys + 0.75 * ci)
                )

                xr = cx + r_root * math.cos(th_w)
                yr = cy + r_root * math.sin(th_w)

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

                sag_sign = 1.0 if (sway_dir >= 0.0) else -1.0
                sag_px = sag_sign * L_bl * float(rng_c.uniform(0.11, 0.22)) * (1.0 + 0.32 * whip_bend + 0.16 * gale)
                droop_px = sag_sign * L_bl * float(rng_c.uniform(0.03, 0.07))

                if layer_idx == 0:
                    # Deep moss-umber grounded backing blades (#2D3819 -> #4A5422)
                    c0 = c_umber
                    c1 = c_moss
                    c_rim = None
                    rim_st = 0.0
                    hw_px = float(rng_c.uniform(17.0, 27.0)) * s
                    alp = 0.98
                elif layer_idx == 1:
                    # Rich earthy olive-sage mid-blades with warm sunlit ochre tips
                    c0 = c_moss
                    c1 = c_ochre if ((bi + ci) % 2 == 0) else c_olive
                    c_rim = c_gold if ((bi + ci) % 2 == 0) else c_ochre
                    rim_st = 0.60
                    hw_px = float(rng_c.uniform(11.0, 18.0)) * s
                    alp = 0.98
                else:
                    # Sunlit earthy olive-ochre hero tips (#4A5422/#6F7A30 -> #C8BA56 with #D9CC6C edge)
                    c0 = c_moss if (bi % 3 == 0) else c_olive
                    c1 = c_ochre
                    c_rim = c_gold if ((bi % 2) == 0) else c_ochre
                    rim_st = 0.70
                    hw_px = float(rng_c.uniform(7.2, 13.0)) * s
                    alp = 0.97

                c0 = np.clip(c0 * float(rng_c.uniform(0.93, 1.07)), 0.045, 0.90).astype(np.float32)
                c1 = np.clip(c1 * float(rng_c.uniform(0.94, 1.06)), 0.045, 0.91).astype(np.float32)
                _ugp._draw_pointed_gouache_blade(
                    canvas, xr, yr, xt, yt, sag_px,
                    hw_px, c0, col_upper=c1, col_rim=c_rim,
                    alpha=alp, droop_px=droop_px, rim_strength=rim_st,
                )

    # Round 17 + Round 33: Velocity-gated tangential dry-brush kinetic smear wakes along outer tips
    # in earthy olive-ochre tones during peak -188 deg whip-pan launch, easing cleanly to zero at settle!
    grass_wake_e = float(np.clip((omega_rel - 0.42) / 1.40, 0.0, 1.0))
    if grass_wake_e > 0.04:
        rng_gw = np.random.default_rng(20261752)
        for gwi in range(18):
            th_gw = float(rng_gw.uniform(0.0, 2.0 * math.pi)) + roll_rad
            r_gw = float(rng_gw.uniform(0.42, 0.64)) * H
            arc_gw = math.radians(float(rng_gw.uniform(12.0, 24.0)) * (0.45 + 0.80 * grass_wake_e))
            hw_gw = float(rng_gw.uniform(2.8, 6.0)) * s
            alp_gw = float(rng_gw.uniform(0.14, 0.26)) * grass_wake_e
            c_gw0 = c_olive if (gwi % 2 == 0) else c_moss
            c_gw1 = c_ochre if (gwi % 3 == 0) else c_olive
            _draw_circular_arc(
                canvas, cx, cy, r_gw, th_gw, th_gw + arc_gw, hw_gw,
                sweep_b[gwi % len(sweep_b)], c_gw0, c_gw1, alp_gw,
                draw_curved_stroke_fn, v_str=0.05, capillary_rim=0.0,
            )


def _paint_spiraling_petals(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx,
                            omega_rel=1.0, cx_off=0.0, cy_off=0.0, fov_scale=1.0):
    """Round 43: Clean sky/cloud macro preservation for `05-02` — suppresses stray 2-3px yellow-white
    dot specks inside cloud shadow undersides and open macro sky, leaving the sweeping cerulean sky arcs,
    sculpted multi-lobed cumulus, and Cut 2 eye-trace petal (`_paint_cut2_eyetrace_petal`) spotless!"""
    return


def _paint_cut2_eyetrace_petal(canvas, W, H, brushes, draw_idx, draw_curved_stroke_fn):
    """Round 12 (Cut 2: 05-02 -> 05-03a): Sakuga eye-trace continuity across pure hard cut (0 inserted frames).

    During 05-02's exit coast (draw_idx 18..21, including final 4 frames t-4..t-1 at f24=128..131),
    carries a crisp drifting cream-white gouache petal + 3 sunlit pollen glints sweeping across the
    open upper-mid cerulean sky along 05-02's CCW exit trajectory, landing directly in the same visual
    eye-trace neighborhood as the floating white petal above Amy in 05-03a's arrival frames (f24=132..137).
    Strictly on-2s locked (zero boiling) and 100% clear of 05-02's 3 rolling cumulus clouds.
    """
    if draw_idx < 18 or draw_idx > 21:
        return
    s = float(H) / 720.0
    # 4 on-2s exit positions sweeping smoothly toward 05-03a's (0.550, 0.556, -26 deg) arrival anchor
    eyetrace_poses = {
        18: (0.640, 0.418, -42.0, 28.0, 12.2, 0.72),
        19: (0.614, 0.456, -37.0, 29.2, 12.6, 0.84),
        20: (0.586, 0.494, -33.0, 30.2, 13.0, 0.94),  # t-4..t-3 (f24=128..129)
        21: (0.562, 0.530, -29.0, 31.0, 13.2, 0.98),  # t-2..t-1 (f24=130..131) -> HARD CUT into 05-03a!
    }
    cx_f, cy_f, rot_d, rx, ry, alp_e = eyetrace_poses[draw_idx]
    cx, cy = cx_f * float(W), cy_f * float(H)
    rx_s, ry_s = rx * s, ry * s
    ang = math.radians(rot_d)

    col_shd = np.array([0.815, 0.830, 0.862], dtype=np.float32)
    col_lit = np.array([0.956, 0.942, 0.902], dtype=np.float32)
    c_glint_hi = np.array([0.954, 0.922, 0.778], dtype=np.float32)
    c_glint_gd = np.array([0.934, 0.876, 0.562], dtype=np.float32)

    try:
        import stroke_engine as _se
        draw_stamp_fn = getattr(_se, "draw_stamp", None)
    except Exception:
        draw_stamp_fn = None

    if draw_stamp_fn is not None and "petal" in brushes:
        pet_tex = brushes["petal"][2 % len(brushes["petal"])]
        pet_var = brushes.get("petal_var")
        v_tex = pet_var[2 % len(pet_var)] if pet_var is not None else None
        draw_stamp_fn(canvas, cx + 1.6 * s, cy + 2.2 * s, rx_s * 1.02, ry_s * 0.96, ang, pet_tex, col_shd, alpha_scale=0.62 * alp_e)
        draw_stamp_fn(canvas, cx, cy, rx_s, ry_s, ang, pet_tex, col_lit, alpha_scale=0.96 * alp_e, val_tex=v_tex, val_strength=0.048)
        fp_b = brushes.get("flower_petal")
        if fp_b is not None:
            glint_specs = [
                (+0.034, -0.024, 5.2, 3.6, -0.28, c_glint_hi),
                (-0.020, -0.034, 4.4, 3.2, -0.22, c_glint_gd),
                (+0.018, +0.024, 3.8, 2.8, -0.16, c_glint_hi),
            ]
            for gi, (du, dv, grx, gry, gang, gcol) in enumerate(glint_specs):
                gx = (cx_f + du) * float(W)
                gy = (cy_f + dv) * float(H)
                draw_stamp_fn(canvas, gx, gy, grx * s, gry * s, gang, fp_b[(gi + 2) % len(fp_b)], gcol, alpha_scale=0.86 * alp_e)
    else:
        sweep_b = brushes["sweep"]
        dx_p, dy_p = rx_s * math.cos(ang), rx_s * math.sin(ang)
        _draw_arc_3pt(
            canvas, (cx - dx_p, cy - dy_p), (cx + 2.0 * s, cy - 3.0 * s), (cx + dx_p, cy + dy_p),
            ry_s * 0.55, sweep_b[0], col_lit, col_shd, 0.94 * alp_e, draw_curved_stroke_fn,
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
    _paint_cut2_eyetrace_petal(canvas, W, H, brushes, draw_idx, draw_curved_stroke_fn)
    _paint_supple_static02_grass(canvas, W, H, P, brushes, draw_curved_stroke_fn, roll_rad, draw_idx, omega_rel, cx_off, cy_off)
    return canvas
