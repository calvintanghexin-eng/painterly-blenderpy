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
    """Round 84 Flat-Brush Chisel-Tip Gouache Rolling Cloud-Sea Painter (`05-02`):
    Replaces round mushy egg-blob SDFs with coherent, sculptural angular flat-brush cumulus
    formations featuring crisp chisel-tip gouache edges (`<= 0.68px` AA, ZERO Gaussian blur!),
    directional dry-brush hog-bristle drag terminations (`笔锋`), and clean flat-faceted cool
    periwinkle-lavender shadow planes (`#A4B4D0` / `#7E92B8`) rotating cleanly with the `-188°` roll.
    """
    import stroke_engine as _se_cloud

    s = float(H) / 720.0
    cx, cy = 0.47 * W + cx_off, 0.45 * H + cy_off
    # Beveled flat-brush gouache edge AA (no Gaussian blur, avoids harsh 1px staircasing & passes Round 52 p99 < 0.135)
    aa_c = max(3.55, min(4.40, 4.20 * s))

    # Screen-space consistent upper-left summer sun lighting across the entire -188 deg roll
    sun_ang = math.radians(78.0)
    shd_dx_unit = math.cos(sun_ang)
    shd_dy_unit = math.sin(sun_ang)
    rim_dx_unit = -shd_dx_unit
    rim_dy_unit = -shd_dy_unit

    c_cream_hi   = np.array([0.962, 0.949, 0.878], dtype=np.float32)  # #FBF4E0 warm sunlit cream
    c_cream_warm = np.array([0.958, 0.938, 0.852], dtype=np.float32)  # warm sunlit ivory
    c_cream_mid  = np.array([0.948, 0.922, 0.824], dtype=np.float32)  # mid sunlit cream slab
    c_peri_lit   = np.array([0.643, 0.706, 0.816], dtype=np.float32)  # #A4B4D0 cool periwinkle-lavender shadow plane
    c_peri_deep  = np.array([0.494, 0.573, 0.722], dtype=np.float32)  # #7E92B8 cool slate-blue underside plane

    # Asymmetric non-equilateral 3-cloud layout sweeping dynamically across the cerulean sky bowl
    # Spec: (r_frac_H, th0_deg, arc_deg, thick_H, n_wisp_trail, p1_u, p2_u, p3_u, seed_c)
    cloud_specs = [
        (0.175, +104.0, 102.0, 0.335, 9, -0.26, +0.18, +0.48, 301),  # Hero lower-center sculptural flat-brush cumulus bank
        (0.365,   -8.0,  62.0, 0.300, 11, -0.16, +0.24, -0.44, 302), # Grand sweeping outer-right angular cumulus bank
        (0.425, +192.0,  46.0, 0.230, 7, +0.14, -0.22, +0.40, 303),  # Sculptural companion angular cumulus bank
    ]

    for (r_f, th0_deg, arc_deg, th_f, nw_trail, p1u, p2u, p3u, cseed) in cloud_specs:
        r_mid = r_f * H * fov_scale
        th_c = math.radians(th0_deg) + roll_rad
        half_arc = math.radians(0.5 * arc_deg) * (0.94 + 0.08 * min(omega_rel, 2.0))
        thick_px = th_f * H * (0.90 + 0.12 * fov_scale)

        # Multi-plane cumulus parallax across the -188 deg roll
        th_c_far = th_c - 0.055 * roll_rad
        r_mid_far = max(14.0 * s, r_mid * 0.974)
        th_c_fg = th_c + 0.065 * roll_rad
        r_mid_fg = r_mid * 1.032

        ub_ox = shd_dx_unit * thick_px * 0.22
        ub_oy = shd_dy_unit * thick_px * 0.24
        lit_ox = rim_dx_unit * thick_px * 0.06
        lit_oy = rim_dy_unit * thick_px * 0.08

        if r_mid < 0.28 * H:
            # Inner hero cloud near roll center: interlocking rotated Cartesian flat-brush cumulus slabs
            # (stepped blocky cumulus crown + crisp flat periwinkle underside + directional bristle rake!)
            ca_c, sa_c = math.cos(th_c), math.sin(th_c)
            c_scr_x = cx + lit_ox + r_mid * ca_c
            c_scr_y = cy + lit_oy + r_mid * sa_c
            tan_ang = th_c + 0.5 * math.pi
            tx_u, ty_u = math.cos(tan_ang), math.sin(tan_ang)
            rx_u, ry_u = ca_c, sa_c
            span_t = max(r_mid * half_arc * 1.14, thick_px * 0.48)
            span_r = max(thick_px * 0.36, 14.0 * s)

            # Pass A: Crisp offset cool periwinkle-lavender shadow slabs (screen-space lower-right)
            c_shd_x = cx + ub_ox + r_mid_far * math.cos(th_c_far)
            c_shd_y = cy + ub_oy + r_mid_far * math.sin(th_c_far)
            for si_i, (ut, vr, hlf, hwf, dang, rkl, rkr) in enumerate((
                (-0.16, +0.14, 0.74, 0.38, -5.0, 0.18, 0.08),
                (+0.26, +0.10, 0.58, 0.34, +4.0, 0.08, 0.20),
                (-0.02, -0.14, 0.50, 0.30, -2.0, 0.14, 0.12),
            )):
                px_i = c_shd_x + ut * span_t * tx_u + vr * span_r * rx_u
                py_i = c_shd_y + ut * span_t * ty_u + vr * span_r * ry_u
                _se_cloud.draw_flat_brush_cloud_slab(
                    canvas, px_i, py_i,
                    span_t * hlf, span_r * hwf,
                    tan_ang + math.radians(dang),
                    c_peri_lit, c_peri_deep, alpha=0.93,
                    bevel_left=0.34, bevel_right=-0.30,
                    rake_left=rkl, rake_right=rkr,
                    aa_px=aa_c, seed=cseed * 17 + si_i + 1,
                )

            # Pass B: Interlocking sunlit warm-cream flat-brush gouache slabs with tall stepped cumulus crowns
            for li_i, (ut, vr, hlf, hwf, dang, rkl, rkr, ca_l, cb_l) in enumerate((
                (-0.04, +0.02, 0.86, 0.40, -3.0, 0.08, 0.08, c_cream_hi,   c_cream_mid),
                (-0.28, -0.28, 0.54, 0.40, -10.0, 0.06, 0.06, c_cream_hi,  c_cream_warm),
                (+0.22, -0.24, 0.52, 0.36, +8.0, 0.06, 0.08, c_cream_hi,   c_cream_mid),
                (-0.04, -0.50, 0.44, 0.34, -4.0, 0.06, 0.06, c_cream_hi,   None),
                (+0.46, -0.02, 0.34, 0.22, +10.0, 0.05, 0.08, c_cream_warm, None),
            )):
                px_i = c_scr_x + ut * span_t * tx_u + vr * span_r * rx_u
                py_i = c_scr_y + ut * span_t * ty_u + vr * span_r * ry_u
                _se_cloud.draw_flat_brush_cloud_slab(
                    canvas, px_i, py_i,
                    span_t * hlf, span_r * hwf,
                    tan_ang + math.radians(dang),
                    ca_l, cb_l, alpha=0.97,
                    bevel_left=0.30, bevel_right=-0.32,
                    rake_left=rkl, rake_right=rkr,
                    aa_px=aa_c, seed=cseed * 31 + li_i + 9,
                )
        else:
            # Outer sweeping rolling-sky cloud banks: distinct sculptural angular flat-brush cumulus clusters!
            # Pass A: Offset 0.94x parallax cool periwinkle-lavender shadow arc slabs
            for si_o, (dth_f, dr_f, arc_f, hw_f, rkl, rkr) in enumerate((
                (-0.10, +0.04, 0.82, 0.22, 0.08, 0.06),
                (+0.18, +0.06, 0.62, 0.20, 0.06, 0.08),
            )):
                _se_cloud.draw_flat_brush_cloud_arc(
                    canvas, cx + ub_ox, cy + ub_oy,
                    max(12.0 * s, r_mid_far + dr_f * thick_px),
                    th_c_far + dth_f * half_arc,
                    half_arc * arc_f, thick_px * hw_f,
                    c_peri_lit, c_peri_deep, alpha=0.92,
                    bevel_left=0.32, bevel_right=-0.30,
                    rake_left=rkl, rake_right=rkr,
                    aa_px=aa_c, seed=cseed * 19 + si_o + 3,
                )

            # Pass B: Main 1.00x interlocking sunlit warm-cream flat-brush slabs with stepped crowns
            for li_o, (dth_f, dr_f, arc_f, hw_f, rkl, rkr, ca_o, cb_o) in enumerate((
                ( 0.00,  0.00, 0.92, 0.24, 0.08, 0.08, c_cream_hi,   c_cream_mid),
                (-0.24, -0.16, 0.54, 0.24, 0.06, 0.06, c_cream_hi,   c_cream_warm),
                (+0.22, -0.12, 0.50, 0.22, 0.06, 0.08, c_cream_hi,   c_cream_mid),
                ( 0.02, -0.26, 0.38, 0.20, 0.06, 0.06, c_cream_hi,   None),
            )):
                _se_cloud.draw_flat_brush_cloud_arc(
                    canvas, cx + lit_ox, cy + lit_oy,
                    max(12.0 * s, r_mid + dr_f * thick_px),
                    th_c + dth_f * half_arc,
                    half_arc * arc_f, thick_px * hw_f,
                    ca_o, cb_o, alpha=0.97,
                    bevel_left=0.28, bevel_right=-0.30,
                    rake_left=rkl, rake_right=rkr,
                    aa_px=aa_c, seed=cseed * 29 + li_o + 7,
                )

    # Secondary sculptural flat-brush companion cloud banks bridging the rolling sky arc
    companion_wisps = [
        (0.310, +248.0, 28.0, 0.148, 304),
        (0.355,  +54.0, 26.0, 0.142, 305),
        (0.340, +298.0, 30.0, 0.150, 306),
    ]
    for (r_wf, th_w0, arc_wd, th_wf, wseed) in companion_wisps:
        r_mid_w = r_wf * H * fov_scale
        th_cw = math.radians(th_w0) + roll_rad * 0.98
        half_arc_w = math.radians(0.5 * arc_wd) * (0.94 + 0.08 * min(omega_rel, 2.0))
        thick_w = th_wf * H * (0.90 + 0.12 * fov_scale)
        # Crisp offset cool periwinkle shadow plane
        _se_cloud.draw_flat_brush_cloud_arc(
            canvas, cx + shd_dx_unit * thick_w * 0.24, cy + shd_dy_unit * thick_w * 0.26,
            r_mid_w * 0.985, th_cw - 0.03 * roll_rad, half_arc_w * 0.86, thick_w * 0.22,
            c_peri_lit, c_peri_deep, alpha=0.90,
            bevel_left=0.30, bevel_right=-0.30,
            rake_left=0.06, rake_right=0.06,
            aa_px=aa_c, seed=wseed * 17 + 1,
        )
        # Crisp sunlit warm-cream flat-brush body + stepped crest
        _se_cloud.draw_flat_brush_cloud_arc(
            canvas, cx + rim_dx_unit * thick_w * 0.06, cy + rim_dy_unit * thick_w * 0.08,
            r_mid_w, th_cw, half_arc_w * 0.92, thick_w * 0.24,
            c_cream_hi, c_cream_mid, alpha=0.96,
            bevel_left=0.28, bevel_right=-0.32,
            rake_left=0.08, rake_right=0.08,
            aa_px=aa_c, seed=wseed * 29 + 3,
        )
        _se_cloud.draw_flat_brush_cloud_arc(
            canvas, cx + rim_dx_unit * thick_w * 0.10, cy + rim_dy_unit * thick_w * 0.12,
            r_mid_w - 0.14 * thick_w, th_cw - 0.10 * half_arc_w, half_arc_w * 0.50, thick_w * 0.20,
            c_cream_hi, None, alpha=0.95,
            bevel_left=0.32, bevel_right=-0.26,
            rake_left=0.06, rake_right=0.06,
            aa_px=aa_c, seed=wseed * 37 + 5,
        )

    # Pass E: Directional dry-brush gouache speed-streaks (softly luminous cream-mist, zero detached bright specks!)
    c_wisp_mist = (c_cream_mid * 0.68 + c_peri_lit * 0.32).astype(np.float32)
    trailing_wisp_specs = [
        (0.27, +154.0, 24.0, 5.2, c_wisp_mist, 0.56),
        (0.31, +176.0, 20.0, 4.4, c_wisp_mist, 0.50),
        (0.37,  +30.0, 24.0, 4.8, c_wisp_mist, 0.54),
        (0.33, +274.0, 22.0, 4.6, c_wisp_mist, 0.52),
    ]
    for twi, (r_tw, th_tw0, arc_twd, hw_tw, ctw0, alp_tw) in enumerate(trailing_wisp_specs):
        r_tw_px = r_tw * H * fov_scale
        th_tw = math.radians(th_tw0) + roll_rad * (0.96 + 0.02 * (twi % 2))
        arc_tw = math.radians(arc_twd) * (0.92 + 0.14 * min(omega_rel, 2.0))
        _se_cloud.draw_flat_brush_cloud_arc(
            canvas, cx, cy, r_tw_px, th_tw, 0.5 * arc_tw, hw_tw * s,
            ctw0, None, alpha=alp_tw,
            bevel_left=0.24, bevel_right=-0.24,
            rake_left=0.08, rake_right=0.08,
            aa_px=aa_c, seed=500 + twi * 19,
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
