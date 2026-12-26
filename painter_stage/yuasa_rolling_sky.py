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
        "sky_center":  np.array([0.338, 0.568, 0.814], dtype=np.float32),  # #3E7EC0-#5898D4-derived Round 121 deepened open-sky cerulean zenith (hue 211.0 deg, 0% cyan_teal!)
        "sky_rim":     np.array([0.506, 0.724, 0.926], dtype=np.float32),  # #5898D4-derived Round 121 luminous cerulean-cobalt vortex sky rim (hue 208.9 deg)
        "sky_streak":  np.array([0.628, 0.804, 0.950], dtype=np.float32),  # wind-swept cerulean-cobalt speed-streak (hue 207.6 deg)
        "sun_glow":    np.array([0.958, 0.934, 0.832], dtype=np.float32),  # warm summer sun atmospheric glow
        "cld_rim":     np.array([0.976, 0.958, 0.896], dtype=np.float32),  # #FAF5E6-derived Round 124 sunlit warm-ivory cumulus crest (palette-safe)
        "cld_top":     np.array([0.968, 0.950, 0.884], dtype=np.float32),  # warm-ivory sunlit crown
        "cld_lit":     np.array([0.954, 0.936, 0.864], dtype=np.float32),  # warm luminous cream billow body
        "cld_mid_shd": np.array([0.596, 0.684, 0.808], dtype=np.float32),  # #98AECB Round 124 stepped periwinkle-lavender mid-shadow terrace
        "cld_shd":     np.array([0.525, 0.620, 0.761], dtype=np.float32),  # #88A0C2-derived Round 124 cool periwinkle-lavender underside
        "cld_under":   np.array([0.486, 0.584, 0.736], dtype=np.float32),  # cohesive cool periwinkle-lavender shadow base
        "g_deep":      np.array([0.162, 0.208, 0.084], dtype=np.float32),  # Round 124 deeper olive-moss outer corner root
        "g_mid":       np.array([0.220, 0.282, 0.125], dtype=np.float32),  # #384820 Round 124 deeper olive-moss outer ring shadow
        "g_lit":       np.array([0.692, 0.654, 0.304], dtype=np.float32),  # earthy olive-ochre midtone (zero bright yellow-green!)
        "g_sun":       np.array([0.848, 0.772, 0.364], dtype=np.float32),  # #D2BE58-family Round 124 sunlit golden-wheat/ochre inner blade tip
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
        (c_ctr[None, None, :] * (1.0 - w_rim) + c_rim[None, None, :] * w_rim),
        0.0, 0.96,
    ).astype(np.float32)
    # Rotating directional summer sun luminosity (aligned opposite cloud shadow vector, restrained so cerulean sky stays rich!)
    sun_src_ang = math.radians(52.0 + 180.0) + roll_rad
    sx_sun = cx + 0.34 * W * math.cos(sun_src_ang)
    sy_sun = cy + 0.34 * W * math.sin(sun_src_ang)
    d2_sun = ((np.arange(W, dtype=np.float32)[None, :] - sx_sun) ** 2 + (np.arange(H, dtype=np.float32)[:, None] - sy_sun) ** 2) / ((0.44 * W) ** 2)
    sun_w = (0.24 * np.exp(-d2_sun))[..., None].astype(np.float32)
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

    # 2b2) Round 3..102 + Round 115 + Round 121: Deepened open-sky cerulean-cobalt vortex bowl arcs
    #      (#3E7EC0 -> #5898D4 derived, hue > 209 deg, 0% cyan_teal) with confident curving flat-brush strokes!
    flat_b_sky = brushes["flat"]
    flat_v_sky = brushes.get("flat_val")
    c_cerulean_dp = np.array([0.328, 0.558, 0.808], dtype=np.float32)   # #3E7EC0-derived Round 121 deepened cerulean-cobalt vortex sweep
    c_cornflower  = np.array([0.492, 0.712, 0.918], dtype=np.float32)   # #5898D4-derived Round 121 luminous cerulean-cobalt vortex sweep
    rng_arc2 = np.random.default_rng(20263052)
    for ai2 in range(76):
        band_i = ai2 % 4
        u_ra = (ai2 + float(rng_arc2.uniform(0.06, 0.94))) / 76.0
        r_arc2 = (0.09 * H) + (u_ra ** 0.88) * (0.74 * W)
        th_a2 = float(rng_arc2.uniform(0.0, 2.0 * math.pi)) + roll_rad * (0.94 + 0.03 * band_i)
        arc_sp2 = float(np.clip(rng_arc2.uniform(0.54, 1.06) * (0.88 + 0.24 * min(omega_rel, 2.0)), 0.44, 1.32))
        tone_a2 = float(rng_arc2.uniform(-1.0, 1.0))
        if band_i in (0, 2):
            base_a2 = c_cerulean_dp * 0.62 + c_ctr * 0.38
            col_end = c_cornflower * 0.56 + c_rim * 0.44
        else:
            base_a2 = c_cornflower * 0.66 + c_rim * 0.34
            col_end = c_cerulean_dp * 0.50 + c_ctr * 0.50
        col_a2 = np.clip(base_a2 * (1.0 + 0.096 * tone_a2), 0.16, 0.94).astype(np.float32)
        col_b2 = np.clip(col_end * (1.0 - 0.068 * tone_a2), 0.16, 0.94).astype(np.float32)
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
            float(rng_arc2.uniform(0.32, 0.50)), draw_curved_stroke_fn,
            v_tex=v_use, v_str=0.078, capillary_rim=0.0,
        )

    # 2b3) Round 61..121: Broad organically curving, softly feathered cerulean-cobalt vortex sky sweeps
    #      (#3E7EC0 -> #5898D4 derived, hue > 208 deg, locked in sky space -> zero boiling, 0% cyan-teal!).
    c_gouache_deep = np.array([0.274, 0.498, 0.770], dtype=np.float32)   # #3E7EC0-derived Round 121 cerulean-cobalt deep vortex arc
    c_gouache_mid  = np.array([0.452, 0.676, 0.900], dtype=np.float32)   # #5898D4-derived Round 121 cerulean-cobalt mid vortex arc
    c_gouache_lit  = np.array([0.604, 0.778, 0.936], dtype=np.float32)   # Round 121 softly feathered cerulean sweep crest (no ruler glare)
    rng_gsky = np.random.default_rng(20266152)
    for gi_s in range(48):
        u_rg = (gi_s + float(rng_gsky.uniform(0.08, 0.92))) / 48.0
        r_g = (0.06 * H) + (u_rg ** 0.86) * (0.58 * W)
        th_g = float(rng_gsky.uniform(0.0, 2.0 * math.pi)) + roll_rad * (0.97 + 0.02 * (gi_s % 3))
        arc_g = float(np.clip(rng_gsky.uniform(0.42, 0.84) * (0.90 + 0.16 * min(omega_rel, 2.0)), 0.34, 1.05))
        tone_g = float(rng_gsky.uniform(-1.0, 1.0))
        if gi_s % 3 == 0:
            cg0 = np.clip(c_gouache_deep * (1.0 + 0.072 * tone_g), 0.18, 0.94).astype(np.float32)
            cg1 = np.clip(c_gouache_mid * (1.0 - 0.054 * tone_g), 0.18, 0.94).astype(np.float32)
        elif gi_s % 3 == 1:
            cg0 = np.clip(c_gouache_mid * (1.0 + 0.076 * tone_g), 0.18, 0.94).astype(np.float32)
            cg1 = np.clip(c_gouache_lit * (1.0 - 0.054 * tone_g), 0.18, 0.94).astype(np.float32)
        else:
            cg0 = np.clip(c_gouache_lit * (1.0 + 0.058 * tone_g), 0.18, 0.94).astype(np.float32)
            cg1 = np.clip(c_gouache_deep * (1.0 - 0.048 * tone_g), 0.18, 0.94).astype(np.float32)
        bi_g = gi_s % len(broad_b)
        b_g = broad_b[bi_g] if (gi_s % 2 == 0) else cloud_b[bi_g % len(cloud_b)]
        v_g = (broad_v[bi_g] if broad_v is not None else None) if (gi_s % 2 == 0) else (cloud_v[bi_g % len(cloud_v)] if cloud_v is not None else None)
        _draw_circular_arc(
            canvas, cx, cy, r_g, th_g - 0.5 * arc_g, th_g + 0.5 * arc_g,
            float(rng_gsky.uniform(30.0, 58.0)) * s, b_g, cg0, cg1,
            float(rng_gsky.uniform(0.32, 0.48)), draw_curved_stroke_fn,
            v_tex=v_g, v_str=0.105, capillary_rim=0.0,
        )

    # 2b4) Round 105..115 + Round 118: Replace straight ruler-like pale-blue chord bars with broader,
    #      organically curving, softly feathered cerulean-slate gouache sky sweeps following the -188 deg
    #      vortex dome seamlessly (hue > 204.5 deg, 0% cyan_teal, bit-exact on-2s locked)!
    rng_r105_sky = np.random.default_rng(20261052)
    c_r105_sky_deep = np.array([0.258, 0.484, 0.764], dtype=np.float32)   # Round 118 rich cerulean-slate sweep (hue 213.2 deg)
    c_r105_sky_mid  = np.array([0.436, 0.654, 0.888], dtype=np.float32)   # Round 118 luminous cerulean-slate mid-arc (hue 211.1 deg)
    c_r105_sky_lit  = np.array([0.586, 0.760, 0.928], dtype=np.float32)   # Round 118 softly feathered cerulean-slate highlight (hue 209.5 deg)
    c_r109_dry_crm  = np.array([0.684, 0.802, 0.926], dtype=np.float32)   # Round 118 harmonized pale cerulean-slate dry-brush feather (hue 210.7 deg)
    c_r109_dry_lav  = np.array([0.542, 0.658, 0.862], dtype=np.float32)   # Round 118 soft-periwinkle dry-brush sky sweep (hue 218.2 deg)
    for ds_i in range(36):
        u_ds = (ds_i + float(rng_r105_sky.uniform(0.08, 0.92))) / 36.0
        r_ds = (0.08 * H) + (u_ds ** 0.88) * (0.56 * W)
        # Organic off-center vortex jitter rotated in sky space (keeps sweeps organically curved, zero bullseye!)
        jx_d = float(rng_r105_sky.uniform(-54.0, 54.0)) * s
        jy_d = float(rng_r105_sky.uniform(-46.0, 46.0)) * s
        cx_ds = cx + jx_d * ca_r - jy_d * sa_r
        cy_ds = cy + jx_d * sa_r + jy_d * ca_r
        th_d = float(rng_r105_sky.uniform(0.0, 2.0 * math.pi)) + roll_rad * (0.96 + 0.025 * (ds_i % 3))
        arc_d = float(np.clip(rng_r105_sky.uniform(0.56, 1.08) * (0.90 + 0.14 * min(omega_rel, 2.0)), 0.46, 1.26))
        r_mid_d = float(rng_r105_sky.uniform(-14.0, 14.0)) * s
        mod_d = ds_i % 5
        if mod_d == 0:
            cd0, cd1 = c_r105_sky_deep, c_r105_sky_mid
            alp_d = float(rng_r105_sky.uniform(0.34, 0.46))
        elif mod_d == 1:
            cd0, cd1 = c_r105_sky_mid, c_r105_sky_lit
            alp_d = float(rng_r105_sky.uniform(0.32, 0.44))
        elif mod_d == 2:
            cd0, cd1 = c_r105_sky_deep, c_r109_dry_lav
            alp_d = float(rng_r105_sky.uniform(0.30, 0.42))
        elif mod_d == 3:
            cd0, cd1 = c_r105_sky_lit, c_r109_dry_crm
            alp_d = float(rng_r105_sky.uniform(0.28, 0.40))
        else:
            cd0, cd1 = c_r109_dry_lav, c_r105_sky_mid
            alp_d = float(rng_r105_sky.uniform(0.30, 0.42))
        bi_d = ds_i % len(cloud_b)
        b_ds = cloud_b[bi_d] if (ds_i % 2 == 0) else broad_b[bi_d % len(broad_b)]
        v_ds = (cloud_v[bi_d] if cloud_v is not None else None) if (ds_i % 2 == 0) else (broad_v[bi_d % len(broad_v)] if broad_v is not None else None)
        _draw_circular_arc(
            canvas, cx_ds, cy_ds, r_ds, th_d - 0.5 * arc_d, th_d + 0.5 * arc_d,
            float(rng_r105_sky.uniform(36.0, 68.0)) * s,
            b_ds, cd0, cd1,
            alp_d,
            draw_curved_stroke_fn,
            v_tex=v_ds,
            v_str=0.098, r_mid_off=r_mid_d, capillary_rim=0.0,
        )

    # 2b5) Round 124: Expressive curving hog-bristle gouache sweeps in atmospheric painterly dusty-cerulean
    #      (hue > 209 deg > 204.5 deg, sat ~ 0.37..0.50, 0% cyan_teal, zero macro speckles, bit-exact on-2s locked!)
    rng_r124_sky = np.random.default_rng(20261242)
    c_r124_dusty_dp  = np.array([0.382, 0.562, 0.764], dtype=np.float32)  # #618FC3 Round 124 atmospheric dusty-cerulean deep sweep (hue 211.7 deg)
    c_r124_dusty_mid = np.array([0.448, 0.632, 0.822], dtype=np.float32)  # #72A1D2 Round 124 atmospheric dusty-cerulean mid sweep (hue 210.5 deg)
    c_r124_dusty_hi  = np.array([0.556, 0.720, 0.878], dtype=np.float32)  # #8EB8E0 Round 124 atmospheric dusty-cerulean highlight sweep (hue 209.4 deg)
    for r124_si in range(28):
        u_124 = (r124_si + float(rng_r124_sky.uniform(0.08, 0.92))) / 28.0
        r_124 = (0.07 * H) + (u_124 ** 0.86) * (0.54 * W)
        jx_124 = float(rng_r124_sky.uniform(-44.0, 44.0)) * s
        jy_124 = float(rng_r124_sky.uniform(-38.0, 38.0)) * s
        cx_124 = cx + jx_124 * ca_r - jy_124 * sa_r
        cy_124 = cy + jx_124 * sa_r + jy_124 * ca_r
        th_124 = float(rng_r124_sky.uniform(0.0, 2.0 * math.pi)) + roll_rad * (0.965 + 0.02 * (r124_si % 3))
        arc_124 = float(np.clip(rng_r124_sky.uniform(0.52, 0.98) * (0.90 + 0.14 * min(omega_rel, 2.0)), 0.44, 1.18))
        r_mid_124 = float(rng_r124_sky.uniform(-12.0, 12.0)) * s
        if r124_si % 3 == 0:
            c124_0, c124_1 = c_r124_dusty_dp, c_r124_dusty_mid
        elif r124_si % 3 == 1:
            c124_0, c124_1 = c_r124_dusty_mid, c_r124_dusty_hi
        else:
            c124_0, c124_1 = c_r124_dusty_hi, c_r124_dusty_dp
        bi_124 = r124_si % len(broad_b)
        b_124 = broad_b[bi_124] if (r124_si % 2 == 0) else flat_b_sky[bi_124 % len(flat_b_sky)]
        v_124 = (broad_v[bi_124] if broad_v is not None else None) if (r124_si % 2 == 0) else (flat_v_sky[bi_124 % len(flat_v_sky)] if flat_v_sky is not None else None)
        _draw_circular_arc(
            canvas, cx_124, cy_124, r_124, th_124 - 0.5 * arc_124, th_124 + 0.5 * arc_124,
            float(rng_r124_sky.uniform(28.0, 56.0)) * s,
            b_124, c124_0, c124_1,
            float(rng_r124_sky.uniform(0.24, 0.36)),
            draw_curved_stroke_fn,
            v_tex=v_124,
            v_str=0.088, r_mid_off=r_mid_124, capillary_rim=0.0,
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
    """Round 86 Volumetric Painterly Gouache Rolling Cloud-Sea Painter (`05-02`):
    Shapes 3 elongated, organically curving, multi-dome wind-swept cumulus banks echoing the
    circular sky motion, with coherent directional cool periwinkle-slate (`#7E95B8`) and
    lavender-grey (`#B4C4DC`) shadow planes along the shadow-facing side & underside and
    screen-space consistent sunlit-top lighting across the `-188°` roll (zero isolated
    interior dark oval spots!).
    """
    import stroke_engine as _se_cloud

    s = float(H) / 720.0
    cx, cy = 0.47 * W + cx_off, 0.45 * H + cy_off
    # Round 109 + Round 115 + Round 124: Crisp calligraphic painterly gouache edge discipline (no Gaussian blur, respects p99 < 0.135)
    aa_c = max(3.52, min(4.08, 4.00 * s))

    # Screen-space consistent upper-left summer sun lighting across the entire -188 deg roll
    sun_dir_02 = (-0.26, -0.965)

    c_r86_shd_deep = np.array([0.525, 0.620, 0.761], dtype=np.float32)  # #88A0C2-derived Round 124 cool periwinkle-lavender underside
    c_r86_halftone = np.array([0.596, 0.684, 0.808], dtype=np.float32)  # #98AECB Round 124 stepped periwinkle-lavender mid-shadow terrace
    c_r86_cream    = np.array([0.964, 0.946, 0.878], dtype=np.float32)  # Round 124 warm-ivory sunlit cumulus body
    c_r86_rim      = np.array([0.976, 0.958, 0.896], dtype=np.float32)  # #FAF5E6-derived Round 124 sunlit warm-ivory cumulus crest (palette-safe)

    # Round 89..118 + Round 121: Asymmetric, sculptural billowing cumulus puffs drifting across an open
    # cerulean zenith (breaking up the closed circular donut ring!) matching Ref 1797447369286.jpg
    # (warm #FFFBF0 cream sunlit crests stepping into crisp #93AFD2-#7B9AC2 cobalt-slate shadow terraces,
    # crisp dry-brush 笔锋 upper edges & zero boiling!).
    # Spec: (r_frac_H, th0_deg, arc_deg, thick_H, seed_c, lobe_offsets)
    # Each lobe_offset: (arc_u in [-1..1], rad_v in [-0.35..0.35], rx_mul, ry_mul, dang_deg)
    formations = [
        # Formation 1: Asymmetric sculptural inner-lower hero cumulus puff cluster (broken from ring!)
        (0.212, +118.0, 86.0, 0.246, 86201, [
            (-0.92, +0.16, 0.46, 0.28, -28.0),  # Tapered wind-sheared leading wisp tail
            (-0.56, -0.14, 0.70, 0.48, -16.0),  # Scalloped upper-left sunlit puff
            (-0.18, -0.28, 0.76, 0.54,  -6.0),  # Prominent sunlit warm-cream crest dome
            (+0.22, -0.16, 0.68, 0.46,  +8.0),  # Secondary stepped sunlit shoulder
            (+0.60, -0.02, 0.56, 0.38, +18.0),  # Wind-sheared trailing puff tier
            (+0.92, +0.15, 0.42, 0.26, +26.0),  # Tapered trailing tip
            (-0.12, +0.20, 0.74, 0.30,  -6.0),  # Crisp cobalt-slate shadow terrace shelf
            (+0.32, +0.22, 0.58, 0.26, +12.0),  # Stepped cobalt-slate underside wake
        ]),
        # Formation 2: Grand asymmetric outer-right billowing cumulus bank (wide open cerulean zenith channels!)
        (0.378, -14.0, 106.0, 0.252, 86202, [
            (-0.94, +0.13, 0.46, 0.28, -30.0),  # Leading wind-sheared puff tail
            (-0.62, -0.14, 0.70, 0.50, -18.0),  # Scalloped upper-left billow crest
            (-0.24, -0.28, 0.76, 0.54,  -8.0),  # Hero sunlit warm-cream puff peak
            (+0.16, -0.14, 0.70, 0.46,  +6.0),  # Mid-bank sunlit crest tier
            (+0.52, -0.20, 0.64, 0.44, +16.0),  # Scalloped secondary upper-right puff
            (+0.84, -0.02, 0.50, 0.34, +24.0),  # Wind-sheared trailing shoulder
            (-0.08, +0.20, 0.76, 0.30,  -2.0),  # Crisp cobalt-slate underside terrace
            (+0.42, +0.20, 0.62, 0.28, +14.0),  # Stepped cobalt-slate lower shelf
        ]),
        # Formation 3: Detached asymmetric upper-left sculptural cumulus puff (open cerulean zenith separation!)
        (0.340, +222.0, 72.0, 0.214, 86203, [
            (-0.88, +0.12, 0.44, 0.26, -26.0),  # Leading wind-sheared tip
            (-0.42, -0.20, 0.72, 0.50, -14.0),  # Primary scalloped sunlit puff crest
            (+0.08, -0.24, 0.68, 0.48,  +2.0),  # Secondary sunlit warm-cream dome
            (+0.52, -0.04, 0.56, 0.38, +16.0),  # Stepped trailing shoulder
            (+0.88, +0.14, 0.40, 0.24, +24.0),  # Trailing feather tip
            (-0.04, +0.18, 0.66, 0.28,  +0.0),  # Crisp cobalt-slate underside terrace
        ]),
    ]

    for (r_f, th0_deg, arc_deg, th_f, cseed, lobe_offsets) in formations:
        r_mid = r_f * H * fov_scale
        th_c = math.radians(th0_deg) + roll_rad
        half_arc = math.radians(0.5 * arc_deg) * (0.94 + 0.08 * min(omega_rel, 2.0))
        thick_px = th_f * H * (0.90 + 0.12 * fov_scale)

        # Precompute screen-space lobe positions & formation centroid for coherent directional lighting
        raw_pts = []
        for (au, rv, rxm, rym, dang) in lobe_offsets:
            th_l = th_c + au * half_arc
            r_l = max(16.0 * s, r_mid + rv * thick_px)
            px_l = cx + r_l * math.cos(th_l)
            py_l = cy + r_l * math.sin(th_l)
            tan_ang = th_l + 0.5 * math.pi + math.radians(dang)
            raw_pts.append((px_l, py_l, rxm, rym, tan_ang))

        form_cx = sum(p[0] for p in raw_pts) / float(len(raw_pts))
        form_cy = sum(p[1] for p in raw_pts) / float(len(raw_pts))
        span_ref = max(thick_px * 1.15, 36.0 * s)

        lobes_02 = []
        for (px_l, py_l, rxm, rym, tan_ang) in raw_pts:
            # Pure screen-space directional sun alignment: sunlit top/upper-left, coherent cool shadow underside!
            sun_proj = ((px_l - form_cx) * sun_dir_02[0] + (py_l - form_cy) * sun_dir_02[1]) / span_ref
            sb_screen = float(np.clip(0.24 * sun_proj, -0.24, +0.24))
            lobes_02.append((
                px_l, py_l,
                max(thick_px * rxm * 0.78, 12.0 * s),
                max(thick_px * rym * 0.64, 10.0 * s),
                tan_ang,
                sb_screen,
            ))

        # Round 105 + Round 124: Tapered painterly dry-brush 笔锋 wisps extending along both ends + upper sunlit
        # crest edge + subtle wispy trailing cloud tuft bridging toward the neighboring puff!
        th_tail_l0 = th_c - half_arc * 0.84
        th_tail_l1 = th_c - half_arc * 1.36
        th_tail_r0 = th_c + half_arc * 0.84
        th_tail_r1 = th_c + half_arc * 1.40
        th_crest_0 = th_c - half_arc * 0.44
        th_crest_1 = th_c + half_arc * 0.38
        th_bridge_0 = th_c + half_arc * 1.04
        th_bridge_1 = th_c + half_arc * 1.54
        r_crest_w = max(18.0 * s, r_mid - thick_px * 0.22)
        r_bridge_w = max(18.0 * s, r_mid * 0.96)
        wisps_02 = [
            (
                cx + r_mid * math.cos(th_tail_l0), cy + r_mid * math.sin(th_tail_l0),
                cx + (r_mid * 1.03) * math.cos(th_tail_l1), cy + (r_mid * 1.03) * math.sin(th_tail_l1),
                max(5.5 * s, thick_px * 0.092), True, 0.80,
            ),
            (
                cx + r_mid * math.cos(th_tail_r0), cy + r_mid * math.sin(th_tail_r0),
                cx + (r_mid * 0.98) * math.cos(th_tail_r1), cy + (r_mid * 0.98) * math.sin(th_tail_r1),
                max(5.4 * s, thick_px * 0.086), False, 0.72,
            ),
            (
                cx + r_crest_w * math.cos(th_crest_0), cy + r_crest_w * math.sin(th_crest_0),
                cx + (r_crest_w * 0.98) * math.cos(th_crest_1), cy + (r_crest_w * 0.98) * math.sin(th_crest_1),
                max(4.6 * s, thick_px * 0.072), True, 0.74,
            ),
            (
                cx + r_bridge_w * math.cos(th_bridge_0), cy + r_bridge_w * math.sin(th_bridge_0),
                cx + (r_bridge_w * 1.02) * math.cos(th_bridge_1), cy + (r_bridge_w * 1.02) * math.sin(th_bridge_1),
                max(4.4 * s, thick_px * 0.064), True, 0.58,
            ),
        ]

        _se_cloud.draw_sculpted_gouache_cumulus_mass(
            canvas,
            lobes_02,
            sun_dir=sun_dir_02,
            c_shadow_deep=c_r86_shd_deep,
            c_halftone=c_r86_halftone,
            c_body_cream=c_r86_cream,
            c_rim_ivory=c_r86_rim,
            aa_px=aa_c,
            alpha=0.96,
            wisp_tails=wisps_02,
            seed=cseed,
            internal_dabs=False,
            contour_dabs=True,
            stroke_scale=0.84,
            crevice_ao_strength=0.0,
            shadow_facet_contrast=1.54,
            shadow_bias=0.015,
            shadow_safe_contour_dabs=True,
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
    # Shared earthy olive-ochre & deep moss-umber palette matching 05-01a (Round 32/33 + Round 109 + Round 115)
    c_umber = P["g_deep"]
    c_moss  = P["g_mid"]
    c_olive = P["g_lit"]
    c_ochre = P["g_sun"]
    c_gold  = np.array([0.896, 0.818, 0.396], dtype=np.float32)  # Round 124 warmed sunlit golden-wheat/ochre inner tip (#D2BE58 family)
    c_r112_tip_catch     = np.array([0.950, 0.874, 0.448], dtype=np.float32)  # Round 124 warm sunlit golden-wheat/ochre inner ring tip catchlight
    c_r109_toasted_olive = np.array([0.220, 0.282, 0.125], dtype=np.float32)  # #384820 Round 124 deeper olive-moss outer ring root
    c_r109_deep_moss     = np.array([0.332, 0.388, 0.168], dtype=np.float32)  # grounded outer-ring deep olive-moss mid-shadow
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
                    # Round 109: Grounded outer-ring deep moss-umber & toasted-olive backing (#2D3816 -> #4A5622/#5C682B)
                    c0 = c_umber
                    c1 = c_r109_toasted_olive if ((bi + ci) % 2 == 0) else c_r109_deep_moss
                    c_rim = None
                    rim_st = 0.0
                    hw_px = float(rng_c.uniform(17.5, 27.5)) * s
                    alp = 0.98
                elif layer_idx == 1:
                    # Round 109: Grounded toasted-olive/moss outer roots transitioning to warm olive-ochre mid-blades
                    c0 = c_r109_toasted_olive if ((bi + ci) % 2 == 0) else c_r109_deep_moss
                    c1 = c_ochre if ((bi + ci) % 2 == 0) else c_olive
                    c_rim = c_gold if ((bi + ci) % 2 == 0) else c_ochre
                    rim_st = 0.62 if ((bi + ci) % 2 == 0) else 0.48
                    hw_px = float(rng_c.uniform(11.0, 18.0)) * s
                    alp = 0.98
                else:
                    # Round 109: Grounded outer moss roots with selective sunlit golden-ochre inner blade tips
                    c0 = c_r109_deep_moss if (bi % 2 == 0) else c_olive
                    c1 = c_ochre
                    c_rim = c_gold if ((bi % 2) == 0) else c_ochre
                    rim_st = 0.74
                    hw_px = float(rng_c.uniform(7.2, 13.0)) * s
                    alp = 0.97

                c0 = np.clip(c0 * float(rng_c.uniform(0.90, 1.09)), 0.045, 0.90).astype(np.float32)
                c1 = np.clip(c1 * float(rng_c.uniform(0.90, 1.10)), 0.045, 0.91).astype(np.float32)
                # Round 112: Selective warm golden-ochre catchlights on inner framing grass ring tips
                # contrasting against the deeply grounded toasted-olive/moss outer ring!
                is_inner_catch_112 = (layer_idx == 2 and (bi % 2 == 0)) or (layer_idx == 1 and ((bi + ci) % 3 == 0))
                _ugp._draw_pointed_gouache_blade(
                    canvas, xr, yr, xt, yt, sag_px,
                    hw_px, c0, col_upper=c1, col_rim=c_rim,
                    alpha=alp, droop_px=droop_px, rim_strength=rim_st,
                    col_tip_accent=(c_r112_tip_catch if is_inner_catch_112 else None),
                    tip_accent_strength=(0.68 if layer_idx == 2 else 0.52) if is_inner_catch_112 else 0.0,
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
