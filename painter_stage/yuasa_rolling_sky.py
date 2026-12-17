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
        "cld_rim":     np.array([0.955, 0.922, 0.772], dtype=np.float32),  # crisp golden-cream sunlit cumulus rim-glow
        "cld_top":     np.array([0.946, 0.924, 0.842], dtype=np.float32),  # sunlit warm golden-cream crown
        "cld_lit":     np.array([0.908, 0.896, 0.854], dtype=np.float32),  # warm mid-lit cream billow body
        "cld_mid_shd": np.array([0.652, 0.714, 0.842], dtype=np.float32),  # cool periwinkle volumetric transition
        "cld_shd":     np.array([0.468, 0.542, 0.728], dtype=np.float32),  # sculpted cool slate-periwinkle shadow
        "cld_under":   np.array([0.348, 0.415, 0.618], dtype=np.float32),  # deep muted slate-indigo cloud underbelly
        "g_deep":      np.array([0.208, 0.298, 0.145], dtype=np.float32),  # lush shaded foreground root bank
        "g_mid":       np.array([0.412, 0.512, 0.226], dtype=np.float32),  # rich olive-sage mid grass
        "g_lit":       np.array([0.662, 0.732, 0.302], dtype=np.float32),  # sunlit warm-sage blades
        "g_sun":       np.array([0.865, 0.872, 0.412], dtype=np.float32),  # radiant backlit golden-amber tips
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
    sky_bg = (c_ctr[None, None, :] * (1.0 - w_rim) + c_rim[None, None, :] * w_rim).astype(np.float32)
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

    # 2b2) Round 3 + Round 21: Richer sweeping concentric circular dry-brush cerulean sky brushwork!
    #      Bold, tactile hog-bristle cerulean arcs orbiting (cx, cy) with visible tonal & bristle relief.
    flat_b_sky = brushes["flat"]
    flat_v_sky = brushes.get("flat_val")
    rng_arc2 = np.random.default_rng(20263052)
    for ai2 in range(52):
        u_ra = (ai2 + float(rng_arc2.uniform(0.08, 0.92))) / 52.0
        r_arc2 = (0.12 * H) + (u_ra ** 0.86) * (0.68 * W)
        th_a2 = float(rng_arc2.uniform(0.0, 2.0 * math.pi)) + roll_rad * 0.96
        arc_sp2 = float(np.clip(rng_arc2.uniform(0.40, 0.84) * (0.86 + 0.25 * min(omega_rel, 2.0)), 0.34, 1.12))
        tone_a2 = float(rng_arc2.uniform(-1.0, 1.0))
        base_a2 = c_ctr * 0.62 + c_rim * 0.38 if (ai2 % 2 == 0) else c_ctr * 0.38 + c_rim * 0.62
        col_a2 = np.clip(base_a2 * (1.0 + 0.115 * tone_a2), 0.14, 0.94).astype(np.float32)
        bi_a2 = (ai2 + draw_idx // 2) % len(flat_b_sky)
        _draw_circular_arc(
            canvas, cx, cy, r_arc2, th_a2 - 0.5 * arc_sp2, th_a2 + 0.5 * arc_sp2,
            float(rng_arc2.uniform(30.0, 66.0)) * s, flat_b_sky[bi_a2], col_a2, None,
            float(rng_arc2.uniform(0.32, 0.52)), draw_curved_stroke_fn,
            v_tex=(flat_v_sky[bi_a2] if flat_v_sky is not None else None), v_str=0.078, capillary_rim=0.0,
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

    # Unified anti-sun shadow offset vector in rotating sky space (all 3 clouds lit by ONE real summer sun!)
    sun_ang = math.radians(52.0) + roll_rad
    shd_dx_unit = math.cos(sun_ang)
    shd_dy_unit = math.sin(sun_ang)
    rim_dx_unit = -shd_dx_unit
    rim_dy_unit = -shd_dy_unit

    # Asymmetric non-equilateral 3-cloud layout (Round 28: bolder, sculptural multi-lobe cumulus towers!)
    # Spec: (r_frac_H, th0_deg, arc_deg, thick_H, n_wisp_trail, p1_u, p2_u, p3_u, seed_c)
    cloud_specs = [
        (0.185, +104.0, 140.0, 0.315, 9, -0.26, +0.18, +0.48, 301),  # Hero lower-center towering cumulus
        (0.445,   -6.0, 104.0, 0.328, 11, -0.16, +0.24, -0.44, 302), # Grand sweeping outer-right cumulus tower
        (0.575, +192.0,  72.0, 0.245, 7, +0.14, -0.22, +0.40, 303),  # Sculptural companion cumulus tower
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

        # Sun direction projected into local polar basis at each pixel:
        # positive sun_dot = sun-facing crown; negative = anti-sun flat underside!
        sun_dot_px = (
            (dx_r * float(rim_dx_unit) + dy_r * float(rim_dy_unit)) / np.maximum(r_pix, 1.0)
        ).astype(np.float32)
        # Local sunward coordinate across each puff
        ca_c, sa_c = math.cos(float(th_c_p)), math.sin(float(th_c_p))
        # Radial unit (ca_c, sa_c) and tangential unit (-sa_c, ca_c) at cloud center
        sun_rad = ca_c * float(rim_dx_unit) + sa_c * float(rim_dy_unit)
        sun_tan = -sa_c * float(rim_dx_unit) + ca_c * float(rim_dy_unit)

        sdf_union = np.full(lu.shape, 1e3, dtype=np.float32)
        crown_weight = np.zeros(lu.shape, dtype=np.float32)
        crevice_weight = np.zeros(lu.shape, dtype=np.float32)
        for (pu_c, pv_c, ru_c, rv_c, is_hero) in puffs_p:
            ux_p = (lu - pu_c) / ru_c
            uy_p = (lv - pv_c) / rv_c
            # Superellipse p=2.7: crisp chunky rounded-blocky gouache puffs, ZERO comb-tooth spikes!
            d_se = (np.abs(ux_p) ** 2.7 + np.abs(uy_p) ** 2.7) ** (1.0 / 2.7) - 1.0
            d_se = d_se + (wob_c * 0.028 + tooth_c * 0.010)
            sdf_union = np.minimum(sdf_union, d_se)
            in_dome = np.clip((0.05 - d_se) / 0.16, 0.0, 1.0)
            sun_face = np.clip(0.56 + 0.54 * (ux_p * float(sun_tan) + uy_p * float(sun_rad)), 0.0, 1.0)
            if is_hero:
                crown_weight = np.maximum(crown_weight, in_dome * (sun_face ** 1.25))
            crevice_weight = np.maximum(
                crevice_weight,
                in_dome * np.clip(0.48 - 0.52 * (ux_p * float(sun_tan) + uy_p * float(sun_rad)), 0.0, 1.0),
            )

        # Softly cap angular ends so clouds stay chunky & rounded (zero comb-tooth spikes!)
        d_ends = (np.abs(lu) - 0.98) / 0.20
        sdf_cloud = np.maximum(sdf_union, d_ends - 0.14)

        pix_scale = max(float(thick_p) * 0.55, 16.0)
        edge_w = max(0.026, 2.2 / pix_scale)
        cloud_alpha = np.clip((0.0 - sdf_cloud) / edge_w + 0.5, 0.0, 1.0)
        cloud_alpha = (cloud_alpha * cloud_alpha * (3.0 - 2.0 * cloud_alpha)).astype(np.float32)
        if not np.any(cloud_alpha > 0.01):
            return

        if is_underbelly:
            # Round 21: Bolder flat periwinkle-slate underbelly plane (#8A9EC8 -> deep periwinkle, 0.94x parallax!)
            c_peri_02 = np.array([0.541, 0.620, 0.784], dtype=np.float32)  # #8A9EC8 cool periwinkle underside
            deep_t = np.clip(0.50 - 0.48 * sun_dot_px + 0.12 * wob_c, 0.0, 1.0)[..., None]
            c_cloud = (c_shd * 0.45 + c_peri_02 * 0.55)[None, None, :] * (1.0 - 0.62 * deep_t) + c_under[None, None, :] * (0.62 * deep_t)
            c_cloud = np.clip(c_cloud * (1.0 + 0.018 * tooth_c[..., None]), 0.04, 0.958).astype(np.float32)
            a_3 = (cloud_alpha * 0.95)[..., None]
        elif is_fg_wisp:
            # Foreground 1.07x warm-cream (#FAF5E8) gouache parallax pufflets (crisp rounded-blocky edges!)
            c_cream_02 = np.array([0.960, 0.946, 0.892], dtype=np.float32)
            cw_fg = np.clip((crown_weight - 0.28) / 0.34, 0.0, 1.0)[..., None]
            c_cloud = c_cream_02[None, None, :] * (1.0 - cw_fg) + c_rim[None, None, :] * cw_fg
            c_cloud = np.clip(c_cloud * (1.0 + 0.016 * tooth_c[..., None]), 0.04, 0.958).astype(np.float32)
            a_3 = (cloud_alpha * 0.80)[..., None]
        else:
            # Round 21: Bolder sculptural warm-cream (#FAF5E8) cumulus slab vs cool periwinkle (#8A9EC8) underside!
            c_cream_02 = np.array([0.960, 0.946, 0.892], dtype=np.float32)
            c_peri_02  = np.array([0.541, 0.620, 0.784], dtype=np.float32)
            anti_sun_proj = -(lu * float(sun_tan) * 0.55 + lv * float(sun_rad) * 0.85)
            shelf_t = np.clip((anti_sun_proj + 0.22 + 0.14 * wob_c) / 0.70, 0.0, 1.0)
            shelf_step = np.clip((shelf_t - 0.48) / 0.22, 0.0, 1.0)
            shelf_step = shelf_step * shelf_step * (3.0 - 2.0 * shelf_step)

            planar_var = 0.024 * wob_c + 0.018 * tooth_c
            warm_w = np.clip(0.34 + 0.44 * crown_weight + planar_var, 0.0, 0.76)[..., None]
            c_body = c_lit[None, None, :] * (1.0 - warm_w) + c_warm[None, None, :] * warm_w
            half_w = np.clip((crevice_weight - 0.32) / 0.40, 0.0, 1.0) * (1.0 - shelf_step) * 0.50
            c_body = c_body * (1.0 - half_w[..., None]) + c_mid_shd[None, None, :] * half_w[..., None]
            cw_step = np.clip((crown_weight - 0.32) / 0.30, 0.0, 1.0)[..., None]
            c_body = c_body * (1.0 - cw_step) + (0.58 * c_cream_02 + 0.42 * c_rim)[None, None, :] * cw_step

            under_w = np.clip((shelf_t - 0.64) / 0.30, 0.0, 1.0)[..., None]
            c_shelf = (c_shd * 0.42 + c_peri_02 * 0.58)[None, None, :] * (1.0 - 0.48 * under_w) + c_under[None, None, :] * (0.48 * under_w)
            c_cloud = c_body * (1.0 - shelf_step[..., None]) + c_shelf * shelf_step[..., None]
            c_cloud = np.clip(c_cloud * (1.0 + 0.020 * tooth_c[..., None]), 0.04, 0.958).astype(np.float32)
            a_3 = (cloud_alpha * 0.97)[..., None]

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

        # Round 28: Sculptural multi-lobe cumulus tower configuration in polar-local (lu, lv) coordinates
        puffs_main = [
            (p1u * 0.60,   -0.46 + j1, 0.36, 0.56, True),   # Towering sunlit upper crown lobe
            (p1u,          -0.28 + j1, 0.40, 0.58, True),   # Main hero cumulus dome
            (p2u,          -0.20 + j2, 0.38, 0.54, True),   # Secondary towering dome
            (p3u * 0.88,   -0.10,      0.34, 0.46, True),   # Third asymmetric dome
            (0.0,          -0.06,      0.50, 0.48, True),   # Central billowing bridge mass
            (-0.46 + j1,   -0.08,      0.34, 0.42, True),   # Upper-left sculptural side lobe
            (+0.48 + j2,   -0.06,      0.34, 0.42, True),   # Upper-right sculptural side lobe
            (-0.60 + j1,    0.08,      0.34, 0.38, False),  # Left chunky shoulder puff
            (+0.62 + j2,    0.06,      0.34, 0.38, False),  # Right chunky shoulder puff
            (-0.20,         0.22,      0.50, 0.34, False),  # Lower-left flat-bottom body
            (+0.22,         0.20,      0.48, 0.34, False),  # Lower-right flat-bottom body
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

        # Pass A: Distant 0.94x parallax flat periwinkle-slate underbelly SDF (offset anti-sun!)
        ub_ox = shd_dx_unit * thick_px * 0.22
        ub_oy = shd_dy_unit * thick_px * 0.22
        _eval_polar_cloud_sdf(
            cx + ub_ox, cy + ub_oy, r_mid_far, th_c_far, half_arc, thick_px,
            puffs_under, cseed + 11, is_underbelly=True,
        )

        # Pass B: Main 1.00x chunky rounded-blocky warm-cream cumulus SDF with golden-ivory crowns & flat underside
        lit_ox = rim_dx_unit * thick_px * 0.05
        lit_oy = rim_dy_unit * thick_px * 0.05
        _eval_polar_cloud_sdf(
            cx + lit_ox, cy + lit_oy, r_mid, th_c, half_arc, thick_px,
            puffs_main, cseed, is_underbelly=False,
        )

        # Pass C: Foreground 1.07x parallax warm-cream gouache crown pufflets (crisp rounded-blocky edges!)
        fg_ox = rim_dx_unit * thick_px * 0.14
        fg_oy = rim_dy_unit * thick_px * 0.14
        _eval_polar_cloud_sdf(
            cx + fg_ox, cy + fg_oy, r_mid_fg, th_c_fg, half_arc * 0.96, thick_px * 0.92,
            puffs_fg, cseed + 37, is_fg_wisp=True,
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
    # Whip inertia bends tips boldly along trailing spin direction during fast launch, relaxing gracefully as spin slows!
    whip_bend = 0.20 * float(np.clip(omega_rel - 0.30, 0.0, 1.85))
    # Velocity-coupled silhouette foreshortening/stretch at peak launch (opens sky slightly & stretches grass tips)
    launch_stretch = 0.055 * float(np.clip((omega_rel - 0.65) / 1.35, 0.0, 1.0))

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
                r_tip = float(np.clip(r_tip * (1.0 - launch_stretch), 0.345 * H, 0.78 * H))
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
                    # Round 28: Dense outline-free broad flat-brush deep olive-moss backing blades!
                    c_moss_02 = np.array([0.204, 0.282, 0.112], dtype=np.float32)
                    c0 = (c_moss_02 * 0.80 + c_deep * 0.20).astype(np.float32)
                    c1 = np.array([0.335, 0.422, 0.172], dtype=np.float32)
                    use_br = ((bi % 2) == 0)
                    b_arr = broad_b if use_br else sweep_b
                    v_arr = broad_v if use_br else sweep_v
                    hw_px = float(rng_c.uniform(19.0, 31.0)) * s
                    alp = 0.97
                elif layer_idx == 1:
                    # Round 28: Lush broad olive-sage mid-layer gouache blades
                    c0 = np.array([0.365, 0.448, 0.182], dtype=np.float32)
                    c1 = np.array([0.585, 0.635, 0.258], dtype=np.float32)
                    use_br = ((bi % 3) == 0)
                    b_arr = broad_b if use_br else sweep_b
                    v_arr = broad_v if use_br else sweep_v
                    hw_px = float(rng_c.uniform(12.5, 22.0)) * s
                    alp = 0.96
                else:
                    # Round 28: Broad warm golden-ochre sunlit gouache blades (outline-free!)
                    c_ochre_02 = np.array([0.748, 0.708, 0.295], dtype=np.float32)
                    c_ochre_hi = np.array([0.895, 0.825, 0.405], dtype=np.float32)
                    c0, c1 = c_ochre_02, c_ochre_hi
                    use_br = ((bi % 4) == 0)
                    b_arr = broad_b if use_br else sweep_b
                    v_arr = broad_v if use_br else sweep_v
                    hw_px = float(rng_c.uniform(8.0, 15.0)) * s
                    alp = 0.96

                b_id = (layer_idx * 17 + ci * 7 + bi * 3) % len(b_arr)
                ts_now = _temp_shift_active()
                if ts_now > 1e-4:
                    c0 = pal.apply_painterly_temp_shift(c0, float(rng_c.uniform(-0.06, 0.04)), temp_strength=ts_now, min_val=0.06, max_val=0.90)
                    tip_lift = 0.07 if layer_idx == 2 else 0.03
                    c1 = pal.apply_painterly_temp_shift(c1, float(rng_c.uniform(-0.04, 0.06)) + tip_lift, temp_strength=ts_now, min_val=0.06, max_val=0.93)
                else:
                    c0 = np.clip(c0 * float(rng_c.uniform(0.92, 1.06)), 0.06, 0.90).astype(np.float32)
                    c1 = np.clip(c1 * float(rng_c.uniform(0.94, 1.07)), 0.06, 0.93).astype(np.float32)
                draw_curved_stroke_fn(
                    canvas, xr, yr, xt, yt, sag_px, hw_px, b_arr[b_id], c0, c1,
                    alp, val_mod_tex=(v_arr[b_id] if v_arr is not None else None),
                    val_strength=(0.085 if ts_now > 1e-4 else 0.062),
                    capillary_rim=0.0,
                )

    # Round 17: Velocity-gated tangential dry-brush kinetic smear wakes along outer backlit grass tips
    # during peak -188 deg whip-pan launch, easing cleanly to zero at the settle!
    grass_wake_e = float(np.clip((omega_rel - 0.42) / 1.40, 0.0, 1.0))
    if grass_wake_e > 0.04:
        rng_gw = np.random.default_rng(20261752)
        for gwi in range(18):
            th_gw = float(rng_gw.uniform(0.0, 2.0 * math.pi)) + roll_rad
            r_gw = float(rng_gw.uniform(0.42, 0.64)) * H
            arc_gw = math.radians(float(rng_gw.uniform(12.0, 24.0)) * (0.45 + 0.80 * grass_wake_e))
            hw_gw = float(rng_gw.uniform(2.8, 6.0)) * s
            alp_gw = float(rng_gw.uniform(0.14, 0.26)) * grass_wake_e
            c_gw0 = c_lit if (gwi % 2 == 0) else c_mid
            c_gw1 = c_sun if (gwi % 3 == 0) else c_lit
            _draw_circular_arc(
                canvas, cx, cy, r_gw, th_gw, th_gw + arc_gw, hw_gw,
                sweep_b[gwi % len(sweep_b)], c_gw0, c_gw1, alp_gw,
                draw_curved_stroke_fn, v_str=0.05, capillary_rim=0.0,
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
