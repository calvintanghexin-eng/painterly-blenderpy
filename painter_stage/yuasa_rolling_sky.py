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
        "sky_center":  np.array([0.338, 0.518, 0.792], dtype=np.float32),  # rich Swedish summer azure zenith
        "sky_rim":     np.array([0.618, 0.748, 0.884], dtype=np.float32),  # luminous airy horizon rim
        "sky_streak":  np.array([0.755, 0.824, 0.916], dtype=np.float32),  # subtle wind-swept sky speed-streak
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

    # 2b2) Round 3 (Sakuga R3): Broad, sweeping circular hog-bristle cerulean sky arcs (static_02 reference!)
    #      Enhances rotational energy with crisp-edged broad flat_b cerulean brushwork orbiting (cx, cy)!
    flat_b_sky = brushes["flat"]
    flat_v_sky = brushes.get("flat_val")
    rng_arc2 = np.random.default_rng(20263052)
    for ai2 in range(36):
        u_ra = (ai2 + float(rng_arc2.uniform(0.08, 0.92))) / 36.0
        r_arc2 = (0.14 * H) + (u_ra ** 0.88) * (0.64 * W)
        th_a2 = float(rng_arc2.uniform(0.0, 2.0 * math.pi)) + roll_rad * 0.96
        arc_sp2 = float(np.clip(rng_arc2.uniform(0.36, 0.78) * (0.85 + 0.25 * min(omega_rel, 2.0)), 0.32, 1.05))
        tone_a2 = float(rng_arc2.uniform(-1.0, 1.0))
        base_a2 = c_ctr * 0.58 + c_rim * 0.42 if (ai2 % 2 == 0) else c_ctr * 0.40 + c_rim * 0.60
        col_a2 = np.clip(base_a2 * (1.0 + 0.082 * tone_a2), 0.16, 0.94).astype(np.float32)
        bi_a2 = (ai2 + draw_idx // 2) % len(flat_b_sky)
        _draw_circular_arc(
            canvas, cx, cy, r_arc2, th_a2 - 0.5 * arc_sp2, th_a2 + 0.5 * arc_sp2,
            float(rng_arc2.uniform(26.0, 56.0)) * s, flat_b_sky[bi_a2], col_a2, None,
            float(rng_arc2.uniform(0.24, 0.40)), draw_curved_stroke_fn,
            v_tex=(flat_v_sky[bi_a2] if flat_v_sky is not None else None), v_str=0.062, capillary_rim=0.0,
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
    """Round 10 Volumetric Cloud-Sea Gouache Painter:
    Paints 3 hero towering cumulus banks with unmistakable sunlit-rim / cool-underbelly lighting drama:
      - Pass A: Deep muted slate-indigo cloud underbelly base (offset strongly anti-sun so it stays visibly sculpted!)
      - Pass B: Cool slate-periwinkle volumetric mid-shadow billows
      - Pass C: Warm mid-lit cream cumulus body (offset slightly sunward to expose cool underbelly volume)
      - Pass D: Internal cool-periwinkle billow crevice shadows + crisp golden-cream sunlit rim-glow palette-knife strokes
      - Pass E: Volumetric wind-swept hog-bristle / dry-brush trailing wakes coupled to the -188 deg whip-roll curve!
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
    c_rim = P.get("cld_rim", P["cld_top"])
    c_top = P["cld_top"]
    c_lit = P["cld_lit"]
    c_mid_shd = P.get("cld_mid_shd", (0.55 * P["cld_shd"] + 0.45 * c_lit).astype(np.float32))
    c_shd = P["cld_shd"]
    c_under = P.get("cld_under", (c_shd * 0.76).astype(np.float32))

    trail_mul = float(np.clip(0.42 + 0.68 * omega_rel, 0.48, 2.05))
    trail_alp_mul = float(np.clip(0.56 + 0.42 * omega_rel, 0.56, 1.26))
    ts_now = _temp_shift_active()

    # Unified anti-sun shadow offset vector in rotating sky space (all 3 clouds lit by ONE real summer sun!)
    sun_ang = math.radians(52.0) + roll_rad
    shd_dx_unit = math.cos(sun_ang)
    shd_dy_unit = math.sin(sun_ang)
    # Sun-facing rim direction (strictly opposite anti-sun shadow vector)
    rim_dx_unit = -shd_dx_unit
    rim_dy_unit = -shd_dy_unit

    # Asymmetric non-equilateral 3-cloud layout (breaks 120-deg triangle pinwheel!)
    # Spec: (r_frac_H, th0_deg, arc_deg, thick_H, n_wisp_trail, p1_u, p2_u, p3_u, seed_c)
    cloud_specs = [
        (0.185, +104.0, 126.0, 0.205, 9, -0.26, +0.18, +0.48, 301),  # Hero lower-center billowing cumulus
        (0.445,   -6.0,  90.0, 0.210, 11, -0.16, +0.24, -0.44, 302), # Grand sweeping outer-right cumulus arc
        (0.575, +192.0,  58.0, 0.148, 7, +0.14, -0.22, +0.40, 303),  # Asymmetric companion cloud
    ]

    for (r_f, th0_deg, arc_deg, th_f, nw_trail, p1u, p2u, p3u, cseed) in cloud_specs:
        r_mid = r_f * H * fov_scale
        th_c = math.radians(th0_deg) + roll_rad
        half_arc = math.radians(0.5 * arc_deg) * (0.94 + 0.08 * min(omega_rel, 2.0))
        thick_px = th_f * H * (0.90 + 0.12 * fov_scale)

        rng_skel = np.random.default_rng(cseed * 137 + 23)
        rng_c = np.random.default_rng(cseed * 97 + draw_idx * 4099)

        r_mid_b = r_mid + float(rng_c.uniform(-1.8, 1.8)) * s
        th_c_b = th_c + float(rng_c.uniform(-0.006, 0.006))
        # Round 9: Multi-plane cumulus cloud parallax depth across the -188 deg roll!
        # Distant periwinkle-slate underbellies trail slightly slower (0.94x roll), while
        # foreground warm-cream gouache wisps drift slightly faster (1.07x roll) with crisp edges.
        th_c_far = th_c_b - 0.060 * roll_rad
        r_mid_far = max(14.0 * s, r_mid_b * 0.972)
        th_c_fg = th_c_b + 0.072 * roll_rad
        r_mid_fg = r_mid_b * 1.036

        def _billow_env(u_a):
            edge = max(0.0, 1.0 - (abs(u_a) / 0.96) ** 2.05)
            d1 = 0.88 * math.exp(-((u_a - p1u) / 0.31) ** 2)
            d2 = 0.62 * math.exp(-((u_a - p2u) / 0.26) ** 2)
            d3 = 0.40 * math.exp(-((u_a - p3u) / 0.23) ** 2)
            return edge * (0.20 + d1 + d2 + d3)

        # A) CRISP FLAT PERIWINKLE-SLATE UNDERBELLY BASE (distant parallax plane: 0.94x roll, offset anti-sun!)
        ub_ox = shd_dx_unit * thick_px * 0.34
        ub_oy = shd_dy_unit * thick_px * 0.34
        for ui in range(18):
            u_s = float(rng_skel.uniform(-0.76, 0.76)) + float(rng_c.uniform(-0.015, 0.015))
            env_s = max(0.16, _billow_env(u_s))
            th_s = th_c_far + u_s * half_arc
            v_r = float(rng_skel.uniform(-0.26, 0.24)) * env_s
            r_s = max(14.0 * s, r_mid_far + v_r * thick_px)
            d_arc = half_arc * float(rng_skel.uniform(0.18, 0.36)) * max(0.32, 1.0 - 0.40 * abs(u_s))
            hw_s = float(np.clip(thick_px * float(rng_c.uniform(0.18, 0.29)) * (0.62 + 0.38 * env_s), 10.0 * s, 34.0 * s))
            bi = int(rng_c.integers(0, len(flat_b)))
            base_u = c_under if (ui % 3 != 0) else c_shd
            if ts_now > 1e-4:
                col_u = pal.apply_painterly_temp_shift(base_u, float(rng_c.uniform(-0.045, 0.020)), temp_strength=ts_now, min_val=0.14, max_val=0.92)
            else:
                col_u = np.clip(base_u * float(rng_c.uniform(0.96, 1.04)), 0.14, 0.92).astype(np.float32)
            _draw_circular_arc(
                canvas, cx + ub_ox, cy + ub_oy, r_s, th_s - d_arc, th_s + d_arc, hw_s, flat_b[bi],
                col_u, c_shd, float(rng_skel.uniform(0.84, 0.96)), draw_curved_stroke_fn,
                v_tex=(flat_v[bi] if flat_v is not None else None), v_str=(0.052 if ts_now > 1e-4 else 0.030),
                capillary_rim=0.0,
            )

        # B) FLAT COOL SLATE-PERIWINKLE MID-SHADOW PLANES (offset +0.16*thick_px anti-sun)
        sh_ox = shd_dx_unit * thick_px * 0.16
        sh_oy = shd_dy_unit * thick_px * 0.16
        for si in range(18):
            u_s = float(rng_skel.uniform(-0.78, 0.78)) + float(rng_c.uniform(-0.015, 0.015))
            env_s = max(0.16, _billow_env(u_s))
            th_s = th_c_b + u_s * half_arc
            v_r = float(rng_skel.uniform(-0.32, 0.22)) * env_s
            r_s = max(14.0 * s, r_mid_b + v_r * thick_px)
            d_arc = half_arc * float(rng_skel.uniform(0.16, 0.34)) * max(0.30, 1.0 - 0.42 * abs(u_s))
            hw_s = float(np.clip(thick_px * float(rng_c.uniform(0.16, 0.27)) * (0.60 + 0.40 * env_s), 9.5 * s, 32.0 * s))
            bi = int(rng_c.integers(0, len(flat_b)))
            base_m = c_shd if (si % 2 == 0) else c_mid_shd
            if ts_now > 1e-4:
                col_s = pal.apply_painterly_temp_shift(base_m, float(rng_c.uniform(-0.042, 0.028)), temp_strength=ts_now, min_val=0.16, max_val=0.93)
            else:
                col_s = np.clip(base_m * float(rng_c.uniform(0.97, 1.03)), 0.16, 0.93).astype(np.float32)
            _draw_circular_arc(
                canvas, cx + sh_ox, cy + sh_oy, r_s, th_s - d_arc, th_s + d_arc, hw_s, flat_b[bi],
                col_s, c_mid_shd, float(rng_skel.uniform(0.82, 0.94)), draw_curved_stroke_fn,
                v_tex=(flat_v[bi] if flat_v is not None else None), v_str=(0.048 if ts_now > 1e-4 else 0.028),
                capillary_rim=0.0,
            )

        # C) BLOCKY, CRISP-EDGED WARM-CREAM GOUACHE CUMULUS MASSES (shifted -0.08*thick_px sunward!)
        lit_ox = rim_dx_unit * thick_px * 0.08
        lit_oy = rim_dy_unit * thick_px * 0.08
        for li in range(38):
            u_l = float(rng_skel.uniform(-0.80, 0.80)) + float(rng_c.uniform(-0.015, 0.015))
            env = max(0.16, _billow_env(u_l))
            v_r = float(rng_skel.uniform(-0.42, 0.20)) * env
            r_l = max(14.0 * s, r_mid_b + v_r * thick_px + float(rng_c.uniform(-1.5, 1.5)) * s)
            th_l = th_c_b + u_l * half_arc
            taper_u = max(0.28, 1.0 - 0.46 * abs(u_l))
            d_arc = half_arc * float(rng_skel.uniform(0.15, 0.34)) * taper_u
            hw_px = float(np.clip(thick_px * float(rng_c.uniform(0.16, 0.29)) * (0.58 + 0.42 * env), 9.5 * s, 34.0 * s))
            use_flat_c = (li % 4 != 3)  # 75% crisp flat_b gouache planes eliminating blurry edges!
            bi = int(rng_c.integers(0, len(flat_b if use_flat_c else cloud_b)))
            bt_c = flat_b[bi] if use_flat_c else cloud_b[bi]
            vt_c = (flat_v[bi] if flat_v is not None else None) if use_flat_c else (cloud_v[bi] if cloud_v is not None else None)
            # Modulate tone by how much this billow faces the sun vs anti-sun!
            px_l = cx + lit_ox + r_l * math.cos(th_l)
            py_l = cy + lit_oy + r_l * math.sin(th_l)
            sun_dot = ((px_l - cx) * rim_dx_unit + (py_l - cy) * rim_dy_unit) / max(r_l, 1.0)
            base_cl = c_top if (v_r < -0.10 or sun_dot > 0.25) else c_lit
            if ts_now > 1e-4:
                dome_v = float(np.clip(-v_r * 0.13 + 0.042 * sun_dot + rng_c.uniform(-0.02, 0.022), -0.05, 0.075))
                col_l = pal.apply_painterly_temp_shift(base_cl, dome_v, temp_strength=ts_now, min_val=0.16, max_val=0.952)
            else:
                col_l = np.clip(base_cl * float(rng_c.uniform(0.985, 1.012)), 0.16, 0.952).astype(np.float32)
            r_puff = -float(rng_skel.uniform(2.0, 6.5)) * env * s
            _draw_circular_arc(
                canvas, cx + lit_ox, cy + lit_oy, r_l, th_l - d_arc, th_l + d_arc, hw_px, bt_c,
                col_l, c_lit, 0.95, draw_curved_stroke_fn,
                v_tex=vt_c, v_str=(0.048 if ts_now > 1e-4 else 0.026), r_mid_off=r_puff,
                capillary_rim=0.0,
            )

        # D1) INTERNAL VOLUMETRIC CREVICE SHADOWS (cool slate-periwinkle tucked between cumulus domes!)
        for ci_sh in range(12):
            u_k = float(rng_skel.uniform(-0.62, 0.62))
            env_k = max(0.18, _billow_env(u_k))
            th_k = th_c_b + u_k * half_arc
            r_k = max(14.0 * s, r_mid_b + float(rng_skel.uniform(-0.06, 0.26)) * env_k * thick_px)
            d_arc = half_arc * float(rng_skel.uniform(0.10, 0.22))
            hw_k = float(np.clip(thick_px * float(rng_skel.uniform(0.10, 0.18)) * (0.65 + 0.35 * env_k), 6.5 * s, 21.0 * s))
            bi = (ci_sh * 3 + cseed) % len(broad_b)
            col_k = c_mid_shd if (ci_sh % 2 == 0) else c_shd
            _draw_circular_arc(
                canvas, cx + sh_ox * 0.55, cy + sh_oy * 0.55, r_k, th_k - d_arc, th_k + d_arc, hw_k,
                broad_b[bi], col_k, c_mid_shd, float(rng_skel.uniform(0.36, 0.54)),
                draw_curved_stroke_fn, v_tex=(broad_v[bi] if broad_v is not None else None), v_str=0.050, capillary_rim=0.0,
            )

        # D2) CRISP GOLDEN-CREAM SUNLIT CUMULUS RIM-GLOW & PALETTE-KNIFE CROWN IMPASTO STROKES!
        rim_ox = rim_dx_unit * thick_px * 0.24
        rim_oy = rim_dy_unit * thick_px * 0.24
        for ri in range(16):
            u_r = float(rng_skel.uniform(-0.74, 0.74))
            env_r = max(0.18, _billow_env(u_r))
            th_r = th_c_b + u_r * half_arc
            r_r = max(14.0 * s, r_mid_b + float(rng_skel.uniform(-0.36, -0.02)) * env_r * thick_px)
            d_arc = half_arc * float(rng_skel.uniform(0.10, 0.24)) * max(0.35, 1.0 - 0.38 * abs(u_r))
            hw_r = float(np.clip(thick_px * float(rng_skel.uniform(0.08, 0.16)) * (0.65 + 0.35 * env_r), 5.5 * s, 18.0 * s))
            bi = (ri * 5 + cseed) % len(flat_b)
            _draw_circular_arc(
                canvas, cx + rim_ox, cy + rim_oy, r_r, th_r - d_arc, th_r + d_arc, hw_r,
                flat_b[bi], c_rim, c_top, float(rng_skel.uniform(0.72, 0.90)),
                draw_curved_stroke_fn, v_tex=(flat_v[bi] if flat_v is not None else None), v_str=0.056,
                r_mid_off=-float(rng_skel.uniform(2.5, 6.5)) * s, capillary_rim=0.0,
            )

        # E) VOLUMETRIC WIND-SWEPT HOG-BRISTLE / DRY-BRUSH TRAILING WAKES (coupled to -188 deg ease-out omega_rel!)
        for wi in range(nw_trail):
            r_off_f = float(rng_skel.uniform(-0.44, 0.42))
            r_w = max(0.12 * H, r_mid_b + r_off_f * thick_px * 0.85)
            # Deeply rooted inside the cloud body so hog-bristle pigment pulls seamlessly out of the trailing edge!
            th_start = th_c_b + half_arc * float(rng_skel.uniform(0.24, 0.72))
            arc_w = math.radians(float(rng_skel.uniform(14.0, 32.0)) * trail_mul)
            th_end = th_start + arc_w
            hw_w = float(rng_skel.uniform(4.8, 13.0)) * s
            bi = (wi * 3 + cseed + draw_idx // 3) % len(broad_b)
            alp_w = float(np.clip(rng_skel.uniform(0.34, 0.66) * trail_alp_mul, 0.24, 0.78))
            # Match trail pigment to volumetric lighting tier (golden rim, warm body, or cool periwinkle underbelly!)
            if wi % 4 == 0:
                c_w0, c_w1 = c_shd, c_mid_shd
                ox_w, oy_w = sh_ox * 0.65, sh_oy * 0.65
                b_tex_w = broad_b[bi]
                v_tex_w = broad_v[bi] if broad_v is not None else None
            elif wi % 4 == 1:
                c_w0, c_w1 = c_rim, c_top
                ox_w, oy_w = rim_ox * 0.60, rim_oy * 0.60
                b_tex_w = sweep_b[wi % len(sweep_b)]
                v_tex_w = None
            else:
                c_w0, c_w1 = c_lit, c_mid_shd
                ox_w, oy_w = 0.0, 0.0
                b_tex_w = broad_b[bi]
                v_tex_w = broad_v[bi] if broad_v is not None else None
            _draw_circular_arc(
                canvas, cx + ox_w, cy + oy_w, r_w, th_start, th_end, hw_w, b_tex_w, c_w0, c_w1,
                alp_w, draw_curved_stroke_fn,
                v_tex=v_tex_w, v_str=0.044, capillary_rim=0.0,
            )

        # F) ROUND 9 FOREGROUND WARM-CREAM GOUACHE PARALLAX WISPS (1.07x roll speed, crisp hand-painted edges!)
        rng_fgw = np.random.default_rng(cseed * 193 + 9052)
        for fi_w in range(6):
            u_fg = float(rng_fgw.uniform(-0.68, 0.68))
            env_fg = max(0.22, _billow_env(u_fg))
            th_fg = th_c_fg + u_fg * half_arc * 1.06
            r_fg = max(14.0 * s, r_mid_fg + float(rng_fgw.uniform(-0.34, 0.16)) * env_fg * thick_px)
            d_arc_fg = half_arc * float(rng_fgw.uniform(0.10, 0.22)) * (0.75 + 0.25 * min(omega_rel, 1.8))
            hw_fg = float(np.clip(thick_px * float(rng_fgw.uniform(0.055, 0.115)), 4.5 * s, 13.5 * s))
            bi_fg = (fi_w * 3 + cseed) % len(flat_b)
            _draw_circular_arc(
                canvas, cx + rim_ox * 0.72, cy + rim_oy * 0.72, r_fg,
                th_fg - d_arc_fg, th_fg + d_arc_fg, hw_fg,
                flat_b[bi_fg], c_rim, c_top,
                float(rng_fgw.uniform(0.58, 0.78)), draw_curved_stroke_fn,
                v_tex=(flat_v[bi_fg] if flat_v is not None else None), v_str=0.052,
                r_mid_off=-float(rng_fgw.uniform(2.0, 5.2)) * s, capillary_rim=0.0,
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
                    # Round 3: Deep olive-moss underside anchoring the curved framing blades
                    c_moss_02 = np.array([0.215, 0.308, 0.138], dtype=np.float32)
                    c0, c1 = (c_moss_02 * 0.68 + c_deep * 0.32).astype(np.float32), c_mid
                    b_arr, v_arr = sweep_b, sweep_v
                    hw_px = float(rng_c.uniform(10.5, 17.5)) * s
                    alp = 0.98
                elif layer_idx == 1:
                    c0, c1 = c_mid, c_lit
                    use_br = ((bi % 5) == 0)
                    b_arr = broad_b if use_br else sweep_b
                    v_arr = broad_v if use_br else sweep_v
                    hw_px = float(rng_c.uniform(6.4, 11.2)) * s
                    alp = 0.78 if use_br else 0.97
                else:
                    # Round 3: Crisp warm golden-ochre sunlit rim along curved framing blades!
                    c_ochre_02 = np.array([0.928, 0.855, 0.418], dtype=np.float32)
                    c0, c1 = c_lit, (c_ochre_02 * 0.72 + c_sun * 0.28).astype(np.float32)
                    use_br = ((bi % 4) == 0)
                    b_arr = broad_b if use_br else sweep_b
                    v_arr = broad_v if use_br else sweep_v
                    hw_px = float(rng_c.uniform(3.8, 7.2)) * s
                    alp = 0.78 if use_br else 0.97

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
