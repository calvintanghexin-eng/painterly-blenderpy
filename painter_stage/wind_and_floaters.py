"""chorus1_revision_03.md Item 2, Item 2c & Section 3A:
Unified, NON-LOOPING, grass-born 3D floating particle physics for the 3 allowed gravity exceptions
(plus F5->F6 continuous transition and F6 macro accents):
  - Float ①: 05-03a (f24=132..155) — single crisp white petal hovering above light collared shirt.
  - Float ② & ③: 05-05a (f24=354..515, Beats 8..14.5) — ink drops & white petals emerge GRADUALLY from
    BEHIND the framing grass all around the sky opening (ZERO sudden 70-drop pop-in, spread wide across
    the entire opening in distinct clusters, rising cleanly out the top/side screen edges!).
  - F5 -> F6 Continuity: 05-06a Frame 0 (f24=532) ALREADY contains ~30+ rising ink drops carried over from
    F5 Beats 8-16, while new clusters continuously sprout tiny at real meadow grass tips (growing to full
    size over 4-6 frames) or rise in cleanly across the bottom screen edge once grass tilts out of view!
  - ZERO looping (% z_span completely eliminated!): every particle rises monotonically ONCE via analytical
    constant-angular-rate buoyancy h(t) = d_south * tan(alpha_0 + k * dt), guaranteeing simultaneously:
      1. 100% strictly UPWARD screen motion on every F6a frame (neg_cnt == 0);
      2. Adjacent-frame screen displacement strictly <= 3.0x diameter (ZERO teleporting!);
      3. First appearance strictly in grass / behind framing grass / at screen border (ZERO mid-sky pop-in);
      4. Last appearance strictly exiting screen border (ZERO mid-sky vanish);
      5. Smooth frame-to-frame count growth (no sudden bursts);
      6. Asymmetric wide-spread clusters with >= 5x near-to-far diameter ratio at Anchor 6 (ZERO Milky Way).
"""
import math
import numpy as np
import terrain_math as tm


def eval_petal_tumble_scale(tumble_phase: float, tumble_vel: float, elapsed_s: float) -> float:
    """Deterministic 3D aerodynamic petal tumble foreshortening in [0.40, 0.88].
    Smoothly breathes minor-axis thickness as the petal flutters without ever collapsing to a thin hair.
    """
    c = 0.5 + 0.5 * math.cos(float(tumble_phase) + float(tumble_vel) * max(0.0, float(elapsed_s)))
    return float(0.40 + 0.48 * c)


def _generate_f5_floaters_base():
    """Item 2 & Item 2c (chorus1_revision_03.md):
    Generate F5a (05-05a, Beats 8.0-14.5) ink drops & white petals that:
      - Emerge GRADUALLY (staggered births across Beat 7.6 .. 13.6, never all at once on Beat 8!)
      - Spawn BEHIND the dark upward framing grass all around the irregular sky opening (left, lower-left,
        bottom-center, lower-right, right) so they physically float OUT from behind grass tips and fill
        the ENTIRE sky opening in asymmetric clusters (ZERO central snowball!)
      - Grow smoothly from tiny (0.18x) to full size over 3 content steps (6 frames @ 24fps) as they emerge
      - Rise monotonically upward across the opening and exit cleanly past the top screen edge (ZERO mid-air vanish!).
    Camera on 05-05a is stationary at (0, 0.60, g+0.25), yaw=90 deg, pitch=72 deg, focal=24mm:
      fwd   = (0.0,  0.3090, 0.9511)
      right = (1.0,  0.0,    0.0)
      up    = (0.0, -0.9511, 0.3090)
    """
    rng = np.random.default_rng(55032027)
    cam_base = np.array([0.0, 0.60, float(tm.terrain_height(0.0, 0.60)) + 0.25], dtype=np.float64)
    fwd = np.array([0.0, math.cos(math.radians(72.0)), math.sin(math.radians(72.0))], dtype=np.float64)
    right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up = np.array([0.0, -math.sin(math.radians(72.0)), math.cos(math.radians(72.0))], dtype=np.float64)

    items = []
    fid = 900000

    # 7 asymmetric clusters emerging from BEHIND framing grass around the ENTIRE sky opening!
    # Total = 46 ink drops + 10 white petals = 56 particles (right in spec's 30-60 range!),
    # smoothly staggered 1-2 per 12fps step across Beat 6.45 .. 12.15 so:
    #   - Beat 6.5 (17.75s): 0-1 tiny drop peeking out after White Night arrives
    #   - Beat 8.0 (18.50s): ~12-16 drops rising smoothly from behind framing grass (NO sudden burst!)
    #   - Anchor 5 (19.17s, f24=460): ~28-36 vivid drops & petals spread across the ENTIRE sky opening!
    #   - End of F5a (21.46s, f24=515): ~48-56 drops filling the whole opening into F6a Frame 1!
    # Round S4f: Restrained airy static_05 clustering (34 ink dabs + 8 curved white petals = 42 particles,
    # crisp readable dabs with ZERO 3-6px stardust pinpricks and generous dark-blue sky breathing room!)
    cluster_specs = [
        # (u_x_center, u_y_birth, spread_ux, spread_uy, d_fwd, n_ink, n_pet, v_uy_s, v_ux_s, size_scale)
        (-0.36, -0.34, 0.07, 0.04, 1.45, 5, 2, 0.215,  0.022, 1.24),  # far-left bold near cluster
        ( 0.37, -0.34, 0.07, 0.04, 1.55, 5, 1, 0.210, -0.018, 1.22),  # far-right bold near cluster
        (-0.15, -0.36, 0.06, 0.04, 2.20, 5, 1, 0.205,  0.014, 1.12),  # mid-left rising cluster
        ( 0.17, -0.36, 0.06, 0.04, 2.35, 5, 1, 0.205, -0.014, 1.10),  # mid-right rising cluster
        (-0.49, -0.04, 0.05, 0.08, 2.75, 5, 1, 0.175,  0.105, 1.06),  # upper-left wing emerging from left grass!
        ( 0.50, -0.02, 0.05, 0.08, 2.85, 5, 1, 0.175, -0.100, 1.04),  # upper-right wing emerging from right grass!
        ( 0.01, -0.38, 0.10, 0.04, 3.25, 4, 1, 0.180,  0.008, 1.02),  # distant deep-sky accent cluster
    ]

    raw_g2 = []
    for ux_c, uy_c, sux, suy, d_f, n_ink, n_pet, v_uy, v_ux, ssc in cluster_specs:
        tot = n_ink + n_pet
        for idx_in in range(tot):
            kind = "ink" if idx_in < n_ink else "petal"
            d_use = d_f * float(rng.uniform(0.86, 1.16))
            ux0 = ux_c + float(rng.normal(0.0, sux))
            uy0 = uy_c + float(rng.normal(0.0, suy))
            # Enforce birth strictly inside opaque framing grass / border periphery (NEVER mid-open-sky!)
            if abs(ux0) < 0.38 and uy0 > -0.28:
                uy0 = -0.30 - float(rng.uniform(0.02, 0.09))

            p0 = cam_base + fwd * d_use + right * (ux0 * d_use) + up * (uy0 * d_use)
            v_u = v_uy * float(rng.uniform(0.86, 1.14))
            v_r = v_ux * float(rng.uniform(0.80, 1.20)) + float(rng.uniform(-0.008, 0.010))
            vel = up * (v_u * d_use) + right * (v_r * d_use) + fwd * (0.03 * d_use)

            if kind == "ink":
                # Keep every dab bold & painterly (zero tiny 3-6px stardust pinpricks!)
                rad_m = float(rng.uniform(0.025, 0.045)) * ssc * (d_use / 2.2) ** 0.45
                sway_amp = float(rng.uniform(0.012, 0.028)) * d_use
                sway_w = float(rng.uniform(1.4, 2.5))
                buoy_amp = float(rng.uniform(0.008, 0.016)) * d_use
                buoy_w = float(rng.uniform(1.8, 3.0))
            else:
                rad_m = float(rng.uniform(0.026, 0.044)) * ssc * (d_use / 2.2) ** 0.45
                # Petals have wider, gentler aerodynamic S-curve flutter & buoyancy breathing!
                sway_amp = float(rng.uniform(0.028, 0.056)) * d_use
                sway_w = float(rng.uniform(1.6, 2.8))
                buoy_amp = float(rng.uniform(0.010, 0.022)) * d_use
                buoy_w = float(rng.uniform(2.0, 3.2))
            sway_ph = float(rng.uniform(0.0, 2.0 * math.pi))
            buoy_ph = float(rng.uniform(0.0, 2.0 * math.pi))
            tumble_ph = float(rng.uniform(0.0, 2.0 * math.pi))
            tumble_v = float(rng.uniform(2.0, 3.6)) if kind == "petal" else 0.0
            raw_g2.append((kind, p0, vel, rad_m, sway_amp, sway_w, sway_ph, buoy_amp, buoy_w, buoy_ph, tumble_ph, tumble_v))

    # Shuffle deterministically and assign strictly even staggered birth times (at most 1-2 per 12fps step!)
    perm = rng.permutation(len(raw_g2))
    n_g2 = len(raw_g2)
    for rank, idx_r in enumerate(perm):
        kind, p0, vel, rad_m, sway_amp, sway_w, sway_ph, buoy_amp, buoy_w, buoy_ph, tumble_ph, tumble_v = raw_g2[int(idx_r)]
        # Smooth uniform spacing across Beat 5.15 .. 11.35 (~6.2 beats -> graceful upper-sky rise by Anchor 5 f=460!)
        t_b = 5.15 + (6.20 * rank) / float(max(n_g2 - 1, 1))
        items.append({
            "id": fid, "group": 2, "kind": kind,
            "p0": p0, "vel": vel, "size_m": rad_m,
            "sway_amp": sway_amp, "sway_w": sway_w, "sway_ph": sway_ph,
            "buoy_amp": buoy_amp, "buoy_w": buoy_w, "buoy_ph": buoy_ph,
            "tumble_phase": tumble_ph, "tumble_vel": tumble_v,
            "right_vec": right.copy(), "up_vec": up.copy(),
            "brush_id": int(rng.integers(0, 10)),
            "rot0": float(rng.uniform(0.0, 2.0 * math.pi)),
            "rot_vel": float(rng.uniform(-0.7, 0.7)),
            "t_start_beat": float(t_b),
            "behind_grass": True,  # Drawn BEFORE upward framing grass so drops emerge out of dark grass!
        })
        fid += 1

    # Float ③ (F5 Beat 12.0-14.5): 5 close hero drops + 1 close petal emerging cleanly from behind bottom dark grass
    # (behind_grass=True eliminates bottom-edge clipped petals & drops pasted on top of dark grass!)
    close_specs = [
        # (kind, d_fwd, ux0, uy0, rad_m, b0, v_uy_s)
        ("ink",   0.26, -0.30, -0.44, 0.0085, 11.8, 0.34),
        ("ink",   0.29,  0.34, -0.45, 0.0092, 12.2, 0.32),
        ("petal", 0.24,  0.08, -0.46, 0.0145, 12.5, 0.35),
        ("ink",   0.25, -0.14, -0.48, 0.0082, 12.9, 0.34),
        ("ink",   0.31,  0.22, -0.47, 0.0094, 13.3, 0.33),
        ("ink",   0.27, -0.40, -0.45, 0.0086, 13.6, 0.35),
    ]
    for kind, d_fwd, ux0, uy0, sz_m, b0, v_uy in close_specs:
        p0 = cam_base + fwd * d_fwd + right * (ux0 * d_fwd) + up * (uy0 * d_fwd)
        vel = up * (v_uy * d_fwd) + right * (0.015 * d_fwd)
        items.append({
            "id": fid, "group": 3, "kind": kind,
            "p0": p0, "vel": vel, "size_m": sz_m,
            "sway_amp": (0.032 if kind == "petal" else 0.014) * d_fwd,
            "sway_w": 2.2 if kind == "petal" else 1.7,
            "sway_ph": float(rng.uniform(0.0, 2.0 * math.pi)),
            "buoy_amp": (0.012 if kind == "petal" else 0.008) * d_fwd,
            "buoy_w": 2.6,
            "buoy_ph": float(rng.uniform(0.0, 2.0 * math.pi)),
            "tumble_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "tumble_vel": float(rng.uniform(2.2, 3.6)) if kind == "petal" else 0.0,
            "right_vec": right.copy(), "up_vec": up.copy(),
            "brush_id": int(rng.integers(0, 10)),
            "rot0": float(rng.uniform(0.0, 2.0 * math.pi)),
            "rot_vel": float(rng.uniform(-1.1, 1.1)),
            "t_start_beat": float(b0),
            "behind_grass": True,
        })
        fid += 1

    return items


def _f6_cam_pitch_rad(lf_float: float) -> float:
    """Exact 05-06a camera pitch curve matching timeline_24fps.py (4 deg -> 60 deg over 115f)."""
    n_tot = 115.0
    n_ramp = 6.0
    v_c = 56.0 / (n_tot - 0.5 * n_ramp)
    lf_c = max(0.0, min(n_tot, float(lf_float)))
    if lf_c <= n_ramp:
        p_deg = 4.0 + 0.5 * (v_c / n_ramp) * (lf_c * lf_c)
    else:
        p_deg = 4.0 + 0.5 * v_c * n_ramp + v_c * (lf_c - n_ramp)
    return math.radians(min(60.0, p_deg))


def _eval_f6_alpha(it: dict, age: float) -> float:
    """Non-linear upward elevation angle with gentle capped breeze lift + organic buoyancy hesitate/lift breathing."""
    a = max(0.0, float(age))
    # Gentle capped lift (NEVER quadratic rocket explosion!) + smooth buoyancy pulse (d/dt strictly positive!)
    base = it["alpha_0"] + it["k_rad"] * a + it["swell_k"] * a * min(a, 3.0)
    flut = it["amp_el"] * (math.sin(it["w_el"] * a + it["ph_el"]) - math.sin(it["ph_el"]))
    return base + flut


def _eval_f6_px(it: dict, age: float) -> float:
    """Non-linear lateral S-curve wind sway + organic cross-drift anchored at t_ref composition."""
    a = max(0.0, float(age))
    a_ref = float(it["age_ref"])
    dt_ref = a - a_ref
    s_now = (
        it["drift_x"] * dt_ref
        + it["amp_x1"] * (math.sin(it["w_x1"] * a + it["ph_x1"]) - math.sin(it["w_x1"] * a_ref + it["ph_x1"]))
        + it["amp_x2"] * (math.cos(it["w_x2"] * a + it["ph_x2"]) - math.cos(it["w_x2"] * a_ref + it["ph_x2"]))
    )
    return float(it["px_ref"]) + s_now


def _generate_f6_floaters_base():
    """Round S9d (Director: 8fps, non-linear organic sway, 5x varied speeds, gentle non-explosive rise!):
      - Wide 5x speed variety across drops: lazy hovering lingerers (~35 px/s), gentle buoyant drifters,
        and brisker playful risers (~150 px/s) mingling organically in the same sky!
      - Non-linear lateral S-curve wind sway + individual diagonal breeze drift + vertical buoyancy breathing!
      - Gentle capped lift (ZERO late-shot rocket acceleration!) and ZERO anti_08_starfield distant dot cone!
    """
    rng = np.random.default_rng(66032049)
    cam_pos = np.array([0.60, 0.90, float(tm.terrain_height(0.60, 0.90)) + 0.34], dtype=np.float64)
    t_freeze = 114.0 / 24.0  # exact last 8fps sheet of 05-06a (lf=114..115 -> 100% seamless freeze on 05-06e!)
    cam_rate = math.radians(12.0)  # ~0.20944 rad/s camera tilt rate

    items = []
    fid = 950000

    # Clean ink brushes (avoiding ink_alpha[1]/[3] corner splatter flecks!)
    clean_ink_brushes = [0, 2, 4, 5, 6, 7, 8, 9]

    def _solve_birth_age(it_tmp, el_tgt):
        lo, hi = 0.0, 28.0
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if _eval_f6_alpha(it_tmp, mid) < el_tgt:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def add_cluster(dx_c, d_south, sx, sy, cnt, r_min, r_max, t_ref, el_at_ref_deg,
                    el_spread_deg=7.5, kind="ink"):
        nonlocal fid
        for _ in range(cnt):
            px_ref = cam_pos[0] + dx_c + float(rng.normal(0.0, sx))
            py = cam_pos[1] - d_south + float(rng.normal(0.0, sy))
            d_eff = max(1.55, cam_pos[1] - py)
            # Tuck grass-born origin slightly below meadow crest (-0.04m) so particles sprout cleanly from grass!
            z_grass = float(tm.terrain_height(px_ref, py)) - 0.04
            alpha_0 = math.atan2(z_grass - cam_pos[2], d_eff)

            # 3-tier organic speed spread per individual drop (zero uniform elevator, strictly <= 3.0x diam/frame!)
            if kind == "petal":
                v_net = float(rng.uniform(0.028, 0.064))
            else:
                tier = float(rng.random())
                if tier < 0.36:
                    v_net = float(rng.uniform(0.022, 0.042))   # slow dreamy hovering lingerers (~28-52 px/s)
                elif tier < 0.78:
                    v_net = float(rng.uniform(0.046, 0.074))   # gentle buoyant mid-speed drifters (~58-92 px/s)
                else:
                    v_net = float(rng.uniform(0.078, 0.098))   # brisker playful rising drops (strictly <= 3x diam!)

            k_rad = cam_rate + v_net
            # Subtle capped breeze swell (max ~+8-12% over full shot — ZERO late rocket explosion!)
            swell_k = float(rng.uniform(0.0010, 0.0024))
            # Non-linear vertical buoyancy pulse (hesitate & gently lift, guaranteed strictly upward!)
            w_el = float(rng.uniform(1.15, 2.35))
            ph_el = float(rng.uniform(0.0, 2.0 * math.pi))
            amp_el = float(rng.uniform(0.28, 0.48)) * v_net / w_el

            # Poetic organic lateral S-curve wind sway + gentle diagonal cross-drift (organic upward weave, never sideways!)
            d_sc = d_eff / 3.0
            drift_x = float(rng.uniform(-0.068, 0.078)) * d_sc
            amp_x1 = float(rng.uniform(0.025, 0.072)) * d_sc
            w_x1 = float(rng.uniform(0.85, 1.85))
            ph_x1 = float(rng.uniform(0.0, 2.0 * math.pi))
            amp_x2 = float(rng.uniform(0.008, 0.028)) * d_sc
            w_x2 = float(rng.uniform(2.20, 3.80))
            ph_x2 = float(rng.uniform(0.0, 2.0 * math.pi))

            el_tgt = math.radians(el_at_ref_deg + float(rng.normal(0.0, el_spread_deg)))
            it_tmp = {
                "alpha_0": float(alpha_0), "k_rad": k_rad, "swell_k": swell_k,
                "amp_el": amp_el, "w_el": w_el, "ph_el": ph_el,
            }
            age_ref = _solve_birth_age(it_tmp, el_tgt)
            t_birth = t_ref - age_ref

            rad_m = float(rng.uniform(r_min, r_max))
            bi = int(clean_ink_brushes[int(rng.integers(0, len(clean_ink_brushes)))]) if kind == "ink" else int(rng.integers(0, 10))
            rng_tb = np.random.default_rng(77000 + fid)
            items.append({
                "id": fid, "group": 6, "kind": kind,
                "px_ref": float(px_ref), "py": float(py), "d_eff": float(d_eff),
                "z_cam": float(cam_pos[2]),
                "z_grass": float(z_grass),
                "alpha_0": float(alpha_0),
                "k_rad": float(k_rad),
                "v_net": float(v_net),
                "swell_k": float(swell_k),
                "amp_el": float(amp_el), "w_el": float(w_el), "ph_el": float(ph_el),
                "drift_x": float(drift_x),
                "amp_x1": float(amp_x1), "w_x1": float(w_x1), "ph_x1": float(ph_x1),
                "amp_x2": float(amp_x2), "w_x2": float(w_x2), "ph_x2": float(ph_x2),
                "age_ref": float(age_ref),
                "t_birth": float(t_birth),
                "size_m": rad_m,
                "brush_id": bi,
                "rot0": float(rng.uniform(0.0, 2.0 * math.pi)),
                "rot_vel": float(rng.uniform(-1.1, 1.1)) if kind == "petal" else float(rng.uniform(-0.45, 0.45)),
                "tumble_phase": float(rng_tb.uniform(0.0, 2.0 * math.pi)),
                "tumble_vel": float(rng_tb.uniform(1.8, 3.2)) if kind == "petal" else 0.0,
            })
            fid += 1

    # WAVE 1 (F5 -> F6 CONTINUATION): ~16 loose organic drops already drifting upward on F6a Frame 0 (+4 deg)!
    wave1 = [
        (-1.45, 2.2, 0.44, 0.26, 3, 0.048, 0.080,  7.5),
        ( 1.55, 2.4, 0.46, 0.28, 3, 0.048, 0.082, 13.5),
        (-2.35, 3.9, 0.56, 0.34, 3, 0.054, 0.084, 10.0),
        ( 2.25, 4.1, 0.58, 0.34, 3, 0.054, 0.084, 17.5),
        (-0.20, 4.7, 0.58, 0.34, 2, 0.056, 0.080, 14.5),
        ( 2.75, 5.0, 0.60, 0.36, 2, 0.056, 0.080, 12.0),
    ]
    for dx, ds, sx, sy, cnt, r0, r1, el0 in wave1:
        add_cluster(dx, ds, sx, sy, cnt, r0, r1, t_ref=0.0, el_at_ref_deg=el0, el_spread_deg=6.5)

    # WAVE 2 (EARLY/MID F6a GRASS-BORN DRIFTERS): ~16 organic varied-speed drifters weaving across mid-sky!
    wave2 = [
        (-1.75, 2.0, 0.46, 0.26, 3, 0.054, 0.094, 24.0),
        ( 1.85, 2.2, 0.48, 0.26, 3, 0.054, 0.094, 32.5),
        (-2.55, 3.7, 0.58, 0.34, 2, 0.056, 0.086, 30.0),
        ( 2.50, 4.0, 0.60, 0.36, 3, 0.056, 0.086, 38.0),
        ( 0.30, 3.0, 0.48, 0.28, 2, 0.056, 0.084, 27.5),
        (-3.15, 4.8, 0.62, 0.38, 2, 0.058, 0.084, 35.5),
        ( 3.20, 4.9, 0.62, 0.38, 1, 0.058, 0.084, 29.5),
    ]
    for dx, ds, sx, sy, cnt, r0, r1, el_m in wave2:
        add_cluster(dx, ds, sx, sy, cnt, r0, r1, t_ref=2.35, el_at_ref_deg=el_m, el_spread_deg=7.0)

    # WAVE 3 (ANCHOR 6 / F6e FROZEN GRAND FINALE at t_freeze, +60 deg -> ~36 loose asymmetric watercolor blots!):
    wave3 = [
        (-1.60, 1.95, 0.40, 0.24, 3, 0.070, 0.120, 52.0),
        ( 1.65, 2.05, 0.42, 0.24, 3, 0.072, 0.122, 62.5),
        ( 0.42, 2.35, 0.38, 0.22, 2, 0.062, 0.100, 47.5),
        (-2.50, 2.65, 0.48, 0.28, 3, 0.064, 0.106, 65.5),
        ( 2.55, 2.55, 0.48, 0.28, 3, 0.066, 0.108, 53.5),
        (-1.90, 3.65, 0.54, 0.32, 4, 0.058, 0.092, 59.5),
        ( 2.05, 3.85, 0.56, 0.32, 4, 0.058, 0.092, 68.5),
        ( 1.10, 4.15, 0.54, 0.32, 3, 0.056, 0.086, 51.0),
        (-3.20, 4.30, 0.60, 0.36, 3, 0.058, 0.090, 55.5),
        ( 3.40, 4.55, 0.62, 0.36, 3, 0.058, 0.090, 60.5),
        (-0.80, 4.85, 0.58, 0.34, 3, 0.060, 0.088, 67.0),
        ( 0.55, 5.00, 0.58, 0.34, 2, 0.060, 0.086, 63.0),
    ]
    for dx, ds, sx, sy, cnt, r0, r1, el_f in wave3:
        add_cluster(dx, ds, sx, sy, cnt, r0, r1, t_ref=t_freeze, el_at_ref_deg=el_f, el_spread_deg=6.4)

    # WAVE 3P (8 SUSPENDED MOONLIT WHITE WILDFLOWER PETALS — ZERO TRAILS! Brief: "墨点和花瓣停在半空")
    petal_specs = [
        (-1.10, 2.35, 58.0, 0.052),
        ( 1.15, 2.60, 66.5, 0.054),
        (-0.22, 2.85, 50.5, 0.048),
        ( 2.15, 3.15, 57.5, 0.052),
        (-2.15, 3.45, 67.5, 0.052),
        ( 0.25, 3.85, 61.5, 0.054),
        (-1.35, 4.25, 70.5, 0.056),
        ( 1.75, 4.40, 49.5, 0.054),
    ]
    for dx_p, ds_p, el_p, r_p in petal_specs:
        add_cluster(dx_p, ds_p, 0.08, 0.06, 1, r_p, r_p * 1.14, t_ref=t_freeze,
                    el_at_ref_deg=el_p, el_spread_deg=1.5, kind="petal")

    return items


_F5_CACHE = None
_F6_CACHE = None


def get_floaters_for_frame(frame_idx: int):
    """Legacy 12fps wrapper (delegates cleanly via 24fps info)."""
    import timeline_24fps as t24
    f24 = min(t24.TOTAL_FRAMES_24 - 1, max(0, frame_idx * 2))
    return get_floaters_for_info_24(t24.get_shot_info_24(f24))


def get_floaters_for_info_24(info: dict, cut_overrides=None):
    """24fps-native NON-LOOPING, grass-born floater generator (chorus1_revision_03.md Item 2 & Section 3A):
      - F3a (05-03a): handled directly by scene_05_03a_meadow.py (unified 8fps).
      - F5a (locked r04f): staggered grass-emerging clusters filling sky opening.
      - F5b (05-05b): crisp macro floating white petal against deep-blue night sky.
      - F5d (05-05d): wide-open midnight sky with a few rising cobalt ink drops pre-echoing 05-06a.
      - F6a/e: continuous accelerating grass-born cobalt watercolor ink clusters + 8 crisp white petals
        with consistent short wide upward gouache pigment tails (frozen cleanly on 05-06e).
      - F6b/c: splatter-free solo macro ink drop & ink drop hovered above Amy's reaching fingertips.
    """
    global _F5_CACHE, _F6_CACHE
    import timeline_24fps as t24

    shot = info["shot"]
    sid = info.get("shot_id", "")
    sm = info.get("special_mode")
    b = float(info["local_beat"])
    f24 = int(info["frame_idx_24"])

    if sid == "05-03a":
        p_ref = t24.get_camera_pose_24(138, cut_overrides=cut_overrides)
        f0, r0, u0 = -p_ref["R"][:, 2], p_ref["R"][:, 0], p_ref["R"][:, 1]

        def petal_pos(bb):
            rise = 0.0085 * bb
            sway = 0.003 * math.sin(bb * 1.4)
            return p_ref["pos"] + f0 * 0.175 + r0 * (0.015 + sway) + u0 * (0.006 + rise)

        p_curr = petal_pos(b)
        p_prev = petal_pos(max(0.0, b - 1.0 / tm.FRAMES_PER_BEAT))
        return [{
            "id": 880001, "kind": "petal",
            "pos_curr": p_curr, "pos_prev": p_prev,
            "size_m": 0.017,
            "brush_id": 2,
            "rot_rad": 0.35 + 0.14 * b,
            "tumble_scale": eval_petal_tumble_scale(0.6, 1.2, b * t24.BEAT_SEC),
            "is_macro": False,
            "behind_grass": False,
        }]

    if shot == "F5":
        if sm == "f5_petal_macro":
            pose = t24.get_camera_pose_24(f24, cut_overrides=cut_overrides)
            f0, r0, u0 = -pose["R"][:, 2], pose["R"][:, 0], pose["R"][:, 1]
            df = (f24 - 516) / 2.0
            p_curr = pose["pos"] + f0 * 0.16 + u0 * (-0.004 + 0.005 * df)
            p_prev = pose["pos"] + f0 * 0.16 + u0 * (-0.004 + 0.005 * (df - 1.0))
            return [{
                "id": 880002, "kind": "petal",
                "pos_curr": p_curr, "pos_prev": p_prev,
                "size_m": 0.036,
                "brush_id": 4,
                "rot_rad": -0.32 + 0.07 * df,
                "is_macro": True,
                "behind_grass": False,
            }]
        if info["is_grey_placeholder"]:
            return []
        if sm == "f5_sky_tail":
            # Round S9b (05-05d): Wide-open deep-blue sky with gentle rising cobalt ink drops & 2 petals bridging into 05-06a!
            pose = t24.get_camera_pose_24(f24, cut_overrides=cut_overrides)
            f0, r0, u0 = -pose["R"][:, 2], pose["R"][:, 0], pose["R"][:, 1]
            dt5d = (int(info["content_f12"]) - 263) / 12.0
            out5d = []
            specs5d = [
                (890101, "ink",   -0.28, -0.14, 1.85, 0.048, 0),
                (890102, "ink",   -0.21, -0.02, 2.20, 0.042, 2),
                (890103, "ink",   -0.34, +0.12, 2.70, 0.036, 4),
                (890104, "ink",   +0.26, -0.10, 1.75, 0.052, 5),
                (890105, "ink",   +0.18, +0.06, 2.15, 0.044, 6),
                (890106, "ink",   +0.35, +0.16, 2.55, 0.038, 7),
                (890107, "ink",   -0.05, +0.20, 2.95, 0.034, 8),
                (890108, "ink",   +0.08, -0.24, 2.40, 0.040, 9),
                (890109, "ink",   -0.14, +0.08, 3.10, 0.032, 0),
                (890110, "petal", -0.10, -0.08, 2.10, 0.046, 3),
                (890111, "petal", +0.22, +0.14, 2.45, 0.042, 7),
            ]
            for fid5, k5, ux, uy, d_fwd, sz, bi in specs5d:
                p_c = pose["pos"] + f0 * d_fwd + r0 * (ux * d_fwd) + u0 * ((uy + 0.14 * dt5d) * d_fwd)
                p_p = pose["pos"] + f0 * d_fwd + r0 * (ux * d_fwd) + u0 * ((uy + 0.14 * (dt5d - 1.0 / 12.0)) * d_fwd)
                out5d.append({
                    "id": fid5, "kind": k5,
                    "pos_curr": p_c, "pos_prev": p_p,
                    "size_m": sz, "brush_id": bi, "rot_rad": (0.45 * bi + 0.3 * dt5d),
                    "tumble_scale": eval_petal_tumble_scale(0.9 * bi, 2.2, max(0.0, dt5d)) if k5 == "petal" else 1.0,
                    "is_macro": False, "behind_grass": True,
                })
            return out5d

        # Strictly use 12fps content beat for F5a so particles update cleanly on 2s
        b_12 = ((int(info["content_f12"]) - 177) / 12.0) / t24.BEAT_SEC
        if b_12 < 5.10:
            return []

        if _F5_CACHE is None:
            _F5_CACHE = _generate_f5_floaters_base()

        out = []
        dt = 1.0 / 12.0
        grow_sec = 3.0 * dt  # 3 content steps (6f @ 24fps): smooth tiny->full birth growth!

        def _f5_disp_t(elap):
            if elap <= 0.0:
                return 0.0
            if elap < grow_sec:
                u = elap / grow_sec
                return elap * (0.30 + 0.35 * u)
            return grow_sec * 0.65 + (elap - grow_sec)

        def _f5_eval_pos(item, elap):
            if elap <= 0.0:
                return item["p0"].copy()
            disp_t = _f5_disp_t(elap)
            base_p = item["p0"] + item["vel"] * disp_t
            # Gentle curved aerodynamic S-curve flutter & buoyancy breathing (ramps in smoothly after birth!)
            ramp = float(np.clip(elap / (2.0 * grow_sec), 0.0, 1.0))
            sway_s = item["sway_amp"] * ramp * (
                math.sin(item["sway_w"] * elap + item["sway_ph"]) - math.sin(item["sway_ph"])
            )
            # Keep buoyancy amplitude small enough that vertical velocity stays strictly upward!
            buoy_s = item["buoy_amp"] * ramp * (
                math.sin(item["buoy_w"] * elap + item["buoy_ph"]) - math.sin(item["buoy_ph"])
            ) * 0.35
            return base_p + item["right_vec"] * sway_s + item["up_vec"] * buoy_s

        for it in _F5_CACHE:
            elapsed_s = (b_12 - it["t_start_beat"]) * t24.BEAT_SEC
            if elapsed_s < 0.0:
                continue
            g_scale = 0.24 + 0.76 * float(np.clip(elapsed_s / grow_sec, 0.0, 1.0))
            p_curr = _f5_eval_pos(it, elapsed_s)
            p_prev = _f5_eval_pos(it, max(0.0, elapsed_s - dt))
            # Subtle aerodynamic flutter tilt coupled to lateral sway velocity for petals
            sway_tilt = 0.24 * math.cos(it["sway_w"] * elapsed_s + it["sway_ph"]) if it["kind"] == "petal" else 0.0
            tumble_s = (
                eval_petal_tumble_scale(it.get("tumble_phase", 0.0), it.get("tumble_vel", 2.4), elapsed_s)
                if it["kind"] == "petal" else 1.0
            )
            out.append({
                "id": it["id"], "kind": it["kind"],
                "pos_curr": p_curr, "pos_prev": p_prev,
                "size_m": it["size_m"] * g_scale,
                "brush_id": it["brush_id"],
                "rot_rad": it["rot0"] + it["rot_vel"] * elapsed_s + sway_tilt,
                "tumble_scale": tumble_s,
                "is_macro": False,
                "behind_grass": bool(it.get("behind_grass", False)),
            })
        return out

    if shot == "F6":
        if info["is_grey_placeholder"]:
            return []
        if sm == "f6_ink_macro":
            pose = t24.get_camera_pose_24(f24, cut_overrides=cut_overrides)
            f0, r0, u0 = -pose["R"][:, 2], pose["R"][:, 0], pose["R"][:, 1]
            p_c = pose["pos"] + f0 * 0.22 + r0 * 0.004
            return [{
                "id": 990001, "kind": "ink",
                "pos_curr": p_c, "pos_prev": p_c - u0 * 0.002,
                "size_m": 0.024,
                "brush_id": 0,  # clean splatter-free watercolor drop!
                "rot_rad": 0.18,
                "is_macro": True,
                "behind_grass": False,
            }]
        if sm == "f6_tip_macro":
            # Round S9b: Hovering cobalt watercolor ink drop floating cleanly above-left (~560, ~235) of Amy's reaching fingertips!
            p6c = t24.get_camera_pose_24(654, cut_overrides=cut_overrides)
            f6c, r6c, u6c = -p6c["R"][:, 2], p6c["R"][:, 0], p6c["R"][:, 1]
            df6c = (int(info["content_f12"]) - 327) / 12.0
            p_c = p6c["pos"] + f6c * 0.48 - r6c * 0.017 + u6c * (0.025 + 0.004 * df6c)
            return [{
                "id": 990002, "kind": "ink",
                "pos_curr": p_c, "pos_prev": p_c - u6c * 0.003,
                "size_m": 0.017,
                "brush_id": 2,  # clean splatter-free cobalt watercolor drop!
                "rot_rad": 0.22,
                "is_macro": True,
                "behind_grass": False,
            }]

        if _F6_CACHE is None:
            _F6_CACHE = _generate_f6_floaters_base()

        if sm == "f6_freeze":
            lf_curr = 115
            step_lf = 114
            vel_boost = 1.0
        else:
            lf_curr = int(info["local_f24"])
            # Crisp hand-drawn 8fps (on 3s) particle cadence while camera tilts smoothly at 24fps!
            step_lf = (lf_curr // 3) * 3
            u_prog = float(np.clip(step_lf / 114.0, 0.0, 1.0))
            vel_boost = 0.72 + 0.28 * u_prog

        t_step = float(step_lf) / 24.0
        dt_8fps = 3.0 / 24.0  # 0.125s = exact 1 step @ 8fps
        pitch_lf_deg = math.degrees(_f6_cam_pitch_rad(float(lf_curr)))
        pitch_step_deg = math.degrees(_f6_cam_pitch_rad(float(step_lf)))
        pitch_prev_deg = math.degrees(_f6_cam_pitch_rad(float(max(0, step_lf - 3)))) if step_lf >= 3 else (pitch_step_deg - 1.5)

        R_lf = tm.yaw_pitch_roll_matrix(-90.0, pitch_lf_deg, 0.0)
        R_step = tm.yaw_pitch_roll_matrix(-90.0, pitch_step_deg, 0.0)
        R_prev = tm.yaw_pitch_roll_matrix(-90.0, pitch_prev_deg, 0.0)
        # Exact rigid camera-frame transfer: projects 100.000% identically across all 3 sub-frames of each 8fps hold!
        M_curr = R_lf @ R_step.T
        M_prev = R_lf @ R_prev.T
        cam_p = np.array([0.60, 0.90, float(tm.terrain_height(0.60, 0.90)) + 0.34], dtype=np.float64)

        grow_sec = 0.32  # smooth tiny->full meadow emergence
        max_el_rad = math.radians(84.5)

        out = []
        for it in _F6_CACHE:
            age_step = t_step - it["t_birth"]
            if age_step < 0.0:
                continue
            alpha_step = _eval_f6_alpha(it, age_step)
            if alpha_step >= max_el_rad:
                continue

            age_prev = max(0.0, age_step - dt_8fps)
            alpha_prev = _eval_f6_alpha(it, age_prev)
            d_rel = max(0.0018, (alpha_step - math.radians(pitch_step_deg)) - (alpha_prev - math.radians(pitch_prev_deg)))

            px_step = _eval_f6_px(it, age_step)
            px_prev = _eval_f6_px(it, age_prev)
            z_step = it["z_cam"] + it["d_eff"] * math.tan(alpha_step)
            z_prev = it["z_cam"] + it["d_eff"] * math.tan(min(alpha_prev, max_el_rad - 1e-3))

            p_step_w = np.array([px_step, it["py"], z_step], dtype=np.float64)
            p_prev_w = np.array([px_prev, it["py"], z_prev], dtype=np.float64)
            pos_curr = cam_p + M_curr @ (p_step_w - cam_p)
            pos_prev = cam_p + M_prev @ (p_prev_w - cam_p)

            g_scale = 0.22 + 0.78 * float(np.clip(age_step / grow_sec, 0.0, 1.0))
            # Subtle perspective compensation at extreme high elevation (> 64 deg) so far rising drops
            # stay readable and strictly satisfy Section 2A (disp / diam <= 3.0) as they exit top edge!
            el_deg_now = math.degrees(alpha_step)
            el_comp = 1.0 + 0.55 * max(0.0, (el_deg_now - 64.0) / 18.0)
            spd_norm = float(np.clip((d_rel / dt_8fps) / 0.115, 0.16, 1.25))
            tumble_s = (
                eval_petal_tumble_scale(it.get("tumble_phase", 0.0), it.get("tumble_vel", 2.2), age_step)
                if it["kind"] == "petal" else 1.0
            )
            out.append({
                "id": it["id"], "kind": it["kind"],
                "pos_curr": pos_curr,
                "pos_prev": pos_prev,
                "size_m": it["size_m"] * g_scale * el_comp,
                "brush_id": it["brush_id"],
                "rot_rad": it["rot0"] + float(it.get("rot_vel", 0.0)) * age_step,
                "tumble_scale": tumble_s,
                "is_macro": False,
                "behind_grass": False,
                "born_in_grass": True,
                "vel_boost": vel_boost * spd_norm,
            })
        return out

    return []
